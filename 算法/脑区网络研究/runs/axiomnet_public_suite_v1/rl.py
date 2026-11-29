"""PPO on stock POPGym and Gymnasium MuJoCo with recurrent replay."""
from dataclasses import asdict, dataclass
import math
import time

import gymnasium as gym
import numpy as np
import popgym  # Registers the canonical POPGym environments.
import torch
from torch.nn import functional as F

from sequence_data import generator
from task_models import POP, TASKS, choose_width, make_model, parameters
from train import cache_checkpoint, require_n1x, set_seed

MAMBA_MUJOCO_BUCKET = (4, 32)


@dataclass(frozen=True)
class PPO:
    envs: int
    horizon: int
    steps: int
    update_epochs: int
    minibatch: int
    gae_lambda: float
    gamma: float = 0.99
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    clip_vloss: bool = True
    anneal_lr: bool = True


def recipe(continuous, name=None):
    if continuous:
        transitions = 2_000_000 if name == "HalfCheetah-v5" else 1_500_000
        return PPO(50, 200, transitions, 10, 625, 0.95)
    return PPO(64, 128, 1_048_576, 6, 512, 0.99, ent_coef=0.001)


class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = 1e-4

    def update(self, x):
        delta = x.mean(axis=0, dtype=np.float64) - self.mean
        count = self.count + len(x)
        m2 = self.var * self.count + x.var(axis=0, dtype=np.float64) * len(x)
        m2 += delta ** 2 * self.count * len(x) / count
        self.mean = self.mean + delta * len(x) / count
        self.var, self.count = m2 / count, count

    def observation(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load(self, data):
        self.mean, self.var, self.count = (data[key] for key in ("mean", "var", "count"))


class Environments:
    def __init__(self, name, count):
        task = TASKS[name]
        self.name, self.continuous = name, task.continuous
        self.envs = [gym.make(POP[name][0] if name in POP else name) for _ in range(count)]
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space
        if gym.spaces.flatdim(self.observation_space) != task.inputs:
            raise ValueError(f"{name}: unexpected observation space {self.observation_space}")
        observed_actions = self.action_space.shape[0] if self.continuous else self.action_space.n
        if task.outputs != observed_actions:
            raise ValueError(f"{name}: unexpected action space {self.action_space}")
        if self.continuous:
            layout = self.envs[0].unwrapped.observation_structure
            if layout["qpos"] + layout["qvel"] != task.inputs or layout["qvel"] != task.outputs + 3:
                raise ValueError(f"{name}: unexpected joint velocity layout {layout}")

    def encode(self, observation):
        return gym.spaces.flatten(self.observation_space, observation).astype(np.float32, copy=False)

    def reset(self, index, seed):
        return self.encode(self.envs[index].reset(seed=seed)[0])

    def step(self, index, action):
        if self.continuous:
            action = np.clip(action, self.action_space.low, self.action_space.high)
        x, reward, terminated, truncated, _ = self.envs[index].step(action)
        return self.encode(x), reward, terminated, truncated

    def close(self):
        for env in self.envs:
            env.close()


def policy_sample(model, logits, action=None, rng=None, deterministic=False):
    if not hasattr(model, "log_std"):
        logp = logits.log_softmax(-1)
        probs = logp.exp()
        if action is None:
            action = (logits.argmax(-1) if deterministic else
                      torch.multinomial(probs, 1, generator=rng).squeeze(-1))
        return action, logp.gather(-1, action[..., None]).squeeze(-1), -(logp * probs).sum(-1)
    scale = model.log_std.exp()
    if action is None:
        action = logits if deterministic else logits + scale * torch.randn(
            logits.shape, device=logits.device, generator=rng)
    logp = -0.5 * (((action - logits) / scale).square() + math.log(2 * math.pi)) - model.log_std
    return action, logp.sum(-1), (model.log_std + 0.5 * math.log(2 * math.pi * math.e)).sum()


def row_state(family, state, rows):
    if family == "AxiomNet":
        return tuple(value[rows] for value in state)
    if family == "GRU":
        return tuple(value[:, rows] for value in state)
    return tuple(tuple(value[rows] for value in layer) for layer in state)


def gpu(x):
    return torch.as_tensor(x, device="cuda")


class Rollout:
    def __init__(self, name, family, config, seed, model, restore=None):
        self.model, self.family, self.config = model, family, config
        self.env = Environments(name, config.envs)
        self.scale = RunningMeanStd((TASKS[name].inputs,))
        self.reward_scale = RunningMeanStd()
        self.returns = np.zeros(config.envs)
        self.episodes = np.zeros(config.envs, dtype=np.int64)
        self.seed = seed
        self.rng = generator(seed + 23917)
        self.history = [[] for _ in range(config.envs)]
        self.actions = [[] for _ in range(config.envs)]
        self.cut = np.ones(config.envs, bool)
        if restore is None:
            self.observation = np.stack([self.reset(i) for i in range(config.envs)])
        else:
            self.restore(restore)

    def reset(self, i):
        seed = np.random.SeedSequence([self.seed, i, self.episodes[i]]).generate_state(1)[0]
        return self.env.reset(i, int(seed))

    def snapshot(self):
        return {"episodes": self.episodes, "history": self.history, "actions": self.actions,
                "returns": self.returns, "scale": self.scale.state_dict(),
                "reward_scale": self.reward_scale.state_dict(), "rng": self.rng.get_state()}

    def restore(self, restore):
        self.episodes, self.history, self.actions, self.returns = (restore[key] for key in
            ("episodes", "history", "actions", "returns"))
        self.scale.load(restore["scale"])
        self.reward_scale.load(restore["reward_scale"])
        self.rng.set_state(restore["rng"])
        self.observation = np.stack([self.reset(i) for i in range(self.config.envs)])
        for i, actions in enumerate(self.actions):
            for action in actions:
                self.observation[i], _, end, limit = self.env.step(i, action)
                if end or limit:
                    raise RuntimeError("Resumed environment finished while replaying its live episode")
        self.cut = np.array([not actions for actions in self.actions])

    def normalization(self, x):
        return self.scale.observation(x) if self.env.continuous else x

    def refresh_state(self):
        # Align episode histories on the right and reset each worker at its actual start.
        # Refresh after each update so rollouts and replay use the same current weights.
        length = max(map(len, self.history))
        if not length:
            return None
        x = np.zeros((self.config.envs, length, self.observation.shape[-1]), np.float32)
        reset = np.zeros((self.config.envs, length), dtype=bool)
        for i, prefix in enumerate(self.history):
            if prefix:
                x[i, -len(prefix):] = np.asarray(prefix)
                reset[i, -len(prefix)] = True
        return self.model(gpu(x), reset=gpu(reset), cache=True)[2]

    @torch.no_grad()
    def collect(self):
        cfg, n, t = self.config, self.config.envs, self.config.horizon
        state = self.refresh_state()
        prefix = [np.asarray(row, dtype=np.float32) if row else
                  np.empty((0, self.observation.shape[-1]), np.float32) for row in self.history]
        observations = np.empty((n, t, self.observation.shape[-1]), np.float32)
        rewards, values = np.empty((n, t), np.float32), np.empty((n, t), np.float32)
        ends = np.zeros((n, t), dtype=bool)
        terminal = np.zeros((n, t), dtype=np.float32)
        old_actions, old_logp = [], []
        for step in range(t):
            if self.env.continuous:
                self.scale.update(self.observation)
            x = self.normalization(self.observation)
            observations[:, step] = x
            logits, value, state = self.model(gpu(x[:, None]), state, gpu(self.cut[:, None]), cache=True)
            action, logp, _ = policy_sample(self.model, logits[:, 0], rng=self.rng)
            old_actions.append(action)
            old_logp.append(logp)
            action_and_value = torch.cat((action.reshape(n, -1).float(), value), dim=1).cpu().numpy()
            values[:, step] = action_and_value[:, -1]
            timeout_rows, timeout_x = [], []
            raw_rewards = np.empty(n)
            for i in range(n):
                actual = action_and_value[i, :-1].copy() if self.env.continuous else int(action_and_value[i, 0])
                obs, reward, terminated, truncated = self.env.step(i, actual)
                raw_rewards[i] = reward
                ends[i, step] = terminated or truncated
                if truncated and not terminated and self.env.continuous:
                    timeout_rows.append(i)
                    timeout_x.append(obs)
                if ends[i, step]:
                    self.episodes[i] += 1
                    self.observation[i] = self.reset(i)
                    self.history[i].clear()
                    self.actions[i].clear()
                else:
                    self.observation[i] = obs
                    self.history[i].append(x[i].copy())
                    self.actions[i].append(actual)
            if timeout_rows:
                _, boot, _ = self.model(gpu(self.normalization(np.stack(timeout_x))[:, None]),
                                        row_state(self.family, state, timeout_rows), cache=True)
                terminal[timeout_rows, step] = boot[:, 0].cpu().numpy()
            if self.env.continuous:
                self.returns = self.returns * cfg.gamma + raw_rewards
                self.reward_scale.update(self.returns)
                rewards[:, step] = np.clip(raw_rewards / np.sqrt(self.reward_scale.var + 1e-8), -10, 10)
                self.returns[ends[:, step]] = 0
            else:
                rewards[:, step] = raw_rewards
            self.cut = ends[:, step].copy()
        _, bootstrap, _ = self.model(gpu(self.normalization(self.observation)[:, None]), state,
                                     gpu(self.cut[:, None]), cache=True)
        after, carry = bootstrap[:, 0].cpu().numpy(), np.zeros(n)
        advantages = np.empty_like(rewards)
        for step in reversed(range(t)):
            alive = ~ends[:, step]
            delta = rewards[:, step] + cfg.gamma * (after * alive + terminal[:, step]) - values[:, step]
            carry = delta + cfg.gamma * cfg.gae_lambda * carry * alive
            advantages[:, step] = carry
            after = values[:, step]
        return prefix, observations, ends, torch.stack(old_actions, 1), torch.stack(old_logp, 1), (
            gpu(advantages), gpu(advantages + values), gpu(values))


def segments(prefix, x, ends):
    fragments = []
    for i, row in enumerate(ends):
        start = 0
        for end in np.flatnonzero(row).tolist() + [len(row) - 1]:
            stop = end + 1
            if stop <= start:
                continue
            observations = np.concatenate((prefix[i], x[i, start:stop])) if start == 0 else x[i, start:stop]
            fragments.append((i, start, stop, observations))
            start = stop
    return fragments


def make_groups(fragments, budget, rng):
    # Pack similarly long prefixes together. Shuffle optimizer minibatch order every epoch.
    ranked = sorted(fragments, key=lambda row: (len(row[-1]) // 32, rng.random()))
    groups, current, count = [], [], 0
    for fragment in ranked:
        current.append(fragment)
        count += fragment[2] - fragment[1]
        if count >= budget:
            groups.append(current)
            current, count = [], 0
    if current:
        if groups and count < budget // 2:
            groups[-1].extend(current)
        else:
            groups.append(current)
    rng.shuffle(groups)
    return groups


def train_update(model, optimizer, cfg, rollout, rng, bucket_shapes=False):
    prefix, obs, ends, all_actions, logp, (adv, returns, values) = rollout
    fragments = segments(prefix, obs, ends)
    for _ in range(cfg.update_epochs):
        for group in make_groups(fragments, cfg.minibatch, rng):
            batch_len = max(len(row[-1]) for row in group)
            batch_size = len(group)
            if bucket_shapes:
                # Mamba's Triton backward specializes on both dimensions. Padding causal
                # sequences on the right and adding unused rows preserves the indexed loss.
                rows, steps = MAMBA_MUJOCO_BUCKET
                batch_len = ((batch_len + steps - 1) // steps) * steps
                batch_size = ((batch_size + rows - 1) // rows) * rows
            x = np.zeros((batch_size, batch_len, obs.shape[-1]), np.float32)
            row_ids, local, lane, times = [], [], [], []
            for i, (worker, start, stop, history) in enumerate(group):
                length = stop - start
                x[i, :len(history)] = history
                row_ids.extend([i] * length)
                local.extend(range(len(history) - length, len(history)))
                lane.extend([worker] * length)
                times.extend(range(start, stop))
            read = (gpu(row_ids), gpu(local))
            where = (gpu(lane), gpu(times))
            prediction, value, _ = model(gpu(x))
            _, new_logp, entropy = policy_sample(model, prediction[read], all_actions[where])
            ratio = (new_logp - logp[where]).exp()
            advantage = adv[where]
            advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
            clipped = ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)
            policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
            original, target = values[where], returns[where]
            value = value[read]
            value_clipped = original + (value - original).clamp(-cfg.clip_coef, cfg.clip_coef)
            value_loss = 0.5 * torch.maximum((value - target).square(), (value_clipped - target).square()).mean()
            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()


@torch.inference_mode()
def evaluate(name, model, scale, seed, regime, count=32):
    continuous = TASKS[name].continuous
    env = Environments(name, count)
    x = np.stack([env.reset(i, seed + i) for i in range(count)])
    rng, faults = generator(seed + 300000), np.random.default_rng(seed + 800000)
    state, alive, totals = None, np.ones(count, bool), np.zeros(count)
    cut = np.ones((count, 1), bool)
    try:
        while alive.any():
            z = scale.observation(x) if continuous else x
            if regime == "velocity_dropout":
                drops = faults.random(count) < 0.25
                # In the stock v5 vector, the actuated joint velocities end the qvel slice.
                z[drops, -TASKS[name].outputs:] = 0
            logits, _, state = model(gpu(z[:, None]), state, gpu(cut), cache=True)
            action, _, _ = policy_sample(model, logits[:, 0], rng=rng, deterministic=continuous)
            for i, actual in enumerate(action.cpu().numpy()):
                if alive[i]:
                    x[i], reward, end, limit = env.step(i, actual)
                    totals[i] += reward
                    alive[i] = not (end or limit)
            cut[:, 0] = ~alive
    finally:
        env.close()
    return {"return": float(totals.mean()), "episodes": count, "episode_returns": totals.tolist()}


def run_control(name, family, seed, lr, stage, directory):
    require_n1x()
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    set_seed(seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    task = TASKS[name]
    cfg = recipe(task.continuous, name)
    bucket_shapes = task.continuous and family == "MambaSSM"
    width = choose_width(task, family)
    model = make_model(task, family, width).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5, fused=True)
    rng = np.random.default_rng(seed + 72019)
    checkpoint = directory / "resume.pt"
    start = 0
    restore = None
    if checkpoint.exists():
        previous = torch.load(checkpoint, weights_only=False, map_location="cpu")
        if bucket_shapes and previous.get("replay_shape_bucket") != MAMBA_MUJOCO_BUCKET:
            raise ValueError("MuJoCo Mamba replay checkpoint uses a different shape schedule")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        start, restore = previous["iteration"], previous["rollout"]
        rng.bit_generator.state = previous["rng"]
    worker = Rollout(name, family, cfg, seed, model, restore)
    steps_per_iter = cfg.envs * cfg.horizon
    iterations, extra = divmod(cfg.steps, steps_per_iter)
    if extra:
        raise ValueError("PPO budget must divide into whole rollouts")
    try:
        for iteration in range(start, iterations):
            optimizer.param_groups[0]["lr"] = lr * (1 - iteration / iterations)
            rollout = worker.collect()
            train_update(model, optimizer, cfg, rollout, rng, bucket_shapes=bucket_shapes)
            if not (iteration + 1) % 5 or iteration + 1 == iterations:
                cache_checkpoint(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                              "iteration": iteration + 1, "rollout": worker.snapshot(),
                                              "rng": rng.bit_generator.state,
                                              "replay_shape_bucket": MAMBA_MUJOCO_BUCKET if bucket_shapes else None})
                print(f"{name} {family} s{seed} {steps_per_iter * (iteration + 1)}/{cfg.steps} transitions",
                      flush=True)
        model.eval()
        eval_seed = (200000 if stage == "sanity" else 500000) + seed * 1000
        result = {"task": name, "family": family, "seed": seed, "lr": lr, "stage": stage, "width": width,
                  "parameters": parameters(model), "transitions": cfg.steps, "ppo": asdict(cfg),
                  "device": torch.cuda.get_device_name(), "torch": torch.__version__}
        if bucket_shapes:
            result["replay_shape_bucket"] = {"rows": MAMBA_MUJOCO_BUCKET[0], "steps": MAMBA_MUJOCO_BUCKET[1]}
        split = "validation" if stage == "sanity" else "test"
        result[split] = {"clean": evaluate(name, model, worker.scale, eval_seed, "clean")}
        if task.continuous and stage != "sanity":
            result[split]["velocity_dropout"] = evaluate(name, model, worker.scale, eval_seed,
                                                         "velocity_dropout")
    finally:
        worker.env.close()
    result.update(elapsed_seconds=time.monotonic() - started,
                  peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20)
    return result
