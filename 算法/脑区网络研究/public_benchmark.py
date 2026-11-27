"""Paired, recurrent PPO on upstream POPGym and Gymnasium tasks."""

import argparse
import copy
import importlib.metadata
import json
import os
import platform
import shutil
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")

import gymnasium as gym
import numpy as np
import popgym.envs  # register upstream tasks
import torch
import torch.nn.functional as F

from public_benchmark_models import MODELS, Policy


TASKS = {
    "cards": "popgym-ConcentrationEasy-v0",
    "repeat": "popgym-RepeatPreviousEasy-v0",
    "cart": "popgym-PositionOnlyCartPoleEasy-v0",
    "lunar": "LunarLander-v3",
}
ROOT = Path("runs/public_benchmarks_v1")
RAW = ROOT / "raw"
REGIMES = (
    {},
    dict(gravity=-11.5, enable_wind=True, wind_power=19., turbulence_power=1.),
    dict(gravity=-6., enable_wind=True, wind_power=5., turbulence_power=2.),
    dict(gravity=-10., enable_wind=True, wind_power=17., turbulence_power=1.5),
)
TRAIN = dict(envs=64, horizon=32, epochs=4, batch_envs=32, lr=.0003, gamma=.99,
             gae=.95, clip=.2, entropy=.01, value=.5, grad=.5)
UPDATES = dict(cards=192, repeat=192, cart=192, lunar=384)
CARDS_EXTENDED_UPDATES = 768


class Observation:
    """Generic, lossless encoding of the supported upstream Gym spaces."""

    def __init__(self, space):
        self.space = space
        self.parts = tuple(Observation(s) for s in space.spaces) if isinstance(
            space, gym.spaces.Tuple
        ) else ()
        if isinstance(space, gym.spaces.Box):
            self.continuous = [True] * int(np.prod(space.shape))
        elif isinstance(space, gym.spaces.Discrete):
            self.continuous = [False] * int(space.n)
            self.eye = np.eye(space.n, dtype=np.float32)
        elif isinstance(space, gym.spaces.MultiDiscrete):
            self.continuous = [False] * space.nvec.size
            self.scale = np.maximum(space.nvec - 1, 1).astype(np.float32)
        elif isinstance(space, gym.spaces.MultiBinary):
            self.continuous = [False] * int(np.prod(space.shape))
        elif self.parts:
            self.continuous = [c for part in self.parts for c in part.continuous]
        else:
            raise ValueError(f"Unsupported observation space: {space}")
        self.indices = np.flatnonzero(self.continuous)

    def __call__(self, obs):
        if self.parts:
            return np.concatenate([part(o) for part, o in zip(self.parts, obs)])
        if isinstance(self.space, gym.spaces.Discrete):
            return self.eye[obs - self.space.start]
        if isinstance(self.space, gym.spaces.MultiDiscrete):
            return ((obs - self.space.start) / self.scale).astype(np.float32).ravel()
        return np.asarray(obs, dtype=np.float32).ravel()


class Faults:
    """Test-only corruption after encoding; the simulator sees pristine inputs."""

    def __init__(self, task, obs, seed, onset=0):
        self.rng = np.random.default_rng(seed)
        self.ids = obs.indices
        self.lunar = task == "lunar"
        self.left = np.zeros(len(self.ids), dtype=np.int8)
        self.last = None
        self.onset = onset
        self.step = 0

    def __call__(self, x):
        self.step += 1
        if self.last is None or self.step <= self.onset:
            self.last = self.held = x[self.ids].copy()
            return x
        x = x.copy()
        raw = x[self.ids]
        drop = self.rng.random(len(raw)) < (.25 if self.lunar else .20)
        spike = self.rng.random(len(raw)) < .05
        signs = self.rng.choice([-1, 1], len(raw))
        noisy = np.where(drop, 0., raw) + spike * signs * (5 if self.lunar else 4)
        if self.lunar:
            start = (self.left == 0) & (self.rng.random(len(raw)) < .03)
            self.held = np.where(start, self.last, self.held)
            self.left = np.where(start, 8, self.left)
            noisy = np.where(self.left > 0, self.held, noisy)
            self.left = np.maximum(self.left - 1, 0)
        self.last = raw
        x[self.ids] = noisy
        return x


class ThrusterFault(gym.ActionWrapper):
    """Intermittent side-engine authority: 50% duty cycle in expectation."""

    def action(self, action):
        missed = self.fault_rng.random() < .5
        if action in (1, 3) and missed:
            return 0
        return action

    def reset(self, *, seed=None, options=None):
        self.fault_rng = np.random.default_rng(np.random.SeedSequence([seed or 0, 312]))
        return super().reset(seed=seed, options=options)


def make_env(task, regime=0, render=False):
    kwargs = dict(REGIMES[regime]) if task == "lunar" else {}
    if render and task == "lunar":
        kwargs["render_mode"] = "rgb_array"
    env = gym.make(TASKS[task], **kwargs)
    return ThrusterFault(env) if task == "lunar" and regime == 3 else env


def model_for(family, task, env, encoding):
    return Policy(family, len(encoding.continuous), int(env.action_space.n),
                  encoding.continuous, task in ("cards", "repeat"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def episode_seed(seed, stream, episode, regime=0):
    return 1_000_000 + 10_000_000 * seed + 2_000_000 * regime + 20_000 * stream + episode


class Rollout:
    def __init__(self, task, policy, seed, regime=0, envs=TRAIN["envs"]):
        self.task = task
        self.policy = policy
        self.envs = [make_env(task, regime) for _ in range(envs)]
        self.encoding = Observation(self.envs[0].observation_space)
        self.seed, self.regime = seed, regime
        self.ep = [0] * envs
        self.obs = np.stack([self.restart(i) for i in range(envs)])
        self.cut = np.ones(envs, dtype=bool)
        self.total = np.zeros(envs, dtype=np.float64)
        self.state = policy.initial(envs, "cpu")

    def restart(self, idx):
        seed = episode_seed(self.seed, idx, self.ep[idx], self.regime)
        self.ep[idx] += 1
        return self.encoding(self.envs[idx].reset(seed=seed)[0])

    def close(self):
        for env in self.envs:
            env.close()

    @torch.inference_mode()
    def collect(self, generator, horizon, route=None):
        n, d = self.obs.shape
        d += route.extra_dim if route is not None else 0
        obs = np.empty((n, horizon, d), np.float32)
        reset = np.empty((n, horizon), bool)
        end = np.empty_like(reset)
        action = torch.empty((n, horizon), dtype=torch.long)
        logp = torch.empty((n, horizon))
        value = torch.empty_like(logp)
        reward = np.empty((n, horizon), np.float32)
        finished = []
        initial = self.state
        for t in range(horizon):
            obs[:, t] = route(self.obs, self.cut) if route is not None else self.obs
            reset[:, t] = self.cut
            logits, vt, self.state = self.policy(torch.from_numpy(obs[:, t:t+1].copy()),
                                                 torch.from_numpy(self.cut[:, None]), self.state)
            lp = logits[:, 0].log_softmax(-1)
            a = torch.multinomial(lp.exp(), 1, generator=generator)
            action[:, t], value[:, t] = a[:, 0], vt[:, 0]
            logp[:, t] = lp.gather(1, a)[:, 0]
            truncated = []
            for i, (env, act) in enumerate(zip(self.envs, a[:, 0].tolist())):
                o, r, term, trunc, _ = env.step(act)
                self.total[i] += r
                reward[i, t] = r * (.01 if self.task == "lunar" else 1.)
                end[i, t] = term or trunc
                if term or trunc:
                    finished.append(float(self.total[i]))
                    self.total[i] = 0.
                    if trunc and not term and self.task == "lunar":
                        truncated.append((i, self.encoding(o)))
                    self.obs[i] = self.restart(i)
                else:
                    self.obs[i] = self.encoding(o)
            if truncated:
                ids = [i for i, _ in truncated]
                xo = np.stack([o for _, o in truncated])
                if route is not None:
                    xo = route.terminal(xo, ids)
                xo = torch.from_numpy(xo[:, None])
                ts = tuple(s[ids] for s in self.state)
                _, bootstrap, _ = self.policy(xo, torch.zeros(len(ids), 1, dtype=torch.bool), ts)
                reward[ids, t] += TRAIN["gamma"] * bootstrap[:, 0].numpy()
            self.cut = end[:, t].copy()
        last_obs = route(self.obs, self.cut, commit=False) if route is not None else self.obs
        _, last, _ = self.policy(torch.from_numpy(last_obs[:, None]),
                                 torch.from_numpy(self.cut[:, None]), self.state)
        adv = np.empty_like(reward)
        tail = 0.
        values = value.numpy()
        for t in reversed(range(horizon)):
            after = last[:, 0].numpy() if t + 1 == horizon else values[:, t + 1]
            alive = ~end[:, t]
            td = reward[:, t] + TRAIN["gamma"] * after * alive - values[:, t]
            tail = td + TRAIN["gamma"] * TRAIN["gae"] * alive * tail
            adv[:, t] = tail
        result = (torch.from_numpy(obs), torch.from_numpy(reset), action, logp,
                  torch.from_numpy(adv), torch.from_numpy(adv + values))
        return result, initial, finished


def ppo_minibatch(model, optimizer, obs, cut, action, old, adv, target, state):
    logits, value, _ = model(obs, cut, state)
    lp = logits.log_softmax(-1)
    ratio = (lp.gather(-1, action[..., None])[..., 0] - old).exp()
    clipped = ratio.clamp(1 - TRAIN["clip"], 1 + TRAIN["clip"])
    policy_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
    entropy = -(lp.exp() * lp).sum(-1).mean()
    loss = policy_loss + TRAIN["value"] * F.mse_loss(value, target) - TRAIN["entropy"] * entropy
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN["grad"])
    optimizer.step()
    return loss.detach()


class PPOUpdater:
    def __init__(self, model, optimizer, device, use_graph):
        self.model, self.optimizer, self.device = model, optimizer, device
        self.use_graph = use_graph and device == "cuda"
        self.graph = None
        self.warmed = 0

    def __call__(self, *inputs):
        state_count = len(inputs) - 6
        if not self.use_graph or self.warmed < 3:
            self.warmed += 1
            return ppo_minibatch(self.model, self.optimizer, *inputs[:6], inputs[6:])
        if self.graph is None:
            self.buffers = tuple(x.clone() for x in inputs)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.loss = ppo_minibatch(self.model, self.optimizer, *self.buffers[:6],
                                          self.buffers[6:6 + state_count])
        else:
            for dst, src in zip(self.buffers, inputs):
                dst.copy_(src)
        self.graph.replay()
        return self.loss


def update_policy(updater, rollout, initial, generator, device):
    obs, cut, action, old, adv, target = (x.to(device) for x in rollout)
    # CPU snapshots are inference tensors; clone before using them in autograd.
    initial = tuple(x.to(device).detach().clone() for x in initial)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    for _ in range(TRAIN["epochs"]):
        for ids in torch.randperm(len(obs), generator=generator).split(TRAIN["batch_envs"]):
            ids = ids.to(device)
            loss = updater(obs[ids], cut[ids], action[ids], old[ids], adv[ids], target[ids],
                           *(s[ids] for s in initial))
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Non-finite PPO loss")


def evaluate(task, policy, seed, episodes=32, regime=0, corrupt=False, trace=False,
             onset=0, evaluator=None):
    envs = [make_env(task, regime, render=trace) for _ in range(episodes)]
    encoding = Observation(envs[0].observation_space)
    device = "cpu"
    seeds = [90_000_000 + 10_000 * seed + e for e in range(episodes)]
    faults = [Faults(task, encoding, s + 654321, onset=onset) for s in seeds] if corrupt else None
    first = [env.reset(seed=s)[0] for env, s in zip(envs, seeds)]
    state = policy.initial(episodes, device) if policy is not None else ()
    rngs = [np.random.default_rng(s + 131071) for s in seeds]
    # Common random numbers for categorical policy sampling at each step.
    max_steps = 1001
    uniforms = np.stack([rng.random(max_steps, dtype=np.float32) for rng in rngs])
    obs = np.stack([encoding(x) for x in first])
    score = np.zeros(episodes, np.float64)
    done = np.zeros(episodes, bool)
    crash = done.copy()
    landed = done.copy()
    timeout = done.copy()
    traces = [[] for _ in seeds]
    t = 0
    with torch.inference_mode():
        while not done.all():
            if faults is not None:
                obs = np.stack([fault(x) for fault, x in zip(faults, obs)])
            if evaluator is not None:
                probabilities, state = evaluator(obs, state, t == 0)
            elif policy is None:
                probabilities = np.full((episodes, envs[0].action_space.n),
                                        1 / envs[0].action_space.n)
            else:
                xt = torch.from_numpy(obs[:, None])
                reset = torch.full((episodes, 1), t == 0, dtype=torch.bool)
                logits, _, state = policy(xt, reset, state)
                probabilities = logits[:, 0].softmax(-1).numpy()
            actions = (uniforms[:, t, None] > probabilities.cumsum(-1)).sum(-1)
            actions = np.minimum(actions, probabilities.shape[-1] - 1)
            for i, env in enumerate(envs):
                if done[i]:
                    continue
                o, r, terminal, truncated, _ = env.step(int(actions[i]))
                obs[i] = encoding(o)
                score[i] += r
                done[i] = terminal or truncated
                timeout[i] = truncated and not terminal
                if task == "lunar" and terminal:
                    crash[i] = env.unwrapped.game_over or abs(o[0]) >= 1.
                    landed[i] = not crash[i] and not env.unwrapped.lander.awake
                if trace:
                    status = ("CRASHED" if crash[i] else "LANDED" if landed[i]
                              else "TIMEOUT" if timeout[i] else "COMPLETE" if done[i] else "PLAYING")
                    image = env.render() if task == "lunar" else None
                    matched = list(env.unwrapped.deck["face_up_idx"]) if task == "cards" else []
                    meta = evaluator.hud(i) if evaluator is not None else None
                    traces[i].append((image, o.copy(), int(actions[i]), float(r),
                                      float(score[i]), status, matched, meta))
            t += 1
    for env in envs:
        env.close()
    result = dict(mean=float(score.mean()), returns=score.tolist(), seeds=seeds,
                  success=float((score >= 200).mean()), landed=float(landed.mean()),
                  crash=float(crash.mean()), timeout=float(timeout.mean()))
    return (result, traces) if trace else result


def path_for(task, family, seed):
    return RAW / f"{task}-{family}-s{seed}"


def train(task, family, seed, device, updates=None, use_graph=True, continuation=False):
    start_time = time.perf_counter()
    torch.manual_seed(seed)
    env = make_env(task)
    encoding = Observation(env.observation_space)
    inference = model_for(family, task, env, encoding).eval()
    env.close()
    model = copy.deepcopy(inference).to(device).train()
    lr = torch.tensor(TRAIN["lr"], device=device) if device == "cuda" else TRAIN["lr"]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5, fused=device == "cuda",
                                 capturable=device == "cuda")
    updater = PPOUpdater(model, optimizer, device, use_graph)
    offset = 50 if continuation else 0
    generator = torch.Generator().manual_seed(21 + seed + offset)
    policy_rng = torch.Generator().manual_seed(41 + seed + offset)
    dest = path_for(task, family, seed)
    dest.mkdir(parents=True, exist_ok=True)
    curves = []
    iterations = UPDATES[task] if updates is None else updates
    checkpoint = dest / "checkpoint.pt"
    begin = 0
    if checkpoint.exists():
        data = torch.load(checkpoint, map_location=device, weights_only=True)
        if data["updates"] >= iterations:
            return
        if continuation:
            begin = data["updates"]
            if begin != UPDATES["cards"] or task != "cards":
                raise ValueError(f"Unexpected continuation checkpoint at {begin} updates")
            backup = checkpoint.with_name("checkpoint-initial.pt")
            if not backup.exists():
                shutil.copyfile(checkpoint, backup)
            model.load_state_dict(data["model"])
            inference.load_state_dict(data["model"])
            optimizer.load_state_dict(data["optimizer"])
            if device == "cuda":
                optimizer.param_groups[0]["lr"] = lr
            curves.extend(data["curves"])
    elif continuation:
        raise FileNotFoundError(checkpoint)
    rollout = Rollout(task, inference, seed + offset)
    for k in range(begin, iterations):
        batch, initial, finished = rollout.collect(policy_rng, TRAIN["horizon"])
        fraction = (k - begin) / (iterations - begin)
        lr_now = TRAIN["lr"] * (1 - .85 * fraction)
        if isinstance(lr, torch.Tensor):
            lr.fill_(lr_now)
        else:
            optimizer.param_groups[0]["lr"] = lr_now
        update_policy(updater, batch, initial, generator, device)
        inference.load_state_dict(model.state_dict())
        total_steps = (k + 1) * TRAIN["envs"] * TRAIN["horizon"]
        curves.append(dict(steps=total_steps, episodes=len(finished),
                           mean=float(np.mean(finished)) if finished else None))
        if k == 0 or (k + 1) % 16 == 0 or k + 1 == iterations:
            elapsed = time.perf_counter() - start_time
            recent = [row["mean"] for row in curves[-8:] if row["mean"] is not None]
            print(f"{task} {family} seed={seed} {k+1}/{iterations} steps={total_steps:,} "
                  f"train_R={np.mean(recent) if recent else float('nan'):.2f} "
                  f"{(k + 1 - begin) * TRAIN['envs'] * TRAIN['horizon'] / elapsed:.0f} steps/s", flush=True)
            write_json(dest / "progress.json", curves)
    rollout.close()
    tmp = checkpoint.with_suffix(".tmp")
    torch.save(dict(model=inference.state_dict(), updates=iterations, seed=seed, curves=curves,
                    optimizer=optimizer.state_dict(), elapsed=time.perf_counter() - start_time), tmp)
    tmp.replace(checkpoint)


def load(task, family, seed):
    env = make_env(task)
    model = model_for(family, task, env, Observation(env.observation_space)).eval()
    env.close()
    data = torch.load(path_for(task, family, seed) / "checkpoint.pt", map_location="cpu",
                      weights_only=True)
    model.load_state_dict(data["model"])
    return model, data


def smoke():
    print(platform.platform(), torch.__version__, torch.cuda.get_device_name(0), flush=True)
    versions = {name: importlib.metadata.version(name) for name in (
        "gymnasium", "box2d-py", "popgym", "pygame", "imageio", "matplotlib", "numpy", "pillow"
    )}
    print(versions, flush=True)
    for task in TASKS:
        env = make_env(task, render=True)
        encoding = Observation(env.observation_space)
        obs, _ = env.reset(seed=0)
        step = env.step(0)
        assert env.observation_space.contains(obs) and env.observation_space.contains(step[0])
        print(TASKS[task], env.observation_space, env.action_space,
              env.render().shape if task == "lunar" else "", flush=True)
        costs = {}
        for family in MODELS:
            model = model_for(family, task, env, encoding)
            costs[family] = model.cost()
        print(costs, flush=True)
        counts = [item["parameters"] for item in costs.values()]
        assert min(counts) >= 50_000 and max(counts) <= 65_000
        assert max(counts) / min(counts) <= 1.10
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "train", "extend-cards"))
    parser.add_argument("--task", choices=TASKS, nargs="+", default=list(TASKS))
    parser.add_argument("--family", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--seed", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--updates", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    if args.command == "smoke":
        smoke()
    elif args.command == "extend-cards":
        for seed in args.seed:
            for family in args.family:
                train("cards", family, seed, args.device, CARDS_EXTENDED_UPDATES,
                      not args.eager, continuation=True)
    else:
        for task in args.task:
            for seed in args.seed:
                for family in args.family:
                    train(task, family, seed, args.device, args.updates, not args.eager)


if __name__ == "__main__":
    main()
