"""Matched recurrent PPO on Box2D and upstream POPGym. Offline simulation only."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import gymnasium as gym
import gymnasium.envs.box2d.lunar_lander as lunar_sim
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import cache_write, checkpoint, configure, provenance, trial_lock
from models import AxiomBackbone, parameters
from sequence import FAMILIES

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from public_benchmark import Observation, episode_seed  # repository's upstream space encoding
from public_benchmark_models import Policy as ArchivedPolicy

TASKS = dict(bipedal="BipedalWalker-v3", lunar="LunarLander-v3", repeat="popgym-RepeatPreviousEasy-v0")
REGIMES = dict(
    bipedal=("nominal", "sensor_faults", "weak_leg"),
    lunar=("nominal", "sensor_faults", "heavy_wind", "composite"),
    repeat=("nominal",),
)
HORIZON = 32


class FastMamba(ArchivedPolicy):
    def ssm(self, x, reset, state):
        if x.is_cuda and x.shape[1] > 1:
            from omni_mamba_cuda import scaled_ssm
            return scaled_ssm(self, x, reset, state)
        return super().ssm(x, reset, state)


class Policy(nn.Module):
    """All families use the same observation path and small actor/value readouts."""
    def __init__(self, family, obs, actions, gaussian, task):
        repeat = task == "repeat"
        super().__init__()
        self.family, self.gaussian = family, gaussian
        if family == "AxiomNet":
            width = 52 if repeat else 56
            self.enc = nn.Linear(obs, width)
            self.core = AxiomBackbone(width, 4, 2, inner=108 if task == "lunar" else None)
            self.actor = nn.Linear(width, actions)
            self.value = nn.Linear(width, 1)
        elif family == "OmniTopo":
            from omni_model import OmniTopo
            self.core = OmniTopo(obs, actions, 1)
        else:
            # Preserve the existing SSM/attention/GRU implementations and their
            # episode-reset logic. A common post-core width sets the new budget.
            baseline = FastMamba if family == "MambaSSM" else ArchivedPolicy
            self.core = baseline(family, obs, actions, [True] * obs, False)
            if not repeat:
                width = 126
                self.core.skip = nn.Linear(64, width, bias=False)
                self.core.mix = nn.Linear(self.core.hidden, width)
                self.core.actor = nn.Linear(width, actions)
                self.core.value = nn.Linear(width, 1)
            if not repeat and family == "GRU":
                self.core.hidden = 96
                self.core.core = nn.GRU(64, 96, batch_first=True)
                self.core.mix = nn.Linear(96, width)
        if family != "OmniTopo":
            actor, value = (self.actor, self.value) if family == "AxiomNet" else (self.core.actor, self.core.value)
            nn.init.orthogonal_(actor.weight, .01)
            nn.init.zeros_(actor.bias)
            nn.init.orthogonal_(value.weight, 1.)
            nn.init.zeros_(value.bias)
        if gaussian:
            self.log_std = nn.Parameter(torch.full((actions,), -.4))

    def initial(self, batch, device):
        return self.core.initial(batch, device)

    def forward(self, obs, reset, state, trace=False):
        if self.family != "AxiomNet":
            logits, value, state = self.core(obs, reset, state)
            return logits, value, state, None
        z = self.enc(obs).tanh()
        z, state, values = self.core(z, state, reset, trace)
        return self.actor(z), self.value(z).squeeze(-1), state, values

    def macs(self):
        if self.family != "AxiomNet":
            return self.core.cost()["macs"]
        m = self.enc.in_features * self.enc.out_features
        m += self.actor.in_features * self.actor.out_features + self.value.in_features
        return m + sum(block.macs() for block in self.core.blocks)


class Faults:
    """Externally inject per-channel faults and record their actual masks."""
    def __init__(self, task, seed, mild=False):
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 654321]))
        self.ids = np.r_[0:4, 14:24] if task == "bipedal" else np.arange(6)
        self.dropout, self.spike, self.amplitude, self.freeze, self.trigger, self.noise = (
            (.07, .02, 1., 3, .012, .035) if mild else
            (.20, .05, 4., 6, .03, 0.) if task == "bipedal" else (.25, .05, 5., 8, .03, 0.)
        )
        self.remaining = np.zeros(len(self.ids), dtype=int)
        self.last = self.held = None

    def __call__(self, x):
        values = x[self.ids].copy()
        events = np.zeros(3, bool)
        if self.last is None:
            self.last = self.held = values
            return x, events
        drop = self.rng.random(len(values)) < self.dropout
        spike = self.rng.random(len(values)) < self.spike
        start = (self.remaining == 0) & (self.rng.random(len(values)) < self.trigger)
        self.remaining[start] = self.freeze
        self.held = np.where(start, self.last, self.held)
        frozen = self.remaining > 0
        self.remaining -= frozen
        bits = self.rng.integers(0, 2, len(values))
        noise = self.noise * self.rng.standard_normal(len(values))
        altered = np.where(drop, 0., values + noise) + spike * self.amplitude * (2 * bits - 1)
        result = x.copy()
        result[self.ids] = np.where(frozen, self.held, altered)
        self.last = values
        events[:] = (np.any(drop & ~frozen), np.any(spike & ~frozen), np.any(frozen))
        return result, events


class Arena:
    def __init__(self, task, regime="nominal", pressure=False, render=False):
        self.task, self.regime, self.pressure = task, regime, pressure
        kwargs = dict(render_mode="rgb_array") if render else {}
        self.env = gym.make(TASKS[task], **kwargs)
        self.encoding = Observation(self.env.observation_space)
        self.gaussian = isinstance(self.env.action_space, gym.spaces.Box)
        self.actions = int(self.env.action_space.shape[0] if self.gaussian else self.env.action_space.n)
        self.fault = None

    def reset(self, seed):
        if self.task == "lunar":
            env = self.env.unwrapped
            rng = np.random.default_rng(np.random.SeedSequence([seed, 2959]))
            gravity, wind = (-10., 0.)
            if self.pressure:
                gravity, wind = rng.uniform(-11.5, -7.5), rng.uniform(0., 14.)
            elif self.regime in ("heavy_wind", "composite"):
                gravity, wind = (-12.2, 20.)
            # Reset builds the world from these values. Gym's constructor alone
            # rejects the requested -12.2 held-out setting.
            env.gravity = float(gravity)
            env.enable_wind = bool(wind)
            env.wind_power = float(wind)
            env.turbulence_power = 0.
        self.fault = Faults(self.task, seed, self.pressure) if self.pressure or self.regime == "sensor_faults" else None
        obs, _ = self.env.reset(seed=seed)
        if self.task == "lunar":
            # Current Gymnasium reuses the world on some releases.
            self.env.unwrapped.world.gravity = (0., self.env.unwrapped.gravity)
            if abs(self.env.unwrapped.world.gravity[1] - self.env.unwrapped.gravity) > 1e-5:
                raise RuntimeError("LunarLander world gravity differs from protocol")
        return self.observe(obs)

    def observe(self, obs):
        raw = self.encoding(obs)
        inp, events = self.fault(raw) if self.fault else (raw, np.zeros(3, bool))
        return inp, events, raw

    def step(self, action):
        if self.regime == "weak_leg":
            action = np.array(action, dtype=np.float32, copy=True)
            action[:2] *= .7
        if self.regime == "composite" and action == 1:
            # Single-threaded step. Halve the actual left-engine impulse in the upstream simulator.
            power = lunar_sim.SIDE_ENGINE_POWER
            lunar_sim.SIDE_ENGINE_POWER = .5 * power
            try:
                values = self.env.step(action)
            finally:
                lunar_sim.SIDE_ENGINE_POWER = power
        else:
            values = self.env.step(action)
        obs, reward, term, trunc, info = values
        return self.observe(obs), reward, term, trunc, info

    def close(self):
        self.env.close()


def log_probability(model, logits, action):
    if model.gaussian:
        logstd = model.log_std.clamp(-4., 1.)
        base = -.5 * ((action - logits) * (-logstd).exp()).square() - logstd - .5 * np.log(2*np.pi)
        log_jacobian = 2. * (np.log(2.) - action - F.softplus(-2. * action))
        return (base - log_jacobian).sum(-1)
    return logits.log_softmax(-1).gather(-1, action[..., None])[..., 0]


class Rollout:
    def __init__(self, args, policy):
        self.arenas = [Arena(args.task, pressure=args.task == "lunar") for _ in range(args.envs)]
        self.n, self.seed, self.policy = args.envs, args.seed, policy
        self.episodes = np.zeros(self.n, dtype=int)
        self.action_history = [[] for _ in range(self.n)]
        self.obs = np.stack([self.restart(i) for i in range(self.n)])
        self.state = policy.initial(self.n, "cpu")
        self.cut = np.ones(self.n, dtype=bool)
        self.rewards = np.zeros(self.n)
        self.scale = .01 if args.task != "repeat" else 1.

    def restart(self, i):
        obs, _, _ = self.arenas[i].reset(episode_seed(self.seed, i, int(self.episodes[i])))
        self.episodes[i] += 1
        self.action_history[i] = []
        return obs

    @torch.no_grad()
    def collect(self, rng):
        obs = np.empty((self.n, HORIZON, self.obs.shape[1]), np.float32)
        reset = np.empty((self.n, HORIZON), bool)
        ended = np.empty_like(reset)
        reward = np.empty_like(ended, dtype=np.float32)
        value, old, actions, finished = [], [], [], []
        initial = self.state
        for t in range(HORIZON):
            obs[:, t] = self.obs
            reset[:, t] = self.cut
            logits, critic, self.state, _ = self.policy(torch.from_numpy(self.obs[:, None]),
                                                        torch.from_numpy(self.cut[:, None]), self.state)
            logits = logits[:, 0]
            if self.policy.gaussian:
                raw = logits + self.policy.log_std.exp() * torch.randn(logits.shape, generator=rng)
                actual = raw.tanh().numpy()
            else:
                raw = torch.multinomial(logits.softmax(-1), 1, generator=rng)[:, 0]
                actual = raw.numpy()
            actions.append(raw)
            old.append(log_probability(self.policy, logits, raw))
            value.append(critic[:, 0].numpy())
            timeout, terminal_observations = [], []
            for i, (arena, action) in enumerate(zip(self.arenas, actual)):
                self.action_history[i].append(action.tolist())
                (x, _, _), r, term, trunc, _ = arena.step(action)
                reward[i, t] = r * self.scale
                self.rewards[i] += r
                ended[i, t] = term or trunc
                if ended[i, t]:
                    finished.append(float(self.rewards[i]))
                    self.rewards[i] = 0.
                    if trunc and not term and self.scale < 1.:
                        timeout.append(i)
                        terminal_observations.append(x)
                    self.obs[i] = self.restart(i)
                else:
                    self.obs[i] = x
            if timeout:
                _, boot, _, _ = self.policy(torch.from_numpy(np.stack(terminal_observations)[:, None]),
                                           torch.zeros(len(timeout), 1, dtype=torch.bool),
                                           tuple(s[timeout] for s in self.state))
                reward[timeout, t] += .99 * boot[:, 0].numpy()
            self.cut = ended[:, t].copy()
        _, boot, _, _ = self.policy(torch.from_numpy(self.obs[:, None]),
                                   torch.from_numpy(self.cut[:, None]), self.state)
        values = np.stack(value, 1)
        adv = np.empty_like(reward)
        carry, after = 0., boot[:, 0].numpy()
        for t in reversed(range(HORIZON)):
            alive = ~ended[:, t]
            residual = reward[:, t] + .99 * after * alive - values[:, t]
            carry = residual + .99 * .95 * carry * alive
            adv[:, t] = carry
            after = values[:, t]
        return (torch.from_numpy(obs), torch.from_numpy(reset), torch.stack(actions, 1),
                torch.stack(old, 1), torch.from_numpy(adv), torch.from_numpy(adv + values)), initial, finished

    def snapshot(self):
        return dict(state=self.state, cut=self.cut.tolist(), episodes=self.episodes.tolist(),
                    actions=self.action_history, rewards=self.rewards.tolist(), obs=self.obs.tolist())

    def restore(self, snapshot):
        self.episodes = np.array(snapshot["episodes"], dtype=int)
        self.state = snapshot["state"]
        self.cut = np.array(snapshot["cut"], dtype=bool)
        self.rewards = np.array(snapshot["rewards"])
        self.action_history = snapshot["actions"]
        for i, arena in enumerate(self.arenas):
            observed, _, _ = arena.reset(episode_seed(self.seed, i, int(self.episodes[i]) - 1))
            for action in self.action_history[i]:
                if self.policy.gaussian:
                    action = np.asarray(action, dtype=np.float32)
                (observed, _, _), _, term, trunc, _ = arena.step(action)
                if term or trunc:
                    raise RuntimeError("Resumed arena replay ended before the saved state")
            self.obs[i] = observed
        if not np.array_equal(self.obs, np.asarray(snapshot["obs"], dtype=np.float32)):
            raise RuntimeError("Resumed simulator observations differ from the saved state")

    def close(self):
        for env in self.arenas:
            env.close()


class Updater:
    def __init__(self, model, device, graph):
        self.model, self.device = model, device
        self.lr = torch.tensor(.0003, device=device)
        self.opt = torch.optim.Adam(model.parameters(), lr=self.lr, eps=1e-5, fused=device == "cuda", capturable=device == "cuda")
        self.graph = None
        self.use_graph = graph and device == "cuda"
        self.warm = 0

    def step(self, obs, reset, action, old, adv, target, *state):
        self.opt.zero_grad(set_to_none=True)
        logits, value, _, _ = self.model(obs, reset, state)
        ratio = (log_probability(self.model, logits, action) - old).exp()
        ppo = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean()
        if self.model.gaussian:
            entropy = (self.model.log_std.clamp(-4., 1.) + .5 * np.log(2*np.pi*np.e)).sum()
        else:
            entropy = -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1).mean()
        loss = ppo + .5 * F.mse_loss(value, target) - .01 * entropy
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), .5)
        self.opt.step()
        return loss.detach()

    def __call__(self, *args):
        if not self.use_graph or self.warm < 3:
            self.warm += 1
            return self.step(*args)
        if self.graph is None:
            self.inputs = tuple(x.clone() for x in args)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.loss = self.step(*self.inputs)
        else:
            for dst, src in zip(self.inputs, args):
                dst.copy_(src)
        self.graph.replay()
        return self.loss


def policy_for(task, family):
    arena = Arena(task)
    try:
        return Policy(family, len(arena.encoding.continuous), arena.actions, arena.gaussian, task)
    finally:
        arena.close()


def select_archived_sources():
    for dirname in ("omnitopo_v1", "thousand_brains_clean_v1", "thousand_brains_v2_5", "thousand_brains_v2"):
        path = str(ROOT / "runs" / dirname)
        if path not in sys.path:
            sys.path.append(path)


@torch.inference_mode()
def evaluate(args, model, regime, capture=False, episodes=None, guarded=False, persistent=True):
    n = episodes or args.episodes
    arenas = [Arena(args.task, regime, render=capture and i == 0) for i in range(n)]
    scores, done = np.zeros(n), np.zeros(n, bool)
    lengths = np.zeros(n, dtype=int)
    seeds = [90_000_000 + 10_000 * args.seed + i for i in range(n)]
    uniforms = np.stack([np.random.default_rng(s + 131071).random(1601, dtype=np.float32) for s in seeds])
    state = model.initial(n, "cpu")
    if not persistent and model.family != "AxiomNet":
        raise ValueError("Fast-matrix carry ablation requires AxiomNet")
    zero = state[::2] if not persistent else None
    audit, frame_data, frames = [], [], []
    guard = None
    if guarded:
        select_archived_sources()
        from v2_evaluate import guard as build_guard
        guard = build_guard(args.task)
    try:
        current = [arena.reset(s) for arena, s in zip(arenas, seeds)]
        for t in range(1601):
            obs, events, raw = (np.stack(x) for x in zip(*current))
            cut = torch.full((n, 1), t == 0, dtype=torch.bool)
            if zero is not None:
                state = tuple(part for pair in zip(zero, state[1::2]) for part in pair)
            pre = state
            if guard is not None:
                obs, _ = guard.step(obs, cut[:, 0].numpy())
            logits, _, state, traces = model(torch.from_numpy(obs[:, None]), cut, state,
                                              trace=model.family == "AxiomNet")
            if model.gaussian:
                actions = logits[:, 0].tanh().numpy()
            else:
                probs = logits[:, 0].softmax(-1).numpy()
                actions = np.minimum((uniforms[:, t, None] > probs.cumsum(-1)).sum(-1), probs.shape[-1]-1)
            if traces is not None and regime == "sensor_faults" and persistent:
                same_state = torch.from_numpy(raw[:, None])
                _, _, _, clean = model(same_state, cut, pre, trace=True)
                active = ~done
                audit.append((traces[:, 0].numpy()[active], clean[:, 0].numpy()[active], events[active]))
            for i, arena in enumerate(arenas):
                if done[i]:
                    continue
                current[i], r, term, trunc, _ = arena.step(actions[i])
                scores[i] += r
                lengths[i] += 1
                done[i] = term or trunc
                if capture and i == 0 and (t % 4 == 0 or done[i]):
                    frames.append(arena.env.render().copy())
                    frame_data.append(dict(step=t + 1, reward=float(scores[i]),
                                           spikes=bool(events[i, 1]),
                                           surprise=float(traces[i, 0, :, :, 0].mean()) if traces is not None else None,
                                           beta=float(traces[i, 0, :, :, 2].mean()) if traces is not None else None))
            if done.all():
                break
        if not done.all():
            raise RuntimeError("Evaluation episodes did not terminate")
    finally:
        for arena in arenas:
            arena.close()
    result = dict(mean=float(scores.mean()), returns=scores.tolist(), lengths=lengths.tolist(), seeds=seeds,
                  success=float((scores >= (300 if args.task == "bipedal" else 200)).mean())
                  if args.task != "repeat" else None)
    if audit:
        result["surprise_audit"] = summarize_gates(audit, model)
    return result, frames, frame_data


def summarize_gates(audit, model):
    observed, counterfactual, events = (np.concatenate(x) for x in zip(*audit))
    spike = events[:, 1]
    clean = ~events.any(axis=1)
    output = {}
    for name, mask in (("spike_steps", spike), ("strict_clean_steps", clean)):
        group = observed[mask]
        pair = counterfactual[mask]
        if not len(group):
            continue
        output[name] = dict(count=len(group), mean=group.mean(0).tolist(),
                            paired_delta=(group - pair).mean(0).tolist(),
                            beta_quantiles=np.quantile(group[..., 2], [.05, .5, .95]).tolist(),
                            beta_hist=np.histogram(group[..., 2], bins=np.linspace(0, 1, 21))[0].tolist())
    coefficients = np.asarray([b.surprise.detach().tolist() for b in model.core.blocks])
    output["coefficients"] = coefficients.tolist()
    if spike.any():
        beta = np.clip(observed[spike, ..., 2].astype(np.float64), 1e-9, 1 - 1e-9)
        logit = np.log(beta) - np.log1p(-beta)
        change = np.log1p(observed[spike, ..., 0]) - np.log1p(counterfactual[spike, ..., 0])
        fixed_surprise_logit = logit - coefficients[..., 1] * change
        fixed_beta = 1 / (1 + np.exp(-fixed_surprise_logit))
        output["spike_steps"]["direct_surprise_beta_delta"] = (beta - fixed_beta).mean(0).tolist()
    return output


def run(args):
    configure(args.seed, args.device, 1)
    if args.family == "OmniTopo":
        select_archived_sources()
    name = f"control-{args.task}-{args.family}-s{args.seed}"
    path = args.cache / (name + "-archived" if args.archived else name)
    with trial_lock(path):
        if not (path / "summary.json").is_file():
            train_and_score(args, name, path)


def train_and_score(args, name, path):
    policy = policy_for(args.task, args.family).eval()
    saved = path / "checkpoint.pt"
    updates = args.updates or (192 if args.task == "repeat" else 513)
    graph_used = args.graph
    result = dict(provenance=provenance(args), parameters=parameters(policy),
                  transitions=updates * HORIZON * args.envs, history=[])
    if args.archived:
        adopted = args.cache.parent / "omnitopo_v1" / f"{args.task}-OmniTopo-1x-s{args.seed}" / "checkpoint.pt"
        policy.core.load_state_dict(torch.load(adopted, map_location="cpu", weights_only=True)["model"])
        result["archived"] = str(adopted)
        result["transitions"] = None
    elif saved.exists():
        ck = torch.load(saved, map_location="cpu", weights_only=True)
        if ck["transitions"] != result["transitions"]:
            raise RuntimeError("PPO checkpoint budget differs from current request")
        policy.load_state_dict(ck["weights"])
        result["history"] = ck["history"]
    else:
        start = time.perf_counter()
        rollout = Rollout(args, policy)
        trained = copy.deepcopy(policy).to(args.device).train()
        if args.device == "cuda" and args.family == "MambaSSM":
            select_archived_sources()

        trainer = Updater(trained, args.device, graph_used)
        rng = torch.Generator().manual_seed(args.seed + 431)
        reorder = torch.Generator().manual_seed(args.seed + 133)
        recent, first_update, prior_elapsed = [], 0, 0.
        resume_file = path / "resume.pt"
        try:
            if resume_file.exists():
                previous = torch.load(resume_file, map_location="cpu", weights_only=True)
                if (previous["transitions"] != result["transitions"] or
                        previous["parameters"] != result["parameters"]):
                    raise RuntimeError("Saved rollout has a different training schedule or model")
                rollout.restore(previous["rollout"])
                first_update, prior_elapsed = previous["update"], previous["elapsed"]
                policy.load_state_dict(previous["weights"])
                trained.load_state_dict(previous["weights"])
                trainer.opt.load_state_dict(previous["optimizer"])
                trainer.opt.param_groups[0]["lr"] = trainer.lr
                rng.set_state(previous["action_rng"])
                reorder.set_state(previous["minibatch_rng"])
                result["history"] = previous["history"]
            for update in range(first_update, updates):
                batch, initial, finished = rollout.collect(rng)
                obs, cut, action, old, adv, target = (x.to(args.device) for x in batch)
                initial = tuple(x.to(args.device) for x in initial)
                adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
                trainer.lr.fill_(.0003 * (1. - .85 * update / updates))
                for _ in range(4):
                    for ids in torch.randperm(args.envs, generator=reorder).split(args.envs // 2):
                        idx = ids.to(args.device)
                        loss = trainer(*(x[idx] for x in (obs, cut, action, old, adv, target, *initial)))
                policy.load_state_dict(trained.state_dict())
                recent.extend(finished)
                if update == 0 or (update + 1) % 16 == 0 or update + 1 == updates:
                    if not torch.isfinite(loss).item():
                        raise FloatingPointError("PPO loss is non-finite")
                    elapsed = prior_elapsed + time.perf_counter() - start
                    steps = (update + 1) * HORIZON * args.envs
                    row = dict(transitions=steps, elapsed=elapsed, mean=float(np.mean(recent)) if recent else None)
                    result["history"].append(row)
                    print(name, update+1, updates, row["mean"], f"{steps/elapsed:.0f} steps/s", flush=True)
                    cache_write(path / "progress.json", result)
                    recent = []
                if (update + 1) % 32 == 0:
                    checkpoint(resume_file, dict(weights=policy.state_dict(), parameters=result["parameters"],
                              transitions=result["transitions"], update=update+1, elapsed=elapsed,
                              history=result["history"], optimizer=trainer.opt.state_dict(),
                              action_rng=rng.get_state(), minibatch_rng=reorder.get_state(),
                              rollout=rollout.snapshot()))
        finally:
            rollout.close()
        checkpoint(saved, dict(weights=policy.state_dict(), history=result["history"], transitions=result["transitions"]))
    regimes = REGIMES[args.task]
    result["regimes"] = {r: evaluate(args, policy, r)[0] for r in regimes}
    if args.archived and args.task == "lunar":
        result["regimes"]["sensor_faults_guarded"] = evaluate(args, policy, "sensor_faults", guarded=True)[0]
    cache_write(path / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=(*FAMILIES, "OmniTopo"), default="AxiomNet")
    parser.add_argument("--task", choices=TASKS, default="bipedal")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache", type=Path, default=Path(".cache/axiomnet_v1"))
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    if args.archived and (args.family != "OmniTopo" or args.task == "bipedal"):
        parser.error("--archived requires LunarLander or RepeatPrevious OmniTopo")
    run(args)
