"""Paired Lunar evaluator exposing the actual sampled command to the router."""

import numpy as np
import torch

import public_benchmark as public
from v2_forward import CAPACITY, FlightRouting
from v2_run import EPISODES


class Evaluator:
    def __init__(self, model, curve=None, guard=None):
        self.model, self.curve, self.guard = model, curve, guard
        self.routing = self.changed = self.routes = None
        self.bank_ticks = np.zeros(CAPACITY, dtype=np.int64)

    def __call__(self, obs, state, start):
        reset = np.full(len(obs), start, dtype=bool)
        if self.guard is not None:
            obs, reason = self.guard.step(obs, reset)
            self.changed = (reason != 0).sum(-1)
        if self.curve is not None:
            if start:
                self.routing = FlightRouting(self.curve, len(obs))
            obs = self.routing(obs, reset)
        x, cut = torch.from_numpy(obs[:, None]), torch.from_numpy(reset[:, None])
        logits, _, state, route = self.model(x, cut, state, diagnostics=True)
        self.routes = route[:, 0].numpy()
        return logits[:, 0].softmax(-1).numpy(), state

    def commanded(self, actions):
        if self.routing is not None:
            self.routing.commanded[:] = actions

    def count_routes(self, live):
        if self.routing is not None:
            self.bank_ticks += np.bincount(self.routing.selected[live], minlength=CAPACITY)

    def hud(self, i):
        meta = self.routing.hud(i) if self.routing is not None else {}
        meta["columns"] = int((self.routes[i] > 0).sum())
        if self.changed is not None:
            meta["guarded_channels"] = int(self.changed[i])
        return meta


@torch.inference_mode()
def flight(policy, seed, regime=0, *, evaluator=None, episodes=EPISODES, corrupt=False, trace=False):
    """Same seeds, sampling, returns and termination as public.evaluate."""
    envs = [public.make_env("lunar", regime) for _ in range(episodes)]
    encoding = public.Observation(envs[0].observation_space)
    seeds = [90_000_000 + 10_000 * seed + i for i in range(episodes)]
    faults = [public.Faults("lunar", encoding, s + 654321) for s in seeds] if corrupt else None
    draws = np.stack([np.random.default_rng(s + 131071).random(1001, dtype=np.float32) for s in seeds])
    state = policy.initial(episodes, "cpu")
    done = np.zeros(episodes, bool)
    crash, timeout, landed = (done.copy() for _ in range(3))
    scores = np.zeros(episodes)
    frames = []
    try:
        obs = np.stack([encoding(env.reset(seed=s)[0]) for env, s in zip(envs, seeds)])
        for t in range(draws.shape[1]):
            raw = np.stack([fault(x) for fault, x in zip(faults, obs)]) if faults else obs
            if evaluator is None:
                x = torch.from_numpy(raw[:, None])
                cut = torch.full((episodes, 1), t == 0, dtype=torch.bool)
                logits, _, state = policy(x, cut, state)
                p = logits[:, 0].softmax(-1).numpy()
            else:
                p, state = evaluator(raw, state, t == 0)
            action = np.minimum((draws[:, t, None] > p.cumsum(-1)).sum(-1), p.shape[-1] - 1)
            if evaluator is not None and hasattr(evaluator, "commanded"):
                evaluator.commanded(action)
                evaluator.count_routes(~done)
            for i, env in enumerate(envs):
                if done[i]:
                    continue
                o, r, term, trunc, _ = env.step(int(action[i]))
                obs[i] = encoding(o)
                scores[i] += r
                crash[i] = term and (env.unwrapped.game_over or abs(o[0]) >= 1.)
                landed[i] = term and not crash[i] and not env.unwrapped.lander.awake
                timeout[i] = trunc and not term
                done[i] = term or trunc
                if trace and i == 0:
                    status = "LANDED" if landed[i] else "CRASHED" if crash[i] else "TIMEOUT" if timeout[i] else "FLYING"
                    meta = evaluator.hud(0) if evaluator is not None else {}
                    frames.append([*np.round(o, 5).astype(float).tolist(), int(action[i]), round(float(r), 3),
                                   round(float(scores[i]), 3), status, meta])
            if done.all():
                break
        if not done.all():
            raise RuntimeError("Incomplete paired flight")
    finally:
        for env in envs:
            env.close()
    stats = dict(mean=float(scores.mean()), returns=scores.tolist(), seeds=seeds,
                 success=float((scores >= 200).mean()), landed=float(landed.mean()),
                 crash=float(crash.mean()), timeout=float(timeout.mean()))
    return (stats, frames) if trace else stats
