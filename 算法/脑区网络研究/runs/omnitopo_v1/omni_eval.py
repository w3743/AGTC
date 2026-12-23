"""Paired clean, fault-injected, and frozen-return policy evaluation."""
import gymnasium as gym
import numpy as np
import torch

import public_benchmark as public
from omni_route import Routing
from omni_run import EPISODES
from v2_evaluate import guard


COMPOSITION = (
    {}, dict(gravity=-11.8),
    dict(enable_wind=True, wind_power=19., turbulence_power=0.),
    dict(gravity=-11.8, enable_wind=True, wind_power=19., turbulence_power=0.),
)


def make_env(task, regime=0, suite="standard"):
    if suite == "standard":
        return public.make_env(task, regime)
    if suite == "composition" and task == "lunar":
        return gym.make(public.TASKS[task], **COMPOSITION[regime])
    raise ValueError((task, suite))


class Controller:
    """The same optional BypassGuard front end for every evaluated family."""
    def __init__(self, task, policy, *, guarded=False, curve=None, mode="nnls"):
        self.policy, self.curve, self.mode = policy, curve, mode
        self.guard = guard(task) if guarded else None
        self.routing = None

    def step(self, raw, state, reset):
        if self.guard is not None:
            raw, self.flags = self.guard.step(raw, reset)
        if self.curve is not None:
            if self.routing is None:
                self.routing = Routing(self.curve, len(raw), mode=self.mode)
            raw = self.routing(raw, reset)
        logits, _, state = self.policy(torch.from_numpy(raw[:, None]),
                                       torch.from_numpy(reset[:, None]), state)
        return logits[:, 0].softmax(-1).numpy(), state

    def command(self, actions):
        if self.routing is not None:
            self.routing.commanded[:] = actions

    def weights(self, i):
        alpha = self.routing.alpha[i].copy() if self.routing is not None else np.empty(0)
        if self.mode == "argmax" and alpha.size and alpha.max() > 0:
            pick = int(alpha.argmax())
            alpha[:] = 0.
            alpha[pick] = 1.
        return alpha


@torch.inference_mode()
def evaluate(task, policy, seed, *, regime=0, suite="standard", corrupt=False,
             guarded=False, curve=None, mode="nnls", episodes=EPISODES, trace=False):
    envs = [make_env(task, regime, suite) for _ in range(episodes)]
    encoding = public.Observation(envs[0].observation_space)
    seeds = [90_000_000 + 10_000 * seed + i for i in range(episodes)]
    faults = [public.Faults(task, encoding, s + 654321) for s in seeds] if corrupt else None
    draws = np.stack([np.random.default_rng(s + 131071).random(1001, dtype=np.float32)
                      for s in seeds])
    controller = Controller(task, policy, guarded=guarded, curve=curve, mode=mode)
    state = policy.initial(episodes, "cpu")
    scores = np.zeros(episodes)
    done = np.zeros(episodes, bool)
    crash, timeout, landed = done.copy(), done.copy(), done.copy()
    frames = []
    card_pairs = None
    weight_sum = np.zeros(4)
    simultaneous = ticks = 0
    try:
        obs = np.stack([encoding(env.reset(seed=s)[0]) for env, s in zip(envs, seeds)])
        for t in range(draws.shape[1]):
            raw = np.stack([f(x) for f, x in zip(faults, obs)]) if faults else obs
            p, state = controller.step(raw, state, np.full(len(obs), t == 0, bool))
            actions = np.minimum((draws[:, t, None] > p.cumsum(-1)).sum(-1), p.shape[-1] - 1)
            controller.command(actions)
            if controller.routing is not None:
                alpha = controller.routing.alpha[~done]
                if mode == "argmax":
                    alpha = np.eye(alpha.shape[1])[alpha.argmax(1)] * (alpha.max(1, keepdims=True) > 0)
                weight_sum += alpha.sum(0)
                simultaneous += int(((alpha > .05).sum(1) > 1).sum())
                ticks += len(alpha)
            for i, env in enumerate(envs):
                if done[i]:
                    continue
                o, r, terminal, truncated, _ = env.step(int(actions[i]))
                obs[i] = encoding(o)
                scores[i] += r
                done[i] = terminal or truncated
                timeout[i] = truncated and not terminal
                if task == "lunar" and terminal:
                    crash[i] = env.unwrapped.game_over or abs(o[0]) >= 1.
                    landed[i] = not crash[i] and not env.unwrapped.lander.awake
                if trace and i == 0:
                    status = "crash" if crash[i] else "landed" if landed[i] else "timeout" if timeout[i] else "flying"
                    frames.append([*[round(float(x), 4) for x in o[:8]], int(actions[i]),
                                   round(float(scores[i]), 2), status,
                                   [round(float(x), 3) for x in controller.weights(i)]])
            if done.all():
                break
        if not done.all():
            raise RuntimeError("Evaluation did not finish all paired episodes")
        if task == "cards":
            card_pairs = np.asarray([len(e.unwrapped.deck["face_up_idx"]) // 2 for e in envs])
            card_limit = envs[0].unwrapped.deck.num_cards // 2
    finally:
        for env in envs:
            env.close()
    result = dict(mean=float(scores.mean()), returns=scores.tolist(), seeds=seeds,
                  success=float((scores >= 200).mean()), landed=float(landed.mean()),
                  crash=float(crash.mean()), timeout=float(timeout.mean()))
    if card_pairs is not None:
        result.update(pairs_matched=card_pairs.tolist(), max_pairs=int(card_limit),
                      complete=float((card_pairs == card_limit).mean()))
    if ticks:
        result.update(weights=(weight_sum / ticks).tolist(), joint_weight_fraction=simultaneous / ticks)
    return (result, frames) if trace else result
