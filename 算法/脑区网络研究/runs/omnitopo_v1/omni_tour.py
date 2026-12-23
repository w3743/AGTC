"""Paired continual PPO, frozen return, and zero-shot composition."""
import argparse
import time

import numpy as np
import torch

import public_benchmark as public
from clean_run import atomic_save, configure, sha, streams
from omni_eval import evaluate, make_env
from omni_model import parameters
from omni_route import OmniCurve, Routing, SLOTS
from omni_run import CONTROLS, EPISODES, OMNI, SEEDS, TRAIN, Trainer, dest, load, make_policy
from omni_run import read_json, require_pilot
from public_benchmark_tour import TOUR_UPDATES
from v2_forward import PARAMETERS, PREDICTION_MACS
from v2_tour import CommandTap


class TourRollout(public.Rollout):
    def __init__(self, policy, seed, regime, suite):
        if suite == "standard":
            super().__init__("lunar", policy, seed, regime)
            return
        n = TRAIN["envs"]
        self.task, self.policy = "lunar", policy
        self.envs = [make_env("lunar", regime, suite) for _ in range(n)]
        self.encoding = public.Observation(self.envs[0].observation_space)
        self.seed, self.regime = seed, regime
        self.ep = [0] * n
        self.obs = np.stack([self.restart(i) for i in range(n)])
        self.cut = np.ones(n, dtype=bool)
        self.total = np.zeros(n, dtype=np.float64)
        self.state = policy.initial(n, "cpu")


def trainable(model, bank):
    model.requires_grad_(False)
    if bank == 0:
        model.core.requires_grad_(True)
    elif bank is not None:
        model.adapters[str(bank)].requires_grad_(True)


def bits_equal(left, right):
    return torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))


def frozen_state(model, curve):
    weights = {k: v.clone() for k, v in model.state_dict().items()
               if not model.get_parameter(k).requires_grad}
    physics = {i: [w.copy() for w in p.weights()] for i, p in enumerate(curve.predictors)
               if p is not None and i != curve.open}
    return weights, physics


def check_frozen(model, curve, weights, physics):
    current = model.state_dict()
    for key, prior in weights.items():
        if not bits_equal(current[key], prior):
            raise AssertionError(f"Frozen policy parameter changed: {key}")
    for slot, prior in physics.items():
        model = curve.predictors[slot]
        if model is not None and any(not np.array_equal(a.view(np.uint8), b.view(np.uint8))
                                     for a, b in zip(model.weights(), prior)):
            raise AssertionError(f"Frozen predictor parameter changed: {slot}")


@torch.no_grad()
def birth(model, slot, obs, cut, state):
    # Exercise the new bank at a nonzero coefficient, with the other weights held fixed.
    augmented = torch.from_numpy(np.pad(obs, ((0, 0), (0, SLOTS))))[:, None]
    augmented[..., model.core.obs:] = .73
    reset = torch.from_numpy(cut[:, None])
    before = model(augmented, reset, state)
    model.allocate(slot)
    after = model(augmented, reset, state)
    delta = max(float((a - b).abs().max()) for a, b in zip(before[:2], after[:2]))
    if delta != 0.:
        raise AssertionError(f"Nonzero adapter birth jump: {delta}")
    return delta


def tour_folder(family, scale, seed, suite, smoke=False):
    name = suite if not smoke else suite + "-smoke"
    return dest("lunar", family, scale, seed) / name


def checkpoint_source(family, scale, seed, smoke):
    if scale == 1 and family in CONTROLS:
        return public.path_for("lunar", family, seed) / "checkpoint.pt"
    base = dest("lunar", family, scale, seed)
    return (base / "smoke-2" if smoke else base) / "checkpoint.pt"


def run(family, scale, seed, suite, device, graph, smoke=False):
    folder = tour_folder(family, scale, seed, suite, smoke)
    folder.mkdir(parents=True, exist_ok=True)
    source = checkpoint_source(family, scale, seed, smoke)
    checkpoint = folder / "tour.pt"
    result = folder / "tour.json"
    if checkpoint.exists() and result.exists():
        saved = read_json(result)
        if saved["source_sha256"] != sha(source) or saved["checkpoint_sha256"] != sha(checkpoint):
            raise ValueError(f"Tour checkpoint mismatch: {folder}")
        return
    torch.manual_seed(seed)
    model, data = load("lunar", family, scale, seed, source)
    omni = family == OMNI
    updates, episodes = (4, 2) if smoke else (TOUR_UPDATES, EPISODES)
    trained_regimes = range(4 if suite == "standard" else 3)
    rngs = streams(seed, 1201, 1301)
    curve = OmniCurve(seed + 10, updates * TRAIN["horizon"]) if omni else None
    trainer = Trainer(model, device, graph, None if omni else data["optimizer"])
    rows, before, after, events = [], [], [], []
    began = time.perf_counter()
    frozen_checks = 0
    for regime in trained_regimes:
        before.append(evaluate("lunar", model, seed, suite=suite, regime=regime, curve=curve, episodes=episodes))
        rollout = TourRollout(model, seed + 10, regime, suite)
        route = Routing(curve, TRAIN["envs"], train=True) if omni else None
        if route is not None:
            rollout.envs = [CommandTap(env, route.commanded, i) for i, env in enumerate(rollout.envs)]
        try:
            for i in range(updates):
                update = regime * updates + i + 1
                if omni:
                    previous, cursor = curve.open, len(curve.events)
                    snapshot = frozen_state(model, curve)
                if trainer is None:
                    batch, _, returns = rollout.collect(rngs[1], TRAIN["horizon"], route)
                    for _ in range(TRAIN["epochs"]):
                        torch.randperm(len(batch[0]), generator=rngs[0])
                else:
                    returns = trainer.step(rollout, rngs, i / updates, route)
                if omni:
                    check_frozen(model, curve, *snapshot)
                    frozen_checks += 1
                    if not smoke or previous != 0:
                        curve.finish_batch(route.samples)
                    route.samples = 0
                    for event in curve.events[cursor:]:
                        _, kind, slot, *_ = event
                        row = dict(regime=regime, update=update, event=event)
                        if kind in ("natural_death", "pressure_eviction"):
                            del model.adapters[str(slot)]
                            route.clear_slot(slot)
                        elif kind == "recruit":
                            row["birth_max_abs"] = birth(model, slot, rollout.obs, rollout.cut, rollout.state)
                            route.clear_slot(slot)
                        events.append(row)
                    if previous != curve.open:
                        trainable(model, curve.open)
                        trainer = Trainer(model, device, graph) if curve.open is not None else None
                policy_params = parameters(model)
                dynamics = 0 if curve is None else PARAMETERS * sum(p is not None for p in curve.predictors)
                rows.append(dict(update=update, regime=regime, policy_parameters=policy_params,
                                 forward_parameters=dynamics, open_bank=curve.open if omni else None,
                                 orthogonal_rms=curve.orthogonal_rms if omni else None,
                                 mean=float(np.mean(returns)) if returns else None))
                if (i + 1) % 16 == 0 or i + 1 == updates:
                    print(f"{family}-{scale}x s{seed} {suite} R{regime} {i+1}/{updates} "
                          f"return={rows[-1]['mean']} parameters={policy_params + dynamics:,}", flush=True)
                    public.write_json(folder / "progress.json", dict(rows=rows, events=events))
        finally:
            rollout.close()
        after.append(evaluate("lunar", model, seed, suite=suite, regime=regime, curve=curve, episodes=episodes))
    if omni and not smoke and curve.open is not None:
        slot = curve.open
        curve.consolidate()
        if curve.predictors[slot] is None:
            del model.adapters[str(slot)]
        events.append(dict(regime=trained_regimes[-1], update=len(rows), event=curve.events[-1]))
    model.requires_grad_(False)
    returned = {}
    for mode in ("nnls", "argmax") if omni else ("raw",):
        returned[mode] = [evaluate("lunar", model, seed, suite=suite, regime=r, curve=curve,
                                   mode=mode, episodes=episodes) for r in range(4)]
    returned["guarded"] = [evaluate("lunar", model, seed, suite=suite, regime=r, curve=curve,
                                    guarded=True, episodes=episodes) for r in range(4)]
    n_predictors = sum(p is not None for p in curve.predictors) if omni else 0
    atomic_save(dict(model=model.state_dict()), checkpoint)
    public.write_json(result, dict(
        suite=suite, updates=updates, episodes=episodes, before=before, after=after,
        returned=returned, events=events, growth=rows, frozen_checks=frozen_checks,
        curve=curve.snapshot() if curve is not None else None,
        policy_cost=model.cost(), forward_parameters=n_predictors * PARAMETERS,
        forward_macs=n_predictors * PREDICTION_MACS, elapsed=time.perf_counter() - began,
        source_sha256=sha(source), checkpoint_sha256=sha(checkpoint)
    ))


def load_tour(family, scale, seed, suite):
    if family in CONTROLS and scale == 1 and suite == "standard":
        model, _ = public.load("lunar", family, seed)
        ckpt = public.path_for("lunar", family, seed) / "tour.pt"
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        return model, None
    folder = tour_folder(family, scale, seed, suite)
    saved = read_json(folder / "tour.json")
    weights = torch.load(folder / "tour.pt", map_location="cpu", weights_only=True)["model"]
    if saved["checkpoint_sha256"] != sha(folder / "tour.pt"):
        raise ValueError(f"Bad checkpoint hash: {folder}")
    curve = OmniCurve.from_snapshot(saved["curve"]) if saved["curve"] is not None else None
    model = make_policy("lunar", family, scale)
    if curve is not None:
        for i in range(1, SLOTS + 1):
            if curve.predictors[i] is not None:
                model.allocate(i)
    model.load_state_dict(weights)
    return model.eval().requires_grad_(False), curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=(OMNI, *CONTROLS))
    parser.add_argument("scale", type=int, choices=(1, 10))
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("suite", choices=("standard", "composition"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke:
        require_pilot()
    configure(args.device, args.device == "cuda")
    run(args.family, args.scale, args.seed, args.suite, args.device, args.device == "cuda", args.smoke)


if __name__ == "__main__":
    main()
