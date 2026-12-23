"""Four-regime acquisition and frozen sensorimotor return tour."""

import argparse
import time

import gymnasium as gym
import numpy as np
import torch

import public_benchmark as public
from clean_run import configure, progress, streams
from public_benchmark_tour import CAPACITY as BANKS, TOUR_UPDATES
from v2_eval import Evaluator, flight
from v2_forward import FlightRouting, PARAMETERS, PREDICTION_MACS, ResidualCurve
from v2_model import CAPACITY, Economy
from v2_run import EPISODES, SEEDS, TRAIN, Trainer, atomic_save, case_path, load, make_policy, read, require_pilots, sha


class CommandTap(gym.ActionWrapper):
    """Read the policy's command before the env applies any actuator fault."""

    def __init__(self, env, actions, index):
        super().__init__(env)
        self.actions, self.index = actions, index

    def action(self, action):
        self.actions[self.index] = action
        return action


def score(model, curve, seed, regime, episodes):
    return flight(model, seed, regime, evaluator=Evaluator(model, curve), episodes=episodes)


def extend(base):
    model = make_policy("lunar", capacity=CAPACITY + BANKS - 1)
    with torch.no_grad():
        for key, source in base.state_dict().items():
            dest = model.state_dict()[key]
            if source.shape == dest.shape:
                dest.copy_(source)
            else:
                dest[:CAPACITY].copy_(source)
    model.freeze_grad = True
    model.refresh()
    return model


def bank_snapshot(model, curve):
    frozen = model.alive & ~model.trained
    columns = {name: getattr(model, name)[frozen].detach().clone() for name in model.column_names}
    if not model.stem.weight.requires_grad:
        columns.update({name: p.detach().clone() for name, p in model.named_parameters()
                        if name not in model.column_names})
    predictors = {i: [w.copy() for w in p.weights()] for i, p in enumerate(curve.predictors)
                  if p is not None and i != curve.open}
    return frozen, columns, predictors


def assert_frozen(model, curve, frozen, columns, predictors):
    for name, before in columns.items():
        current = model.get_parameter(name)
        if name in model.column_names:
            current = current[frozen]
        assert torch.equal(current, before), f"Consolidated parameter changed: {name}"
    for i, before in predictors.items():
        if curve.predictors[i] is not None:
            assert all(np.array_equal(w, prior) for w, prior in zip(curve.predictors[i].weights(), before))


def enable_banks(model, curve, economy, trainer, routing, rollout, update, events, previous):
    changed = []
    for event in events:
        _, kind, i, *_ = event
        if kind in ("natural_death", "pressure_eviction", "unfinished_retired"):
            col = CAPACITY + i - 1
            model.alive[col], model.admit[col], model.bank[col] = False, 0., 0
            changed.append(col)
        if kind == "recruit":
            col = CAPACITY + i - 1
            parent = int(np.where(model.alive[:CAPACITY].numpy(), economy.usage[:CAPACITY], -np.inf).argmax())
            economy.birth(model, parent, col, update, i)
            changed.append(col)
    if previous == 0 and curve.open != 0:
        trainer.freeze_shared()
    if previous != curve.open or changed:
        model.trained.copy_(model.alive & (model.bank == (-1 if curve.open is None else curve.open)))
        model.refresh()
        trainer.clear_moments(list(range(model.capacity)))
        with torch.inference_mode():
            rollout.state[0][:, changed] = 0.
        routing.ema[:, [col - CAPACITY + 1 for col in changed]] = 0.
        trainer.sync()


def tour(seed, device, graph, smoke=False):
    dest = case_path("lunar", seed)
    if smoke:
        dest = dest / "tour-smoke"
        dest.mkdir(parents=True, exist_ok=True)
    if (dest / "tour.json").exists() and (dest / "tour.pt").exists():
        return
    base, nominal = load("lunar", seed)
    torch.manual_seed(seed)
    model = extend(base)
    trainer = Trainer(model, device, graph)
    economy = Economy(model.capacity, seed + 10)
    economy.usage[:CAPACITY] = nominal["usage"]
    rngs = streams(seed, 1201, 1301)
    updates, episodes = (TOUR_UPDATES, EPISODES) if not smoke else (40, 2)
    # The fit/calibration split is a fixed causal clock. Regime metadata stays
    # in the environment driver and in the labels attached to the audit log.
    curve = ResidualCurve(seed + 10, nominal_ticks=updates * TRAIN["horizon"])
    rows, before, after, chronology = [], [], [], []
    start = time.perf_counter()
    for regime in range(4):
        before.append(score(model, curve, seed, regime, episodes))
        rollout = public.Rollout("lunar", model, seed + 10, regime)
        routing = FlightRouting(curve, TRAIN["envs"], train=True)
        rollout.envs = [CommandTap(env, routing.commanded, i) for i, env in enumerate(rollout.envs)]
        try:
            for k in range(updates):
                update = regime * updates + k + 1
                previous, old_events = curve.open, len(curve.events)
                frozen = bank_snapshot(model, curve)
                row = trainer.step(rollout, rngs, k / updates, update, economy, routing, plastic=False)
                assert_frozen(model, curve, *frozen)
                live = sum(p is not None for p in curve.predictors)
                row.update(regime=regime, bank=previous, winner=curve.winner, predictor_count=live,
                           forward_scores=[float(s) if np.isfinite(s) else None for s in curve.scores],
                           residuals=curve.stats.tolist(), matched_samples=routing.samples)
                rows.append(row)
                curve.finish_batch(routing.samples)
                routing.samples = 0
                events = curve.events[old_events:]
                chronology.extend(dict(regime=regime, update=update, event=event) for event in events)
                enable_banks(model, curve, economy, trainer, routing, rollout, update, events, previous)
                if (k + 1) % 16 == 0 or k + 1 == updates:
                    progress(f"tour v2 s{seed} R{regime}", rows, (regime + 1) * updates, start)
                    public.write_json(dest / "tour-progress.json", dict(curves=rows, events=chronology))
        finally:
            rollout.close()
        after.append(score(model, curve, seed, regime, episodes))
    if curve.open is not None:
        bank = curve.open
        if len(curve.reference) >= 4:
            curve.freeze()
        else:
            curve.retire(bank, "unfinished_retired")
            model.alive[CAPACITY + bank - 1] = False
            model.admit[CAPACITY + bank - 1] = 0.
            model.refresh()
        chronology.append(dict(regime=3, update=4 * updates, event=curve.events[-1]))
    model.trained.zero_()
    returned = [score(model, curve, seed, regime, episodes) for regime in range(4)]
    cost = model.cost()
    predictors = sum(p is not None for p in curve.predictors)
    cost.update(forward_model_each=PARAMETERS, resident_forward_parameters=predictors * PARAMETERS,
                forward_slots=BANKS, full_capacity_parameters=cost["parameters"] + BANKS * PARAMETERS,
                total_parameters=cost["parameters"] + predictors * PARAMETERS,
                resident_forward_macs=predictors * PREDICTION_MACS)
    atomic_save(dict(model=model.state_dict()), dest / "tour.pt")
    public.write_json(dest / "tour.json", dict(updates=updates, before=before, after=after, returned=returned,
                      events=chronology, structure=economy.events, routing=curve.snapshot(), cost=cost,
                      curves=rows, frozen_max_change=0., checkpoint_sha256=sha(dest / "tour.pt")))
    print(f"TOUR s{seed} {[round(r['mean'], 3) for r in returned]}", flush=True)


def load_tour(seed):
    model, _ = load("lunar", seed, filename="tour.pt")
    data = read(case_path("lunar", seed) / "tour.json")
    assert sha(case_path("lunar", seed) / "tour.pt") == data["checkpoint_sha256"]
    model.requires_grad_(False)
    return model, ResidualCurve.from_snapshot(data["routing"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    configure(args.device, args.device == "cuda")
    if not args.smoke:
        require_pilots()
    tour(args.seed, args.device, args.device == "cuda", args.smoke)
