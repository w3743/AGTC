"""Train the paired four-regime tour with causal, exclusive two-column banks."""

import argparse
import time

import numpy as np
import torch

import public_benchmark as public
from clean_run import configure, progress, streams
from public_benchmark_tour import CAPACITY as BANKS, TOUR_UPDATES
from v2_tour import CommandTap
from v25_eval import Evaluator, flight
from v25_forward import FlightRouting, PARAMETERS, PREDICTION_MACS, ResidualCurve
from v25_model import CAPACITY, SPECIALIST_SIZE, Economy
from v25_run import EPISODES, SEEDS, TRAIN, Trainer, atomic_save, case_path, load, make_policy, read, sha


class TourEconomy(Economy):
    def mitosis(self, model, update, critic_error):
        # MemoryCurve owns the fixed specialist slots.
        return []


def slots(bank):
    start = CAPACITY + SPECIALIST_SIZE * (bank - 1)
    return list(range(start, start + SPECIALIST_SIZE))


def score(model, curve, seed, regime, episodes):
    evaluator = Evaluator(model, curve)
    result = flight(model, seed, regime, evaluator=evaluator, episodes=episodes)
    result.update(bank_ticks=evaluator.bank_ticks.tolist(), focus_ticks=evaluator.focus_counts.tolist(),
                  bank_share=(evaluator.bank_ticks / evaluator.bank_ticks.sum()).tolist(),
                  policy_macs=evaluator.cost())
    return result


@torch.no_grad()
def extend(base):
    model = make_policy("lunar", capacity=CAPACITY + SPECIALIST_SIZE * (BANKS - 1))
    for name, source in base.state_dict().items():
        target = model.state_dict()[name]
        if source.shape == target.shape:
            target.copy_(source)
        else:
            target[:CAPACITY].copy_(source)
    model.freeze_grad = True
    model.refresh()
    return model


def bitwise(tensor):
    return tensor.detach().contiguous().view(torch.uint8).clone()


def bank_snapshot(model, curve):
    frozen = model.alive & ~model.trained
    names = (*model.column_names, "mask", "admit", "bank")
    columns = {name: bitwise(getattr(model, name)[frozen]) for name in names}
    if not model.stem.weight.requires_grad:
        columns.update({name: bitwise(p) for name, p in model.named_parameters()
                        if name not in model.column_names})
    predictors = {i: [w.view(np.uint32).copy() for w in p.weights()]
                  for i, p in enumerate(curve.predictors) if p is not None and i != curve.open}
    return frozen, names, columns, predictors


def assert_frozen(model, curve, frozen, names, columns, predictors):
    for name, before in columns.items():
        current = getattr(model, name)[frozen] if name in names else model.get_parameter(name)
        assert torch.equal(bitwise(current), before), f"Consolidated state changed: {name}"
    for i, before in predictors.items():
        if curve.predictors[i] is not None:
            assert all(np.array_equal(w.view(np.uint32), prior)
                       for w, prior in zip(curve.predictors[i].weights(), before))


@torch.no_grad()
def enable_banks(model, curve, economy, trainer, routing, rollout, update, events, previous, parents):
    changed = []
    for _, kind, bank, *_ in events:
        if kind in ("natural_death", "pressure_eviction", "unfinished_retired"):
            children = slots(bank)
            model.alive[children], model.admit[children], model.bank[children] = False, 0., 0
            with torch.inference_mode():
                rollout.state[0][:, children] = 0.
            changed.append(bank)
        if kind == "recruit":
            children = slots(bank)
            for parent, child in zip(parents, children):
                model.clone_specialist(parent, child, bank)
                assert all(torch.equal(bitwise(getattr(model, name)[parent]),
                                       bitwise(getattr(model, name)[child]))
                           for name in (*model.column_names, "mask"))
            with torch.inference_mode():
                rollout.state[0][:, children] = rollout.state[0][:, parents]
            economy.energy[children] = economy.energy[parents]
            economy.usage[children] = economy.age[children] = 0
            economy.events.append(dict(update=update, kind="specialist_clone", bank=bank,
                                       parents=parents, columns=children))
            changed.append(bank)
    if previous == 0 and curve.open != 0:
        trainer.freeze_shared()
    if previous != curve.open or changed:
        model.trained.copy_(model.alive & (model.bank == (-1 if curve.open is None else curve.open)))
        model.refresh()
        trainer.clear_moments(list(range(model.capacity)))
        routing.clear_slots(changed)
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
    economy = TourEconomy(model.capacity, seed + 10)
    economy.usage[:CAPACITY] = nominal["usage"]
    parents = sorted(np.flatnonzero(base.alive.numpy()).tolist(),
                     key=lambda index: (-nominal["usage"][index], index))[:SPECIALIST_SIZE]
    assert len(parents) == SPECIALIST_SIZE
    rngs = streams(seed, 1201, 1301)
    updates, episodes = (TOUR_UPDATES, EPISODES) if not smoke else (40, 2)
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
                row = trainer.step(rollout, rngs, k / updates, update, economy, routing,
                                   plastic=previous is not None)
                assert_frozen(model, curve, *frozen)
                row.update(regime=regime, bank=previous, winner=curve.winner,
                           forward_scores=[float(s) if np.isfinite(s) else None for s in curve.scores],
                           normalized_by_action=curve.normalized.tolist(), action_evidence=curve.evidence.tolist(),
                           matched_samples=routing.samples,
                           predictor_count=sum(p is not None for p in curve.predictors))
                rows.append(row)
                curve.finish_batch(routing.samples)
                routing.samples = 0
                events = curve.events[old_events:]
                chronology.extend(dict(regime=regime, update=update, event=event) for event in events)
                enable_banks(model, curve, economy, trainer, routing, rollout, update, events, previous, parents)
                if not any(event[1] in ("natural_death", "pressure_eviction", "unfinished_retired") for event in events):
                    assert_frozen(model, curve, *frozen)
                if events:
                    print(f"tour s{seed} R{regime} u{update} {[(e[1], e[2]) for e in events]}", flush=True)
                if (k + 1) % 16 == 0 or k + 1 == updates:
                    progress(f"tour v2.5 s{seed} R{regime}", rows, (regime + 1) * updates, start)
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
            model.alive[slots(bank)] = False
            model.admit[slots(bank)] = 0.
            model.refresh()
        chronology.append(dict(regime=3, update=4 * updates, event=curve.events[-1]))
    model.trained.zero_()
    returned = [score(model, curve, seed, regime, episodes) for regime in range(4)]
    cost = model.cost()
    predictors = sum(p is not None for p in curve.predictors)
    cost.update(forward_model_each=PARAMETERS, resident_forward_parameters=predictors * PARAMETERS,
                forward_slots=BANKS, full_capacity_parameters=cost["parameters"] + BANKS * PARAMETERS,
                total_parameters=cost["parameters"] + predictors * PARAMETERS,
                live_parameters=cost["active_parameters"] + predictors * PARAMETERS,
                resident_forward_macs_per_valid_tick=predictors * PREDICTION_MACS)
    atomic_save(dict(model=model.state_dict()), dest / "tour.pt")
    public.write_json(dest / "tour.json", dict(updates=updates, before=before, after=after, returned=returned,
                      events=chronology, structure=economy.events, routing=curve.snapshot(), cost=cost,
                      curves=rows, freeze_bitwise_checks=len(rows) * 2, frozen_max_change=0.,
                      checkpoint_sha256=sha(dest / "tour.pt")))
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
    tour(args.seed, args.device, args.device == "cuda", args.smoke)
