"""Lunar continual flight with nominal-calibrated MemoryCurve v2 novelty."""

import argparse
import json
import time

import numpy as np
import torch

import public_benchmark as public
from public_benchmark_tour import CAPACITY as BANKS, MemoryCurve, Routing, TOUR_UPDATES
from clean_model import CAPACITY, CleanPolicy, Economy
from clean_run import (EPISODES, SEEDS, TRAIN, Trainer, atomic_save, case_path, configure,
                       load, make_policy, progress, streams)


class CalibratedCurve(MemoryCurve):
    """Preserve the v2 lifespan gates and calibrate their distance unit on R0."""

    def __init__(self, ticks=TOUR_UPDATES * TRAIN["horizon"]):
        super().__init__()
        self.calibration_ticks = ticks
        self.nominal_samples = []
        self.nominal_spreads = []
        self.novelty_unit = 1.
        self.nominal_distances = None
        self.pause_until = 0

    def distances(self, signatures):
        active, distance = super().distances(signatures)
        return active, distance / self.novelty_unit

    def tick(self, signatures):
        if self.nominal_distances is None and self.clock % TRAIN["horizon"] == 0:
            self.nominal_samples.append(signatures.mean(0).astype(np.float64))
            self.nominal_spreads.append(signatures.std(0) / np.sqrt(len(signatures)))
        winner = super().tick(signatures)
        if self.clock <= self.pause_until:
            self.pending = None
        return winner

    def finish_update(self, winner, samples):
        if self.nominal_distances is not None:
            return super().finish_update(winner, samples)
        if self.clock < self.calibration_ticks:
            return
        # The initial clean reference is causally available at consolidation.
        # Its first eighth contains the synchronized rollout starts.
        start = len(self.nominal_samples) // 8
        reference = np.stack(self.nominal_samples[start:])
        spread = np.median(self.nominal_spreads[start:], axis=0)
        center = np.median(reference, axis=0)
        robust = 1.4826 * np.median(abs(reference - center), axis=0)
        self.scale = np.maximum.reduce((robust, spread, np.full_like(center, .00005)))
        self.banks[0].signature = center
        distances = np.mean(((reference - center) / self.scale) ** 2, axis=1)
        cutoff = max(.25, float(np.quantile(distances, .99)) * 1.15)
        self.novelty_unit = cutoff / 1.12
        self.nominal_distances = dict(samples=len(reference), p50=float(np.median(distances)),
                                      p99=float(np.quantile(distances, .99)), cutoff=cutoff)
        self.pending = None
        self.freeze()

    def snapshot(self):
        return dict(**super().snapshot(), novelty_unit=self.novelty_unit,
                    calibration=self.nominal_distances)

    @classmethod
    def from_snapshot(cls, data):
        curve = super().from_snapshot(data)
        curve.novelty_unit = data["novelty_unit"]
        curve.nominal_distances = data["calibration"]
        return curve


class FlightRouting(Routing):
    def __call__(self, obs, reset, commit=True):
        # Synchronous resets are observable. Give the causal signature time to
        # accumulate evidence before a population-level novelty decision.
        if self.train and commit and reset.mean() >= .75:
            self.curve.pause_until = self.curve.clock + 128
            self.curve.pending = None
        return super().__call__(obs, reset, commit)


class Evaluator:
    def __init__(self, model, curve=None, guard=None):
        self.model = model
        self.routing = FlightRouting(curve) if curve is not None else None
        self.guard = guard
        self.routes = self.changed = None

    def __call__(self, obs, state, start):
        reset = np.full(len(obs), start, dtype=bool)
        if self.guard is not None:
            obs, reason = self.guard.step(obs, reset)
            self.changed = (reason != 0).sum(-1)
        if self.routing is not None:
            obs = self.routing(obs, reset)
        x, cut = torch.from_numpy(obs[:, None]), torch.from_numpy(reset[:, None])
        if isinstance(self.model, CleanPolicy):
            logits, _, state, route = self.model(x, cut, state, diagnostics=True)
            self.routes = route[:, 0].numpy()
        else:
            logits, _, state = self.model(x, cut, state)
        return logits[:, 0].softmax(-1).numpy(), state

    def hud(self, i):
        meta = {}
        if self.routing is not None:
            meta["bank"], meta["retention"], _ = self.routing.hud(i)
        if self.routes is not None:
            meta["routed"] = int((self.routes[i] > 0).sum())
        if self.changed is not None:
            meta["changed"] = int(self.changed[i])
        return meta


def score(model, curve, seed, regime, episodes=EPISODES, **kwargs):
    return public.evaluate("lunar", model, seed, episodes, regime=regime,
                           evaluator=Evaluator(model, curve), **kwargs)


def extend_policy(base):
    extended = make_policy("lunar", capacity=CAPACITY + BANKS - 1)
    with torch.no_grad():
        for key, source in base.state_dict().items():
            target = extended.state_dict()[key]
            target.copy_(source) if source.shape == target.shape else target[:CAPACITY].copy_(source)
        extended.trained.copy_(extended.alive)
    extended.refresh()
    extended.freeze_grad = True
    return extended


def tour(seed, device="cuda", graph=True, smoke=None):
    dest = case_path("lunar", seed)
    if smoke:
        dest = dest / f"smoke-{smoke}"
    if (dest / "tour.json").exists() and (dest / "tour.pt").exists():
        return
    initial, data = load("lunar", seed, dest=dest)
    torch.manual_seed(seed)
    model = extend_policy(initial)
    trainer = Trainer(model, device, graph)
    updates, episodes = (TOUR_UPDATES, EPISODES) if smoke is None else (smoke, 2)
    curve = CalibratedCurve(updates * TRAIN["horizon"])
    economy = Economy(model.capacity, seed + 10)
    economy.usage[:CAPACITY] = data["usage"]
    rngs = streams(seed, 1201, 1301)
    rows, before, after, chronology = [], [], [], []
    frozen_max = 0.
    start = time.perf_counter()
    for regime in range(4):
        before.append(score(model, curve, seed, regime, episodes))
        rollout = public.Rollout("lunar", model, seed + 10, regime)
        routing = FlightRouting(curve, train=True)
        try:
            for k in range(updates):
                update = regime * updates + k + 1
                prev_open, prev_events = curve.open, len(curve.events)
                frozen = model.alive & ~model.trained
                before_step = [p[frozen].detach().clone() for p in model.parameters()]
                row = trainer.step(rollout, rngs, k / updates, update, economy, routing, plastic=False)
                rows.append(row)
                if frozen.any():
                    jump = max(float((p[frozen].detach() - old).abs().max())
                               for p, old in zip(model.parameters(), before_step))
                    frozen_max = max(frozen_max, jump)
                    assert jump == 0., "Consolidated column changed"
                curve.finish_update(routing.winner, routing.samples)
                routing.samples = 0
                chronology.extend(dict(regime=regime, update=update, event=event)
                                  for event in curve.events[prev_events:])
                removed, born = [], []
                for bank in range(1, BANKS):
                    col = CAPACITY + bank - 1
                    if model.alive[col] and (curve.banks[bank] is None or any(
                            e[1] in ("natural_death", "pressure_eviction") and e[2] == bank
                            for e in curve.events[prev_events:])):
                        model.alive[col], model.admit[col], model.bank[col] = False, 0., 0
                        removed.append(col)
                if prev_open != curve.open and curve.open not in (0, None):
                    parent = int(np.where(model.alive[:CAPACITY].numpy(),
                                          economy.usage[:CAPACITY], -np.inf).argmax())
                    col = CAPACITY + curve.open - 1
                    economy.birth(model, parent, col, update, curve.open)
                    born.append(col)
                if prev_open != curve.open or removed or born:
                    model.trained.copy_(model.alive & (model.bank == (-1 if curve.open is None else curve.open)))
                    model.refresh()
                    trainer.clear_moments(list(range(model.capacity)))
                    with torch.inference_mode():
                        rollout.state[0][:, removed + born] = 0
                    trainer.sync()
                if (k + 1) % 16 == 0 or k + 1 == updates:
                    progress(f"tour s{seed} R{regime}", rows, (regime + 1) * updates, start)
                    public.write_json(dest / "tour-progress.json", dict(curves=rows, events=chronology))
        finally:
            rollout.close()
        after.append(score(model, curve, seed, regime, episodes))
    if curve.open is not None:
        curve.freeze()
        chronology.append(dict(regime=3, update=4 * updates, event=curve.events[-1]))
    model.trained.zero_()
    returned = [score(model, curve, seed, regime, episodes) for regime in range(4)]
    atomic_save(dict(model=model.state_dict()), dest / "tour.pt")
    public.write_json(dest / "tour.json", dict(updates=updates, before=before, after=after,
                      returned=returned, events=chronology, structure=economy.events,
                      routing=curve.snapshot(), cost=model.cost(), curves=rows,
                      frozen_max_change=frozen_max))
    print(f"TOUR s{seed} {[round(r['mean'], 3) for r in returned]}", flush=True)


def load_tour(seed):
    model, _ = load("lunar", seed, tour=True)
    data = json.loads((case_path("lunar", seed) / "tour.json").read_text(encoding="utf-8"))
    return model, CalibratedCurve.from_snapshot(data["routing"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--smoke", type=int)
    args = parser.parse_args()
    configure(args.device, not args.no_graph)
    tour(args.seed, args.device, not args.no_graph, args.smoke)
