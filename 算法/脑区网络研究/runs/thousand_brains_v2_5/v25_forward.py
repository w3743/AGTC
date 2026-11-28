"""Causal, action-conditioned calibration and selection for MemoryCurve v2."""

import numpy as np

from public_benchmark_tour import MemoryCurve, MIN_AGE
from v2_forward import (CAPACITY, INTEGRATION, PARAMETERS, POSITION, PREDICTION_MACS,
                        SCALE, VELOCITY, WARMUP, ResidualCurve as V2Curve,
                        features)


ACTIONS = 4
SPREAD_FLOOR = np.array([.022, .022, .042, .018, .018, .034])
POOL_MIN = .9
FLIGHT_MIN = 2.5


def fit_calibration(samples, raw):
    """Calibrate each action independently for pooled and single-flight windows."""
    out = []
    for windows, ticks in zip(samples, raw):
        ref = np.concatenate(windows)
        residual = np.concatenate(ticks)
        center = np.median(ref[:, :6], axis=0)
        spread = np.maximum(1.4826 * np.median(abs(ref[:, :6] - center), axis=0), SPREAD_FLOOR)
        distances = np.mean(((ref[:, :6] - center) / spread)**2, axis=-1)
        mean_error, p99_error = float(residual.mean()), float(np.quantile(residual, .99))
        ratio = abs(ref[:, 6] - mean_error) / max(.015, p99_error - mean_error)
        out.append(dict(center=center.tolist(), spread=spread.tolist(),
                        cutoff=max(1., 1.15 * float(np.quantile(distances, .99))),
                        mean_error=mean_error, p99_error=p99_error,
                        residual_cutoff=max(.08, 1.15 * float(np.quantile(ratio, .99))),
                        windows=len(ref), residual_samples=len(residual)))
    return out


def calibration_arrays(calibration):
    return tuple(np.asarray([a[key] for a in calibration]) for key in
                 ("center", "spread", "cutoff", "mean_error", "p99_error", "residual_cutoff"))


def action_distances(stats, calibration):
    center, spread, cutoff, mean, p99, residual_cutoff = calibration
    shape = np.mean(((stats[..., :6] - center) / spread)**2, axis=-1) / cutoff
    energy = abs(stats[..., 6] - mean) / np.maximum(.015, p99 - mean) / residual_cutoff
    return np.maximum(shape, energy)


class ResidualCurve(V2Curve):
    def __init__(self, seed=0, nominal_ticks=4096):
        super().__init__(seed, nominal_ticks)
        self.stats = np.zeros((CAPACITY, ACTIONS, 7), np.float32)
        self.flight_reference = []
        self.raw_reference = []
        self.normalized = np.zeros((CAPACITY, ACTIONS))
        self.route_calibration = [None] * CAPACITY

    def calibrate_open(self):
        if len(self.reference) < 4:
            raise RuntimeError(f"Insufficient causal calibration frames for bank {self.open}")
        pooled = [[row[a:a + 1] for row in self.reference] for a in range(ACTIONS)]
        local = [[row[a] for row in self.flight_reference if len(row[a])] for a in range(ACTIONS)]
        raw = [[row[a] for row in self.raw_reference if len(row[a])] for a in range(ACTIONS)]
        if any(not rows for rows in (*raw, *local)):
            raise RuntimeError(f"Missing commanded-action samples for bank {self.open}")
        self.calibration[self.open] = dict(pool=fit_calibration(pooled, raw),
                                           flight=fit_calibration(local, raw))
        self.refresh_calibration(self.open)
        self.reference.clear()
        self.flight_reference.clear()
        self.raw_reference.clear()

    def refresh_calibration(self, index):
        self.route_calibration[index] = {k: calibration_arrays(v)
                                         for k, v in self.calibration[index].items()}

    def retire(self, index, kind):
        super().retire(index, kind)
        self.route_calibration[index] = None

    def observe(self, residuals, actions, x, target, resetting, flight_stats, flight_counts):
        if resetting:
            self.pause_until = max(self.pause_until, self.clock + 96)
            self.pending = None
            self.stats.fill(0.)
            self.evidence.fill(0.)
        active = [i for i, p in enumerate(self.predictors) if p is not None]
        self.evidence *= .985
        for action in range(ACTIONS):
            match = actions == action
            n = int(match.sum())
            if not n:
                continue
            stats = residuals[match][:, active].mean(0)
            alpha = 1. if self.evidence[action] < .05 else min(.2, .01 * n)
            self.stats[active, action] += alpha * (stats - self.stats[active, action])
            self.evidence[action] += n * .015
        available = self.evidence >= POOL_MIN
        self.scores.fill(np.inf)
        self.normalized.fill(0.)
        for index in active:
            ref = self.route_calibration[index]
            if index == self.open or not available.any():
                self.scores[index] = 0. if index == (0 if self.open is None else self.open) else 1.12
            elif ref is not None:
                normalized = action_distances(self.stats[index], ref["pool"])
                self.normalized[index] = normalized
                self.scores[index] = float(normalized[available].max() * 1.12)
        if self.open is not None:
            age = self.clock - self.banks[self.open].start
            stop = self.nominal_ticks - 1024 if self.open == 0 else MIN_AGE - 640
            if age < stop and len(x):
                self.predictors[self.open].fit_step(x, target)
            elif age >= stop + 128:
                self.raw_reference.append([residuals[actions == a, self.open, 6].copy()
                                           for a in range(ACTIONS)])
                if self.clock % 8 == 0 and available.all():
                    self.reference.append(self.stats[self.open].copy())
                    self.flight_reference.append([flight_stats[flight_counts[:, a] >= FLIGHT_MIN, self.open, a].copy()
                                                  for a in range(ACTIONS)])
        self.winner = MemoryCurve.tick(self, np.zeros((1, 1), np.float64))
        if self.clock <= self.pause_until or not available.any():
            self.pending = None

    @classmethod
    def from_snapshot(cls, data):
        curve = super().from_snapshot(data)
        for i, calibration in enumerate(curve.calibration):
            if calibration is not None:
                curve.refresh_calibration(i)
        return curve


class FlightRouting:
    """Score the next observation against the previous commanded action."""

    extra_dim = 1

    def __init__(self, curve, n, train=False):
        self.curve, self.train = curve, train
        self.previous = np.zeros((n, 8), np.float32)
        self.commanded = np.zeros(n, np.intp)
        self.stats = np.zeros((n, CAPACITY, ACTIONS, 7), np.float32)
        self.evidence = np.zeros((n, ACTIONS), np.float32)
        self.count = np.zeros(n, np.int32)
        self.selected = np.zeros(n, np.intp)
        self.focus = np.full(n, -1, np.intp)
        self.scores = np.full((n, CAPACITY), np.inf)
        self.samples = 0

    def clear_slots(self, banks):
        self.stats[:, banks] = 0.
        self.scores[:, banks] = np.inf

    def __call__(self, obs, reset, commit=True):
        stats, evidence = self.stats.copy(), self.evidence * .985
        count = self.count.copy()
        stats[reset], evidence[reset], count[reset] = 0., 0., 0
        valid = ~reset & ~(self.previous[:, 6:] > 0).any(1) & ~(obs[:, 6:] > 0).any(1)
        ids = np.flatnonzero(valid)
        before, after, actions = self.previous[valid], obs[valid], self.commanded[valid]
        x = features(before, actions)
        target = (after[:, VELOCITY] - before[:, VELOCITY]) / SCALE
        residuals = np.zeros((len(x), CAPACITY, 7), np.float32)
        alpha = np.where(evidence[ids, actions] < .05, 1., .16)[:, None]
        for index, predictor in enumerate(self.curve.predictors):
            if predictor is None:
                continue
            delta = predictor.delta(before, x)
            signed = (after[:, VELOCITY] - before[:, VELOCITY] - delta[:, VELOCITY]) / SCALE
            position = (after[:, POSITION] - before[:, POSITION] - delta[:, POSITION]) / (SCALE * INTEGRATION)
            clipped = signed.clip(-4, 4)
            scalar = .5 * ((clipped**2).mean(1) + (position.clip(-4, 4)**2).mean(1))
            values = np.column_stack((clipped, clipped**2, scalar))
            residuals[:, index] = values
            previous = stats[ids, index, actions]
            stats[ids, index, actions] = previous + alpha * (values - previous)
        evidence[ids, actions] += 1.
        count[valid] += 1
        available = (evidence >= FLIGHT_MIN) & (count >= WARMUP)[:, None]
        scores = np.full_like(self.scores, np.inf)
        selected = np.zeros(len(obs), np.intp)
        focus = np.full(len(obs), -1, np.intp)
        warm = np.flatnonzero(available.any(1))
        if len(warm) and self.curve.route_calibration[0] is not None:
            nominal = action_distances(stats[warm, 0], self.curve.route_calibration[0]["flight"])
            focus[warm] = np.where(available[warm], nominal, -np.inf).argmax(1)
            for i, ref in enumerate(self.curve.route_calibration):
                if ref is None:
                    continue
                distance = action_distances(stats[warm, i], ref["flight"])
                worst = np.where(available[warm], distance, -np.inf).max(1)
                scores[warm, i] = .65 * distance[np.arange(len(warm)), focus[warm]] + .35 * worst
            selected[warm] = scores[warm].argmin(1)
        if self.train and self.curve.open is not None:
            selected[count > 0] = self.curve.open
        if commit:
            self.previous[:] = obs
            self.stats, self.evidence, self.count = stats, evidence, count
            self.selected, self.focus, self.scores = selected, focus, scores
            if self.train:
                self.samples += int((selected == self.curve.open).sum())
                self.curve.observe(residuals, actions, x, target, reset.mean() >= .75, stats, evidence)
        return np.column_stack((obs, selected.astype(np.float32)))

    def terminal(self, obs, ids):
        return np.column_stack((obs, self.selected[ids].astype(np.float32)))

    def hud(self, i):
        index = int(self.selected[i])
        bank = self.curve.banks[index]
        return dict(bank=index, retention=1. if index == 0 or bank is None else float(bank.retention()),
                    action_focus=int(self.focus[i]))
