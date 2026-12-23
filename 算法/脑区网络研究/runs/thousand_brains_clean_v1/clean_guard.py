"""Clean-calibrated, frozen, causal sensor bypass for test-time use."""

from dataclasses import dataclass, fields

import numpy as np


NONFINITE, SPIKE, DROPOUT, HOLD = 1, 2, 4, 8
DAMPING = .55


@dataclass(frozen=True)
class Calibration:
    continuous: np.ndarray
    discrete_like: np.ndarray
    allowed_low: np.ndarray
    allowed_high: np.ndarray
    median: np.ndarray
    value_quantiles: np.ndarray
    value_mad: np.ndarray
    delta_quantiles: np.ndarray
    delta_mad: np.ndarray
    spike: np.ndarray
    dropout: np.ndarray
    hold: np.ndarray
    max_delta: np.ndarray
    samples: int
    episodes: int

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, np.ndarray):
                value.flags.writeable = False

    def export(self):
        return {field.name: np.asarray(getattr(self, field.name)).tolist() for field in fields(self)}

    @classmethod
    def restore(cls, data):
        return cls(**{k: np.asarray(v) if isinstance(v, list) else v for k, v in data.items()})


def fit(trajectories, continuous):
    """Calibrate exclusively from clean episodes. Never cross episode boundaries."""
    x = np.concatenate(trajectories).astype(np.float64)
    deltas = np.concatenate([np.diff(t, axis=0) for t in trajectories]).astype(np.float64)
    value_q = np.quantile(x, [.001, .01, .5, .99, .999], axis=0)
    delta_q = np.quantile(abs(deltas), [.5, .95, .99, .999], axis=0)
    median = value_q[2]
    value_mad = 1.4826 * np.median(abs(x - median), axis=0)
    delta_mad = 1.4826 * np.median(abs(deltas - np.median(deltas, axis=0)), axis=0)
    span = value_q[-1] - value_q[0]
    low, high = x.min(axis=0), x.max(axis=0)
    discrete = (low == high) | ((low == 0) & (high == 1) & ((x == 0) | (x == 1)).all(axis=0))
    spike = np.maximum.reduce((2.5 * delta_q[-1], 10 * delta_mad, .28 * span,
                               np.full_like(median, .0001)))
    dropout = np.maximum.reduce((1.5 * delta_q[-2], 4 * delta_mad, .04 * span,
                                 np.full_like(median, .0001)))
    holds = np.full(x.shape[1], 4, dtype=int)
    for ch in np.flatnonzero(np.asarray(continuous) & ~discrete):
        run = 0
        zero_entries = []
        for traj in trajectories:
            change = np.flatnonzero(np.r_[True, traj[1:, ch] != traj[:-1, ch], True])
            run = max(run, int(np.diff(change).max()) - 1)
            prior = traj[:-1, ch][(traj[1:, ch] == 0) & (traj[:-1, ch] != 0)]
            zero_entries.extend(abs(prior))
        if zero_entries:
            dropout[ch] = max(dropout[ch], 1.75 * float(np.quantile(zero_entries, .999)))
        holds[ch] = max(4, run + 2)
    limit = np.maximum.reduce((1.25 * delta_q[-1], 5 * delta_mad, np.full_like(median, .0001)))
    return Calibration(np.array(continuous, dtype=bool), discrete, low, high, median,
                       value_q, value_mad, delta_q, delta_mad, spike, dropout, holds,
                       limit, len(x), len(trajectories))


class BypassGuard:
    def __init__(self, calibration):
        self.c = calibration
        self.level = self.velocity = self.prev_raw = self.holds = None

    def step(self, raw, reset):
        c = self.c
        if self.level is None:
            self.level = np.broadcast_to(c.median, raw.shape).copy()
            self.velocity = np.zeros_like(self.level)
            self.prev_raw = np.full_like(raw, np.nan)
            self.holds = np.zeros_like(raw, dtype=np.int32)
            reset = np.ones(len(raw), dtype=bool)
        reset = reset[:, None]
        prev = np.where(reset, c.median, self.level)
        v = np.where(reset, 0., self.velocity)
        delta = DAMPING * v
        extrapolated = prev + delta
        hold = np.where(~reset & (raw == self.prev_raw), self.holds + 1, 0)
        continuous = c.continuous & ~c.discrete_like
        eligible = np.isfinite(raw) & c.continuous
        discrete = c.continuous & c.discrete_like
        extreme = abs(raw - extrapolated) > c.spike + reset * (c.value_quantiles[-1] - c.value_quantiles[0])
        invalid = (raw != c.allowed_low) & (raw != c.allowed_high)
        spike = eligible & ((continuous & extreme) | (discrete & invalid))
        dropout = eligible & continuous & ~reset & (raw == 0) & (abs(extrapolated) > c.dropout)
        stuck = eligible & continuous & (hold >= c.hold)
        reason = ((~np.isfinite(raw) & c.continuous).astype(np.uint8) * NONFINITE
                  | spike.astype(np.uint8) * SPIKE | dropout.astype(np.uint8) * DROPOUT
                  | stuck.astype(np.uint8) * HOLD)
        # A valid reset sample passes unchanged. For binary/constant signals,
        # fall back to the last valid symbol (the modal endpoint at reset).
        endpoint = np.where(c.median - c.allowed_low <= c.allowed_high - c.median,
                            c.allowed_low, c.allowed_high)
        substitute = np.where(discrete, np.where(reset, endpoint, prev), extrapolated)
        out = raw.copy()
        fault = reason != 0
        out[fault] = substitute[fault]
        observed_v = np.clip(out - prev, -c.max_delta, c.max_delta)
        self.velocity = np.where(discrete | reset, 0., np.where(fault, delta, observed_v))
        self.level = out.astype(np.float64)
        self.prev_raw, self.holds = raw.copy(), hold
        return out, reason
