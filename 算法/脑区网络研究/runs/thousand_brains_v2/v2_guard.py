"""Frozen causal guard with a clean-calibrated kinematic spike veto."""

from dataclasses import replace

import numpy as np

from clean_guard import BypassGuard as CleanGuard, DAMPING, SPIKE
from v2_forward import INTEGRATION, POSITION, VELOCITY


def fit_continuity(tracks, nominal):
    """Use disjoint clean exploratory tracks to measure integration error."""
    errors, contact_errors, innovations = [], [], []
    for track in tracks:
        p = np.diff(track[:, POSITION], axis=0)
        velocity = track[1:, VELOCITY]
        error = abs(p - INTEGRATION * velocity)
        contact = ((track[1:, 6:] > 0) | (track[:-1, 6:] > 0)).any(1)
        errors.append(error[~contact])
        contact_errors.append(error[contact])
        step = np.diff(track, axis=0)
        previous_step = np.vstack((np.zeros_like(step[:1]), step[:-1]))
        previous_step = np.clip(previous_step, -nominal.max_delta, nominal.max_delta)
        innovations.append(abs(step - DAMPING * previous_step))
    residuals = np.concatenate(errors)
    p999 = np.quantile(residuals, .999, axis=0)
    tolerance = np.maximum([.0002, .0002, .0003], 1.15 * p999)
    ground = np.concatenate(contact_errors)
    ground_tolerance = np.maximum(tolerance, 1.5 * np.quantile(ground, .999, axis=0))
    envelope = np.quantile(np.concatenate(innovations), .999, axis=0)
    spike = nominal.spike.copy()
    spike[:5] = np.maximum(spike[:5], 1.6 * envelope[:5])
    return dict(samples=len(residuals) + len(ground), contacts=len(ground), p999=p999.tolist(),
                tolerance=tolerance.tolist(), ground_tolerance=ground_tolerance.tolist(),
                innovation_p999=envelope.tolist(), spike=spike.tolist())


class BypassGuard(CleanGuard):
    def __init__(self, nominal, continuity=None):
        if continuity is not None:
            nominal = replace(nominal, spike=np.asarray(continuity["spike"]))
        super().__init__(nominal)
        self.continuity = None if continuity is None else np.asarray(continuity["tolerance"])
        self.ground = None if continuity is None else np.asarray(continuity["ground_tolerance"])
        self.last_reasons = None

    def step(self, raw, reset):
        previous = None if self.level is None else self.level.copy()
        out, reason = super().step(raw, reset)
        if self.continuity is not None and previous is not None:
            residual = (raw[:, POSITION] - previous[:, POSITION]) - INTEGRATION * raw[:, VELOCITY]
            pos, vel = reason[:, POSITION], reason[:, VELOCITY]
            touch = ((raw[:, 6:] == 1) | (previous[:, 6:] == 1)).any(1)
            tolerance = np.where(touch[:, None], self.ground, self.continuity)
            consistent = abs(residual) <= tolerance
            consistent &= ~reset[:, None] & (self.last_reasons[:, POSITION] == 0)
            consistent &= ((pos == 0) | (pos == SPIKE)) & ((vel == 0) | (vel == SPIKE))
            for channels, flagged in ((POSITION, pos), (VELOCITY, vel)):
                rows, pair = (consistent & (flagged == SPIKE)).nonzero()
                cols = np.asarray(channels)[pair]
                reason[rows, cols] = 0
                out[rows, cols] = raw[rows, cols]
                self.level[rows, cols] = raw[rows, cols]
                self.velocity[rows, cols] = np.clip(raw[rows, cols] - previous[rows, cols],
                                                     -self.c.max_delta[cols], self.c.max_delta[cols])
        self.last_reasons = reason.copy()
        return out, reason
