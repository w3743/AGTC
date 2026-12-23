"""Causal forward residuals, bounded NNLS, and the v2 memory lifecycle."""
from itertools import product

import numpy as np

from public_benchmark_tour import CAPACITY, MemoryCurve
from v2_forward import features, ForwardModel, ResidualCurve, SCALE, VELOCITY, WARMUP


SLOTS = CAPACITY - 1
ALPHA_MAX = 1.25
L1 = .0001


def bounded_nnls(gram, cross, start=None, l1=L1):
    """Solve the strictly convex box QP from EMA sufficient statistics."""
    n, k = cross.shape
    x = np.zeros_like(cross) if start is None else start.copy()
    if k == 0:
        return x
    g = gram.copy()
    g[:, np.arange(k), np.arange(k)] += 1e-8
    target = cross - l1 / 2
    diag = g.diagonal(axis1=-2, axis2=-1)
    if k == 1:
        return np.clip(target / diag, 0., ALPHA_MAX)

    def stationary(residual, weights):
        return ((abs(residual) <= 2e-7)
                | ((weights == 0) & (residual >= 0))
                | ((weights == ALPHA_MAX) & (residual <= 0))).all(1)

    for _ in range(10):
        for j in range(k):
            reduced = target[:, j] - np.einsum("bi,bi->b", g[:, j], x)
            x[:, j] = np.clip(x[:, j] + reduced / diag[:, j], 0., ALPHA_MAX)
        residual = np.einsum("bij,bj->bi", g, x) - target
        good = stationary(residual, x)
        if good.all():
            return x

    # Joint free-coordinate solve handles correlated or duplicated physics bases.
    # With at most four columns the fallback considers at most 81 active sets.
    remaining = np.flatnonzero(~good)
    for status in product((0, 1, 2), repeat=k):
        h, b = g[remaining], target[remaining]
        trial = np.zeros_like(b)
        fixed = np.flatnonzero(np.asarray(status) == 2)
        free = np.flatnonzero(np.asarray(status) == 1)
        trial[:, fixed] = ALPHA_MAX
        if free.size:
            rhs = b[:, free] - ALPHA_MAX * h[:, free][:, :, fixed].sum(-1)
            trial[:, free] = np.linalg.solve(h[:, free][:, :, free], rhs[..., None])[..., 0]
        feasible = ((trial >= -1e-9) & (trial <= ALPHA_MAX + 1e-9)).all(1)
        trial = np.clip(trial, 0., ALPHA_MAX)
        accepted = feasible & stationary(np.einsum("bij,bj->bi", h, trial) - b, trial)
        x[remaining[accepted]] = trial[accepted]
        remaining = remaining[~accepted]
        if not remaining.size:
            return x
    raise ArithmeticError("Bounded NNLS failed the KKT check")


class ResidualModel(ForwardModel):
    """The trainable weights predict delta acceleration relative to pinned f0."""
    def __init__(self, rng, nominal):
        super().__init__(rng)
        self.nominal = nominal

    def residual(self, x):
        return super().acceleration(x)

    def acceleration(self, x):
        return self.nominal.acceleration(x) + self.residual(x)

    def fit_step(self, x, target, lr=.045):
        super().fit_step(x, target - self.nominal.acceleration(x), lr)


class NoveltyWindow:
    """Action-stratified moments to test what the known residual span explains."""
    def __init__(self):
        self.mean = np.zeros((4, 3, CAPACITY))
        self.second = np.zeros((4, 3, CAPACITY, CAPACITY))

    def observe(self, residual, delta, actions, evidence, reset, live, reference):
        if reset:
            self.mean.fill(0.)
            self.second.fill(0.)
        values = np.concatenate((delta, residual[..., None]), axis=-1).clip(-4, 4)
        for action in range(4):
            group = values[actions == action]
            if not len(group):
                continue
            fraction = 1. if evidence[action] * .985 < .05 else min(.2, .01 * len(group))
            self.mean[action] += fraction * (group.mean(0) - self.mean[action])
            second = np.einsum("nci,ncj->cij", group, group) / len(group)
            self.second[action] += fraction * (second - self.second[action])
        evidence = evidence * .985 + np.bincount(actions, minlength=4) * .015
        ready = evidence >= .9
        if not ready.any() or not len(live) or reference is None:
            return None, None
        second = self.second[ready]
        summed = second.sum(axis=(0, 1))
        gram = summed[np.ix_(live, live)]
        cross = summed[live, -1]
        alpha = bounded_nnls(gram[None], cross[None])[0]
        # Residual mean and residual energy, in the archived v2 calibration units.
        projection = np.zeros(CAPACITY)
        projection[live], projection[-1] = -alpha, 1.
        mean = self.mean[ready] @ projection
        mse = np.maximum(0., np.einsum("i,acij,j->ac", projection, second, projection))
        error = np.concatenate((mean, mse), axis=-1)
        score = ((error - np.asarray(reference["center"])[ready])
                 / np.asarray(reference["spread"])[ready]) ** 2
        distance = float(score.mean(-1).max() * 1.12 / reference["cutoff"])
        winner = int(live[alpha.argmax()]) + 1 if alpha.max() > .05 else None
        return (winner if distance <= 1.12 else None), float(np.sqrt(mse.mean()))


class OmniCurve(ResidualCurve):
    def __init__(self, seed=0, nominal_ticks=4096):
        super().__init__(seed, nominal_ticks)
        self.window = NoveltyWindow()
        self.explained = None
        self.orthogonal_rms = None

    def distances(self, signatures):
        ids, distances = super().distances(signatures)
        if self.open is None and self.explained is not None:
            distances[0, ids == self.explained] = np.minimum(
                distances[0, ids == self.explained], 1.05
            )
        return ids, distances

    def consolidate(self):
        if self.open is not None:
            self.freeze() if len(self.reference) >= 4 else self.retire(self.open, "unfinished_retired")

    def retire(self, index, kind):
        was_open = index == self.open
        super().retire(index, kind)
        self.window = NoveltyWindow()
        self.explained, self.orthogonal_rms = None, None
        if was_open:
            self.reference.clear()

    def observe(self, errors, actions, x, target, resetting, delta):
        slots = self.live()
        self.explained, self.orthogonal_rms = self.window.observe(
            errors[:, 0], delta, actions, np.zeros(4) if resetting else self.evidence,
            resetting, slots, self.calibration[0]
        )
        super().observe(errors, actions, x, target, resetting)

    def live(self):
        return np.asarray([i - 1 for i, p in enumerate(self.predictors)
                           if i and p is not None and self.banks[i].frozen], dtype=np.intp)

    def finish_batch(self, samples):
        previous = self.open
        if previous == 0:
            if self.clock >= self.nominal_ticks:
                self.freeze()
        elif previous is None or len(self.reference) >= 4:
            MemoryCurve.finish_update(self, self.winner, samples)
        else:
            bank = self.banks[previous]
            bank.ppo_samples += samples
            if samples:
                bank.ppo_tick = self.clock
        if previous != self.open and self.open is not None:
            self.predictors[self.open] = ResidualModel(self.rng, self.predictors[0])
            self.window = NoveltyWindow()

    @classmethod
    def from_snapshot(cls, data):
        curve = super().from_snapshot(data)
        for index, model in enumerate(curve.predictors[1:], 1):
            if model is not None:
                residual = ResidualModel(curve.rng, curve.predictors[0])
                residual.first, residual.bias, residual.last, residual.offset = model.weights()
                curve.predictors[index] = residual
        return curve


class Routing:
    """One causal EMA of the NNLS objective per flight, reset per episode."""
    extra_dim = SLOTS

    def __init__(self, curve, batch, train=False, mode="nnls"):
        self.curve, self.train, self.mode = curve, train, mode
        self.previous = np.zeros((batch, 8), np.float32)
        self.commanded = np.zeros(batch, np.intp)
        self.gram = np.zeros((batch, SLOTS, SLOTS))
        self.cross = np.zeros((batch, SLOTS))
        self.alpha = np.zeros((batch, SLOTS))
        self.count = np.zeros(batch, np.int32)
        self.samples = 0

    def inputs(self, obs, reset, ids, commit):
        curve = self.curve
        before = self.previous[ids]
        valid = ~reset & ~(before[:, 6:] > 0).any(1) & ~(obs[:, 6:] > 0).any(1)
        actions = self.commanded[ids][valid]
        x = features(before[valid], actions)
        target = (obs[valid][:, VELOCITY] - before[valid][:, VELOCITY]) / SCALE
        error = target - curve.predictors[0].acceleration(x)
        delta = np.zeros((len(x), 3, SLOTS), np.float32)
        for i, model in enumerate(curve.predictors[1:]):
            if model is not None:
                delta[:, :, i] = model.residual(x)
        count = self.count[ids].copy()
        count[reset] = 0
        count[valid] += 1
        gram, cross = self.gram[ids].copy(), self.cross[ids].copy()
        gram[reset], cross[reset] = 0., 0.
        live = curve.live()
        alpha = np.zeros((len(ids), SLOTS))
        if len(live):
            d = delta.astype(np.float64)
            gram[valid] = .95 * gram[valid] + .05 * np.einsum("nci,ncj->nij", d, d)
            bias = np.asarray(curve.calibration[0]["center"])[actions, :3]
            aligned = error - bias
            cross[valid] = .95 * cross[valid] + .05 * np.einsum("nci,nc->ni", d, aligned)
            ready = (count >= WARMUP) & ~reset
            if ready.any():
                selected = np.ix_(ready, live)
                alpha[selected] = bounded_nnls(
                    gram[np.ix_(ready, live, live)], cross[selected], self.alpha[ids][selected]
                )
        if commit:
            self.previous[ids] = obs
            self.count[ids], self.gram[ids], self.cross[ids] = count, gram, cross
            self.alpha[ids] = alpha
            if self.train:
                errors = np.zeros((len(x), CAPACITY, 3), np.float32)
                errors[:, 0] = error
                errors[:, 1:] = error[:, None] - delta.transpose(0, 2, 1)
                curve.observe(errors, actions, x, target, bool(reset.all()), delta)
                if curve.open is not None:
                    self.samples += len(x)
        if self.mode == "argmax":
            pick = alpha.argmax(1)
            positive = alpha.max(1) > 0
            alpha.fill(0.)
            alpha[np.flatnonzero(positive), pick[positive]] = 1.
        if self.train and curve.open is not None and curve.open > 0:
            alpha[:, curve.open - 1] = 1.
        return np.concatenate((obs, alpha.astype(np.float32)), axis=1)

    def __call__(self, obs, reset, commit=True):
        return self.inputs(obs, reset, np.arange(len(obs)), commit)

    def terminal(self, obs, ids):
        return self.inputs(obs, np.zeros(len(obs), bool), np.asarray(ids), False)

    def clear_slot(self, slot):
        index = slot - 1
        self.gram[:, index] = self.gram[:, :, index] = 0.
        self.cross[:, index] = self.alpha[:, index] = 0.
