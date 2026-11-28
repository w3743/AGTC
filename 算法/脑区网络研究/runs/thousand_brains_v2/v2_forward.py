"""Action-conditioned dynamics prediction and label-free bank routing."""

import numpy as np

from public_benchmark_tour import Bank, CAPACITY, MemoryCurve, MIN_AGE, MIN_GAP, S_CONS


WIDTH, FEATURES = 20, 13
PARAMETERS = (FEATURES + 1) * WIDTH + (WIDTH + 1) * 3
PREDICTION_MACS = FEATURES * WIDTH + WIDTH * 3 + 6
WARMUP = 8
SCALE = np.array([.012, .016, .05], np.float32)
VELOCITY = [2, 3, 5]
POSITION = [0, 1, 4]
INTEGRATION = np.array([.01, 1 / (400 / 60)**2, .05], np.float32)
EYE = np.eye(4, dtype=np.float32)


def features(obs, action):
    x = obs[:, :6].clip(-4, 4)
    sin, cos = np.sin(x[:, 4]), np.cos(x[:, 4])
    main = action == 2
    return np.column_stack((x[:, [0, 1, 2, 3, 5]], sin, cos, EYE[action], main * sin, main * cos))


class ForwardModel:
    """Small MLP adds learned acceleration to a fixed kinematic integrator."""

    def __init__(self, rng):
        self.first = rng.normal(0, .25, (FEATURES, WIDTH)).astype(np.float32)
        self.bias = np.zeros(WIDTH, np.float32)
        self.last = np.zeros((WIDTH, 3), np.float32)
        self.offset = np.zeros(3, np.float32)

    def weights(self):
        return [self.first, self.bias, self.last, self.offset]

    def copy(self):
        return self.restore([w.copy() for w in self.weights()])

    @classmethod
    def restore(cls, values):
        model = cls.__new__(cls)
        model.first, model.bias, model.last, model.offset = (np.array(v, dtype=np.float32) for v in values)
        return model

    def hidden(self, x):
        return np.tanh(x @ self.first + self.bias)

    def acceleration(self, x):
        return self.hidden(x) @ self.last + self.offset

    def delta(self, obs, x):
        change = np.empty((len(obs), 6), np.float32)
        change[:, VELOCITY] = self.acceleration(x) * SCALE
        change[:, POSITION] = (obs[:, VELOCITY] + change[:, VELOCITY]) * INTEGRATION
        return change

    def fit_step(self, x, target, lr=.045):
        h = self.hidden(x)
        gradient = (h @ self.last + self.offset - target) * (2. / (len(x) * target.shape[1]))
        inner = (gradient @ self.last.T) * (1 - h**2)
        self.last -= lr * (h.T @ gradient)
        self.offset -= lr * gradient.sum(0)
        self.first -= lr * (x.T @ inner)
        self.bias -= lr * inner.sum(0)


class ResidualCurve(MemoryCurve):
    """MemoryCurve v2 lifespan gates fed only causal prediction residuals."""

    def __init__(self, seed=0, nominal_ticks=4096):
        super().__init__()
        self.nominal_ticks = nominal_ticks
        self.rng = np.random.default_rng(seed + 18417)
        self.banks[0] = Bank(np.zeros(1), 0, 0, stability=S_CONS)
        self.predictors = [ForwardModel(self.rng)] + [None] * (CAPACITY - 1)
        self.calibration = [None] * CAPACITY
        self.reference = []
        self.stats = np.zeros((CAPACITY, 4, 6), np.float32)
        self.evidence = np.zeros(4, np.float32)
        self.scores = np.full(CAPACITY, np.inf)
        self.winner = 0
        self.pause_until = 0

    def distances(self, signatures):
        active = np.array([i for i, bank in enumerate(self.banks) if bank is not None])
        return active, self.scores[active][None]

    def calibrate_open(self):
        ref = np.asarray(self.reference)
        if len(ref) < 4:
            raise RuntimeError(f"Insufficient causal calibration frames for bank {self.open}")
        center = np.median(ref, axis=0)
        spread = 1.4826 * np.median(abs(ref - center), axis=0)
        spread = np.maximum(spread, np.array([.022, .022, .042, .018, .018, .034]))
        norms = np.mean(((ref - center) / spread)**2, axis=-1).max(1)
        p99 = float(np.quantile(norms, .99))
        self.calibration[self.open] = dict(center=center.tolist(), spread=spread.tolist(), p99=p99,
                                           cutoff=max(1., 1.15 * p99), samples=len(ref))
        self.reference.clear()

    def freeze(self):
        self.calibrate_open()
        if self.open != 0:
            self.pause_until = max(self.pause_until, self.clock + MIN_GAP)
            self.pending = None
        super().freeze()

    def retire(self, index, kind):
        super().retire(index, kind)
        self.predictors[index] = self.calibration[index] = None
        self.stats[index].fill(0)

    def observe(self, errors, actions, x, target, resetting):
        """Accumulate action-wise bias and MSE, before any SGD on these samples."""
        if resetting:
            self.pause_until = max(self.pause_until, self.clock + 96)
            self.pending = None
            self.stats.fill(0.)
            self.evidence.fill(0.)
        active = [i for i, model in enumerate(self.predictors) if model is not None]
        self.evidence *= .985
        for action in range(4):
            match = actions == action
            n = int(match.sum())
            if not n:
                continue
            residual = errors[match][:, active].clip(-4, 4)
            stats = np.concatenate((residual.mean(0), (residual**2).mean(0)), axis=-1)
            alpha = min(.2, .01 * n)
            if self.evidence[action] < .05:
                self.stats[active, action] = stats
            else:
                self.stats[active, action] += alpha * (stats - self.stats[active, action])
            self.evidence[action] += n * .015
        available = self.evidence >= .9
        self.scores.fill(np.inf)
        for index in active:
            ref = self.calibration[index]
            if index == self.open or not available.any():
                self.scores[index] = 0. if index == (self.open if self.open is not None else 0) else 1.12
            elif ref is not None:
                d = ((self.stats[index] - ref["center"]) / ref["spread"])**2
                self.scores[index] = float(d[available].mean(-1).max() * 1.12 / ref["cutoff"])
        if self.open is not None:
            age = self.clock - self.banks[self.open].start
            stop = self.nominal_ticks - 1024 if self.open == 0 else MIN_AGE - 640
            if age < stop and len(x):
                self.predictors[self.open].fit_step(x, target)
            elif age >= stop + 128 and self.clock % 8 == 0 and available.all():
                self.reference.append(self.stats[self.open].copy())
        self.winner = super().tick(np.zeros((1, 1), np.float64))
        if self.clock <= self.pause_until or not available.any():
            self.pending = None

    def finish_batch(self, samples):
        previous = self.open
        if previous == 0:
            if self.clock >= self.nominal_ticks:
                self.freeze()
        elif previous is None or len(self.reference) >= 4:
            super().finish_update(self.winner, samples)
        else:
            # Preserve PPO acquisition evidence while residual calibration fills.
            bank = self.banks[self.open]
            bank.ppo_samples += samples
            if samples:
                bank.ppo_tick = self.clock
        if previous != self.open and self.open is not None:
            self.predictors[self.open] = self.predictors[self.winner].copy()

    def snapshot(self):
        return dict(**super().snapshot(), calibration=self.calibration,
                    predictors=[None if p is None else [w.tolist() for w in p.weights()]
                                for p in self.predictors])

    @classmethod
    def from_snapshot(cls, data):
        curve = super().from_snapshot(data)
        curve.calibration = data["calibration"]
        curve.predictors = [None if w is None else ForwardModel.restore(w) for w in data["predictors"]]
        return curve


class FlightRouting:
    """One causal EMA per flight and bank. Resets clear all transient evidence."""

    extra_dim = 1

    def __init__(self, curve, n, train=False):
        self.curve, self.train = curve, train
        self.previous = np.zeros((n, 8), np.float32)
        self.commanded = np.zeros(n, np.intp)
        self.ema = np.zeros((n, CAPACITY))
        self.count = np.zeros(n, np.int32)
        self.selected = np.zeros(n, np.intp)
        self.samples = 0

    def __call__(self, obs, reset, commit=True):
        # Current observations may be scored against the previous commanded
        # action. The simulator's executed action and regime are unavailable.
        n = len(obs)
        ids = np.zeros(n, np.intp)
        count, ema = self.count.copy(), self.ema.copy()
        count[reset], ema[reset] = 0, 0.
        valid = ~reset & ~(self.previous[:, 6:] > 0).any(1) & ~(obs[:, 6:] > 0).any(1)
        before, after, actions = self.previous[valid], obs[valid], self.commanded[valid]
        x = features(before, actions)
        target = (after[:, VELOCITY] - before[:, VELOCITY]) / SCALE
        signed = np.zeros((len(x), CAPACITY, 3), np.float32)
        active = [i for i, p in enumerate(self.curve.predictors) if p is not None]
        for index in active:
            predictor = self.curve.predictors[index]
            delta = predictor.delta(before, x)
            signed[:, index] = (after[:, VELOCITY] - before[:, VELOCITY] - delta[:, VELOCITY]) / SCALE
            position_error = (after[:, POSITION] - before[:, POSITION] - delta[:, POSITION]) / (SCALE * INTEGRATION)
            error = .5 * ((signed[:, index]**2).mean(1) + (position_error**2).mean(1))
            ema[valid, index] += .075 * (error - ema[valid, index])
        count[valid] += 1
        warm = count >= WARMUP
        ids[warm] = np.asarray(active)[ema[warm][:, active].argmin(1)]
        if self.train and self.curve.open is not None:
            ids[count > 0] = self.curve.open
        if commit:
            self.previous[:] = obs
            self.selected, self.ema, self.count = ids, ema, count
            self.samples += int((ids == self.curve.open).sum())
            if self.train:
                self.curve.observe(signed, actions, x, target, resetting=reset.mean() >= .75)
        return np.column_stack((obs, ids.astype(np.float32)))

    def terminal(self, obs, ids):
        return np.column_stack((obs, self.selected[ids].astype(np.float32)))

    def hud(self, i):
        idx = int(self.selected[i])
        bank = self.curve.banks[idx]
        return dict(bank=idx, retention=1. if idx == 0 else float(bank.retention()),
                    forward_ema=[round(float(self.ema[i, j]), 4) if p is not None else None
                                 for j, p in enumerate(self.curve.predictors)])
