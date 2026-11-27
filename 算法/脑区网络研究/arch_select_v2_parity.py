"""FP32 oracle for the protected wrapper given raw backbone outputs and features."""
import numpy as np

from arch_select_v2_native import (
    NO_BINDING, NO_GROWTH, NO_READOUT, NO_SECOND_GROWTH, ONE_WAY, STATE,
)

f = np.float32
LAGS = range(1, 9)


def ordered_sum(vector):
    return np.add.accumulate(vector, axis=-1, dtype=np.float32)[..., -1]


class Detector:
    def __init__(self, config):
        self.threshold = f(config.get("threshold", .038))
        self.warmup = config.get("warmup", 1024)
        self.patience = config.get("patience", 320)
        self.prototypes = np.zeros((3, 8), "f")
        self.estimate = np.zeros(8, "f")
        self.groups = 1
        self.group = 0
        self.novelty = self.switch_count = 0
        self.candidate = -1
        self.events = []
        self.quality = f(1)
        self.quality_samples = 0
        self.pending = False

    def route(self, payload, sensor, tick, options):
        usable = ordered_sum(sensor*sensor) < f(30)
        self.quality += f(.025) * (f(usable) - self.quality)
        if tick >= self.warmup and self.quality < f(.82):
            self.estimate[:] = self.prototypes[self.group]
            self.novelty = self.switch_count = 0
            self.candidate = -1
            return f(0)
        if usable:
            p = payload - f(.0625)
            inv = f(1) / (f(.05) + ordered_sum(p*p))
            descriptor = np.array([ordered_sum(p*np.roll(p, lag)) * inv for lag in LAGS], "f")
            self.quality_samples += 1
            alpha = f(1) / f(self.quality_samples) if tick < self.warmup else f(.0017)
            self.estimate += alpha * (descriptor - self.estimate)
        if tick < self.warmup:
            self.prototypes[0] = self.estimate
            return f(0)
        delta = self.estimate - self.prototypes[:self.groups]
        distances = np.sqrt(ordered_sum(delta*delta))
        nearest = int(distances.argmin())
        best = distances[nearest]
        self.novelty = self.novelty + 1 if best > self.threshold else 0
        if (not options & NO_GROWTH and (self.groups == 1 or not options & NO_SECOND_GROWTH)
                and self.groups < 3 and self.novelty >= self.patience):
            self.pending = True
            self.prototypes[self.groups] = self.estimate
            self.events.append(tick)
            self.novelty = self.switch_count = 0
            self.candidate = -1
            return best
        if ((options & ONE_WAY) == 0 and nearest != self.group and
                best < self.threshold and best + f(.012) < distances[self.group]):
            if self.candidate != nearest:
                self.candidate = nearest
                self.switch_count = 0
            self.switch_count += 1
            if self.switch_count >= self.patience//3:
                self.group = nearest
                self.switch_count = 0
        else:
            self.switch_count = 0
            self.candidate = -1
        if self.group == self.groups - 1 and nearest == self.group and best < self.threshold:
            self.prototypes[self.group] += f(.0006) * (self.estimate - self.prototypes[self.group])
        return best


    def commit(self):
        self.group = self.groups
        self.groups += 1
        self.pending = False


def apply(x, target, score, permitted, base, feature, calibration, *, mode="protected",
          config=None, interventions=0):
    """Base features may come from native traces or an independently validated FP32 core."""
    detector = Detector({} if config is None else config)
    state = np.zeros(3, dtype=STATE)
    state["precision"] = 1
    frozen = state.copy()
    estimates = base.copy()
    group_trace = np.zeros(len(x), dtype="i")
    column_trace = np.zeros(len(x), dtype="i")
    distance_trace = np.zeros(len(x), dtype="f")
    update_trace = np.zeros(len(x), dtype="u4")
    key_trace = np.zeros(len(x), dtype="i")
    confidence_trace = np.zeros(len(x), dtype="f")
    for tick, sensor in enumerate(x):
        if mode == "step":
            continue
        decoded = ordered_sum(calibration[:, :32] * sensor) + calibration[:, 32]
        if mode in ("protected", "shared"):
            distance_trace[tick] = detector.route(decoded[8:], sensor, tick, interventions)
        group = detector.group
        group_trace[tick] = group
        column_trace[tick] = 12 + 4 * detector.groups
        learner = state[group if mode == "protected" else 0]
        key_scores = decoded[:8]
        key = int(key_scores.argmax())
        top = key_scores[key]
        key_scores[key] = -np.inf
        confidence = top - key_scores.max()
        key_trace[tick] = key
        confidence_trace[tick] = confidence
        signal = feature[tick]
        prediction = estimates[tick]
        if not interventions & NO_READOUT:
            prediction += ordered_sum(learner["weights"] * signal)
        if not interventions & NO_BINDING and learner["visits"][key] and confidence > f(.13):
            prediction[:16] += f(4) * learner["binding"][key]
        if permitted[tick] and (mode != "protected" or group == detector.groups-1):
            update_trace[tick] = 1
            y = target[tick]
            if not interventions & NO_READOUT:
                precision = learner["precision"]
                gain = precision * signal
                gain *= f(1) / (f(.98) + ordered_sum(gain*signal))
                precision[:] = np.clip((precision - gain*signal*precision)/f(.998), f(.002), f(2))
                error = np.zeros(19, "f")
                if score[tick]:
                    prob = np.exp(prediction[:16] - prediction[:16].max())
                    error[:16] = y[:16] - prob / ordered_sum(prob)
                    error[18] = y[18] - f(1)/(f(1) + np.exp(-prediction[18]))
                error[16:18] = np.clip(y[16:18] - prediction[16:18], f(-1), f(1))
                rates = np.array([.22]*16 + [.92, .92, .18], dtype="f")
                learner["weights"] += (rates * error)[:, None] * gain
            if not interventions & NO_BINDING and confidence > f(.13):
                learner["binding"][key] = y[:16]
                learner["visits"][key] += 1
        if detector.pending:
            frozen[detector.groups-1] = state[detector.groups-1]
            detector.commit()
    return dict(y=estimates, group=group_trace, columns=column_trace, distance=distance_trace,
                updated=update_trace, key=key_trace, confidence=confidence_trace, learners=state,
                frozen=frozen, events=detector.events, prototypes=detector.prototypes)


def compare(result, online, events, x, y, score, permitted, calibration, *,
            mode="protected", config=None, interventions=0, columns=16):
    check = apply(x, y, score, permitted, result["base"], result["feature"], calibration,
                  mode=mode, config=config, interventions=interventions)
    if mode in ("step", "fixed"):
        check["columns"].fill(columns)
    for name in ("group", "columns", "updated", "key"):
        np.testing.assert_array_equal(check[name], result[name])
    errors = {}
    for name in ("y", "confidence", "distance"):
        errors[name] = float(np.max(np.abs(check[name]-result[name])))
        np.testing.assert_allclose(check[name], result[name], atol=9.999e-6, rtol=0)
    if check["events"] != [event["tick"] for event in events]:
        raise AssertionError("growth decisions differ from the FP32 reference")
    for native, reference in (("final", "learners"), ("frozen", "frozen")):
        for name in STATE.names:
            observed = online[native][name]
            expected = check[reference][name]
            if name == "visits":
                np.testing.assert_array_equal(observed, expected)
            else:
                errors[f"{native}_{name}"] = float(np.max(np.abs(observed-expected)))
                np.testing.assert_allclose(observed, expected, atol=9.999e-6, rtol=0)
    np.testing.assert_allclose(online["prototypes"], check["prototypes"], atol=2e-6, rtol=0)
    return errors
