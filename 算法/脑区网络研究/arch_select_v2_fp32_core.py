"""Independent operation-ordered FP32 reference for the C++20 backbones."""
import ctypes
import struct
from pathlib import Path

import numpy as np

from arch_select_v2_model import (
    ASSOC, COLS, FEATURE, FF, HEADS, LONG_WINDOW, MODEL, NAMES, ORDER, PWIDTH,
    SSM, TOP, WIDTH, WINDOW, weight_shapes,
)

f = np.float32
libm = ctypes.CDLL("libm.so.6")
for name in ("expf", "expm1f", "log1pf", "tanhf", "logf", "sqrtf"):
    symbol = getattr(libm, name)
    symbol.argtypes = [ctypes.c_float]
    symbol.restype = ctypes.c_float


def lib(name, x):
    fn = getattr(libm, name)
    x = np.asarray(x, dtype="f")
    if x.ndim == 0:
        return f(fn(x))
    return np.fromiter(map(fn, x.flat), dtype="f", count=x.size).reshape(x.shape)


def sum32(x):
    return np.add.accumulate(x, axis=-1, dtype="f")[..., -1]


def linear(w, x):
    return sum32(w*x)


def sigmoid(x):
    return f(1) / (f(1) + lib("expf", -x))


def softplus(x):
    return np.maximum(x, f(0)) + lib("log1pf", lib("expf", -np.abs(x)))


def silu(x):
    return x * sigmoid(x)


def rms(x):
    return x * (f(1) / lib("sqrtf", linear(x, x) / f(x.shape[-1]) + f(1e-4)))[..., None]


def softmax(x):
    exp = lib("expf", x - x.max())
    return exp / sum32(exp)


def read_checkpoint(path):
    raw = Path(path).read_bytes()
    magic, kind = struct.unpack_from("<8sI", raw)
    if magic != b"ARCHSEL2" or kind not in NAMES:
        raise ValueError("invalid v2 checkpoint header")
    weights = {}
    count = 12
    for key, shape in weight_shapes(kind).items():
        width = int(np.prod(shape))
        weights[key] = np.frombuffer(raw, "<f4", width, count).reshape(shape)
        count += width*4
    if count != len(raw):
        raise ValueError("trailing checkpoint data")
    return kind, weights


class Core:
    def __init__(self, checkpoint):
        kind, self.w = read_checkpoint(checkpoint)
        self.kind = kind
        self.t = 0
        self.cache = 0
        if kind < 5:
            self.width = PWIDTH if kind == 3 else WIDTH
            self.hidden = np.zeros((COLS, self.width), "f")
            self.assoc = np.zeros((COLS, ASSOC, ASSOC), "f")
            self.forecast = np.zeros((3, 32), "f")
            self.prev = np.zeros((3, COLS), "f")
            self.load = np.zeros_like(self.prev)
            self.birth = np.full(COLS, -1)
            self.leak = sigmoid(self.w["leak"])
            if kind == 3:
                self.leak = f(.05) + f(.90)*self.leak
                self.pred_rate = sigmoid(self.w["predictor"])
                self.basis = np.array([
                    [f(.25) if (key & j).bit_count() % 2 == 0 else f(-.25) for j in range(ASSOC)]
                    for key in range(8)
                ])
        elif kind == 5:
            self.pole = f(.035) + softplus(self.w["pole"])
            self.ssm = np.zeros((SSM, ORDER), "f")
            self.lag1 = np.zeros(SSM, "f")
            self.lag2 = np.zeros(SSM, "f")
        else:
            self.window = LONG_WINDOW if kind == 7 else WINDOW
            self.keys = np.zeros((self.window, MODEL), "f")
            self.values = np.zeros_like(self.keys)

    def birth_event(self, count):
        self.birth[count-4:count] = self.t-1

    def step(self, x, columns=16, group=0, protected=False, lesion=0):
        active = 0
        if self.kind < 5:
            feature, raw, active = self.sparse(x, columns, group, protected, lesion)
        elif self.kind == 5:
            feature, raw = self.selective(x), x
        else:
            feature, raw = self.attention(x), x
        feature = feature + linear(self.w["skip"], raw)
        y = linear(self.w["head"], feature) + self.w["bias"]
        self.t += 1
        return y, feature, active

    def sparse(self, x, columns, group, protected, lesion):
        w = self.w
        effective = x
        routing = x
        slot = -1
        if self.kind == 3:
            forecast = self.forecast[group]
            difference = x - forecast
            shock = lib("tanhf", difference / f(1.25))
            confidence = sigmoid(w["reliability"] - f(2.8) * np.abs(shock))
            effective = forecast + confidence * difference
            forecast += self.pred_rate * (confidence * shock)
            routing = effective + f(.20) * shock
            raw = x + w["innovation"] * shock
            decoded = linear(w["decode"], raw) + w["decode_bias"]
            address = int(decoded[:8].argmax())
            key = self.basis[address]
            payload = decoded[8:]
            first, second = np.sort(payload)[-1:-3:-1]
            logit = linear(w["event"], raw) + w["event_coef"][0]
            logit += w["event_coef"][1] * first
            logit += w["event_coef"][2] * (first-second)
            logit += w["event_coef"][3] * linear(payload, payload)
            gate = f(np.clip(f(.50)*(logit-w["event_threshold"][0]), 0, 1))
            value = softmax(payload)
            slot = address if group == 0 else 16 + (group-1)*4 + address % 4
        allowed = np.arange(columns)
        if protected:
            limits = ((0, 16), (16, 20), (20, 24))
            lo, hi = limits[group]
            allowed = allowed[(allowed >= lo) & (allowed < hi)]
        allowed = allowed[self.birth[allowed] != self.t]
        score = linear(w["router"][allowed], routing)
        if self.kind != 4:
            previous = self.prev[group, allowed]
            previous += f(.55)*(score-previous)
            self.prev[group, allowed] = previous
            score = previous - f(1.2)*(self.load[group, allowed] - f(TOP)/f(len(allowed)))
        age = self.t - self.birth[allowed]
        ramp = (self.birth[allowed] >= 0) & (age < 192)
        score[ramp] += lib("logf", age[ramp].astype("f") / f(192))
        ranking = np.where(allowed == slot, np.inf, score)
        order = np.argsort(-ranking, kind="stable")[:TOP]
        selected = allowed[order]
        mixture = softmax(score[order])
        if self.kind != 4:
            load = self.load[group, allowed]
            load += f(.025)*(np.isin(allowed, selected).astype("f") - load)
            self.load[group, allowed] = load
        current = self.hidden[selected]
        drive = lib("tanhf", linear(w["drive"][selected], effective) + w["shift"][selected])
        current += (f(1)-self.leak[selected])*(drive-current)
        self.hidden[selected] = current
        projected = linear(w["read"][selected], rms(current)[:, None, :])
        keep = np.array([(lesion & (1 << int(col))) == 0 for col in selected], "f")
        feature = sum32((mixture[:, None]*projected*keep[:, None]).T)
        if self.kind == 3:
            matrix = self.assoc[selected]
            recall = linear(matrix, key)
            strength = gate*np.clip(w["plasticity"][selected], f(0), f(1))
            error = strength[:, None] * (value - recall)
            self.assoc[selected] = matrix + error[..., None]*key
            weights = np.array([.80, .10, .10], "f")*keep
            feed = sum32((recall*w["memory_diag"][selected]*weights[:, None]).T)
            feature[:16] += feed
        active = sum(1 << int(index) for index in selected)
        return feature, effective, active

    def selective(self, x):
        w = self.w
        u, gate, dt, b, c = np.split(linear(w["select"], x) + w["select_bias"],
                                    [SSM, 2*SSM, 3*SSM, 3*SSM+ORDER])
        drive = silu(linear(w["conv"], np.stack((u, self.lag1, self.lag2), axis=-1)))
        delta = lib("expm1f", -softplus(dt)[:, None]*self.pole)
        zoh = -delta / self.pole
        self.ssm = (f(1)+delta)*self.ssm + zoh*drive[:, None]*b
        read = (linear(self.ssm, c) + w["direct"]*drive) * silu(gate)
        self.lag1, self.lag2 = u, self.lag1
        return linear(w["ssm_read"], lib("tanhf", linear(w["ssm_mix"], read)))

    def attention(self, x):
        w = self.w
        hidden = linear(w["embed"], x)
        q, k, v = np.split(linear(w["qkv"], rms(hidden)), 3)
        self.cache = (self.cache + self.window - 1) % self.window
        self.keys[self.cache], self.values[self.cache] = k, v
        index = (self.cache + np.arange(self.window)) % self.window
        heads = (self.window, HEADS, MODEL//HEADS)
        key = self.keys[index].reshape(heads)
        value = self.values[index].reshape(heads)
        score = linear(key, q.reshape(HEADS, -1)).T / lib("sqrtf", f(MODEL//HEADS)) + w["relative"]
        mix = np.stack([softmax(row) for row in score]).T
        attended = sum32((value*mix[..., None]).transpose(1, 2, 0)).flatten()
        hidden += linear(w["attention_out"], attended)
        hidden += linear(w["ff_down"], silu(linear(w["ff_up"], rms(hidden))))
        return linear(w["tf_read"], rms(hidden))
