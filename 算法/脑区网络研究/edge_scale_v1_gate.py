"""Independent FP32 state-transition reference and pretraining gate."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from edge_scale_v1_model import X, W, C, O, A, WINDOW, make, export

ROOT = Path(__file__).resolve().parent
EXE = ROOT / "edge_scale_v1_bench_x86.exe"
RUN = ROOT / "edge_scale_v1_raw"
F = np.float32
TRACE = np.dtype([
    ("y", "<f4", O), ("z", "<f4", W), ("group", "<i4"), ("columns", "<i4", 3),
    ("count", "<i4"), ("hits", "<i4", C), ("w", "<f4", (2, W + 1)),
    ("p", "<f4", W + 1), ("c", "<f4", (C, W)),
])
FIXTURE = np.dtype([("x", "<f4", X), ("target", "<f4", 2), ("label", "<i4"), ("learn", "<u4")])
CENTERS = np.array([[0, 0, 0, 0], [1.68, 0, 0, 0], [0, 1.68, 0, 0],
                    [-1.68, 0, 0, 0], [0, -1.68, 0, 0]], dtype=F)


def run(*args):
    return subprocess.check_output([str(EXE), *map(str, args)], text=True, cwd=ROOT)


def source_hashes():
    files = [EXE, *[ROOT / f"edge_scale_v1_{part}" for part in
                    ("world.hpp", "runtime.hpp", "bench.cpp", "model.py", "gate.py", "train.py")]]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def sig(x):
    return F(1) / (F(1) + np.exp(-x))


def norm(x):
    return np.sqrt(max(x @ x, F(1.e-7)))


class Predictor:
    def __init__(self):
        self.position = np.zeros(4, dtype=F)
        self.speed = np.zeros(4, dtype=F)
        self.preceding = np.zeros(18, dtype=F)
        self.age = np.zeros(18, dtype=np.int32)
        self.events = np.zeros(26, dtype=F)
        self.write = False

    def step(self, raw):
        x = raw.copy()
        pred = self.position + F(.72) * self.speed
        self.age = np.where(raw[:18] == self.preceding, np.minimum(15, self.age + 1), 0)
        self.preceding[:] = raw[:18]
        for j, sl in enumerate((slice(0, 6), slice(6, 12), slice(12, 15), slice(15, 18))):
            residual = raw[sl] - pred[j]
            good = (raw[sl] != 0) & (self.age[sl] < 3)
            val = residual[good & (np.abs(residual) <= F(2.6))]
            change = np.clip(val, F(-.25), F(.25)).mean() if len(val) else F(0)
            self.position[j] = pred[j] + F(.78) * change
            self.speed[j] = F(.72) * self.speed[j] + F(.16) * change
            x[sl] = self.position[j] + np.where(good, F(.11) * np.clip(raw[sl] - self.position[j], F(-.2), F(.2)), F(0))
        if raw[47] > .5:
            if not self.write:
                self.events.fill(0.)
            r = raw[18:44]
            used = (r != 0) & (abs(r) <= F(2.35))
            self.events[used] += F(.38) * np.clip(r[used] - self.events[used], F(-1), F(1))
            x[18:44] = self.events
        else:
            x[18:44] = 0.
        x[44:47] = x[44:47].clip(-1., 1.)
        self.write = bool(raw[47] > .5)
        return x


class Mirror:
    def __init__(self, model, kind, capacity):
        self.kind = kind
        self.capacity = capacity if kind < 2 else 1
        self.model = model
        self.weights = {k: v.detach().numpy() for k, v in model.state_dict().items()}
        self.centers = CENTERS.copy()
        self.context = np.zeros(4, dtype=F)
        self.sparse_states = np.zeros((5, 16, W), dtype=F)
        self.ssm_state = np.zeros(64, dtype=F)
        self.keys, self.values = [], []
        self.predictor = Predictor()
        self.adaptation = np.zeros(5, dtype=TRACE)
        self.adaptation["p"] = 4.

    def layer(self, name, x):
        return self.weights[name + ".weight"] @ x + self.weights[name + ".bias"]

    def features(self, raw):
        pieces = [raw[:6], raw[6:12], raw[12:15], raw[15:18]]
        valid = [p[(p != 0) & (np.abs(p) <= 3)] for p in pieces]
        sample = np.array([p.mean() if p.size else 0 for p in valid], dtype=F)
        self.context += F(.025) * (sample - self.context)
        distance = np.square(self.centers[:self.capacity] - self.context).sum(-1)
        group = int(distance.argmin())
        x = self.predictor.step(raw) if self.kind == 0 else raw
        slots = np.zeros(3, dtype=np.int32)
        if self.kind < 3:
            columns = np.array([0, 5, 10, 15]) if group else np.arange(16)
            options = columns[:-1]
            rank = np.argsort(-(self.weights["routing"][options] @ sample + self.weights["route_bias"][options]))
            slots[:] = rank[0], rank[1], len(columns) - 1
            ids = columns[slots]
            v = self.weights["proj.weight"].reshape(16, W, X)[ids] @ x + self.weights["proj.bias"].reshape(16, W)[ids]
            drive = v.copy()
            count = self.model.count
            for lane, col in enumerate(ids):
                edge = self.weights["connect"][col, :count]
                np.add.at(drive[lane], edge % W, self.weights["edge"][col, :count] * v[lane, edge // W])
            a = sig(self.weights["tau"][ids]).clip(min=.03)
            a[2] = sig(self.weights["write"][15]) if x[47] > .5 else F(.998) + F(.0019) * sig(self.weights["tau"][15])
            b = F(1.) - a
            if x[47] <= .5:
                b[2] = 0
            state = self.sparse_states[group, slots] * a[:, None] + np.tanh(drive) * b[:, None]
            self.sparse_states[group, slots] = state
            z = F(.5) * state[0] + F(.5) * state[1] + state[2]
        elif self.kind == 3:
            u = np.tanh(self.layer("stem", x))
            d = sig(self.layer("time", u))
            self.ssm_state *= F(1) - (F(1) - sig(self.weights["decay"])) * d
            self.ssm_state += d * np.tanh(self.layer("drive", u))
            z = self.layer("mix", self.ssm_state * sig(self.layer("gate", u)))
        else:
            stem = self.layer("stem", x)
            q = self.layer("query", stem).reshape(2, A // 2)
            self.keys = (self.keys + [self.layer("key", stem)])[-WINDOW:]
            self.values = (self.values + [self.layer("value", stem)])[-WINDOW:]
            key = np.asarray(self.keys).reshape(-1, 2, A // 2).transpose(1, 0, 2)
            value = np.asarray(self.values).reshape(-1, 2, A // 2).transpose(1, 0, 2)
            score = (key @ q[..., None])[..., 0] * F(.5)
            p = np.exp(score - score.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            attention = (p[:, None, :] @ value).reshape(A)
            h = stem + self.layer("mix", attention)
            z = h + self.layer("down", np.tanh(self.layer("up", h)))
        return z, group, slots

    def step(self, row):
        z, group, columns = self.features(row["x"])
        s = self.adaptation[group]
        phi = np.r_[z, F(1.)]
        y = self.layer("head", z)
        y[C:] += s["w"] @ phi
        if s["hits"].min() > 0:
            y[:C] = F(8.) * (s["c"] @ z) / norm(z) + F(.0175) * y[:C]
        if row["learn"]:
            s["count"] += 1
            t = row["label"]
            if t >= 0:
                alpha = F(.24 if s["hits"][t] else 1.)
                c = s["c"][t] + alpha * (z / norm(z) - s["c"][t])
                s["c"][t] = c / norm(c)
                s["hits"][t] += 1
            covariance = s["p"]
            k = covariance * phi / (F(.9995) + (covariance * phi) @ phi)
            e = np.clip(row["target"] - y[C:], F(-2.), F(2.))
            s["w"] += np.outer(e, k)
            covariance[:] = np.clip(covariance * (1. - k * phi) / F(.9995), F(.002), F(10.))
            if self.kind < 2:
                self.centers[group] += F(.0075) * (self.context - self.centers[group])
        s["y"], s["z"], s["group"], s["columns"] = y, z, group, columns
        return s.copy()


def fixture(seed, pure=False):
    rng = np.random.default_rng(519817 + seed)
    rows = np.zeros(5 * 224, dtype=FIXTURE)
    for j in range(5):
        sl = rows[j * 224:(j + 1) * 224]
        x = rng.normal(0., .11, (224, X)).astype(F)
        x[:, :6] += CENTERS[j, 0]
        x[:, 6:12] += CENTERS[j, 1]
        x[:, :47] *= rng.random((224, 47)) >= .10
        x[:, 47] = np.arange(224) % 32 < 12
        x[np.arange(224) % 67 == 7, 1] = 6.5
        sl["x"] = x
        sl["target"] = rng.normal(0., .18, (224, 2))
        sl["label"] = np.where(np.arange(224) % 3 == 0, (np.arange(224) // 3) % C, -1)
        if not pure:
            sl["learn"] = np.arange(224) % 7 != 6
    return rows


def compare_trace(weights, model, kind, seed, capacity, pure):
    # Every size executes all five architectures. Fixed baselines retain their
    # native size, while both expandable implementations exercise every group.
    rows = fixture(seed, pure)
    path, out = RUN / "gate_fixture.bin", RUN / "gate_trace.bin"
    rows.tofile(path)
    run("trace", weights, path, out, capacity)
    actual = np.fromfile(out, dtype=TRACE)
    mirror = Mirror(model, kind, capacity)
    expected = np.array([mirror.step(row) for row in rows], dtype=TRACE)
    result = {}
    for name in actual.dtype.names:
        if actual[name].dtype.kind == "i":
            assert np.array_equal(actual[name], expected[name]), (kind, seed, capacity, pure, name)
        else:
            error = float(np.max(np.abs(actual[name] - expected[name])))
            assert error < 1.e-5, (kind, seed, capacity, pure, name, error)
            result[name] = error
    if kind < 2:
        assert set(actual["group"]) == set(range(capacity))
    return result


def anti_shortcut():
    file = RUN / "gate_nominal.bin"
    nominal = json.loads(run("dataset", file, 255, 1536))
    a = np.fromfile(file, dtype="<f4").reshape(-1, 128, 99)
    mask = a[:, :, -1] >= 0
    x, labels = a[mask, :X], a[mask, -1].astype(int)
    assert len(labels) == len(a) and np.all(x[:, 47] == 0)
    assert nominal["impulse_draws"] == nominal["frozen_ticks"] == 0
    assert .098 <= nominal["dropout_draws"] / nominal["sensor_slots"] <= .102
    features = np.c_[x, np.square(x), np.ones(len(x))]
    k = 1024
    truth = np.eye(C)[labels]
    w = np.linalg.solve(features[:k].T @ features[:k] + .15 * np.eye(features.shape[1]), features[:k].T @ truth[:k])
    score = float(np.mean((features[k:] @ w).argmax(1) == labels[k:]))
    assert score < .19, score
    rng = np.random.default_rng(306529)
    probes = rng.choice(len(a), 12, replace=False)
    pred = np.array([[p.step(x) for x in a[i, :, :X]] for i in probes for p in [Predictor()]])
    pred_error = float(np.max(np.abs(pred - a[probes, :, X:2 * X])))
    assert pred_error < 1.e-5, pred_error
    hist = np.zeros((5, C), dtype=int)
    for regime in range(5):
        hist[regime] = (np.arange(C) + 3 * regime) % C
    assert len(np.unique(hist, axis=0)) == 5
    return {"nominal_generator": nominal, "query_frame_probe_accuracy": score,
            "query_frame_probe_holdout": len(labels) - k, "chance": 1 / C, "predcode_error": pred_error,
            "label_maps": hist.tolist()}


@torch.no_grad()
def torch_parity(model, kind, seed, weights):
    rows = fixture(seed, True)[:128].copy()
    path, out = RUN / "gate_fixture.bin", RUN / "gate_trace.bin"
    rows.tofile(path)
    run("trace", weights, path, out, 1)
    actual = np.fromfile(out, dtype=TRACE)
    raw = torch.from_numpy(rows["x"].copy())[None]
    predictor = Predictor()
    x = torch.from_numpy(np.array([predictor.step(x) for x in rows["x"]]))[None] if kind == 0 else raw
    y, z = model(raw, x, with_features=True)
    error = max(float(np.max(np.abs(actual["y"] - y[0].numpy()))),
                float(np.max(np.abs(actual["z"] - z[0].numpy()))))
    assert error < 1.e-5, (kind, seed, error)
    counterfactual = x.clone()
    counterfactual[:, 64:] *= 9.
    z_future = model(raw, counterfactual)
    assert torch.equal(z_future[:, :64], y[:, :64]), (kind, seed, "future leakage")
    return error


def main():
    torch.set_num_threads(2)
    RUN.mkdir(exist_ok=True)
    manifest = {"anti_shortcut": anti_shortcut(), "cases": [], "growth": [], "devgrow": [], "source_sha256": source_hashes()}
    world = json.loads(run("worldcheck"))
    assert world["mismatches"] == 0 and world["held_sensor_ticks"] == world["held_nonzero"]
    assert max(world["overlap_error"], world["norm_error"]) < 1.e-6
    manifest["world"] = world
    budget = json.loads(run("macs"))
    learner = 10 * 56 + 2 * 56 + 8 * 56 + 56
    sparse = 3 * (48 * 56 + 32 + 2 * 56) + 15 * 4 + learner
    assert budget == [sparse + 24 + 56, sparse + 24, sparse + 4,
                      48 * 24 + 3 * 24 * 64 + 64 * 56 + 64 + learner + 4,
                      48 * 56 + 4 * 56 * 8 + 2 * 56 * 24 + 2 * 128 * 8 + learner + 4]
    assert all(9000 <= n <= 11000 for n in budget)
    manifest["active_forward_mac"] = budget
    for seed in range(3):
        for kind in range(5):
            model = make(kind, seed).eval()
            weights = RUN / "gate_weights.bin"
            export(weights, model, kind)
            torch_error = torch_parity(model, kind, seed, weights)
            if kind < 2:
                growth = json.loads(run("growth", weights, seed))
                assert all(x["jump"] == 0 and x["bit_differences"] == 0 and x["frozen_bytes_equal"] for x in growth)
                manifest["growth"].append({"seed": seed, "model": kind, "transitions": growth})
                raw = torch.from_numpy(fixture(seed, True)["x"][:128].copy())[None]
                transitions = []
                with torch.no_grad():
                    for target in (16, 24, 32):
                        old = model(raw, raw)
                        model.grow(target)
                        new = model(raw, raw)
                        jump = (new - old).abs().max().item()
                        assert jump == 0, (seed, kind, "DevGrow", target, jump)
                        transitions.append(jump)
                manifest["devgrow"].append({"seed": seed, "model": kind, "jumps": transitions})
                export(weights, model, kind)
            for size in range(1, 6):
                step = compare_trace(weights, model, kind, seed, size, True)
                online = compare_trace(weights, model, kind, seed, size, False)
                manifest["cases"].append({"seed": seed, "model": kind, "capacity": 12 + 4 * size,
                                          "step": step, "online": online, "torch_max_error": torch_error})
            print(f"PASS seed={seed} model={kind}", flush=True)
    manifest["pass"] = True
    assert len(manifest["cases"]) == 75
    (RUN / "gate.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
