"""Independent NumPy FP32 parity for the native runtime and delayed learner."""
import argparse
import hashlib
import json
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from edge_scale_v1_gate import Mirror, Predictor, sig
from edge_scale_v1_model import X, W, C, O, E, R, A

S, H = 59, 20

F = np.float32
EDGES = np.dtype([("src", "<u4"), ("dst", "<u4"), ("weight", "<f4")])
LEARNER = np.dtype([
    ("hits", "<u4", C), ("weights", "<f4", (2, W + 1)), ("covariance", "<f4", W + 1),
    ("centers", "<f4", (C, W)), ("physical", "<u4"), ("labels", "<u4"),
    ("clipped", "<u4"), ("discounted", "<u4"),
])
TRACE = np.dtype([
    ("y", "<f4", O), ("z", "<f4", W), ("group", "<u4"), ("columns", "<i4", 3),
    ("match", "<f4", 5), ("moment", "<f4", 2), ("learner", LEARNER, 5),
])
ROW = np.dtype([
    ("raw", "<f4", X), ("learn", "<u4"), ("supplied", "<u4"), ("source", "<u4"),
    ("physical", "<u4"), ("target", "<f4", 2), ("label", "<i4"),
])
SYM_TRACE = np.dtype([("y", "<f4", O), ("z", "<f4", W), ("columns", "<i4", 3)])


def serial_sum(x):
    return np.cumsum(x, dtype=F)[-1]


def inv_norm(x):
    return F(1) / np.sqrt(max(serial_sum(x * x), F(1.e-7)))


def rounded_sigmoid(x):
    # Round the elementary function result before the FP32 reciprocal.
    # NumPy's vector expf approximation can differ from scalar libm.
    return F(1) / (F(1) + np.exp(-x.astype(np.float64)).astype(F))


def rounded_tanh(x):
    return np.tanh(x.astype(np.float64)).astype(F)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class Checkpoint:
    def __init__(self, path):
        self.data = path.read_bytes()
        self.offset = 8
        self.weights = {}

    def array(self, dtype, *shape):
        values = np.frombuffer(self.data, dtype, count=int(np.prod(shape)), offset=self.offset)
        self.offset += values.nbytes
        return values.reshape(shape)

    def linear(self, name, inputs, outputs):
        self.weights[name + ".weight"] = self.array("<f4", outputs, inputs)
        self.weights[name + ".bias"] = self.array("<f4", outputs)

    def columns(self, sym):
        route, bias, tau, gate, connect, strengths = [], [], [], [], [], []
        projection, intercept = [], []
        for _ in range(16):
            projection.append(self.array("<f4", W, X))
            intercept.append(self.array("<f4", W))
            route.append(self.array("<f4", 6 if sym else 4))
            bias.append(self.array("<f4", 1)[0])
            tau.append(self.array("<f4", 1)[0])
            gate.append(self.array("<f4", 6 if sym else 1))
            edges = self.array(EDGES, E)
            connect.append(edges["src"] * W + edges["dst"])
            strengths.append(edges["weight"])
        self.weights.update({
            "proj.weight": np.concatenate(projection), "proj.bias": np.concatenate(intercept),
            "routing": np.array(route), "route_bias": np.array(bias), "tau": np.array(tau),
            "write": np.array(gate) if sym else np.concatenate(gate),
            "connect": np.array(connect), "edge": np.array(strengths),
        })

    def load(self, sym=False):
        assert self.data[:8] == (b"EDADV001" if sym else b"EDSCL001")
        kind = 0 if sym else self.array("<u4", 1)[0]
        self.linear("head", W, O)
        if kind < 3:
            self.columns(sym)
        elif kind == 3:
            self.linear("stem", X, R)
            for key in ("drive", "time", "gate"):
                self.linear(key, R, S)
            self.linear("mix", S, W)
            self.weights["decay"] = self.array("<f4", S)
        else:
            for key, d_in, d_out in (
                ("stem", X, W), ("query", W, A), ("key", W, A), ("value", W, A),
                ("mix", A, W), ("up", W, H), ("down", H, W),
            ):
                self.linear(key, d_in, d_out)
        assert self.offset == len(self.data)
        return int(kind), self.weights


def carrier(pattern, group):
    v = np.zeros(13, dtype=F)
    v[:8] = np.sqrt(F(.45) / F(8)) * np.array(
        [(-1) ** ((i & pattern).bit_count() % 2) for i in range(8)], dtype=F)
    v[8 + group] = F((-1) ** (pattern % 2)) * np.sqrt(F(1) - F(.45))
    for values in ([(i * 3 + 1) % 13 - 6 for i in range(13)],
                   [(i * 7 + 5) % 17 - 8 for i in range(13)]):
        u = np.asarray(values, dtype=F)
        v -= (F(2) * serial_sum(v * u) / serial_sum(u * u)) * u
    return v


def observation(raw):
    ranges = (raw[:6], raw[6:12], raw[12:15], raw[15:18])
    good = [p[(p != 0) & (abs(p) <= 3)] for p in ranges]
    return np.array([p.mean() if p.size else 0 for p in good], dtype=F)


class Competition:
    def __init__(self, capacity):
        self.centers = [[carrier(c, g) for c in range(C)] for g in range(capacity)]
        self.moment = np.zeros(2, F)
        self.energy = np.array([.05, .01], dtype=F)
        self.previous = np.zeros(4, F)
        self.window = []
        self.pending_cue = None
        self.pending_complete = False
        self.have_cue = False
        self.match = np.zeros(5, F)
        self.residual = np.zeros((capacity, 2), F)

    def choose(self, raw, learn):
        sample = observation(raw)
        x, y, u, v = self.previous
        p, q, a, b = sample
        error = np.clip([p - (F(.925)*x + F(.018)*y + F(.055)*a),
                         q - (F(.925)*y - F(.018)*x + F(.055)*b)], F(-.45), F(.45))
        e, f = error
        self.previous = sample
        self.moment += F(.004) * (np.array([e*a+f*b, e*y-f*x], F) - self.moment)
        self.energy += F(.004) * (np.array([a*a+b*b, x*x+y*y], F) - self.energy)
        residual = self.moment / self.energy.clip(min=F(.008))
        write = raw[47] > .5
        if write:
            self.window.append(raw[18:44].copy())
        complete = bool(self.window) and not write
        next_cue = None
        if complete or (write and len(self.window) == 3):
            w = np.array(self.window, F)
            keep = (w != 0) & (abs(w) <= F(2.35))
            means = np.where(keep, w, F(0)).sum(axis=0, dtype=F) / keep.sum(axis=0).clip(min=1).astype(F)
            x, visual = means.reshape(2, 13)
            if serial_sum(x*x) >= F(.25):
                if serial_sum(x*visual) * inv_norm(x) * inv_norm(visual) > F(.56):
                    x = x + F(.30) * visual
                next_cue = x * inv_norm(x)
        if complete:
            self.window.clear()
        cue = self.pending_cue
        complete, self.pending_complete = self.pending_complete, complete
        self.pending_cue = next_cue
        if cue is not None:
            self.have_cue = True
            for g, centers in enumerate(self.centers):
                self.match[g] = max(abs(serial_sum(c*cue)) for c in centers)
        physical = np.square((residual - self.residual) / np.array([.075, .23], F)).sum(axis=1)
        cue_cost = F(15) * (F(.70) - self.match[:len(physical)]).clip(min=0) if self.have_cue else 0
        winner = int(np.argmin(cue_cost + physical.clip(max=F(4))))
        if learn and winner == len(physical) - 1:
            if complete and cue is not None:
                centers = self.centers[winner]
                distance = [serial_sum(c * cue) for c in centers]
                nearest = int(np.argmax(distance))
                if distance[nearest] >= F(.84):
                    center = centers[nearest] + F(.19) * (cue - centers[nearest])
                    centers[nearest] = center * inv_norm(center)
                self.match[winner] = max(abs(serial_sum(c*cue)) for c in centers)
            self.residual[winner] += F(.0035) * (residual - self.residual[winner])
        return winner


class Reference(Mirror):
    def __init__(self, path, kind, capacity):
        stored, weights = Checkpoint(path).load()
        assert stored == kind
        super().__init__(SimpleNamespace(state_dict=lambda: {}, count=E), kind, capacity)
        self.ssm_state = np.zeros(S, F)
        self.weights = weights
        self.competition = Competition(capacity) if kind < 2 else None
        self.learners = np.zeros(5, LEARNER)
        self.learners["covariance"] = F(4)
        self.tickets = [None] * 9

    def layer(self, name, x):
        product = self.weights[name + ".weight"] * x
        return np.cumsum(product, axis=1, dtype=F)[:, -1] + self.weights[name + ".bias"]

    def mamba_features(self, raw):
        stem = rounded_tanh(self.layer("stem", raw))
        dt = rounded_sigmoid(self.layer("time", stem))
        retention = F(1) - (F(1) - rounded_sigmoid(self.weights["decay"])) * dt
        self.ssm_state = retention * self.ssm_state + dt * rounded_tanh(self.layer("drive", stem))
        return self.layer("mix", self.ssm_state * rounded_sigmoid(self.layer("gate", stem)))

    def transformer_features(self, raw):
        stem = self.layer("stem", raw)
        q = self.layer("query", stem).reshape(2, 4)
        self.keys = (self.keys + [self.layer("key", stem)])[-128:]
        self.values = (self.values + [self.layer("value", stem)])[-128:]
        keys = np.asarray(self.keys).reshape(-1, 2, 4)
        values = np.asarray(self.values).reshape(-1, 2, 4)
        scores = np.cumsum(keys * q, axis=2, dtype=F)[:, :, -1] * F(.5)
        p = np.exp(scores - scores.max(axis=0))
        weighted_values = np.cumsum(p[..., None] * values, axis=0, dtype=F)[-1]
        attention = (weighted_values / np.cumsum(p, axis=0, dtype=F)[-1, :, None]).ravel()
        h = stem + self.layer("mix", attention)
        return h + self.layer("down", np.tanh(self.layer("up", h)))

    def adapt(self, tick, row, z, base, group):
        self.tickets[tick % 9] = tick, z.copy(), base.copy(), group
        if not row["supplied"] or (not row["physical"] and row["label"] < 0):
            return
        prior = self.tickets[int(row["source"]) % 9]
        if prior is None or prior[0] != row["source"]:
            return
        _, z, base, group = prior
        state = self.learners[group]
        phi = np.r_[z, F(1)]
        if row["physical"]:
            state["physical"] += 1
            estimate = base[C:] + state["weights"][:, W]
            estimate = estimate + np.cumsum(state["weights"][:, :W] * z, axis=1, dtype=F)[:, -1]
            error = row["target"] - estimate
            magnitude = max(abs(error))
            delta, decay = F(.18), F(.9995)
            confidence = np.clip(delta / max(magnitude, delta), F(.03), F(1))
            state["clipped"] += magnitude > delta
            cov = state["covariance"]
            gain = cov * phi
            denominator = np.cumsum(np.r_[decay / confidence, gain * phi], dtype=F)[-1]
            gain *= F(1) / denominator
            cov[:] = (cov * (F(1) - gain * phi) / decay).clip(F(.002), F(10))
            state["weights"][:] = (state["weights"] + np.outer(error.clip(-delta, delta), gain)).clip(F(-2), F(2))
        label = int(row["label"])
        if label >= 0:
            state["labels"] += 1
            hits = state["hits"]
            own = hits[label]
            centers = state["centers"]
            inv = inv_norm(z)
            similarities = inv * np.cumsum(centers * z, axis=1, dtype=F)[:, -1]
            competitor = (hits >= 2) & (np.arange(C) != label)
            other = max(np.r_[similarities[competitor], F(-1)])
            confidence = np.clip(F(1) + F(3.4) * (similarities[label] - other + F(.12)), F(.08), F(1)) if own >= 2 else F(1)
            state["discounted"] += confidence < F(.999)
            rate = F(1 if own == 0 else .38 if own < 4 else .16) * confidence
            centers[label] += rate * (inv * z - centers[label])
            centers[label] *= inv_norm(centers[label])
            hits[label] += 1

    def row(self, tick, row):
        raw, learn = row["raw"], row["learn"]
        group = self.competition.choose(raw, learn) if self.competition else 0
        self.centers.fill(F(100))
        self.centers[group] = 0
        if self.kind == 4:
            z, columns = self.transformer_features(raw), np.zeros(3, dtype=np.int32)
        elif self.kind == 3:
            z, columns = self.mamba_features(raw), np.zeros(3, dtype=np.int32)
        else:
            z, found, columns = self.features(raw)
            assert found == group
        base = self.layer("head", z)
        s = self.learners[group]
        y = base.copy()
        y[C:] += s["weights"][:, :W] @ z + s["weights"][:, W]
        if np.any(s["hits"]):
            y[:C] = np.where(s["hits"], F(8) * inv_norm(z) * (s["centers"] @ z) + F(.0175) * y[:C],
                             F(-.33) + F(.12) * y[:C].clip(F(-4), F(4)))
        if learn:
            self.adapt(tick, row, z, base, group)
        return (
            y, z, group, columns, self.competition.match.copy() if self.competition else np.zeros(5, F),
            self.competition.moment.copy() if self.competition else np.zeros(2, F), self.learners.copy(),
        )


def fixture(seed, capacity, pure):
    rng = np.random.default_rng(190843 + seed)
    n = capacity * 448
    rows = np.zeros(n, ROW)
    raw = rng.normal(0, .12, (n, X)).astype(F)
    raw[:, 18:44] *= .3
    raw[:, 47] = 0
    ix = np.arange(n)
    write = ix % 56 < 12
    for t in ix[write]:
        c = carrier(t // 56 % C, t // 448)
        raw[t, 18:31] += c * F(2.25)
        raw[t, 31:44] += c * F(2.25)
    raw[:, :47] *= rng.random((n, 47)) >= .10
    raw[write, 47] = 1
    raw[ix % 67 == 7, 1] = 6.5
    rows["raw"] = raw
    rows["label"] = -1
    if not pure:
        rows["learn"] = 1
        for t in range(n):
            delay = 8 if t % 11 < 8 else 0
            source = t - delay
            if source < 0:
                continue
            rows[t]["source"] = source
            rows[t]["target"] = rng.normal(.04, .24, 2)
            rows[t]["physical"] = source % 5 == 3 or delay == 0
            if source % 56 in (40, 41, 42):
                rows[t]["label"] = (source // 56 + 3 * (source // 448)) % C
            rows[t]["supplied"] = 1
    return rows


def compare(actual, expected, limit=1.e-5):
    errors = {}
    assert actual.shape == expected.shape
    for name in actual.dtype.names:
        a, b = actual[name], expected[name]
        if a.dtype.names:
            errors.update(compare(a, b, limit))
        elif a.dtype.kind in "iu":
            if not np.array_equal(a, b):
                where = np.argwhere(a != b)[0]
                raise AssertionError((name, where.tolist(), a[tuple(where)], b[tuple(where)]))
        else:
            worst = float(np.max(np.abs(a - b)))
            assert np.isfinite(worst) and worst < limit, (name, worst, np.unravel_index(np.abs(a-b).argmax(), a.shape))
            errors[name] = worst
    return errors


def symmetry_trace(exe, work, path, seed):
    _, wt = Checkpoint(path).load(sym=True)
    source, output = work / "sym_gate_input.bin", work / "sym_gate_output.bin"
    raw = fixture(seed, 1, True)["raw"].copy()
    raw.tofile(source)
    subprocess.run([str(exe), "trace-sym", str(path), str(source), str(output)], check=True)
    predictor = Predictor()
    states = np.zeros((16, W), F)
    expected = []
    for row in raw:
        ctx = np.r_[observation(row), row[47], np.minimum(F(2.35), abs(row[18:31])).mean()]
        indices = np.argsort(-(wt["routing"] @ ctx + wt["route_bias"]), kind="stable")[:3]
        drive = wt["proj.weight"].reshape(16, W, X)[indices] @ predictor.step(row)
        drive += wt["proj.bias"].reshape(16, W)[indices]
        changed = drive.copy()
        for j, col in enumerate(indices):
            edge = wt["connect"][col]
            np.add.at(changed[j], edge % W, wt["edge"][col] * drive[j, edge // W])
        a = sig(wt["tau"][indices] + wt["write"][indices] @ ctx)[:, None]
        states[indices] = a * states[indices] + (F(1) - a) * np.tanh(changed)
        state = states[indices]
        normed = state / (F(3) * np.sqrt((state * state).mean(axis=1, keepdims=True) + F(.0025)))
        z = normed.sum(axis=0)
        y = wt["head.weight"] @ z + wt["head.bias"]
        expected.append((y, z, indices))
    return compare(np.fromfile(output, SYM_TRACE), np.array(expected, dtype=SYM_TRACE))


def gate(args, work):
    exe = args.exe.resolve()
    source, output = work / "gate_input.bin", work / "gate_output.bin"
    results, hashes = [], {}
    for seed in range(3):
        for kind in range(5):
            weights = args.scale.resolve() / f"stage0_s{seed}_m{kind}.bin"
            hashes[weights.name] = digest(weights)
            for capacity in range(1, 6):
                for pure in (True, False):
                    rows = fixture(seed, capacity, pure)
                    rows.tofile(source)
                    subprocess.run([str(exe), "trace", str(weights), str(source), str(output), str(capacity)], check=True)
                    ref = Reference(weights, kind, capacity)
                    expected = np.array([ref.row(t, r) for t, r in enumerate(rows)], dtype=TRACE)
                    actual = np.fromfile(output, TRACE)
                    try:
                        errors = compare(actual, expected)
                        if kind < 2:
                            assert set(actual["group"]) == set(range(capacity))
                    except AssertionError as error:
                        raise AssertionError((seed, kind, capacity, pure, error)) from error
                    results.append(dict(seed=seed, model=kind, columns=12+4*capacity,
                                        api="step" if pure else "step_and_learn", ticks=len(rows), errors=errors))
        path = args.sym.resolve() / f"sym_s{seed}.bin"
        hashes[path.name] = digest(path)
        results.append(dict(seed=seed, model="symmetric", api="step", errors=symmetry_trace(exe, work, path, seed)))
        print(f"FP32 parity seed {seed} passed", flush=True)
    (args.work / "parity.json").write_text(json.dumps(dict(limit=1.e-5, executable=digest(exe),
                                                          weights=hashes, cases=results), indent=2), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("exe", type=Path)
    cli.add_argument("scale", type=Path)
    cli.add_argument("sym", type=Path)
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    # Per-case traces are disposable and can exceed 15 MB.
    with TemporaryDirectory(prefix="edge_adversarial_v1_parity_") as scratch:
        gate(args, Path(scratch))


if __name__ == "__main__":
    main()
