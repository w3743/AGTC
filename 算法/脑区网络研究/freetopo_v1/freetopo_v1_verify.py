"""Offline NumPy reference and executable acceptance gates for FreeTopo v1."""

import argparse
import hashlib
import json
import platform
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

F = np.float32
X, W, C, O = 48, 56, 8, 10
TEMPLATES = [0, 5, 10, 15]
ROOT = Path(__file__).resolve().parent
HEADER = struct.Struct("<8s6I")
ROW = np.dtype([
    ("raw", "<f4", X), ("flags", "<u4"), ("source", "<u8"),
    ("physical", "<u4"), ("target", "<f4", 2), ("label", "<i4"),
    ("write_key", "<i4"), ("read_key", "<i4"), ("value", "<f4", 16), ("gate", "<f4"),
])
EDGES = np.dtype([("src", "<u4"), ("dst", "<u4"), ("weight", "<f4")])
GROUP = np.dtype([
    ("equilibrium", "<f4", 4), ("residual", "<f4", 2), ("start", "<u8"),
    ("freeze", "<u8"), ("capped", "<u4"), ("cue_count", "<u4"), ("cues", "<f4", (8, 13)),
    ("centers", "<f4", (C, W)), ("hits", "<u4", C), ("weights", "<f4", (2, W+1)),
    ("covariance", "<f4", W+1), ("physical", "<u4"), ("labels", "<u4"),
    ("clipped", "<u4"), ("discounted", "<u4"), ("covered", "<u4"),
])
TRACE = np.dtype([
    ("y", "<f4", O), ("z", "<f4", W), ("states", "<f4", (32, W)),
    ("weights", "<f4", 3), ("delta", "<f4", 16), ("ids", "<i4", 3),
    ("chosen", "<i4"), ("allocated", "<i4"), ("open", "<i4"), ("support", "<i4"),
    ("tick", "<u8"), ("stale", "<u8"), ("frozen", "<u8"), ("match", "<f4", 5),
    ("moment", "<f4", 2), ("novelty", "<u4"),
    ("groups", GROUP, 5),
])


def sum32(x, axis=-1):
    return np.cumsum(x, axis=axis, dtype=F).take(-1, axis=axis)


def dot(a, b):
    return sum32(a * b)


def inv_norm(x):
    return F(1) / np.sqrt(max(dot(x, x), F(1e-7)))


def limited(x, limit):
    return np.clip(np.where(np.isfinite(x), x, F(0)), -limit, limit)


def fnv1a(payload):
    value = 2166136261
    for byte in payload:
        value = ((value ^ byte) * 16777619) & 0xffffffff
    return value


class Checkpoint:
    def __init__(self, path):
        data = path.read_bytes()
        magic, version, self.mode, self.tanh, self.delta, size, crc = HEADER.unpack_from(data)
        assert magic == b"FTOPv1\r\n" and version == 1
        assert self.mode in (0, 1) and self.tanh in (0, 1) and self.delta in (0, 1)
        self.data = data[HEADER.size:]
        assert len(self.data) == size and fnv1a(self.data) == crc
        self.offset = 0
        self.head = self.linear(X_in=W, X_out=O)
        self.temperature = self.array("<f8", 1)[0]
        self.columns = []
        for _ in range(16):
            self.columns.append((
                self.linear(X, W), self.array("<f8", 5), self.array(EDGES, 32),
                self.linear(X, 1), self.array("<f4", W),
            ))
        assert self.offset == len(self.data)

    def array(self, dtype, *shape):
        data = np.frombuffer(self.data, dtype, count=int(np.prod(shape)), offset=self.offset)
        self.offset += data.nbytes
        return data.reshape(shape)

    def linear(self, X_in, X_out):
        return self.array("<f4", X_out, X_in), self.array("<f4", X_out)


def affine(layer, x):
    matrix, bias = layer
    return dot(matrix, x) + bias


def observation(frame):
    axes = (frame[:6], frame[6:12], frame[12:15], frame[15:18])
    valid = [x[(x != 0) & (np.abs(x) <= 3)] for x in axes]
    return np.asarray([sum32(x) / F(len(x)) if len(x) else 0 for x in valid], F)


class Predictor:
    def __init__(self):
        self.level = np.zeros(4, F)
        self.velocity = np.zeros(4, F)
        self.previous = np.zeros(18, F)
        self.age = np.zeros(18, np.int32)
        self.cues = np.zeros(26, F)
        self.writing = False

    def step(self, raw):
        x = raw.copy()
        self.age = np.where(raw[:18] == self.previous, np.minimum(15, self.age + 1), 0)
        self.previous[:] = raw[:18]
        for j, sl in enumerate((slice(0, 6), slice(6, 12), slice(12, 15), slice(15, 18))):
            predicted = self.level[j] + F(.72) * self.velocity[j]
            error = raw[sl] - predicted
            valid = (raw[sl] != 0) & (self.age[sl] < 3)
            evidence = error[valid & (np.abs(error) <= F(2.6))]
            change = sum32(evidence.clip(F(-.25), F(.25))) / F(len(evidence)) if len(evidence) else F(0)
            self.level[j] = predicted + F(.78) * change
            self.velocity[j] = F(.72) * self.velocity[j] + F(.16) * change
            error = (raw[sl] - self.level[j]).clip(F(-.2), F(.2))
            x[sl] = self.level[j] + np.where(valid, F(.11) * error, F(0))
        write = raw[47] > F(.5)
        x[18:44] = 0
        if write:
            if not self.writing:
                self.cues.fill(0)
            v = raw[18:44]
            keep = (v != 0) & (np.abs(v) <= F(2.35))
            self.cues[keep] += F(.38) * (v[keep] - self.cues[keep]).clip(F(-1), F(1))
            x[18:44] = self.cues
        self.writing = write
        x[44:47] = x[44:47].clip(F(-1), F(1))
        return x


class Learner:
    def __init__(self):
        self.centers = np.zeros((C, W), F)
        self.hits = np.zeros(C, np.uint32)
        self.weights = np.zeros((2, W + 1), F)
        self.covariance = np.full(W + 1, 4, F)
        self.physical = self.labels = self.clipped = self.discounted = 0

    def tracking(self, z, initial):
        values = np.concatenate((initial[:, None], self.weights[:, :W] * z), axis=1)
        return sum32(values)

    def predict(self, base, z):
        result = base.copy()
        result[C:] += self.tracking(z, self.weights[:, W])
        if np.any(self.hits):
            result[:C] = np.where(self.hits, F(8) * inv_norm(z) * dot(self.centers, z) + F(.0175) * base[:C],
                                  F(-.33) + F(.12) * base[:C].clip(F(-4), F(4)))
        return result

    def learn(self, z, base, physical, target, label):
        if physical:
            self.physical += 1
            error = target - self.tracking(z, base[C:] + self.weights[:, W])
            magnitude = max(np.abs(error))
            delta, decay = F(.18), F(.9995)
            confidence = np.clip(delta / max(magnitude, delta), F(.03), F(1))
            self.clipped += magnitude > delta
            phi = np.r_[z, F(1)]
            gain = self.covariance * phi
            gain *= F(1) / sum32(np.r_[decay / confidence, gain * phi])
            self.covariance[:] = (self.covariance * (F(1) - gain * phi) / decay).clip(F(.002), F(10))
            self.weights[:] = (self.weights + np.outer(error.clip(-delta, delta), gain)).clip(F(-2), F(2))
        if 0 <= label < C:
            inv = inv_norm(z)
            similarities = inv * dot(self.centers, z)
            other = max(np.r_[similarities[(self.hits >= 2) & (np.arange(C) != label)], F(-1)])
            n = self.hits[label]
            confidence = (np.clip(F(1) + F(3.4) * (similarities[label] - other + F(.12)), F(.08), F(1))
                          if n >= 2 else F(1))
            self.discounted += confidence < F(.999)
            self.labels += 1
            center = self.centers[label]
            rate = F(1 if n == 0 else .38 if n < 4 else .16) * confidence
            center += rate * (inv * z - center)
            center *= inv_norm(center)
            self.hits[label] += 1


class Group:
    def __init__(self):
        self.learner = Learner()
        self.cues = np.zeros((8, 13), F)
        self.cue_count = 0
        self.residual = np.zeros(2, F)
        self.equilibrium = np.zeros(4, F)
        self.delta = np.zeros((8, 16), F)
        self.start = self.freeze = 0
        self.capped = False

    def similarity(self, cue, start=0, stop=8):
        return max(np.r_[np.abs(dot(self.cues[start:min(stop, self.cue_count)], cue)), F(0)])

    def record(self, cue):
        if self.cue_count:
            similarities = dot(self.cues[:self.cue_count], cue)
            i = int(similarities.argmax())
            if similarities[i] >= F(.84):
                center = self.cues[i]
                center += F(.19) * (cue - center)
                center *= inv_norm(center)
                return
        if self.cue_count < len(self.cues):
            self.cues[self.cue_count] = cue
            self.cue_count += 1


class CueWindow:
    def __init__(self):
        self.samples = []

    def step(self, raw):
        write = raw[47] > F(.5)
        if write:
            self.samples.append(raw[18:44].copy())
        if not self.samples or (write and len(self.samples) != 3):
            return None
        seq = np.asarray(self.samples, F)
        if not write:
            self.samples.clear()
        keep = (seq != 0) & (np.abs(seq) <= F(2.35))
        counts = np.maximum(1, keep.sum(axis=0)).astype(F)
        near, visual = (sum32(np.where(keep, seq, F(0)), axis=0) / counts).reshape(2, 13)
        if dot(near, near) < F(.25):
            return None
        if dot(near, visual) * inv_norm(near) * inv_norm(visual) > F(.56):
            near = near + F(.30) * visual
        return (not write, near * inv_norm(near))


class Reference:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.states = np.zeros((32, W), F)
        self.groups = [Group() for _ in range(5)]
        self.predictor = Predictor()
        self.cue_window = CueWindow()
        self.pending_cue = None
        self.have_cue = False
        self.partial_match = np.zeros(5, F)
        self.match = np.zeros(5, F)
        self.moment = np.zeros(2, F)
        self.energy = np.asarray([.05, .01], F)
        self.prev = np.zeros(4, F)
        self.candidate = None
        self.pending_residual = np.zeros(2, F)
        self.tickets = {}
        self.open = self.chosen = self.tick = self.stale = self.frozen = self.novelty = 0
        self.allocated = 1
        self.growth = self.consolidate = True

    def recruit(self, equilibrium, cue, residual, donor=-1):
        self.open = self.allocated
        g = self.groups[self.open]
        self.allocated += 1
        g.start = self.tick
        g.equilibrium[:] = equilibrium
        g.residual[:] = residual
        if donor >= 0:
            g.cues[:] = self.groups[donor].cues
            g.cue_count = self.groups[donor].cue_count
        g.record(cue)
        self.match[self.open] = F(1)

    @staticmethod
    def distance(a, b):
        d = (a - b) / np.asarray([.075, .23], F)
        return dot(d, d)

    def compete(self, raw, sample, learn):
        x, y, _, _ = self.prev
        p, q, a, b = sample
        e, f = np.clip([p - (F(.925)*x + F(.018)*y + F(.055)*a),
                        q - (F(.925)*y - F(.018)*x + F(.055)*b)], F(-.45), F(.45))
        self.prev = sample
        self.moment += F(.004) * (np.asarray([e*a + f*b, e*y - f*x], F) - self.moment)
        self.energy += F(.004) * (np.asarray([a*a+b*b, x*x+y*y], F) - self.energy)
        residual = self.moment / self.energy.clip(min=F(.008))

        complete, cue = self.pending_cue if self.pending_cue is not None else (False, None)
        if cue is not None:
            self.have_cue = True
            self.match = np.maximum(self.partial_match, [g.similarity(cue, 4) for g in self.groups])
        self.pending_cue = self.cue_window.step(raw)
        if self.pending_cue is not None:
            preview = self.pending_cue[1]
            self.partial_match = np.asarray([g.similarity(preview, 0, 4) for g in self.groups], F)

        ready = self.groups[:self.allocated]
        distance = np.asarray([self.distance(residual, g.residual) for g in ready], F)
        use_cue = np.asarray([self.have_cue and g.cue_count > 0 for g in ready])
        match = self.match[:self.allocated]
        cost = np.where(use_cue, F(15) * (F(.70) - match).clip(min=F(0)), F(0))
        self.chosen = int((cost + distance.clip(max=F(4))).argmin())
        familiar = np.any((~use_cue | (match >= F(.515))) & (distance <= F(1.12)))
        group = self.groups[self.open]
        if learn and not group.freeze:
            if self.chosen == self.open:
                if complete:
                    group.record(cue)
                    self.match[self.open] = group.similarity(cue)
                group.residual += F(.0035) * (residual - group.residual)
                if self.open:
                    group.equilibrium += F(.0035) * (sample - group.equilibrium)
        elif learn and complete and self.growth and self.allocated < 5:
            if familiar:
                self.novelty = 0
            else:
                consistent = (self.novelty and abs(dot(self.candidate, cue)) > F(.48)
                              and self.distance(self.pending_residual, residual) < F(.65))
                self.novelty = self.novelty + 1 if consistent else 1
                self.candidate, self.pending_residual = cue, residual
                if self.novelty >= 2:
                    donor = int(match.argmax())
                    self.recruit(sample, cue, residual, donor if match[donor] > F(.85) else -1)
                    self.novelty = 0

    def backbone(self, raw, sample):
        group = self.groups[self.chosen]
        columns = self.checkpoint.columns
        prototypes = TEMPLATES if self.chosen else list(range(16))
        params = np.asarray([columns[i][1] for i in prototypes[:-1]])
        if self.chosen and not self.checkpoint.mode:
            w = params[:, :4]
            w -= w[0].copy()
            w[2] *= 1.5 / max(np.abs(w[2]).sum(), 1e-12)
            params[:, 4] = [0, params[1, 4] - params[0, 4], -2.5]
            sample = sample - group.equilibrium
        if self.checkpoint.mode:
            params = params.astype(F)
        score = np.cumsum(params[:, :4] * sample, axis=1)[:, -1] + params[:, 4]
        order = np.argsort(-score, kind="stable")
        if self.checkpoint.mode:
            weights = np.asarray([.5, .5, 1], F)
            support = 2
        else:
            s = ((score - max(score)) * (.5 / self.checkpoint.temperature))[order]
            relevant = s > -1
            candidates = s[relevant]
            count = np.arange(1, len(candidates) + 1)
            average = np.cumsum(candidates) / count
            variance = np.cumsum(candidates*candidates) / count - average*average
            threshold = average - np.sqrt(np.maximum(0, 1/count - variance))
            admissible = np.flatnonzero(threshold < candidates)
            prob = np.maximum(s - threshold[admissible[-1]], 0)**2
            support = int(np.count_nonzero(prob))
            leading = prob[:2]
            leading = leading / leading.sum() if support > 2 else leading
            weights = np.asarray([*leading, 1], F)
        ids = np.asarray([*order[:2], len(prototypes)-1], np.int32)
        ids[weights == 0] = -1
        x = self.predictor.step(raw)
        centered = x.copy()
        centered[:18] -= np.repeat(group.equilibrium, [6, 6, 3, 3])
        z = np.zeros(W, F)
        offset = 12 + 4*self.chosen if self.chosen else 0
        floor = F(.55 if self.checkpoint.tanh else .45)
        for lane, (i, w) in enumerate(zip(ids, weights)):
            if i < 0:
                continue
            slow = lane == 2
            drive_params, _, edges, gate_params, rate = columns[prototypes[i]]
            state = self.states[offset+i]
            drive = affine(drive_params, x)
            np.add.at(drive, edges["dst"], edges["weight"] * state[edges["src"]])
            logit = affine(gate_params, x if slow else centered)[0]
            with np.errstate(over="ignore"):
                gate = F(1) / (F(1) + F(np.exp(-np.float64(logit))))
            remaining = F(1)-w
            exposure = F(1) if slow else w * (F(2)-w) * (F(1) + remaining * remaining)
            modulation = gate if slow else floor + (F(1)-floor) * gate
            gain = rate * (min(F(exposure), F(1)) * modulation)
            update = np.tanh(drive.astype(np.float64)).astype(F) if self.checkpoint.tanh else drive / (F(1) + np.abs(drive))
            state[:] = (state + np.minimum(gain, F(1)) * (update - state)).clip(F(-1), F(1))
            z += w * state
        return z, ids, weights, support

    def step(self, row):
        raw = limited(row["raw"], F(1e6))
        learn = bool(row["flags"] & 1)
        sample = observation(raw)
        self.compete(raw, sample, learn)
        z, ids, weights, support = self.backbone(raw, sample)
        base = affine(self.checkpoint.head, z)
        group = self.groups[self.chosen]
        output = group.learner.predict(base, z)
        delta_read = np.zeros(16, F)
        if self.checkpoint.delta:
            writing, reading = int(row["write_key"]), int(row["read_key"])
            gate = row["gate"]
            if (not group.freeze and 0 <= writing < 8 and np.isfinite(gate) and gate > 0
                    and np.isfinite(row["value"]).all()):
                gate = min(F(1), gate)
                value = limited(row["value"], F(1))
                entry = group.delta[writing]
                entry[:] = value if gate == F(1) else entry + gate * (value - entry)
            if 0 <= reading < 8:
                delta_read = group.delta[reading].copy()
        if learn:
            self.tickets[self.tick % 9] = (self.tick, self.chosen, z, base)
            physical = bool(row["physical"]) and np.isfinite(row["target"]).all()
            label = int(row["label"]) if 0 <= row["label"] < C else -1
            if row["flags"] & 2 and (physical or label >= 0):
                source = int(row["source"])
                slot = source % 9
                old = self.tickets.get(slot)
                if old is None or old[0] != source or not self.tick-8 <= source <= self.tick:
                    self.stale += 1
                else:
                    del self.tickets[slot]
                    _, prior, historical, uncorrected = old
                    if self.groups[prior].freeze:
                        self.frozen += 1
                    else:
                        self.groups[prior].learner.learn(historical, uncorrected, physical, limited(row["target"], F(1e6)), label)
            current = self.groups[self.open]
            if self.consolidate and not current.freeze:
                age = self.tick + 1 - current.start
                resolved = (age >= 3600 and current.learner.physical >= 600
                            and np.count_nonzero(current.learner.hits) == C)
                if resolved or age >= 8400:
                    current.freeze, current.capped = self.tick + 1, not resolved
        self.tick += 1
        return output, z, ids, weights, support, delta_read

    def prepare(self, capacity, lifecycle):
        if capacity > 1:
            self.groups[0].record(np.eye(13, dtype=F)[12])
        for g in range(1, capacity):
            cue = np.eye(13, dtype=F)[g-1]
            self.recruit([F(g)/F(3), 0, 0, 0], cue, [0, 0])
        self.growth = self.consolidate = lifecycle

    def trace(self, row):
        y, z, ids, weights, support, delta = self.step(row)
        result = np.empty((), dtype=TRACE)
        result[()] = (y, z, self.states, weights, delta, ids, self.chosen, self.allocated, self.open,
                      support, self.tick, self.stale, self.frozen, self.match, self.moment, self.novelty,
                      [group_state(g) for g in self.groups])
        return result


def group_state(g):
    p = g.learner
    return (g.equilibrium, g.residual, g.start, g.freeze, g.capped, g.cue_count, g.cues,
            p.centers, p.hits, p.weights, p.covariance, p.physical, p.labels, p.clipped, p.discounted,
            np.count_nonzero(p.hits))


def fixture(seed, capacity, learn, ticks=None):
    rng = np.random.default_rng(487110 + seed)
    count = ticks if ticks is not None else 160 * capacity
    rows = np.zeros(count, ROW)
    raw = rows["raw"]
    raw[:] = rng.normal(0, .08, size=raw.shape)
    raw[:, 18:44] *= F(.1)
    raw[:, 47] = 0
    for g, subset in enumerate(np.array_split(np.arange(count), capacity)):
        raw[subset, :6] += F(g) / F(3)
        write = subset[(subset % 40) < 12]
        axis = g-1 if g else 12
        raw[write, 18+axis] += F(1)
        raw[write, 31+axis] += F(1.2)
        raw[write, 47] = F(1)
    rows["label"] = -1
    rows["write_key"] = -1
    rows["read_key"] = -1
    if learn:
        rows["flags"] = 1
        for t in range(8, count):
            if t % 19 in (1, 2):
                rows[t]["flags"] = 0
                continue
            delay = (0, 3, 8, 9)[t % 4]
            source = max(0, t-delay)
            rows[t]["flags"] = 3
            rows[t]["source"] = source
            rows[t]["target"] = rng.normal(.04, .24, 2)
            rows[t]["physical"] = 1
            rows[t]["label"] = source % C if source % 3 == 0 else -1
    rows["read_key"] = (np.arange(count)//9) % 8
    rows["write_key"][::3] = rows["read_key"][::3]
    rows["value"] = rng.uniform(-2, 2, size=(count, 16))
    rows["gate"] = np.asarray([1., .4, 3., 0., -.5, .1, .9], F)[np.arange(count) % 7]
    # Extreme frames and malformed online events, including an unissued future stamp.
    raw[5::13, 12:18] = F(1e7)
    raw[7::13, :6] = -F(1e7)
    raw[12::53, 3] = np.nan
    raw[18::53, 24] = np.inf
    raw[20::53, 47] = -np.inf
    rows["value"][9::3, 2] = np.nan
    rows["gate"][12::15] = -np.inf
    rows["target"][15::17, 1] = np.nan
    rows["label"][18::37] = C
    rows["source"][23::31] = np.uint64(2**64-1)
    rows["write_key"][36::51] = 8
    return rows


def lifecycle_fixture(capped):
    count = 8680 if capped else 3880
    rows = np.zeros(count, ROW)
    raw = rows["raw"]
    boundary = 8400 if capped else 3600
    for t in range(count):
        rows[t]["flags"] = 3
        rows[t]["source"] = t - 1 if t else 0
        rows[t]["physical"] = not capped or t >= boundary
        rows[t]["label"] = -1 if capped else t % C
        rows[t]["target"] = [F(.04), F(-.08)]
        rows[t]["write_key"] = -1
        rows[t]["read_key"] = 0
        if t % 56 < 12:
            axis = 0 if t < boundary else 10
            raw[t, [18+axis, 31+axis, 47]] = F(1)
    return rows


def compare(actual, expected, errors, prefix=""):
    for field in actual.dtype.names:
        a, b = actual[field], expected[field]
        name = prefix + field
        if a.dtype.names:
            compare(a, b, errors, name+".")
        elif a.dtype.kind in "iu":
            if not np.array_equal(a, b):
                raise AssertionError((name, a.tolist(), b.tolist()))
        else:
            worst = float(np.max(np.abs(a-b)))
            if not np.isfinite(worst) or worst > 1e-5:
                where = np.unravel_index(np.abs(a-b).argmax(), a.shape)
                raise AssertionError((name, worst, where, a[where].item(), b[where].item()))
            errors[name] = max(errors.get(name, 0), worst)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bit_equal(a, b):
    return np.array_equal(np.ascontiguousarray(a).view(np.uint8),
                          np.ascontiguousarray(b).view(np.uint8))


def run_case(exe, model, rows, directory, capacity, lifecycle=False):
    source, output = directory / "input.bin", directory / "output.bin"
    rows.tofile(source)
    cmd = [str(exe), "trace", str(model), str(source), str(output), str(capacity)]
    if lifecycle:
        cmd += ["1"]
    subprocess.run(cmd, check=True)
    assert output.stat().st_size == len(rows)*TRACE.itemsize
    ref = Reference(Checkpoint(model))
    ref.prepare(capacity, lifecycle)
    errors = {}
    visited, supports = set(), set()
    isolated = 0
    max_z = max_state = 0.
    previous = np.zeros((32, W), F)
    observed = np.memmap(output, dtype=TRACE, mode="r", shape=len(rows))
    allocated = 1
    recruits = []
    for t, (row, actual) in enumerate(zip(rows, observed)):
        try:
            compare(actual, ref.trace(row), errors)
        except AssertionError as exc:
            raise AssertionError((model.name, capacity, lifecycle, t, exc)) from exc
        chosen = int(actual["chosen"])
        offset = 12 + 4*chosen if chosen else 0
        inactive = np.ones(32, bool)
        ids = actual["ids"]
        inactive[offset + ids[ids >= 0]] = False
        assert bit_equal(actual["states"][inactive], previous[inactive]), t
        max_state = max(max_state, float(np.max(np.abs(actual["states"]))))
        assert max_state <= 1.
        max_z = max(max_z, float(np.max(np.abs(actual["z"]))))
        assert max_z <= 2.000004
        isolated += int(inactive.sum())
        previous = actual["states"]
        visited.add(chosen)
        supports.add(int(actual["support"]))
        if int(actual["allocated"]) > allocated and lifecycle:
            assert chosen < int(actual["allocated"]) - 1
            allocated = int(actual["allocated"])
            recruits.append(t)
        if t and lifecycle:
            frozen_before = observed[t-1]["groups"]["freeze"] > 0
            assert bit_equal(actual["groups"][frozen_before], observed[t-1]["groups"][frozen_before]), t
    summary = dict(ticks=len(rows), visited=sorted(visited), supports=sorted(supports),
                   max_abs_z=max_z, max_abs_state=max_state, inactive_state_checks=isolated,
                   max_error=max(errors.values()),
                   field_errors=errors, stale=int(observed[-1]["stale"]), frozen=int(observed[-1]["frozen"]),
                   freeze=[int(x) for x in observed[-1]["groups"]["freeze"]],
                   capped=[bool(x) for x in observed[-1]["groups"]["capped"]], recruits=recruits)
    del observed
    if lifecycle:
        no_growth = directory/"control.bin"
        subprocess.run([*cmd[:-3], str(no_growth), str(capacity), "2"], check=True)
        control = np.memmap(no_growth, dtype=TRACE, mode="r", shape=len(rows))
        observed = np.memmap(output, dtype=TRACE, mode="r", shape=len(rows))
        assert recruits
        stop = recruits[0]+1
        for name in ("y", "z", "states", "weights", "ids", "chosen"):
            assert bit_equal(observed[name][:stop], control[name][:stop]), name
        assert np.all(control["allocated"] == 1)
        summary["recruitment_output_bit_equal"] = True
        del observed, control
        no_growth.unlink()
    return summary


def variant(path, original, *, mode=0, tanh=0, delta=0):
    data = original.read_bytes()
    magic, version, _, _, _, size, crc = HEADER.unpack_from(data)
    path.write_bytes(HEADER.pack(magic, version, mode, tanh, delta, size, crc) + data[HEADER.size:])
    return path


def support_boundary(exe, original, scratch):
    output = scratch / "output.bin"
    path = scratch / "support_boundary.ftbin"
    data = original.read_bytes()
    header = HEADER.unpack_from(data)
    payload = bytearray(data[HEADER.size:])
    head = (W*O+O)*4
    stride = (X+1)*W*4 + 40 + 32*EDGES.itemsize + (X+1+W)*4
    struct.pack_into("<d", payload, head, 1.)
    for i in range(16):
        route = head + 8 + i*stride + (X+1)*W*4
        struct.pack_into("<5d", payload, route, 2. if i == 0 else 0., 0., 0., 0., 0.)
    path.write_bytes(HEADER.pack(*header[:2], 0, 0, 0, len(payload), fnv1a(payload))+payload)
    rows = np.zeros(3, ROW)
    rows["raw"][1, :6] = F(1)
    rows["raw"][2, :6] = F(-1)
    rows["label"] = rows["read_key"] = rows["write_key"] = -1
    result = run_case(exe, path, rows, scratch, 1)
    trace = np.fromfile(output, TRACE)
    assert np.array_equal(trace["support"], [15, 1, 14])
    assert np.array_equal(trace["ids"], [[0, 1, 15], [0, -1, 15], [1, 2, 15]])
    assert np.array_equal(trace["weights"], [[.5, .5, 1.], [1., 0., 1.], [.5, .5, 1.]])
    return result


def delta_boundary(exe, original, scratch):
    enabled = variant(scratch/"delta_boundary.ftbin", original, delta=1)
    coordinate = np.arange(16, dtype=F) / F(15)
    rows = np.zeros(4104, ROW)
    rows["label"] = -1
    rows["write_key"] = rows["read_key"] = -1
    rows["write_key"][:7] = [2, -1, 2, 2, 2, 9, 2]
    rows["read_key"][:7] = [2, 0, 2, 2, 2, 2, 9]
    rows["value"] = coordinate
    rows["value"][2:4] *= F(-1)
    rows["value"][4, 1] = np.nan
    rows["gate"][:8] = [1, 1, .5, 2, 1, 1, 1, 1]
    rows["write_key"][7] = 4
    rows["read_key"][[7, 4103]] = 4
    result = run_case(exe, enabled, rows, scratch, 1)
    output = scratch/"output.bin"
    active = np.fromfile(output, TRACE)
    expected = np.asarray([coordinate, np.zeros(16, F), np.zeros(16, F), -coordinate,
                           -coordinate, -coordinate, np.zeros(16, F)], F)
    assert bit_equal(active["delta"][:7], expected)
    assert bit_equal(active["delta"][7], coordinate) and bit_equal(active["delta"][4103], coordinate)
    disabled = variant(scratch/"delta_disabled.ftbin", original)
    inactive = run_case(exe, disabled, rows, scratch, 1)
    control = np.fromfile(output, TRACE)
    assert not np.any(control["delta"])
    for name in TRACE.names:
        if name != "delta":
            assert bit_equal(active[name], control[name]), name
    return {"on": result, "off": inactive, "exact_overwrite_and_prediction_invariance": True,
            "exact_retention_delay": 4096}


def delivery_boundary(exe, model, scratch):
    rows = np.zeros(31, ROW)
    rows["label"] = rows["write_key"] = rows["read_key"] = -1
    rows["flags"][[0, 10]] = 1
    # The tick-0 ticket is still resident when delivery arrives at tick 10.
    for tick, source in [(10, 0), (18, 10), (19, 10), (21, 21), (22, 21), (30, 31)]:
        rows[tick]["flags"] = 3
        rows[tick]["source"] = source
        rows[tick]["physical"] = 1
        rows[tick]["target"] = [1., -1.]
    rows["target"][30, 0] = np.nan
    rows["label"][30] = C
    result = run_case(exe, model, rows, scratch, 1)
    trace = np.fromfile(scratch/"output.bin", TRACE)
    selected = [0, 10, 18, 19, 21, 22, 30]
    assert np.array_equal(trace["groups"]["physical"][selected, 0], [0, 0, 1, 1, 2, 2, 2])
    assert np.array_equal(trace["stale"][selected], [0, 1, 1, 2, 2, 3, 3])
    return result


def invalid_models(exe, model, directory):
    data = model.read_bytes()
    header = HEADER.unpack_from(data)
    payload = data[HEADER.size:]
    bad = {
        "truncated_header": data[:9], "truncated_payload": data[:-1],
        "trailing_payload": data+b"\0", "bad_magic": b"bad"+data[3:],
        "bad_crc": data[:-1]+bytes([data[-1] ^ 1]),
    }
    for index, name in ((1, "bad_version"), (2, "bad_route"), (3, "bad_recurrence"),
                        (4, "bad_delta"), (5, "bad_size")):
        fields = list(header)
        fields[index] = 0xffffffff
        bad[name] = HEADER.pack(*fields) + payload
    col = (W*O + O)*4 + 8
    edge = col + (X*W + W)*4 + 40
    rate = edge + 32*EDGES.itemsize + (X+1)*4
    for name, offset, fmt, value in (
        ("nan_head", 0, "<f", float("nan")), ("inf_drive", col, "<f", float("inf")),
        ("zero_temperature", (W*O+O)*4, "<d", 0), ("nan_router", edge-40, "<d", float("nan")),
        ("edge_endpoint", edge, "<I", W), ("unbounded_edge", edge+8, "<f", .9),
        ("invalid_rate", rate, "<f", 1.1),
    ):
        corrupt = bytearray(payload)
        struct.pack_into(fmt, corrupt, offset, value)
        bad[name] = HEADER.pack(*header[:-1], fnv1a(corrupt)) + corrupt
    source, output, rejected = directory / "empty.bin", directory / "output.bin", []
    source.write_bytes(b"")
    for name, content in bad.items():
        path = directory / f"{name}.ftbin"
        path.write_bytes(content)
        run = subprocess.run([str(exe), "trace", str(path), str(source), str(output), "1"],
                             capture_output=True, text=True)
        assert run.returncode > 0, (name, run.returncode, run.stdout, run.stderr)
        rejected.append(name)
    assert len(rejected) == len(bad)
    return rejected


def training_gate(exe, models, scratch):
    import re
    import torch
    from freetopo_v1_model import MGU, load_checkpoint, make
    from diff_routing_v2_tests import check_entmax

    torch.set_num_threads(2)
    entmax = check_entmax(make_model=lambda kind, seed: make(seed), kinds=(MGU,))
    result = []
    for path in models:
        match = re.fullmatch(r"stage0_s(\d+)(?:_nodelta)?\.ftbin", path.name)
        seed = int(match.group(1)) if match else 0
        model = load_checkpoint(path.with_name(f"model_s{seed}_m{MGU}.pt"), seed) if match else make(seed).eval()
        rows = fixture(seed, 1, False)[:96]
        raw = limited(rows["raw"], F(1e6))
        predictor = Predictor()
        encoded = np.asarray([predictor.step(x) for x in raw], F)
        source, output = scratch/"input.bin", scratch/"output.bin"
        rows.tofile(source)
        subprocess.run([str(exe), "trace", str(path), str(source), str(output), "1"], check=True)
        trace = np.fromfile(output, TRACE)
        raw, encoded = torch.from_numpy(raw)[None], torch.from_numpy(encoded)[None]
        with torch.no_grad():
            y, z = model(raw, encoded, with_features=True, capped=True)
            y_error = float(np.max(np.abs(trace["y"] - y[0].numpy())))
            z_error = float(np.max(np.abs(trace["z"] - z[0].numpy())))
            assert max(y_error, z_error) <= 1e-5, (seed, y_error, z_error)
            changed = encoded.clone()
            changed[:, 48:] *= 5
            assert torch.equal(model(raw, changed, capped=True)[:, :48], y[:, :48])
            growing = make(seed).eval()
            probe = raw[:, :32], encoded[:, :32]
            transitions = []
            for target in (16, 24, 32):
                before = growing(*probe)
                growing.grow(target)
                after = growing(*probe)
                assert torch.equal(before.view(torch.int32), after.view(torch.int32))
                transitions.append(dict(edges=target, bit_equal=True))

        growing = growing.double()
        raw_grad, encoded_grad = (x[:, :8].double() for x in probe)
        fitted_edge = growing.edge.detach()
        fresh = fitted_edge[15, 24].detach().clone().requires_grad_()
        select = torch.zeros_like(fitted_edge)
        select[15, 24] = 1.

        def devgrow_probe(value):
            edge = fitted_edge + select * value
            return torch.func.functional_call(growing, {"edge": edge}, (raw_grad, encoded_grad))[0, -1]

        assert torch.autograd.gradcheck(devgrow_probe, (fresh,), eps=1e-6, atol=1e-7)
        grad = torch.autograd.functional.jacobian(devgrow_probe, fresh).abs().max().item()
        assert grad > 1e-8, (seed, grad)
        result.append(dict(model=path.name, native_y_error=y_error, native_z_error=z_error, causal=True,
                           devgrow=transitions, devgrow_gradcheck=True, new_edge_jacobian_max=grad))
    return {"entmax": entmax, "models": result, "torch": str(torch.__version__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("weights", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"runs"/"parity.json")
    parser.add_argument("--lifecycle", action="store_true")
    parser.add_argument("--torch", action="store_true")
    args = parser.parse_args()
    if platform.machine() != "aarch64" or "microsoft" not in platform.release().lower():
        raise RuntimeError("Run verification from the local ARM64 WSL2 environment")
    args.output = args.output.resolve()
    if not args.output.is_relative_to(ROOT):
        raise ValueError("Verification output must remain in the FreeTopo research directory")
    exe = args.executable.resolve()
    models = [p.resolve() for p in args.weights]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cases = []
    with tempfile.TemporaryDirectory(prefix="parity_", dir=args.output.parent) as directory:
        scratch = Path(directory)
        for seed, model in enumerate(models):
            for capacity in range(1, 6):
                for learn in (False, True):
                    evidence = run_case(exe, model, fixture(seed, capacity, learn), scratch, capacity)
                    assert set(range(capacity)) == set(evidence["visited"]), evidence
                    if learn:
                        assert evidence["stale"] > 0
                    cases.append(dict(model=model.name, capacity=capacity, learn=learn, **evidence))
            print(f"FP32 trace passed for {model.name}", flush=True)
        for mode, tanh, delta in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            tagged = variant(scratch/f"r{mode}_t{tanh}_d{delta}.ftbin", models[0], mode=mode, tanh=tanh, delta=delta)
            evidence = run_case(exe, tagged, fixture(0, 5, True, ticks=4096 if delta else None), scratch, 5)
            cases.append(dict(model=tagged.name, capacity=5, learn=True, **evidence))
            print(f"FP32 trace passed for {tagged.name}", flush=True)
        if args.lifecycle:
            for capped, boundary in [(False, 3600), (True, 8400)]:
                evidence = run_case(exe, models[0], lifecycle_fixture(capped), scratch, 1, lifecycle=True)
                assert evidence["freeze"][0] == boundary and evidence["capped"][0] == capped, evidence
                assert evidence["frozen"] > 0 and evidence["recruits"] and 1 in evidence["visited"], evidence
                cases.append(dict(model=models[0].name, lifecycle=True, forced_cap=capped, **evidence))
                print(f"Lifecycle trace passed for freeze at {boundary}", flush=True)
        exact_support = support_boundary(exe, models[0], scratch)
        exact_delta = delta_boundary(exe, models[0], scratch)
        exact_delivery = delivery_boundary(exe, models[0], scratch)
        rejected = invalid_models(exe, models[0], scratch)
        torch_checks = training_gate(exe, models, scratch) if args.torch else None
    args.output.write_text(json.dumps(dict(passed=True, tolerance=1e-5, executable_sha256=digest(exe),
                                           weights={p.name: digest(p) for p in models},
                                           source_sha256={name: digest(ROOT/name) for name in (
                                               "freetopo_v1_verify.py", "freetopo_v1_runtime.hpp",
                                               "freetopo_v1_bench.cpp")},
                                           rejected_models=rejected, exact_support=exact_support,
                                           exact_delta=exact_delta, exact_delivery=exact_delivery, cases=cases,
                                           training=torch_checks), indent=2)+"\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
