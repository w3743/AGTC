"""CPU gates. A failing gate exits nonzero and blocks Stage 0."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from edge_online_selfgen_v2_model import (
    X, W, M, OUT, TICKS, RECORD, EMBED, NAMES, INTRA, INTER, HOMEOSTASIS, NORM_EPS,
    INPUT_BASIS, export, make, selected,
)

F = np.float32
WORK = None
NATIVE = None


def native(*parts):
    subprocess.run([str(NATIVE), *map(str, parts)], check=True)


def data(seed, cohort, samples, delay=512):
    path = WORK / f"gate_sensor_{seed}_{cohort}_{samples}_{delay}.bin"
    native("data", path, seed, cohort, samples, delay)
    return np.fromfile(path, dtype="<f4").reshape(-1, TICKS, RECORD)


def ols(train, target, test):
    train = np.c_[np.ones(len(train)), train]
    test = np.c_[np.ones(len(test)), test]
    coeff = np.linalg.lstsq(train, target, rcond=1e-7)[0]
    return test @ coeff


def ridge_features(frames):
    avg = np.zeros(frames.shape[:2] + (8,), dtype=F)
    avg[:, :, 0:2] = frames[:, :, 28:30]
    confidence = np.clip((frames[:, :, 30:32] - .43) * 2.8, 0, 1)
    cumulative_delta = np.cumsum(frames[:, :, 32], 1) / (.32 * 32)
    for width, col in ((8, 2), (16, 4), (32, 6)):
        for t in range(TICKS):
            lo = max(0, t - width + 1)
            delta = cumulative_delta[:, t:t+1] - cumulative_delta[:, lo:t+1]
            age = np.exp(np.arange(lo - t, 1, dtype=F) / 20)[None, :, None]
            conf = age * confidence[:, lo:t+1]
            past = frames[:, lo:t+1, 28:30] + delta[:, :, None]
            avg[:, t, col] = np.sum(conf * past, axis=(1, 2)) / np.maximum(.05, conf.sum((1, 2)))
            avg[:, t, col + 1] = np.minimum(1, conf.sum((1, 2)) / 2)
    return np.concatenate([avg, avg[:, :, 2::2] * avg[:, :, 3::2]], -1)


def shortcut_gates():
    nominal = data(0, 1, 192)
    frames = nominal[:, :, :X]
    t = 64
    target = nominal[:, t:, X+2] * 32
    split = 96
    collection = {}
    for name, feat in (("raw_lidar", frames[:, :, 28:30]), ("causal_fusion", ridge_features(frames))):
        u = feat[:, t:]
        pred = ols(u[:split].reshape(-1, u.shape[-1]), target[:split].ravel(),
                   u[split:].reshape(-1, u.shape[-1]))
        collection[name] = float(np.sqrt(np.mean((pred - target[split:].ravel()) ** 2)))
    collection["causal_improvement"] = 1 - collection["causal_fusion"] / collection["raw_lidar"]
    assert collection["raw_lidar"] >= 7, collection
    assert collection["causal_fusion"] <= 3., collection

    failure_records = {}
    for fault in range(2, 5):
        episodes = data(0, fault, 384)
        for episode in episodes:
            begins = np.flatnonzero(np.diff(np.r_[0, episode[:, -2]]) == 1)
            recalls = np.flatnonzero(episode[:, X+1] >= 0)
            assert (len(begins), len(recalls)) == (2, 2)
            assert np.array_equal(recalls - begins, [512, 512])
            assert np.min(episode[begins, -1]) == 1
        failed = episodes[..., -1] > 0
        assert np.all(np.linalg.norm(episodes[failed, :14], axis=-1) > 0)
        if fault == 2:
            assert episodes[failed, :14].mean() >= .9
        elif fault == 3:
            assert episodes[failed, :14].std() >= .20
        else:
            for episode in episodes:
                stale = episode[episode[:, -1] == 1, :14]
                assert 60 <= len(stale) <= 180 and np.all(stale == stale[:1])
        times = np.where(episodes[..., X+1] >= 0)[1].reshape(-1, 2)
        y = episodes[np.arange(len(episodes))[:, None], times, X+1].astype(int)
        one = episodes[np.arange(len(episodes))[:, None], times, :X]
        # Three observed statistics per camera channel, including extrema during each input window.
        vision = episodes[..., :14].reshape(-1, TICKS // 24, 24, 14)
        vision = np.concatenate([vision.mean(2), vision.min(2), vision.max(2)], -1).reshape(len(episodes), -1)
        # Fit in the sample space with fixed shrinkage to keep the system well conditioned.
        scores = {}
        for tag, arr in (("single_frame", one), ("camera_only", np.repeat(vision[:, None], 2, axis=1))):
            hits = 0
            for address in range(2):
                x = arr[:, address, :]
                x = (x - x[:256].mean(0)) / np.maximum(.02, x[:256].std(0))
                basis = x[:256]
                coeff = np.linalg.solve(basis @ basis.T + np.eye(len(basis)) * 60, np.eye(16)[y[:256, address]])
                p = (x[256:] @ basis.T @ coeff).argmax(1)
                hits += int(np.sum(p == y[256:, address]))
            scores[tag] = hits / 256
            assert scores[tag] <= .115, (fault, scores)
        scores["verified_mid_failure_events"] = int(episodes.shape[0] * 2)
        failure_records[str(fault)] = scores
    collection["fault_shortcuts"] = failure_records

    # Both operands of the simulated compound decision must matter.
    charge = nominal[:, 80:, 39] < .35
    heat = nominal[:, 80:, 35] > .61
    y = nominal[:, 80:, X+4] > .5

    def f1(p):
        return float(2 * (p & y).sum() / (p.sum() + y.sum()))

    collection.update(safety_charge_only=f1(charge), safety_heat_only=f1(heat), safety_compound=f1(charge & heat))
    assert collection["safety_compound"] >= .95
    assert max(collection["safety_charge_only"], collection["safety_heat_only"]) < .89
    unseen = data(0, 6, 32)
    train = data(0, -1, 48)
    train_novel = (train[..., 36].mean(1) > .49) & (train[..., 39].mean(1) < .39) & (train[..., -1].max(1) > 0)
    actual_novel = (unseen[..., 36].mean(1) > .49) & (unseen[..., 39].mean(1) < .39) & (unseen[..., -1].max(1) > 0)
    assert not train_novel.any() and actual_novel.all()
    collection["composition_separation"] = dict(stage0_count=int(train_novel.sum()), holdout_count=int(actual_novel.sum()))
    return collection


def sigmoid(a):
    return F(1) / (F(1) + np.exp(-a))


class EventTrace:
    def __init__(self):
        self.vector = np.zeros((2, 12), F)
        self.shape = np.zeros((2, 3), F)
        self.valid = np.zeros(2, bool)
        self.recent = -1
        self.candidate = -1
        self.previous = np.zeros(12, F)

    def observe(self, x):
        modalities = x[:28].reshape(2, 14)
        contrasts = modalities[:, 12] - modalities[:, 13]
        j = int(np.argmax(np.abs(contrasts)))
        event = modalities[j, :12]
        power = event @ event
        if abs(contrasts[j]) < F(2.15) or power < F(3):
            self.candidate = -1
            return
        q = int(contrasts[j] < 0)
        normalized = event / np.sqrt(power)
        packet = j * 14 + q
        if self.candidate == packet and self.previous @ normalized > F(.75):
            self.vector[q] = normalized
            self.shape[q] = np.square(self.vector[q]).reshape(3, 4).sum(1)
            self.valid[q] = True
            self.recent = q
        self.candidate, self.previous = packet, normalized


class Readout:
    def __init__(self):
        self.w = np.zeros((3, W), F)
        self.bias = np.zeros(3, F)
        self.moment = np.zeros(W, F)
        self.center = np.zeros((2, 16, 12), F)
        self.hits = np.zeros((2, 16), F)
        self.n = 0

    def predict(self, y, features, q, event):
        y[16:] += self.bias + self.w @ features
        if not event.valid[q]:
            return
        score = np.where(self.hits[q] > 0, self.center[q] @ event.vector[q], F(-1))
        if score.max() >= F(.80):
            y[:16] = score + F(.015) * np.clip(y[:16], -3, 3)

    def update(self, label, y, features, q, event, consolidate):
        target = int(label[0])
        if target >= 0 and event.valid[q] and (not consolidate or self.hits[q, target] < 5):
            center = self.center[q, target]
            gain = F(1) if self.hits[q, target] == 0 else F(.65)
            center[:] += gain * (event.vector[q] - center)
            center[:] /= np.sqrt(max(F(.0001), center @ center))
            self.hits[q, target] += F(1)
        if consolidate and self.n >= 90000:
            return
        self.n += 1
        self.moment += F(.0078125) * (features ** 2 - self.moment)
        gain = features / (F(.12) + self.moment)
        error = np.r_[np.clip(label[1:3] - y[16:18], -1, 1), label[3] - sigmoid(y[18])].astype(F)
        rate = F(.12) / np.sqrt(F(1) + F(min(self.n, 48000)) / F(672))
        step = (rate * np.array([1, 1, 6], F)) * error / (F(1) + gain @ features)
        self.w += step[:, None] * gain
        self.bias += step

    def serialize(self):
        return np.concatenate([self.w.ravel(), self.bias, self.moment, self.center.ravel(),
                               self.hits.ravel(), np.array([self.n], F)])


class Online:
    """Independent scalar-time NumPy reconstruction of sensors, routing, and adaptation."""

    def __init__(self, model, kind):
        self.kind = kind
        self.event = EventTrace()
        self.heads = [Readout() for _ in range(3)]
        self.resident = M
        self.context = self.proposed = self.streak = self.samples = self.shape_samples = self.ticks = 0
        self.writable = False
        self.ema = np.zeros(8, F)
        self.prototype = np.zeros((3, 8), F)
        self.residual = F(0)
        self.odometry = F(0)
        self.traction = F(0)
        self.hw, self.hb = self.array(model.head.weight), self.array(model.head.bias)
        if kind == 3:
            self.hw = np.pad(self.hw, ((0, 0), (0, W - EMBED)))
        if kind == 0:
            self.pw = np.zeros((24, W, INPUT_BASIS), F)
            self.pb = np.zeros((24, W), F)
            self.pw[:M] = self.array(model.project.weight).reshape(M, W, INPUT_BASIS)
            self.pb[:M] = self.array(model.project.bias).reshape(M, W)
            self.rw = np.zeros((24, INPUT_BASIS), F)
            self.rb = np.zeros(24, F)
            self.rw[:M] = self.array(model.route.weight)
            self.rb[:M] = self.array(model.route.bias - HOMEOSTASIS * (model.usage - 3 / M))
            self.inside = self.array(model.inside)
            self.between = self.array(model.between)
            self.iw = self.array(model.inside_w)
            self.bw = self.array(model.between_w)
            self.gw, self.gb = self.array(model.gate.weight), self.array(model.gate.bias)
            self.tau = sigmoid(self.array(model.alpha))
            self.floor = F(.96) * (F(1) - self.tau) ** 2
            self.state = np.zeros((M, W), F)
            self.local_state = np.zeros((8, 2), F)
            self.origin = np.arange(24)

    @staticmethod
    def array(a):
        return a.detach().cpu().numpy().copy()

    def observe(self, x):
        sensor = np.array([F(.7) * x[33], x[36], F(.55) * x[37], F(.65) * x[38],
                           F(.12) * self.residual], F)
        recent = self.event.recent
        dim = 8 if recent >= 0 else 5
        self.ema[:5] += F(1 if self.ticks == 1 else .0234375) * (sensor - self.ema[:5])
        if recent >= 0:
            self.ema[5:] = F(.21) * self.event.shape[recent]
        if self.ticks <= 2048:
            if self.ticks <= 128:
                return
            self.samples += 1
            self.prototype[0, :5] += (self.ema[:5] - self.prototype[0, :5]) / F(self.samples)
            if recent >= 0:
                self.shape_samples += 1
                self.prototype[0, 5:] += (self.ema[5:] - self.prototype[0, 5:]) / F(self.shape_samples)
            return
        groups = (self.resident - M) // 4
        dist = np.square(self.ema[:dim] - self.prototype[:groups+1, :dim]).sum(1)
        nearest = int(dist.argmin())
        motion = np.square(self.ema[:5] - self.prototype[nearest, :5]).sum()
        novel = motion > F(.16) ** 2 or (motion > F(.12) ** 2 and dist[nearest] > F(.23) ** 2)
        nxt = groups + 1 if novel and recent >= 0 and groups < 2 else nearest
        if nxt != self.proposed:
            self.proposed, self.streak = nxt, 1
        else:
            self.streak = min(64, self.streak + 1)
        if self.streak == 64 and nxt > groups:
            self.prototype[nxt] = self.ema
            for i, source in enumerate(np.argsort(self.tau, kind="stable")[1::4]):
                j = self.resident + i
                self.pw[j], self.pb[j] = self.pw[source], self.pb[source]
                self.rw[j], self.rb[j], self.origin[j] = self.rw[source], self.rb[source], source
            self.resident += 4
        if self.streak >= 64:
            self.context = nxt
        self.writable = 0 < self.context == nxt == (self.resident - M) // 4 and dist[nearest] < F(.15) ** 2
        if self.writable and (self.context != 1 or self.heads[1].n < 90000):
            current = self.prototype[self.context, :dim]
            current += F(.001) * (self.ema[:dim] - current)

    def edge_step(self, x):
        self.ticks += 1
        self.observe(x)
        weights = F(.028) * np.clip((x[30:32] - F(.43)) * F(2.8), 0, 1)
        keep = F(1) - weights.sum()
        self.odometry = keep * self.odometry + (keep * (x[32] / (F(.32) * F(32))) + weights @ x[28:30])
        self.traction = F(.925) * self.traction + F(.225) * x[36]
        x = np.r_[x, np.clip(self.odometry, F(-1.6), F(1.6)), self.traction].astype(F)
        scores = self.rw[:self.resident] @ x + self.rb[:self.resident]
        tick = self.ticks - 1
        service = [tick % M]
        if tick // M % 2 == 0:
            service.append((tick + 7) % M)
        candidates = sorted((i for i in range(M) if i not in service), key=lambda i: -scores[i])
        indices = service + candidates[:3 - len(service)]
        chosen = None
        if self.context:
            start = M + 4 * (self.context - 1)
            chosen = start + int(scores[start:start+4].argmax())
        raw = np.zeros((24, W), F)
        raw[indices] = self.pw[indices] @ x + self.pb[indices]
        for col in indices:
            j = self.origin[col]
            a = self.inside[j]
            b = self.between[j]
            drive = raw[col].copy()
            np.add.at(drive, a % W, self.iw[j] * raw[col, a // W])
            np.add.at(drive, b % W, self.bw[j] * raw[b // (W * W), b // W % W])
            write = sigmoid(self.gw[j] @ np.abs(x) + self.gb[j])
            keep = (F(1) - self.floor[j]) * (F(1) - write)
            gate = F(1) - keep
            self.state[col] = keep * self.state[col] + gate * np.tanh(drive)
        normed = self.state / np.sqrt(np.square(self.state).mean(1, keepdims=True) + F(NORM_EPS))
        pooled = F(.25) * normed[:M].sum(0)
        routed = pooled.copy()
        if chosen is not None:
            drive = self.pw[chosen, :2] @ x + self.pb[chosen, :2]
            local = self.local_state[chosen - M]
            local += (F(1) - self.tau[self.origin[chosen]]) * (np.tanh(drive) - local)
            routed[:2] += local
        return pooled, routed

    def tick(self, row, z):
        self.event.observe(row[:X])
        if self.kind == 0:
            z, features = self.edge_step(row[:X])
        else:
            features = z
        q = int(row[X])
        rows = np.r_[np.arange(q * 16, (q + 1) * 16), [32, 33, 34]]
        y = self.hw[rows] @ z + self.hb[rows]
        head = self.heads[self.context]
        if self.kind != 0 or self.context:
            head.predict(y, features, q, self.event)
        if self.kind == 0:
            innovation = np.abs(row[36] - F(.768) * y[17])
            self.residual += F(.03125) * (innovation - self.residual)
        if self.kind != 0 or self.writable:
            head.update(row[X + 1:X + 5], y, features, q, self.event, self.kind == 0 and self.context == 1)
        return y

    def weight_record(self):
        return np.concatenate([*(head.serialize() for head in self.heads),
                               self.prototype.ravel(), np.array([self.resident], F)])


@torch.no_grad()
def parity_gates():
    fixtures = data(0, -2, 12).reshape(-1, RECORD)
    path = WORK / "gate_parity_input.bin"
    fixtures.tofile(path)
    x = torch.from_numpy(fixtures[None, :, :X].copy())
    query = torch.from_numpy(fixtures[None, :, X].astype(np.int64))
    growth_jump = None
    stats = []
    for k, name in enumerate(NAMES):
        m = make(k, 0).eval()
        if k == 0:
            before = m(x[:, :173])[0].clone()
            m.grow(INTRA, INTER)
            after = m(x[:, :173])[0]
            growth_jump = float((before - after).abs().max())
            assert growth_jump == 0.
            # Give newly added edges measurable weights so forward parity covers them.
            m.inside_w[:, INTRA // 4:].uniform_(-.04, .04)
            m.between_w[:, INTER // 4:].uniform_(-.04, .04)
        weights = WORK / f"gate_weights_{k}.ftbin"
        export(weights, m, k)
        features = []
        ticket = m.head.register_forward_pre_hook(lambda _, a: features.append(
            np.pad(a[0][0].numpy(), ((0, 0), (0, W - EMBED))) if k == 3 else a[0][0].numpy()))
        full = m(x, query)[0] if k == 3 else m(x)[0]
        reference = selected(full, query)[0].numpy()
        ticket.remove()
        records = {}
        for online in (0, 1):
            output = WORK / f"gate_trace_{k}_{online}.bin"
            native("trace", weights, path, output, online)
            actual = np.fromfile(output, dtype="<f4")
            n_preds = len(fixtures) * OUT
            preds = actual[:n_preds].reshape(-1, OUT)
            if online:
                mirror = Online(m, k)
                forecasts = np.array([mirror.tick(row, z) for row, z in zip(fixtures, features[0])], F)
                weights_error = float(np.max(np.abs(actual[n_preds:] - mirror.weight_record())))
                assert weights_error < 1e-5, (name, weights_error)
                assert any(np.max(np.abs(head.w)) > 1e-4 for head in mirror.heads)
                if k == 0:
                    assert mirror.resident == 24
                    assert all(mirror.heads[j].hits.sum() >= 2 for j in (1, 2))
                    assert mirror.context == 1
                    assert mirror.heads[0].n == 0
                records["online_weights_max_abs"] = weights_error
                records["fixture_resident"] = mirror.resident
                err = float(np.max(np.abs(preds - forecasts)))
            else:
                err = float(np.max(np.abs(preds - reference)))
            assert err < 1e-5, (name, online, err)
            records["online_output_max_abs" if online else "step_max_abs"] = err
        records["model"] = name
        stats.append(records)
    return dict(growth_forward_jump=growth_jump, parity=stats)


@torch.no_grad()
def growth_gates():
    fixture = data(10, 1, 2).reshape(-1, RECORD)
    path = WORK / "gate_growth_input.bin"
    fixture.tofile(path)
    x = torch.from_numpy(fixture[None, :, :X].copy())
    history = []
    for seed in range(3):
        model = make(0, seed).eval()
        previous = model(x)[0]
        weight = WORK / f"gate_growth_seed{seed}.ftbin"
        trace = WORK / f"gate_growth_seed{seed}.bin"
        export(weight, model, 0)
        native("trace", weight, path, trace, 0)
        previous_native = np.fromfile(trace, dtype="<f4")
        for share in (.4375, .625, .8125, 1.):
            model.grow(round(INTRA * share), round(INTER * share))
            after = model(x)[0]
            export(weight, model, 0)
            native("trace", weight, path, trace, 0)
            after_native = np.fromfile(trace, dtype="<f4")
            jump = float((previous - after).abs().max())
            native_jump = float(np.max(np.abs(previous_native - after_native)))
            assert jump == native_jump == 0., (seed, share, jump, native_jump)
            history.append(dict(seed=seed, inside=model.in_count, between=model.out_count,
                                jump=jump, native_jump=native_jump))
            previous, previous_native = after, after_native
    return history


def gate():
    report = shortcut_gates()
    counts = list(map(int, subprocess.check_output([str(NATIVE), "mac"], text=True).split()))
    expected = [9848, 9591, 9547, 9529]
    assert counts == expected
    assert max(counts) <= 12000 and max(counts) / min(counts) - 1 <= .05
    report["max_forward_macs"] = counts
    report.update(parity_gates())
    report["growth_trials"] = growth_gates()
    return report


def main():
    global WORK, NATIVE
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    a = p.parse_args()
    WORK, NATIVE = a.work.resolve(), a.bench.resolve()
    WORK.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    report = gate()
    (WORK / "gate_pass.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
