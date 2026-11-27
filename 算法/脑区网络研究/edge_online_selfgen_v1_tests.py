"""CPU gates. A failing gate exits nonzero and blocks Stage 0."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from edge_online_selfgen_v1_model import (
    X, W, M, HEADS, OUT, TICKS, RECORD, EMBED, NAMES, INTRA, INTER, export, make, selected,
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
    assert collection["causal_improvement"] >= .30, collection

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


class Online:
    """Independent NumPy mirror of the FP32 local online rule and routed state updates."""

    def __init__(self, model, kind):
        self.kind = kind
        self.dim = EMBED if kind == 3 else W
        self.local_w = np.zeros((25, HEADS, W), F)
        self.local_b = np.zeros((25, HEADS), F)
        self.trace = np.zeros((25, W), F)
        self.pre = np.zeros((24, X), F)
        self.memory_feedback = np.zeros(25, int)
        self.resident = M
        self.chosen = 24
        self.context = self.proposed = self.streak = self.samples = self.ticks = 0
        self.learn_context = False
        self.ema = np.zeros(3, F)
        self.prototype = np.zeros((3, 3), F)
        self.residual = F(0)
        self.hw, self.hb = self.array(model.head.weight), self.array(model.head.bias)
        if kind == 0:
            self.pw = np.zeros((24, W, X), F)
            self.pb = np.zeros((24, W), F)
            self.pw[:M] = self.array(model.project.weight).reshape(M, W, X)
            self.pb[:M] = self.array(model.project.bias).reshape(M, W)
            self.rw = np.zeros((24, X), F)
            self.rb = np.zeros(24, F)
            self.rw[:M] = self.array(model.route.weight)
            self.rb[:M] = self.array(model.route.bias - 1.8 * (model.usage - 3 / M))
            self.inside = self.array(model.inside)
            self.between = self.array(model.between)
            self.iw = self.array(model.inside_w)
            self.bw = self.array(model.between_w)
            self.gw, self.gb = self.array(model.gate.weight), self.array(model.gate.bias)
            self.tau = sigmoid(self.array(model.alpha))
            self.state = np.zeros((24, W), F)
            self.summed = np.zeros(W, F)
            self.origin = np.zeros(24, int)
            self.origin[:M] = np.arange(M)

    @staticmethod
    def array(a):
        return a.detach().cpu().numpy().copy()

    def observe(self, x):
        sensor = x[[36, 37, 38]] * np.array([1, .55, .65], F)
        self.ema += F(1 if self.ticks == 1 else .035) * (sensor - self.ema)
        if self.samples < 320:
            self.samples += 1
            self.prototype[0] += (self.ema - self.prototype[0]) / F(self.samples)
            return
        groups = (self.resident - M) // 4
        dist = np.sqrt(np.sum((self.prototype[:groups+1] - self.ema) ** 2, axis=1))
        nearest = int(dist.argmin())
        novel = dist[nearest] > F(.16) or (dist[nearest] > F(.12) and self.residual > F(.23))
        nxt = groups + 1 if novel and groups < 2 else nearest
        if nxt != self.proposed:
            self.proposed, self.streak = nxt, 1
        else:
            self.streak = min(96, self.streak + 1)
        if self.streak >= 96 and nxt > groups:
            self.prototype[nxt] = self.ema
            for i, source in enumerate(np.argsort(self.tau, kind="stable")[:4]):
                j = self.resident + i
                self.pw[j], self.pb[j] = self.pw[source], self.pb[source]
                self.rw[j], self.rb[j], self.origin[j] = self.rw[source], self.rb[source], source
            self.resident += 4
        if self.streak >= 96:
            self.context = nxt
        self.learn_context = self.context > 0 and self.context == nxt == (self.resident - M) // 4
        if self.learn_context and nearest == self.context and dist[nearest] < F(.10):
            self.prototype[self.context] += F(.002) * (self.ema - self.prototype[self.context])

    def edge_step(self, x):
        self.ticks += 1
        self.observe(x)
        scores = self.rw[:self.resident] @ x + self.rb[:self.resident]
        indices = np.argsort(-scores[:M], kind="stable")[:(2 if self.context else 3)].tolist()
        self.chosen = 24
        if self.context:
            start = M + 4 * (self.context - 1)
            self.chosen = start + int(scores[start:start+4].argmax())
            indices.append(self.chosen)
        raw = np.zeros((24, W), F)
        raw[indices] = self.pw[indices] @ x + self.pb[indices]
        for col in indices:
            j = self.origin[col]
            a = self.inside[j]
            b = self.between[j]
            drive = raw[col].copy()
            np.add.at(drive, a % W, self.iw[j] * raw[col, a // W])
            np.add.at(drive, b % W, self.bw[j] * raw[b // (W * W), b // W % W])
            g = sigmoid(self.gw[j] @ x + self.gb[j])
            new = (F(1) - (F(1) - self.tau[j]) * g) * self.state[col] + g * np.tanh(drive)
            if col < M:
                self.summed += new - self.state[col]
            self.state[col] = new
        pooled = F(.25) * self.summed
        return pooled, pooled + F(.5) * self.state[self.chosen] if self.chosen < 24 else None

    def tick(self, r, z):
        if self.kind == 0:
            z, f = self.edge_step(r[:X])
        else:
            f = z
        q = int(r[X])
        rows = np.r_[np.arange(q * 16, (q + 1) * 16), [32, 33, 34]]
        y = self.hw[rows] @ z + self.hb[rows]
        j = self.chosen
        if f is not None:
            y[:16] *= F(1) - F(.009) * F(self.memory_feedback[j])
            y += self.local_w[j, rows, :self.dim] @ f + self.local_b[j, rows]
        residual = np.abs(r[X+2] - y[16]) + np.abs(r[X+3] - y[17])
        self.residual += F(.035) * (residual - self.residual)
        if f is None or (self.kind == 0 and not self.learn_context):
            return y
        tr = self.trace[j, :self.dim]
        tr[:] = F(.75) * tr + F(.25) * np.clip(f, -4, 4)
        error = np.zeros(OUT, F)
        if r[X+1] >= 0:
            self.memory_feedback[j] = min(100, self.memory_feedback[j] + 1)
            prob = np.exp(y[:16] - y[:16].max())
            error[:16] = -prob / prob.sum()
            error[int(r[X+1])] += F(1)
        error[16:18] = np.clip(r[X+2:X+4] - y[16:18], -1, 1)
        error[18] = F(.35) * (r[X+4] - sigmoid(y[18]))
        rate = np.array([F(12) * F(.12)] * 16 + [F(.12)] * 3, F)
        delta = rate * error / (F(1) + tr @ tr)
        self.local_b[j, rows] = np.clip(self.local_b[j, rows] + delta, -3, 3)
        self.local_w[j, rows, :self.dim] = np.clip(self.local_w[j, rows, :self.dim] + delta[:, None] * tr, -1.5, 1.5)
        if self.kind == 0:
            self.pre[j] = F(.75) * self.pre[j] + F(.25) * r[:X]
            signal = error[16:] @ self.local_w[j, 32:35]
            if r[X+1] >= 0:
                target = int(r[X+1])
                signal += error[target] * self.local_w[j, rows[target]]
            idx = (np.arange(W)[:, None] * 7 + np.arange(4)[None, :]) % X
            dest = np.arange(W)[:, None]
            cur = self.pw[j, dest, idx]
            update = F(.001) * signal[:, None] * (self.pre[j, idx] - F(.03) * self.state[j, :, None] * cur)
            self.pw[j, dest, idx] = np.clip(cur + update, -1.25, 1.25)
        return y

    def weight_record(self):
        result = list(np.c_[self.local_w.reshape(25, -1), self.local_b].ravel())
        if self.kind == 0:
            result.extend(np.c_[self.pw[:self.resident].reshape(self.resident, -1), self.pb[:self.resident]].ravel())
        result.append(self.resident)
        return np.array(result, F)


@torch.no_grad()
def parity_gates():
    fixtures = data(0, 3, 2).reshape(-1, RECORD)
    fixtures[340:730, 36:39] = np.array([.32, .26, .54], F)
    fixtures[730:, 36:39] = np.array([.65, .52, .01], F)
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
        ticket = m.head.register_forward_pre_hook(lambda _, a: features.append(a[0][0].numpy()))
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
                assert np.max(np.abs(mirror.local_w)) > 1e-4
                if k == 0:
                    assert mirror.resident == 24
                    assert np.array_equal(mirror.pw[:M].reshape(M * W, X), m.project.weight.numpy())
                    assert any(np.max(np.abs(mirror.pw[j] - mirror.pw[mirror.origin[j]])) > 1e-6 for j in range(M, 24))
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


def gate():
    report = shortcut_gates()
    counts = list(map(int, subprocess.check_output([str(NATIVE), "mac"], text=True).split()))
    expected = [9816, 9816, 9792, 9840]
    assert counts == expected
    assert max(counts) <= 14000 and max(counts) / min(counts) - 1 <= .05
    report["max_forward_macs"] = counts
    report.update(parity_gates())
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
