"""Pretraining gate. Native trace runs on ARM64 and the Python mirror is FP32."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch.autograd import gradcheck

import edge_scale_v1_gate as scale
from diff_routing_v2_io import EXE, FLAGS, RAW, ROOT, RUN, digest, git, model_path, native, save, source_hashes
from diff_routing_v2_model import BASE, NAMES, O, W, X, entmax15, export, make, runtime_weights
from edge_scale_v1_model import E

F = np.float32
TRACE = np.dtype(scale.TRACE.descr[:4] + [("weights", "<f4", 3), ("native_fast", "<u4")] + scale.TRACE.descr[4:])


def projection(scores):
    """Independent vectorized sorted-prefix reference for the native router."""
    x = (scores - max(scores)) * .5
    sorted_x = np.sort(x)[::-1]
    r = np.arange(1, len(x) + 1)
    mean = sorted_x.cumsum() / r
    spread = (np.square(sorted_x).cumsum() - r * mean**2) / r
    threshold = mean - np.sqrt(np.maximum(0, 1 / r - spread))
    support = np.count_nonzero(threshold <= sorted_x)
    return np.maximum(x - threshold[support - 1], 0)**2


class Mirror(scale.Mirror):
    def __init__(self, model, kind, capacity):
        super().__init__(model, 0, capacity)
        self.variant = kind
        self.prob = np.zeros(3, dtype=F)
        self.support = 0

    def bound_drive(self, drive):
        return drive

    def gated_update(self, state, drive, gain):
        state[:] = (F(1) - gain) * state + gain * drive

    def gate_modulation(self, gate, slow):
        return gate

    def combine(self, z, state, p, slow):
        z += p * state

    def local_input(self, x, group, slow):
        return x

    def drive_input(self, x, local):
        return local

    def features(self, raw):
        pieces = (raw[:6], raw[6:12], raw[12:15], raw[15:18])
        useful = [p[(p != 0) & (abs(p) <= 3)] for p in pieces]
        sample = np.array([p.mean() if p.size else 0 for p in useful], dtype=F)
        self.context += F(.025) * (sample - self.context)
        group = int(np.square(self.centers[:self.capacity] - self.context).sum(-1).argmin())
        x = self.predictor.step(raw)
        columns = np.array([0, 5, 10, 15]) if group else np.arange(16)
        options = columns[:-1]
        ent = self.variant != 0
        if ent:
            w = self.weights["routing"][options].copy()
            bias = self.weights["route_bias"][options]
            if group:
                sample = sample - self.centers[group]
                bias = np.array([0., bias[1] - bias[0], -2.5])
                w -= w[0].copy()
                w[2] *= 1.5 / max(np.abs(w[2]).sum(), 1.e-12)
            score = (w @ sample + bias) / self.weights["temperature"]
        else:
            # Explicit FP32 order preserves the reference's tie-break behavior.
            w = self.weights["routing"][options]
            score = w[:, 0] * sample[0] + w[:, 1] * sample[1] + w[:, 2] * sample[2] + w[:, 3] * sample[3]
            score += self.weights["route_bias"][options]
        order = np.argsort(-score, kind="stable")
        slots = np.r_[order[:2], len(columns) - 1].astype(np.int32)
        if ent:
            p = projection(score)
            self.support = np.count_nonzero(p)
            top = p[order[:2]]
            if self.support > 2:
                top /= top.sum()
            self.prob[:] = *top, 1.
        else:
            self.support = 2
            self.prob[:] = .5, .5, 1.
        z = np.zeros(W, dtype=F)
        for lane, slot in enumerate(slots):
            p = self.prob[lane]
            if p == 0:
                slots[lane] = -1
                continue
            col = columns[slot]
            slow, write = lane == 2, x[47] > F(.5)
            local = self.local_input(x, group, slow)
            drive_input = self.drive_input(x, local)
            v = self.weights["proj.weight"].reshape(16, W, X)[col] @ drive_input + self.weights["proj.bias"].reshape(16, W)[col]
            drive = self.bound_drive(v.copy())
            edges = self.weights["connect"][col, :self.model.count]
            remainder = F(1) - p
            exposure = p * (F(2) - p) * (F(1) + remainder * remainder) if ent and not slow else F(1)
            state = self.sparse_states[group, slot]
            source = state if self.variant == 2 else v
            np.add.at(drive, edges % W, self.weights["edge"][col, :self.model.count] * source[edges // W])
            if self.variant == 2:
                gate = scale.sig(self.weights["gate.weight"][col] @ local + self.weights["gate.bias"][col])
                gate = exposure * self.gate_modulation(gate, slow)
                gain = gate * scale.sig(self.weights["rate_logit"][col])
                self.gated_update(state, drive, gain)
                self.combine(z, state, p, slow)
            else:
                tau = scale.sig(self.weights["tau"][col])
                if slow:
                    tau = scale.sig(self.weights["write"][col]) if write else F(.998) + F(.0019) * tau
                else:
                    tau = max(F(.03), tau)
                a = tau if exposure == F(1) else F(1) - exposure * (F(1) - tau)
                b = F(0) if slow and not write else F(1) - a
                state[:] = a * state + b * np.tanh(drive)
                z += p * state
        return z, group, slots


def assert_trace(weights, model, kind, seed, size, pure, rows=None, *,
                 raw=RAW, invoke=native, mirror_type=Mirror):
    if rows is None:
        rows = scale.fixture(seed, pure)
    fixture, output = raw / "trace_input.bin", raw / "trace_output.bin"
    rows.tofile(fixture)
    evidence = invoke("trace", weights, fixture, output, size)
    actual = np.fromfile(output, dtype=TRACE)
    assert len(actual) == len(rows)
    mirror = mirror_type(model, kind, size)
    names = scale.TRACE.names
    expected = np.zeros(len(rows), dtype=TRACE)
    for i, row in enumerate(rows):
        s = mirror.step(row)
        for name in names:
            expected[name][i] = s[name]
        expected["weights"][i] = mirror.prob
        expected["native_fast"][i] = mirror.support
    errors = {}
    for name in TRACE.names:
        if name == "columns" and kind != 0:
            # Order of numerically tied Entmax scores is immaterial. Check association by column.
            a = actual["columns"].argsort(-1)
            b = expected["columns"].argsort(-1)
            assert np.array_equal(np.take_along_axis(actual[name], a, -1),
                                  np.take_along_axis(expected[name], b, -1)), (kind, seed, size, name)
            continue
        if actual[name].dtype.kind in "iu":
            assert np.array_equal(actual[name], expected[name]), (kind, seed, size, pure, name)
        else:
            first, second = actual[name], expected[name]
            if name == "weights" and kind != 0:
                first, second = np.take_along_axis(first, a, -1), np.take_along_axis(second, b, -1)
            error = float(np.max(np.abs(first - second)))
            assert error < 1.e-5, (kind, seed, size, pure, name, error)
            errors[name] = error
    assert evidence["inactive_state_checks"] > 0
    assert set(actual["group"]) == set(range(size))
    return errors, evidence


def check_entmax(*, make_model=make, kinds=(1, 2)):
    generator = torch.Generator().manual_seed(306411)
    scores = (4 * torch.randn(6, 15, dtype=torch.float64, generator=generator)).requires_grad_()
    assert gradcheck(entmax15, (scores,), eps=1.e-6, atol=1.e-7)
    probe = torch.tensor([[2., 0., -10.], [0., 0., -9.]], dtype=torch.float64, requires_grad=True)
    assert gradcheck(entmax15, (probe,), eps=5.e-7, atol=1.e-7)
    p = entmax15(probe)
    assert p[0, 1] == 0 and torch.count_nonzero(p[:, 2]) == 0
    p.square().sum().backward()
    assert torch.count_nonzero(probe.grad[p == 0]) == 0

    generator_np = np.random.default_rng(152021)
    matrix = generator_np.normal(size=(4096, 15)) * np.geomspace(.002, 100, 4096)[:, None]
    centered = (matrix - matrix.max(1, keepdims=True)) * .5
    lo, hi = np.full((len(matrix), 1), -1.), np.zeros((len(matrix), 1))
    for _ in range(60):
        mid = (lo + hi) * .5
        above = np.square(np.maximum(centered - mid, 0.)).sum(1, keepdims=True) > 1.
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    reference = np.square(np.maximum(centered - hi, 0.))
    actual = entmax15(torch.from_numpy(matrix)).numpy()
    error = float(np.max(np.abs(actual - reference)))
    assert error < 2.e-14 and np.array_equal(actual > 0, reference > 0)
    assert set(np.count_nonzero(actual, axis=1)) == set(range(1, 16))

    for kind in kinds:
        model = make_model(kind, 0).double().eval()
        raw = torch.randn(1, 8, X, dtype=torch.float64, generator=generator) * .25
        raw[..., 47] = torch.arange(8) < 4
        bias = model.route_bias.detach().clone().requires_grad_()

        def delayed(v):
            return torch.func.functional_call(model, {"route_bias": v}, (raw, raw))[0, -1]

        assert gradcheck(delayed, (bias,), eps=1.e-6, atol=2.e-7), kind
    return {"gradcheck": True, "support_boundary_gradcheck": True, "delayed_route_gradcheck": list(kinds),
            "bisection_comparison_cases": len(matrix), "bisection_max_error": error, "support_sizes": [1, 15]}


@torch.no_grad()
def torch_parity(model, kind, seed, weights, *, raw=RAW, invoke=native):
    rows = scale.fixture(seed, True)[:128].copy()
    fixture, output = raw / "trace_input.bin", raw / "trace_output.bin"
    rows.tofile(fixture)
    invoke("trace", weights, fixture, output, 1)
    trace = np.fromfile(output, dtype=TRACE)
    raw = torch.from_numpy(rows["x"].copy())[None]
    predictor = scale.Predictor()
    x = torch.from_numpy(np.array([predictor.step(i) for i in rows["x"]]))[None]
    y, z = model(raw, x, with_features=True, capped=True)
    error = max(float(np.max(np.abs(trace["y"] - y[0].numpy()))),
                float(np.max(np.abs(trace["z"] - z[0].numpy()))))
    assert error < 1.e-5, (kind, seed, error)
    counterfactual = x.clone()
    counterfactual[:, 64:] *= 7
    assert torch.equal(model(raw, counterfactual, capped=True)[:, :64], y[:, :64])
    return error


def load_trained(seed, kind):
    path = RAW / f"model_s{seed}_m{kind}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = make(kind, seed)
    model.load_state_dict(checkpoint["state"])
    model.count = checkpoint["edges_per_column"]
    return model.eval()


def verify_export(actual_path, mirror_path, kind):
    if kind != 2:
        assert digest(actual_path) == digest(mirror_path)
        return 0.
    actual, mirror = actual_path.read_bytes(), mirror_path.read_bytes()
    header = 12 + 4 * (O * W + O) + 8
    column = 4 * (X * W + W + 2 + X + 1 + W) + 8 * 5 + 12 * E
    assert len(actual) == len(mirror) == header + column * 16
    assert actual[:header] == mirror[:header]
    maximum = 0.
    for col in range(16):
        start = header + col * column
        end = start + column
        rate = end - 4 * W
        assert actual[start:rate] == mirror[start:rate]
        cpu_rate = np.frombuffer(mirror[rate:end], dtype="<f4")
        cuda_rate = np.frombuffer(actual[rate:end], dtype="<f4")
        maximum = max(maximum, float(np.max(np.abs(cpu_rate - cuda_rate))))
    # The training export evaluates sigmoid on CUDA and this mirror uses ARM64.
    assert maximum <= 2 * np.finfo(np.float32).eps, maximum
    return maximum


@torch.no_grad()
def gate_budget(model):
    edges = model.connect % W
    bound = torch.zeros(16, W).scatter_add_(1, edges, model.edge.abs()).max().item()
    assert bound <= .800001
    rows = scale.fixture(271, True)
    clean_predictor, impulse_predictor = scale.Predictor(), scale.Predictor()
    changes = []
    for i, row in enumerate(rows):
        x = row["x"].copy()
        dirty = x.copy()
        dirty[i % 47] += 7 * (-1 if i % 2 else 1)
        clean = torch.from_numpy(clean_predictor.step(x))
        corrupt = torch.from_numpy(impulse_predictor.step(dirty))
        change = (model.gate(clean).sigmoid() - model.gate(corrupt).sigmoid()).abs()
        changes.append(change.numpy())
    values = np.array(changes)
    return {"recurrent_max_abs_row_sum": bound, "impulse_injection_ticks": len(values),
            "gate_abs_change_p99": float(np.quantile(values, .99)), "gate_abs_change_max": float(values.max())}


@torch.no_grad()
def check_native_cap():
    model = make(1, 0).eval()
    model.routing.zero_()
    model.route_bias.zero_()
    model.temperature.fill_(1.)
    p = entmax15(torch.zeros(15, dtype=torch.float64))
    assert torch.count_nonzero(p) == 15
    assert torch.equal(runtime_weights(p)[:2], torch.full((2,), .5, dtype=p.dtype))
    path = RAW / "cap_weights.bin"
    export(path, model)
    rows = scale.fixture(0, True)[:128]
    errors, evidence = assert_trace(path, model, 1, 0, 1, True, rows)
    trace = np.fromfile(RAW / "trace_output.bin", dtype=TRACE)
    assert np.all(trace["native_fast"] == 15)
    assert np.all(trace["columns"] == [0, 1, 15])
    assert np.all(trace["weights"] == [.5, .5, 1.])
    return {"all_positive_cases": 128, "native_support": 15, "retained_fast": [0, 1],
            "weights": [.5, .5], "max_error": max(errors.values()), **evidence}


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--trained", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    RAW.mkdir(parents=True, exist_ok=True)
    compiler = subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip()
    assert os.uname().machine == "aarch64" and compiler.startswith("15.2"), compiler
    assert git("branch", "--show-current") == "brain/exp-diff-routing"
    assert git("rev-parse", "brain/main") == BASE
    if not args.skip_build:
        subprocess.run(["g++", *FLAGS, "diff_routing_v2_bench.cpp", "-o", str(EXE)], cwd=ROOT, check=True)
    scale.RUN, scale.EXE = RAW, EXE
    world = native("worldcheck")
    assert world["mismatches"] == 0 and world["held_sensor_ticks"] == world["held_nonzero"]
    assert max(world["overlap_error"], world["norm_error"]) < 1.e-6
    manifest = {"baseline_sha": BASE, "source_commit": git("rev-parse", "HEAD"),
                "architecture": os.uname().machine, "compiler": compiler, "flags": FLAGS,
                "entmax": check_entmax(), "native_cap": check_native_cap(),
                "world": world, "anti_shortcut": scale.anti_shortcut(),
                "cases": [], "growth": [], "gate_budget": [], "router_geometry": [],
                "export_checks": []}
    for seed in range(3):
        for kind in range(len(NAMES)):
            if args.trained:
                model = load_trained(seed, kind)
                weights = model_path(seed, kind)
                mirror_weights = RAW / "parity_reexport.bin"
                export(mirror_weights, model)
                rate_error = verify_export(weights, mirror_weights, kind)
                manifest["export_checks"].append({"seed": seed, "model": kind,
                                                  "weight_sha256": digest(weights), "rate_max_error": rate_error})
            else:
                model = make(kind, seed).eval()
                weights = RAW / "gate_weights.bin"
                export(weights, model)
            torch_error = torch_parity(model, kind, seed, weights)
            expansions = native("growth", weights, seed)
            assert all(c["jump"] == 0. and c["bit_differences"] == 0 and c["frozen_bytes_equal"] for c in expansions)
            coverage = native("consolidation", weights) if seed == 0 else None
            manifest["growth"].append({"seed": seed, "model": kind, "expansions": expansions,
                                       "bounded_coverage": coverage})
            if kind == 2:
                manifest["gate_budget"].append({"seed": seed, **gate_budget(model)})
            if args.trained and kind:
                rows = model.routing[:15].detach().numpy()
                bias = model.route_bias[:15].detach().numpy()
                rank = int(np.linalg.matrix_rank(rows - rows.mean(0)))
                unique = len(np.unique(np.c_[rows, bias], axis=0))
                assert rank == 4 and unique == 15
                manifest["router_geometry"].append({"seed": seed, "model": kind, "shape": list(rows.shape),
                                                     "centered_linear_rank": rank, "distinct_affine_rows": unique})
            for size in range(1, 6):
                record = {"seed": seed, "model": kind, "capacity": 12 + 4 * size,
                          "torch_max_error": torch_error}
                for label, pure in (("step", True), ("step_and_learn", False)):
                    record[label], evidence = assert_trace(weights, model, kind, seed, size, pure)
                    record[label]["inactive_state_checks"] = evidence["inactive_state_checks"]
                manifest["cases"].append(record)
            print(f"parity seed={seed} model={kind} passed", flush=True)
    manifest.update(pass_gate=len(manifest["cases"]) == 45, source_sha256=source_hashes())
    save(RUN / ("trained_parity.json" if args.trained else "pretraining_gate.json"), manifest)


if __name__ == "__main__":
    main()
