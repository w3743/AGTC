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
from diff_routing_v1_model import (
    BASE, C, DENSE_STATE, E, FAST, KEYS, O, SMOOTH, SPACING, W, X,
    bounded_entmax, entmax15, export, make,
)

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "diff_routing_v1"
RAW = RUN / "raw"
EXE = RUN / "diff_routing_v1_bench"
FLAGS = ["-std=c++20", "-O3", "-march=native", "-ffp-contract=off"]
F = np.float32
TRACE = np.dtype(scale.TRACE.descr[:4] + [("weights", "<f4", 3)] + scale.TRACE.descr[4:])
COL_MAC = X * W + E + 2 * W
FIXED_TOPK = (O + 2 + C + 1) * W + 15 * 4 + 24 + 56
FIXED_ENT = FIXED_TOPK - 15 * 4 + 4 + 15 + 2
FIXED_DENSE = (O + 2 + C + 1) * W + X * 24 + 4
MACS = [FIXED_TOPK + 3 * COL_MAC, FIXED_ENT + 3 * COL_MAC,
        FIXED_TOPK + 3 * (COL_MAC + 3 * X), FIXED_ENT + 3 * (COL_MAC + 3 * X),
        FIXED_DENSE + (4 * 24 + W + 2) * DENSE_STATE]


def run(*args):
    return subprocess.check_output([str(EXE), *map(str, args)], text=True, cwd=ROOT)


def native(*args):
    return json.loads(run(*args))


def git(*args):
    command = ["git.exe" if Path("/mnt/c").is_dir() else "git", *args]
    return subprocess.check_output(command, encoding="utf-8", cwd=ROOT).strip()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes():
    dependencies = ("edge_scale_v1_model.py", "edge_scale_v1_gate.py", "edge_scale_v1_world.hpp",
                    "edge_scale_v1_runtime.hpp", "edge_scale_v1_bench.cpp")
    candidates = sorted(p for p in ROOT.glob("diff_routing_v1_*")
                        if p.suffix in (".py", ".hpp", ".cpp") and p.name != "diff_routing_v1_report.py")
    return {p.name: digest(p) for p in [EXE, *candidates, *(ROOT / name for name in dependencies)]}


def softplus(x):
    return np.logaddexp(F(0), x)


class Mirror(scale.Mirror):
    def __init__(self, model, kind, capacity):
        super().__init__(model, 0 if kind < 4 else 4, capacity)
        self.variant = kind
        self.prob = np.zeros(3, dtype=F)
        self.ssm_state = np.zeros(DENSE_STATE, dtype=F)

    def features(self, raw):
        if self.variant == 4:
            u, dt, b, c = np.split(self.layer("select", np.tanh(self.layer("stem", raw))), 4)
            gain = -np.expm1(-softplus(dt) * np.exp(self.weights["log_a"]))
            self.ssm_state = (F(1) - gain) * self.ssm_state + gain * (F(2) * scale.sig(b) * np.tanh(u))
            z = self.layer("mix", self.ssm_state * (F(2) * scale.sig(c)))
            return z, 0, np.full(3, -1, dtype=np.int32)

        pieces = (raw[:6], raw[6:12], raw[12:15], raw[15:18])
        useful = [p[(p != 0) & (abs(p) <= 3)] for p in pieces]
        sample = np.array([p.mean() if p.size else 0 for p in useful], dtype=F)
        self.context += F(.025) * (sample - self.context)
        group = int(np.square(self.centers[:self.capacity] - self.context).sum(-1).argmin())
        x = self.predictor.step(raw)
        columns = np.array([0, 5, 10, 15]) if group else np.arange(16)
        options = columns[:-1]
        ent = self.variant in (1, 3)
        if ent:
            local = sample - self.centers[group] if group else sample
            radius = F(1.08 if group else 2.)
            position = F(-.5 * SPACING) + radius * np.tanh(self.weights["route_axis"] @ local + self.weights["route_offset"])
            d = position - self.weights["keys"][options]
            score = -np.sqrt(d * d + F(SMOOTH * SMOOTH))
        else:
            score = self.weights["routing"][options] @ sample + self.weights["route_bias"][options]
        order = np.argsort(-score, kind="stable")
        slots = np.r_[order[:2], len(columns) - 1].astype(np.int32)
        if ent:
            fast = score[order[:2]]
            d = min(F(1), F(.5) * (fast[0] - fast[1]))
            root = np.sqrt(F(2) - d * d)
            p1, p2 = F(.5) * (root + d), F(.5) * (root - d)
            self.prob[:] = p1 * p1, p2 * p2, 1.
        else:
            self.prob[:] = .5, .5, 1.
        z = np.zeros(W, dtype=F)
        for lane, slot in enumerate(slots):
            p = self.prob[lane]
            if p == 0:
                slots[lane] = -1
                continue
            col = columns[slot]
            v = self.weights["proj.weight"].reshape(16, W, X)[col] @ x + self.weights["proj.bias"].reshape(16, W)[col]
            drive = v.copy()
            edges = self.weights["connect"][col, :self.model.count]
            np.add.at(drive, edges % W, self.weights["edge"][col, :self.model.count] * v[edges // W])
            slow, write = lane == 2, x[47] > F(.5)
            exposure = p * (F(2) - p) if ent and not slow else F(1)
            state = self.sparse_states[group, slot]
            if self.variant in (2, 3):
                dt, b, c = self.layer("mod", x).reshape(16, 3)[col]
                gain = -np.expm1(-(softplus(dt) * exposure) * np.exp(self.weights["log_a"][col]))
                gate = F(2) * scale.sig(b) if not slow or write else F(0)
                state[:] = (F(1) - gain) * state + gain * (gate * np.tanh(drive))
                z += (p * (F(2) * scale.sig(c))) * state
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


def assert_trace(weights, model, kind, seed, size, pure, rows=None):
    if rows is None:
        rows = scale.fixture(seed, pure)
    fixture, output = RAW / "trace_input.bin", RAW / "trace_output.bin"
    rows.tofile(fixture)
    evidence = native("trace", weights, fixture, output, size)
    actual = np.fromfile(output, dtype=TRACE)
    assert len(actual) == len(rows)
    mirror = Mirror(model, kind, size)
    names = scale.TRACE.names
    expected = np.zeros(len(rows), dtype=TRACE)
    for i, row in enumerate(rows):
        s = mirror.step(row)
        for name in names:
            expected[name][i] = s[name]
        expected["weights"][i] = mirror.prob
    errors = {}
    for name in TRACE.names:
        if name == "columns" and kind in (1, 3):
            # Order of numerically tied Entmax scores is immaterial. Check association by column.
            a = actual["columns"].argsort(-1)
            b = expected["columns"].argsort(-1)
            assert np.array_equal(np.take_along_axis(actual[name], a, -1),
                                  np.take_along_axis(expected[name], b, -1)), (kind, seed, size, name)
            continue
        if actual[name].dtype.kind == "i":
            assert np.array_equal(actual[name], expected[name]), (kind, seed, size, pure, name)
        else:
            first, second = actual[name], expected[name]
            if name == "weights" and kind in (1, 3):
                first, second = np.take_along_axis(first, a, -1), np.take_along_axis(second, b, -1)
            error = float(np.max(np.abs(first - second)))
            assert error < 1.e-5, (kind, seed, size, pure, name, error)
            errors[name] = error
    if kind < 4:
        assert evidence["inactive_state_checks"] > 0
        assert set(actual["group"]) == set(range(size))
    return errors, evidence


def check_entmax():
    generator = torch.Generator().manual_seed(306411)
    scores = (4 * torch.randn(6, 15, dtype=torch.float64, generator=generator)).requires_grad_()
    assert gradcheck(entmax15, (scores,), eps=1.e-6, atol=1.e-7)
    probe = torch.tensor([[2., 0., -10.], [0., 0., -9.]], dtype=torch.float64, requires_grad=True)
    assert gradcheck(entmax15, (probe,), eps=5.e-7, atol=1.e-7)
    p = entmax15(probe)
    assert p[0, 1] == 0 and torch.count_nonzero(p[:, 2]) == 0
    p.square().sum().backward()
    assert torch.count_nonzero(probe.grad[p == 0]) == 0

    key = torch.tensor(KEYS, dtype=torch.float64) * SPACING
    location = torch.linspace(-16, 16, 16385, dtype=torch.float64)
    d = location[:, None] - key
    scores = -(d.square() + SMOOTH ** 2).sqrt()
    a, b = bounded_entmax(scores), entmax15(scores)
    error = (a - b).abs().max().item()
    assert error < 2.e-14 and (a.count_nonzero(-1) <= 2).all()
    assert torch.equal(a == 0, b == 0)

    for kind in (1, 3):
        # Finite difference through routing, state evolution and a delayed output.
        model = make(kind, 0).double().eval()
        raw = torch.randn(1, 8, X, dtype=torch.float64, generator=generator) * .25
        raw[..., 47] = torch.arange(8) < 4
        offset = model.route_offset.detach().clone().requires_grad_()

        def delayed(v):
            return torch.func.functional_call(model, {"route_offset": v}, (raw, raw))[0, -1]

        assert gradcheck(delayed, (offset,), eps=1.e-6, atol=2.e-7), kind
    return {"gradcheck": True, "support_boundary_gradcheck": True, "delayed_route_gradcheck": [1, 3],
            "support_grid_points": len(location), "specialized_threshold_max_error": error, "max_total_columns": 3}


@torch.no_grad()
def torch_parity(model, kind, seed, weights):
    rows = scale.fixture(seed, True)[:128].copy()
    fixture, output = RAW / "trace_input.bin", RAW / "trace_output.bin"
    rows.tofile(fixture)
    native("trace", weights, fixture, output, 1)
    trace = np.fromfile(output, dtype=TRACE)
    raw = torch.from_numpy(rows["x"].copy())[None]
    predictor = scale.Predictor()
    x = torch.from_numpy(np.array([predictor.step(i) for i in rows["x"]]))[None] if kind < 4 else raw
    y, z = model(raw, x, with_features=True)
    error = max(float(np.max(np.abs(trace["y"] - y[0].numpy()))),
                float(np.max(np.abs(trace["z"] - z[0].numpy()))))
    assert error < 1.e-5, (kind, seed, error)
    counterfactual = x.clone()
    counterfactual[:, 64:] *= 7
    assert torch.equal(model(raw, counterfactual)[:, :64], y[:, :64])
    return error


def main():
    torch.set_num_threads(2)
    RAW.mkdir(parents=True, exist_ok=True)
    compiler = subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip()
    assert os.uname().machine == "aarch64" and compiler.startswith("15.2"), compiler
    assert git("branch", "--show-current") == "brain/exp-diff-routing"
    assert git("rev-parse", "brain/main") == BASE
    subprocess.run(["g++", *FLAGS, "diff_routing_v1_bench.cpp", "-o", str(EXE)], cwd=ROOT, check=True)
    scale.RUN, scale.EXE = RAW, EXE
    world = native("worldcheck")
    assert world["mismatches"] == 0 and world["held_sensor_ticks"] == world["held_nonzero"]
    assert max(world["overlap_error"], world["norm_error"]) < 1.e-6
    assert native("macs") == MACS
    assert (max(MACS) - min(MACS)) / min(MACS) <= .05
    manifest = {"baseline_sha": BASE, "source_commit": git("rev-parse", "HEAD"),
                "architecture": os.uname().machine, "compiler": compiler, "flags": FLAGS,
                "macs_at_max_active": MACS, "entmax": check_entmax(), "world": world,
                "anti_shortcut": scale.anti_shortcut(), "cases": [], "growth": [], "fault_cohorts": []}
    for seed in range(3):
        for kind in range(5):
            model = make(kind, seed).eval()
            weights = RAW / "gate_weights.bin"
            jumps = []
            if kind < 4:
                raw = torch.from_numpy(scale.fixture(seed, True)["x"][:128].copy())[None]
                with torch.no_grad():
                    for target in (16, 24, 32):
                        old = model(raw, raw)
                        model.grow(target)
                        assert torch.equal(old.view(torch.int32), model(raw, raw).view(torch.int32))
                        jumps.append(0.)
            export(weights, model)
            torch_error = torch_parity(model, kind, seed, weights)
            if kind < 4:
                expansions = native("growth", weights, seed)
                assert all(c["jump"] == 0. and c["bit_differences"] == 0 and c["frozen_bytes_equal"] for c in expansions)
                coverage = native("consolidation", weights) if seed == 0 else None
                manifest["growth"].append({"seed": seed, "model": kind, "edge_jumps": jumps,
                                           "expansions": expansions, "bounded_coverage": coverage})
            for size in range(1, 6):
                record = {"seed": seed, "model": kind, "capacity": 12 + 4 * size,
                          "torch_max_error": torch_error}
                for label, pure in (("step", True), ("step_and_learn", False)):
                    record[label], evidence = assert_trace(weights, model, kind, seed, size, pure)
                    record[label]["inactive_state_checks"] = evidence["inactive_state_checks"]
                manifest["cases"].append(record)
            if kind == 0:
                for fault in (1, 2, 3):
                    result = native("ood", weights, seed, fault, 0, 0, 0)
                    assert result["in_fault_writes"] and result["nonzero_visual_samples"]
                    assert result["impulse_draws"] and result["frozen_slots"] and result["nonvisual"]["queries"]
                    manifest["fault_cohorts"].append(result)
            print(f"gate seed={seed} model={kind} passed", flush=True)
    manifest.update(pass_gate=len(manifest["cases"]) == 75, source_sha256=source_hashes())
    save(RUN / "pretraining_gate.json", manifest)


if __name__ == "__main__":
    main()
