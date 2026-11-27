"""Gradchecks, numerical bounds and paired Python/C++20 API trace tests."""
import argparse
import os
import subprocess

import numpy as np
import torch

import diff_routing_v2_tests as v2
import edge_scale_v1_gate as scale
from diff_routing_v3_io import EXE, FLAGS, RAW, ROOT, RUN, digest, git, model_path, native, save, source_hashes
from diff_routing_v3_model import BASE, BOUNDED, DRIVE_LIMIT, FAST_RMS_LIMIT, NAMES, W, export, make

F = np.float32
STATE_BOUND = DRIVE_LIMIT / (1. - .800001)


class Mirror(v2.Mirror):
    def __init__(self, model, kind, capacity):
        super().__init__(model, 2 if kind == BOUNDED else kind, capacity)
        self.bounded = kind == BOUNDED

    def bound_drive(self, drive):
        if self.bounded:
            drive /= F(1) + np.abs(drive) / F(DRIVE_LIMIT)
        return drive

    def combine(self, z, state, p, slow):
        if self.bounded and slow:
            z /= np.sqrt(F(1) + (z @ z) / F(W * FAST_RMS_LIMIT**2))
        super().combine(z, state, p, slow)


def assert_bounds(evidence):
    assert evidence["max_abs_state"] <= STATE_BOUND + 2.e-6, evidence
    assert evidence["max_abs_feature"] <= STATE_BOUND + FAST_RMS_LIMIT * W**.5 + 2.e-6, evidence


def stress(weights, seed):
    rows = scale.fixture(seed, False)
    # Stress the full affine and sigmoid input with alternating finite extremes.
    # PredCode still owns x_eff, including its causal treatment of the write flag.
    rows["x"][::3, :47] *= 50000
    rows["x"][::2, 47] = 1.e6
    rows["x"][1::2, 47] = -1.e6
    fixture, result = RAW / "stress_input.bin", RAW / "stress_output.bin"
    rows.tofile(fixture)
    evidence = native("trace", weights, fixture, result, 5)
    observed = np.fromfile(result, dtype=v2.TRACE)
    assert len(observed) == len(rows)
    assert np.isfinite(observed["y"]).all()
    assert_bounds(evidence)
    return {"seed": seed, "ticks": len(rows), **evidence}


@torch.no_grad()
def native_cap():
    from diff_routing_v2_model import entmax15, runtime_weights

    model = make(BOUNDED, 0).eval()
    model.routing.zero_()
    model.route_bias.zero_()
    model.temperature.fill_(1.)
    p = entmax15(torch.zeros(15, dtype=torch.float64))
    assert p.count_nonzero() == 15
    assert torch.equal(runtime_weights(p)[:2], torch.full((2,), .5, dtype=p.dtype))
    path = RAW / "cap_weights.bin"
    export(path, model)
    rows = scale.fixture(0, True)[:128]
    errors, evidence = v2.assert_trace(path, model, BOUNDED, 0, 1, True, rows,
                                      raw=RAW, invoke=native, mirror_type=Mirror)
    trace = np.fromfile(RAW / "trace_output.bin", dtype=v2.TRACE)
    assert np.all(trace["native_fast"] == 15)
    assert np.all(trace["columns"] == [0, 1, 15])
    assert np.all(trace["weights"] == [.5, .5, 1.])
    return {"all_positive_cases": len(rows), "native_support": 15, "retained_fast": [0, 1],
            "weights": [.5, .5], "max_error": max(errors.values()), **evidence}


def main():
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
    entmax = v2.check_entmax(make_model=make, kinds=(BOUNDED,))
    manifest = {
        "baseline_sha": BASE, "source_commit": git("rev-parse", "HEAD"), "source_sha256": source_hashes(),
        "architecture": os.uname().machine, "compiler": compiler, "flags": FLAGS,
        "entmax": {**entmax, "uses_ste": False}, "native_cap": native_cap(),
        "world": world, "anti_shortcut": scale.anti_shortcut(), "cases": [], "growth": [],
        "gate_budget": [], "router_geometry": [], "export_checks": [], "stress": [],
        "drive_limit": DRIVE_LIMIT, "fast_rms_limit": FAST_RMS_LIMIT, "state_bound": STATE_BOUND,
    }
    for seed in range(3):
        for kind in NAMES:
            model = make(kind, seed).eval()
            if args.trained:
                checkpoint = torch.load(RAW / f"model_s{seed}_m{kind}.pt", map_location="cpu", weights_only=True)
                model.load_state_dict(checkpoint["state"])
                model.count = checkpoint["edges_per_column"]
                weights = model_path(seed, kind)
                reexport = RAW / "parity_reexport.bin"
                export(reexport, model)
                rate_error = v2.verify_export(weights, reexport, 2 if kind == BOUNDED else kind)
                manifest["export_checks"].append({"seed": seed, "model": kind,
                                                  "weight_sha256": digest(weights), "rate_max_error": rate_error})
            else:
                weights = RAW / "gate_weights.bin"
                export(weights, model)
            torch_error = v2.torch_parity(model, kind, seed, weights, raw=RAW, invoke=native)
            expansions = native("growth", weights, seed)
            assert all(c["jump"] == 0. and c["bit_differences"] == 0 and c["frozen_bytes_equal"] for c in expansions)
            manifest["growth"].append({"seed": seed, "model": kind, "expansions": expansions,
                                       "bounded_coverage": native("consolidation", weights) if seed == 0 else None})
            if kind == BOUNDED:
                manifest["gate_budget"].append({"seed": seed, **v2.gate_budget(model)})
                manifest["stress"].append(stress(weights, seed))
                if args.trained:
                    rows = model.routing[:15].detach().numpy()
                    bias = model.route_bias[:15].detach().numpy()
                    rank = int(np.linalg.matrix_rank(rows - rows.mean(0)))
                    unique = len(np.unique(np.c_[rows, bias], axis=0))
                    assert rank == 4 and unique == 15
                    manifest["router_geometry"].append({"seed": seed, "shape": list(rows.shape),
                                                         "centered_linear_rank": rank, "distinct_affine_rows": unique})
            for size in range(1, 6):
                record = {"seed": seed, "model": kind, "capacity": 12 + 4 * size, "torch_max_error": torch_error}
                for op, pure in (("step", True), ("step_and_learn", False)):
                    errors, evidence = v2.assert_trace(weights, model, kind, seed, size, pure,
                                                       raw=RAW, invoke=native, mirror_type=Mirror)
                    if kind == BOUNDED:
                        assert_bounds(evidence)
                    record[op] = {"max_error": max(errors.values()), "field_errors": errors, **evidence}
                manifest["cases"].append(record)
            print(f"parity seed={seed} model={kind} passed", flush=True)
    manifest["pass_gate"] = len(manifest["cases"]) == 30
    save(RUN / ("trained_parity.json" if args.trained else "pretraining_gate.json"), manifest)


if __name__ == "__main__":
    main()
