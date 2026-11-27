"""Check the v5 recurrence and native parity, including recruited fast columns."""
import argparse
import subprocess

import numpy as np
import torch

import diff_routing_v2_tests as v2
import diff_routing_v5_io as io
import edge_scale_v1_gate as scale
from diff_routing_v5_model import BASE, MGU, NAMES, export, make

F = np.float32
STATE_BOUND = 1.


class Mirror(v2.Mirror):
    def __init__(self, model, kind, capacity):
        super().__init__(model, 2 if kind == MGU else kind, capacity)

    def gated_update(self, state, drive, gain):
        candidate = drive / (F(1.) + np.abs(drive))
        np.clip(state + np.minimum(gain, F(1.)) * (candidate - state), -1., 1., out=state)

    def local_input(self, x, group, slow):
        if self.variant != 2 or not group or slow:
            return x
        local = x.copy()
        local[:18] -= np.repeat(self.centers[group] - self.centers[0], [6, 6, 3, 3])
        return local


def check_bounds(evidence):
    assert evidence["max_abs_state"] <= STATE_BOUND, evidence
    assert evidence["max_abs_feature"] <= 2 * STATE_BOUND + 4.e-6, evidence


def stress(weights, seed, *, io=io):
    rows = scale.fixture(seed, False)
    # Preserve the primary context axes on ±100 pulses so recruited slots
    # also receive extreme effective input. Add whole-frame sensor spikes.
    rows["x"][2::17, :47] *= 50000
    rows["x"][::5, 12:47] = 100.
    rows["x"][1::5, 12:47] = -100.
    rows["x"][::2, 47] = 1.e6
    rows["x"][1::2, 47] = -1.e6
    fixture, result = io.RAW / "stress_input.bin", io.RAW / "stress_output.bin"
    rows.tofile(fixture)
    evidence = io.native("trace", weights, fixture, result, 5)
    observed = np.fromfile(result, dtype=v2.TRACE)
    assert len(observed) == len(rows) and np.isfinite(observed["y"]).all()
    for pulse in (observed[::5], observed[1::5]):
        assert set(pulse["group"]) == set(range(5))
    check_bounds(evidence)
    return {"seed": seed, "ticks": len(rows), "pulse_active_groups": list(range(5)),
            "direct_sensor_extremes": [-100, 100], "control_channel_extremes": [-1000000, 1000000],
            **evidence}


@torch.no_grad()
def native_cap(*, io=io, mirror_type=Mirror, make_model=make):
    model = make_model(MGU, 0).eval()
    model.routing.zero_()
    model.route_bias.zero_()
    model.temperature.fill_(1.)
    weights = io.RAW / "cap_weights.bin"
    export(weights, model)
    rows = scale.fixture(0, True)[:128]
    errors, evidence = v2.assert_trace(weights, model, MGU, 0, 1, True, rows,
                                       raw=io.RAW, invoke=io.native, mirror_type=mirror_type)
    trace = np.fromfile(io.RAW / "trace_output.bin", dtype=v2.TRACE)
    assert np.all(trace["native_fast"] == 15)
    assert np.all(trace["columns"] == [0, 1, 15])
    assert np.all(trace["weights"] == [.5, .5, 1.])
    return {"cases": len(rows), "native_support": 15, "retained_fast": [0, 1],
            "weights": [.5, .5, 1.], "max_error": max(errors.values()), **evidence}


def main(*, io=io, mirror_type=Mirror, make_model=make):
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    io.require_n1x()
    assert io.git("rev-parse", "brain/main") == BASE
    torch.set_num_threads(2)
    io.RAW.mkdir(parents=True, exist_ok=True)
    compiler = subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip()
    if not args.skip_build:
        subprocess.run(["g++", *io.FLAGS, "diff_routing_v2_bench.cpp", "-o", str(io.EXE)],
                       cwd=io.ROOT, check=True)
    world = io.native("worldcheck")
    assert world["mismatches"] == 0 and world["held_sensor_ticks"] == world["held_nonzero"]
    assert max(world["overlap_error"], world["norm_error"]) < 1.e-6
    scale.RUN, scale.EXE = io.RAW, io.EXE
    manifest = {
        "baseline_sha": BASE, "source_commit": io.git("rev-parse", "HEAD"),
        "source_sha256": io.source_hashes(), "compiler": compiler, "flags": io.FLAGS,
        "entmax": {**v2.check_entmax(make_model=make_model, kinds=(MGU,)), "uses_ste": False},
        "native_cap": native_cap(io=io, mirror_type=mirror_type, make_model=make_model),
        "world": world, "anti_shortcut": scale.anti_shortcut(),
        "state_bound": STATE_BOUND, "feature_bound": 2 * STATE_BOUND,
        "cases": [], "growth": [], "gate_budget": [], "stress": [], "export_checks": [],
    }
    for seed in range(3):
        for kind in NAMES:
            model = make_model(kind, seed).eval()
            weights = io.RAW / "gate_weights.bin"
            if args.trained:
                checkpoint = torch.load(io.RAW / f"model_s{seed}_m{kind}.pt", weights_only=True,
                                        map_location="cpu")
                model.load_state_dict(checkpoint["state"])
                model.count = checkpoint["edges_per_column"]
                weights = io.model_path(seed, kind)
                reexport = io.RAW / "parity_reexport.bin"
                export(reexport, model)
                rate_error = v2.verify_export(weights, reexport, 2 if kind == MGU else kind)
                manifest["export_checks"].append({"seed": seed, "model": kind,
                                                  "weight_sha256": io.digest(weights),
                                                  "rate_max_error": rate_error})
            else:
                export(weights, model)
            torch_error = v2.torch_parity(model, kind, seed, weights, raw=io.RAW, invoke=io.native)
            growth = io.native("growth", weights, seed)
            assert all(r["jump"] == 0. and r["bit_differences"] == 0 and r["frozen_bytes_equal"] for r in growth)
            manifest["growth"].append({"seed": seed, "model": kind, "expansions": growth,
                                       "coverage_test": io.native("consolidation", weights) if seed == 0 else None})
            if kind == MGU:
                manifest["gate_budget"].append({"seed": seed, **v2.gate_budget(model)})
                manifest["stress"].append(stress(weights, seed, io=io))
            for size in range(1, 6):
                record = {"seed": seed, "model": kind, "capacity": 12 + 4 * size, "torch_max_error": torch_error}
                for op, pure in (("step", True), ("step_and_learn", False)):
                    errors, evidence = v2.assert_trace(weights, model, kind, seed, size, pure,
                                                       raw=io.RAW, invoke=io.native, mirror_type=mirror_type)
                    if kind == MGU:
                        check_bounds(evidence)
                    record[op] = {"max_error": max(errors.values()), "field_errors": errors, **evidence}
                manifest["cases"].append(record)
            print(f"parity seed={seed} model={kind} passed", flush=True)
    manifest["pass_gate"] = len(manifest["cases"]) == 30
    io.save(io.RUN / ("trained_parity.json" if args.trained else "pretraining_gate.json"), manifest)


if __name__ == "__main__":
    main()
