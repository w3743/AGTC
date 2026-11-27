"""Benchmark the unchanged ARM64 benchmark ABI with either V4 column width."""

import argparse
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import torch

import selfgen_vehicle_native as native
from selfgen_vehicle_v3_model import export_state
from selfgen_vehicle_v4_model import MODELS, SHAPES, VehicleFreeTopo, make_model
from selfgen_vehicle_v4_study import ROOT, RUN, SEEDS, digest, load, require_gate, run_path, write


KINDS = dict(zip(MODELS, ("freetopo", "freetopo", "mamba", "transformer"), strict=True))
LENGTHS = (160, 256, 384)


def budget(model):
    return native.maximum_sparse_macs(model)


def static_budgets():
    return {shape: {"dimensions": dimensions, **budget(make_model(MODELS[1], 0, shape))}
            for shape, dimensions in SHAPES.items()}


@torch.inference_mode()
def export(path, model):
    if isinstance(model, VehicleFreeTopo):
        weights = export_state(model)
        _, adjacency = model._slow_weights(None)
        weights.update(_recurrent_mask=model.hidden_mask, _adjacency=adjacency,
                       _groups=model.obs_group, _budget=model.k, _block=model.block_size)
        native.write_tensors(path, weights)
    else:
        native.export_weights(path, model)


def run_model(binary, path, model, name, directory, seed, cpu, repeats):
    kind = KINDS[name]
    weights, trace, parity = (directory / suffix for suffix in ("weights.bin", "observations.bin", "parity.f32"))
    export(weights, model)
    rows = []
    for trace_seed, split in ((9_651_147 + seed * 47_549, "unseen"), (9_713_441 + seed * 47_549, "seen")):
        observations, scenario = native.teacher_trace(trace_seed, max(LENGTHS), split)
        native.write_tensors(trace, {"observations": observations})
        expected, cache = native.reference_trace(model, observations, set(LENGTHS))
        macs = tuple(native.macs(model, expected))
        for length in LENGTHS:
            cmd = ["taskset", "-c", str(cpu), str(binary), kind, str(weights), str(length),
                   "10", str(repeats), str(parity), str(trace)]
            timings = json.loads(subprocess.check_output(cmd, text=True))
            error = native.parity_check(parity, expected[:length], cache.get(length, {}))
            row = {**timings, "parity_max_abs": max(error.values()), "parity_per_tensor": error,
                   "trace_sha256": digest(trace), "trace_seed": trace_seed, "split": split,
                   "scenario": scenario, "sample_steps": length * repeats,
                   "mac_mean": sum(macs[:length]) / length, "mac_observed_max": max(macs[:length])}
            rows.append(row)
            print(f"{name} s{seed} {split} {length} p50={row['p50_step_us']:.2f} us "
                  f"error={row['parity_max_abs']:.3g}", flush=True)
    info = {"checkpoint_sha256": digest(path), "export_sha256": digest(weights), "results": rows,
            "initial_state_bytes": native.tensor_tree_bytes(model.initial_state(1))}
    if isinstance(model, VehicleFreeTopo):
        info.update(shape=model.shape, K=model.k, **budget(model))
    return info


def run(label, shape, seed, names, cpu, repeats, pilot):
    if platform.machine().lower() not in {"aarch64", "arm64"}:
        raise RuntimeError("Native timing requires an ARM64 host")
    source = ROOT / "selfgen_vehicle_bench.cpp"
    report = {"seed": seed, "pilot": pilot, "cpu": cpu, "flags": native.FLAGS,
              "platform": platform.platform(), "cpu_details": subprocess.check_output(["lscpu"], text=True),
              "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
              "torch": str(torch.__version__), "kernel_sha256": digest(source), "fp32_limit": native.EPS,
              "scope": "WSL2 ARM64 B=1 FP32 model step, teacher-generated frozen raw observations",
              "sensors_before": native.hardware_sensors(cpu), "models": {}}
    output = RUN / f"selfgen_vehicle_v4_{label}_{shape}_native_s{seed}.json"
    with tempfile.TemporaryDirectory(prefix="selfgen_vehicle_v4_native_", dir=RUN) as temporary:
        directory = Path(temporary)
        binary = directory / "selfgen_vehicle_v4_bench"
        subprocess.run(["g++", *native.FLAGS, str(source), "-o", str(binary)], check=True)
        for name in names:
            path = run_path(label, name, seed, shape)
            model, _, checkpoint = load(path, "cpu")
            if isinstance(model, VehicleFreeTopo) and int(model.hidden_mask.sum()) != model.hidden_budget:
                raise ValueError(f"Use a mature checkpoint for native comparisons: {path}")
            try:
                report["models"][name] = {"update": checkpoint["update"],
                                          **run_model(binary, path, model, name, directory, seed, cpu, repeats)}
            except (ValueError, subprocess.CalledProcessError) as exc:
                report["models"][name] = {"error": str(exc)}
            write(output, report)
    report["sensors_after"] = native.hardware_sensors(cpu)
    report["parity_passed"] = all("results" in row for row in report["models"].values())
    write(output, report)
    return report["parity_passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="joint1")
    parser.add_argument("--pilot-shape", choices=SHAPES)
    parser.add_argument("--budgets", action="store_true")
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--repeats", type=int, default=75)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.budgets:
        result = static_budgets()
        write(RUN / "selfgen_vehicle_v4_capacity.json", result)
        print(json.dumps(result), flush=True)
        return
    if args.pilot_shape:
        if not run(args.label, args.pilot_shape, 0, (MODELS[0],), args.cpu, args.repeats, True):
            raise SystemExit(1)
    else:
        gate = require_gate(args.label)
        results = [run(args.label, gate["shape"], seed, MODELS, args.cpu, args.repeats, False) for seed in SEEDS]
        if not all(results):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
