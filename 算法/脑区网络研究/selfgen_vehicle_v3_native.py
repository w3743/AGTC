"""Export the frozen routing bias and verify the original ARM64 C++ kernel."""

import argparse
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

import selfgen_vehicle_native as native
import selfgen_vehicle_study as base
from selfgen_vehicle_v3_model import MODELS, RoutedFreeTopo, export_state
from selfgen_vehicle_v3_study import (
    RUN, SEEDS, Protocol, assert_checkpoint, checkpoint, digest, gate_file, load, require_gate, save,
)


def bench_args(paths, seed, cpu, repeats):
    kinds = (("freetopo", MODELS[0]), ("mamba", MODELS[2]), ("transformer", MODELS[3]))
    return SimpleNamespace(
        models=[kind for kind, model in kinds if model in paths],
        freetopo_checkpoint=paths.get(MODELS[0]), mamba_checkpoint=paths.get(MODELS[2]),
        transformer_checkpoint=paths.get(MODELS[3]),
        steps=[160, 256, 384], split="unseen", freetopo_modules=None, freetopo_width=None,
        trace_seed=4_651_147 + 47_549 * seed, init_seed=9301 + seed, require_update=None,
        cpu=cpu, repeats=repeats, warmups=10, cxx="g++", study_seed=None)


def measure(label, protocol, seed, cpu, repeats):
    if platform.machine().lower() not in {"aarch64", "arm64"}:
        raise RuntimeError("The native benchmark requires an ARM64 execution host")
    with tempfile.TemporaryDirectory(prefix="selfgen_vehicle_v3_native_", dir=RUN) as temporary:
        directory = Path(temporary)
        paths, checkpoint_info = {}, {}
        for name in MODELS:
            source, info = assert_checkpoint(label, name, seed, protocol)
            model, _, saved = load(source, "cpu")
            path = directory / f"selfgen_vehicle_v3_{name}.pt"
            checkpoint_info[name] = {"name": source.name, "sha256": info["sha256"],
                                     "update": saved["update"],
                                     "frozen_usage": model.ema_usage.tolist() if isinstance(model, RoutedFreeTopo) else None}
            save(path, {"model": export_state(model), "config": saved["config"], "update": saved["update"]})
            paths[name] = path
        args = bench_args(paths, seed, cpu, repeats)
        report = native.run_experiment(args, directory)
        args.models = ["freetopo"]
        args.freetopo_checkpoint = paths[MODELS[1]]
        report["static_reference"] = native.run_experiment(args, directory)
    report["checkpoints"] = checkpoint_info
    report["seed"] = seed
    report["scope"] = "Offline WSL2 ARM64. RK3588 timing and vehicle acceptance are pending."
    comparison = {}
    target = report["models"]["freetopo"]
    max_macs = target["structural_mac_exact_mask_max"]
    for other in ("mamba", "transformer"):
        comparison[other] = [
            {"steps": a["steps"], "p50_pass": a["p50_step_us"] <= b["p50_step_us"],
             "p50_ratio": a["p50_step_us"] / b["p50_step_us"],
             "mac_pass": max_macs <= b["mac_min_per_step"]}
            for a, b in zip(target["results"], report["models"][other]["results"], strict=True)
        ]
    report["comparison"] = comparison
    report["latency_and_mac_pass"] = all(row["p50_pass"] and row["mac_pass"]
                                            for rows in comparison.values() for row in rows)
    try:
        report["gpu_status"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,temperature.gpu,memory.used", "--format=csv"], text=True)
    except (OSError, subprocess.CalledProcessError):
        report["gpu_status"] = None
    return report


def preflight(label, cpu, repeats):
    if platform.machine().lower() not in {"aarch64", "arm64"}:
        raise RuntimeError("The native benchmark requires an ARM64 execution host")
    name = MODELS[0]
    source = checkpoint(label, name, 0)
    info = base.json_read(source.with_suffix(".json"))
    model, _, saved = load(source, "cpu")
    if digest(source) != info["sha256"] or not info["complete"]:
        raise ValueError("The preflight requires a complete seed-0 training checkpoint")
    if int(model.hidden_mask.sum()) != model.hidden_budget or int(model.adjacency_mask.sum()) != model.adjacency_budget:
        raise ValueError("The preflight requires mature seed-0 masks")
    with tempfile.TemporaryDirectory(prefix="selfgen_vehicle_v3_native_preflight_", dir=RUN) as temporary:
        directory = Path(temporary)
        path = directory / "selfgen_vehicle_v3_freetopo.pt"
        save(path, {"model": export_state(model), "config": saved["config"], "update": saved["update"]})
        report = native.run_experiment(bench_args({name: path}, 0, cpu, repeats), directory)
    report.update(seed=0, pilot_only=True, checkpoint_sha256=info["sha256"], checkpoint_update=saved["update"])
    base.json_write(RUN / f"selfgen_vehicle_v3_{label}_native_preflight_s0.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--repeats", type=int, default=75)
    parser.add_argument("--preflight", action="store_true", help="Seed-0 mature model ABI check only")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.preflight:
        preflight(args.label, args.cpu, args.repeats)
        return
    protocol = Protocol(**base.json_read(gate_file(args.label))["protocol"])
    require_gate(args.label, protocol)
    for seed in SEEDS:
        output = RUN / f"selfgen_vehicle_v3_{args.label}_native_s{seed}.json"
        try:
            report = measure(args.label, protocol, seed, args.cpu, args.repeats)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
            report = {"seed": seed, "error": str(exc), "latency_and_mac_pass": False}
            print(f"C++ s{seed} failed verification: {exc}", flush=True)
        base.json_write(output, report)


if __name__ == "__main__":
    main()
