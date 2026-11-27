"""Benchmark the final v2 masks using the unmodified v1 ARM64 executable source."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

import selfgen_vehicle_native as v1
from selfgen_vehicle_v2_study import RUN, checkpoint, digest, read, require_gate, write


def measure(label, seed, cpu, repeats):
    paths = {
        "freetopo": checkpoint("devgrow_freetopo", seed, label),
        "mamba": checkpoint("mamba_stable", seed, label),
        "transformer": checkpoint("causal_transformer", seed, label),
    }
    update_counts = set()
    for path in paths.values():
        metadata = read(path.with_suffix(".json"))
        if not metadata["config"]["complete"] or digest(path) != metadata["checkpoint_sha256"]:
            raise RuntimeError(f"Incomplete or modified checkpoint: {path}")
        update_counts.add(metadata["curve"][-1]["window"])
    if len(update_counts) != 1:
        raise ValueError("Native checkpoints must use equal window budgets")
    args = SimpleNamespace(
        models=list(paths), freetopo_checkpoint=paths["freetopo"], mamba_checkpoint=paths["mamba"],
        transformer_checkpoint=paths["transformer"], steps=[160, 256, 384], split="unseen",
        freetopo_modules=None, freetopo_width=None, trace_seed=64_028 + seed, init_seed=9301 + seed,
        require_update=update_counts.pop(), cpu=cpu, repeats=repeats, warmups=10, cxx="g++",
        study_seed=None,
    )
    try:
        gpu_before = subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv",
        ], text=True)
    except (OSError, subprocess.CalledProcessError):
        gpu_before = None
    with tempfile.TemporaryDirectory(prefix="selfgen_vehicle_v2_native_", dir=RUN) as temporary:
        report = v1.run_experiment(args, Path(temporary))
    models = report["models"]
    growth = models["freetopo"]
    upper = growth["structural_mac_exact_mask_max"]
    report["comparison"] = {
        other: [
            {"steps": a["steps"], "p50_ratio": a["p50_step_us"] / b["p50_step_us"],
             "p50_pass": a["p50_step_us"] <= b["p50_step_us"], "mac_pass": upper <= b["mac_min_per_step"]}
            for a, b in zip(growth["results"], models[other]["results"], strict=True)
        ] for other in ("mamba", "transformer")
    }
    report["gpu_before"] = gpu_before
    report["study_seed"] = seed
    report["latency_and_mac_pass"] = all(
        row["p50_pass"] and row["mac_pass"] for rows in report["comparison"].values() for row in rows
    )
    report["scope"] = "Offline WSL2 ARM64 CPU inference. RK3588 vehicle-device verification pending."
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--repeats", type=int, default=75)
    parser.add_argument("--pilot", action="store_true", help="seed 0 offline preflight only")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not args.pilot:
        require_gate(args.label)
    status = "native_pilot" if args.pilot else "native"
    for seed in (0,) if args.pilot else (0, 1, 2):
        output = RUN / f"{args.label}_{status}_s{seed}.json"
        try:
            report = measure(args.label, seed, args.cpu, args.repeats)
        except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
            write(output, {"study_seed": seed, "error": str(exc), "latency_and_mac_pass": False})
            print(f"C++ benchmark s{seed}: {exc}", flush=True)
        else:
            report["pilot_only"] = args.pilot
            write(output, report)


if __name__ == "__main__":
    main()
