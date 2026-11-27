"""Screen Seed 1, then retrain Stage 0 from initialization on the exact v2 schedule."""
import argparse
from functools import partial
import os
import shutil
from statistics import mean
import subprocess
import sys
import time

import diff_routing_v2_train as v2
import torch

from diff_routing_v2_model import route_initialization
from diff_routing_v5_io import REFERENCE, REFERENCE_RESULTS
from diff_routing_v6_evaluate import stage0_sources
import diff_routing_v8_io as io
from diff_routing_v8_model import ACTIVATIONS, BASE, FLOOR, MGU, NAMES, export, make

SCREEN_SEED = 1
SCREEN_STEPS = 128
QUALITY_TARGETS = {"nominal_rmse": .02009, "ood_recall": .8822, "ood_rmse": .04872}


def configure():
    io.require_n1x()
    if not torch.cuda.is_available() or "N1X" not in torch.cuda.get_device_name():
        raise RuntimeError("local N1X CUDA required")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    io.RAW.mkdir(parents=True, exist_ok=True)


def environment():
    return {
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": subprocess.check_output(["/usr/lib/wsl/lib/nvidia-smi",
                                        "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader"], text=True).strip(),
        "compiler": subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip(),
        "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "deterministic": True, "tf32": False,
    }


def metrics(executable, weights):
    quality = [io.invoke(executable, "ood", weights, SCREEN_SEED, fault, 0, 0, 1)["full"]
               for fault in range(4)]
    tour = io.invoke(executable, "lifetime", weights, SCREEN_SEED)["tour"]
    return {
        "nominal_recall": quality[0]["recall"], "nominal_rmse": quality[0]["rmse"],
        "ood_recall": mean(row["recall"] for row in quality[1:]),
        "ood_rmse": mean(row["rmse"] for row in quality[1:]),
        "early_return_rmse": mean(v["early"]["rmse"] for v in tour),
        "r4": next(v for v in tour if v["regime"] == 4),
    }


def screen(reference):
    started = time.monotonic()
    commit = io.git("rev-parse", "HEAD")
    first_exe = io.RAW / f"screen_{ACTIVATIONS[0]}" / "bench"
    first_exe.parent.mkdir(exist_ok=True)
    io.build(ACTIVATIONS[0], first_exe)
    data, positions, rows, stats = v2.dataset(
        SCREEN_SEED, raw=io.RAW, invoke=partial(io.invoke, first_exe))
    assert stats == reference["data"][str(SCREEN_SEED)]
    init = route_initialization(data[..., :v2.X])
    arms = {}
    base = REFERENCE / "raw" / f"stage0_s{SCREEN_SEED}_m0.bin"
    main_hash = next(f["weight_sha256"] for f in reference["fits"]
                     if (f["seed"], f["model"]) == (SCREEN_SEED, 0))
    assert io.digest(base) == main_hash
    arms["main"] = {"weight_sha256": main_hash, **metrics(first_exe, base)}
    for activation in ACTIVATIONS:
        directory = io.RAW / f"screen_{activation}"
        directory.mkdir(exist_ok=True)
        executable = directory / "bench"
        if executable != first_exe:
            io.build(activation, executable)
        fit = v2.fit(SCREEN_SEED, MGU, data, positions, rows[:SCREEN_STEPS], init, False, commit,
                     raw_dir=directory, names=NAMES, make_model=partial(make, activation=activation),
                     export_model=export)
        weights = directory / f"stage0_s{SCREEN_SEED}_m{MGU}.bin"
        row = metrics(executable, weights)
        arms[activation] = {
            **row, "fit": fit, "flags": io.flags(activation), "executable_sha256": io.digest(executable),
            "meets_all_quality_targets": row["nominal_recall"] == 1.
            and row["nominal_rmse"] <= QUALITY_TARGETS["nominal_rmse"]
            and row["ood_recall"] >= QUALITY_TARGETS["ood_recall"]
            and row["ood_rmse"] <= QUALITY_TARGETS["ood_rmse"],
        }
        print(f"screen {activation}: nominal {row['nominal_recall']:.2%}/{row['nominal_rmse']:.5f} "
              f"OOD {row['ood_recall']:.2%}/{row['ood_rmse']:.5f} return {row['early_return_rmse']:.5f}",
              flush=True)
    eligible = [a for a in ACTIVATIONS if arms[a]["meets_all_quality_targets"]]
    selected = min(eligible or ACTIVATIONS, key=lambda a: (arms[a]["early_return_rmse"], arms[a]["ood_rmse"]))
    io.save(io.RUN / "screen_summary.json", {
        "source_commit": commit, "source_sha256": {name: io.digest(io.ROOT / name) for name in io.SOURCES},
        "seed": SCREEN_SEED, "lifetime_stream": SCREEN_SEED, "optimizer_steps_per_candidate": SCREEN_STEPS,
        "full_schedule_steps": v2.STEPS, "fast_gate_floor_percent": FLOOR, "data": stats,
        "selection": "Lowest Stream 1 mean early-return RMSE among candidates meeting the nominal and strict OOD "
                     "targets, or among both if neither qualifies. Lower OOD RMSE breaks a tie.",
        "quality_targets": QUALITY_TARGETS, "eligible_activations": eligible, "selected_activation": selected,
        "arms": arms, "elapsed_seconds": time.monotonic() - started, **environment(),
    })
    print(f"selected {selected}", flush=True)


def artifact_hashes(seed, kind):
    return {name: io.digest(io.RAW / name) for name in (
        f"stage0_s{seed}_m{kind}.bin", f"curve_s{seed}_m{kind}.npy",
        f"topology_s{seed}_m{kind}.npz", f"model_s{seed}_m{kind}.pt")}


def reuse_main(fit, reference_commit):
    seed = fit["seed"]
    for prefix, ext in (("stage0", "bin"), ("curve", "npy"), ("topology", "npz"), ("model", "pt")):
        name = f"{prefix}_s{seed}_m0.{ext}"
        shutil.copyfile(REFERENCE / "raw" / name, io.RAW / name)
    assert io.digest(io.model_path(seed, 0)) == fit["weight_sha256"]
    assert io.digest(io.RAW / f"curve_s{seed}_m0.npy") == fit["curve_sha256"]
    return {**fit, "reused_reference_results_commit": reference_commit,
            "artifact_sha256": artifact_hashes(seed, 0)}


def train(reference, resume):
    diagnostic = io.read("screen_summary")
    assert diagnostic["source_sha256"] == {name: io.digest(io.ROOT / name) for name in io.SOURCES}
    activation = diagnostic["selected_activation"]
    io.build(activation)
    reference_commit = io.git("rev-parse", REFERENCE_RESULTS)
    commit = io.git("rev-parse", "HEAD")
    settings = {
        **reference, "source_commit": commit, "source_branch": io.git("branch", "--show-current"),
        "source_sha256": io.source_hashes(), "command": [sys.executable, *sys.argv], **environment(),
        "candidate_activation": activation, "fast_gate_floor_percent": FLOOR,
        "centering_policy": "gate_only", "candidate_initialized_from_scratch": True, "data": {}, "fits": [],
    }
    if resume and (io.RUN / "training_summary.json").exists():
        prior = io.read("training_summary")
        if prior["source_sha256"] == settings["source_sha256"]:
            settings["source_commit"] = prior["source_commit"]
    main_fits = {fit["seed"]: fit for fit in reference["fits"] if fit["model"] == 0}
    for seed in range(3):
        data, positions, rows, stats = v2.dataset(seed, raw=io.RAW, invoke=io.native)
        assert stats == reference["data"][str(seed)], (seed, "v2 dataset/protocol mismatch")
        settings["data"][seed] = stats
        settings["fits"].append(reuse_main(main_fits[seed], reference_commit))
        init = route_initialization(data[..., :v2.X])
        fit = v2.fit(seed, MGU, data, positions, rows, init, resume, settings["source_commit"],
                     raw_dir=io.RAW, names=NAMES, make_model=partial(make, activation=activation),
                     export_model=export)
        assert io.digest(io.RAW / f"curve_s{seed}_m{MGU}.npy") == fit["curve_sha256"]
        settings["fits"].append({**fit, "optimizer_steps": len(rows), "candidate_activation": activation,
                                 "fast_gate_floor_percent": FLOOR, "artifact_sha256": artifact_hashes(seed, MGU)})
        io.save(io.RUN / "training_summary.json", settings)
        del data, positions, rows
    print("TRAINING COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--screen", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    configure()
    _, reference = stage0_sources()
    assert reference["baseline_sha"] == BASE
    if args.screen:
        screen(reference)
    else:
        train(reference, args.resume)


if __name__ == "__main__":
    main()
