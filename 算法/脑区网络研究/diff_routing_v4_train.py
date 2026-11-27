"""Run the fixed v2 training protocol for the v4 candidate."""
import argparse
import json
import os
import shutil
import subprocess
import sys

import torch

import diff_routing_v2_train as v2
import diff_routing_v4_io as io
from diff_routing_v2_model import route_initialization
from diff_routing_v4_model import BASE, CENTERED, NAMES, export, make


def reuse_main(fit, reference_commit):
    seed = fit["seed"]
    for name in (f"stage0_s{seed}_m0.bin", f"curve_s{seed}_m0.npy",
                 f"topology_s{seed}_m0.npz", f"model_s{seed}_m0.pt"):
        shutil.copyfile(io.REFERENCE / "raw" / name, io.RAW / name)
    assert io.digest(io.model_path(seed, 0)) == fit["weight_sha256"]
    assert io.digest(io.RAW / f"curve_s{seed}_m0.npy") == fit["curve_sha256"]
    return {**fit, "reused_reference_results_commit": reference_commit}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    io.require_n1x()
    if not torch.cuda.is_available() or "N1X" not in torch.cuda.get_device_name():
        raise RuntimeError("local N1X CUDA required")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    io.RAW.mkdir(parents=True, exist_ok=True)
    reference_commit = io.git("rev-parse", io.REFERENCE_RESULTS)
    reference = json.loads(io.git("show", f"{reference_commit}:./runs/diff_routing_v2/training_summary.json"))
    assert reference["baseline_sha"] == BASE and reference["curriculum"] is False
    main_fits = {fit["seed"]: fit for fit in reference["fits"] if fit["model"] == 0}
    settings = {
        **reference, "source_commit": io.git("rev-parse", "HEAD"), "source_sha256": io.source_hashes(),
        "command": [sys.executable, *sys.argv], "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": subprocess.check_output(["/usr/lib/wsl/lib/nvidia-smi",
                                        "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader"], text=True).strip(),
        "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"], "data": {}, "fits": [],
    }
    summary = io.RUN / "training_summary.json"
    if args.resume and summary.exists():
        prior = io.read("training_summary")
        if prior["source_sha256"] == settings["source_sha256"]:
            settings["source_commit"] = prior["source_commit"]
    for seed in range(3):
        data, positions, rows, stats = v2.dataset(seed, raw=io.RAW, invoke=io.native)
        assert stats == reference["data"][str(seed)], (seed, "v2 dataset/protocol mismatch")
        settings["data"][seed] = stats
        settings["fits"].append(reuse_main(main_fits[seed], reference_commit))
        initialization = route_initialization(data[..., :v2.X])
        settings["fits"].append(v2.fit(
            seed, CENTERED, data, positions, rows, initialization, args.resume, settings["source_commit"],
            raw_dir=io.RAW, names=NAMES, make_model=make, export_model=export))
        io.save(summary, settings)
        del data, positions, rows
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
