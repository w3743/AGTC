"""Train the bounded arm and pair it with the hash-verified v2 Main fits."""
import argparse
import json
import os
import shutil
import subprocess
import sys

import torch

import diff_routing_v2_train as v2
from diff_routing_v2_model import route_initialization
from diff_routing_v3_io import RAW, RUN, REFERENCE, REFERENCE_RESULTS, digest, git, native, save, source_hashes
from diff_routing_v3_model import BASE, BOUNDED, NAMES, export, make


def copy_reference(seed, fit):
    # Keep the original Main checkpoint and its original training provenance.
    for name in (f"stage0_s{seed}_m0.bin", f"curve_s{seed}_m0.npy",
                 f"topology_s{seed}_m0.npz", f"model_s{seed}_m0.pt"):
        source = REFERENCE / "raw" / name
        if source.exists():
            shutil.copyfile(source, RAW / name)
    assert digest(RAW / f"stage0_s{seed}_m0.bin") == fit["weight_sha256"]
    assert digest(RAW / f"curve_s{seed}_m0.npy") == fit["curve_sha256"]
    return {**fit, "reused_reference_results_commit": git("rev-parse", REFERENCE_RESULTS)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    commit = git("rev-parse", "HEAD")
    assert git("branch", "--show-current") == "brain/exp-diff-routing"
    assert os.uname().machine == "aarch64" and "microsoft" in os.uname().release.lower()
    if not torch.cuda.is_available() or "N1X" not in torch.cuda.get_device_name():
        raise RuntimeError("local N1X CUDA required")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    RAW.mkdir(parents=True, exist_ok=True)
    reference = json.loads(git("show", f"{REFERENCE_RESULTS}:./runs/diff_routing_v2/training_summary.json"))
    paired = {f["seed"]: f for f in reference["fits"] if f["model"] == 0}
    assert reference["baseline_sha"] == BASE and reference["curriculum"] is False
    settings = {
        **reference, "source_commit": commit, "source_sha256": source_hashes(),
        "command": [sys.executable, *sys.argv], "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": subprocess.check_output(["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader"], text=True).strip(),
        "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "data": {}, "fits": [],
    }
    # An evaluation-only commit does not invalidate a completed fit. Check the
    # training/runtime fingerprints before passing its original commit to resume.
    prior_path = RUN / "training_summary.json"
    if args.resume and prior_path.exists():
        prior = json.loads(prior_path.read_text())
        keys = ("diff_routing_v3_model.py", "diff_routing_v3_train.py", "diff_routing_v2_train.py",
                "diff_routing_v2_model.py", "edge_scale_v1_model.py", "diff_routing_v1_model.py")
        if all(prior["source_sha256"][key] == settings["source_sha256"][key] for key in keys):
            commit = prior["source_commit"]
            settings["source_commit"] = commit
    for seed in range(3):
        data, positions, rows, stats = v2.dataset(seed, raw=RAW, invoke=native)
        assert stats == reference["data"][str(seed)], (seed, "v2 dataset/protocol mismatch")
        settings["data"][seed] = stats
        settings["fits"].append(copy_reference(seed, paired[seed]))
        initialization = route_initialization(data[..., :v2.X])
        settings["fits"].append(v2.fit(
            seed, BOUNDED, data, positions, rows, initialization, args.resume, commit,
            raw_dir=RAW, names=NAMES, make_model=make, export_model=export))
        save(RUN / "training_summary.json", settings)
        del data, positions, rows
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
