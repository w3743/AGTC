"""Offline, nominal-only FreeTopo v1 Stage-0 training."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import diff_routing_v2_train as paired
from diff_routing_v2_model import route_initialization
from diff_routing_v5_model import MGU, export as export_legacy
from diff_routing_v7_model import FlooredMGU

RUN = ROOT / "runs"
NAMES = {MGU: "FreeTopo_v1"}
FLOOR = 45


class FreeTopo(FlooredMGU):
    """Entmax-1.5 routing with a convex softsign recurrence."""

    def __init__(self, seed, kind, initialization):
        super().__init__(seed, kind, initialization, floor=FLOOR)


def make(seed, initialization=None):
    from diff_routing_v2_model import make as make_paired

    return make_paired(2, seed, initialization, model_type=FreeTopo)


def load_checkpoint(path, seed):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = make(seed)
    model.load_state_dict(checkpoint["state"])
    model.count = checkpoint["edges_per_column"]
    return model.eval()


def _make_paired_model(kind, seed, initialization):
    if kind != MGU:
        raise ValueError(f"unexpected training kind {kind}")
    return make(seed, initialization)


def train(seeds, output, resume):
    from diff_routing_v2_io import FLAGS, digest, git, save
    from freetopo_v1_export import convert_checkpoint

    if not torch.cuda.is_available() or "N1X" not in torch.cuda.get_device_name():
        raise RuntimeError("Local WSL2 NVIDIA RTX Spark N1X CUDA is required")
    if "microsoft" not in os.uname().release.lower():
        raise RuntimeError("Run training from the local WSL2 environment")

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    output = output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Training output must remain in the FreeTopo research directory")
    output.mkdir(parents=True, exist_ok=True)
    executable = output / "dataset_gen"
    subprocess.run(["g++", *FLAGS, "diff_routing_v2_bench.cpp", "-o", str(executable)],
                   check=True, cwd=ROOT.parent)

    def dataset_command(operation, *args):
        if operation != "dataset":
            raise ValueError(f"unknown dataset operation {operation}")
        result = subprocess.check_output([str(executable), operation, *map(str, args)], text=True)
        return json.loads(result)

    reference = ROOT.parent / "runs" / "diff_routing_v8" / "training_summary.json"
    recorded = json.loads(reference.read_text(encoding="utf-8"))["data"]
    sources = [Path(__file__), ROOT / "freetopo_v1_export.py"]
    sources += [ROOT.parent / name for name in (
        "diff_routing_v2_train.py", "diff_routing_v2_model.py", "diff_routing_v1_model.py",
        "diff_routing_v5_model.py", "diff_routing_v7_model.py", "edge_scale_v1_model.py",
    )]
    source_fingerprints = {path.name: digest(path) for path in sources}
    summary_path = output / "training_summary.json"
    commit = git("rev-parse", "HEAD")
    summary = {
        "model": NAMES[MGU], "source_commit": commit, "source_sha256": source_fingerprints,
        "dataset_generator_sha256": digest(executable), "command": sys.argv,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"], "deterministic": True, "tf32": False,
        "steps": paired.STEPS, "batch": paired.BATCH, "episodes_per_seed": paired.EPISODES,
        "candidate_activation": "softsign", "fast_gate_floor_percent": FLOOR, "curriculum": False,
        "data": {}, "fits": {},
    }
    if resume and summary_path.exists():
        previous = json.loads(summary_path.read_text())
        if previous["source_sha256"] == source_fingerprints and previous["source_commit"] == commit:
            summary["data"] = previous["data"]
            summary["fits"] = previous["fits"]
        else:
            resume = False
    elif resume:
        resume = False

    for seed in seeds:
        data, positions, rows, stats = paired.dataset(seed, raw=output, invoke=dataset_command)
        if stats != recorded[str(seed)]:
            raise RuntimeError(f"Seed {seed} nominal dataset or batch-order hash differs from v8")
        summary["data"][str(seed)] = stats
        initialization = route_initialization(data[..., :paired.X])
        fit = paired.fit(seed, MGU, data, positions, rows, initialization, resume, commit, raw_dir=output,
                         names=NAMES, make_model=_make_paired_model, export_model=export_legacy)
        weights = output / f"stage0_s{seed}.ftbin"
        legacy = output / f"stage0_s{seed}_m{MGU}.bin"
        convert_checkpoint(legacy, weights)
        files = [weights, legacy, output / f"model_s{seed}_m{MGU}.pt",
                 output / f"curve_s{seed}_m{MGU}.npy", output / f"topology_s{seed}_m{MGU}.npz"]
        summary["fits"][str(seed)] = {**fit, "artifact_sha256": {p.name: digest(p) for p in files}}
        save(summary_path, summary)
        del data, positions, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=(0, 1, 2), nargs="+", default=(0, 1, 2))
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(dict.fromkeys(args.seeds), args.output, args.resume)


if __name__ == "__main__":
    main()
