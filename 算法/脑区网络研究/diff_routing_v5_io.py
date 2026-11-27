"""Paths and provenance for the local two-arm v5 run."""
import json
import os
import subprocess

from diff_routing_v2_io import FLAGS as V2_FLAGS, ROOT, digest, git, save
from diff_routing_v3_io import REFERENCE, REFERENCE_RESULTS

RUN = ROOT / "runs" / "diff_routing_v5"
RAW = RUN / "raw"
EXE = RUN / "diff_routing_v5_bench"
FLAGS = [*V2_FLAGS, "-DDIFF_ROUTING_V5"]
SOURCES = (
    "diff_routing_v5_model.py", "diff_routing_v5_train.py", "diff_routing_v5_io.py",
    "diff_routing_v5_runtime.hpp", "diff_routing_v4_runtime.hpp",
    "diff_routing_v2_bench.cpp", "diff_routing_v2_runtime.hpp",
    "diff_routing_v2_model.py", "diff_routing_v2_train.py", "diff_routing_v1_model.py",
    "edge_scale_v1_bench.cpp", "edge_scale_v1_runtime.hpp", "edge_scale_v1_world.hpp",
    "edge_scale_v1_model.py",
)


def require_n1x():
    if (os.uname().machine != "aarch64" or "microsoft" not in os.uname().release.lower()
            or ROOT.as_posix() != "/mnt/c/pinoeer/AGTC-wt-n1x/算法/脑区网络研究"
            or git("branch", "--show-current") != "brain/exp-diff-routing"):
        raise RuntimeError("v5 requires the local N1X WSL2 worktree and brain/exp-diff-routing")


def native(*args):
    return json.loads(subprocess.check_output([str(EXE), *map(str, args)], text=True, cwd=ROOT))


def source_hashes():
    return {p.name: digest(p) for p in (EXE, *(ROOT / name for name in SOURCES))}


def model_path(seed, kind):
    return RAW / f"stage0_s{seed}_m{kind}.bin"


def read(name, root=RUN):
    return json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
