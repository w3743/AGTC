"""Paths, native invocation and evidence I/O for the v2 experiment."""
from pathlib import Path

from diff_routing_v1_tests import digest, git, save

import json
import subprocess

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "diff_routing_v2"
RAW = RUN / "raw"
EXE = RUN / "diff_routing_v2_bench"
FLAGS = ["-std=c++20", "-O3", "-march=native", "-ffp-contract=off"]


def native(*args):
    return json.loads(subprocess.check_output([str(EXE), *map(str, args)], text=True, cwd=ROOT))


def source_hashes():
    dependencies = ("diff_routing_v1_model.py", "diff_routing_v1_tests.py",
                    "edge_scale_v1_model.py", "edge_scale_v1_gate.py", "edge_scale_v1_world.hpp",
                    "edge_scale_v1_runtime.hpp", "edge_scale_v1_bench.cpp")
    files = ("diff_routing_v2_io.py", "diff_routing_v2_model.py", "diff_routing_v2_train.py",
             "diff_routing_v2_bench.cpp", "diff_routing_v2_runtime.hpp", *dependencies)
    return {p.name: digest(p) for p in [EXE, *(ROOT / name for name in files)]}


def model_path(seed, kind):
    return RAW / f"stage0_s{seed}_m{kind}.bin"
