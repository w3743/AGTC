"""Local N1X inputs and provenance for the gate-centred MGU replay."""
import json
import subprocess

import diff_routing_v5_io as v5
from diff_routing_v2_io import FLAGS as BASE_FLAGS, ROOT, digest, git, save
from diff_routing_v5_model import BASE, MGU

RUN = ROOT / "runs" / "diff_routing_v6"
RAW = RUN / "raw"
EXE = RUN / "diff_routing_v6_bench"
POLICY = "gate_only"
NAMES = {0: "Main_TopK_STE", MGU: "RouteAB_v6_GateCentered"}
FLAGS = [*BASE_FLAGS, f"-DDIFF_ROUTING_V6={POLICY}"]
V5_RESULTS = "602218e3665f5468eaa8fa2d46fca9a494ca6608"
SOURCES = tuple(dict.fromkeys((*v5.SOURCES,
    "diff_routing_v6_io.py", "diff_routing_v6_evaluate.py", "diff_routing_v6_tests.py",
    "diff_routing_v5_tests.py", "diff_routing_v2_tests.py", "diff_routing_v2_io.py",
    "diff_routing_v2_evaluate.py", "diff_routing_v3_evaluate.py",
    "diff_routing_v1_tests.py", "diff_routing_v1_evaluate.py", "edge_scale_v1_gate.py",
)))


def require_n1x():
    v5.require_n1x()
    if git("rev-parse", "brain/main") != BASE:
        raise RuntimeError("brain/main baseline ref changed")


def invoke(executable, *args):
    return json.loads(subprocess.check_output([str(executable), *map(str, args)], text=True, cwd=ROOT))


def native(*args):
    return invoke(EXE, *args)


def build(executable=EXE, flags=FLAGS):
    subprocess.run(["g++", *flags, "diff_routing_v2_bench.cpp", "-o", str(executable)], cwd=ROOT, check=True)


def source_hashes():
    return {p.name: digest(p) for p in (EXE, *(ROOT / name for name in SOURCES))}


def model_path(seed, kind):
    return RAW / f"stage0_s{seed}_m{kind}.bin"


def read(name):
    return v5.read(name, root=RUN)
