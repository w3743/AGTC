"""Evidence and binary provenance for the two-arm v3 run."""
import json
import subprocess

from diff_routing_v2_io import FLAGS as V2_FLAGS, ROOT, digest, git, save

RUN = ROOT / "runs" / "diff_routing_v3"
RAW = RUN / "raw"
EXE = RUN / "diff_routing_v3_bench"
FLAGS = [*V2_FLAGS, "-DDIFF_ROUTING_V3"]
REFERENCE = ROOT / "runs" / "diff_routing_v2"
REFERENCE_RESULTS = "0dafb11c"


def native(*args):
    return json.loads(subprocess.check_output([str(EXE), *map(str, args)], text=True, cwd=ROOT))


def source_hashes():
    sources = sorted(ROOT.glob("diff_routing_v[123]*.*"))
    sources += sorted(ROOT.glob("edge_scale_v1*.*"))
    return {p.name: digest(p) for p in [EXE, *sources] if p.suffix in ("", ".py", ".hpp", ".cpp")}


def model_path(seed, kind):
    return RAW / f"stage0_s{seed}_m{kind}.bin"
