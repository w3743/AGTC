"""Paths, local builds and provenance for the N1X v8 protocol."""
import diff_routing_v7_io as v7
from diff_routing_v2_io import FLAGS as BASE_FLAGS, ROOT, digest, git, save
from diff_routing_v6_io import build as build_native, invoke, require_n1x
from diff_routing_v8_model import ACTIVATIONS, NAMES

RUN = ROOT / "runs" / "diff_routing_v8"
RAW = RUN / "raw"
EXE = RUN / "diff_routing_v8_bench"
SOURCES = (*v7.SOURCES, "diff_routing_v8_model.py", "diff_routing_v8_io.py",
           "diff_routing_v8_train.py", "diff_routing_v3_io.py")


def read(name):
    return v7.v6.v5.read(name, root=RUN)


def flags(activation):
    if activation not in ACTIVATIONS:
        raise ValueError(f"unknown candidate activation {activation}")
    return [*BASE_FLAGS, f"-DDIFF_ROUTING_V8={int(activation == 'tanh')}"]


def build(activation, executable=EXE):
    build_native(executable, flags(activation))


def native(*args):
    return invoke(EXE, *args)


def source_hashes():
    return {p.name: digest(p) for p in (EXE, *(ROOT / name for name in SOURCES))}


def model_path(seed, kind):
    return RAW / f"stage0_s{seed}_m{kind}.bin"


class Protocol(v7.Protocol):
    RUN, RAW, EXE, NAMES = RUN, RAW, EXE, NAMES
    native = staticmethod(native)
    source_hashes = staticmethod(source_hashes)
    model_path = staticmethod(model_path)

    def __init__(self, activation):
        self.FLAGS = flags(activation)
