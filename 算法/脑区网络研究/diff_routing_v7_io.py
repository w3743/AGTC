"""Local N1X build and evidence paths for the floored MGU."""
import diff_routing_v6_io as v6
from diff_routing_v5_model import BASE, MGU
from diff_routing_v2_io import FLAGS as BASE_FLAGS, ROOT, digest, git, save
from diff_routing_v6_io import build as build_native, invoke, require_n1x

RUN = ROOT / "runs" / "diff_routing_v7"
RAW = RUN / "raw"
EXE = RUN / "diff_routing_v7_bench"
NAMES = {0: "Main_TopK_STE", MGU: "RouteAB_v7_FlooredMGU"}
FLOORS = (30, 35, 45)
DEFAULT_FLOOR = 35
SOURCES = (*v6.SOURCES, "diff_routing_v7_io.py", "diff_routing_v7_evaluate.py", "diff_routing_v7_model.py",
           "diff_routing_v7_tests.py")


def read(name):
    return v6.v5.read(name, root=RUN)


def flags(floor):
    return [*BASE_FLAGS, f"-DDIFF_ROUTING_V7={floor}"]


def build(floor, executable=EXE):
    build_native(executable, flags(floor))


def native(*args):
    return invoke(EXE, *args)


def source_hashes():
    return {p.name: digest(p) for p in (EXE, *(ROOT / name for name in SOURCES))}


def model_path(seed, kind):
    return RAW / f"stage0_s{seed}_m{kind}.bin"


class Protocol:
    """Provide the paths and chosen compiler flags to the shared v2/v5 harnesses."""
    ROOT, RUN, RAW, EXE, NAMES = ROOT, RUN, RAW, EXE, NAMES
    native = staticmethod(native)
    source_hashes = staticmethod(source_hashes)
    model_path = staticmethod(model_path)
    require_n1x = staticmethod(require_n1x)
    git = staticmethod(git)
    digest = staticmethod(digest)
    save = staticmethod(save)

    def __init__(self, floor):
        self.FLAGS = flags(floor)
