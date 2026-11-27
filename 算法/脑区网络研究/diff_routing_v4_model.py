"""Stage-0 RouteAB with a gentle drive bound and full readout features."""
import diff_routing_v2_model as v2

BASE = v2.BASE
CENTERED = 4
NAMES = {0: v2.NAMES[0], CENTERED: "RouteAB_v4_Centered"}
DRIVE_LIMIT = 2.


class Centered(v2.Modular):
    def gated_scan(self, x, projected, update):
        # Stage 0 trains group 0. Recruited groups center their fast inputs at runtime.
        drive = projected / (1. + projected.abs() / DRIVE_LIMIT)
        return super().gated_scan(x, drive, update)


def make(kind, seed, initialization=None):
    if kind == CENTERED:
        return v2.make(2, seed, initialization, model_type=Centered)
    if kind != 0:
        raise ValueError(f"unknown v4 arm {kind}")
    return v2.make(kind, seed, initialization)


def export(path, model):
    if isinstance(model, Centered):
        v2.export(path, model, magic=b"DFROUT04", checkpoint_kind=CENTERED)
    else:
        v2.export(path, model)
