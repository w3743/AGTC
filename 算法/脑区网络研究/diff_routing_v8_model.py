"""Stage-0 RouteAB with the v8 floor in the differentiable recurrence."""
from functools import partial

import diff_routing_v2_model as v2
from diff_routing_v5_model import BASE, MGU, export
from diff_routing_v7_model import FlooredMGU

FLOOR = 55
ACTIVATIONS = ("tanh", "softsign")
NAMES = {0: v2.NAMES[0], MGU: "RouteAB_v8_Retrained"}


class TanhMGU(FlooredMGU):
    def candidate(self, drive):
        return drive.tanh()


def make(kind, seed, initialization=None, *, activation):
    if kind == MGU:
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown candidate activation {activation}")
        model_type = TanhMGU if activation == "tanh" else FlooredMGU
        return v2.make(2, seed, initialization, model_type=partial(model_type, floor=FLOOR))
    if kind == 0:
        return v2.make(kind, seed, initialization)
    raise ValueError(f"unknown v8 arm {kind}")
