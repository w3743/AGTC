"""Stage-0 graph for the v7 update, using the v5 checkpoint layout."""
from functools import partial

import torch

import diff_routing_v2_model as v2
import diff_routing_v5_model as v5


class FlooredMGU(v5.EntmaxMGU):
    def __init__(self, seed, kind, initialization, *, floor):
        super().__init__(seed, kind, initialization)
        self.floor = floor / 100.

    def gate_modulation(self, x):
        gates = super().gate_modulation(x)
        fast = self.floor + (1. - self.floor) * gates[..., :v2.FAST]
        return torch.cat((fast, gates[..., v2.FAST:]), dim=-1)


def make(kind, seed, initialization=None, *, floor):
    if kind == v5.MGU:
        return v2.make(2, seed, initialization, model_type=partial(FlooredMGU, floor=floor))
    return v5.make(kind, seed, initialization)
