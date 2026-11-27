"""Stage-0 RouteAB with a convex, bounded MGU update."""
import torch
from torch.nn import functional as F

import diff_routing_v2_model as v2

BASE = v2.BASE
MGU = 5
NAMES = {0: v2.NAMES[0], MGU: "RouteAB_v5_EntmaxMGU"}


class EntmaxMGU(v2.Modular):
    def gate_modulation(self, x):
        return self.gate(x).sigmoid()

    def candidate(self, drive):
        return drive / (1. + drive.abs())

    def gated_scan(self, x, projected, update):
        # Stage 0 fits group 0 only. Recruited fast columns center input in C++.
        exposure = F.pad(update.clamp_max(1.), (0, 1), value=1.)
        gain = (self.gate_modulation(x) * exposure).unsqueeze(-1) * self.rate_logit.sigmoid()
        edges = self.connect[:, :self.count]
        origin = (edges // v2.W).expand(x.size(0), -1, -1)
        dest = (edges % v2.W).expand_as(origin)
        weights = self.edge[:, :self.count]
        state = torch.zeros_like(projected[:, 0])
        states = []
        for drive, alpha in zip(projected.unbind(1), gain.unbind(1)):
            preactivation = drive.scatter_add(-1, dest, state.gather(-1, origin) * weights)
            candidate = self.candidate(preactivation)
            state = (state + alpha * (candidate - state)).clamp(-1., 1.)
            states.append(state)
        return torch.stack(states, dim=1)


def make(kind, seed, initialization=None):
    if kind == MGU:
        return v2.make(2, seed, initialization, model_type=EntmaxMGU)
    if kind != 0:
        raise ValueError(f"unknown v5 arm {kind}")
    return v2.make(kind, seed, initialization)


def export(path, model):
    if isinstance(model, EntmaxMGU):
        v2.export(path, model, magic=b"DFROUT05", checkpoint_kind=MGU)
    else:
        v2.export(path, model)
