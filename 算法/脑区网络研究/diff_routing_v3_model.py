"""Candidate-only changes to the v2 gated backbone and its exported readout."""
import torch

import diff_routing_v2_model as v2
from edge_scale_v1_model import Sparse, W, sample_context

BASE = v2.BASE
BOUNDED = 3
NAMES = {0: v2.NAMES[0], BOUNDED: "RouteAB_v3_Bounded"}
DRIVE_LIMIT = .5
FAST_RMS_LIMIT = .20


class Bounded(v2.Modular):
    def gated_scan(self, x, projected, update):
        # Bound the affine drive before adding any edge from the previous state.
        drive = projected / (1. + projected.abs() / DRIVE_LIMIT)
        return super().gated_scan(x, drive, update)

    def forward(self, raw, x, with_features=False, with_route=False, capped=False):
        update, mixture, p = self.activity(sample_context(raw), capped)
        state = self.gated_scan(x, self.proj(x).unflatten(-1, (16, W)), update)
        fast = (mixture.unsqueeze(-1) * state[..., :v2.FAST, :]).sum(-2)
        inv = torch.rsqrt(1. + fast.square().sum(-1, keepdim=True) / (W * FAST_RMS_LIMIT**2))
        # The same bounded feature feeds the fixed head, cosine readout and Diag-RLS.
        z = fast * inv + state[..., v2.FAST, :]
        y = self.head(z)
        if with_features:
            return y, z
        return (y, p) if with_route else y


def make(kind, seed, initialization=None):
    if kind == 0:
        return v2.make(kind, seed, initialization)
    if kind != BOUNDED:
        raise ValueError(f"unknown v3 arm {kind}")
    torch.manual_seed(235900 + seed)
    if initialization is None:
        base = Sparse(seed, dynamic=True)
        initialization = base.routing[:v2.FAST], base.route_bias[:v2.FAST], .3
        torch.manual_seed(235900 + seed)
    return Bounded(seed, 2, initialization)


def export(path, model):
    if isinstance(model, Bounded):
        v2.export(path, model, magic=b"DFROUT03", checkpoint_kind=BOUNDED)
    else:
        v2.export(path, model)
