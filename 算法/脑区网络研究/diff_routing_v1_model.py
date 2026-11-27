"""Stage-0 differentiable routing and exact-ZOH controls."""
import math
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from edge_scale_v1_model import C, E, O, W, X, Sparse, affine_scan, sample_context

NAMES = ("Main_TopK_STE", "RouteA_Entmax_Sparse", "RouteB_IntraSSM_TopK",
         "RouteAB_Entmax_IntraSSM", "Baseline_Dense_MambaSSM")
BASE = "9721646a058f1392b20964edf3542598d722df55"
DENSE_RANK, DENSE_STATE = 24, 50
# Centers 0, 5, 10 are also present in every newly recruited group.
KEYS = (-1, -7, -6, -5, -4, 0, -3, -2, 2, 3, 1, 4, 5, 6, 7)
SPACING, SMOOTH = 2.04, .01
FAST = 15


class Entmax15(torch.autograd.Function):
    @staticmethod
    def forward(scores):
        """Exact sorted threshold solver, with translation stability."""
        x = (scores - scores.amax(dim=-1, keepdim=True)) * .5
        s = x.sort(dim=-1, descending=True).values
        r = torch.arange(1, x.size(-1) + 1, dtype=x.dtype, device=x.device)
        mean = s.cumsum(-1) / r
        discriminant = (1. - (s.square().cumsum(-1) - r * mean.square())) / r
        tau = mean - discriminant.clamp_min(0.).sqrt()
        size = (tau <= s).sum(-1, keepdim=True).clamp_min(1)
        return (x - tau.gather(-1, size - 1)).clamp_min(0.).square()

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(output)

    @staticmethod
    def backward(ctx, grad):
        (p,) = ctx.saved_tensors
        root = p.sqrt()
        weighted = grad * root
        return root * (grad - weighted.sum(-1, keepdim=True) / root.sum(-1, keepdim=True))


entmax15 = Entmax15.apply


def bounded_entmax(scores):
    """Exact two-support specialization after proving a third cannot enter."""
    first, ids = scores.topk(2, dim=-1)
    gap = ((first[..., :1] - first[..., 1:]) * .5).clamp(max=1.)
    root = (2. - gap.square()).sqrt()
    p1 = ((root + gap) * .5).square()
    p2 = ((root - gap) * .5).square()
    return torch.zeros_like(scores).scatter(-1, ids, torch.cat((p1, p2), -1))


def zoh(exponent):
    b = -torch.expm1(exponent)
    return 1. - b, b


class Modular(Sparse):
    def __init__(self, seed, kind):
        super().__init__(seed, dynamic=True)
        self.kind = kind
        self.ent = kind in (1, 3)
        self.selective = kind in (2, 3)
        if self.ent:
            self.route_axis = nn.Parameter(torch.tensor([.42, -.21, .13, .09]))
            self.route_offset = nn.Parameter(torch.tensor(0.))
            self.register_buffer("keys", SPACING * torch.tensor(KEYS, dtype=torch.float32))
        else:
            self.routing = nn.Parameter(self.routing.clone())
            self.route_bias = nn.Parameter(self.route_bias.clone())
        if self.selective:
            init_a = -(self.prior.sigmoid().log())
            self.log_a = nn.Parameter(init_a.log()[:, None].expand(-1, W).clone()
                                      + torch.linspace(-.06, .06, W))
            nn.init.normal_(self.log_a.data[:15], std=.03)
            with torch.no_grad():
                self.log_a[:15].add_(init_a[:15].log().unsqueeze(-1))
            self.mod = nn.Linear(X, 16 * 3)
            with torch.no_grad():
                self.mod.weight.normal_(std=.004)
                self.mod.bias.zero_()
                self.mod.bias[0::3].fill_(math.log(math.expm1(1.)))
                self.mod.bias[-3] = -6.1
                self.mod.weight[-3, 47] = 7.7
            self.tau.requires_grad_(False)
            self.write.requires_grad_(False)

    def activity(self, sample):
        if self.ent:
            location = -.5 * SPACING + 2. * (sample @ self.route_axis + self.route_offset).tanh()
            distance = location.unsqueeze(-1) - self.keys
            scores = -(distance.square() + SMOOTH ** 2).sqrt()
            # The third score is at least SPACING-SMOOTH below the maximum,
            # whereas positive support requires a gap < 2. T=1 throughout.
            p = bounded_entmax(scores)
            return p * (2. - p), p, p
        scores = sample @ self.routing[:FAST].T + self.route_bias[:FAST]
        ids = scores.topk(2, dim=-1).indices
        hard = torch.zeros_like(scores).scatter_(-1, ids, 1.)
        soft = scores.softmax(-1)
        update = hard + (2. * soft - (2. * soft).detach()) if self.training else hard
        return update, .5 * update, soft

    def forward(self, raw, x, with_features=False, with_route=False):
        update, mixture, soft = self.activity(sample_context(raw))
        projected = self.proj(x).unflatten(-1, (16, W))
        edges = self.connect[:, :self.count]
        origin = (edges // W).expand(*raw.shape[:2], -1, -1)
        dest = (edges % W).expand_as(origin)
        drive = projected.scatter_add(-1, dest, projected.gather(-1, origin) * self.edge[:, :self.count])
        writing = x[..., 47:48] > .5
        if self.selective:
            delta, gate_b, gate_c = self.mod(x).unflatten(-1, (16, 3)).unbind(-1)
            exposure = torch.cat((update, torch.ones_like(writing)), -1)
            q = -(F.softplus(delta) * exposure).unsqueeze(-1) * self.log_a.exp()
            a, b = zoh(q)
            inject = torch.cat((2. * gate_b[..., :FAST].sigmoid(),
                                2. * gate_b[..., FAST:].sigmoid() * writing), -1)
            drive = b * inject.unsqueeze(-1) * drive.tanh()
            state = affine_scan(a, drive) * (2. * gate_c.sigmoid()).unsqueeze(-1)
        else:
            fast = update * (1. - self.tau[:FAST].sigmoid().clamp_min(.03))
            slow_tau = .998 + .0019 * self.tau[-1].sigmoid()
            slow_write = self.write[-1].sigmoid()
            slow = torch.where(writing, slow_write, slow_tau)
            a = torch.cat((1. - fast, slow), -1).unsqueeze(-1)
            insert = torch.cat((fast, torch.where(writing, 1. - slow_write, 0.)), -1)
            state = affine_scan(a, insert.unsqueeze(-1) * drive.tanh())
        z = (mixture.unsqueeze(-1) * state[..., :FAST, :]).sum(-2) + state[..., FAST, :]
        y = self.head(z)
        if with_features:
            return y, z
        if with_route:
            return y, soft
        return y


class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(X, DENSE_RANK)
        self.select = nn.Linear(DENSE_RANK, 4 * DENSE_STATE)
        self.mix = nn.Linear(DENSE_STATE, W)
        self.head = nn.Linear(W, O)
        self.log_a = nn.Parameter(torch.linspace(-.9, .6, DENSE_STATE))
        with torch.no_grad():
            self.select.bias[DENSE_STATE:2 * DENSE_STATE] = torch.linspace(-.7, -6.8, DENSE_STATE)

    def forward(self, raw, x, with_features=False, with_route=False):
        u, dt, b, c = self.select(self.stem(x).tanh()).chunk(4, -1)
        a, gain = zoh(-F.softplus(dt) * self.log_a.exp())
        z = self.mix(affine_scan(a, gain * (2. * b.sigmoid()) * u.tanh()) * (2. * c.sigmoid()))
        y = self.head(z)
        if with_features:
            return y, z
        if with_route:
            return y, None
        return y


def make(kind, seed):
    torch.manual_seed(235900 + seed)
    return Modular(seed, kind) if kind < 4 else Dense()


def export(path, model):
    def floats(out, value):
        out.write(value.detach().float().cpu().numpy().astype("<f4", copy=False).tobytes())

    def linear(out, layer):
        floats(out, layer.weight)
        floats(out, layer.bias)

    kind = model.kind if isinstance(model, Modular) else 4
    with Path(path).open("wb") as out:
        out.write(b"DFROUT01" + struct.pack("<I", kind))
        linear(out, model.head)
        if kind == 4:
            for layer in (model.stem, model.select, model.mix):
                linear(out, layer)
            floats(out, model.log_a)
            return
        if model.ent:
            floats(out, model.route_axis)
            floats(out, model.route_offset)
        for col in range(16):
            row = slice(col * W, (col + 1) * W)
            floats(out, model.proj.weight[row])
            floats(out, model.proj.bias[row])
            floats(out, model.routing[col])
            floats(out, model.route_bias[col])
            floats(out, model.tau[col])
            floats(out, model.write[col])
            edge_index = model.connect[col].tolist()
            edge_weight = model.edge[col].detach().tolist()
            for i, index in enumerate(edge_index):
                out.write(struct.pack("<IIf", index // W, index % W,
                                      edge_weight[i] if i < model.count else 0.))
            if model.selective:
                row = slice(3 * col, 3 * (col + 1))
                floats(out, model.mod.weight[row])
                floats(out, model.mod.bias[row])
                floats(out, model.log_a[col])
