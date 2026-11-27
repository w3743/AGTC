"""Offline training for the three paired full-logit routing arms."""
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from diff_routing_v1_model import Entmax15
from edge_scale_v1_model import C, O, W, X, Sparse, affine_scan, sample_context

NAMES = ("Main_TopK_STE", "RouteA_Full15D_Entmax", "RouteAB_Full15D_Entmax_GatedLin")
BASE = "9721646a058f1392b20964edf3542598d722df55"
FAST = 15
entmax15 = Entmax15.apply


def route_initialization(raw):
    """Fit local affine cells on nominal training frames only."""
    samples = sample_context(raw[::4]).flatten(0, 1).cpu().numpy()
    scale = samples.std(0).clip(.025)
    normalized = samples / scale
    rng = np.random.default_rng(83191)
    centers = normalized[rng.choice(len(normalized), 8, replace=False)]
    for _ in range(36):
        distance = np.square(normalized[:, None] - centers).sum(-1)
        labels = distance.argmin(-1)
        centers = np.stack([normalized[labels == j].mean(0) for j in range(8)])
    center = np.square(centers - normalized.mean(0)).sum(-1).argmin()
    centers[[0, center]] = centers[[center, 0]]
    # Place the first initialized pair in the two templates used on recruitment.
    bank = np.array([0, 1, 2, 3, 4, 0, 5, 6, 1, 2, 7, 3, 4, 5, 6])
    weight = 2 * centers[bank] / scale
    bias = -np.square(centers[bank]).sum(-1)
    singleton_gap = normalized @ (2 * centers[7]) + bias[10]
    singleton_gap -= (normalized @ (2 * centers[:7].T) - np.square(centers[:7]).sum(-1)).max(-1)
    bias[10] -= np.quantile(singleton_gap, .996)
    scores = samples @ weight.T + bias
    top3 = np.sort(scores, axis=-1)[:, -3:]
    critical = .5 * np.linalg.norm(top3[:, 1:] - top3[:, :1], axis=-1)
    temperature = float(np.quantile(critical, .006))
    bias[[5, 8, 9, 11, 12, 13, 14]] -= .20 * temperature
    return torch.from_numpy(weight), torch.from_numpy(bias), temperature


def runtime_weights(p):
    """Apply the inference cap after exact Entmax."""
    ids = p.argsort(dim=-1, descending=True, stable=True)[..., :2]
    top = p.gather(-1, ids)
    clipped = torch.zeros_like(p).scatter(-1, ids, top / top.sum(-1, keepdim=True))
    return torch.where((p.count_nonzero(-1) > 2).unsqueeze(-1), clipped, p)


class Modular(Sparse):
    def __init__(self, seed, kind, initialization):
        super().__init__(seed, dynamic=True)
        self.kind = kind
        self.routing = nn.Parameter(self.routing.clone())
        self.route_bias = nn.Parameter(self.route_bias.clone())
        self.register_buffer("temperature", torch.ones((), dtype=torch.float64))
        if self.kind:
            weight, bias, temperature = initialization
            self.routing = nn.Parameter(torch.cat((weight.double(), self.routing[-1:].double())))
            self.route_bias = nn.Parameter(torch.cat((bias.double(), self.route_bias[-1:].double())))
            self.temperature.fill_(temperature)
        if self.kind == 2:
            self.gate = nn.Linear(X, 16)
            initial_rate = 1. - self.prior[:FAST].sigmoid()
            initial_rate = torch.cat(((initial_rate * 1.4).clamp_max(.97), torch.tensor([.58])))
            self.rate_logit = nn.Parameter(initial_rate.logit()[:, None].expand(-1, W).clone())
            with torch.no_grad():
                self.gate.weight.normal_(std=.004)
                self.gate.bias.fill_(.92)
                self.gate.bias[-1] = -7.
                self.gate.weight[-1, 47] = 8.
            self.tau.requires_grad_(False)
            self.write.requires_grad_(False)

    def activity(self, sample, capped=False):
        scores = sample.to(self.routing.dtype) @ self.routing[:FAST].T + self.route_bias[:FAST]
        if self.kind:
            p = entmax15(scores / self.temperature).to(sample.dtype)
            weights = runtime_weights(p) if capped else p
            # Quartic complement keeps a well-weighted column responsive on reentry.
            exposure = weights * (2. - weights) * (1. + (1. - weights).square())
            return exposure, weights, p
        ids = scores.topk(2, dim=-1).indices
        hard = torch.zeros_like(scores).scatter_(-1, ids, 1.)
        soft = scores.softmax(-1)
        update = hard + (2. * soft - (2. * soft).detach()) if self.training else hard
        return update, .5 * update, soft

    @torch.no_grad()
    def bound_recurrence(self):
        if self.kind != 2:
            return
        target = self.connect % W
        norm = self.edge.new_zeros((16, W)).scatter_add_(1, target, self.edge.abs())
        self.edge.mul_((.8 / norm.clamp_min(.8)).gather(1, target))

    def gated_scan(self, x, projected, update):
        exposure = F.pad(update, (0, 1), value=1.)
        gain = (self.gate(x).sigmoid() * exposure).unsqueeze(-1) * self.rate_logit.sigmoid()
        origin, dest = torch.div(self.connect[:, :self.count], W, rounding_mode="floor"), self.connect[:, :self.count] % W
        origin = origin.expand(x.size(0), -1, -1)
        dest = dest.expand_as(origin)
        edge = self.edge[:, :self.count]
        state = torch.zeros_like(projected[:, 0])
        states = []
        for drive, alpha in zip(projected.unbind(1), gain.unbind(1)):
            recurrence = drive.scatter_add(-1, dest, state.gather(-1, origin) * edge)
            state = (1. - alpha) * state + alpha * recurrence
            states.append(state)
        return torch.stack(states, dim=1)

    def forward(self, raw, x, with_features=False, with_route=False, capped=False):
        update, mixture, p = self.activity(sample_context(raw), capped)
        projected = self.proj(x).unflatten(-1, (16, W))
        if self.kind == 2:
            state = self.gated_scan(x, projected, update)
        else:
            edges = self.connect[:, :self.count]
            origin = (edges // W).expand(*raw.shape[:2], -1, -1)
            dest = (edges % W).expand_as(origin)
            drive = projected.scatter_add(-1, dest, projected.gather(-1, origin) * self.edge[:, :self.count])
            writing = x[..., 47:48] > .5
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
        return (y, p) if with_route else y


def make(kind, seed, initialization=None, *, model_type=Modular):
    torch.manual_seed(235900 + seed)
    if kind and initialization is None:
        base = Sparse(seed, dynamic=True)
        initialization = (base.routing[:FAST], base.route_bias[:FAST], .3)
        torch.manual_seed(235900 + seed)
    return model_type(seed, kind, initialization)


def export(path, model, *, magic=b"DFROUT02", checkpoint_kind=None):
    def array(out, value, dtype="<f4"):
        out.write(value.detach().cpu().numpy().astype(dtype, copy=False).tobytes())

    with Path(path).open("wb") as out:
        out.write(magic + struct.pack("<I", model.kind if checkpoint_kind is None else checkpoint_kind))
        array(out, model.head.weight)
        array(out, model.head.bias)
        array(out, model.temperature, "<f8")
        for col in range(16):
            row = slice(col * W, (col + 1) * W)
            array(out, model.proj.weight[row])
            array(out, model.proj.bias[row])
            array(out, model.routing[col], "<f8")
            array(out, model.route_bias[col], "<f8")
            array(out, model.tau[col])
            array(out, model.write[col])
            for i, index in enumerate(model.connect[col].tolist()):
                weight = model.edge[col, i].item() if i < model.count else 0.
                out.write(struct.pack("<IIf", index // W, index % W, weight))
            if model.kind == 2:
                array(out, model.gate.weight[col])
                array(out, model.gate.bias[col])
                array(out, model.rate_logit[col].sigmoid())
