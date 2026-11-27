"""Blind sparse columns and two causal matched-prefix baselines."""

import hashlib
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from selfgen_memory_v4_data import CLASSES, FEATURES, STREAMS, seed_for

# The read-only v2 affine scan is shared with the previous experiment.
sys.dont_write_bytecode = True
v2 = Path(__file__).resolve().parent.parent / "selfgen_memory_v2"
if not v2.is_dir():
    v2 = v2.with_name("selfgen_memory_v2_20261127")
source = v2 / "selfgen_memory_v2_core.py"
SCAN_SOURCE_SHA = "154a3e3d190ff9735109031154dadf2b816143fca8d74316045014e739fdd363"
if hashlib.sha256(source.read_bytes()).hexdigest() != SCAN_SOURCE_SHA:
    raise RuntimeError("The v2 scan dependency has changed")
sys.path.insert(0, str(v2))
from selfgen_memory_v2_core import scan

M, K, D = 16, 2, 40
INTERNAL, CROSS = 509, 4
INITIAL_INTERNAL, INITIAL_CROSS = 127, 1
FIXED = 32 + 2 * 32 * M + 2 * 32 + 2 * 32 + 2 + K * (32 * 2 * D + 3 * D)
MACS = 7884
ARMS = ("v4_mi_homeo_k2", "v4_static_k2", "v4_mamba_matched", "v4_transformer_matched")
MAMBA_GATED = "v4_mamba_matched_blind_gate"


def previous(x):
    return F.pad(x[:, :-1], (0, 0, 1, 0))


def affine_history(alpha, drive):
    return scan(1 - alpha, drive, block=4)


def entropy(p):
    return -(p * p.clamp_min(1e-12).log()).sum(-1)


def route_penalty(scores, route, gate):
    primary = (scores / .24).softmax(-1)
    remaining = scores.scatter(-1, route[..., :1], -torch.inf)
    prob = (primary + (remaining / .24).softmax(-1)) * .5
    importance = gate.detach()
    mass = importance.sum().clamp_min(1)
    local = (entropy(prob) * importance).sum() / mass
    marginal = entropy((prob * importance.unsqueeze(-1)).sum((0, 1)) / mass)
    return .55 * (local - marginal)


class Columns(nn.Module):
    def __init__(self, seed, fixed=False, old_only=False):
        super().__init__()
        self.project = nn.Parameter(torch.randn(M, FEATURES, 2 * D) * .11)
        self.offset = nn.Parameter(torch.zeros(M, 2 * D))
        self.internal = nn.Parameter(torch.randn(M, D, D) * .085)
        self.cross = nn.Parameter(torch.randn(M, M) * .08)
        self.decoder = nn.Parameter(torch.randn(STREAMS, M, D, CLASSES) * .07)
        self.route_x = nn.Parameter(torch.randn(FEATURES, M) * .16)
        self.route_e = nn.Parameter(torch.randn(FEATURES, M) * .035)
        self.route_bias = nn.Parameter(torch.zeros(M))
        self.predict_gain = nn.Parameter(torch.full((FEATURES,), .60))
        self.predict_bias = nn.Parameter(torch.zeros(FEATURES))
        self.write_x = nn.Parameter(torch.zeros(FEATURES))
        self.write_e = nn.Parameter(torch.zeros(FEATURES))
        self.write_energy = nn.Parameter(torch.tensor([1.25, .07]))
        self.write_bias = nn.Parameter(torch.tensor(-1.12))
        self.register_buffer("usage", torch.full((M,), K / (12 if old_only else M)))
        self.register_buffer("eligible", torch.arange(M) < (12 if old_only else M))
        self.register_buffer("reserve", torch.arange(M) >= 12)
        self.register_buffer("novelty_threshold", torch.tensor(float("inf")))
        self.register_buffer("lesion", torch.zeros(M, dtype=torch.bool))
        self.homeo = 0.
        self.register_buffer("legal_cross", ~torch.eye(M, dtype=torch.bool))
        if old_only:
            self.legal_cross[:12, 12:] = False
        rng = torch.Generator().manual_seed(seed_for("topology", seed))
        order = torch.rand(M, D * D, generator=rng).argsort(-1)
        base = torch.zeros((M, D * D), dtype=torch.bool)
        if fixed:
            # Every row receives degree 12 or 13; which rows get 13 is randomized.
            order = torch.rand(M, D, D, generator=rng).argsort(-1)
            static = torch.zeros((M, D, D), dtype=torch.bool).scatter_(-1, order[..., :12], True)
            rows = torch.rand(M, D, generator=rng).argsort(-1)[..., : INTERNAL - 12 * D]
            base = static.flatten(1)
            base.scatter_(1, rows * D + order[..., 12].gather(1, rows), True)
        else:
            base.scatter_(1, order[..., :INITIAL_INTERNAL], True)
        self.register_buffer("mask_internal", base.reshape(M, D, D))
        order = torch.rand(M, M, generator=rng).masked_fill(~self.legal_cross, 2).argsort(-1)
        cap = CROSS if fixed else INITIAL_CROSS
        self.register_buffer("mask_cross", torch.zeros_like(self.legal_cross).scatter_(
            1, order[:, :cap], True))
        with torch.no_grad():
            self.internal.masked_fill_(~self.mask_internal, 0.)
            self.cross.masked_fill_(~self.mask_cross, 0.)
            if old_only:
                self.decoder[:6, 12:] = 0.

    def macs(self):
        return FIXED + self.mask_internal.sum((1, 2)) + D * self.mask_cross.sum(1)

    def realized_macs(self, route):
        return self.macs()[route].sum(-1) - FIXED

    def scores_and_gate(self, x):
        error = x - (previous(x) * self.predict_gain + self.predict_bias)
        observed = x @ self.route_x
        scores = observed + error @ self.route_e + self.route_bias
        energy = torch.stack((x.square().sum(-1), error.square().sum(-1)), -1)
        gate = 2 * (x @ self.write_x + error @ self.write_e
                    + energy @ self.write_energy + self.write_bias).sigmoid() - 1
        return scores, gate.clamp_min(0), error, observed

    def memory(self, x, probe=False):
        scores, gate, error, observed = self.scores_and_gate(x)
        scores = scores.masked_fill(~self.eligible, -torch.inf)
        if self.protected:
            novelty = observed[..., 12:].abs().amax(-1) > self.novelty_threshold
            scores = scores.masked_fill(novelty.unsqueeze(-1) != self.reserve, -torch.inf)
        if self.training and self.homeo:
            scores = scores - self.homeo * self.usage
        route = scores.topk(K).indices
        if self.training and self.homeo:
            with torch.no_grad():
                counts = torch.zeros_like(self.usage).scatter_add_(
                    0, route.flatten(), gate.unsqueeze(-1).expand_as(route).flatten())
                self.usage.lerp_(counts / gate.sum().clamp_min(1), .05)
        selected = scores.softmax(-1).gather(-1, route)
        route_weight = 1 + K * (selected - selected.detach())
        value, logit = (torch.einsum("btf,btkfd->btkd", x, self.project[route])
                        + self.offset[route]).chunk(2, -1)
        alpha = .995 * (2.5 * logit + 1.4).sigmoid() * gate.unsqueeze(-1).unsqueeze(-1)
        alpha = alpha * (~self.lesion[route]).unsqueeze(-1)
        loc = route.unsqueeze(-1).expand(*route.shape, D)
        blank = x.new_zeros((*x.shape[:2], M, D))
        a = blank.scatter(2, loc, alpha)
        local = affine_history(a, blank.scatter(2, loc, alpha * value.tanh()))
        prior = F.pad(local[:, :-1], (0, 0, 0, 0, 1, 0))
        internal = self.internal * self.mask_internal
        cross = self.cross * self.mask_cross
        if probe:
            internal = internal + (self.internal - self.internal.detach()) * ~self.mask_internal
            cross = cross + (self.cross - self.cross.detach()) * ~self.mask_cross
        own = prior.gather(2, loc)
        residual = (internal[route] @ own.unsqueeze(-1)).squeeze(-1) + cross[route] @ prior
        candidate = (value + .45 * residual).tanh() * route_weight.unsqueeze(-1)
        state = affine_history(a, blank.scatter(2, loc, alpha * candidate))
        return state, local, route, scores, gate, error

    def forward(self, x, asks, *, probe=False, details=False):
        state, _, route, scores, gate, error = self.memory(x, probe)
        logits = torch.einsum("bmd,bqmdc->bqc", state[:, -1], self.decoder[asks]) / math.sqrt(M)
        if details:
            return logits, route, gate, scores, error
        return logits

    @torch.no_grad()
    def grow(self, stage, opt, available):
        """Apply one pure-growth stage to selected destination columns."""
        added = {}
        layers = (("internal", INTERNAL, INITIAL_INTERNAL, None),
                  ("cross", CROSS, INITIAL_CROSS, self.legal_cross))
        for name, final, first, legal in layers:
            weight = getattr(self, name)
            shape = weight.shape
            mask = getattr(self, "mask_" + name).view(M, -1)
            free = ~mask
            if legal is not None:
                free &= legal
            goal = first + (final - first) * stage // 8
            increase = goal - int(mask[available][0].sum())
            if not (mask[available].sum(-1) == goal - increase).all():
                raise RuntimeError("Growth budget is inconsistent across columns")
            if increase < 0 or int(free[available].sum(-1).min()) < increase:
                raise RuntimeError("Illegal growth budget")
            targets = weight.grad.view(M, -1).abs().masked_fill(~free, -torch.inf).topk(
                increase, dim=-1).indices[available]
            rows = torch.where(available)[0][:, None]
            mask[rows, targets] = True
            weight.view(M, -1)[rows, targets] = 0.
            for key in ("exp_avg", "exp_avg_sq"):
                opt.state[weight][key].view(M, -1)[rows, targets] = 0.
            added[name] = int(rows.numel() * increase)
            if shape != getattr(self, "mask_" + name).shape:
                raise RuntimeError("Topology shape changed")
        return added

    protected = False


class Mamba(nn.Module):
    """One selective SSM with causal depthwise convolution and ZOH."""
    width, inner, kernel, rank, states = 32, 70, 4, 8, 23

    def __init__(self):
        super().__init__()
        w, i, k, r, s = self.width, self.inner, self.kernel, self.rank, self.states
        self.embed = nn.Linear(FEATURES, w)
        self.norm = nn.RMSNorm(w, eps=1e-5)
        self.input = nn.Linear(w, i, bias=False)
        self.gate = nn.Linear(w, i, bias=False)
        self.conv = nn.Conv1d(i, i, k, groups=i)
        with torch.no_grad():
            self.conv.weight.mul_(.04)
            self.conv.weight[..., -1] = 1
            self.conv.bias.zero_()
        self.mix = nn.Linear(i, r + s, bias=False)
        self.read = nn.Linear(i, s, bias=False)
        self.delta = nn.Linear(r, i)
        nn.init.constant_(self.delta.bias, -4.2)
        self.bn, self.cn = nn.RMSNorm(s, eps=1e-5), nn.RMSNorm(s, eps=1e-5)
        self.rate = nn.Parameter(torch.linspace(math.log(.02), math.log(3), s).repeat(i, 1))
        self.skip = nn.Parameter(torch.ones(i))
        self.output = nn.Linear(i, w, bias=False)
        self.head = nn.Sequential(nn.RMSNorm(w, eps=1e-5), nn.Linear(w, CLASSES))

    @classmethod
    def cost(cls):
        return FEATURES * cls.width + cls.inner * (cls.width + cls.kernel
                                                    + 2 * cls.rank + 2 * cls.states)

    def factors(self, u):
        u = F.silu(u)
        dt, b = self.mix(u).split((self.rank, self.states), -1)
        dt = F.softplus(self.delta(dt)).clamp(.00005, .22)
        rate = self.rate.clamp(math.log(.01), math.log(4)).exp()
        log_keep = -dt[..., None] * rate
        drive = (-log_keep.expm1() / rate) * self.bn(b).unsqueeze(-2) * u.unsqueeze(-1)
        return u, log_keep.exp(), drive

    def memory(self, sensor):
        u = self.input(self.norm(self.embed(sensor)))
        raw = F.pad(u.transpose(1, 2), (self.kernel - 1, 0))
        _, keep, drive = self.factors(self.conv(raw).transpose(1, 2))
        return scan(keep, drive), raw[:, :, -(self.kernel - 1):].transpose(1, 2)

    def forward(self, sensor, asks):
        state, history = self.memory(sensor)
        x = self.embed(F.one_hot(asks, FEATURES).to(sensor.dtype))
        normalized = self.norm(x)
        q = self.input(normalized)
        w = self.conv.weight.squeeze(1).transpose(0, 1)
        q = q * w[-1] + (history * w[:-1]).sum(1, keepdim=True) + self.conv.bias
        q, keep, drive = self.factors(q)
        c = self.cn(self.read(q))
        y = ((keep * state[:, -1, None] + drive) * c.unsqueeze(-2)).sum(-1) + self.skip * q
        return self.head(x + self.output(y * F.silu(self.gate(normalized))))


class Transformer(nn.Module):
    """One pre-norm causal Transformer, full prefix KV and independent queries."""
    width, ff, heads = 54, 162, 2

    def __init__(self):
        super().__init__()
        w, f = self.width, self.ff
        self.embed = nn.Linear(FEATURES, w)
        self.norm = nn.RMSNorm(w, eps=1e-5)
        self.kv = nn.Linear(w, 2 * w, bias=False)
        self.query = nn.Linear(w, w, bias=False)
        self.ao = nn.Linear(w, w, bias=False)
        self.norm2 = nn.RMSNorm(w, eps=1e-5)
        self.up = nn.Linear(w, 2 * f, bias=False)
        self.down = nn.Linear(f, w, bias=False)
        self.head = nn.Linear(w, CLASSES)
        self.recency = nn.Parameter(torch.tensor([-9., -5.]))

    @classmethod
    def cost(cls):
        return FEATURES * cls.width + 2 * cls.width**2 + 2 * 3 * cls.width

    def split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, sensor, asks):
        k, v = [self.split(t) for t in self.kv(self.norm(self.embed(sensor))).chunk(2, -1)]
        x = self.embed(F.one_hot(asks, FEATURES).to(sensor.dtype))
        normalized = self.norm(x)
        q = self.split(self.query(normalized))
        qk, qv = [self.split(t) for t in self.kv(normalized).chunk(2, -1)]
        scale = q.shape[-1] ** -.5
        ages = torch.arange(sensor.shape[1], 0, -1, device=sensor.device)
        score = (q @ k.transpose(-1, -2)) * scale
        score = score - ages * self.recency.exp()[None, :, None, None]
        own = (q * qk).sum(-1, keepdim=True) * scale
        prob = torch.cat((score, own), -1).softmax(-1)
        attn = (prob[..., :-1] @ v + prob[..., -1:] * qv).transpose(1, 2).flatten(-2)
        x = x + self.ao(attn)
        gate, up = self.up(self.norm2(x)).chunk(2, -1)
        return self.head(x + self.down(F.silu(gate) * up))


def build(arm, seed, old_only=False):
    torch.manual_seed(seed_for("model_weights", seed))
    if arm in ARMS[:2]:
        return Columns(seed, fixed=arm == ARMS[1], old_only=old_only)
    if arm == ARMS[2]:
        return Mamba()
    if arm == MAMBA_GATED:
        from selfgen_memory_v4_mamba_gate import GatedMamba
        return GatedMamba()
    if arm == ARMS[3]:
        return Transformer()
    raise ValueError(arm)
