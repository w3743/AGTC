"""Offline PyTorch models and the C++ binary export contract."""

import math
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

X, W, M, K = 40, 48, 16, 3
INPUT_BASIS = X + 2
INTRA, INTER = 192, 48
SSM, RANK = 64, 21
EMBED, ATT, HIDDEN, WINDOW = 40, 4, 24, 520
HEADS, OUT, TICKS, RECORD = 35, 19, 576, 47
NAMES = ("EdgeSelfGen", "StaticSparse", "Blind-Gated MambaSSM", "CausalTransformer")
HOMEOSTASIS = 3.2
NORM_EPS = .035 ** 2


def sensor_basis(x):
    """Append the same causal odometry and traction estimates to every frame."""
    confidence = ((x[..., 30:32] - .43) * 2.8).clamp(0., 1.)
    weights = .028 * confidence
    retain = 1. - weights.sum(-1, keepdim=True)
    drift = x[..., 32:33] / (.32 * 32)
    correction = (weights * x[..., 28:30]).sum(-1, keepdim=True)
    fused = scan(retain, retain * drift + correction)
    current = x[..., 36:37]
    traction = scan(torch.full_like(current, .925), .225 * current)
    return torch.cat((x, fused.clamp(-1.6, 1.6), traction), -1)


def scan(a, b, strong_write=False):
    """Inclusive causal scan of h <- a*h + b."""
    tile = 16
    batch, length = b.shape[:2]
    pad = (-length) % tile
    if pad:
        a = torch.cat((a, torch.ones_like(a[:, :1]).expand(-1, pad, *a.shape[2:])), 1)
        b = torch.cat((b, torch.zeros_like(b[:, :1]).expand(-1, pad, *b.shape[2:])), 1)
    a = a.reshape(batch, -1, tile, *a.shape[2:])
    b = b.reshape(batch, -1, tile, *b.shape[2:])
    if strong_write:
        # A confident overwrite can drive retention to zero. Compose affine pairs
        # directly to keep both the forward and backward pass well defined.
        aa, bb = a, b
        for jump in (1, 2, 4, 8):
            bb = torch.cat((bb[:, :, :jump], bb[:, :, jump:] + aa[:, :, jump:] * bb[:, :, :-jump]), 2)
            aa = torch.cat((aa[:, :, :jump], aa[:, :, jump:] * aa[:, :, :-jump]), 2)
    else:
        aa = a.cumprod(dim=2)
        bb = (b / aa.clamp_min(1e-35)).cumsum(dim=2) * aa
    tail_a, tail_b = aa[:, :, -1], bb[:, :, -1]
    jump = 1
    while jump < aa.shape[1]:
        tail_b = torch.cat((tail_b[:, :jump], tail_b[:, jump:] + tail_a[:, jump:] * tail_b[:, :-jump]), 1)
        tail_a = torch.cat((tail_a[:, :jump], tail_a[:, jump:] * tail_a[:, :-jump]), 1)
        jump *= 2
    start = torch.cat((torch.zeros_like(tail_b[:, :1]), tail_b[:, :-1]), 1)
    return (bb + aa * start.unsqueeze(2)).flatten(1, 2)[:, :length]


class Sparse(nn.Module):
    def __init__(self, dynamic, seed):
        super().__init__()
        self.dynamic = dynamic
        self.route = nn.Linear(INPUT_BASIS, M)
        self.project = nn.Linear(INPUT_BASIS, M * W)
        self.gate = nn.Linear(INPUT_BASIS, M)
        logits = torch.linspace(math.log(.08 / .92), math.log(.96 / .04), M)
        prior = logits[torch.randperm(M)]
        self.alpha = nn.Parameter(prior.clone())
        self.register_buffer("prior", prior)
        self.head = nn.Linear(W, HEADS)
        self.register_buffer("usage", torch.full((M,), K / M))
        self.register_buffer("inside", torch.zeros(M, INTRA, dtype=torch.long))
        self.register_buffer("between", torch.zeros(M, INTER, dtype=torch.long))
        self.inside_w = nn.Parameter(torch.zeros(M, INTRA))
        self.between_w = nn.Parameter(torch.zeros(M, INTER))
        self.rng = np.random.default_rng(seed + 707)
        self.in_count = INTRA // 4 if dynamic else INTRA
        self.out_count = INTER // 4 if dynamic else INTER
        with torch.no_grad():
            self.route.weight.mul_(.25)
            self.route.bias.zero_()
            self.project.bias.zero_()
            self.gate.bias.uniform_(-5.6, -4.5)
            self.gate.weight.mul_(1.8)
            for col in range(M):
                self.inside[col, :self.in_count] = torch.from_numpy(
                    self.rng.choice(W * W, self.in_count, replace=False))
                ids = self.rng.choice((M - 1) * W * W, self.out_count, replace=False)
                ids += (ids // (W * W) >= col) * W * W
                self.between[col, :self.out_count] = torch.from_numpy(ids)
            self.inside_w[:, :self.in_count].normal_(0, .028)
            self.between_w[:, :self.out_count].normal_(0, .028)
        self.initial_inside = self.inside[:, :self.in_count].numpy().copy()
        self.initial_between = self.between[:, :self.out_count].numpy().copy()
        self.initial_tau = self.alpha.detach().sigmoid().numpy().copy()

    @torch.no_grad()
    def grow(self, inside_count, between_count):
        if not self.dynamic or inside_count < self.in_count or between_count < self.out_count:
            raise ValueError("growth must be monotonic on EdgeSelfGen")
        response = self.project.weight.detach().square().mean(1).sqrt().view(M, W).cpu().numpy()
        use = self.usage.cpu().numpy()
        for col in range(M):
            a = response[col]
            inside_score = (a[:, None] * a[None, :]).ravel()
            outside_score = (response[:, :, None] * a[None, None, :] * (1. + use[:, None, None])).ravel()
            outside_score[col * W * W:(col + 1) * W * W] = -np.inf
            for state, score, previous, new in (
                (self.inside, inside_score, self.in_count, inside_count),
                (self.between, outside_score, self.out_count, between_count),
            ):
                score = score + self.rng.random(score.shape) * .002
                score[state[col, :previous].cpu().numpy()] = -np.inf
                ids = np.argsort(score)[-(new - previous):] if new > previous else []
                if new > previous:
                    state[col, previous:new] = torch.as_tensor(ids, device=state.device, dtype=torch.long)
        self.in_count, self.out_count = inside_count, between_count

    def topology(self):
        return dict(initial_inside=self.initial_inside, initial_between=self.initial_between,
                    inside=self.inside[:, :self.in_count].cpu().numpy(),
                    between=self.between[:, :self.out_count].cpu().numpy(),
                    tau=self.alpha.detach().sigmoid().cpu().numpy(), initial_tau=self.initial_tau,
                    usage=self.usage.cpu().numpy())

    def forward(self, x, states=False):
        x = sensor_basis(x)
        score = self.route(x) - HOMEOSTASIS * (self.usage - K / M)
        prob = score.softmax(-1)
        tick = torch.arange(x.shape[1], device=x.device)
        phase = tick % M
        second_required = (tick // M % 2 == 0)[None, :, None]
        first = F.one_hot(phase, M)[None, :, :].bool()
        second = F.one_hot((phase + 7) % M, M)[None, :, :].bool() & second_required
        service = first | second
        ids = score.masked_fill(service, -torch.inf).topk(K - 1, dim=-1, sorted=True).indices
        take = torch.cat((torch.ones_like(second_required), ~second_required), -1).expand(*score.shape[:2], -1)
        mask = service.expand_as(score).clone().scatter_(-1, ids, take).to(score.dtype)
        route = mask + (prob - prob.detach()) * K if self.training else mask
        if self.training:
            with torch.no_grad():
                self.usage.lerp_(mask.mean((0, 1)), .035)
        p = prob.clamp_min(1e-8)
        q = p.mean((0, 1))
        mi = -(p * p.log()).sum(-1).mean() + (q * q.log()).sum()
        retention = self.alpha.sigmoid()
        smooth = ((p[:, 1:] - p[:, :-1]).square() * retention).mean()
        regularization = (.024 * mi + .3 * smooth + .10 * (M * q - 1).square().mean()
                          + .028 * (self.alpha - self.prior).square().mean())

        b, t = x.shape[:2]
        v = self.project(x).reshape(b, t, M, W)
        edges = self.inside[:, :self.in_count]
        dims = (b, t, -1, -1)
        g0 = v.gather(-1, (edges // W).expand(*dims)) * self.inside_w[:, :self.in_count]
        drive = v.scatter_add(-1, (edges % W).expand(*dims), g0)
        edges = self.between[:, :self.out_count]
        origin = (edges // W).flatten()
        flat = (v * route.unsqueeze(-1)).flatten(2)
        g1 = flat.index_select(-1, origin).reshape(b, t, M, self.out_count) * self.between_w[:, :self.out_count]
        drive = drive.scatter_add(-1, (edges % W).expand(*dims), g1)
        decay = 1. - retention
        floor = .96 * decay.square()
        write = self.gate(x.abs()).sigmoid()
        keep = (1. - floor) * (1. - write)
        g = (1. - keep) * route
        a = ((1. - route) + route * keep).unsqueeze(-1)
        update = g.unsqueeze(-1) * drive.tanh()
        regularization = regularization + .12 * (update.abs().mean((0, 1, 3)) * retention).mean()
        state = scan(a, update, strong_write=True)
        regularization = regularization + .12 * (state.mean((0, 1)).square().mean(-1) * retention).mean()
        normed = state * (state.square().mean(-1, keepdim=True) + NORM_EPS).rsqrt()
        z = .25 * normed.sum(2)
        return (self.head(z), regularization, state) if states else (self.head(z), regularization)


class Mamba(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(INPUT_BASIS, RANK)
        self.input = nn.Linear(RANK, SSM)
        self.time = nn.Linear(RANK, SSM)
        self.gate = nn.Linear(RANK, SSM)
        self.mix = nn.Linear(SSM, W)
        self.alpha = nn.Parameter(torch.empty(SSM).uniform_(-.45, .45))
        self.head = nn.Linear(W, HEADS)
        nn.init.uniform_(self.time.bias, -5.6, -4.5)
        nn.init.zeros_(self.input.bias)

    def forward(self, x):
        u = self.stem(sensor_basis(x)).tanh()
        g = self.time(u).sigmoid()
        a = 1 - (1 - self.alpha.sigmoid()) * g
        z = scan(a, g * self.input(u).tanh()) * self.gate(u).sigmoid()
        return self.head(self.mix(z)), 0.


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(INPUT_BASIS, EMBED)
        self.query = nn.Linear(EMBED, ATT)
        self.key = nn.Linear(EMBED, ATT)
        self.value = nn.Linear(EMBED, ATT)
        self.mix = nn.Linear(ATT, EMBED)
        self.up = nn.Linear(EMBED, HIDDEN)
        self.down = nn.Linear(HIDDEN, EMBED)
        self.head = nn.Linear(EMBED, HEADS)
        self.age = nn.Parameter(torch.zeros(2))
        self.address = nn.Parameter(torch.empty(2, ATT).normal_(std=.5))

    def forward(self, x, query):
        b, t, _ = x.shape
        v = self.stem(sensor_basis(x))

        def heads(z):
            return z.reshape(b, t, 2, ATT // 2).transpose(1, 2)

        i = torch.arange(t, device=x.device)
        lag = i[:, None] - i[None, :]
        mask = -(self.age[:, None, None] / WINDOW) * lag.to(dtype=x.dtype)
        mask = mask.masked_fill((lag < 0) | (lag >= WINDOW), -torch.inf)
        q = heads(self.query(v) + self.address[query])
        context = F.scaled_dot_product_attention(q, heads(self.key(v)), heads(self.value(v)), attn_mask=mask)
        w = v + self.mix(context.transpose(1, 2).reshape(b, t, ATT))
        return self.head(w + self.down(self.up(w).tanh())), 0.


def make(kind, seed):
    torch.manual_seed(seed + 2026)
    if kind < 2:
        return Sparse(kind == 0, seed)
    return Mamba() if kind == 2 else Transformer()


def selected(all_outputs, queries):
    index = queries.unsqueeze(-1) * 16 + torch.arange(16, device=queries.device)
    return torch.cat((all_outputs[..., :32].gather(-1, index), all_outputs[..., 32:]), -1)


def export(path, model, kind):
    def floats(value):
        return np.asarray(value.detach().cpu() if isinstance(value, torch.Tensor) else value, dtype="<f4").tobytes()

    def integer(n):
        return struct.pack("<I", n)

    def linear(w, b):
        out.write(floats(w))
        out.write(floats(b))

    with Path(path).open("wb") as out:
        out.write(b"EONSG007" + integer(kind))
        if kind == 3:
            linear(F.pad(model.head.weight, (0, W - EMBED)), model.head.bias)
        else:
            linear(model.head.weight, model.head.bias)
        if kind < 2:
            route = model.route
            linear(F.pad(route.weight, (0, 0, 0, 8)),
                   F.pad(route.bias - HOMEOSTASIS * (model.usage - K / M), (0, 8)))
            for i in range(M):
                linear(model.project.weight[i * W:(i + 1) * W], model.project.bias[i * W:(i + 1) * W])
                out.write(floats(model.gate.weight[i]))
                out.write(floats([model.gate.bias[i].item(), model.alpha[i].item()]))
                for n, index in enumerate(model.inside[i].cpu().tolist()):
                    out.write(integer(index // W) + integer(index % W))
                    out.write(floats(model.inside_w[i, n] if n < model.in_count else 0.))
                for n, index in enumerate(model.between[i].cpu().tolist()):
                    out.write(integer(index // (W * W)) + integer(index // W % W) + integer(index % W))
                    out.write(floats(model.between_w[i, n] if n < model.out_count else 0.))
        elif kind == 2:
            for name in ("stem", "input", "time", "gate", "mix"):
                layer = getattr(model, name)
                linear(layer.weight, layer.bias)
            out.write(floats(model.alpha))
        else:
            for name in ("stem", "query", "key", "value", "mix", "up", "down"):
                layer = getattr(model, name)
                linear(layer.weight, layer.bias)
            out.write(floats(model.age))
            out.write(floats(model.address))
