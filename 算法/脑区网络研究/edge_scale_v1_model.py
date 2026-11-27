"""Stage-0 PyTorch models. The C++ binary layout is explicit and little endian."""
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

X, W, C, O, E = 48, 56, 8, 10, 32
R, S, A, H, WINDOW = 24, 64, 8, 24, 128
NAMES = (
    "EdgeSelfGen-Scale", "EdgeSelfGen-NoPredCode", "StaticSparse-Fixed16",
    "Blind-Gated MambaSSM", "CausalTransformer",
)


def affine_scan(a, b):
    """Causal composition of affine state updates on 8-tick tiles."""
    batch, length = b.shape[:2]
    a = a.reshape(batch, length // 8, 8, *a.shape[2:])
    b = b.reshape(batch, length // 8, 8, *b.shape[2:])
    aa = a.cumprod(2)
    bb = (b / aa.clamp_min(1e-20)).cumsum(2) * aa
    suffix_a, suffix_b = aa[:, :, -1], bb[:, :, -1]
    jump = 1
    while jump < aa.shape[1]:
        suffix_b = torch.cat(
            [suffix_b[:, :jump], suffix_b[:, jump:] + suffix_a[:, jump:] * suffix_b[:, :-jump]], 1
        )
        suffix_a = torch.cat([suffix_a[:, :jump], suffix_a[:, jump:] * suffix_a[:, :-jump]], 1)
        jump *= 2
    before = F.pad(suffix_b[:, :-1], (0, 0) * (suffix_b.ndim - 2) + (1, 0))
    return (bb + aa * before.unsqueeze(2)).flatten(1, 2)


def sample_context(raw):
    components = []
    for start, end in ((0, 6), (6, 12), (12, 15), (15, 18)):
        x = raw[..., start:end]
        valid = (x != 0) & (x.abs() <= 3)
        components.append(torch.where(valid, x, 0.).sum(-1) / valid.sum(-1).clamp_min(1))
    return torch.stack(components, -1)


class Sparse(nn.Module):
    def __init__(self, seed, dynamic):
        super().__init__()
        self.dynamic = dynamic
        self.proj = nn.Linear(X, 16 * W)
        self.head = nn.Linear(W, O)
        rng = np.random.default_rng(681201 + seed)
        self.rng = rng
        self.register_buffer("routing", torch.from_numpy(rng.normal(0., .7, (16, 4)).astype("f4")))
        self.register_buffer("route_bias", torch.from_numpy(rng.normal(0., .02, 16).astype("f4")))
        self.register_buffer("connect", torch.from_numpy(np.stack([rng.choice(W * W, E, replace=False) for _ in range(16)])))
        self.prior = torch.tensor(np.r_[rng.uniform(.27, .74, 15), .72], dtype=torch.float32).logit()
        self.tau = nn.Parameter(self.prior.clone())
        self.write = nn.Parameter(torch.full((16,), .40))
        self.edge = nn.Parameter(torch.empty(16, E).normal_(std=.035))
        self.count = 8 if dynamic else E
        self.growth = []
        self.original = self.connect.clone()

    def forward(self, raw, x, with_features=False):
        b, t, _ = x.shape
        affinity = sample_context(raw) @ self.routing[:15].T + self.route_bias[:15]
        ids = affinity.topk(2, dim=-1).indices
        mask = torch.zeros_like(affinity).scatter_(-1, ids, 1.)
        slow_flag = x[..., 47:48] > .5
        projected = self.proj(x).reshape(b, t, 16, W)
        edges = self.connect[:, :self.count]
        origin = (edges // W).expand(b, t, -1, -1)
        dest = (edges % W).expand_as(origin)
        drive = projected.scatter_add(-1, dest, projected.gather(-1, origin) * self.edge[:, :self.count])
        fast_tau = self.tau[:15].sigmoid().clamp_min(.03)
        slow_tau = .998 + .0019 * self.tau[15].sigmoid()
        slow_write = self.write[15].sigmoid()
        a_fast = 1. - mask * (1. - fast_tau)
        a_slow = torch.where(slow_flag, slow_write, slow_tau)
        a = torch.cat((a_fast, a_slow), -1).unsqueeze(-1)
        b_slow = torch.where(slow_flag, 1. - slow_write, 0.)
        write = torch.cat((1. - a_fast, b_slow), -1).unsqueeze(-1)
        state = affine_scan(a, write * drive.tanh())
        fast = state[:, :, :15].gather(2, ids.unsqueeze(-1).expand(-1, -1, -1, W))
        feature = .5 * (fast[:, :, 0] + fast[:, :, 1]) + state[:, :, 15]
        result = self.head(feature)
        return (result, feature) if with_features else result

    @torch.no_grad()
    def grow(self, count):
        if count <= self.count or count > E or not self.dynamic:
            raise ValueError("invalid developmental growth")
        w = self.proj.weight.detach().float().cpu().numpy().reshape(16, W, X)
        response = np.linalg.norm(w, axis=-1)
        for col in range(16):
            score = (response[col, :, None] * response[col, None, :]).ravel()
            score += self.rng.random(score.shape) * .004
            score[self.connect[col, :self.count].cpu().numpy()] = -np.inf
            ids = np.argsort(score)[-(count - self.count):]
            self.connect[col, self.count:count] = torch.as_tensor(ids, device=self.connect.device)
        self.edge[:, self.count:count].zero_()
        self.growth.append((self.count, count))
        self.count = count


class Mamba(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem, self.drive = nn.Linear(X, R), nn.Linear(R, S)
        self.time, self.gate = nn.Linear(R, S), nn.Linear(R, S)
        self.mix, self.head = nn.Linear(S, W), nn.Linear(W, O)
        self.decay = nn.Parameter(torch.linspace(-.9, .9, S))
        with torch.no_grad():
            self.time.bias.copy_(torch.linspace(-1.2, -4.8, S))

    def forward(self, raw, x, with_features=False):
        u = self.stem(x).tanh()
        d = self.time(u).sigmoid()
        a = 1 - (1 - self.decay.sigmoid()) * d
        z = affine_scan(a, d * self.drive(u).tanh()) * self.gate(u).sigmoid()
        feature = self.mix(z)
        result = self.head(feature)
        return (result, feature) if with_features else result


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(X, W)
        self.query, self.key, self.value = (nn.Linear(W, A) for _ in range(3))
        self.mix, self.up, self.down = nn.Linear(A, W), nn.Linear(W, H), nn.Linear(H, W)
        self.head = nn.Linear(W, O)

    def forward(self, raw, x, with_features=False):
        b, t, _ = x.shape
        z = self.stem(x)

        def heads(linear):
            return linear(z).reshape(b, t, 2, A // 2).transpose(1, 2).contiguous()

        a = F.scaled_dot_product_attention(heads(self.query), heads(self.key), heads(self.value), is_causal=True)
        z = z + self.mix(a.transpose(1, 2).reshape(b, t, A))
        feature = z + self.down(self.up(z).tanh())
        result = self.head(feature)
        return (result, feature) if with_features else result


def make(kind, seed):
    torch.manual_seed(235900 + seed)
    if kind < 3:
        return Sparse(seed, kind < 2)
    return Mamba() if kind == 3 else Transformer()


def export(path, model, kind):
    def floats(x):
        return x.detach().float().cpu().numpy().astype("<f4", copy=False).tobytes()

    def linear(out, layer):
        out.write(floats(layer.weight))
        out.write(floats(layer.bias))

    with Path(path).open("wb") as out:
        out.write(b"EDSCL001" + struct.pack("<I", kind))
        linear(out, model.head)
        if kind < 3:
            for col in range(16):
                inds = slice(col * W, (col + 1) * W)
                for x in (model.proj.weight[inds], model.proj.bias[inds], model.routing[col],
                          model.route_bias[col], model.tau[col], model.write[col]):
                    out.write(floats(x))
                for i, index in enumerate(model.connect[col].cpu().tolist()):
                    weight = model.edge[col, i].item() if i < model.count else 0.
                    out.write(struct.pack("<IIf", index // W, index % W, weight))
        elif kind == 3:
            for name in ("stem", "drive", "time", "gate", "mix"):
                linear(out, getattr(model, name))
            out.write(floats(model.decay))
        else:
            for name in ("stem", "query", "key", "value", "mix", "up", "down"):
                linear(out, getattr(model, name))
