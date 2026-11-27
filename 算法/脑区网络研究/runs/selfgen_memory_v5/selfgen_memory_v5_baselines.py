"""Read-only source snapshots of the v2 scan and v4 baselines for this run."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from selfgen_memory_v5_data import CLASSES, FEATURES

def scan(keep, drive, block=16):
    """Stable affine scan. A sleeping slot has (keep, drive) = (1, 0)."""
    length = drive.shape[1]
    padding = (-length) % block
    if padding:
        extra = (drive.shape[0], padding, *drive.shape[2:])
        keep = torch.cat((keep, keep.new_ones(extra)), 1)
        drive = torch.cat((drive, drive.new_zeros(extra)), 1)
    factors = keep.unflatten(1, (-1, block)).cumprod(2)
    local = (drive.unflatten(1, (-1, block)) / factors).cumsum(2) * factors
    carry, power = local[:, :, -1], factors[:, :, -1]
    offset = 1
    while offset < carry.shape[1]:
        later = carry[:, offset:] + power[:, offset:] * carry[:, :-offset]
        carry = torch.cat((carry[:, :offset], later), 1)
        power = torch.cat((power[:, :offset], power[:, offset:] * power[:, :-offset]), 1)
        offset *= 2
    prefix = torch.cat((torch.zeros_like(carry[:, :1]), carry[:, :-1]), 1)
    return (local + factors * prefix.unsqueeze(2)).flatten(1, 2)[:, :length]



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

    def forward(self, sensor, asks, *, details=False):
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

    def forward(self, sensor, asks, *, details=False):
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



class GatedMamba(Mamba):
    width, inner, kernel, rank, states = 35, 77, 4, 8, 16

    def __init__(self):
        super().__init__()
        self.write = nn.Linear(FEATURES, 1)
        nn.init.zeros_(self.write.weight)
        nn.init.constant_(self.write.bias, -1.1)
        self.energy = nn.Parameter(torch.tensor(1.25))

    @classmethod
    def cost(cls):
        return super().cost() + 2 * FEATURES + 1

    def event_gain(self, sensor):
        evidence = self.write(sensor) + self.energy * sensor.square().sum(-1, keepdim=True)
        return (2 * evidence.sigmoid() - 1).clamp_min(0)

    def factors(self, u, write):
        u = F.silu(u)
        dt, b = self.mix(u).split((self.rank, self.states), -1)
        dt = F.softplus(self.delta(dt) - 1.3 + 4.5 * write).clamp(.00005, .22)
        rate = self.rate.clamp(math.log(.01), math.log(4)).exp()
        log_keep = -dt[..., None] * rate
        drive = (-log_keep.expm1() / rate) * self.bn(b).unsqueeze(-2) * u.unsqueeze(-1)
        return u, log_keep.exp(), drive

    def memory(self, sensor):
        u = self.input(self.norm(self.embed(sensor)))
        raw = F.pad(u.transpose(1, 2), (self.kernel - 1, 0))
        u = self.conv(raw).transpose(1, 2)
        _, keep, drive = self.factors(u, self.event_gain(sensor))
        return scan(keep, drive), raw[:, :, -(self.kernel - 1):].transpose(1, 2)

    def forward(self, sensor, asks, *, details=False):
        state, history = self.memory(sensor)
        queries = F.one_hot(asks, FEATURES).to(sensor.dtype)
        x = self.embed(queries)
        normalized = self.norm(x)
        q = self.input(normalized)
        w = self.conv.weight.squeeze(1).transpose(0, 1)
        q = q * w[-1] + (history * w[:-1]).sum(1, keepdim=True) + self.conv.bias
        q, keep, drive = self.factors(q, self.event_gain(queries))
        c = self.cn(self.read(q))
        y = ((keep * state[:, -1, None] + drive) * c.unsqueeze(-2)).sum(-1) + self.skip * q
        logits = self.head(x + self.output(y * F.silu(self.gate(normalized))))
        return (logits, self.event_gain(sensor).squeeze(-1)) if details else logits
