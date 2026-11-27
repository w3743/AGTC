"""Stable matched Mamba control with a learned input-only observation gate."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from selfgen_memory_v4_data import FEATURES
from selfgen_memory_v4_models import Mamba, scan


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

    def forward(self, sensor, asks):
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
        return self.head(x + self.output(y * F.silu(self.gate(normalized))))
