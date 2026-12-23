"""Signed associative memory and full-width nonlinear recurrent dynamics."""
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

V1 = Path(__file__).resolve().parent.parent / "axiomnet_v1"
sys.path.append(str(V1))
from models import SwiGLU, history

CLEAN = "AxiomV3-CleanGate"
UNIFIED = "AxiomV3-Unified"
CANDIDATES = (CLEAN, UNIFIED)
TRACE_NAMES = ("surprise", "alpha", "beta", "beta_raw", "max_beta")


def delta_reference(q, k, v, logits, coefficients, max_beta, memory, reset, trace=False):
    """The v1 pre-retention innovation, with the gate statistic detached."""
    reads, traces = [], []
    for qt, kt, vt, gates, cut in zip(
        q.unbind(1), k.unbind(1), v.unbind(1), logits.unbind(1), reset.unbind(1)
    ):
        memory = memory.masked_fill(cut[:, None, None, None], 0)
        prediction = (memory * kt.unsqueeze(-2)).sum(-1)
        surprise = (vt - prediction).detach().norm(dim=-1)
        alpha, beta_raw = (gates + surprise.log1p()[..., None] * coefficients).sigmoid().unbind(-1)
        beta = max_beta * beta_raw
        update = beta[..., None] * (vt - alpha[..., None] * prediction)
        memory = alpha[..., None, None] * memory + update.unsqueeze(-1) * kt.unsqueeze(-2)
        reads.append((memory * qt.unsqueeze(-2)).sum(-1))
        if trace:
            traces.append(torch.stack((surprise, alpha, beta, beta_raw, max_beta.expand_as(beta)), -1).detach())
    return torch.stack(reads, 1), memory, torch.stack(traces, 1) if trace else None


def gru_reset_aware(gru, x, state, reset):
    """Run fused GRU spans, or mask each row before a reset-capable step."""
    hidden = state.unsqueeze(0)
    if reset is None:
        y, hidden = gru(x, hidden)
    else:
        reads = []
        for token, cut in zip(x.split(1, dim=1), reset.unbind(1)):
            y, hidden = gru(token, hidden.masked_fill(cut[None, :, None], 0))
            reads.append(y)
        y = torch.cat(reads, dim=1)
    return y, hidden.squeeze(0)


class AxiomBlockV3(nn.Module):
    def __init__(self, width, heads, inner, unified=False, fused=True):
        super().__init__()
        if width % heads:
            raise ValueError("Head width must be integral")
        self.width, self.heads, self.dim = width, heads, width // heads
        self.unified, self.fused = unified, fused
        if unified:
            self.norm1 = nn.RMSNorm(width, eps=1e-6)
            self.gru = nn.GRU(width, width, batch_first=True)
            self.mem_scale = nn.Parameter(torch.full((width,), 0.25))
        self.norm2 = nn.RMSNorm(width, eps=1e-6)
        self.conv = nn.Parameter(torch.zeros(width, 4))
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.gates = nn.Linear(width, 2 * heads)
        self.surprise = nn.Parameter(torch.zeros(heads, 2))
        self.max_beta_logit = nn.Parameter(torch.full((heads,), -3.0))
        self.out = nn.Linear(width, width, bias=False)
        self.out_gate = nn.Linear(width, width, bias=False)
        self.norm3 = nn.RMSNorm(width, eps=1e-6)
        self.ff = SwiGLU(width, inner)

        half_lives = torch.logspace(math.log10(2), math.log10(256), heads)
        with torch.no_grad():
            self.conv[:, -1] = 1
            bias = self.gates.bias.reshape(heads, 2)
            bias[:, 0] = (-math.log(2) / half_lives).exp().logit()
            bias[:, 1] = 0

    def initial(self, batch, device):
        state = (torch.zeros(batch, self.heads, self.dim, self.dim, device=device),
                 torch.zeros(batch, 3, self.width, device=device))
        if self.unified:
            state += (torch.zeros(batch, self.width, device=device),)
        return state

    def forward(self, x, state=None, reset=None, trace=False):
        batch, length, _ = x.shape
        state = self.initial(batch, x.device) if state is None else state
        memory, past = state[:2]
        if self.unified:
            # Keep the GRU state and cuDNN interface FP32 under outer BF16 autocast.
            with torch.autocast(x.device.type, enabled=False):
                dynamics, hidden = gru_reset_aware(self.gru, self.norm1(x.float()), state[2], reset)
            x = x + dynamics
        if reset is None:
            reset = x.new_zeros((batch, length), dtype=torch.bool)
        z = self.norm2(x)
        spans, past = history(z, reset, past.to(z.dtype))
        z = (spans * self.conv).sum(-1)
        q, k, v = self.qkv(z).float().reshape(batch, length, 3, self.heads, self.dim).unbind(2)
        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)
        logits = self.gates(z).float().reshape(batch, length, self.heads, 2)
        scan = delta_reference
        if self.fused and x.is_cuda:
            from delta_v3_cuda import delta_v3
            scan = delta_v3
        read, memory, values = scan(q, k, v, logits, self.surprise.float(),
                                    1 + self.max_beta_logit.float().sigmoid(), memory, reset, trace)
        read_safe = read * (1 + read.square().mean(-1, keepdim=True)).rsqrt()
        increment = self.out(read_safe.flatten(-2).to(x.dtype) * F.silu(self.out_gate(z)))
        state = (memory, past)
        if self.unified:
            increment = self.mem_scale * increment
            state += (hidden,)
        x = x + increment
        return x + self.ff(self.norm3(x)), state, values

    def step(self, x, state=None, reset=None, trace=False):
        y, next_state, values = self(x[:, None], state, None if reset is None else reset[:, None], trace)
        return y[:, 0], next_state, None if values is None else values[:, 0]

    def macs(self):
        linear = sum(m.in_features * m.out_features for m in self.modules() if isinstance(m, nn.Linear))
        gru = 6 * self.width ** 2 if self.unified else 0
        return linear + gru + 4 * self.width + 3 * self.heads * self.dim ** 2


class Backbone(nn.Module):
    """Stack homogeneous blocks with flat, batch-first carry for PPO lane indexing."""
    def __init__(self, width, heads, layers, inner, family):
        super().__init__()
        unified = family == UNIFIED
        self.parts = 3 if unified else 2
        self.blocks = nn.ModuleList(AxiomBlockV3(width, heads, inner, unified) for _ in range(layers))

    def initial(self, batch, device):
        return tuple(value for block in self.blocks for value in block.initial(batch, device))

    def forward(self, x, state=None, reset=None, trace=False):
        updated, traces = [], []
        for i, block in enumerate(self.blocks):
            old = None if state is None else state[i * self.parts:(i + 1) * self.parts]
            x, fresh, values = block(x, old, reset, trace)
            updated.extend(fresh)
            if trace:
                traces.append(values)
        return x, tuple(updated), torch.stack(traces, 2) if trace else None
