"""Two width-matched AxiomNet backbones for offline sequence research."""
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.append(str(Path(__file__).resolve().parent.parent / "axiomnet_v1"))
from models import SwiGLU, history

GATED = "AxiomV2-Gated"
DUAL = "AxiomV2-DualState"
CANDIDATES = (GATED, DUAL)
TRACE_NAMES = ("surprise", "alpha", "beta_eff", "damping", "beta_base", "brake")


def matrix_reference(q, k, v, logits, coefficients, memory, reset, trace=False):
    tau, gamma, damping = coefficients.unbind(-1)
    reads, traces = [], []
    for qt, kt, vt, gates, cut in zip(
        q.unbind(1), k.unbind(1), v.unbind(1), logits.unbind(1), reset.unbind(1)
    ):
        memory = memory.masked_fill(cut[:, None, None, None], 0)
        alpha, beta = gates.sigmoid().unbind(-1)
        beta = 2 * beta
        prediction = (memory * kt.unsqueeze(-2)).sum(-1)
        error = vt - alpha[..., None] * prediction
        surprise = error.detach().norm(dim=-1)
        brake = (tau - gamma * surprise.log1p()).sigmoid()
        inverse = (1 + damping * surprise).reciprocal()
        beta_eff = beta * brake
        write = (beta_eff * inverse)[..., None] * error
        memory = alpha[..., None, None] * memory + write.unsqueeze(-1) * kt.unsqueeze(-2)
        reads.append((memory * qt.unsqueeze(-2)).sum(-1))
        if trace:
            traces.append(torch.stack((surprise, alpha, beta_eff, inverse, beta, brake), -1).detach())
    return torch.stack(reads, 1), memory, torch.stack(traces, 1) if trace else None


def vector_reference(update, erase, candidate, weight, state, reset):
    states = []
    for u, r, drive, cut in zip(
        update.unbind(1), erase.unbind(1), candidate.unbind(1), reset.unbind(1)
    ):
        state = state.masked_fill(cut[:, None], 0)
        proposal = (drive + F.linear(r * state, weight)).tanh()
        state = (1 - u) * state + u * proposal
        states.append(state)
    return torch.stack(states, 1)


class AxiomBlock(nn.Module):
    def __init__(self, width, heads, inner=None, dual=False, fused=True):
        super().__init__()
        if width % heads:
            raise ValueError("Head width must be integral")
        self.width, self.heads, self.dim = width, heads, width // heads
        self.dual, self.fused = dual, fused
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.conv = nn.Parameter(torch.zeros(3 * width, 4))
        self.gates = nn.Linear(width, 2 * heads)
        self.surprise = nn.Parameter(torch.tensor([3.0, -3.0, -4.0]).repeat(heads, 1))
        self.out_gate = nn.Linear(width, width, bias=False)
        self.head_norm = nn.RMSNorm(self.dim, eps=1e-5)
        self.out = nn.Linear(width, width, bias=False)
        self.ffnorm = nn.RMSNorm(width, eps=1e-6)
        half_lives = torch.logspace(math.log10(2), math.log10(256), heads)
        with torch.no_grad():
            self.conv[:, -1] = 1
            bias = self.gates.bias.reshape(heads, 2)
            bias[:, 0] = (-math.log(2) / half_lives).exp().logit()
            bias[:, 1] = -1.1
        extra = width * width + 8 * width + self.dim + heads
        if dual:
            size = width // 2
            self.vector_in = nn.Linear(width, 3 * size)
            self.vector_transition = nn.Linear(size, size, bias=False)
            self.vector_out = nn.Linear(size, width, bias=False)
            with torch.no_grad():
                self.vector_in.bias[:size].fill_(-1)
                self.vector_in.bias[size:].zero_()
                if self.vector_transition.weight.device.type != "meta":
                    nn.init.orthogonal_(self.vector_transition.weight, gain=0.5)
            extra += 3 * size * (width + 1) + size * size + width * size
        # Keep the v1 width and head geometry. Pay for each new projection with FFN channels.
        trimmed = (2 * width if inner is None else inner) - round(extra / (3 * width))
        self.ff = SwiGLU(width, trimmed)

    def initial(self, batch, device):
        memory = torch.zeros(batch, self.heads, self.dim, self.dim, device=device)
        past = torch.zeros(batch, 3, 3 * self.width, device=device)
        if self.dual:
            return memory, past, torch.zeros(batch, self.width // 2, device=device)
        return memory, past

    def forward(self, x, state=None, reset=None, trace=False):
        batch, length, _ = x.shape
        state = self.initial(batch, x.device) if state is None else state
        memory, past = state[:2]
        if reset is None:
            reset = x.new_zeros((batch, length), dtype=torch.bool)
        z = self.norm(x)
        projected = self.qkv(z)
        spans, past = history(projected, reset, past.to(projected.dtype))
        mixed = F.silu((spans * self.conv).sum(-1))
        q, k, v = mixed.float().reshape(batch, length, 3, self.heads, self.dim).unbind(2)
        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)
        logits = self.gates(z.tanh()).float().reshape(batch, length, self.heads, 2)
        tau, gamma, damping = self.surprise.float().unbind(-1)
        coefficients = torch.stack((tau, F.softplus(gamma), F.softplus(damping)), -1)
        scan = matrix_reference
        if self.fused and x.is_cuda:
            from delta_v2_cuda import delta
            scan = delta
        read, memory, values = scan(q, k, v, logits, coefficients, memory, reset, trace)
        read = self.head_norm(read).flatten(-2)
        next_state = (memory, past)
        if self.dual:
            u, r, drive = self.vector_in(z).float().chunk(3, dim=-1)
            transition = self.vector_transition.weight.float()
            recurrent = vector_reference
            if self.fused and x.is_cuda:
                from vector_v2_cuda import vector
                recurrent = vector
            with torch.autocast(x.device.type, enabled=False):
                vectors = recurrent(u.sigmoid(), r.sigmoid(), drive, transition, state[2], reset)
            read = read + self.vector_out(vectors)
            next_state += (vectors[:, -1].contiguous(),)
        h = x + self.out(read.to(x.dtype) * F.silu(self.out_gate(z)))
        return h + self.ff(self.ffnorm(h)), next_state, values

    def step(self, x, state=None, reset=None, trace=False):
        result, state, values = self(x[:, None], state, None if reset is None else reset[:, None], trace)
        return result[:, 0], state, None if values is None else values[:, 0]

    def macs(self):
        linear = sum(m.in_features * m.out_features for m in self.modules() if isinstance(m, nn.Linear))
        return linear + 12 * self.width + 3 * self.heads * self.dim ** 2


class Backbone(nn.Module):
    def __init__(self, width, heads, layers, dual=False, inner=None):
        super().__init__()
        self.parts = 3 if dual else 2
        self.blocks = nn.ModuleList(AxiomBlock(width, heads, inner, dual) for _ in range(layers))

    def initial(self, batch, device):
        return tuple(s for block in self.blocks for s in block.initial(batch, device))

    def forward(self, x, state=None, reset=None, trace=False):
        updated, traces = [], []
        for index, block in enumerate(self.blocks):
            begin = index * self.parts
            old = None if state is None else state[begin:begin + self.parts]
            x, fresh, values = block(x, old, reset, trace)
            updated.extend(fresh)
            if trace:
                traces.append(values)
        return x, tuple(updated), torch.stack(traces, 2) if trace else None


class SuiteBackbone(nn.Module):
    """Match the public suite's two-return API and flat row-indexable state."""
    def __init__(self, width, heads, layers, dual):
        super().__init__()
        self.axiom = Backbone(width, heads, layers, dual)

    def forward(self, x, state=None, reset=None, cache=False):
        y, state, _ = self.axiom(x, state, reset)
        return y, state
