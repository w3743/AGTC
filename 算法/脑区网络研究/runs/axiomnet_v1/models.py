"""Shared offline AxiomNet block and parameter-matched backbone components."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def parameters(model):
    return sum(p.numel() for p in model.parameters())


def history(x, reset, past):
    joined = torch.cat((past, x), dim=1)
    segments = F.pad(reset.long().cumsum(1), (3, 0))
    spans = joined.unfold(1, 4, 1)
    valid = segments.unfold(1, 4, 1) == segments[:, 3:, None]
    tail = joined[:, -3:].masked_fill(~(segments[:, -3:] == segments[:, -1:])[..., None], 0)
    return spans.masked_fill(~valid[:, :, None, :], 0), tail


def delta_reference(q, k, v, logits, coefficients, memory, reset):
    """FP32 recurrence. The surprise value is exact, with its gradient detached."""
    reads, traces = [], []
    for qt, kt, vt, gates, cut in zip(
        q.unbind(1), k.unbind(1), v.unbind(1), logits.unbind(1), reset.unbind(1)
    ):
        memory = memory.masked_fill(cut[:, None, None, None], 0)
        prediction = (memory * kt.unsqueeze(-2)).sum(-1)
        surprise = (vt - prediction).detach().norm(dim=-1)
        alpha, beta = (gates + surprise.log1p()[..., None] * coefficients).sigmoid().unbind(-1)
        retained = alpha[..., None, None] * memory
        error = beta[..., None] * (vt - alpha[..., None] * prediction)
        memory = retained + error.unsqueeze(-1) * kt.unsqueeze(-2)
        reads.append((memory * qt.unsqueeze(-2)).sum(-1))
        traces.append(torch.stack((surprise, alpha, beta), dim=-1).detach())
    return torch.stack(reads, dim=1), memory, torch.stack(traces, dim=1)


class SwiGLU(nn.Module):
    def __init__(self, width, inner):
        super().__init__()
        self.up = nn.Linear(width, 2 * inner, bias=False)
        self.down = nn.Linear(inner, width, bias=False)

    def forward(self, x):
        value, gate = self.up(x).chunk(2, dim=-1)
        return self.down(value * F.silu(gate))


class AxiomBlock(nn.Module):
    """The same recurrent block for tokens, pixels, image patches and sensors."""
    def __init__(self, width, heads, inner=None, conv=True, fused=True):
        super().__init__()
        if width % heads:
            raise ValueError("Each head must have the same integer width")
        self.width, self.heads, self.dim = width, heads, width // heads
        self.fused = fused
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.conv = nn.Parameter(torch.zeros(width, 4)) if conv else None
        if conv:
            with torch.no_grad():
                self.conv[:, -1] = 1
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.gates = nn.Linear(width, 2 * heads)
        self.surprise = nn.Parameter(torch.zeros(heads, 2))
        # Identical alpha/beta equations for each head, spanning learned timescales.
        half_lives = torch.logspace(math.log10(2), math.log10(256), heads)
        with torch.no_grad():
            self.gates.bias.reshape(heads, 2)[:, 0] = (
                (-math.log(2) / half_lives).exp().logit()
            )
            self.gates.bias.reshape(heads, 2)[:, 1].zero_()
        self.out = nn.Linear(width, width, bias=False)
        self.ffnorm = nn.RMSNorm(width, eps=1e-6)
        self.ff = SwiGLU(width, inner or 2 * width)

    def initial(self, batch, device):
        memory = torch.zeros(batch, self.heads, self.dim, self.dim, device=device)
        past = torch.zeros(batch, 3 if self.conv is not None else 0, self.width, device=device)
        return memory, past

    def forward(self, x, state=None, reset=None, trace=False):
        batch, length, _ = x.shape
        memory, past = self.initial(batch, x.device) if state is None else state
        if reset is None:
            reset = torch.zeros(batch, length, dtype=torch.bool, device=x.device)
        z = self.norm(x)
        if self.conv is not None:
            spans, past = history(z, reset, past)
            z = (spans * self.conv).sum(-1)
        q, k, v = self.qkv(z).float().reshape(batch, length, 3, self.heads, self.dim).unbind(2)
        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)
        logits = self.gates(z).float().reshape(batch, length, self.heads, 2)
        if self.fused and x.is_cuda:
            from delta_cuda import delta
        else:
            delta = delta_reference
        read, memory, values = delta(q, k, v, logits, self.surprise, memory, reset)
        h = x + self.out(read.flatten(-2).to(x.dtype))
        y = h + self.ff(self.ffnorm(h))
        return y, (memory, past), values if trace else None

    def step(self, x, state=None, reset=None, trace=False):
        result, state, values = self(x[:, None], state, None if reset is None else reset[:, None], trace)
        return result[:, 0], state, None if values is None else values[:, 0]

    def macs(self):
        return (sum(m.in_features * m.out_features for m in self.modules() if isinstance(m, nn.Linear))
                + (4 * self.width if self.conv is not None else 0)
                + 3 * self.heads * self.dim**2)


class AxiomBackbone(nn.Module):
    def __init__(self, width, heads, layers, inner=None):
        super().__init__()
        self.blocks = nn.ModuleList(AxiomBlock(width, heads, inner=inner) for _ in range(layers))

    def initial(self, batch, device):
        return tuple(s for block in self.blocks for s in block.initial(batch, device))

    def forward(self, x, state=None, reset=None, trace=False):
        updated, traces = [], []
        for index, block in enumerate(self.blocks):
            x, pair, values = block(x, None if state is None else state[2*index:2*index+2], reset, trace)
            updated.extend(pair)
            if trace:
                traces.append(values)
        return x, tuple(updated), torch.stack(traces, dim=2) if trace else None


class AttentionBlock(nn.Module):
    def __init__(self, width, heads, causal, inner=None):
        super().__init__()
        self.width, self.heads, self.causal = width, heads, causal
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, inner or 2 * width),
                                nn.GELU(), nn.Linear(inner or 2 * width, width))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, t, 3, self.heads, d // self.heads).unbind(2)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), is_causal=self.causal)
        x = x + self.project(y.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)
