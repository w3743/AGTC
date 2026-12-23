"""Shared parameter-matched research models and reset-aware recurrent paths."""
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

# Keep local suite modules ahead of the upstream model and kernel directory.
sys.path.append(str(Path(__file__).resolve().parent.parent / "axiomnet_v1"))
from models import AxiomBackbone, SwiGLU, history, parameters

FAMILIES = ("AxiomNet", "MambaSSM", "CausalTransformer", "GRU")
VISION = ("AxiomNet", "ViT", "ResNet")
ANCHORS = ("DLinear", "PatchTST")


class MambaBlock(nn.Module):
    """Mamba-1 mixer with a pre-normalized residual SwiGLU sublayer."""

    def __init__(self, width):
        super().__init__()
        inner = 2 * width
        rank = math.ceil(width / 16)
        self.inner, self.rank = inner, rank
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.mix = nn.Linear(width, 2 * inner, bias=False)
        self.conv = nn.Conv1d(inner, inner, 4, groups=inner)
        self.select = nn.Linear(inner, rank + 32, bias=False)
        self.dt = nn.Linear(rank, inner)
        self.a_log = nn.Parameter(torch.arange(1, 17).float().log().repeat(inner, 1))
        self.skip = nn.Parameter(torch.ones(inner))
        self.out = nn.Linear(inner, width, bias=False)
        self.ffnorm = nn.RMSNorm(width, eps=1e-6)
        self.ff = SwiGLU(width, 2 * width)
        with torch.no_grad():
            self.dt.weight.uniform_(-rank ** -0.5, rank ** -0.5)
            dt = torch.empty_like(self.dt.bias).uniform_(math.log(0.001), math.log(0.1)).exp()
            self.dt.bias.copy_(dt + (-torch.expm1(-dt)).log())

    def forward(self, x, state=None, reset=None, cache=False):
        z, gate = self.mix(self.norm(x)).chunk(2, dim=-1)
        batch, length, _ = z.shape
        kernel = self.conv.weight[:, 0]
        if state is None and reset is None and not cache:
            past = None
            conv = self.conv(F.pad(z.transpose(1, 2), (3, 0))).transpose(1, 2)
        else:
            memory, past = state if state is not None else (
                z.new_zeros(batch, self.inner, 16, dtype=torch.float32), z.new_zeros(batch, 3, self.inner)
            )
            if reset is None:
                reset = torch.zeros((batch, length), dtype=torch.bool, device=x.device)
            spans, past = history(z, reset, past)
            conv = (spans * kernel).sum(dim=-1) + self.conv.bias
        z = F.silu(conv)
        raw_dt, b, c = self.select(z).split((self.rank, 16, 16), dim=-1)
        dt, a = F.softplus(self.dt(raw_dt).float()), -self.a_log.float().exp()
        if past is None and x.is_cuda:
            from mamba_scan import scan
            y = scan(z, dt, a, b, c)
        else:
            if past is None:
                memory = z.new_zeros(batch, self.inner, 16, dtype=torch.float32)
                reset = torch.zeros((batch, length), dtype=torch.bool, device=x.device)
            reads = []
            for zx, dx, bx, cx, cut in zip(z.float().unbind(1), dt.unbind(1), b.float().unbind(1),
                                            c.float().unbind(1), reset.unbind(1)):
                memory = memory.masked_fill(cut[:, None, None], 0)
                memory = (dx[..., None] * a).exp() * memory + (dx * zx)[..., None] * bx[:, None]
                reads.append((memory * cx[:, None]).sum(-1))
            y = torch.stack(reads, dim=1)
        h = x + self.out(((y + z * self.skip) * F.silu(gate)).to(x.dtype))
        return h + self.ff(self.ffnorm(h)), (memory, past) if past is not None else None


class CausalBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.dim = heads, width // heads
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.project = nn.Linear(width, width, bias=False)
        self.ffnorm = nn.RMSNorm(width, eps=1e-6)
        self.ff = SwiGLU(width, 2 * width)
        self.register_buffer("inv_freq", 10000 ** (-torch.arange(0, self.dim, 2).float() / self.dim),
                             persistent=False)

    def forward(self, x, state=None, reset=None, cache=False):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm(x)).view(batch, length, 3, self.heads, self.dim).unbind(2)
        index = torch.arange(length, device=x.device)
        streaming = reset is not None or cache or state is not None
        if streaming:
            position = torch.zeros((batch, length), dtype=torch.long, device=x.device)
            if reset is not None:
                position = torch.where(reset, index[None] + 1, position)
            previous = state[4] if state is not None else position[:, 0] * 0
            last_reset = position.cummax(dim=1).values
            positions = torch.where(last_reset > 0, index[None] + 1 - last_reset,
                                    previous[:, None] + index)
            start = state[3] if state is not None else positions[:, 0] * 0
            segments = start[:, None] + ((reset.long().cumsum(1)) if reset is not None else 0)
            segments = segments.expand(batch, length)
        else:
            positions = index[None]
        angles = positions[..., None] * self.inv_freq
        cosine, sine = angles.cos()[:, :, None].to(q.dtype), angles.sin()[:, :, None].to(q.dtype)

        def rotate(tensor):
            even, odd = tensor[..., ::2], tensor[..., 1::2]
            return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), -1).flatten(-2)

        q, k, v = rotate(q).transpose(1, 2), rotate(k).transpose(1, 2), v.transpose(1, 2)
        keep, full_segments = None, None
        if streaming:
            if state is None:
                full_segments = segments
            else:
                k = torch.cat((state[0], k), dim=2)
                v = torch.cat((state[1], v), dim=2)
                full_segments = torch.cat((state[2], segments), dim=1)
            causal = torch.arange(k.shape[2], device=x.device) <= (index + k.shape[2] - length)[:, None]
            keep = ((segments[..., None] == full_segments[:, None]) & causal)[:, None]
        # Keep the actual RoPE dimension and scale while permitting the fused CUDA kernels.
        padding = (-self.dim) % 8 if x.is_cuda else 0
        query, key, value = (tuple(F.pad(tensor, (0, padding)) for tensor in (q, k, v))
                             if padding else (q, k, v))
        y = F.scaled_dot_product_attention(query, key, value, attn_mask=keep, is_causal=not streaming,
                                           scale=self.dim ** -0.5)[..., :self.dim]
        h = x + self.project(y.transpose(1, 2).reshape(batch, length, width))
        updated = (k, v, full_segments, segments[:, -1], positions[:, -1] + 1) if streaming else None
        return h + self.ff(self.ffnorm(h)), updated


class GRUBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.ffnorm = nn.RMSNorm(width, eps=1e-6)
        self.ff = SwiGLU(width, 2 * width)

    def forward(self, x, state=None, reset=None, cache=False):
        z = self.norm(x)
        if reset is None:
            y, state = self.gru(z, state)
        else:
            if state is None:
                state = z.new_zeros(1, x.shape[0], x.shape[-1])
            reads = []
            for token, cut in zip(z.unbind(1), reset.unbind(1)):
                read, state = self.gru(token[:, None], state.masked_fill(cut[None, :, None], 0))
                reads.append(read)
            y = torch.cat(reads, dim=1)
        h = x + y
        return h + self.ff(self.ffnorm(h)), state


class Backbone(nn.Module):
    def __init__(self, family, width, depth, heads):
        super().__init__()
        if family == "AxiomNet":
            self.axiom = AxiomBackbone(width, heads, depth)
        else:
            rope_heads = heads if width % (2 * heads) == 0 else heads // 2
            make = {"MambaSSM": MambaBlock, "CausalTransformer": lambda w: CausalBlock(w, rope_heads),
                    "GRU": GRUBlock}[family]
            self.blocks = nn.ModuleList(make(width) for _ in range(depth))

    def forward(self, x, state=None, reset=None, cache=False):
        if hasattr(self, "axiom"):
            x, next_state, _ = self.axiom(x, state, reset)
            return x, next_state
        fresh = []
        for i, block in enumerate(self.blocks):
            x, next_state = block(x, None if state is None else state[i], reset, cache)
            fresh.append(next_state)
        return x, tuple(fresh)


class SequenceModel(nn.Module):
    def __init__(self, family, width, task):
        super().__init__()
        self.task = task
        self.input = (nn.Embedding(task.inputs, width) if task.tokens else
                      nn.Linear(task.inputs, width))
        self.backbone = Backbone(family, width, task.depth, task.heads)
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.output = nn.Linear(width, task.outputs)

    def forward(self, x, select=None):
        h, _ = self.backbone(self.input(x))
        if select is not None:
            h = h[select]
        return self.output(self.norm(h))


@dataclass(frozen=True)
class Task:
    inputs: int
    outputs: int
    target: int
    depth: int
    heads: int
    length: int
    tokens: bool = False
    horizon: int = 0
    group: str = "sequence"
    continuous: bool = False
