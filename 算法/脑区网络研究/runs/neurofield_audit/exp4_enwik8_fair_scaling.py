"""Experiment 4: Fair enwik8 2.5M scaling curves with 3-LR sweep, 6 models (incl. GDN-NegEig+SWA and NeuroField spin_assoc),
3 seeds x 3,000 steps, and Step / FLOPs / Wall-Clock aligned comparisons.

Strictly read-only with respect to all protected directories.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import math
from pathlib import Path
from statistics import mean, stdev
import sys
import time
import types
from typing import Any
import zipfile

if sys.platform == "win32" and "fcntl" not in sys.modules:
    sys.modules["fcntl"] = types.ModuleType("fcntl")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .common import RESEARCH, atomic_write_json, protected_snapshot, setup_gpu
from runs.neurofield_v7.backbone import NeuroFieldV7Backbone  # noqa: E402
from runs.neurofield_v7.cel_core import safe_l2_norm  # noqa: E402
from runs.neurofield_v7.frontier_v740_bench import attention_backend, autocast, choose_inner, lr_factor, param_count, set_lr  # noqa: E402
from runs.neurofield_v7.realworld_bench import Config, SeqClassifierLM, StreamAdapter  # noqa: E402
from runs.neurofield_v7.scale_v760_bench import (  # noqa: E402
    BATCH,
    CORPUS as DEFAULT_CORPUS,
    EVAL_CONTEXTS,
    PREFIX,
    RAW_SHA1,
    SPLITS,
    TRAIN_CONTEXT,
    VOCAB,
    WARMUP,
    train_batch,
)
from runs.neurofield_v7.triton_cel import (  # noqa: E402
    pytorch_assoc_evidence_scan,
    pytorch_rotor_frame_scan,
    triton_assoc_evidence_scan,
    triton_assoc_post_gate,
    triton_assoc_prep_w0,
    triton_rmsnorm_causal_conv4,
    triton_rotor_frame_scan,
    triton_rotor_prep,
    triton_rotor_readout,
    triton_swiglu_act,
)
from runs.neurofield_v8.enwik8_50m_baselines import (  # noqa: E402
    FastShortConv,
    PrefillYaRNAdapter,
    _TritonGDNFn,
)
from ortho_bench.sota_baselines_v2 import Mamba2 as RefMamba2Block, SwiGLU, initial_decay_rates, inverse_softplus, rms  # noqa: E402

OUT = Path(__file__).with_name("exp4_enwik8_fair_scaling_results.json")
TARGET_PARAMS = 2_500_000
WIDTH = 256
LAYERS = 4
HEADS = 16  # head_dim = 16; Mamba2 uses 8 heads
SWA_WINDOW = 128
TRAIN_CTX = 512
EVAL_CTXS = (512, 1024, 2048, 4096)
SEEDS = (0, 1, 2)
LR_GRID = (5e-4, 1.5e-3, 3.0e-3)
SWEEP_STEPS = 1000
FULL_STEPS = 3000
EVAL_EVERY = 500
VALID_PREFIX = 1_048_576  # 1 MiB fixed validation prefix for fast 500-step curves

FAMILIES = ("YaRN-RoPE", "Mamba2", "GDN-NegEig", "GDN-NegEig+SWA", "NeuroField v7.60", "NeuroField spin_assoc")


class FixedFastMamba2Block(nn.Module):
    """Exact chunkwise SSD Mamba2 matching ortho_bench.sota_baselines_v2.Mamba2 (including read_norm(read * silu(gate)))."""

    def __init__(self, config: Config, chunk_size: int = 32) -> None:
        super().__init__()
        width, _, inner, heads = config
        self.inner, self.heads, self.size, self.order = inner, heads, inner // heads, 16
        assert inner % heads == 0
        self.chunk_size = chunk_size
        self.norm = rms(width)
        self.conv_channels = inner + 2 * self.order
        self.input = nn.Linear(width, inner + self.conv_channels + heads, bias=False)
        self.conv = FastShortConv(self.conv_channels)
        a_rates = torch.arange(heads, 0, -1, dtype=torch.float32)
        dt = initial_decay_rates(heads, 0.995) / a_rates
        self.dt_bias = nn.Parameter(inverse_softplus(dt))
        self.a_log = nn.Parameter(a_rates.log())
        with torch.no_grad():
            self.input.weight[-heads:].mul_(0.1)
        self.skip = nn.Parameter(torch.ones(heads))
        self.read_norm = rms(inner)
        self.output = nn.Linear(inner, width, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.bool)), persistent=False)

    def state_bytes(self) -> int:
        return (self.heads * self.size * self.order + 3 * self.conv_channels) * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        C = self.chunk_size
        pad = (C - T % C) % C

        gate, projected, dt_raw = self.input(self.norm(x)).split((self.inner, self.conv_channels, self.heads), dim=-1)
        projected = self.conv(projected)
        signal, b, c = projected.split((self.inner, self.order, self.order), dim=-1)
        signal_h = signal.unflatten(-1, (self.heads, self.size))

        if pad:
            signal_p = F.pad(signal_h, (0, 0, 0, 0, 0, pad))
            b_p = F.pad(b, (0, 0, 0, pad))
            c_p = F.pad(c, (0, 0, 0, pad))
            dt_p = F.pad(dt_raw, (0, 0, 0, pad))
        else:
            signal_p, b_p, c_p, dt_p = signal_h, b, c, dt_raw

        N = (T + pad) // C
        sig_c = signal_p.view(B, N, C, self.heads, self.size)
        b_c = b_p.view(B, N, C, self.order)
        c_c = c_p.view(B, N, C, self.order)
        dt_c = F.softplus(dt_p.float().view(B, N, C, self.heads) + self.dt_bias.float())

        with torch.autocast(x.device.type, enabled=False):
            g = -dt_c * self.a_log.float().exp()
            L = torch.cumsum(g, dim=2)
            L_diff = L.permute(0, 1, 3, 2).unsqueeze(-1) - L.permute(0, 1, 3, 2).unsqueeze(-2)
            dec_intra = L_diff.masked_fill(~self.tril, -1e9).exp() * self.tril

        cb = torch.matmul(c_c, b_c.transpose(-1, -2)).unsqueeze(2)
        K = dec_intra * cb.float()
        U = dt_c.unsqueeze(-1) * sig_c.float()
        Y_intra = torch.matmul(K.to(sig_c.dtype), U.permute(0, 1, 3, 2, 4).to(sig_c.dtype)).permute(0, 1, 3, 2, 4)

        with torch.autocast(x.device.type, enabled=False):
            scale_b = (L[:, :, -1:, :] - L).exp().unsqueeze(-1)
            U_scaled = (U * scale_b).to(b_c.dtype)
            M_intra = torch.matmul(U_scaled.permute(0, 1, 3, 4, 2), b_c.unsqueeze(2)).float()
            state_decay = L[:, :, -1].exp()
            mem = torch.zeros((B, self.heads, self.size, self.order), dtype=torch.float32, device=x.device)
            prev_mems = []
            for n in range(N):
                prev_mems.append(mem)
                mem = mem * state_decay[:, n, :, None, None] + M_intra[:, n]
            M_prev = torch.stack(prev_mems, dim=1)
            scale_q = L.exp().unsqueeze(-1)

        Y_inter = torch.matmul(c_c.unsqueeze(2), M_prev.to(c_c.dtype).transpose(-1, -2)).permute(0, 1, 3, 2, 4)
        Y_inter = Y_inter.float() * scale_q

        read = (Y_intra.float() + Y_inter).reshape(B, T + pad, self.heads, self.size)[:, :T]
        read = read + signal_h.float() * self.skip.float()[None, None, :, None]
        out = self.read_norm(read.to(x.dtype).flatten(-2) * F.silu(gate))
        return x + self.output(out)


class FastMamba2AdapterC32(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.width = config.width
        self.blocks = nn.ModuleList(FixedFastMamba2Block(config, chunk_size=32) for _ in range(config.depth))

    def state_bytes(self) -> int:
        return sum(b.state_bytes() for b in self.blocks)

    def forward(self, x: torch.Tensor):
        for b in self.blocks:
            x = b(x)
        return x, ()


# ------------------------------------------------------------------------------
# GDN-NegEig (beta in (0,2)) & Sliding-Window Attention (W=256)
# ------------------------------------------------------------------------------


class FastGDNNegEigBlock(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        width, _, inner, heads = config
        self.heads, self.size = heads, width // heads
        assert self.size == 16
        self.norm = rms(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.conv = FastShortConv(3 * width)
        self.gates = nn.Linear(width, 2 * heads, bias=True)
        alpha_rates = torch.arange(heads, 0, -1, dtype=torch.float32)
        self.alpha_log = nn.Parameter(alpha_rates.log())
        self.gate = nn.Linear(width, width)
        alpha_steps = initial_decay_rates(heads, 0.996) / alpha_rates
        with torch.no_grad():
            self.gates.weight[:heads].mul_(0.1)
            self.gates.bias[:heads].copy_(inverse_softplus(alpha_steps))
            self.gate.bias.fill_(1.0)
        self.read_norm = rms(self.size)
        self.output = nn.Linear(width, width, bias=False)
        self.ff_norm, self.ff = rms(width), SwiGLU(width, inner)

    def state_bytes(self) -> int:
        return (self.heads * self.size * self.size + 3 * self.conv.history_shape[0]) * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        h = self.norm(x)
        qkv = self.conv(self.qkv(h))
        q, k, v = qkv.unflatten(-1, (3, self.heads, self.size)).unbind(2)
        with torch.autocast(x.device.type, enabled=False):
            q_f = F.normalize(q.float(), dim=-1, eps=1e-6)
            k_f = F.normalize(k.float(), dim=-1, eps=1e-6)
            a_raw, b_raw = self.gates(h).float().chunk(2, dim=-1)
            alpha = (-self.alpha_log.float().exp() * F.softplus(a_raw)).exp()
            beta = 2.0 * b_raw.sigmoid()
            m_init = torch.zeros((B, self.heads, self.size, self.size), dtype=torch.float32, device=x.device)
            read, _ = _TritonGDNFn.apply(k_f, q_f, v.float(), alpha, beta, m_init)
        read_n = self.read_norm(read.to(x.dtype)).flatten(-2)
        x = x + self.output(read_n * F.silu(self.gate(h)))
        return x + self.ff(self.ff_norm(x))


class FastGDNNegEigAdapter(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.width = config.width
        self.blocks = nn.ModuleList(FastGDNNegEigBlock(config) for _ in range(config.depth))

    def state_bytes(self) -> int:
        return sum(b.state_bytes() for b in self.blocks)

    def forward(self, x: torch.Tensor):
        for b in self.blocks:
            x = b(x)
        return x, ()


class SWABlock(nn.Module):
    """Causal Sliding-Window Attention (0 <= i - j < window) with RoPE + SwiGLU."""

    def __init__(self, config: Config, window: int = SWA_WINDOW, max_ctx: int = EVAL_CTXS[-1]) -> None:
        super().__init__()
        width, _, inner, heads = config
        self.width, self.heads, self.size, self.window = width, heads, width // heads, window
        self.norm = rms(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm, self.k_norm = rms(self.size), rms(self.size)
        self.output = nn.Linear(width, width, bias=False)
        self.ff_norm, self.ff = rms(width), SwiGLU(width, inner)
        inv_freq = 10_000.0 ** (-torch.arange(0, self.size, 2, dtype=torch.float32) / self.size)
        ang = torch.arange(max_ctx, dtype=torch.float32)[:, None] * inv_freq
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)

    @staticmethod
    def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def forward(self, x: torch.Tensor, reference: bool = False) -> torch.Tensor:
        B, T, W = x.shape
        q, k, v = self.qkv(self.norm(x)).view(B, T, 3, self.heads, self.size).unbind(2)
        cos, sin = self.cos[:T], self.sin[:T]
        q = self.rotate(self.q_norm(q).transpose(1, 2), cos, sin).to(v.dtype)
        k = self.rotate(self.k_norm(k).transpose(1, 2), cos, sin).to(v.dtype)
        v = v.transpose(1, 2)
        idx = torch.arange(T, device=x.device)
        diff = idx[:, None] - idx[None, :]
        mask = (diff >= 0) & (diff < self.window)
        if reference:
            scale = 1.0 / math.sqrt(self.size)
            scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
            scores = scores.masked_fill(~mask, -1e9)
            attn = torch.softmax(scores, dim=-1)
            y = torch.matmul(attn, v.float()).to(v.dtype)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.output(y.transpose(1, 2).reshape(B, T, W))
        return x + self.ff(self.ff_norm(x))


class GDNPlusSWAAdapter(nn.Module):
    """Every 4th layer (indices 3, 7 in 8 layers) is Sliding-Window Attention (W=256); others are GDN-NegEig."""

    def __init__(self, config: Config, swa_period: int = 4, window: int = SWA_WINDOW) -> None:
        super().__init__()
        self.width = config.width
        self.swa_period = swa_period
        self.window = window
        self.blocks = nn.ModuleList(
            SWABlock(config, window=window) if (i % swa_period == swa_period - 1) else FastGDNNegEigBlock(config)
            for i in range(config.depth)
        )

    def state_bytes(self, context: int) -> int:
        total = 0
        w_ctx = min(context, self.window)
        for b in self.blocks:
            if isinstance(b, SWABlock):
                total += 2 * w_ctx * self.width * 2  # BF16 ring KV cache
            else:
                total += b.state_bytes()
        return total

    def forward(self, x: torch.Tensor):
        for b in self.blocks:
            x = b(x)
        return x, ()


class SpinAssocLayer(nn.Module):
    """NeuroField v7.60 Spin(3) + Woodbury-Delta Associative layer without CEL and without SoftStack."""

    def __init__(self, width: int, inner: int, layers: int, assoc_heads: int, depth: int) -> None:
        super().__init__()
        self.width = width
        self.inner = inner
        self.layers = layers
        self.assoc_heads = assoc_heads
        self.d_h = 16
        self.frame_heads = 4

        scale = 1.0 / math.sqrt(layers)
        readout_gain = min(1.0, (8.0 * inner / (5.0 * width)) ** 2)
        self.conv_norm = nn.RMSNorm(width, eps=1e-6)
        self.conv_weight = nn.Parameter(torch.empty(width, 4))

        self.frame_in = nn.Linear(width, self.frame_heads * 4, bias=False)
        self.frame_bias = nn.Parameter(torch.zeros(self.frame_heads, 4))
        depth_span = min(1.0, max(1, layers - 1) / 3.0)
        self.rotor_residual_scale = depth_span ** 6
        spin_gain = 0.40 * min(1.0, inner / width)
        gamma_init = torch.full((self.frame_heads,), spin_gain * (0.1 if depth > 0 else 0.5))
        if depth == 0:
            gamma_init[: min(2, self.frame_heads)].fill_(spin_gain)
        self.gamma_frame = nn.Parameter(gamma_init)
        self.rotor_proj = nn.Parameter(torch.empty(self.frame_heads, 16, self.d_h).normal_(std=0.25))
        self.rotor_mix = nn.Parameter(torch.zeros(self.frame_heads, self.assoc_heads)) if self.assoc_heads != self.frame_heads else None
        self.register_buffer("rotor_eye", torch.eye(4, dtype=torch.float32) * 0.25, persistent=False)

        adim = self.assoc_heads * self.d_h
        self.assoc_qkv = nn.Linear(width, 3 * adim, bias=False)
        self.q_bias = nn.Parameter(torch.empty(adim).normal_(std=0.1))
        self.k_bias = nn.Parameter(torch.empty(adim).normal_(std=0.1))
        self.assoc_gates = nn.Linear(width, 2 * self.assoc_heads, bias=True)
        half_lives = (
            torch.tensor([32.0])
            if self.assoc_heads == 1
            else torch.logspace(math.log10(2.0), math.log10(2048.0), self.assoc_heads)
        )
        self.assoc_W0 = nn.Parameter(torch.empty(self.assoc_heads, self.d_h, self.d_h).normal_(std=0.02))
        self.assoc_read_weight = nn.Parameter(torch.ones(self.assoc_heads, self.d_h))
        self.assoc_out_gate = nn.Linear(width, adim, bias=True)
        self.assoc_out = nn.Linear(adim, width, bias=False)

        self.ffn_norm = nn.RMSNorm(width, eps=1e-6)
        self.w_up = nn.Linear(width, 2 * inner, bias=False)
        self.w_down = nn.Linear(inner, width, bias=False)
        self.layer_scale = nn.Parameter(torch.full((width,), 0.35))

        with torch.no_grad():
            self.conv_weight[:, :3].zero_()
            self.conv_weight[:, 3].fill_(1.0)
            self.frame_bias[:, 0].fill_(2.0 if depth > 0 else 0.25)
            if depth == 0:
                self.frame_bias[: min(2, self.frame_heads), 0].fill_(0.65)
            if self.rotor_mix is not None:
                n_direct = min(self.frame_heads, self.assoc_heads)
                for h in range(n_direct):
                    self.rotor_mix[h, h] = 1.0
                if self.frame_heads > n_direct:
                    self.rotor_mix[n_direct:, :] = 1.0 / math.sqrt(self.assoc_heads)
            self.assoc_gates.weight[: self.assoc_heads].mul_(0.1)
            self.assoc_gates.bias[: self.assoc_heads].copy_(
                (-math.log(2.0) / half_lives).exp().clamp(1e-4, 1.0 - 1e-4).logit()
            )
            self.assoc_gates.bias[self.assoc_heads :].fill_(-0.7)
            self.assoc_out_gate.bias.fill_(0.5)
            self.assoc_out.weight.mul_(0.25 * scale * readout_gain)
            self.w_down.weight.mul_(scale)

    def forward(self, x: torch.Tensor, G: torch.Tensor, M_assoc: torch.Tensor, tail: torch.Tensor, reset_f: torch.Tensor, reference: bool = False) -> torch.Tensor:
        use_triton = (not reference) and x.is_cuda
        amp = use_triton and self.width >= 64 and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
        x = x.to(torch.bfloat16 if amp else torch.float32)

        if use_triton and x.is_cuda and x.shape[1] >= 4:
            local, norm_x, _ = triton_rmsnorm_causal_conv4(x, self.conv_norm.weight, self.conv_weight, tail, eps=1e-6)
        else:
            dtype = x.dtype
            xf = x.float()
            norm_x = F.rms_norm(xf, (xf.shape[-1],), self.conv_norm.weight.float(), 1e-6)
            tape = torch.cat((tail.float(), norm_x), dim=1)
            local = (tape.unfold(1, 4, 1) * self.conv_weight.to(tape.dtype)).sum(-1).to(dtype)
            norm_x = norm_x.to(dtype)

        with nullcontext() if amp else torch.autocast(x.device.type, enabled=False):
            qkv_raw = self.assoc_qkv(local if amp else local.float())
            out_gate_raw = self.assoc_out_gate(norm_x if amp else norm_x.float())

        with torch.autocast(x.device.type, enabled=False):
            nx_f = norm_x.float()
            if use_triton:
                dq_raw = self.frame_in(nx_f)
                dq = triton_rotor_prep(dq_raw, self.frame_bias, n_pol=min(2, self.frame_heads))
                G_seq, _ = triton_rotor_frame_scan(dq, G.float(), reset_f)
                rotor_head = triton_rotor_readout(G_seq, self.rotor_proj, self.gamma_frame, float(self.rotor_residual_scale))
            else:
                dq_raw = self.frame_in(nx_f).unflatten(-1, (self.frame_heads, 4))
                inc = safe_l2_norm(dq_raw + self.frame_bias)
                n_pol = min(2, self.frame_heads)
                pol = inc[:, :, :n_pol]
                sc, ax = pol.split((1, 3), dim=-1)
                ax_sq = ax.square().sum(dim=-1, keepdim=True)
                pol = torch.cat((sc.pow(5), ax * (ax_sq * ax_sq)), dim=-1)
                dq = pol if n_pol == self.frame_heads else torch.cat((pol, inc[:, :, n_pol:]), dim=-2)
                G_seq, _ = pytorch_rotor_frame_scan(dq, G.float(), reset_f)
                rotor_outer = (G_seq.unsqueeze(-1) * G_seq.unsqueeze(-2) - self.rotor_eye).flatten(-2)
                rotor_head = torch.einsum("bths,hsd->bthd", rotor_outer, self.rotor_proj) * (
                    self.rotor_residual_scale * self.gamma_frame
                ).view(1, 1, self.frame_heads, 1)
            rotor_read = rotor_head if self.rotor_mix is None else torch.einsum("bthd,ha->btad", rotor_head, self.rotor_mix)

            if use_triton:
                q_hat, k_hat, v_err, y_prior = triton_assoc_prep_w0(qkv_raw, self.q_bias, self.k_bias, self.assoc_W0)
                a_raw, b_raw = self.assoc_gates(nx_f).chunk(2, dim=-1)
                y_res, _ = triton_assoc_evidence_scan(
                    k_hat=k_hat, q_hat=q_hat, v_err=v_err, alpha=torch.sigmoid(a_raw), beta=2.0 * torch.sigmoid(b_raw),
                    M_init=M_assoc.float(), reset=reset_f,
                )
                combined_flat = triton_assoc_post_gate(y_prior, y_res, self.assoc_read_weight, out_gate_raw, rotor_read)
            else:
                adim = self.assoc_heads * self.d_h
                q_raw, k_raw, v_raw = qkv_raw.float().split((adim, adim, adim), dim=-1)
                q_hat = safe_l2_norm((q_raw + self.q_bias).unflatten(-1, (self.assoc_heads, self.d_h)))
                k_hat = safe_l2_norm((k_raw + self.k_bias).unflatten(-1, (self.assoc_heads, self.d_h)))
                v = v_raw.unflatten(-1, (self.assoc_heads, self.d_h))
                v_err = v - torch.einsum("hmn,bthn->bthm", self.assoc_W0, k_hat)
                a_raw, b_raw = self.assoc_gates(nx_f).chunk(2, dim=-1)
                y_res, _ = pytorch_assoc_evidence_scan(k_hat, q_hat, v_err, torch.sigmoid(a_raw), 2.0 * torch.sigmoid(b_raw), M_assoc.float(), reset_f)
                y_assoc = torch.einsum("hmn,bthn->bthm", self.assoc_W0, q_hat) + y_res
                y_normed = y_assoc * torch.rsqrt(1.0 + y_assoc.square().mean(dim=-1, keepdim=True)) * self.assoc_read_weight
                out_gate = F.silu(out_gate_raw.float()).unflatten(-1, (self.assoc_heads, self.d_h))
                combined_flat = (y_normed * out_gate + rotor_read).flatten(-2)

        with nullcontext() if amp else torch.autocast(x.device.type, enabled=False):
            delta_assoc = self.assoc_out(combined_flat.to(x.dtype) if amp else combined_flat.float())
        x = x + delta_assoc.to(x.dtype)

        with torch.autocast(x.device.type, enabled=False):
            norm_ff = F.rms_norm(x, (x.shape[-1],), self.ffn_norm.weight.to(x.dtype), 1e-6)
        with nullcontext() if amp else torch.autocast(x.device.type, enabled=False):
            up_proj = self.w_up(norm_ff)
            if use_triton:
                act_ff = triton_swiglu_act(up_proj)
            else:
                g, v = up_proj.chunk(2, dim=-1)
                act_ff = F.silu(g) * v
            x = x + self.layer_scale.to(x.dtype) * self.w_down(act_ff)
        return x


class SpinAssocAdapter(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.width = config.width
        self.layers = config.depth
        self.assoc_heads = config.heads
        self.blocks = nn.ModuleList(
            SpinAssocLayer(config.width, config.inner, config.depth, config.heads, d) for d in range(config.depth)
        )

    def state_bytes(self) -> int:
        return self.layers * (4 * 4 + self.assoc_heads * 16 * 16 + 3 * self.width) * 4

    def forward(self, x: torch.Tensor, reference: bool = False):
        B, T, _ = x.shape
        G = torch.zeros((B, self.layers, 4, 4), device=x.device, dtype=torch.float32)
        G[..., 0] = 1.0
        M = torch.zeros((B, self.layers, self.assoc_heads, 16, 16), device=x.device, dtype=torch.float32)
        tail = torch.zeros((B, self.layers, 3, self.width), device=x.device, dtype=torch.float32)
        reset_f = torch.zeros((B, T), device=x.device, dtype=torch.float32)
        for i, blk in enumerate(self.blocks):
            x = blk(x, G[:, i], M[:, i], tail[:, i], reset_f, reference=reference)
        with torch.autocast(x.device.type, enabled=False):
            x = x * torch.rsqrt(1.0 + (x / 1024.0).square())
        return x, ()


def build_model(family: str, inner: int, heads: int) -> SeqClassifierLM:
    cfg = Config(WIDTH, LAYERS, inner, heads)
    if family == "YaRN-RoPE":
        adapter = PrefillYaRNAdapter(cfg, train_context=TRAIN_CTX)
    elif family == "Mamba2":
        adapter = FastMamba2AdapterC32(cfg)
    elif family == "GDN-NegEig":
        adapter = FastGDNNegEigAdapter(cfg)
    elif family == "GDN-NegEig+SWA":
        adapter = GDNPlusSWAAdapter(cfg, swa_period=4, window=SWA_WINDOW)
    elif family == "NeuroField v7.60":
        adapter = StreamAdapter(
            NeuroFieldV7Backbone(
                width=WIDTH, layers=LAYERS, inner=inner, heads=2, assoc_heads=heads,
                b_a=4, route="K", mode="S", use_soft_stack=False,
                cel_decay_range=(0.50, 0.999), assoc_max_half_life=2048.0, use_surprise_gate=False,
            )
        )
    elif family == "NeuroField spin_assoc":
        adapter = SpinAssocAdapter(cfg)
    else:
        raise ValueError(family)
    return SeqClassifierLM(adapter, VOCAB, VOCAB)


def verify_new_modules() -> dict[str, float]:
    torch.manual_seed(2026)
    cfg = Config(128, 2, 256, 8)
    swa = SWABlock(cfg, window=64, max_ctx=128).cuda()
    x = torch.randn(2, 96, 128, device="cuda", requires_grad=True)
    y_ref = swa(x, reference=True)
    y_sdpa = swa(x, reference=False)
    fwd_err = (y_sdpa - y_ref).abs().max().item()
    up = torch.randn_like(y_ref)
    g_ref = torch.autograd.grad((y_ref * up).sum(), (x, *swa.parameters()))
    g_sdpa = torch.autograd.grad((y_sdpa * up).sum(), (x, *swa.parameters()))
    grad_err = max((a - b).abs().max().item() for a, b in zip(g_sdpa, g_ref))
    assert fwd_err < 1e-5 and grad_err < 1e-4, (fwd_err, grad_err)

    # Verify Mamba2 chunk_size=32 parity (fwd + bwd) vs RefMamba2Block
    cfg_m = Config(128, 1, 256, 4)
    ref_m = RefMamba2Block(cfg_m, 256).cuda()
    fast_m = FixedFastMamba2Block(cfg_m, chunk_size=32).cuda()
    fast_m.load_state_dict(ref_m.state_dict(), strict=False)
    xm_ref = torch.randn(2, 96, 128, device="cuda", requires_grad=True)
    xm_fast = xm_ref.detach().clone().requires_grad_(True)
    stm = (torch.zeros(2, 4, 64, 16, device="cuda"), torch.zeros(2, 288, 3, device="cuda"))
    ym_ref, _ = ref_m(xm_ref, stm, torch.zeros(2, 96, dtype=torch.bool, device="cuda"))
    ym_fast = fast_m(xm_fast)
    mamba_fwd_err = (ym_fast - ym_ref).abs().max().item()
    up_m = torch.randn_like(ym_ref) / math.sqrt(ym_ref.numel())
    gm_ref = torch.autograd.grad((ym_ref * up_m).sum(), (xm_ref, *[p for n, p in ref_m.named_parameters() if n in dict(fast_m.named_parameters())]))
    gm_fast = torch.autograd.grad((ym_fast * up_m).sum(), (xm_fast, *fast_m.parameters()))
    mamba_grad_err = max((a - b).abs().max().item() for a, b in zip(gm_fast, gm_ref))
    assert mamba_fwd_err < 1e-4 and mamba_grad_err < 1e-4, (mamba_fwd_err, mamba_grad_err)

    # Verify SpinAssocAdapter Triton vs PyTorch reference parity (fwd + bwd)
    sa = SpinAssocAdapter(Config(128, 2, 192, 8)).cuda()
    xs_ref = torch.randn(2, 64, 128, device="cuda", requires_grad=True)
    xs_tri = xs_ref.detach().clone().requires_grad_(True)
    ys_ref, _ = sa(xs_ref, reference=True)
    ys_tri, _ = sa(xs_tri, reference=False)
    spin_fwd_err = (ys_tri - ys_ref).abs().max().item()
    up_s = torch.randn_like(ys_ref) / math.sqrt(ys_ref.numel())
    gs_ref = torch.autograd.grad((ys_ref * up_s).sum(), (xs_ref, *sa.parameters()))
    gs_tri = torch.autograd.grad((ys_tri * up_s).sum(), (xs_tri, *sa.parameters()))
    spin_grad_err = max((a - b).abs().max().item() for a, b in zip(gs_tri, gs_ref))
    assert spin_fwd_err < 1e-5 and spin_grad_err < 1e-4, (spin_fwd_err, spin_grad_err)

    # Verify GDN-NegEig beta in (0, 2) finite fwd + bwd
    gdn = FastGDNNegEigBlock(cfg).cuda()
    xg = torch.randn(2, 32, 128, device="cuda", requires_grad=True)
    yg = gdn(xg)
    (yg.square().mean()).backward()
    assert torch.isfinite(yg).all() and torch.isfinite(xg.grad).all()
    return {
        "swa_fwd_max_abs": fwd_err,
        "swa_grad_max_abs": grad_err,
        "mamba2_c32_fwd_max_abs": mamba_fwd_err,
        "mamba2_c32_grad_max_abs": mamba_grad_err,
        "spin_assoc_fwd_max_abs": spin_fwd_err,
        "spin_assoc_grad_max_abs": spin_grad_err,
    }


def plan_2500k() -> dict[str, dict[str, Any]]:
    configs = {}
    for fam in FAMILIES:
        heads = 8 if fam == "Mamba2" else HEADS
        if fam == "Mamba2":
            with torch.device("meta"):
                best = None
                for inn in range(heads, 1200, heads):
                    cnt = param_count(build_model(fam, inn, heads))
                    err = abs(cnt - TARGET_PARAMS)
                    if best is None or err < best[0]:
                        best = (err, inn, cnt)
                _, inner, count = best
        else:
            inner, count = choose_inner(lambda inn: build_model(fam, inn, heads), TARGET_PARAMS)
        frac = (count - TARGET_PARAMS) / TARGET_PARAMS
        assert abs(frac) <= 0.005, f"{fam}: {count} vs {TARGET_PARAMS}"
        configs[fam] = {
            "family": fam,
            "target": TARGET_PARAMS,
            "width": WIDTH,
            "layers": LAYERS,
            "heads": heads,
            "inner": inner,
            "parameters": count,
            "target_error_fraction": frac,
        }
    return configs


def estimate_train_flops_per_step(family: str, cfg: dict[str, Any], batch: int = BATCH, T: int = TRAIN_CTX) -> int:
    """Analytical training FLOPs per optimizer step (6 * MACs for fwd + bwd)."""
    with torch.device("meta"):
        model = build_model(family, cfg["inner"], cfg["heads"])
    linear_macs = 0
    for m in model.modules():
        if isinstance(m, nn.Linear):
            linear_macs += batch * T * m.in_features * m.out_features

    # Attention / SWA / Scan MACs per layer
    extra_macs = 0
    W, L, H = cfg["width"], cfg["layers"], cfg["heads"]
    if family == "YaRN-RoPE":
        extra_macs += L * batch * T * (T + 1) * W  # QK^T + AV
    elif family == "Mamba2":
        extra_macs += L * batch * T * cfg["inner"] * 16 * 3
    elif family == "GDN-NegEig":
        extra_macs += L * batch * T * H * (3 * 16 * 16 + 4 * 3 * 16)
    elif family == "GDN-NegEig+SWA":
        n_swa = sum(1 for i in range(L) if i % 4 == 3)
        n_gdn = L - n_swa
        w = min(SWA_WINDOW, T)
        swa_pairs = w * (T - w) + w * (w + 1) // 2
        extra_macs += n_swa * batch * (2 * swa_pairs * W)
        extra_macs += n_gdn * batch * T * H * (3 * 16 * 16 + 4 * 3 * 16)
    elif family == "NeuroField v7.60":
        # CEL(H=2, J=8, A=2, b_a=4, m_a=4) + Spin(4 heads) + Woodbury(H=16, d=16)
        cel_macs_per_tok = 2 * 8 * 2 * (4 * 4 + 4 * 4 + 4 * 4) + 6 * 2 * 64
        spin_macs_per_tok = 4 * (16 + 16 * 16)
        wood_macs_per_tok = H * (3 * 16 * 16)
        extra_macs += L * batch * T * (cel_macs_per_tok + spin_macs_per_tok + wood_macs_per_tok)
    elif family == "NeuroField spin_assoc":
        spin_macs_per_tok = 4 * (16 + 16 * 16)
        wood_macs_per_tok = H * (3 * 16 * 16)
        extra_macs += L * batch * T * (spin_macs_per_tok + wood_macs_per_tok)
    return int(6 * (linear_macs + extra_macs))


def load_corpus(corpus_path: Path | None = None) -> tuple[bytearray, dict[str, Any]]:
    candidates = [p for p in (corpus_path, DEFAULT_CORPUS, Path(r"C:\Users\wangj\agtc_v7_work\enwik8.zip")) if p is not None]
    chosen = next((p for p in candidates if p.exists()), None)
    if chosen is None:
        raise FileNotFoundError(f"enwik8.zip not found in {[str(p) for p in candidates]}")
    h = hashlib.sha256()
    with chosen.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    zip_hash = h.hexdigest()
    with zipfile.ZipFile(chosen) as archive:
        assert archive.getinfo("enwik8").file_size == 100_000_000
        raw = bytearray(archive.read("enwik8"))
    assert len(raw) == 100_000_000 and hashlib.sha1(raw).hexdigest() == RAW_SHA1
    return raw, dict(
        path=str(chosen), bytes=len(raw), zip_sha256=zip_hash,
        raw_sha256=hashlib.sha256(raw).hexdigest(), raw_sha1=RAW_SHA1, splits=SPLITS,
    )


def make_adamw(params, lr: float, weight_decay: float = 0.01) -> torch.optim.Optimizer:
    try:
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
    except (RuntimeError, TypeError):
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def safe_attention_backend(model: nn.Module):
    """Allow FlashAttention on Linux and CuDNN / Efficient / Math fallback when FlashAttention is absent (e.g. Windows PyTorch)."""
    if isinstance(getattr(model, "backbone", None), PrefillYaRNAdapter):
        return sdpa_kernel([
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ])
    return nullcontext()


def model_state_bytes(model: SeqClassifierLM, context: int) -> int:
    bb = model.backbone
    if isinstance(bb, PrefillYaRNAdapter):
        return 2 * len(bb.blocks) * context * bb.width * 2
    if isinstance(bb, GDNPlusSWAAdapter):
        return bb.state_bytes(context)
    if isinstance(bb, StreamAdapter):
        return sum(t.numel() * t.element_size() for t in bb.core.initial(1, "meta"))
    return bb.state_bytes()


def run_step(model, opt, x, y, lr):
    opt.zero_grad(set_to_none=True)
    set_lr(opt, lr)
    with autocast():
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.detach()


@torch.inference_mode()
def evaluate_enwik8(model: SeqClassifierLM, data: torch.Tensor, split: str, context: int, length: int | None = None, return_per_window: bool = False) -> dict[str, Any]:
    model.eval()
    start, end = SPLITS[split]
    size = end - start if length is None else length
    batch = max(1, 8192 // context)
    windows = math.ceil(size / context)
    targets = data[start : start + size].long()
    inputs = F.pad(targets[:-1], (1, 0))
    padding = windows * context - size
    inputs = F.pad(inputs, (0, padding)).view(windows, context)
    targets = F.pad(targets, (0, padding), value=-100).view(windows, context)
    win_nll = []
    win_cnt = []
    with safe_attention_backend(model), autocast():
        for x_b, y_b in zip(inputs.split(batch), targets.split(batch), strict=True):
            lf = F.cross_entropy(model(x_b).flatten(0, 1), y_b.flatten(), reduction="none", ignore_index=-100).view_as(y_b)
            win_nll.extend(lf.sum(dim=1, dtype=torch.float64).cpu().tolist())
            win_cnt.extend((y_b != -100).sum(dim=1).cpu().tolist())
    bpb = sum(win_nll) / size / math.log(2.0)
    row: dict[str, Any] = {"bpb": bpb, "bytes": size, "windows": windows, "state_bytes": model_state_bytes(model, context)}
    if return_per_window:
        row["win_nll"] = win_nll
        row["win_cnt"] = win_cnt
    return row


def measure_guard(cfg: dict[str, Any], data: torch.Tensor, starts: torch.Tensor, offsets: torch.Tensor) -> dict[str, Any]:
    torch.manual_seed(0)
    model = build_model(cfg["family"], cfg["inner"], cfg["heads"]).cuda()
    opt = make_adamw(model.parameters(), lr=1.5e-3, weight_decay=0.01)
    timings = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(13):
        x, y = train_batch(data, starts[i], offsets)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with safe_attention_backend(model):
            loss = run_step(model, opt, x, y, 1.5e-3 * lr_factor(i, FULL_STEPS, WARMUP))
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        assert math.isfinite(loss.item()), f"Nonfinite guard loss in {cfg['family']}"
        if i >= 3:
            timings.append(ms)
    mean_ms = sum(timings) / len(timings)
    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    flops_step = estimate_train_flops_per_step(cfg["family"], cfg)
    del model, opt
    torch.cuda.empty_cache()
    return {
        "family": cfg["family"],
        "parameters": cfg["parameters"],
        "ms_per_step": mean_ms,
        "peak_mib": peak_mib,
        "flops_per_step": flops_step,
        "est_sweep_min": 3 * SWEEP_STEPS * mean_ms / 1000.0 / 60.0,
        "est_full_3seed_min": (FULL_STEPS - SWEEP_STEPS + 2 * FULL_STEPS) * mean_ms / 1000.0 / 60.0,
    }


def train_one_run(
    cfg: dict[str, Any],
    seed: int,
    lr: float,
    steps: int,
    data: torch.Tensor,
    starts: torch.Tensor,
    offsets: torch.Tensor,
    flops_per_step: int,
    eval_full_test: bool = False,
    schedule_total_steps: int | None = None,
    resume_state: dict[str, Any] | None = None,
    return_checkpoint: bool = False,
):
    sched_steps = schedule_total_steps or steps
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    model = build_model(cfg["family"], cfg["inner"], cfg["heads"]).cuda()
    opt = make_adamw(model.parameters(), lr=lr, weight_decay=0.01)
    if resume_state is not None:
        model.load_state_dict({k: v.cuda() for k, v in resume_state["model_state"].items()})
        opt.load_state_dict(resume_state["opt_state"])
        start_step = resume_state["step"] + 1
        best_bpb = resume_state["best_bpb"]
        best_step = resume_state["best_step"]
        best_state = resume_state["best_state"]
        curve = list(resume_state["curve"])
        train_wall = resume_state["train_wall"]
    else:
        start_step = 1
        best_bpb, best_step, best_state = math.inf, 0, None
        curve = []
        train_wall = 0.0

    for step in range(start_step, steps + 1):
        model.train()
        x, y = train_batch(data, starts[step - 1], offsets)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with safe_attention_backend(model):
            loss = run_step(model, opt, x, y, lr * lr_factor(step - 1, sched_steps, WARMUP))
        torch.cuda.synchronize()
        train_wall += time.perf_counter() - t0
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"{cfg['family']} s{seed} lr={lr} step={step} nonfinite")
        if step % EVAL_EVERY == 0 or step == steps:
            vrow = evaluate_enwik8(model, data, "valid", TRAIN_CTX, length=VALID_PREFIX)
            curve.append({
                "step": step,
                "tokens": step * BATCH * TRAIN_CTX,
                "cum_flops": step * flops_per_step,
                "cum_wall_seconds": train_wall,
                "valid_bpb": vrow["bpb"],
            })
            if vrow["bpb"] < best_bpb:
                best_bpb, best_step = vrow["bpb"], step
                if eval_full_test or return_checkpoint:
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [{cfg['family']:<16} | s{seed} | lr={lr:.0e} | {step:>4}/{steps}] valid_bpb={vrow['bpb']:.5f} ({train_wall:.1f}s)", flush=True)

    out: dict[str, Any] = {
        "family": cfg["family"],
        "seed": seed,
        "lr": lr,
        "steps": steps,
        "best_valid_step": best_step,
        "best_valid_bpb": best_bpb,
        "train_wall_seconds": train_wall,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "curve": curve,
    }
    if eval_full_test and best_state is not None:
        model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
        full_valid = evaluate_enwik8(model, data, "valid", TRAIN_CTX, length=None)
        test = {}
        for ctx in EVAL_CTXS:
            trow = evaluate_enwik8(model, data, "test", ctx, length=None if ctx == TRAIN_CTX else VALID_PREFIX, return_per_window=(ctx == TRAIN_CTX))
            test[str(ctx)] = trow
        out["full_5m_valid_bpb"] = full_valid["bpb"]
        out["test"] = test
    ckpt_bundle = None
    if return_checkpoint:
        ckpt_bundle = {
            "step": steps,
            "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "opt_state": opt.state_dict(),
            "best_bpb": best_bpb,
            "best_step": best_step,
            "best_state": best_state,
            "curve": curve,
            "train_wall": train_wall,
        }
    del model, opt, best_state
    torch.cuda.empty_cache()
    if return_checkpoint:
        return out, ckpt_bundle
    return out


def interpolate_curve(curves: list[list[dict[str, Any]]], x_key: str, grid: list[float]) -> list[dict[str, float]]:
    """Interpolate 3-seed valid_bpb at common x_key grid."""
    rows = []
    for xg in grid:
        vals = []
        for c in curves:
            xs = [pt[x_key] for pt in c]
            ys = [pt["valid_bpb"] for pt in c]
            if xg < xs[0] or xg > xs[-1]:
                continue
            vals.append(float(np.interp(xg, xs, ys)))
        if len(vals) == len(curves):
            rows.append({"x": float(xg), "mean_bpb": mean(vals), "std_bpb": stdev(vals) if len(vals) > 1 else 0.0})
    return rows


def window_pooled_bootstrap_bpb(
    nll_f: list[np.ndarray], cnt_f: list[np.ndarray], nll_r: list[np.ndarray], cnt_r: list[np.ndarray],
    n_boot: int = 10000, seed: int = 2026,
) -> dict[str, Any]:
    """Window-level paired bootstrap pooling windows across all seeds."""
    fnll = np.concatenate(nll_f)
    rnll = np.concatenate(nll_r)
    fcnt = np.concatenate(cnt_f)
    rng = np.random.default_rng(seed)
    n = len(fnll)
    obs = float((fnll.sum() - rnll.sum()) / fcnt.sum() / math.log(2.0))
    diffs = np.empty(n_boot, dtype=np.float64)
    chunk = 250
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(m, n), dtype=np.int32)
        denom = fcnt[idx].sum(axis=1)
        diffs[start : start + m] = (fnll[idx].sum(axis=1) - rnll[idx].sum(axis=1)) / denom / math.log(2.0)
    return {
        "diff_bpb_fam_minus_ref": obs,
        "ci95_low": float(np.percentile(diffs, 2.5)),
        "ci95_high": float(np.percentile(diffs, 97.5)),
    }


def hierarchical_bootstrap_bpb(
    nll_f: list[np.ndarray], cnt_f: list[np.ndarray], nll_r: list[np.ndarray], cnt_r: list[np.ndarray],
    n_boot: int = 10000, seed: int = 2026,
) -> dict[str, Any]:
    """Two-level hierarchical paired bootstrap: resample seeds with replacement, then windows within each seed."""
    S = len(nll_f)
    W = len(nll_f[0])
    fnll = np.stack(nll_f, axis=0)  # (S, W)
    rnll = np.stack(nll_r, axis=0)
    fcnt = np.stack(cnt_f, axis=0)
    obs = float((fnll.sum() - rnll.sum()) / fcnt.sum() / math.log(2.0))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    chunk = 200
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        s_idx = rng.integers(0, S, size=(m, S, 1), dtype=np.int32)
        w_idx = rng.integers(0, W, size=(m, S, W), dtype=np.int32)
        num_f = fnll[s_idx, w_idx].sum(axis=(1, 2))
        num_r = rnll[s_idx, w_idx].sum(axis=(1, 2))
        denom = fcnt[s_idx, w_idx].sum(axis=(1, 2))
        diffs[start : start + m] = (num_f - num_r) / denom / math.log(2.0)
    return {
        "diff_bpb_fam_minus_ref": obs,
        "ci95_low": float(np.percentile(diffs, 2.5)),
        "ci95_high": float(np.percentile(diffs, 97.5)),
        "n_seeds": S,
        "n_windows_per_seed": W,
        "method": "two_level_seed_then_window_paired",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard-only", action="store_true")
    parser.add_argument("--gpu-filter", type=str, default=None)
    parser.add_argument("--corpus-path", type=str, default=None)
    args = parser.parse_args()

    started = time.monotonic()
    runtime = setup_gpu(args.gpu_filter)
    before_count, before_hash = protected_snapshot()

    report: dict[str, Any] = {
        "experiment": "exp4_enwik8_fair_scaling",
        "status": "running",
        "runtime": runtime,
        "protected_before": {"count": before_count, "sha256": before_hash},
        "configs": {},
        "guard": {},
        "lr_sweep": {},
        "best_lrs": {},
        "full_runs": {},
        "aligned_curves": {},
        "test_summary": {},
    }

    try:
        report["unit_verification"] = verify_new_modules()
        configs = plan_2500k()
        report["configs"] = configs
        for fam in FAMILIES:
            print(f"[Exp4] Plan {fam:<21} params={configs[fam]['parameters']:,} inner={configs[fam]['inner']} heads={configs[fam]['heads']}", flush=True)

        raw, corpus_info = load_corpus(Path(args.corpus_path) if args.corpus_path else None)
        report["corpus"] = corpus_info
        data = torch.frombuffer(raw, dtype=torch.uint8).cuda()
        offsets = torch.arange(TRAIN_CTX, device="cuda")

        # Deterministic batch stream (seed=0 for sweep & seed-specific for 3-seed runs)
        rng0 = torch.Generator(device="cpu").manual_seed(0)
        starts_s0 = torch.randint(SPLITS["train"][0], SPLITS["train"][1] - TRAIN_CTX, (FULL_STEPS, BATCH), generator=rng0).cuda()

        tot_est_min = 0.0
        for fam in FAMILIES:
            g = measure_guard(configs[fam], data, starts_s0, offsets)
            report["guard"][fam] = g
            tot_est_min += g["est_sweep_min"] + g["est_full_3seed_min"]
            print(
                f"[Exp4 Guard] {fam:<21} | {g['ms_per_step']:.1f} ms/step | {g['flops_per_step']/1e9:.2f} GFLOPs/step | "
                f"peak={g['peak_mib']:.1f} MiB | est_sweep+3seed={g['est_sweep_min']+g['est_full_3seed_min']:.1f} min",
                flush=True,
            )
        report["guard_total_est_minutes"] = tot_est_min
        print(f"[Exp4 Guard] Total estimated time (18x1k sweep + resume s0 + 12x3k s1/s2): {tot_est_min:.1f} min", flush=True)

        if args.guard_only:
            report["status"] = "guard_only_completed"
            atomic_write_json(OUT, report)
            return

        # Stage 1: 3-LR Sweep (seed=0, 1000 steps using FULL_STEPS cosine schedule for seamless s0 resume)
        s0_resume_bundles: dict[str, dict[str, Any]] = {}
        for fam in FAMILIES:
            cfg = configs[fam]
            flops = report["guard"][fam]["flops_per_step"]
            report["lr_sweep"][fam] = []
            best_bundle = None
            best_sweep_bpb = math.inf
            for lr in LR_GRID:
                res, bundle = train_one_run(
                    cfg, seed=0, lr=lr, steps=SWEEP_STEPS, data=data, starts=starts_s0[:SWEEP_STEPS],
                    offsets=offsets, flops_per_step=flops, eval_full_test=False,
                    schedule_total_steps=FULL_STEPS, return_checkpoint=True,
                )
                report["lr_sweep"][fam].append(res)
                bpb_end = res["curve"][-1]["valid_bpb"]
                if bpb_end < best_sweep_bpb:
                    best_sweep_bpb = bpb_end
                    best_bundle = bundle
            best_rec = min(report["lr_sweep"][fam], key=lambda r: r["curve"][-1]["valid_bpb"])
            report["best_lrs"][fam] = best_rec["lr"]
            assert best_bundle is not None
            s0_resume_bundles[fam] = best_bundle
            print(f"[Exp4 Sweep] {fam:<21} best_lr={best_rec['lr']:.0e} (step1000 valid_bpb={best_rec['curve'][-1]['valid_bpb']:.5f})", flush=True)
            atomic_write_json(OUT, report)

        # Stage 2: 3-seed full runs (3000 steps each) using per-family best LR
        # seed=0 resumes seamlessly from step 1000; seeds 1, 2 run 1..3000 from scratch.
        seed_starts = {0: starts_s0}
        for s in (1, 2):
            rng = torch.Generator(device="cpu").manual_seed(s)
            seed_starts[s] = torch.randint(SPLITS["train"][0], SPLITS["train"][1] - TRAIN_CTX, (FULL_STEPS, BATCH), generator=rng).cuda()

        raw_runs: dict[tuple[str, int], dict[str, Any]] = {}
        for fam in FAMILIES:
            cfg = configs[fam]
            flops = report["guard"][fam]["flops_per_step"]
            lr = report["best_lrs"][fam]
            report["full_runs"][fam] = []
            for s in SEEDS:
                res = train_one_run(
                    cfg, seed=s, lr=lr, steps=FULL_STEPS, data=data, starts=seed_starts[s],
                    offsets=offsets, flops_per_step=flops, eval_full_test=True,
                    schedule_total_steps=FULL_STEPS,
                    resume_state=s0_resume_bundles.pop(fam) if s == 0 else None,
                )
                raw_runs[(fam, s)] = res
                compact = {k: v for k, v in res.items() if k != "test"}
                compact["test"] = {ctx: {kk: vv for kk, vv in row.items() if kk not in ("win_nll", "win_cnt")} for ctx, row in res["test"].items()}
                report["full_runs"][fam].append(compact)
            atomic_write_json(OUT, report)

        # Summaries & 3-axis alignment
        step_grid = [float(x) for x in range(EVAL_EVERY, FULL_STEPS + 1, EVAL_EVERY)]
        max_common_flops = min(mean(raw_runs[(f, s)]["curve"][-1]["cum_flops"] for s in SEEDS) for f in FAMILIES)
        min_first_flops = max(mean(raw_runs[(f, s)]["curve"][0]["cum_flops"] for s in SEEDS) for f in FAMILIES)
        flops_grid = np.linspace(min_first_flops, max_common_flops, 6).tolist()

        max_common_wall = min(mean(raw_runs[(f, s)]["curve"][-1]["cum_wall_seconds"] for s in SEEDS) for f in FAMILIES)
        min_first_wall = max(mean(raw_runs[(f, s)]["curve"][0]["cum_wall_seconds"] for s in SEEDS) for f in FAMILIES)
        wall_grid = np.linspace(min_first_wall, max_common_wall, 6).tolist()

        for fam in FAMILIES:
            curves = [raw_runs[(fam, s)]["curve"] for s in SEEDS]
            report["aligned_curves"][fam] = {
                "by_step": interpolate_curve(curves, "step", step_grid),
                "by_cum_flops": interpolate_curve(curves, "cum_flops", flops_grid),
                "by_wall_seconds": interpolate_curve(curves, "cum_wall_seconds", wall_grid),
            }
            tsum = {}
            for ctx in EVAL_CTXS:
                vals = [raw_runs[(fam, s)]["test"][str(ctx)]["bpb"] for s in SEEDS]
                tsum[str(ctx)] = {"per_seed": vals, "mean": mean(vals), "std": stdev(vals), "state_bytes": raw_runs[(fam, 0)]["test"][str(ctx)]["state_bytes"]}
            fvals = [raw_runs[(fam, s)]["full_5m_valid_bpb"] for s in SEEDS]
            tsum["full_5m_valid"] = {"per_seed": fvals, "mean": mean(fvals), "std": stdev(fvals)}
            report["test_summary"][fam] = tsum

        # Hierarchical & window-pooled paired bootstrap 95% CI on TRAIN_CTX full 5M test windows vs NF v7.60 and vs spin_assoc
        ctx_key = str(TRAIN_CTX)
        report["hierarchical_bootstrap_vs_nf_v760"] = {}
        report["hierarchical_bootstrap_vs_spin_assoc"] = {}
        report["paired_bootstrap_train_ctx_vs_nf_v760"] = {}
        report["paired_bootstrap_train_ctx_vs_spin_assoc"] = {}
        for ref_fam, hier_out, win_out in (
            ("NeuroField v7.60", report["hierarchical_bootstrap_vs_nf_v760"], report["paired_bootstrap_train_ctx_vs_nf_v760"]),
            ("NeuroField spin_assoc", report["hierarchical_bootstrap_vs_spin_assoc"], report["paired_bootstrap_train_ctx_vs_spin_assoc"]),
        ):
            ref_nll_list = [np.array(raw_runs[(ref_fam, s)]["test"][ctx_key]["win_nll"]) for s in SEEDS]
            ref_cnt_list = [np.array(raw_runs[(ref_fam, s)]["test"][ctx_key]["win_cnt"]) for s in SEEDS]
            for fam in FAMILIES:
                if fam == ref_fam:
                    continue
                f_nll_list = [np.array(raw_runs[(fam, s)]["test"][ctx_key]["win_nll"]) for s in SEEDS]
                f_cnt_list = [np.array(raw_runs[(fam, s)]["test"][ctx_key]["win_cnt"]) for s in SEEDS]
                per_seed_diff = [raw_runs[(fam, s)]["test"][ctx_key]["bpb"] - raw_runs[(ref_fam, s)]["test"][ctx_key]["bpb"] for s in SEEDS]
                hboot = hierarchical_bootstrap_bpb(f_nll_list, f_cnt_list, ref_nll_list, ref_cnt_list)
                wboot = window_pooled_bootstrap_bpb(f_nll_list, f_cnt_list, ref_nll_list, ref_cnt_list)
                hier_out[fam] = {**hboot, "per_seed_diff": per_seed_diff}
                win_out[fam] = {
                    "diff_bpb_fam_minus_nf": wboot["diff_bpb_fam_minus_ref"],
                    "ci95_low": wboot["ci95_low"],
                    "ci95_high": wboot["ci95_high"],
                    "per_seed_diff": per_seed_diff,
                }

        report["status"] = "completed"
    except BaseException as err:
        report["status"] = "failed"
        report["error"] = f"{type(err).__name__}: {err}"
        raise
    finally:
        after_count, after_hash = protected_snapshot()
        report["protected_after"] = {"count": after_count, "sha256": after_hash}
        report["protected_unchanged"] = (before_count == after_count) and (before_hash == after_hash)
        report["total_wall_seconds"] = round(time.monotonic() - started, 3)
        atomic_write_json(OUT, report)
        print(f"[Exp4] DONE status={report['status']} wall={report['total_wall_seconds']}s protected_unchanged={report['protected_unchanged']}", flush=True)
        if not report["protected_unchanged"]:
            raise RuntimeError("Protected files changed!")


if __name__ == "__main__":
    main()
