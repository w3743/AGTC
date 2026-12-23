"""Fast 50M enwik8 baselines (Mamba2, GatedDeltaNet, YaRN-RoPE) + NeuroField v8 under scale_v760_bench protocol.

All runs reuse the exact frozen enwik8 splits, batch stream (seed=0, batch=32, T=1024, steps=2000),
and zero-shot T=1024->8192 evaluation protocol from runs/neurofield_v7/scale_v760_bench.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
PUBLIC_DIR = RESEARCH / "runs" / "axiomnet_public_suite_v1"
for p in (str(RESEARCH), str(PUBLIC_DIR)):
    if p not in sys.path:
        sys.path.append(p)

from ortho_bench.sota_baselines_v2 import (  # noqa: E402
    Config,
    GatedDeltaNet as RefGatedDeltaNetBlock,
    Mamba2 as RefMamba2Block,
    SwiGLU,
    initial_decay_rates,
    inverse_softplus,
    rms,
)
from runs.neurofield_v7.frontier_v740_bench import attention_backend, autocast, choose_inner, lr_factor, param_count, set_lr  # noqa: E402
from runs.neurofield_v7.realworld_bench import SeqClassifierLM, StreamAdapter  # noqa: E402
from runs.neurofield_v7.scale_v760_bench import (  # noqa: E402
    BATCH,
    CORPUS,
    EVAL_CONTEXTS,
    GUARD_LIMIT,
    GUARD_STEPS,
    GUARD_WARMUP,
    PREFIX,
    SPLITS,
    STEPS,
    TRAIN_CONTEXT,
    VALID_STEPS,
    VOCAB,
    WARMUP,
    PrefillSotaAdapter,
    batch_stream,
    corpus,
    evaluate,
    protocol,
    require,
    train_batch,
)
from .v8_backbone import NeuroFieldV8Backbone  # noqa: E402

GUARD_JSON = HERE / "enwik8_50m_guard.json"
RESULTS_JSON = HERE / "enwik8_50m_results.json"
PROTECTED_DIRS = ("runs/neurofield_v5", "runs/neurofield_v6", "runs/neurofield_v7", "ortho_bench", "runs/axiomnet_public_suite_v1")

TARGET_50M = 50_000_000
WIDTH_50M = 640
LAYERS_50M = 16
LR_50M = 6.0e-4

MAMBA2_NAME = "Mamba2"
GDN_NAME = "GatedDeltaNet"
YARN_NAME = "YaRN-RoPE"
NF_V8_NAME = "NeuroField v8"
FAMILIES = (MAMBA2_NAME, GDN_NAME, YARN_NAME, NF_V8_NAME)


# ==============================================================================
# 1. Fast GatedDeltaNet (Triton 16x16 scan + F.conv1d ShortConv)
# ==============================================================================


@triton.jit
def _gdn_fwd_kernel(
    K_ptr, Q_ptr, V_ptr, Alpha_ptr, Beta_ptr, MInit_ptr, O_ptr, MLast_ptr, MBound_ptr,
    T: tl.constexpr, H: tl.constexpr, CHUNK: tl.constexpr, SAVE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    b, h = pid // H, pid % H
    k = tl.arange(0, 16)
    v = tl.arange(0, 16)
    kv_off = k[:, None] * 16 + v[None, :]  # memory[key, value] matches RefGatedDeltaNetBlock
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK
    mem = tl.load(MInit_ptr + pid * 256 + kv_off)

    for block in range(blocks):
        if SAVE_HIST:
            tl.store(MBound_ptr + (pid * blocks + block) * 256 + kv_off, mem)
        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        for t in range(start, stop):
            off = (b * T + t) * H + h
            al = tl.load(Alpha_ptr + off)
            be = tl.load(Beta_ptr + off)
            k_t = tl.load(K_ptr + off * 16 + k)
            q_t = tl.load(Q_ptr + off * 16 + k)
            v_t = tl.load(V_ptr + off * 16 + v)

            mem_dec = al * mem
            pred = tl.sum(k_t[:, None] * mem_dec, axis=0)
            delta = be * (v_t - pred)
            mem = mem_dec + k_t[:, None] * delta[None, :]
            o_t = tl.sum(q_t[:, None] * mem, axis=0)
            tl.store(O_ptr + off * 16 + v, o_t)

    tl.store(MLast_ptr + pid * 256 + kv_off, mem)


@triton.jit
def _gdn_bwd_kernel(
    K_ptr, Q_ptr, V_ptr, Alpha_ptr, Beta_ptr, MBound_ptr, MScratch_ptr,
    GO_ptr, GMLast_ptr, GK_ptr, GQ_ptr, GV_ptr, GAlpha_ptr, GBeta_ptr, GMInit_ptr,
    T: tl.constexpr, H: tl.constexpr, CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    b, h = pid // H, pid % H
    k = tl.arange(0, 16)
    v = tl.arange(0, 16)
    kv_off = k[:, None] * 16 + v[None, :]
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK
    g_carry = tl.load(GMLast_ptr + pid * 256 + kv_off)

    for reverse_block in range(blocks):
        block = blocks - 1 - reverse_block
        mem = tl.load(MBound_ptr + (pid * blocks + block) * 256 + kv_off)
        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        chunk_len = stop - start

        for step in range(chunk_len):
            t = start + step
            tl.store(MScratch_ptr + (pid * CHUNK + step) * 256 + kv_off, mem)
            off = (b * T + t) * H + h
            al = tl.load(Alpha_ptr + off)
            be = tl.load(Beta_ptr + off)
            k_t = tl.load(K_ptr + off * 16 + k)
            v_t = tl.load(V_ptr + off * 16 + v)
            mem_dec = al * mem
            pred = tl.sum(k_t[:, None] * mem_dec, axis=0)
            delta = be * (v_t - pred)
            mem = mem_dec + k_t[:, None] * delta[None, :]

        for step_rev in range(chunk_len):
            step = chunk_len - 1 - step_rev
            t = start + step
            mem_prev = tl.load(MScratch_ptr + (pid * CHUNK + step) * 256 + kv_off)
            off = (b * T + t) * H + h
            al = tl.load(Alpha_ptr + off)
            be = tl.load(Beta_ptr + off)
            k_t = tl.load(K_ptr + off * 16 + k)
            q_t = tl.load(Q_ptr + off * 16 + k)
            v_t = tl.load(V_ptr + off * 16 + v)
            go_t = tl.load(GO_ptr + off * 16 + v)

            mem_dec = al * mem_prev
            pred = tl.sum(k_t[:, None] * mem_dec, axis=0)
            err = v_t - pred
            delta = be * err
            mem_new = mem_dec + k_t[:, None] * delta[None, :]

            # Readout happens AFTER delta update: o = sum_k q[k] * mem_new[k, v]
            gq_t = tl.sum(mem_new * go_t[None, :], axis=1)
            tl.store(GQ_ptr + off * 16 + k, gq_t)
            g_mem_new = g_carry + q_t[:, None] * go_t[None, :]

            # mem_new = mem_dec + k_t[:, None] * delta[None, :]
            g_delta = tl.sum(k_t[:, None] * g_mem_new, axis=0)
            g_be = tl.sum(g_delta * err, axis=0)
            tl.store(GBeta_ptr + off, g_be)

            g_err = be * g_delta
            tl.store(GV_ptr + off * 16 + v, g_err)

            gk_t = tl.sum(g_mem_new * delta[None, :], axis=1) - tl.sum(mem_dec * g_err[None, :], axis=1)
            tl.store(GK_ptr + off * 16 + k, gk_t)

            g_mem_dec = g_mem_new - k_t[:, None] * g_err[None, :]
            tl.store(GAlpha_ptr + off, tl.sum(g_mem_dec * mem_prev))
            g_carry = al * g_mem_dec

    tl.store(GMInit_ptr + pid * 256 + kv_off, g_carry)


class _TritonGDNFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, k, q, v, alpha, beta, M_init):
        B, T, H, D = k.shape
        CHUNK = 16
        blocks = (T + CHUNK - 1) // CHUNK
        N_BH = B * H
        k_c, q_c, v_c = k.float().contiguous(), q.float().contiguous(), v.float().contiguous()
        al_c, be_c = alpha.float().contiguous(), beta.float().contiguous()
        mi_c = M_init.float().contiguous()
        O = torch.empty_like(v_c)
        M_last = torch.empty_like(mi_c)
        need_grad = any(ctx.needs_input_grad)
        m_bound = torch.empty((N_BH, blocks, D, D), dtype=torch.float32, device=k.device) if need_grad else k_c.new_empty(0)
        _gdn_fwd_kernel[(N_BH,)](
            k_c, q_c, v_c, al_c, be_c, mi_c, O, M_last, m_bound,
            T=T, H=H, CHUNK=CHUNK, SAVE_HIST=need_grad, num_warps=2,
        )
        ctx.meta = (B, T, H, D, CHUNK)
        ctx.save_for_backward(k_c, q_c, v_c, al_c, be_c, m_bound)
        return O, M_last

    @staticmethod
    def backward(ctx: Any, go, gml):
        B, T, H, D, CHUNK = ctx.meta
        k_c, q_c, v_c, al_c, be_c, m_bound = ctx.saved_tensors
        N_BH = B * H
        go_c = torch.zeros_like(v_c) if go is None else go.float().contiguous()
        gml_c = torch.zeros((B, H, D, D), dtype=torch.float32, device=k_c.device) if gml is None else gml.float().contiguous()
        scratch = torch.empty((N_BH, CHUNK, D, D), dtype=torch.float32, device=k_c.device)
        gk, gq, gv = torch.empty_like(k_c), torch.empty_like(q_c), torch.empty_like(v_c)
        gal, gbe = torch.empty_like(al_c), torch.empty_like(be_c)
        gmi = torch.empty((B, H, D, D), dtype=torch.float32, device=k_c.device)
        _gdn_bwd_kernel[(N_BH,)](
            k_c, q_c, v_c, al_c, be_c, m_bound, scratch,
            go_c, gml_c, gk, gq, gv, gal, gbe, gmi,
            T=T, H=H, CHUNK=CHUNK, num_warps=1,
        )
        return gk, gq, gv, gal, gbe, gmi


class FastShortConv(nn.Module):
    """Exact drop-in replacement for ortho_bench.sota_baselines_v2.ShortConv using F.conv1d."""

    def __init__(self, channels: int):
        super().__init__()
        self.history_shape = (channels, 3)
        self.conv = nn.Conv1d(channels, channels, 4, groups=channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.conv.weight.to(x.dtype)
        b = self.conv.bias.to(x.dtype) if self.conv.bias is not None else None
        y = F.conv1d(F.pad(x.transpose(1, 2), (3, 0)), w, b, groups=x.shape[-1])
        return F.silu(y.transpose(1, 2))


class FastGatedDeltaNetBlock(nn.Module):
    def __init__(self, config: Config):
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
            beta = b_raw.sigmoid()
            m_init = torch.zeros((B, self.heads, self.size, self.size), dtype=torch.float32, device=x.device)
            read, _ = _TritonGDNFn.apply(k_f, q_f, v.float(), alpha, beta, m_init)
        read_n = self.read_norm(read.to(x.dtype)).flatten(-2)
        x = x + self.output(read_n * F.silu(self.gate(h)))
        return x + self.ff(self.ff_norm(x))


class FastGatedDeltaNetAdapter(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.width = config.width
        self.blocks = nn.ModuleList(FastGatedDeltaNetBlock(config) for _ in range(config.depth))

    def state_bytes(self) -> int:
        return sum(b.state_bytes() for b in self.blocks)

    def forward(self, x: torch.Tensor):
        for b in self.blocks:
            x = b(x)
        return x, ()


# ==============================================================================
# 2. Fast Mamba2 (Chunkwise SSD, chunk=64, exact parity with sota_baselines_v2.Mamba2)
# ==============================================================================


class FastMamba2Block(nn.Module):
    def __init__(self, config: Config, chunk_size: int = 64):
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
        # Reshape into [B, N, C, ...]
        sig_c = signal_p.view(B, N, C, self.heads, self.size)
        b_c = b_p.view(B, N, C, self.order)
        c_c = c_p.view(B, N, C, self.order)
        dt_c = F.softplus(dt_p.float().view(B, N, C, self.heads) + self.dt_bias.float())

        with torch.autocast(x.device.type, enabled=False):
            g = -dt_c * self.a_log.float().exp()  # <= 0
            L = torch.cumsum(g, dim=2)            # [B, N, C, H]
            # Intra-chunk decay matrix: [B, N, H, C, C]
            L_diff = (L.permute(0, 1, 3, 2).unsqueeze(-1) - L.permute(0, 1, 3, 2).unsqueeze(-2))
            dec_intra = L_diff.masked_fill(~self.tril, -1e9).exp() * self.tril

        # Intra-chunk: cb [B, N, C, C], Y_intra [B, N, C, H, D]
        cb = torch.matmul(c_c, b_c.transpose(-1, -2)).unsqueeze(2)  # [B, N, 1, C, C]
        K = dec_intra * cb.float()                                  # [B, N, H, C, C]
        U = (dt_c.unsqueeze(-1) * sig_c.float())                    # [B, N, C, H, D]
        Y_intra = torch.matmul(K.to(sig_c.dtype), U.permute(0, 1, 3, 2, 4).to(sig_c.dtype)).permute(0, 1, 3, 2, 4)

        # Inter-chunk state scan over only N chunks (e.g., 16 for T=1024)
        with torch.autocast(x.device.type, enabled=False):
            scale_b = (L[:, :, -1:, :] - L).exp().unsqueeze(-1)     # [B, N, C, H, 1]
            U_scaled = (U * scale_b).to(b_c.dtype)
            # M_intra: [B, N, H, D, order]
            M_intra = torch.matmul(U_scaled.permute(0, 1, 3, 4, 2), b_c.unsqueeze(2)).float()
            state_decay = L[:, :, -1].exp()                         # [B, N, H]
            mem = torch.zeros((B, self.heads, self.size, self.order), dtype=torch.float32, device=x.device)
            prev_mems = []
            for n in range(N):
                prev_mems.append(mem)
                mem = mem * state_decay[:, n, :, None, None] + M_intra[:, n]
            M_prev = torch.stack(prev_mems, dim=1)                  # [B, N, H, D, order]
            scale_q = L.exp().unsqueeze(-1)                         # [B, N, C, H, 1]

        # Y_inter: [B, N, C, H, D]
        Y_inter = torch.matmul(c_c.unsqueeze(2), M_prev.to(c_c.dtype).transpose(-1, -2)).permute(0, 1, 3, 2, 4)
        Y_inter = Y_inter.float() * scale_q

        read = (Y_intra.float() + Y_inter).reshape(B, T + pad, self.heads, self.size)[:, :T]
        read = read + signal_h.float() * self.skip.float()[None, None, :, None]
        out = self.read_norm(read.to(x.dtype).flatten(-2)) * F.silu(gate)
        return x + self.output(out)


class FastMamba2Adapter(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.width = config.width
        self.blocks = nn.ModuleList(FastMamba2Block(config) for _ in range(config.depth))

    def state_bytes(self) -> int:
        return sum(b.state_bytes() for b in self.blocks)

    def forward(self, x: torch.Tensor):
        for b in self.blocks:
            x = b(x)
        return x, ()


# ==============================================================================
# 3. YaRN-RoPE (Exact NTK-by-parts + mscale over PrefillSotaAdapter)
# ==============================================================================


class PrefillYaRNAdapter(PrefillSotaAdapter):
    def __init__(self, config: Config, train_context: int = TRAIN_CONTEXT, alpha: float = 1.0, beta: float = 32.0):
        super().__init__(config)
        self.train_context = train_context
        self.alpha = alpha
        self.beta = beta
        self.size = config.width // config.heads

    def _yarn_cos_sin(self, steps: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, float]:
        if steps <= self.train_context:
            return self.cos[:steps], self.sin[:steps], 1.0
        scale = float(steps) / float(self.train_context)
        base_inv = self.blocks[0].inv_freq.float()  # [size // 2]
        wavelengths = 2.0 * math.pi / base_inv
        r = float(self.train_context) / wavelengths
        gamma = ((r - self.alpha) / (self.beta - self.alpha)).clamp(0.0, 1.0)
        inv_freq = (1.0 - gamma) * (base_inv / scale) + gamma * base_inv
        t = torch.arange(steps, device=device, dtype=torch.float32)[:, None]
        angles = t * inv_freq
        mscale = 0.1 * math.log(scale) + 1.0
        return angles.cos(), angles.sin(), mscale

    def forward(self, inputs: torch.Tensor):
        batch, steps, width = inputs.shape
        cos, sin, mscale = self._yarn_cos_sin(steps, inputs.device)
        cache = []
        for block in self.blocks:
            query, key, value = block.qkv(block.norm(inputs)).view(
                batch, steps, 3, block.heads, block.size,
            ).unbind(2)
            query = self.rotate(block.q_norm(query).transpose(1, 2), cos, sin).to(value.dtype)
            key = self.rotate(block.k_norm(key).transpose(1, 2), cos, sin).to(value.dtype)
            if mscale != 1.0:
                query = query * mscale
                key = key * mscale
            value = value.transpose(1, 2).contiguous()
            output = F.scaled_dot_product_attention(query, key, value, is_causal=True)
            inputs = inputs + block.output(output.transpose(1, 2).reshape(batch, steps, width))
            inputs = inputs + block.ff(block.ff_norm(inputs))
            cache.extend((key, value))
        return inputs, tuple(cache)


# ==============================================================================
# 4. Unit tests + Parameter Matching + Guard & Training
# ==============================================================================


def protected_snapshot():
    rows = {}
    for folder in PROTECTED_DIRS:
        base = RESEARCH / folder
        for file in sorted(base.rglob("*")):
            if file.is_file():
                st = file.stat()
                with file.open("rb") as f:
                    dig = hashlib.file_digest(f, "sha256").hexdigest()
                rows[file.relative_to(RESEARCH).as_posix()] = (st.st_size, st.st_mtime_ns, dig)
    return rows


def run_unit_tests() -> dict[str, float]:
    torch.manual_seed(202612079)
    # 1. Mamba2 parity against ortho_bench.sota_baselines_v2.Mamba2
    cfg_m = Config(128, 1, 256, 4)
    ref_m = RefMamba2Block(cfg_m, 256).cuda().eval()
    fast_m = FastMamba2Block(cfg_m, chunk_size=64).cuda().eval()
    fast_m.load_state_dict(ref_m.state_dict(), strict=False)
    xm = torch.randn(2, 192, 128, device="cuda")
    with torch.no_grad():
        st_m = (torch.zeros(2, 4, 64, 16, device="cuda"), torch.zeros(2, 288, 3, device="cuda"))
        y_ref_m, _ = ref_m(xm, st_m, torch.zeros(2, 192, dtype=torch.bool, device="cuda"))
        y_fast_m = fast_m(xm)
    mamba_err = (y_fast_m - y_ref_m).abs().max().item()
    assert mamba_err <= 2e-3, f"Mamba2 parity err={mamba_err}"

    # 2. GatedDeltaNet parity (fwd + bwd) against ortho_bench.sota_baselines_v2.GatedDeltaNet
    cfg_g = Config(128, 1, 256, 8)
    ref_g = RefGatedDeltaNetBlock(cfg_g, 256).cuda()
    fast_g = FastGatedDeltaNetBlock(cfg_g).cuda()
    fast_g.load_state_dict(ref_g.state_dict())
    xg_ref = torch.randn(2, 64, 128, device="cuda", requires_grad=True)
    xg_fast = xg_ref.detach().clone().requires_grad_(True)
    st_g = (torch.zeros(2, 8, 16, 16, device="cuda"), torch.zeros(2, 384, 3, device="cuda"))
    yg_ref, _ = ref_g(xg_ref, st_g, torch.zeros(2, 64, dtype=torch.bool, device="cuda"))
    yg_fast = fast_g(xg_fast)
    gdn_fwd_err = (yg_fast - yg_ref).abs().max().item()
    w_loss = torch.randn_like(yg_ref)
    g_ref_all = torch.autograd.grad((yg_ref * w_loss).sum(), (xg_ref, *ref_g.parameters()))
    g_fast_all = torch.autograd.grad((yg_fast * w_loss).sum(), (xg_fast, *fast_g.parameters()))
    gdn_grad_err = max((a - b).abs().max().item() for a, b in zip(g_fast_all, g_ref_all, strict=True))
    assert gdn_fwd_err <= 1e-4 and gdn_grad_err <= 2e-4, (gdn_fwd_err, gdn_grad_err)

    # 3. YaRN-RoPE exact identity parity at T=1024 vs PrefillSotaAdapter
    cfg_y = Config(128, 2, 256, 8)
    ref_y = PrefillSotaAdapter(cfg_y).cuda().eval()
    fast_y = PrefillYaRNAdapter(cfg_y, train_context=1024).cuda().eval()
    fast_y.load_state_dict(ref_y.state_dict())
    xy = torch.randn(1, 1024, 128, device="cuda")
    with torch.no_grad():
        yy_ref, _ = ref_y(xy)
        yy_fast, _ = fast_y(xy)
        cos_2k, _, ms_2k = fast_y._yarn_cos_sin(2048, xy.device)
    yarn_t1024_err = (yy_fast - yy_ref).abs().max().item()
    assert yarn_t1024_err <= 1e-5, f"YaRN T=1024 err={yarn_t1024_err}"
    assert abs(ms_2k - (0.1 * math.log(2.0) + 1.0)) < 1e-6 and cos_2k.shape[0] == 2048

    return dict(
        mamba2_fp32_max_abs=mamba_err,
        gdn_fp32_fwd_max_abs=gdn_fwd_err,
        gdn_fp32_grad_max_abs=gdn_grad_err,
        yarn_t1024_max_abs=yarn_t1024_err,
        yarn_t2048_mscale=ms_2k,
    )


def build_model(family: str, inner: int, heads: int) -> SeqClassifierLM:
    if family == MAMBA2_NAME:
        adapter = FastMamba2Adapter(Config(WIDTH_50M, LAYERS_50M, inner, heads))
    elif family == GDN_NAME:
        adapter = FastGatedDeltaNetAdapter(Config(WIDTH_50M, LAYERS_50M, inner, heads))
    elif family == YARN_NAME:
        adapter = PrefillYaRNAdapter(Config(WIDTH_50M, LAYERS_50M, inner, heads))
    elif family == NF_V8_NAME:
        adapter = StreamAdapter(NeuroFieldV8Backbone(
            width=WIDTH_50M, inner=inner, layers=LAYERS_50M, assoc_heads=heads, slot_heads=4,
        ))
    else:
        raise ValueError(family)
    return SeqClassifierLM(adapter, VOCAB, VOCAB)


def plan_50m() -> dict[str, dict[str, Any]]:
    configs = {}
    for family in FAMILIES:
        heads = 16 if family == MAMBA2_NAME else 40
        step = heads if family == MAMBA2_NAME else 1
        if family == MAMBA2_NAME:
            with torch.device("meta"):
                best = None
                for inn in range(heads, 3200, step):
                    cnt = param_count(build_model(family, inn, heads))
                    err = abs(cnt - TARGET_50M)
                    if best is None or err < best[0]:
                        best = (err, inn, cnt)
                _, inner, count = best
        else:
            inner, count = choose_inner(lambda inn: build_model(family, inn, heads), TARGET_50M)
        frac = (count - TARGET_50M) / TARGET_50M
        require(abs(frac) <= 0.005, f"50M param mismatch for {family}: {count:,} ({frac:+.4%})")
        configs[family] = dict(
            scale="50M",
            family=family,
            target=TARGET_50M,
            width=WIDTH_50M,
            layers=LAYERS_50M,
            heads=heads,
            inner=inner,
            parameters=count,
            target_error_fraction=frac,
            lr=LR_50M,
            micro_batch=8,
        )
    return configs


def model_state_bytes(model: SeqClassifierLM, context: int) -> int:
    bb = model.backbone
    if isinstance(bb, PrefillYaRNAdapter):
        return 2 * len(bb.blocks) * context * bb.width * torch.bfloat16.itemsize
    if isinstance(bb, StreamAdapter):
        return sum(t.numel() * t.element_size() for t in bb.core.initial(1, "meta"))
    return bb.state_bytes()


def run_step(model, opt, inputs, targets, micro_batch, lr):
    opt.zero_grad(set_to_none=True)
    set_lr(opt, lr)
    loss = torch.zeros((), device="cuda")
    for tok, tgt in zip(inputs.split(micro_batch), targets.split(micro_batch), strict=True):
        with autocast():
            part = F.cross_entropy(model(tok).flatten(0, 1), tgt.flatten()) * (tok.size(0) / inputs.size(0))
        part.backward()
        loss += part.detach()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss


def measure_guard(config: dict[str, Any], data: torch.Tensor, starts: torch.Tensor, offsets: torch.Tensor, micro_batch: int) -> dict[str, Any]:
    torch.manual_seed(0)
    model = build_model(config["family"], config["inner"], config["heads"]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.01, fused=True)
    timings, peak = [], 0.0
    for idx in range(GUARD_WARMUP + GUARD_STEPS):
        x, y = train_batch(data, starts[idx], offsets)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        loss = run_step(model, opt, x, y, micro_batch, config["lr"] * lr_factor(idx, STEPS, WARMUP))
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        require(math.isfinite(loss.item()), f"Nonfinite guard loss in {config['family']}")
        if idx >= GUARD_WARMUP:
            timings.append(ms)
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**20)
    mean_ms = sum(timings) / len(timings)
    st_bytes = model_state_bytes(model, TRAIN_CONTEXT)
    del model, opt
    torch.cuda.empty_cache()
    return dict(
        family=config["family"],
        parameters=config["parameters"],
        inner=config["inner"],
        heads=config["heads"],
        micro_batch=micro_batch,
        ms_per_step=mean_ms,
        samples_ms=timings,
        peak_mib=peak,
        state_bytes_T1024=st_bytes,
        est_2k_hours=mean_ms * STEPS / 1000.0 / 3600.0,
    )


def evaluate_50m(model: SeqClassifierLM, data: torch.Tensor, split: str, context: int, length: int | None = None) -> dict[str, Any]:
    model.eval()
    start, end = SPLITS[split]
    size = end - start if length is None else length
    batch = 8192 // context
    windows = math.ceil(size / context)
    targets = data[start:start + size].long()
    inputs = F.pad(targets[:-1], (1, 0))
    padding = windows * context - size
    inputs = F.pad(inputs, (0, padding)).view(windows, context)
    targets = F.pad(targets, (0, padding), value=-100).view(windows, context)
    losses = torch.empty_like(targets, dtype=torch.float32)

    @torch.inference_mode()
    def _run():
        def score(tok, exp, dst):
            lf = F.cross_entropy(model(tok).flatten(0, 1), exp.flatten(), reduction="none")
            dst.copy_(lf.view_as(dst))

        with attention_backend(model), autocast():
            score(inputs[:batch], targets[:batch], losses[:batch])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for chunks in zip(inputs.split(batch), targets.split(batch), losses.split(batch), strict=True):
                score(*chunks)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / 2**20
        return elapsed, peak

    elapsed, peak = _run()
    bpb = losses.sum(dtype=torch.float64).item() / (size * math.log(2.0))
    row = dict(
        bytes=size, windows=windows, batch_size=batch, bpb=bpb,
        ms_per_window=1000.0 * elapsed / windows, tokens_per_sec=size / elapsed,
        peak_mib=peak, state_bytes=model_state_bytes(model, context),
    )
    if split == "test" and context == TRAIN_CONTEXT and size > PREFIX:
        row["same_prefix_bpb"] = losses.flatten()[:PREFIX].sum(dtype=torch.float64).item() / (PREFIX * math.log(2.0))
    return row


def atomic_write(path: Path, obj: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(dir=HERE, prefix=".tmp_", delete=False, mode="w", encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard-only", action="store_true")
    parser.add_argument("--families", nargs="*", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--micro-batch", type=int, default=8)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    before = protected_snapshot()

    ut = run_unit_tests()
    print(f"[guard] Unit tests PASS: {ut}", flush=True)
    configs = plan_50m()
    for fam in FAMILIES:
        c = configs[fam]
        print(f"[plan] {fam:<16} params={c['parameters']:,} ({c['target_error_fraction']:+.4%}) inner={c['inner']} heads={c['heads']}", flush=True)

    raw, corpus_info = corpus()
    data = torch.frombuffer(raw, dtype=torch.uint8).cuda()
    starts = batch_stream().cuda()
    offsets = torch.arange(TRAIN_CONTEXT, device="cuda")

    if args.guard_only:
        guard = {}
        for fam in args.families:
            res = measure_guard(configs[fam], data, starts, offsets, args.micro_batch)
            guard[fam] = res
            print(
                f"[guard] {fam:<16} | {res['ms_per_step']:.1f} ms/step | peak={res['peak_mib']:.1f} MiB | "
                f"est_2k={res['est_2k_hours']:.2f}h | state={res['state_bytes_T1024']:,} B",
                flush=True,
            )
        after = protected_snapshot()
        report = dict(
            status="completed",
            device=torch.cuda.get_device_name(0),
            unit_tests=ut,
            configs=configs,
            guard=guard,
            corpus=corpus_info,
            protocol=protocol(starts.cpu()),
            protected_count=len(before),
            protected_all_unchanged=(before == after),
        )
        atomic_write(GUARD_JSON, report)
        print(f"Saved {GUARD_JSON} | protected_all_unchanged={report['protected_all_unchanged']}", flush=True)
        return

    # Full training mode (for Stage 2)
    report = json.loads(RESULTS_JSON.read_text()) if RESULTS_JSON.exists() else dict(trials={}, configs=configs, corpus=corpus_info)
    for fam in args.families:
        cfg = dict(configs[fam], micro_batch=args.micro_batch)
        torch.manual_seed(0)
        model = build_model(fam, cfg["inner"], cfg["heads"]).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01, fused=True)
        ckpt = Path(f"/tmp/nfv8_50m_{fam.replace(' ', '_')}.pt")
        best_bpb, best_step, history = math.inf, None, []
        loss_sum = torch.zeros((), device="cuda")
        t0 = time.perf_counter()
        try:
            for step, pos in enumerate(starts, 1):
                model.train()
                x, y = train_batch(data, pos, offsets)
                with attention_backend(model):
                    loss_sum += run_step(model, opt, x, y, cfg["micro_batch"], cfg["lr"] * lr_factor(step - 1, STEPS, WARMUP))
                if step % 100 == 0:
                    tl_val = loss_sum.item() / 100.0
                    loss_sum.zero_()
                    print(f"50M {fam} {step}/{STEPS}: train bpb={tl_val / math.log(2):.5f}", flush=True)
                if step in VALID_STEPS:
                    val = evaluate_50m(model, data, "valid", TRAIN_CONTEXT)
                    history.append(dict(step=step, valid_bpb=val["bpb"], bytes=val["bytes"]))
                    if val["bpb"] < best_bpb:
                        best_bpb, best_step = val["bpb"], step
                        torch.save(model.state_dict(), ckpt)
                    print(f"50M {fam} {step}: valid bpb={val['bpb']:.5f}", flush=True)
            del opt
            model.zero_grad(set_to_none=True)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            test = {}
            for ctx in EVAL_CONTEXTS:
                row = evaluate_50m(model, data, "test", ctx, length=None if ctx == TRAIN_CONTEXT else PREFIX)
                row["test_bpb"] = row.pop("bpb")
                test[str(ctx)] = row
                print(f"50M {fam} test T={ctx}: bpb={row['test_bpb']:.5f}", flush=True)
            report["trials"][fam] = dict(
                config=cfg, steps=STEPS, best_valid_step=best_step, best_valid_bpb=best_bpb,
                validation=history, test=test, elapsed_seconds=time.perf_counter() - t0,
            )
            atomic_write(RESULTS_JSON, report)
        finally:
            ckpt.unlink(missing_ok=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
