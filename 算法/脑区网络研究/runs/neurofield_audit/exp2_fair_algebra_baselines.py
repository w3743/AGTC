"""Experiment 2: Fair algebra baselines (GatedDeltaNet-NegEig & DeltaProduct-nh4) on Parity & A4.

Uses official OrthoBench Parity (budget 163k) and A4 (budget 168k) protocols with 3 seeds (0, 1, 2).
Strictly read-only with respect to all protected directories.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, stdev
import time
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl

from .common import RESEARCH, atomic_write_json, protected_snapshot, setup_n1x
from runs.neurofield_v1 import run_suite as v1  # noqa: E402
from ortho_bench.sota_baselines_v2 import Config, SwiGLU, clear_rows, initial_decay_rates, inverse_softplus, rms  # noqa: E402

TRACK = v1.TRACK
OUT = Path(__file__).with_name("exp2_fair_algebra_baselines_results.json")
SEEDS = (0, 1, 2)
TASKS_BUDGETS = {
    "Parity": {"inputs": 2, "outputs": 2, "budget": 163_000, "lr": 0.003, "lengths": (32, 64, 128, 256), "low": 0.5},
    "A4": {"inputs": 12, "outputs": 12, "budget": 168_000, "lr": 0.003, "lengths": (32, 64, 128), "low": 1.0 / 12.0},
}


# ------------------------------------------------------------------------------
# Reset-aware ShortConv & Triton GatedDeltaNet (d=16, beta in (0, 2))
# ------------------------------------------------------------------------------


class ResetShortConv(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.history_shape = (channels, 3)
        self.conv = nn.Conv1d(channels, channels, 4, groups=channels)

    def forward(self, x: torch.Tensor, history: torch.Tensor, reset: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        if reset is None:
            tape = torch.cat((history.to(x.dtype), x.transpose(1, 2)), dim=-1)
            new_hist = tape[:, :, -3:].contiguous()
            w = self.conv.weight.to(x.dtype)
            b = self.conv.bias.to(x.dtype) if self.conv.bias is not None else None
            y = F.conv1d(tape, w, b, groups=x.shape[-1]).transpose(1, 2)
            return F.silu(y), new_hist
        # Exact reset-aware causal conv
        B, T, C = x.shape
        xf = x.float()
        tape = torch.cat((history.float().transpose(1, 2), xf), dim=1)  # [B, 3+T, C]
        window = tape.unfold(1, 4, 1)  # [B, T, C, 4]
        cut = F.pad(reset.bool(), (2, 0))
        recent = cut[:, 2:]
        previous = recent | cut[:, 1:-1]
        cut_mask = torch.stack((previous | cut[:, :-2], previous, recent), dim=-1)  # [B, T, 3]
        window = window.masked_fill(F.pad(cut_mask, (0, 1)).unsqueeze(-2), 0.0)
        new_hist = tape[:, -3:].transpose(1, 2).contiguous()
        new_hist = new_hist.masked_fill(F.pad(cut_mask[:, -1, 1:], (0, 1)).unsqueeze(-2), 0.0)
        w = self.conv.weight[:, 0].float()
        b = self.conv.bias.float() if self.conv.bias is not None else 0.0
        y = F.silu((window * w).sum(-1) + b)
        return y.to(x.dtype), new_hist.to(x.dtype)


@triton.jit
def _gdn_rst_fwd(
    K_ptr, Q_ptr, V_ptr, Alpha_ptr, Beta_ptr, Rst_ptr, MInit_ptr, O_ptr, MLast_ptr, MBound_ptr,
    T: tl.constexpr, H: tl.constexpr, CHUNK: tl.constexpr, SAVE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    b, h = pid // H, pid % H
    k = tl.arange(0, 16)
    v = tl.arange(0, 16)
    kv_off = k[:, None] * 16 + v[None, :]
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK
    mem = tl.load(MInit_ptr + pid * 256 + kv_off)

    for block in range(blocks):
        if SAVE_HIST:
            tl.store(MBound_ptr + (pid * blocks + block) * 256 + kv_off, mem)
        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        for t in range(start, stop):
            off = (b * T + t) * H + h
            cut = tl.load(Rst_ptr + b * T + t) != 0
            al = tl.load(Alpha_ptr + off)
            be = tl.load(Beta_ptr + off)
            k_t = tl.load(K_ptr + off * 16 + k)
            q_t = tl.load(Q_ptr + off * 16 + k)
            v_t = tl.load(V_ptr + off * 16 + v)

            mem_dec = tl.where(cut, 0.0, al * mem)
            pred = tl.sum(k_t[:, None] * mem_dec, axis=0)
            delta = be * (v_t - pred)
            mem = mem_dec + k_t[:, None] * delta[None, :]
            o_t = tl.sum(q_t[:, None] * mem, axis=0)
            tl.store(O_ptr + off * 16 + v, o_t)
    tl.store(MLast_ptr + pid * 256 + kv_off, mem)


@triton.jit
def _gdn_rst_bwd(
    K_ptr, Q_ptr, V_ptr, Alpha_ptr, Beta_ptr, Rst_ptr, MBound_ptr, MScratch_ptr,
    GO_ptr, GMLast_ptr, GK_ptr, GQ_ptr, GV_ptr, GAlpha_ptr, GBeta_ptr, GMInit_ptr,
    T: tl.constexpr, H: tl.constexpr, CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    b, h = pid // H, pid % H
    k = tl.arange(0, 16)
    v = tl.arange(0, 16)
    kv_off = k[:, None] * 16 + v[None, :]
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK
    g_mem = tl.load(GMLast_ptr + pid * 256 + kv_off)

    for b_idx in range(blocks):
        block = blocks - 1 - b_idx
        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        mem = tl.load(MBound_ptr + (pid * blocks + block) * 256 + kv_off)
        for t in range(start, stop):
            tl.store(MScratch_ptr + (pid * CHUNK + (t - start)) * 256 + kv_off, mem)
            off = (b * T + t) * H + h
            cut = tl.load(Rst_ptr + b * T + t) != 0
            al = tl.load(Alpha_ptr + off)
            be = tl.load(Beta_ptr + off)
            k_t = tl.load(K_ptr + off * 16 + k)
            v_t = tl.load(V_ptr + off * 16 + v)
            mem_dec = tl.where(cut, 0.0, al * mem)
            pred = tl.sum(k_t[:, None] * mem_dec, axis=0)
            mem = mem_dec + k_t[:, None] * (be * (v_t - pred))[None, :]

        for rev in range(CHUNK):
            t = stop - 1 - rev
            if t >= start:
                off = (b * T + t) * H + h
                cut = tl.load(Rst_ptr + b * T + t) != 0
                mem_prev = tl.load(MScratch_ptr + (pid * CHUNK + (t - start)) * 256 + kv_off)
                al = tl.load(Alpha_ptr + off)
                be = tl.load(Beta_ptr + off)
                k_t = tl.load(K_ptr + off * 16 + k)
                q_t = tl.load(Q_ptr + off * 16 + k)
                v_t = tl.load(V_ptr + off * 16 + v)
                go_t = tl.load(GO_ptr + off * 16 + v)

                mem_dec = tl.where(cut, 0.0, al * mem_prev)
                pred = tl.sum(k_t[:, None] * mem_dec, axis=0)
                diff = v_t - pred
                mem_curr = mem_dec + k_t[:, None] * (be * diff)[None, :]

                g_q = tl.sum(mem_curr * go_t[None, :], axis=1)
                tl.store(GQ_ptr + off * 16 + k, g_q)
                g_m_curr = g_mem + q_t[:, None] * go_t[None, :]

                g_k_write = tl.sum(g_m_curr * (be * diff)[None, :], axis=1)
                g_delta = tl.sum(k_t[:, None] * g_m_curr, axis=0)
                g_be = tl.sum(g_delta * diff)
                g_v = be * g_delta
                g_pred = -be * g_delta
                g_k_pred = tl.sum(mem_dec * g_pred[None, :], axis=1)
                g_m_dec = g_m_curr + k_t[:, None] * g_pred[None, :]
                g_al = tl.where(cut, 0.0, tl.sum(g_m_dec * mem_prev))
                g_mem = tl.where(cut, 0.0, al * g_m_dec)

                tl.store(GK_ptr + off * 16 + k, g_k_write + g_k_pred)
                tl.store(GV_ptr + off * 16 + v, g_v)
                tl.store(GAlpha_ptr + off, g_al)
                tl.store(GBeta_ptr + off, g_be)
    tl.store(GMInit_ptr + pid * 256 + kv_off, g_mem)


class _TritonGDNRstFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, q, v, alpha, beta, reset, M_init):
        B, T, H, D = k.shape
        CHUNK = 8
        blocks = (T + CHUNK - 1) // CHUNK
        k_c, q_c, v_c = k.float().contiguous(), q.float().contiguous(), v.float().contiguous()
        al_c, be_c = alpha.float().contiguous(), beta.float().contiguous()
        rst_c = reset.to(torch.int32).contiguous()
        m_c = M_init.float().contiguous()
        o = torch.empty_like(v_c)
        m_last = torch.empty((B, H, D, D), dtype=torch.float32, device=k.device)
        save_hist = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        m_bound = torch.empty((B * H, blocks, D, D), dtype=torch.float32, device=k.device) if save_hist else torch.empty((1,), dtype=torch.float32, device=k.device)
        _gdn_rst_fwd[(B * H,)](k_c, q_c, v_c, al_c, be_c, rst_c, m_c, o, m_last, m_bound, T=T, H=H, CHUNK=CHUNK, SAVE_HIST=save_hist, num_warps=1, enable_fp_fusion=False)
        ctx.save_for_backward(k_c, q_c, v_c, al_c, be_c, rst_c, m_bound)
        ctx.CHUNK = CHUNK
        return o, m_last

    @staticmethod
    def backward(ctx, go, gml):
        k_c, q_c, v_c, al_c, be_c, rst_c, m_bound = ctx.saved_tensors
        B, T, H, D = k_c.shape
        CHUNK = ctx.CHUNK
        go_c = go.float().contiguous()
        gml_c = gml.float().contiguous() if gml is not None else torch.zeros((B, H, D, D), dtype=torch.float32, device=k_c.device)
        scratch = torch.empty((B * H, CHUNK, D, D), dtype=torch.float32, device=k_c.device)
        gk, gq, gv = torch.empty_like(k_c), torch.empty_like(q_c), torch.empty_like(v_c)
        gal, gbe = torch.empty_like(al_c), torch.empty_like(be_c)
        gmi = torch.empty((B, H, D, D), dtype=torch.float32, device=k_c.device)
        _gdn_rst_bwd[(B * H,)](k_c, q_c, v_c, al_c, be_c, rst_c, m_bound, scratch, go_c, gml_c, gk, gq, gv, gal, gbe, gmi, T=T, H=H, CHUNK=CHUNK, num_warps=1, enable_fp_fusion=False)
        return gk, gq, gv, gal, gbe, None, gmi


# ------------------------------------------------------------------------------
# Triton 8x8 Reset-aware Affine Scan for DeltaProduct(n_h=4, size=8)
# ------------------------------------------------------------------------------


@triton.jit
def _m8(a, b, i):
    row, col = i // 8 * 8, i % 8
    v = tl.gather(a, row, 0) * tl.gather(b, col, 0)
    for k in tl.static_range(1, 8):
        v += tl.gather(a, row + k, 0) * tl.gather(b, col + 8 * k, 0)
    return v


@triton.jit(do_not_specialize=["T"])
def _dp8_rst_scan(A, B, Rst, M0, Y, DY, DA, DB, DM0, T, H: tl.constexpr, BACKWARD: tl.constexpr):
    pid = tl.program_id(0)
    b, h = pid // H, pid % H
    i = tl.arange(0, 64)
    it = i % 8 * 8 + i // 8
    if BACKWARD:
        ds = tl.full((64,), 0.0, tl.float32)
        for k in range(T):
            t = T - 1 - k
            off = ((b * T + t) * H + h) * 64
            cut = tl.load(Rst + b * T + t) != 0
            ds += tl.load(DY + off + i)
            if t == 0:
                prev_t = tl.load(M0 + pid * 64 + it)
            else:
                prev_t = tl.load(Y + off - H * 64 + it)
            prev_t = tl.where(cut, 0.0, prev_t)
            tl.store(DA + off + i, _m8(ds, prev_t, i))
            tl.store(DB + off + i, ds)
            at_T = tl.load(A + off + it)
            ds = tl.where(cut, 0.0, _m8(at_T, ds, i))
        tl.store(DM0 + pid * 64 + i, ds)
    else:
        st = tl.load(M0 + pid * 64 + i)
        for t in range(T):
            off = ((b * T + t) * H + h) * 64
            cut = tl.load(Rst + b * T + t) != 0
            st = tl.where(cut, 0.0, st)
            a_t = tl.load(A + off + i)
            b_t = tl.load(B + off + i)
            st = _m8(a_t, st, i) + b_t
            tl.store(Y + off + i, st)


class _TritonDP8RstFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A: torch.Tensor, Bm: torch.Tensor, reset: torch.Tensor, M0: torch.Tensor) -> torch.Tensor:
        A, Bm, M0 = A.contiguous(), Bm.contiguous(), M0.contiguous()
        rst_c = reset.to(torch.int32).contiguous()
        b, t, h = A.shape[:3]
        y = torch.empty_like(A)
        _dp8_rst_scan[(b * h,)](A, Bm, rst_c, M0, y, y, y, y, y, t, h, False, num_warps=2, enable_fp_fusion=False)
        ctx.save_for_backward(A, Bm, rst_c, M0, y)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        A, Bm, rst_c, M0, y = ctx.saved_tensors
        b, t, h = A.shape[:3]
        da, db, dm0 = torch.empty_like(A), torch.empty_like(Bm), torch.empty_like(M0)
        _dp8_rst_scan[(b * h,)](A, Bm, rst_c, M0, y, dy.contiguous(), da, db, dm0, t, h, True, num_warps=2, enable_fp_fusion=False)
        return da, db, None, dm0


# ------------------------------------------------------------------------------
# Fair Algebra Blocks (GatedDeltaNet-NegEig & DeltaProduct-nh4)
# ------------------------------------------------------------------------------


class GatedDeltaNetNegEigBlock(nn.Module):
    """Exact sota_baselines_v2.GatedDeltaNet except beta = 2.0 * sigmoid(...) in (0, 2)."""

    def __init__(self, width: int, inner: int, heads: int = 4) -> None:
        super().__init__()
        self.heads, self.size = heads, width // heads
        assert self.size == 16
        self.norm = rms(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.conv = ResetShortConv(3 * width)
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

    def initial(self, batch: int, device: torch.device, dtype: torch.dtype):
        return (
            torch.zeros((batch, self.heads, self.size, self.size), device=device, dtype=dtype),
            torch.zeros((batch, *self.conv.history_shape), device=device, dtype=dtype),
        )

    def forward(self, x: torch.Tensor, state, reset: torch.Tensor | None, reference: bool = False):
        memory, history = state
        B, T, _ = x.shape
        h = self.norm(x)
        qkv, history = self.conv(self.qkv(h), history, reset)
        q, k, v = qkv.unflatten(-1, (3, self.heads, self.size)).unbind(2)
        rst = torch.zeros((B, T), dtype=torch.bool, device=x.device) if reset is None else reset.bool()
        with torch.autocast(x.device.type, enabled=False):
            qf = F.normalize(q.float(), dim=-1, eps=1e-6)
            kf = F.normalize(k.float(), dim=-1, eps=1e-6)
            vf = v.float()
            a_raw, b_raw = self.gates(h).float().chunk(2, dim=-1)
            alpha = (-self.alpha_log.float().exp() * F.softplus(a_raw)).exp()
            beta = 2.0 * b_raw.sigmoid()
            if reference or not x.is_cuda:
                mem = memory.float()
                reads = []
                for qt, kt, vt, decay, write, cut in zip(*(t.unbind(1) for t in (qf, kf, vf, alpha, beta, rst)), strict=True):
                    mem = clear_rows(mem, cut) * decay[..., None, None]
                    pred = (kt.unsqueeze(-1) * mem).sum(-2)
                    mem = mem + kt.unsqueeze(-1) * (write.unsqueeze(-1) * (vt - pred)).unsqueeze(-2)
                    reads.append((qt.unsqueeze(-1) * mem).sum(-2))
                read = torch.stack(reads, dim=1)
            else:
                read, mem = _TritonGDNRstFn.apply(kf, qf, vf, alpha, beta, rst, memory.float())
        read_n = self.read_norm(read.to(x.dtype)).flatten(-2)
        x = x + self.output(read_n * F.silu(self.gate(h)))
        return x + self.ff(self.ff_norm(x)), (mem.to(x.dtype), history)


class DeltaProductNh4Block(nn.Module):
    """DeltaProduct with n_h=4 sequential Householder updates, d=8, beta in (0, 2)."""

    def __init__(self, width: int, inner: int, heads: int = 6, n_h: int = 4) -> None:
        super().__init__()
        self.width, self.heads, self.size, self.n_h = width, heads, width // heads, n_h
        assert self.size == 8 and width == heads * 8
        self.norm = rms(width)
        self.per_head = 1 + self.size + n_h * (2 * self.size + 1)
        self.proj = nn.Linear(width, heads * self.per_head, bias=True)
        self.conv = ResetShortConv(width)
        with torch.no_grad():
            self.proj.bias.zero_()
            b = self.proj.bias.view(heads, self.per_head)
            b[:, 0] = 3.0  # alpha ~ 0.953
            for r in range(n_h):
                off = 1 + self.size + r * (2 * self.size + 1)
                b[:, off + 2 * self.size] = 0.0  # beta ~ 1.0
        self.gate = nn.Linear(width, width, bias=True)
        with torch.no_grad():
            self.gate.bias.fill_(1.0)
        self.read_norm = rms(self.size)
        self.output = nn.Linear(width, width, bias=False)
        self.ff_norm, self.ff = rms(width), SwiGLU(width, inner)
        self.register_buffer("eye", torch.eye(self.size, dtype=torch.float32), persistent=False)

    def initial(self, batch: int, device: torch.device, dtype: torch.dtype):
        return (
            torch.zeros((batch, self.heads, self.size, self.size), device=device, dtype=dtype),
            torch.zeros((batch, *self.conv.history_shape), device=device, dtype=dtype),
        )

    def forward(self, x: torch.Tensor, state, reset: torch.Tensor | None, reference: bool = False):
        memory, history = state
        B, T, _ = x.shape
        H, d, n_h = self.heads, self.size, self.n_h
        h = self.norm(x)
        hc, history = self.conv(h, history, reset)
        raw = self.proj(hc).view(B, T, H, self.per_head)
        rst = torch.zeros((B, T), dtype=torch.bool, device=x.device) if reset is None else reset.bool()
        with torch.autocast(x.device.type, enabled=False):
            alpha = torch.sigmoid(raw[..., 0].float())
            q = F.normalize(raw[..., 1 : 1 + d].float(), dim=-1, eps=1e-6)
            sub = raw[..., 1 + d :].float().view(B, T, H, n_h, 2 * d + 1)
            k = F.normalize(sub[..., :d], dim=-1, eps=1e-6)
            v = sub[..., d : 2 * d]
            beta = 2.0 * torch.sigmoid(sub[..., 2 * d])
            if reference or not x.is_cuda:
                mem = memory.float()
                reads = []
                for t in range(T):
                    mem = clear_rows(mem, rst[:, t]) * alpha[:, t, :, None, None]
                    for r in range(n_h):
                        kr, vr, br = k[:, t, :, r], v[:, t, :, r], beta[:, t, :, r]
                        proj = torch.einsum("bhk,bhkj->bhj", kr, mem)
                        mem = mem + br[..., None, None] * (vr.unsqueeze(-1) * kr.unsqueeze(-2) - kr.unsqueeze(-1) * proj.unsqueeze(-2))
                    reads.append(torch.einsum("bhij,bhj->bhi", mem, q[:, t]))
                read = torch.stack(reads, dim=1)
            else:
                A = alpha[..., None, None] * self.eye
                Bm = torch.zeros_like(A)
                for r in range(n_h):
                    kr, vr, br = k[..., r, :], v[..., r, :], beta[..., r]
                    kA = torch.einsum("bthk,bthkj->bthj", kr, A)
                    A = A - br[..., None, None] * (kr.unsqueeze(-1) * kA.unsqueeze(-2))
                    kB = torch.einsum("bthk,bthkj->bthj", kr, Bm)
                    Bm = Bm + br[..., None, None] * (vr.unsqueeze(-1) * kr.unsqueeze(-2) - kr.unsqueeze(-1) * kB.unsqueeze(-2))
                M_seq = _TritonDP8RstFn.apply(A, Bm, rst, memory.float())
                read = torch.einsum("bthij,bthj->bthi", M_seq, q)
                mem = M_seq[:, -1]
        read_n = self.read_norm(read.to(x.dtype)).flatten(-2)
        x = x + self.output(read_n * F.silu(self.gate(h)))
        return x + self.ff(self.ff_norm(x)), (mem.to(x.dtype), history)


class FairAlgebraModel(nn.Module):
    def __init__(self, family: str, inputs: int, outputs: int, width: int, depth: int, inner: int, heads: int) -> None:
        super().__init__()
        self.family = family
        self.width = width
        self.input = nn.Embedding(inputs, width)
        cls = GatedDeltaNetNegEigBlock if family == "GatedDeltaNet-NegEig" else DeltaProductNh4Block
        self.blocks = nn.ModuleList(cls(width, inner, heads) for _ in range(depth))
        self.norm = rms(width)
        self.output = nn.Linear(width, outputs)

    def forward(self, tokens: torch.Tensor, select=None, reset: torch.Tensor | None = None, reference: bool = False) -> torch.Tensor:
        x = self.input(tokens)
        B, _, _ = x.shape
        for blk in self.blocks:
            st = blk.initial(B, x.device, x.dtype)
            x, _ = blk(x, st, reset, reference=reference)
        if select is not None:
            x = x[select]
        return self.output(self.norm(x))


def verify_kernels() -> dict[str, Any]:
    results = {}
    for family, width, heads in (("GatedDeltaNet-NegEig", 48, 3), ("DeltaProduct-nh4", 48, 6)):
        torch.manual_seed(20261207)
        blk = (GatedDeltaNetNegEigBlock(width, 64, heads) if family == "GatedDeltaNet-NegEig" else DeltaProductNh4Block(width, 64, heads)).cuda()
        x = torch.randn(3, 19, width, device="cuda", requires_grad=True)
        st = blk.initial(3, x.device, torch.float32)
        st = tuple(t.detach().requires_grad_(True) for t in st)
        rst = torch.zeros(3, 19, device="cuda", dtype=torch.bool)
        rst[0, 5] = True
        rst[1, 0] = True
        rst[1, 12] = True

        y_ref, s_ref = blk(x, st, rst, reference=True)
        y_tri, s_tri = blk(x, st, rst, reference=False)
        fwd_err = max((y_tri - y_ref).abs().max().item(), *( (a - b).abs().max().item() for a, b in zip(s_tri, s_ref)))

        up_y = torch.randn_like(y_ref) / math.sqrt(y_ref.numel())
        up_s = tuple(torch.randn_like(t) / math.sqrt(t.numel()) for t in s_ref)
        targets = (x, *st, *blk.parameters())
        g_ref = torch.autograd.grad((y_ref, *s_ref), targets, (up_y, *up_s))
        g_tri = torch.autograd.grad((y_tri, *s_tri), targets, (up_y, *up_s))
        grad_err = max((a - b).abs().max().item() for a, b in zip(g_tri, g_ref))
        assert fwd_err < 1e-5 and grad_err < 1e-4, f"{family} parity failed: fwd={fwd_err}, grad={grad_err}"
        results[family] = {"fwd_max_abs": fwd_err, "grad_max_abs": grad_err}
    return results


def choose_geometry(family: str, task: str) -> dict[str, Any]:
    spec = TASKS_BUDGETS[task]
    if family == "GatedDeltaNet-NegEig":
        width, depth, heads = (64, 4, 4)
    else:
        width, depth, heads = (48, 4, 6)
    best = None
    with torch.device("meta"):
        for inn in range(16, 400):
            m = FairAlgebraModel(family, spec["inputs"], spec["outputs"], width, depth, inn, heads)
            cnt = sum(p.numel() for p in m.parameters())
            err = abs(cnt - spec["budget"])
            if best is None or err < best[0]:
                best = (err, inn, cnt)
    _, inner, count = best
    frac = (count - spec["budget"]) / spec["budget"]
    assert abs(frac) <= 0.015, f"{family}/{task}: {count} vs {spec['budget']}"
    return {"width": width, "depth": depth, "inner": inner, "heads": heads, "parameters": count, "budget": spec["budget"], "delta_frac": frac}


def run_one_trial(family: str, task: str, seed: int, geom: dict[str, Any]) -> dict[str, Any]:
    spec = TASKS_BUDGETS[task]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()

    model = FairAlgebraModel(family, spec["inputs"], spec["outputs"], geom["width"], geom["depth"], geom["inner"], geom["heads"]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.01, fused=True)
    table = TRACK.multiplication(task, "cuda")
    rng = torch.Generator(device="cuda").manual_seed(seed + 1_500_017)
    val = TRACK.heldout(table, 32, 42_000_017, count=2048)
    positions = torch.arange(32, device="cuda")

    best_val, best_step, best_state = -1.0, 0, None
    history = []
    for step in range(1, TRACK.STEPS + 1):
        model.train()
        x = torch.randint(len(table), (TRACK.BATCH, 32), generator=rng, device="cuda")
        lengths = torch.randint(4, 33, (TRACK.BATCH, 1), generator=rng, device="cuda")
        y = TRACK.products(x, table)
        include = positions < lengths
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            losses = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
            loss = (losses * include).sum() / include.sum()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 200 == 0 or step == TRACK.STEPS:
            loss_val = loss.item()
            if not math.isfinite(loss_val):
                raise FloatingPointError(f"{family}/{task}/s{seed} nonfinite loss={loss_val}")
            model.eval()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                acc = TRACK.accuracy(model, *val)
            if acc >= best_val:
                best_val, best_step = acc, step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history.append({"step": step, "loss": loss_val, "val_acc": acc})
            print(f"  [{family:<20} | {task:<6} | s{seed}] {step:>4}/{TRACK.STEPS} loss={loss_val:.4f} val={acc:.4%}", flush=True)

    assert best_state is not None
    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    model.eval()
    test = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for length in spec["lengths"]:
            hx, hy = TRACK.heldout(table, length, 47_000_013 + length)
            test[f"L{length}"] = TRACK.accuracy(model, hx, hy)
    elapsed = time.monotonic() - started
    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    print(f"[Exp2] DONE {family:<20} | {task:<6} | s{seed} | val={best_val:.4%} | test={test} | {elapsed:.1f}s", flush=True)
    del model, opt, best_state
    torch.cuda.empty_cache()
    return {
        "family": family,
        "task": task,
        "seed": seed,
        "parameters": geom["parameters"],
        "selected_step": best_step,
        "validation_acc": best_val,
        "test": test,
        "elapsed_seconds": elapsed,
        "peak_mib": peak_mib,
        "history": history,
    }


def norm_score(raw: float, low: float, high: float = 1.0) -> float:
    return max(0.0, min(100.0, 100.0 * (raw - low) / (high - low)))


def main() -> None:
    started = time.monotonic()
    runtime = setup_n1x()
    before_count, before_hash = protected_snapshot()

    report: dict[str, Any] = {
        "experiment": "exp2_fair_algebra_baselines",
        "status": "running",
        "runtime": runtime,
        "protected_before": {"count": before_count, "sha256": before_hash},
        "geometries": {},
        "runs": [],
        "summary": {},
    }
    try:
        report["kernel_verification"] = verify_kernels()
        print(f"[Exp2] Kernel verification PASS: {report['kernel_verification']}", flush=True)

        families = ("GatedDeltaNet-NegEig", "DeltaProduct-nh4")
        for fam in families:
            report["geometries"][fam] = {}
            for task in ("Parity", "A4"):
                geom = choose_geometry(fam, task)
                report["geometries"][fam][task] = geom
                print(f"[Exp2] Geometry {fam}/{task}: {geom}", flush=True)

        for fam in families:
            for task in ("Parity", "A4"):
                geom = report["geometries"][fam][task]
                for seed in SEEDS:
                    rec = run_one_trial(fam, task, seed, geom)
                    report["runs"].append(rec)
                    atomic_write_json(OUT, report)

        # Summarize Parity & A4 + hybrid context comparison against summary_v720.json
        v7_sum = json.loads((RESEARCH / "runs" / "neurofield_v7" / "summary_v720.json").read_text(encoding="utf-8"))
        ref_gdn = v7_sum["six_dimension_scores"]["Reference (v6 + SOTA from summary_v6.json)"]["GatedDeltaNet"]["dimensions"]

        for fam in families:
            fam_sum = {}
            for task in ("Parity", "A4"):
                key = f"L{TASKS_BUDGETS[task]['lengths'][-1]}"
                vals = [r["test"][key] for r in report["runs"] if r["family"] == fam and r["task"] == task]
                scores = [norm_score(v, TASKS_BUDGETS[task]["low"]) for v in vals]
                fam_sum[task] = {
                    "metric_key": key,
                    "per_seed_raw": vals,
                    "raw_mean": mean(vals),
                    "raw_std": stdev(vals),
                    "per_seed_score": scores,
                    "score_mean": mean(scores),
                    "score_std": stdev(scores),
                }
            # Note: other 4 dims only measured for standard GDN in sota_baselines_v2; explicitly labeled as hybrid/upper-bound estimate for context
            hybrid_dims = {
                "Parity": fam_sum["Parity"]["score_mean"],
                "A4": fam_sum["A4"]["score_mean"],
                "MQAR-256 (sota_v2 GDN)": ref_gdn["MQAR-256"],
                "Patch-CIFAR-10 (sota_v2 GDN)": ref_gdn["Patch-CIFAR-10"],
                "ETTm1-H96 (sota_v2 GDN)": ref_gdn["ETTm1-H96"],
                "LunarLander-v3 (sota_v2 GDN)": ref_gdn["LunarLander-v3"],
            }
            vals6 = list(hybrid_dims.values())
            fam_sum["pure_measured_2dim_arith_mean"] = 0.5 * (fam_sum["Parity"]["score_mean"] + fam_sum["A4"]["score_mean"])
            fam_sum["hybrid_6dim_arith_mean_with_sota_v2_gdn_other4"] = mean(vals6)
            prod = 1.0
            for v in vals6:
                prod *= max(0.0, v)
            fam_sum["hybrid_6dim_geo_mean_with_sota_v2_gdn_other4"] = prod ** (1.0 / 6.0)
            report["summary"][fam] = fam_sum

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
        print(f"[Exp2] DONE status={report['status']} wall={report['total_wall_seconds']}s protected_unchanged={report['protected_unchanged']}", flush=True)
        if not report["protected_unchanged"]:
            raise RuntimeError("Protected files changed!")


if __name__ == "__main__":
    main()
