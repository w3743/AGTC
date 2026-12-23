"""Core operators for CGM v1:
- Chunked parallel co-moving gauge pullback (SO(4)^4 via unit quaternions, SO(8)^2 via Cayley)
- Single-kernel Triton scan (`triton_cgm_scan`) with chunk-boundary checkpointed analytical backward
  and closed-loop Lie-Observer on SO(4)^4 <= SO(8)^2 <= SO(16)
- Exact FP64/FP32 lab-frame step-by-step reference (`pytorch_cgm_lab_reference`)
- Exact FP64/FP32 co-moving chunked PyTorch reference (`pytorch_cgm_comoving_reference`)
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

from runs.neurofield_v7.cel_core import safe_l2_norm  # noqa: E402

CHUNK_SIZE = 8


# ------------------------------------------------------------------------------
# Quaternion & Lie-algebra helpers (PyTorch, exact in FP32 and FP64)
# ------------------------------------------------------------------------------


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product for [..., 4] quaternions (scalar first)."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack((w, -x, -y, -z), dim=-1)


def quat_pair_to_mat4(l: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """4x4 orthogonal matrix Q corresponding to v -> l * v * conj(r)."""
    lw, lx, ly, lz = l.unbind(-1)
    rw, rx, ry, rz = r.unbind(-1)
    L = torch.stack(
        (
            torch.stack((lw, -lx, -ly, -lz), dim=-1),
            torch.stack((lx, lw, -lz, ly), dim=-1),
            torch.stack((ly, lz, lw, -lx), dim=-1),
            torch.stack((lz, -ly, lx, lw), dim=-1),
        ),
        dim=-2,
    )
    R_conj = torch.stack(
        (
            torch.stack((rw, rx, ry, rz), dim=-1),
            torch.stack((-rx, rw, -rz, ry), dim=-1),
            torch.stack((-ry, rz, rw, -rx), dim=-1),
            torch.stack((-rz, -ry, rx, rw), dim=-1),
        ),
        dim=-2,
    )
    return torch.matmul(L, R_conj)


def exp_axis_angle_quat(omega: torch.Tensor) -> torch.Tensor:
    """Exact quaternion exponential map exp(omega) for [..., 3] axis-angle vectors."""
    sq = omega.square().sum(dim=-1, keepdim=True)
    ang = torch.sqrt(sq.clamp_min(1e-24))
    small = sq < 1e-8
    cos_a = torch.where(small, 1.0 - 0.5 * sq, torch.cos(ang))
    sinc_a = torch.where(small, 1.0 - sq * (1.0 / 6.0) + (sq * sq) * (1.0 / 120.0), torch.sin(ang) / ang)
    return torch.cat((cos_a, sinc_a * omega), dim=-1)


def block_diag_from_4x4(blocks4: torch.Tensor) -> torch.Tensor:
    """Assemble [..., 4, 4, 4] into [..., 16, 16] block-diagonal matrix (vectorized)."""
    lead = blocks4.shape[:-3]
    eye4 = torch.eye(4, dtype=blocks4.dtype, device=blocks4.device)
    return torch.einsum("ab,...brc->...arbc", eye4, blocks4).reshape(*lead, 16, 16)


def block_diag_from_8x8(blocks8: torch.Tensor) -> torch.Tensor:
    """Assemble [..., 2, 8, 8] into [..., 16, 16] block-diagonal matrix (vectorized)."""
    lead = blocks8.shape[:-3]
    eye2 = torch.eye(2, dtype=blocks8.dtype, device=blocks8.device)
    return torch.einsum("ab,...brc->...arbc", eye2, blocks8).reshape(*lead, 16, 16)


def cayley_so8(skew_params: torch.Tensor, tri_r: torch.Tensor, tri_c: torch.Tensor) -> torch.Tensor:
    """Build Q = (I + A)^-1 (I - A) in SO(8) from [..., 28] skew parameters."""
    lead = skew_params.shape[:-1]
    U = skew_params.new_zeros(*lead, 8, 8)
    U[..., tri_r, tri_c] = skew_params
    A = U - U.transpose(-1, -2)
    eye = torch.eye(8, dtype=skew_params.dtype, device=skew_params.device)
    return torch.linalg.solve(eye + A, eye - A)


def _chunk_slices(T: int, s0: int, chunk: int = CHUNK_SIZE) -> list[tuple[int, int, bool]]:
    """Return list of (start, stop, is_obs_boundary) for a sequence of length T starting at s0."""
    if T == 0:
        return []
    slices: list[tuple[int, int, bool]] = []
    pos = 0
    first_len = min(T, chunk - s0)
    slices.append((0, first_len, (s0 + first_len) % chunk == 0))
    pos = first_len
    while pos < T:
        nxt = min(T, pos + chunk)
        slices.append((pos, nxt, (s0 + nxt) % chunk == 0))
        pos = nxt
    return slices


def _prefix_scan_quat_chunk(
    l_c: torch.Tensor,   # [B, L, H, 4, 4]
    r_c: torch.Tensor,   # [B, L, H, 4, 4]
    rst_c: torch.Tensor, # [B, L] bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reset-aware O(log L) parallel prefix scan inside a chunk of length L <= 8."""
    L = l_c.shape[1]
    l_cur = l_c
    r_cur = r_c
    rst_cur = rst_c[:, :, None, None, None]
    shift = 1
    while shift < L:
        l_prev = l_cur[:, :-shift]
        r_prev = r_cur[:, :-shift]
        rst_prev = rst_cur[:, :-shift]
        mask_tail = ~rst_cur[:, shift:]
        l_comb = torch.where(mask_tail, quat_mul(l_cur[:, shift:], l_prev), l_cur[:, shift:])
        r_comb = torch.where(mask_tail, quat_mul(r_cur[:, shift:], r_prev), r_cur[:, shift:])
        rst_comb = rst_cur[:, shift:] | rst_prev
        l_cur = torch.cat((l_cur[:, :shift], l_comb), dim=1)
        r_cur = torch.cat((r_cur[:, :shift], r_comb), dim=1)
        rst_cur = torch.cat((rst_cur[:, :shift], rst_comb), dim=1)
        shift <<= 1
    return l_cur, r_cur


def _prefix_scan_mat8_chunk(
    q_c: torch.Tensor,   # [B, L, H, 2, 8, 8]
    rst_c: torch.Tensor, # [B, L] bool
) -> torch.Tensor:
    """Reset-aware O(log L) parallel prefix scan of 8x8 orthogonal matrices inside a chunk L <= 8."""
    L = q_c.shape[1]
    q_cur = q_c
    rst_cur = rst_c[:, :, None, None, None, None]
    shift = 1
    while shift < L:
        q_prev = q_cur[:, :-shift]
        rst_prev = rst_cur[:, :-shift]
        mask_tail = ~rst_cur[:, shift:]
        q_comb = torch.where(mask_tail, torch.matmul(q_cur[:, shift:], q_prev), q_cur[:, shift:])
        rst_comb = rst_cur[:, shift:] | rst_prev
        q_cur = torch.cat((q_cur[:, :shift], q_comb), dim=1)
        rst_cur = torch.cat((rst_cur[:, :shift], rst_comb), dim=1)
        shift <<= 1
    return q_cur


# ------------------------------------------------------------------------------
# Fused Triton safe_l2_norm (D in {4, 16}, zero intermediate tensor allocation)
# ------------------------------------------------------------------------------


@triton.jit
def _safe_l2_norm_fwd_kernel(X_ptr, Y_ptr, N_ROWS, D: tl.constexpr, BLOCK_R: tl.constexpr, EPS: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tl.arange(0, D)
    mask = r < N_ROWS
    off = r[:, None] * D + c[None, :]
    x = tl.load(X_ptr + off, mask=mask[:, None], other=0.0).to(tl.float32)
    s = tl.max(tl.abs(x), axis=1)
    d = tl.maximum(s, EPS)
    u = x / d[:, None]
    e = EPS / d
    inv = tl.rsqrt(tl.sum(u * u, axis=1) + e * e)
    y = tl.where((s == 0.0)[:, None], 0.0, u * inv[:, None])
    tl.store(Y_ptr + off, y, mask=mask[:, None])


@triton.jit
def _safe_l2_norm_bwd_kernel(X_ptr, Y_ptr, GY_ptr, GX_ptr, N_ROWS, D: tl.constexpr, BLOCK_R: tl.constexpr, EPS: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tl.arange(0, D)
    mask = r < N_ROWS
    off = r[:, None] * D + c[None, :]
    x = tl.load(X_ptr + off, mask=mask[:, None], other=0.0).to(tl.float32)
    y = tl.load(Y_ptr + off, mask=mask[:, None], other=0.0).to(tl.float32)
    gy = tl.load(GY_ptr + off, mask=mask[:, None], other=0.0).to(tl.float32)
    s = tl.max(tl.abs(x), axis=1)
    d = tl.maximum(s, EPS)
    u = x / d[:, None]
    e = EPS / d
    inv = tl.rsqrt(tl.sum(u * u, axis=1) + e * e)
    dot = tl.sum(y * gy, axis=1)
    gx = tl.where((s == 0.0)[:, None], 0.0, (inv / d)[:, None] * (gy - y * dot[:, None]))
    tl.store(GX_ptr + off, gx, mask=mask[:, None])


class _TritonSafeL2NormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        D = x.shape[-1]
        assert D in (4, 8, 16, 32)
        xc = x.float().contiguous()
        n_rows = xc.numel() // D
        y = torch.empty_like(xc)
        BLOCK_R = 64
        grid = ((n_rows + BLOCK_R - 1) // BLOCK_R,)
        with torch.cuda.device_of(xc):
            _safe_l2_norm_fwd_kernel[grid](xc, y, n_rows, D=D, BLOCK_R=BLOCK_R, EPS=eps, num_warps=2)
        ctx.meta = (n_rows, D, BLOCK_R, eps)
        ctx.save_for_backward(xc, y)
        return y

    @staticmethod
    def backward(ctx: Any, gy: torch.Tensor):
        n_rows, D, BLOCK_R, eps = ctx.meta
        xc, y = ctx.saved_tensors
        gyc = gy.float().contiguous()
        gx = torch.empty_like(xc)
        grid = ((n_rows + BLOCK_R - 1) // BLOCK_R,)
        with torch.cuda.device_of(xc):
            _safe_l2_norm_bwd_kernel[grid](xc, y, gyc, gx, n_rows, D=D, BLOCK_R=BLOCK_R, EPS=eps, num_warps=2)
        return gx, None


def fast_safe_l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.is_cuda and x.shape[-1] in (4, 8, 16, 32):
        return _TritonSafeL2NormFn.apply(x, eps)
    return safe_l2_norm(x, eps=eps)


@triton.jit
def _qmul_s(aw, ax, ay, az, bw, bx, by, bz):
    cw = aw * bw - ax * bx - ay * by - az * bz
    cx = aw * bx + ax * bw + ay * bz - az * by
    cy = aw * by - ax * bz + ay * bw + az * bx
    cz = aw * bz + ax * by - ay * bx + az * bw
    return cw, cx, cy, cz


@triton.jit
def _qmul_bwd_s(gcw, gcx, gcy, gcz, aw, ax, ay, az, bw, bx, by, bz):
    gaw = gcw * bw + gcx * bx + gcy * by + gcz * bz
    gax = -gcw * bx + gcx * bw - gcy * bz + gcz * by
    gay = -gcw * by + gcx * bz + gcy * bw - gcz * bx
    gaz = -gcw * bz - gcx * by + gcy * bx + gcz * bw
    gbw = gcw * aw + gcx * ax + gcy * ay + gcz * az
    gbx = -gcw * ax + gcx * aw + gcy * az - gcz * ay
    gby = -gcw * ay - gcx * az + gcy * aw + gcz * ax
    gbz = -gcw * az + gcx * ay - gcy * ax + gcz * aw
    return gaw, gax, gay, gaz, gbw, gbx, gby, gbz


@triton.jit
def _pullback_so4_fwd_kernel(
    K_ptr, Q_ptr, LStep_ptr, RStep_ptr, Reset_ptr,
    KTilde_ptr, QTilde_ptr, QEndT_ptr,
    LCum_ptr, RCum_ptr,
    B: tl.constexpr, T: tl.constexpr, H: tl.constexpr,
    N_CHUNKS: tl.constexpr, S0: tl.constexpr, CHUNK: tl.constexpr,
    TOTAL: tl.constexpr, BLOCK_G: tl.constexpr,
    HAS_RESET: tl.constexpr, SAVE_HIST: tl.constexpr,
):
    gid = tl.program_id(0) * BLOCK_G + tl.arange(0, BLOCK_G)
    valid = gid < TOTAL
    g4 = gid % 4
    tmp = gid // 4
    h = tmp % H
    tmp = tmp // H
    c_idx = tmp % N_CHUNKS
    b = tmp // N_CHUNKS

    start = tl.where(c_idx == 0, 0, (CHUNK - S0) + (c_idx - 1) * CHUNK)
    stop_raw = tl.where(c_idx == 0, CHUNK - S0, start + CHUNK)
    stop = tl.minimum(stop_raw, T)
    # Uniform loop bounds across the CTA by clamping per-thread start/stop? Wait:
    # c_idx can differ across threads in the same CTA ONLY on chunk 0 vs chunk > 0 when S0 > 0.
    # For S0 == 0: ALL chunks have length <= CHUNK! Loop step=0..CHUNK-1 with mask (t < stop)!
    lw = tl.full((BLOCK_G,), 1.0, tl.float32)
    lx = tl.full((BLOCK_G,), 0.0, tl.float32)
    ly = tl.full((BLOCK_G,), 0.0, tl.float32)
    lz = tl.full((BLOCK_G,), 0.0, tl.float32)
    rw = tl.full((BLOCK_G,), 1.0, tl.float32)
    rx = tl.full((BLOCK_G,), 0.0, tl.float32)
    ry = tl.full((BLOCK_G,), 0.0, tl.float32)
    rz = tl.full((BLOCK_G,), 0.0, tl.float32)

    for step in range(CHUNK):
        t = start + step
        in_step = valid & (t < stop)
        off4 = (((b * T + tl.minimum(t, T - 1)) * H + h) * 4 + g4) * 4
        ls_w = tl.load(LStep_ptr + off4 + 0, mask=in_step, other=1.0)
        ls_x = tl.load(LStep_ptr + off4 + 1, mask=in_step, other=0.0)
        ls_y = tl.load(LStep_ptr + off4 + 2, mask=in_step, other=0.0)
        ls_z = tl.load(LStep_ptr + off4 + 3, mask=in_step, other=0.0)
        rs_w = tl.load(RStep_ptr + off4 + 0, mask=in_step, other=1.0)
        rs_x = tl.load(RStep_ptr + off4 + 1, mask=in_step, other=0.0)
        rs_y = tl.load(RStep_ptr + off4 + 2, mask=in_step, other=0.0)
        rs_z = tl.load(RStep_ptr + off4 + 3, mask=in_step, other=0.0)

        if HAS_RESET:
            rst = tl.load(Reset_ptr + b * T + tl.minimum(t, T - 1), mask=in_step, other=0.0) > 0.5
        else:
            rst = tl.full((BLOCK_G,), False, tl.int1)

        is_first = (step == 0) | rst
        nlw, nlx, nly, nlz = _qmul_s(ls_w, ls_x, ls_y, ls_z, lw, lx, ly, lz)
        nrw, nrx, nry, nrz = _qmul_s(rs_w, rs_x, rs_y, rs_z, rw, rx, ry, rz)
        lw = tl.where(in_step, tl.where(is_first, ls_w, nlw), lw)
        lx = tl.where(in_step, tl.where(is_first, ls_x, nlx), lx)
        ly = tl.where(in_step, tl.where(is_first, ls_y, nly), ly)
        lz = tl.where(in_step, tl.where(is_first, ls_z, nlz), lz)
        rw = tl.where(in_step, tl.where(is_first, rs_w, nrw), rw)
        rx = tl.where(in_step, tl.where(is_first, rs_x, nrx), rx)
        ry = tl.where(in_step, tl.where(is_first, rs_y, nry), ry)
        rz = tl.where(in_step, tl.where(is_first, rs_z, nrz), rz)

        if SAVE_HIST:
            tl.store(LCum_ptr + off4 + 0, lw, mask=in_step)
            tl.store(LCum_ptr + off4 + 1, lx, mask=in_step)
            tl.store(LCum_ptr + off4 + 2, ly, mask=in_step)
            tl.store(LCum_ptr + off4 + 3, lz, mask=in_step)
            tl.store(RCum_ptr + off4 + 0, rw, mask=in_step)
            tl.store(RCum_ptr + off4 + 1, rx, mask=in_step)
            tl.store(RCum_ptr + off4 + 2, ry, mask=in_step)
            tl.store(RCum_ptr + off4 + 3, rz, mask=in_step)

        kw = tl.load(K_ptr + off4 + 0, mask=in_step, other=0.0)
        kx = tl.load(K_ptr + off4 + 1, mask=in_step, other=0.0)
        ky = tl.load(K_ptr + off4 + 2, mask=in_step, other=0.0)
        kz = tl.load(K_ptr + off4 + 3, mask=in_step, other=0.0)
        qw = tl.load(Q_ptr + off4 + 0, mask=in_step, other=0.0)
        qx = tl.load(Q_ptr + off4 + 1, mask=in_step, other=0.0)
        qy = tl.load(Q_ptr + off4 + 2, mask=in_step, other=0.0)
        qz = tl.load(Q_ptr + off4 + 3, mask=in_step, other=0.0)

        mkw, mkx, mky, mkz = _qmul_s(lw, -lx, -ly, -lz, kw, kx, ky, kz)
        ktw, ktx, kty, ktz = _qmul_s(mkw, mkx, mky, mkz, rw, rx, ry, rz)
        tl.store(KTilde_ptr + off4 + 0, ktw, mask=in_step)
        tl.store(KTilde_ptr + off4 + 1, ktx, mask=in_step)
        tl.store(KTilde_ptr + off4 + 2, kty, mask=in_step)
        tl.store(KTilde_ptr + off4 + 3, ktz, mask=in_step)

        mqw, mqx, mqy, mqz = _qmul_s(lw, -lx, -ly, -lz, qw, qx, qy, qz)
        qtw, qtx, qty, qtz = _qmul_s(mqw, mqx, mqy, mqz, rw, rx, ry, rz)
        tl.store(QTilde_ptr + off4 + 0, qtw, mask=in_step)
        tl.store(QTilde_ptr + off4 + 1, qtx, mask=in_step)
        tl.store(QTilde_ptr + off4 + 2, qty, mask=in_step)
        tl.store(QTilde_ptr + off4 + 3, qtz, mask=in_step)

    # Store 16 entries of Q_end^T = R_conj^T @ L^T for all BLOCK_G blocks in parallel
    q_base = ((b * N_CHUNKS + c_idx) * H + h) * 256 + (g4 * 4) * 16 + (g4 * 4)
    # Q_end = L @ R_conj; Q_end^T[i, j] = (R_conj^T @ L^T)[i, j] = sum_k R_conj[k, i] * L[j, k]
    # L rows: l0=(lw,-lx,-ly,-lz), l1=(lx,lw,-lz,ly), l2=(ly,lz,lw,-lx), l3=(lz,-ly,lx,lw)
    # R cols (rows of R_conj^T):
    #   r0=(rw,-rx,-ry,-rz), r1=(rx,rw,rz,-ry), r2=(ry,-rz,rw,rx), r3=(rz,ry,-rx,rw)
    tl.store(QEndT_ptr + q_base + 0 * 16 + 0, rw * lw + rx * lx + ry * ly + rz * lz, mask=valid)
    tl.store(QEndT_ptr + q_base + 0 * 16 + 1, rw * lx - rx * lw + ry * lz - rz * ly, mask=valid)
    tl.store(QEndT_ptr + q_base + 0 * 16 + 2, rw * ly - rx * lz - ry * lw + rz * lx, mask=valid)
    tl.store(QEndT_ptr + q_base + 0 * 16 + 3, rw * lz + rx * ly - ry * lx - rz * lw, mask=valid)

    tl.store(QEndT_ptr + q_base + 1 * 16 + 0, rx * lw - rw * lx - rz * ly + ry * lz, mask=valid)
    tl.store(QEndT_ptr + q_base + 1 * 16 + 1, rx * lx + rw * lw - rz * lz - ry * ly, mask=valid)
    tl.store(QEndT_ptr + q_base + 1 * 16 + 2, rx * ly + rw * lz + rz * lw + ry * lx, mask=valid)
    tl.store(QEndT_ptr + q_base + 1 * 16 + 3, rx * lz - rw * ly + rz * lx - ry * lw, mask=valid)

    tl.store(QEndT_ptr + q_base + 2 * 16 + 0, ry * lw + rz * lx - rw * ly - rx * lz, mask=valid)
    tl.store(QEndT_ptr + q_base + 2 * 16 + 1, ry * lx - rz * lw - rw * lz + rx * ly, mask=valid)
    tl.store(QEndT_ptr + q_base + 2 * 16 + 2, ry * ly - rz * lz + rw * lw - rx * lx, mask=valid)
    tl.store(QEndT_ptr + q_base + 2 * 16 + 3, ry * lz + rz * ly + rw * lx + rx * lw, mask=valid)

    tl.store(QEndT_ptr + q_base + 3 * 16 + 0, rz * lw - ry * lx + rx * ly - rw * lz, mask=valid)
    tl.store(QEndT_ptr + q_base + 3 * 16 + 1, rz * lx + ry * lw + rx * lz + rw * ly, mask=valid)
    tl.store(QEndT_ptr + q_base + 3 * 16 + 2, rz * ly + ry * lz - rx * lw - rw * lx, mask=valid)
    tl.store(QEndT_ptr + q_base + 3 * 16 + 3, rz * lz - ry * ly - rx * lx + rw * lw, mask=valid)


@triton.jit
def _pullback_so4_bwd_kernel(
    K_ptr, Q_ptr, LStep_ptr, RStep_ptr, Reset_ptr, LCum_ptr, RCum_ptr,
    GKTilde_ptr, GQTilde_ptr, GQEndT_ptr,
    GK_ptr, GQ_ptr, GLStep_ptr, GRStep_ptr,
    B: tl.constexpr, T: tl.constexpr, H: tl.constexpr,
    N_CHUNKS: tl.constexpr, S0: tl.constexpr, CHUNK: tl.constexpr,
    TOTAL: tl.constexpr, BLOCK_G: tl.constexpr,
    HAS_RESET: tl.constexpr,
):
    gid = tl.program_id(0) * BLOCK_G + tl.arange(0, BLOCK_G)
    valid = gid < TOTAL
    g4 = gid % 4
    tmp = gid // 4
    h = tmp % H
    tmp = tmp // H
    c_idx = tmp % N_CHUNKS
    b = tmp // N_CHUNKS

    start = tl.where(c_idx == 0, 0, (CHUNK - S0) + (c_idx - 1) * CHUNK)
    stop_raw = tl.where(c_idx == 0, CHUNK - S0, start + CHUNK)
    stop = tl.minimum(stop_raw, T)
    chunk_len = stop - start

    off_end = (((b * T + (stop - 1)) * H + h) * 4 + g4) * 4
    lw_e = tl.load(LCum_ptr + off_end + 0, mask=valid, other=1.0)
    lx_e = tl.load(LCum_ptr + off_end + 1, mask=valid, other=0.0)
    ly_e = tl.load(LCum_ptr + off_end + 2, mask=valid, other=0.0)
    lz_e = tl.load(LCum_ptr + off_end + 3, mask=valid, other=0.0)
    rw_e = tl.load(RCum_ptr + off_end + 0, mask=valid, other=1.0)
    rx_e = tl.load(RCum_ptr + off_end + 1, mask=valid, other=0.0)
    ry_e = tl.load(RCum_ptr + off_end + 2, mask=valid, other=0.0)
    rz_e = tl.load(RCum_ptr + off_end + 3, mask=valid, other=0.0)

    q_base = ((b * N_CHUNKS + c_idx) * H + h) * 256 + (g4 * 4) * 16 + (g4 * 4)
    g00 = tl.load(GQEndT_ptr + q_base + 0 * 16 + 0, mask=valid, other=0.0)
    g01 = tl.load(GQEndT_ptr + q_base + 0 * 16 + 1, mask=valid, other=0.0)
    g02 = tl.load(GQEndT_ptr + q_base + 0 * 16 + 2, mask=valid, other=0.0)
    g03 = tl.load(GQEndT_ptr + q_base + 0 * 16 + 3, mask=valid, other=0.0)
    g10 = tl.load(GQEndT_ptr + q_base + 1 * 16 + 0, mask=valid, other=0.0)
    g11 = tl.load(GQEndT_ptr + q_base + 1 * 16 + 1, mask=valid, other=0.0)
    g12 = tl.load(GQEndT_ptr + q_base + 1 * 16 + 2, mask=valid, other=0.0)
    g13 = tl.load(GQEndT_ptr + q_base + 1 * 16 + 3, mask=valid, other=0.0)
    g20 = tl.load(GQEndT_ptr + q_base + 2 * 16 + 0, mask=valid, other=0.0)
    g21 = tl.load(GQEndT_ptr + q_base + 2 * 16 + 1, mask=valid, other=0.0)
    g22 = tl.load(GQEndT_ptr + q_base + 2 * 16 + 2, mask=valid, other=0.0)
    g23 = tl.load(GQEndT_ptr + q_base + 2 * 16 + 3, mask=valid, other=0.0)
    g30 = tl.load(GQEndT_ptr + q_base + 3 * 16 + 0, mask=valid, other=0.0)
    g31 = tl.load(GQEndT_ptr + q_base + 3 * 16 + 1, mask=valid, other=0.0)
    g32 = tl.load(GQEndT_ptr + q_base + 3 * 16 + 2, mask=valid, other=0.0)
    g33 = tl.load(GQEndT_ptr + q_base + 3 * 16 + 3, mask=valid, other=0.0)

    g_lw = (
        g00 * rw_e - g01 * rx_e - g02 * ry_e - g03 * rz_e
        + g10 * rx_e + g11 * rw_e + g12 * rz_e - g13 * ry_e
        + g20 * ry_e - g21 * rz_e + g22 * rw_e + g23 * rx_e
        + g30 * rz_e + g31 * ry_e - g32 * rx_e + g33 * rw_e
    )
    g_lx = (
        g00 * rx_e + g01 * rw_e + g02 * rz_e - g03 * ry_e
        - g10 * rw_e + g11 * rx_e + g12 * ry_e + g13 * rz_e
        + g20 * rz_e + g21 * ry_e - g22 * rx_e + g23 * rw_e
        - g30 * ry_e + g31 * rz_e - g32 * rw_e - g33 * rx_e
    )
    g_ly = (
        g00 * ry_e - g01 * rz_e + g02 * rw_e + g03 * rx_e
        - g10 * rz_e - g11 * ry_e + g12 * rx_e - g13 * rw_e
        - g20 * rw_e + g21 * rx_e + g22 * ry_e + g23 * rz_e
        + g30 * rx_e + g31 * rw_e + g32 * rz_e - g33 * ry_e
    )
    g_lz = (
        g00 * rz_e + g01 * ry_e - g02 * rx_e + g03 * rw_e
        + g10 * ry_e - g11 * rz_e + g12 * rw_e + g13 * rx_e
        - g20 * rx_e - g21 * rw_e - g22 * rz_e + g23 * ry_e
        - g30 * rw_e + g31 * rx_e + g32 * ry_e + g33 * rz_e
    )

    g_rw = (
        g00 * lw_e + g01 * lx_e + g02 * ly_e + g03 * lz_e
        - g10 * lx_e + g11 * lw_e + g12 * lz_e - g13 * ly_e
        - g20 * ly_e - g21 * lz_e + g22 * lw_e + g23 * lx_e
        - g30 * lz_e + g31 * ly_e - g32 * lx_e + g33 * lw_e
    )
    g_rx = (
        g00 * lx_e - g01 * lw_e - g02 * lz_e + g03 * ly_e
        + g10 * lw_e + g11 * lx_e + g12 * ly_e + g13 * lz_e
        - g20 * lz_e + g21 * ly_e - g22 * lx_e + g23 * lw_e
        + g30 * ly_e + g31 * lz_e - g32 * lw_e - g33 * lx_e
    )
    g_ry = (
        g00 * ly_e + g01 * lz_e - g02 * lw_e - g03 * lx_e
        + g10 * lz_e - g11 * ly_e + g12 * lx_e - g13 * lw_e
        + g20 * lw_e + g21 * lx_e + g22 * ly_e + g23 * lz_e
        - g30 * lx_e + g31 * lw_e + g32 * lz_e - g33 * ly_e
    )
    g_rz = (
        g00 * lz_e - g01 * ly_e + g02 * lx_e - g03 * lw_e
        - g10 * ly_e - g11 * lz_e + g12 * lw_e + g13 * lx_e
        + g20 * lx_e - g21 * lw_e - g22 * lz_e + g23 * ly_e
        + g30 * lw_e + g31 * lx_e + g32 * ly_e + g33 * lz_e
    )

    for step_rev in range(CHUNK):
        step = CHUNK - 1 - step_rev
        in_step = valid & (step < chunk_len)
        t = start + step
        t_safe = tl.maximum(tl.minimum(t, T - 1), 0)
        off4 = (((b * T + t_safe) * H + h) * 4 + g4) * 4

        lw = tl.load(LCum_ptr + off4 + 0, mask=in_step, other=1.0)
        lx = tl.load(LCum_ptr + off4 + 1, mask=in_step, other=0.0)
        ly = tl.load(LCum_ptr + off4 + 2, mask=in_step, other=0.0)
        lz = tl.load(LCum_ptr + off4 + 3, mask=in_step, other=0.0)
        rw = tl.load(RCum_ptr + off4 + 0, mask=in_step, other=1.0)
        rx = tl.load(RCum_ptr + off4 + 1, mask=in_step, other=0.0)
        ry = tl.load(RCum_ptr + off4 + 2, mask=in_step, other=0.0)
        rz = tl.load(RCum_ptr + off4 + 3, mask=in_step, other=0.0)

        kw = tl.load(K_ptr + off4 + 0, mask=in_step, other=0.0)
        kx = tl.load(K_ptr + off4 + 1, mask=in_step, other=0.0)
        ky = tl.load(K_ptr + off4 + 2, mask=in_step, other=0.0)
        kz = tl.load(K_ptr + off4 + 3, mask=in_step, other=0.0)
        qw = tl.load(Q_ptr + off4 + 0, mask=in_step, other=0.0)
        qx = tl.load(Q_ptr + off4 + 1, mask=in_step, other=0.0)
        qy = tl.load(Q_ptr + off4 + 2, mask=in_step, other=0.0)
        qz = tl.load(Q_ptr + off4 + 3, mask=in_step, other=0.0)

        gktw = tl.load(GKTilde_ptr + off4 + 0, mask=in_step, other=0.0)
        gktx = tl.load(GKTilde_ptr + off4 + 1, mask=in_step, other=0.0)
        gkty = tl.load(GKTilde_ptr + off4 + 2, mask=in_step, other=0.0)
        gktz = tl.load(GKTilde_ptr + off4 + 3, mask=in_step, other=0.0)
        gqtw = tl.load(GQTilde_ptr + off4 + 0, mask=in_step, other=0.0)
        gqtx = tl.load(GQTilde_ptr + off4 + 1, mask=in_step, other=0.0)
        gqty = tl.load(GQTilde_ptr + off4 + 2, mask=in_step, other=0.0)
        gqtz = tl.load(GQTilde_ptr + off4 + 3, mask=in_step, other=0.0)

        mkw, mkx, mky, mkz = _qmul_s(lw, -lx, -ly, -lz, kw, kx, ky, kz)
        gmkw, gmkx, gmky, gmkz, drw_k, drx_k, dry_k, drz_k = _qmul_bwd_s(
            gktw, gktx, gkty, gktz, mkw, mkx, mky, mkz, rw, rx, ry, rz
        )
        dlw_k, dlx_kn, dly_kn, dlz_kn, gkw, gkx, gky, gkz = _qmul_bwd_s(
            gmkw, gmkx, gmky, gmkz, lw, -lx, -ly, -lz, kw, kx, ky, kz
        )
        tl.store(GK_ptr + off4 + 0, gkw, mask=in_step)
        tl.store(GK_ptr + off4 + 1, gkx, mask=in_step)
        tl.store(GK_ptr + off4 + 2, gky, mask=in_step)
        tl.store(GK_ptr + off4 + 3, gkz, mask=in_step)

        mqw, mqx, mqy, mqz = _qmul_s(lw, -lx, -ly, -lz, qw, qx, qy, qz)
        gmqw, gmqx, gmqy, gmqz, drw_q, drx_q, dry_q, drz_q = _qmul_bwd_s(
            gqtw, gqtx, gqty, gqtz, mqw, mqx, mqy, mqz, rw, rx, ry, rz
        )
        dlw_q, dlx_qn, dly_qn, dlz_qn, gqw, gqx, gqy, gqz = _qmul_bwd_s(
            gmqw, gmqx, gmqy, gmqz, lw, -lx, -ly, -lz, qw, qx, qy, qz
        )
        tl.store(GQ_ptr + off4 + 0, gqw, mask=in_step)
        tl.store(GQ_ptr + off4 + 1, gqx, mask=in_step)
        tl.store(GQ_ptr + off4 + 2, gqy, mask=in_step)
        tl.store(GQ_ptr + off4 + 3, gqz, mask=in_step)

        g_lw = tl.where(in_step, g_lw + dlw_k + dlw_q, g_lw)
        g_lx = tl.where(in_step, g_lx - dlx_kn - dlx_qn, g_lx)
        g_ly = tl.where(in_step, g_ly - dly_kn - dly_qn, g_ly)
        g_lz = tl.where(in_step, g_lz - dlz_kn - dlz_qn, g_lz)
        g_rw = tl.where(in_step, g_rw + drw_k + drw_q, g_rw)
        g_rx = tl.where(in_step, g_rx + drx_k + drx_q, g_rx)
        g_ry = tl.where(in_step, g_ry + dry_k + dry_q, g_ry)
        g_rz = tl.where(in_step, g_rz + drz_k + drz_q, g_rz)

        if HAS_RESET:
            rst = tl.load(Reset_ptr + b * T + t_safe, mask=in_step, other=0.0) > 0.5
        else:
            rst = tl.full((BLOCK_G,), False, tl.int1)

        is_first = (step == 0) | rst
        t_prev = tl.maximum(t_safe - 1, 0)
        off_prev = (((b * T + t_prev) * H + h) * 4 + g4) * 4
        need_prev = in_step & (~is_first)
        lp_w = tl.load(LCum_ptr + off_prev + 0, mask=need_prev, other=1.0)
        lp_x = tl.load(LCum_ptr + off_prev + 1, mask=need_prev, other=0.0)
        lp_y = tl.load(LCum_ptr + off_prev + 2, mask=need_prev, other=0.0)
        lp_z = tl.load(LCum_ptr + off_prev + 3, mask=need_prev, other=0.0)
        rp_w = tl.load(RCum_ptr + off_prev + 0, mask=need_prev, other=1.0)
        rp_x = tl.load(RCum_ptr + off_prev + 1, mask=need_prev, other=0.0)
        rp_y = tl.load(RCum_ptr + off_prev + 2, mask=need_prev, other=0.0)
        rp_z = tl.load(RCum_ptr + off_prev + 3, mask=need_prev, other=0.0)

        ls_w = tl.load(LStep_ptr + off4 + 0, mask=need_prev, other=1.0)
        ls_x = tl.load(LStep_ptr + off4 + 1, mask=need_prev, other=0.0)
        ls_y = tl.load(LStep_ptr + off4 + 2, mask=need_prev, other=0.0)
        ls_z = tl.load(LStep_ptr + off4 + 3, mask=need_prev, other=0.0)
        rs_w = tl.load(RStep_ptr + off4 + 0, mask=need_prev, other=1.0)
        rs_x = tl.load(RStep_ptr + off4 + 1, mask=need_prev, other=0.0)
        rs_y = tl.load(RStep_ptr + off4 + 2, mask=need_prev, other=0.0)
        rs_z = tl.load(RStep_ptr + off4 + 3, mask=need_prev, other=0.0)

        glsw, glsx, glsy, glsz, g_lpw, g_lpx, g_lpy, g_lpz = _qmul_bwd_s(
            g_lw, g_lx, g_ly, g_lz, ls_w, ls_x, ls_y, ls_z, lp_w, lp_x, lp_y, lp_z
        )
        grsw, grsx, grsy, grsz, g_rpw, g_rpx, g_rpy, g_rpz = _qmul_bwd_s(
            g_rw, g_rx, g_ry, g_rz, rs_w, rs_x, rs_y, rs_z, rp_w, rp_x, rp_y, rp_z
        )
        tl.store(GLStep_ptr + off4 + 0, tl.where(is_first, g_lw, glsw), mask=in_step)
        tl.store(GLStep_ptr + off4 + 1, tl.where(is_first, g_lx, glsx), mask=in_step)
        tl.store(GLStep_ptr + off4 + 2, tl.where(is_first, g_ly, glsy), mask=in_step)
        tl.store(GLStep_ptr + off4 + 3, tl.where(is_first, g_lz, glsz), mask=in_step)
        tl.store(GRStep_ptr + off4 + 0, tl.where(is_first, g_rw, grsw), mask=in_step)
        tl.store(GRStep_ptr + off4 + 1, tl.where(is_first, g_rx, grsx), mask=in_step)
        tl.store(GRStep_ptr + off4 + 2, tl.where(is_first, g_ry, grsy), mask=in_step)
        tl.store(GRStep_ptr + off4 + 3, tl.where(is_first, g_rz, grsz), mask=in_step)

        g_lw = tl.where(in_step, tl.where(is_first, 0.0, g_lpw), g_lw)
        g_lx = tl.where(in_step, tl.where(is_first, 0.0, g_lpx), g_lx)
        g_ly = tl.where(in_step, tl.where(is_first, 0.0, g_lpy), g_ly)
        g_lz = tl.where(in_step, tl.where(is_first, 0.0, g_lpz), g_lz)
        g_rw = tl.where(in_step, tl.where(is_first, 0.0, g_rpw), g_rw)
        g_rx = tl.where(in_step, tl.where(is_first, 0.0, g_rpx), g_rx)
        g_ry = tl.where(in_step, tl.where(is_first, 0.0, g_rpy), g_ry)
        g_rz = tl.where(in_step, tl.where(is_first, 0.0, g_rpz), g_rz)


class _TritonPullbackSO4Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, k: torch.Tensor, q: torch.Tensor, l_step: torch.Tensor, r_step: torch.Tensor, reset: torch.Tensor | None, s0: int):
        B, T, H, _ = k.shape
        slices = _chunk_slices(T, s0, CHUNK_SIZE)
        n_chunks = len(slices)
        dev = k.device
        kc = k.float().contiguous()
        qc = q.float().contiguous()
        lc = l_step.float().contiguous()
        rc = r_step.float().contiguous()
        has_reset = reset is not None
        rst = reset.float().contiguous() if has_reset else kc.new_empty(0)

        kt = torch.empty_like(kc)
        qt = torch.empty_like(qc)
        qend_t = torch.zeros((B, n_chunks, H, 16, 16), dtype=torch.float32, device=dev)
        need_grad = any(ctx.needs_input_grad)
        l_cum = torch.empty_like(lc) if need_grad else lc.new_empty(0)
        r_cum = torch.empty_like(rc) if need_grad else rc.new_empty(0)

        total = B * n_chunks * H * 4
        BLOCK_G = 32
        grid = ((total + BLOCK_G - 1) // BLOCK_G,)
        with torch.cuda.device_of(kc):
            _pullback_so4_fwd_kernel[grid](
                kc, qc, lc, rc, rst, kt, qt, qend_t, l_cum, r_cum,
                B=B, T=T, H=H, N_CHUNKS=n_chunks, S0=s0, CHUNK=CHUNK_SIZE,
                TOTAL=total, BLOCK_G=BLOCK_G,
                HAS_RESET=has_reset, SAVE_HIST=need_grad, num_warps=1, enable_fp_fusion=False,
            )
        ctx.meta = (B, T, H, n_chunks, s0, has_reset, total, BLOCK_G)
        ctx.save_for_backward(kc, qc, lc, rc, rst, l_cum, r_cum)
        return kt, qt, qend_t

    @staticmethod
    def backward(ctx: Any, gkt, gqt, gqend_t):
        B, T, H, n_chunks, s0, has_reset, total, BLOCK_G = ctx.meta
        kc, qc, lc, rc, rst, l_cum, r_cum = ctx.saved_tensors
        gkt_c = torch.zeros_like(kc) if gkt is None else gkt.float().contiguous()
        gqt_c = torch.zeros_like(qc) if gqt is None else gqt.float().contiguous()
        gqet_c = torch.zeros((B, n_chunks, H, 16, 16), dtype=torch.float32, device=kc.device) if gqend_t is None else gqend_t.float().contiguous()

        gk = torch.empty_like(kc)
        gq = torch.empty_like(qc)
        gl = torch.empty_like(lc)
        gr = torch.empty_like(rc)
        grid = ((total + BLOCK_G - 1) // BLOCK_G,)
        with torch.cuda.device_of(kc):
            _pullback_so4_bwd_kernel[grid](
                kc, qc, lc, rc, rst, l_cum, r_cum,
                gkt_c, gqt_c, gqet_c,
                gk, gq, gl, gr,
                B=B, T=T, H=H, N_CHUNKS=n_chunks, S0=s0, CHUNK=CHUNK_SIZE,
                TOTAL=total, BLOCK_G=BLOCK_G,
                HAS_RESET=has_reset, num_warps=1, enable_fp_fusion=False,
            )
        return (
            gk if ctx.needs_input_grad[0] else None,
            gq if ctx.needs_input_grad[1] else None,
            gl if ctx.needs_input_grad[2] else None,
            gr if ctx.needs_input_grad[3] else None,
            None,
            None,
        )


def pullback_so4(
    k: torch.Tensor,      # [B, T, H, 16]
    q: torch.Tensor,      # [B, T, H, 16]
    l_step: torch.Tensor, # [B, T, H, 4, 4]
    r_step: torch.Tensor, # [B, T, H, 4, 4]
    reset: torch.Tensor | None,  # [B, T] or None
    s0: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked O(log C) co-moving pullback for SO(4)^4 -> (k_tilde, q_tilde, Q_end_T [B, n_chunks, H, 16, 16])."""
    if k.is_cuda and k.dtype == torch.float32:
        return _TritonPullbackSO4Fn.apply(k, q, l_step, r_step, reset, s0)
    B, T, H, _ = k.shape
    rst_b = (reset > 0.5) if reset is not None else torch.zeros((B, T), dtype=torch.bool, device=k.device)
    slices = _chunk_slices(T, s0, CHUNK_SIZE)
    k_chunks, q_chunks, qend_t_list = [], [], []
    for start, stop, _ in slices:
        lc, rc = _prefix_scan_quat_chunk(l_step[:, start:stop], r_step[:, start:stop], rst_b[:, start:stop])
        lc_bar = quat_conj(lc)
        k_4 = k[:, start:stop].unflatten(-1, (4, 4))
        q_4 = q[:, start:stop].unflatten(-1, (4, 4))
        k_chunks.append(quat_mul(quat_mul(lc_bar, k_4), rc).flatten(-2))
        q_chunks.append(quat_mul(quat_mul(lc_bar, q_4), rc).flatten(-2))
        q_end_4 = quat_pair_to_mat4(lc[:, -1], rc[:, -1])
        qend_t_list.append(block_diag_from_4x4(q_end_4).transpose(-1, -2))
    return torch.cat(k_chunks, dim=1), torch.cat(q_chunks, dim=1), torch.stack(qend_t_list, dim=1)


def pullback_so8(
    k: torch.Tensor,      # [B, T, H, 16]
    q: torch.Tensor,      # [B, T, H, 16]
    Q_step: torch.Tensor, # [B, T, H, 2, 8, 8]
    reset: torch.Tensor | None,  # [B, T] or None
    s0: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked O(log C) co-moving pullback for SO(8)^2 -> (k_tilde, q_tilde, Q_end_T [B, n_chunks, H, 16, 16])."""
    B, T, H, _ = k.shape
    if s0 == 0 and T % CHUNK_SIZE == 0 and T > 0:
        n_chunks = T // CHUNK_SIZE
        q_blk = Q_step.view(B * n_chunks, CHUNK_SIZE, H, 2, 8, 8)
        if reset is None:
            qc = q_blk
            shift = 1
            while shift < CHUNK_SIZE:
                q_comb = torch.matmul(qc[:, shift:], qc[:, :-shift])
                qc = torch.cat((qc[:, :shift], q_comb), dim=1)
                shift <<= 1
        else:
            rst_b = (reset > 0.5).view(B * n_chunks, CHUNK_SIZE)
            qc = _prefix_scan_mat8_chunk(q_blk, rst_b)
        qc_full = qc.view(B, T, H, 2, 8, 8)
        k_2 = k.unflatten(-1, (2, 8)).unsqueeze(-2)
        q_2 = q.unflatten(-1, (2, 8)).unsqueeze(-2)
        k_tilde = torch.matmul(k_2, qc_full).squeeze(-2).flatten(-2)
        q_tilde = torch.matmul(q_2, qc_full).squeeze(-2).flatten(-2)
        q_end_8 = qc.view(B, n_chunks, CHUNK_SIZE, H, 2, 8, 8)[:, :, -1]
        Q_end_T = block_diag_from_8x8(q_end_8).transpose(-1, -2)
        return k_tilde, q_tilde, Q_end_T

    rst_b = (reset > 0.5) if reset is not None else torch.zeros((B, T), dtype=torch.bool, device=k.device)
    slices = _chunk_slices(T, s0, CHUNK_SIZE)
    k_chunks, q_chunks, qend_t_list = [], [], []
    for start, stop, _ in slices:
        qc = _prefix_scan_mat8_chunk(Q_step[:, start:stop], rst_b[:, start:stop])
        k_2 = k[:, start:stop].unflatten(-1, (2, 8)).unsqueeze(-2)
        q_2 = q[:, start:stop].unflatten(-1, (2, 8)).unsqueeze(-2)
        k_chunks.append(torch.matmul(k_2, qc).squeeze(-2).flatten(-2))
        q_chunks.append(torch.matmul(q_2, qc).squeeze(-2).flatten(-2))
        qend_t_list.append(block_diag_from_8x8(qc[:, -1]).transpose(-1, -2))
    return torch.cat(k_chunks, dim=1), torch.cat(q_chunks, dim=1), torch.stack(qend_t_list, dim=1)


# ------------------------------------------------------------------------------
# Exact Lab-Frame & Co-Moving PyTorch References (FP32 / FP64)
# ------------------------------------------------------------------------------


def _apply_observer_torch(
    M_lab: torch.Tensor,     # [B, H, 16, 16]
    h_in: torch.Tensor,      # [B, H, 16]
    y_sum: torch.Tensor,     # [B, H, 16]
    e_sum: torch.Tensor,     # [B, H, 16]
    cnt: torch.Tensor,       # [B] scalar count > 0
    z_c: torch.Tensor,       # [B, H, 16]
    r_gate_c: torch.Tensor,  # [B, H, 16]
    W_h: torch.Tensor,       # [H, 16, 16]
    U_y: torch.Tensor,       # [H, 16, 16]
    U_e: torch.Tensor,       # [H, 16, 16]
    obs_rms_w: torch.Tensor, # [H, 16]
    W_obs_l: torch.Tensor,   # [H, 4, 3, 16]
    W_obs_r: torch.Tensor,   # [H, 4, 3, 16]
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_cnt = (1.0 / cnt.clamp_min(1.0)).view(-1, 1, 1)
    y_bar = y_sum * inv_cnt
    e_bar = e_sum * inv_cnt
    y_norm = y_bar * torch.rsqrt(y_bar.square().mean(dim=-1, keepdim=True) + 1e-6) * obs_rms_w.unsqueeze(0)
    e_norm = e_bar * torch.rsqrt(1.0 + e_bar.square().mean(dim=-1, keepdim=True))

    h_gated = r_gate_c * h_in
    pre_h = (
        torch.einsum("hij,bhj->bhi", W_h, h_gated)
        + torch.einsum("hij,bhj->bhi", U_y, y_norm)
        + torch.einsum("hij,bhj->bhi", U_e, e_norm)
    )
    h_new = (1.0 - z_c) * h_in + z_c * torch.tanh(pre_h)

    om_l = 0.5 * torch.tanh(torch.einsum("hgci,bhi->bhgc", W_obs_l, h_new))
    om_r = 0.5 * torch.tanh(torch.einsum("hgci,bhi->bhgc", W_obs_r, h_new))
    ql = exp_axis_angle_quat(om_l)
    qr = exp_axis_angle_quat(om_r)
    dQ = block_diag_from_4x4(quat_pair_to_mat4(ql, qr))
    M_corr = torch.matmul(M_lab, dQ.transpose(-1, -2))
    return M_corr, h_new


def pytorch_cgm_lab_reference(
    k: torch.Tensor,         # [B, T, H, 16]
    q: torch.Tensor,         # [B, T, H, 16]
    v: torch.Tensor,         # [B, T, H, 16]
    Q_step: torch.Tensor,    # [B, T, H, 16, 16] exact block-diagonal orthogonal step matrix
    alpha_vec: torch.Tensor, # [B, T, H, 16]
    beta: torch.Tensor,      # [B, T, H]
    reset: torch.Tensor,     # [B, T]
    M_init: torch.Tensor,    # [B, H, 16, 16]
    h_init: torch.Tensor,    # [B, H, 16]
    y_sum_init: torch.Tensor,# [B, H, 16]
    e_sum_init: torch.Tensor,# [B, H, 16]
    cnt_init: torch.Tensor,  # [B] int/float
    s0: int,
    enable_observer: bool,
    gamma_h: torch.Tensor | None = None,
    z_all: torch.Tensor | None = None,      # [B, T, H, 16]
    r_gate_all: torch.Tensor | None = None, # [B, T, H, 16]
    W_h: torch.Tensor | None = None,
    U_y: torch.Tensor | None = None,
    U_e: torch.Tensor | None = None,
    obs_rms_w: torch.Tensor | None = None,
    W_obs_l: torch.Tensor | None = None,
    W_obs_r: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Exact dtype-preserving (FP32 / FP64) step-by-step lab-frame reference."""
    B, T, H, _ = k.shape
    M = M_init.clone()
    h = h_init.clone()
    y_sum = y_sum_init.clone()
    e_sum = e_sum_init.clone()
    cnt = cnt_init.to(k.dtype).clone()
    rst_b = reset > 0.5
    outs = []
    for t in range(T):
        rst_t = rst_b[:, t]
        if rst_t.any():
            rm = rst_t.view(B, 1, 1, 1)
            rv = rst_t.view(B, 1, 1)
            M = M.masked_fill(rm, 0.0)
            h = h.masked_fill(rv, 0.0)
            y_sum = y_sum.masked_fill(rv, 0.0)
            e_sum = e_sum.masked_fill(rv, 0.0)
            cnt = cnt.masked_fill(rst_t, 0.0)

        M_rot = torch.matmul(M, Q_step[:, t].transpose(-1, -2))
        M_pre = M_rot * alpha_vec[:, t].unsqueeze(-2)
        k_t = k[:, t]
        q_t = q[:, t]
        v_t = v[:, t]
        pred = torch.einsum("bhij,bhj->bhi", M_pre, k_t)
        err = v_t - pred
        M = M_pre + (beta[:, t].unsqueeze(-1) * err).unsqueeze(-1) * k_t.unsqueeze(-2)
        y_mem = torch.einsum("bhij,bhj->bhi", M, q_t)
        if enable_observer:
            y_out = y_mem + gamma_h.unsqueeze(0) * h
        else:
            y_out = y_mem
        outs.append(y_out)

        y_sum = y_sum + y_mem
        e_sum = e_sum + err
        cnt = cnt + 1.0
        if (s0 + t + 1) % CHUNK_SIZE == 0:
            if enable_observer:
                M, h = _apply_observer_torch(
                    M, h, y_sum, e_sum, cnt,
                    z_all[:, t], r_gate_all[:, t],
                    W_h, U_y, U_e, obs_rms_w, W_obs_l, W_obs_r,
                )
            y_sum = torch.zeros_like(y_sum)
            e_sum = torch.zeros_like(e_sum)
            cnt = torch.zeros_like(cnt)

    s_end = (s0 + T) % CHUNK_SIZE
    y_seq = torch.stack(outs, dim=1) if T > 0 else k.new_empty((B, 0, H, 16))
    return y_seq, M, h, y_sum, e_sum, cnt, s_end


def pytorch_cgm_comoving_reference(
    k_tilde: torch.Tensor,
    q_tilde: torch.Tensor,
    v: torch.Tensor,
    alpha_vec: torch.Tensor,
    beta: torch.Tensor,
    Q_end_T: torch.Tensor,  # [B, n_chunks, H, 16, 16]
    reset: torch.Tensor,
    M_init: torch.Tensor,
    h_init: torch.Tensor,
    y_sum_init: torch.Tensor,
    e_sum_init: torch.Tensor,
    cnt_init: torch.Tensor,
    s0: int,
    enable_observer: bool,
    gamma_h: torch.Tensor | None = None,
    z_c: torch.Tensor | None = None,       # [B, n_chunks, H, 16]
    r_gate_c: torch.Tensor | None = None,  # [B, n_chunks, H, 16]
    W_h: torch.Tensor | None = None,
    U_y: torch.Tensor | None = None,
    U_e: torch.Tensor | None = None,
    obs_rms_w: torch.Tensor | None = None,
    W_obs_l: torch.Tensor | None = None,
    W_obs_r: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Exact PyTorch co-moving chunked reference matching Triton scan semantics."""
    B, T, H, _ = k_tilde.shape
    M = M_init.clone()
    h = h_init.clone()
    y_sum = y_sum_init.clone()
    e_sum = e_sum_init.clone()
    cnt = cnt_init.to(k_tilde.dtype).clone()
    rst_b = reset > 0.5
    slices = _chunk_slices(T, s0, CHUNK_SIZE)
    outs = []
    for c_idx, (start, stop, is_obs) in enumerate(slices):
        for t in range(start, stop):
            rst_t = rst_b[:, t]
            if rst_t.any():
                rm = rst_t.view(B, 1, 1, 1)
                rv = rst_t.view(B, 1, 1)
                M = M.masked_fill(rm, 0.0)
                h = h.masked_fill(rv, 0.0)
                y_sum = y_sum.masked_fill(rv, 0.0)
                e_sum = e_sum.masked_fill(rv, 0.0)
                cnt = cnt.masked_fill(rst_t, 0.0)
            M_pre = M * alpha_vec[:, t].unsqueeze(-2)
            k_t = k_tilde[:, t]
            q_t = q_tilde[:, t]
            v_t = v[:, t]
            pred = torch.einsum("bhij,bhj->bhi", M_pre, k_t)
            err = v_t - pred
            M = M_pre + (beta[:, t].unsqueeze(-1) * err).unsqueeze(-1) * k_t.unsqueeze(-2)
            y_mem = torch.einsum("bhij,bhj->bhi", M, q_t)
            y_out = y_mem + gamma_h.unsqueeze(0) * h if enable_observer else y_mem
            outs.append(y_out)
            y_sum = y_sum + y_mem
            e_sum = e_sum + err
            cnt = cnt + 1.0

        M = torch.matmul(M, Q_end_T[:, c_idx])
        if is_obs:
            if enable_observer:
                M, h = _apply_observer_torch(
                    M, h, y_sum, e_sum, cnt,
                    z_c[:, c_idx], r_gate_c[:, c_idx],
                    W_h, U_y, U_e, obs_rms_w, W_obs_l, W_obs_r,
                )
            y_sum = torch.zeros_like(y_sum)
            e_sum = torch.zeros_like(e_sum)
            cnt = torch.zeros_like(cnt)

    s_end = (s0 + T) % CHUNK_SIZE
    y_seq = torch.stack(outs, dim=1) if T > 0 else k_tilde.new_empty((B, 0, H, 16))
    return y_seq, M, h, y_sum, e_sum, cnt, s_end


# ------------------------------------------------------------------------------
# Single-Kernel Fused Triton Scan (`triton_cgm_scan`)
# ------------------------------------------------------------------------------


@triton.jit
def _quat_right_rot_16(M, w, x, y, z, col_idx, rj, IS_CONJ_R: tl.constexpr):
    """Right-multiply M [16, 16] by block-diagonal 4x4 quaternion matrix transpose.

    If IS_CONJ_R is False: M @ L(w, x, y, z)^T
    If IS_CONJ_R is True:  M @ R_conj(w, x, y, z)^T
    Pass (-x, -y, -z) for the inverse/adjoint rotation!
    """
    if IS_CONJ_R:
        c0 = tl.where(rj == 0, w, tl.where(rj == 1, -x, tl.where(rj == 2, -y, -z)))
        c1 = tl.where(rj == 0, x, tl.where(rj == 1, w, tl.where(rj == 2, z, -y)))
        c2 = tl.where(rj == 0, y, tl.where(rj == 1, -z, tl.where(rj == 2, w, x)))
        c3 = tl.where(rj == 0, z, tl.where(rj == 1, y, tl.where(rj == 2, -x, w)))
    else:
        c0 = tl.where(rj == 0, w, tl.where(rj == 1, x, tl.where(rj == 2, y, z)))
        c1 = tl.where(rj == 0, -x, tl.where(rj == 1, w, tl.where(rj == 2, z, -y)))
        c2 = tl.where(rj == 0, -y, tl.where(rj == 1, -z, tl.where(rj == 2, w, x)))
        c3 = tl.where(rj == 0, -z, tl.where(rj == 1, y, tl.where(rj == 2, -x, w)))
    return (
        c0[None, :] * tl.gather(M, col_idx + 0, 1)
        + c1[None, :] * tl.gather(M, col_idx + 1, 1)
        + c2[None, :] * tl.gather(M, col_idx + 2, 1)
        + c3[None, :] * tl.gather(M, col_idx + 3, 1)
    )


@triton.jit
def _quat_right_rot_param_grad(GOut, M_in, col_idx, rj, IS_CONJ_R: tl.constexpr):
    """Given GOut and M_in for M_out = M_in @ Q(q)^T, compute dL/dq [16] per block."""
    # dL/dQ_{rj, rk} = sum_i GOut_{i, 4b+rj} * M_in_{i, 4b+rk}
    g0 = tl.sum(GOut * tl.gather(M_in, col_idx + 0, 1), axis=0)
    g1 = tl.sum(GOut * tl.gather(M_in, col_idx + 1, 1), axis=0)
    g2 = tl.sum(GOut * tl.gather(M_in, col_idx + 2, 1), axis=0)
    g3 = tl.sum(GOut * tl.gather(M_in, col_idx + 3, 1), axis=0)
    if IS_CONJ_R:
        # c0=(w,-x,-y,-z), c1=(x,w,z,-y), c2=(y,-z,w,x), c3=(z,y,-x,w)
        gw = tl.where(rj == 0, g0, tl.where(rj == 1, g1, tl.where(rj == 2, g2, g3)))
        gx = tl.where(rj == 0, g1, tl.where(rj == 1, -g0, tl.where(rj == 2, -g3, g2)))
        gy = tl.where(rj == 0, g2, tl.where(rj == 1, g3, tl.where(rj == 2, -g0, -g1)))
        gz = tl.where(rj == 0, g3, tl.where(rj == 1, -g2, tl.where(rj == 2, g1, -g0)))
    else:
        # c0=(w,x,y,z), c1=(-x,w,z,-y), c2=(-y,-z,w,x), c3=(-z,y,-x,w)
        gw = tl.where(rj == 0, g0, tl.where(rj == 1, g1, tl.where(rj == 2, g2, g3)))
        gx = tl.where(rj == 0, -g1, tl.where(rj == 1, g0, tl.where(rj == 2, -g3, g2)))
        gy = tl.where(rj == 0, -g2, tl.where(rj == 1, g3, tl.where(rj == 2, g0, -g1)))
        gz = tl.where(rj == 0, -g3, tl.where(rj == 1, -g2, tl.where(rj == 2, g1, g0)))
    # Sum within each 4-element block (columns 4b..4b+3)
    b_idx = (tl.arange(0, 16) // 4) * 4
    # Reshape-free block sum via gather + add:
    gw_b = tl.gather(gw, b_idx, 0) + tl.gather(gw, b_idx + 1, 0) + tl.gather(gw, b_idx + 2, 0) + tl.gather(gw, b_idx + 3, 0)
    gx_b = tl.gather(gx, b_idx, 0) + tl.gather(gx, b_idx + 1, 0) + tl.gather(gx, b_idx + 2, 0) + tl.gather(gx, b_idx + 3, 0)
    gy_b = tl.gather(gy, b_idx, 0) + tl.gather(gy, b_idx + 1, 0) + tl.gather(gy, b_idx + 2, 0) + tl.gather(gy, b_idx + 3, 0)
    gz_b = tl.gather(gz, b_idx, 0) + tl.gather(gz, b_idx + 1, 0) + tl.gather(gz, b_idx + 2, 0) + tl.gather(gz, b_idx + 3, 0)
    return tl.where(rj == 0, gw_b, tl.where(rj == 1, gx_b, tl.where(rj == 2, gy_b, gz_b)))


@triton.jit
def _cgm_fwd_kernel(
    KTilde_ptr, QTilde_ptr, V_ptr, Alpha_ptr, Beta_ptr, QEndT_ptr, Reset_ptr,
    ZC_ptr, RGateC_ptr, Wh_ptr, Uy_ptr, Ue_ptr, ObsRmsW_ptr, WObsL_ptr, WObsR_ptr, GammaH_ptr,
    MInit_ptr, HInit_ptr, YSumInit_ptr, ESumInit_ptr, CntInit_ptr,
    YOut_ptr, MLast_ptr, HLast_ptr, YSumLast_ptr, ESumLast_ptr, CntLast_ptr,
    MBound_ptr, HBound_ptr, YSumBound_ptr, ESumBound_ptr, CntBound_ptr,
    T: tl.constexpr, H: tl.constexpr, N_CHUNKS: tl.constexpr, S0: tl.constexpr, CHUNK: tl.constexpr,
    ENABLE_OBS: tl.constexpr, SAVE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    i = tl.arange(0, 16)
    j = tl.arange(0, 16)
    ij_off = i[:, None] * 16 + j[None, :]
    rj = j % 4
    b_col = (j // 4) * 4
    col_idx = tl.broadcast_to(b_col[None, :], (16, 16))

    m_cur = tl.load(MInit_ptr + pid * 256 + ij_off)
    h_cur = tl.load(HInit_ptr + pid * 16 + i)
    y_sum = tl.load(YSumInit_ptr + pid * 16 + i)
    e_sum = tl.load(ESumInit_ptr + pid * 16 + i)
    cnt = tl.load(CntInit_ptr + b)

    if ENABLE_OBS:
        w_h = tl.load(Wh_ptr + h * 256 + ij_off)
        u_y = tl.load(Uy_ptr + h * 256 + ij_off)
        u_e = tl.load(Ue_ptr + h * 256 + ij_off)
        obs_rms = tl.load(ObsRmsW_ptr + h * 16 + i)
        w_obsl = tl.load(WObsL_ptr + h * 256 + ij_off)
        w_obsr = tl.load(WObsR_ptr + h * 256 + ij_off)
        g_h = tl.load(GammaH_ptr + h * 16 + i)

    for c_idx in range(N_CHUNKS):
        if SAVE_HIST:
            tl.store(MBound_ptr + (pid * N_CHUNKS + c_idx) * 256 + ij_off, m_cur)
            tl.store(HBound_ptr + (pid * N_CHUNKS + c_idx) * 16 + i, h_cur)
            tl.store(YSumBound_ptr + (pid * N_CHUNKS + c_idx) * 16 + i, y_sum)
            tl.store(ESumBound_ptr + (pid * N_CHUNKS + c_idx) * 16 + i, e_sum)
            if h == 0:
                tl.store(CntBound_ptr + b * N_CHUNKS + c_idx, cnt)

        start = 0 if c_idx == 0 else (CHUNK - S0) + (c_idx - 1) * CHUNK
        stop_raw = (CHUNK - S0) if c_idx == 0 else start + CHUNK
        stop = tl.minimum(stop_raw, T)
        is_obs = ((S0 + stop) % CHUNK) == 0

        for t in range(start, stop):
            rst = tl.load(Reset_ptr + b * T + t)
            rst_flag = rst > 0.5
            m_cur = tl.where(rst_flag, 0.0, m_cur)
            h_cur = tl.where(rst_flag, 0.0, h_cur)
            y_sum = tl.where(rst_flag, 0.0, y_sum)
            e_sum = tl.where(rst_flag, 0.0, e_sum)
            cnt = tl.where(rst_flag, 0.0, cnt)

            off = (b * T + t) * H + h
            al_v = tl.load(Alpha_ptr + off * 16 + j)
            be = tl.load(Beta_ptr + off)
            k_t = tl.load(KTilde_ptr + off * 16 + j)
            q_t = tl.load(QTilde_ptr + off * 16 + j)
            v_t = tl.load(V_ptr + off * 16 + i)

            m_pre = m_cur * al_v[None, :]
            pred = tl.sum(m_pre * k_t[None, :], axis=1)
            err = v_t - pred
            m_cur = m_pre + (be * err)[:, None] * k_t[None, :]
            y_mem = tl.sum(m_cur * q_t[None, :], axis=1)
            y_out = y_mem + g_h * h_cur if ENABLE_OBS else y_mem
            tl.store(YOut_ptr + off * 16 + i, y_out)

            y_sum += y_mem
            e_sum += err
            cnt += 1.0

        qend_t = tl.load(QEndT_ptr + ((b * N_CHUNKS + c_idx) * H + h) * 256 + ij_off)
        m_cur = tl.dot(m_cur, qend_t, input_precision="ieee")

        if is_obs:
            if ENABLE_OBS:
                inv_cnt = tl.div_rn(1.0, tl.maximum(cnt, 1.0))
                y_bar = y_sum * inv_cnt
                e_bar = e_sum * inv_cnt
                y_rms = tl.div_rn(1.0, tl.sqrt_rn(tl.sum(y_bar * y_bar) * (1.0 / 16.0) + 1e-6))
                y_norm = y_bar * y_rms * obs_rms
                e_rms = tl.div_rn(1.0, tl.sqrt_rn(1.0 + tl.sum(e_bar * e_bar) * (1.0 / 16.0)))
                e_norm = e_bar * e_rms

                c_off = (b * N_CHUNKS + c_idx) * H + h
                z_v = tl.load(ZC_ptr + c_off * 16 + i)
                r_v = tl.load(RGateC_ptr + c_off * 16 + i)
                h_g = r_v * h_cur
                pre_h = (
                    tl.sum(w_h * h_g[None, :], axis=1)
                    + tl.sum(u_y * y_norm[None, :], axis=1)
                    + tl.sum(u_e * e_norm[None, :], axis=1)
                )
                h_cur = (1.0 - z_v) * h_cur + z_v * libdevice.tanh(pre_h)

                om_l = 0.5 * libdevice.tanh(tl.sum(w_obsl * h_cur[None, :], axis=1))
                om_r = 0.5 * libdevice.tanh(tl.sum(w_obsr * h_cur[None, :], axis=1))
                om_l = tl.where(rj > 0, om_l, 0.0)
                om_r = tl.where(rj > 0, om_r, 0.0)

                sql_v = om_l * om_l
                sqr_v = om_r * om_r
                sql = tl.gather(sql_v, b_col + 1, 0) + tl.gather(sql_v, b_col + 2, 0) + tl.gather(sql_v, b_col + 3, 0)
                sqr = tl.gather(sqr_v, b_col + 1, 0) + tl.gather(sqr_v, b_col + 2, 0) + tl.gather(sqr_v, b_col + 3, 0)
                angl = tl.sqrt_rn(tl.maximum(sql, 1e-24))
                angr = tl.sqrt_rn(tl.maximum(sqr, 1e-24))
                cosl = tl.where(sql < 1e-8, 1.0 - 0.5 * sql, tl.cos(angl))
                cosr = tl.where(sqr < 1e-8, 1.0 - 0.5 * sqr, tl.cos(angr))
                sincl = tl.where(sql < 1e-8, 1.0 - sql * (1.0 / 6.0) + (sql * sql) * (1.0 / 120.0), tl.div_rn(tl.sin(angl), angl))
                sincr = tl.where(sqr < 1e-8, 1.0 - sqr * (1.0 / 6.0) + (sqr * sqr) * (1.0 / 120.0), tl.div_rn(tl.sin(angr), angr))
                ql = tl.where(rj == 0, cosl, sincl * om_l)
                qr = tl.where(rj == 0, cosr, sincr * om_r)

                ql_w = tl.gather(ql, b_col + 0, 0)
                ql_x = tl.gather(ql, b_col + 1, 0)
                ql_y = tl.gather(ql, b_col + 2, 0)
                ql_z = tl.gather(ql, b_col + 3, 0)
                qr_w = tl.gather(qr, b_col + 0, 0)
                qr_x = tl.gather(qr, b_col + 1, 0)
                qr_y = tl.gather(qr, b_col + 2, 0)
                qr_z = tl.gather(qr, b_col + 3, 0)

                m_cur = _quat_right_rot_16(m_cur, ql_w, ql_x, ql_y, ql_z, col_idx, rj, False)
                m_cur = _quat_right_rot_16(m_cur, qr_w, qr_x, qr_y, qr_z, col_idx, rj, True)

            y_sum = tl.full((16,), 0.0, tl.float32)
            e_sum = tl.full((16,), 0.0, tl.float32)
            cnt = 0.0

    tl.store(MLast_ptr + pid * 256 + ij_off, m_cur)
    tl.store(HLast_ptr + pid * 16 + i, h_cur)
    tl.store(YSumLast_ptr + pid * 16 + i, y_sum)
    tl.store(ESumLast_ptr + pid * 16 + i, e_sum)
    if h == 0:
        tl.store(CntLast_ptr + b, cnt)


@triton.jit
def _cgm_bwd_kernel(
    KTilde_ptr, QTilde_ptr, V_ptr, Alpha_ptr, Beta_ptr, QEndT_ptr, Reset_ptr,
    ZC_ptr, RGateC_ptr, Wh_ptr, Uy_ptr, Ue_ptr, ObsRmsW_ptr, WObsL_ptr, WObsR_ptr, GammaH_ptr,
    MBound_ptr, HBound_ptr, YSumBound_ptr, ESumBound_ptr, CntBound_ptr,
    MScratch_ptr,
    GradYOut_ptr, GradMLast_ptr, GradHLast_ptr, GradYSumLast_ptr, GradESumLast_ptr,
    GradKTilde_ptr, GradQTilde_ptr, GradV_ptr, GradAlpha_ptr, GradBeta_ptr, GradQEndT_ptr,
    GradZC_ptr, GradRGateC_ptr, GradWh_ptr, GradUy_ptr, GradUe_ptr, GradObsRmsW_ptr,
    GradWObsL_ptr, GradWObsR_ptr, GradGammaH_ptr,
    GradMInit_ptr, GradHInit_ptr, GradYSumInit_ptr, GradESumInit_ptr,
    T: tl.constexpr, H: tl.constexpr, N_CHUNKS: tl.constexpr, S0: tl.constexpr, CHUNK: tl.constexpr,
    ENABLE_OBS: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    i = tl.arange(0, 16)
    j = tl.arange(0, 16)
    ij_off = i[:, None] * 16 + j[None, :]
    rj = j % 4
    b_col = (j // 4) * 4
    col_idx = tl.broadcast_to(b_col[None, :], (16, 16))

    g_m_carry = tl.load(GradMLast_ptr + pid * 256 + ij_off)
    g_h_carry = tl.load(GradHLast_ptr + pid * 16 + i)
    g_y_sum = tl.load(GradYSumLast_ptr + pid * 16 + i)
    g_e_sum = tl.load(GradESumLast_ptr + pid * 16 + i)

    if ENABLE_OBS:
        w_h = tl.load(Wh_ptr + h * 256 + ij_off)
        u_y = tl.load(Uy_ptr + h * 256 + ij_off)
        u_e = tl.load(Ue_ptr + h * 256 + ij_off)
        obs_rms = tl.load(ObsRmsW_ptr + h * 16 + i)
        w_obsl = tl.load(WObsL_ptr + h * 256 + ij_off)
        w_obsr = tl.load(WObsR_ptr + h * 256 + ij_off)
        g_h_param = tl.load(GammaH_ptr + h * 16 + i)

        g_wh_acc = tl.full((16, 16), 0.0, tl.float32)
        g_uy_acc = tl.full((16, 16), 0.0, tl.float32)
        g_ue_acc = tl.full((16, 16), 0.0, tl.float32)
        g_obsl_acc = tl.full((16, 16), 0.0, tl.float32)
        g_obsr_acc = tl.full((16, 16), 0.0, tl.float32)
        g_rms_acc = tl.full((16,), 0.0, tl.float32)
        g_gam_acc = tl.full((16,), 0.0, tl.float32)

    for rev_c in range(N_CHUNKS):
        c_idx = N_CHUNKS - 1 - rev_c
        m_cur = tl.load(MBound_ptr + (pid * N_CHUNKS + c_idx) * 256 + ij_off)
        h_in = tl.load(HBound_ptr + (pid * N_CHUNKS + c_idx) * 16 + i)
        y_sum = tl.load(YSumBound_ptr + (pid * N_CHUNKS + c_idx) * 16 + i)
        e_sum = tl.load(ESumBound_ptr + (pid * N_CHUNKS + c_idx) * 16 + i)
        cnt = tl.load(CntBound_ptr + b * N_CHUNKS + c_idx)

        start = 0 if c_idx == 0 else (CHUNK - S0) + (c_idx - 1) * CHUNK
        stop_raw = (CHUNK - S0) if c_idx == 0 else start + CHUNK
        stop = tl.minimum(stop_raw, T)
        chunk_len = stop - start
        is_obs = ((S0 + stop) % CHUNK) == 0

        # Replay forward inside chunk, storing M_in(step) in scratch
        first_rst_step = 999
        for step in range(chunk_len):
            t = start + step
            rst = tl.load(Reset_ptr + b * T + t)
            rst_flag = rst > 0.5
            first_rst_step = tl.where(rst_flag & (step < first_rst_step), step, first_rst_step)
            m_cur = tl.where(rst_flag, 0.0, m_cur)
            y_sum = tl.where(rst_flag, 0.0, y_sum)
            e_sum = tl.where(rst_flag, 0.0, e_sum)
            cnt = tl.where(rst_flag, 0.0, cnt)
            tl.store(MScratch_ptr + (pid * CHUNK + step) * 256 + ij_off, m_cur)

            off = (b * T + t) * H + h
            al_v = tl.load(Alpha_ptr + off * 16 + j)
            be = tl.load(Beta_ptr + off)
            k_t = tl.load(KTilde_ptr + off * 16 + j)
            q_t = tl.load(QTilde_ptr + off * 16 + j)
            v_t = tl.load(V_ptr + off * 16 + i)

            m_pre = m_cur * al_v[None, :]
            pred = tl.sum(m_pre * k_t[None, :], axis=1)
            err = v_t - pred
            m_cur = m_pre + (be * err)[:, None] * k_t[None, :]
            y_mem = tl.sum(m_cur * q_t[None, :], axis=1)
            y_sum += y_mem
            e_sum += err
            cnt += 1.0

        m_before_qend = m_cur
        qend_t = tl.load(QEndT_ptr + ((b * N_CHUNKS + c_idx) * H + h) * 256 + ij_off)
        m_lab = tl.dot(m_before_qend, qend_t, input_precision="ieee")
        h_before_obs = tl.where(first_rst_step == 999, h_in, 0.0)

        if is_obs:
            # Inputs from previous step of next chunk cannot cross observer reset of y_sum/e_sum/cnt
            g_y_sum = tl.full((16,), 0.0, tl.float32)
            g_e_sum = tl.full((16,), 0.0, tl.float32)
            if ENABLE_OBS:
                inv_cnt = tl.div_rn(1.0, tl.maximum(cnt, 1.0))
                y_bar = y_sum * inv_cnt
                e_bar = e_sum * inv_cnt
                y_ms = tl.sum(y_bar * y_bar) * (1.0 / 16.0) + 1e-6
                y_rms = tl.div_rn(1.0, tl.sqrt_rn(y_ms))
                y_norm = y_bar * y_rms * obs_rms
                e_ms = 1.0 + tl.sum(e_bar * e_bar) * (1.0 / 16.0)
                e_rms = tl.div_rn(1.0, tl.sqrt_rn(e_ms))
                e_norm = e_bar * e_rms

                c_off = (b * N_CHUNKS + c_idx) * H + h
                z_v = tl.load(ZC_ptr + c_off * 16 + i)
                r_v = tl.load(RGateC_ptr + c_off * 16 + i)
                h_g = r_v * h_before_obs
                pre_h = (
                    tl.sum(w_h * h_g[None, :], axis=1)
                    + tl.sum(u_y * y_norm[None, :], axis=1)
                    + tl.sum(u_e * e_norm[None, :], axis=1)
                )
                cand = libdevice.tanh(pre_h)
                h_new = (1.0 - z_v) * h_before_obs + z_v * cand

                th_l = libdevice.tanh(tl.sum(w_obsl * h_new[None, :], axis=1))
                th_r = libdevice.tanh(tl.sum(w_obsr * h_new[None, :], axis=1))
                om_l = tl.where(rj > 0, 0.5 * th_l, 0.0)
                om_r = tl.where(rj > 0, 0.5 * th_r, 0.0)

                sql_v = om_l * om_l
                sqr_v = om_r * om_r
                sql = tl.gather(sql_v, b_col + 1, 0) + tl.gather(sql_v, b_col + 2, 0) + tl.gather(sql_v, b_col + 3, 0)
                sqr = tl.gather(sqr_v, b_col + 1, 0) + tl.gather(sqr_v, b_col + 2, 0) + tl.gather(sqr_v, b_col + 3, 0)
                angl = tl.sqrt_rn(tl.maximum(sql, 1e-24))
                angr = tl.sqrt_rn(tl.maximum(sqr, 1e-24))
                cosl = tl.where(sql < 1e-8, 1.0 - 0.5 * sql, tl.cos(angl))
                cosr = tl.where(sqr < 1e-8, 1.0 - 0.5 * sqr, tl.cos(angr))
                sincl = tl.where(sql < 1e-8, 1.0 - sql * (1.0 / 6.0) + (sql * sql) * (1.0 / 120.0), tl.div_rn(tl.sin(angl), angl))
                sincr = tl.where(sqr < 1e-8, 1.0 - sqr * (1.0 / 6.0) + (sqr * sqr) * (1.0 / 120.0), tl.div_rn(tl.sin(angr), angr))
                ql = tl.where(rj == 0, cosl, sincl * om_l)
                qr = tl.where(rj == 0, cosr, sincr * om_r)

                ql_w = tl.gather(ql, b_col + 0, 0)
                ql_x = tl.gather(ql, b_col + 1, 0)
                ql_y = tl.gather(ql, b_col + 2, 0)
                ql_z = tl.gather(ql, b_col + 3, 0)
                qr_w = tl.gather(qr, b_col + 0, 0)
                qr_x = tl.gather(qr, b_col + 1, 0)
                qr_y = tl.gather(qr, b_col + 2, 0)
                qr_z = tl.gather(qr, b_col + 3, 0)

                m_mid_l = _quat_right_rot_16(m_lab, ql_w, ql_x, ql_y, ql_z, col_idx, rj, False)

                # Backprop M_corr = m_mid_l @ R_conj(qr)^T
                g_qr = _quat_right_rot_param_grad(g_m_carry, m_mid_l, col_idx, rj, True)
                g_m_mid_l = _quat_right_rot_16(g_m_carry, qr_w, -qr_x, -qr_y, -qr_z, col_idx, rj, True)

                # Backprop m_mid_l = m_lab @ L(ql)^T
                g_ql = _quat_right_rot_param_grad(g_m_mid_l, m_lab, col_idx, rj, False)
                g_m_lab = _quat_right_rot_16(g_m_mid_l, ql_w, -ql_x, -ql_y, -ql_z, col_idx, rj, False)

                # Backprop exp(om) -> g_om_l, g_om_r
                g_ql_w = tl.gather(g_ql, b_col + 0, 0)
                g_qr_w = tl.gather(g_qr, b_col + 0, 0)
                dot_l_v = g_ql * om_l
                dot_r_v = g_qr * om_r
                dot_l = tl.gather(dot_l_v, b_col + 1, 0) + tl.gather(dot_l_v, b_col + 2, 0) + tl.gather(dot_l_v, b_col + 3, 0)
                dot_r = tl.gather(dot_r_v, b_col + 1, 0) + tl.gather(dot_r_v, b_col + 2, 0) + tl.gather(dot_r_v, b_col + 3, 0)
                dsinc_l = tl.where(sql < 1e-6, -(1.0 / 3.0) + sql * (1.0 / 30.0), tl.div_rn(cosl - sincl, sql))
                dsinc_r = tl.where(sqr < 1e-6, -(1.0 / 3.0) + sqr * (1.0 / 30.0), tl.div_rn(cosr - sincr, sqr))
                g_om_l = tl.where(rj > 0, (-sincl * g_ql_w + dsinc_l * dot_l) * om_l + sincl * g_ql, 0.0)
                g_om_r = tl.where(rj > 0, (-sincr * g_qr_w + dsinc_r * dot_r) * om_r + sincr * g_qr, 0.0)

                g_pre_om_l = 0.5 * (1.0 - th_l * th_l) * g_om_l
                g_pre_om_r = 0.5 * (1.0 - th_r * th_r) * g_om_r
                g_obsl_acc += g_pre_om_l[:, None] * h_new[None, :]
                g_obsr_acc += g_pre_om_r[:, None] * h_new[None, :]
                g_h_new = g_h_carry + tl.sum(w_obsl * g_pre_om_l[:, None], axis=0) + tl.sum(w_obsr * g_pre_om_r[:, None], axis=0)

                # Backprop h_new = (1 - z) * h_before + z * cand
                tl.store(GradZC_ptr + c_off * 16 + i, g_h_new * (cand - h_before_obs))
                g_pre_h = g_h_new * z_v * (1.0 - cand * cand)
                g_wh_acc += g_pre_h[:, None] * h_g[None, :]
                g_uy_acc += g_pre_h[:, None] * y_norm[None, :]
                g_ue_acc += g_pre_h[:, None] * e_norm[None, :]

                g_h_g = tl.sum(w_h * g_pre_h[:, None], axis=0)
                tl.store(GradRGateC_ptr + c_off * 16 + i, g_h_g * h_before_obs)
                g_h_carry = g_h_new * (1.0 - z_v) + g_h_g * r_v

                # Backprop y_norm & e_norm
                g_y_norm = tl.sum(u_y * g_pre_h[:, None], axis=0)
                g_e_norm = tl.sum(u_e * g_pre_h[:, None], axis=0)
                g_rms_acc += g_y_norm * y_bar * y_rms
                g_yb_scaled = g_y_norm * obs_rms
                gyb_dot = tl.sum(g_yb_scaled * y_bar)
                g_y_bar = y_rms * (g_yb_scaled - (y_rms * y_rms * (1.0 / 16.0) * gyb_dot) * y_bar)
                g_y_sum = g_y_bar * inv_cnt

                geb_dot = tl.sum(g_e_norm * e_bar)
                g_e_bar = e_rms * (g_e_norm - (e_rms * e_rms * (1.0 / 16.0) * geb_dot) * e_bar)
                g_e_sum = g_e_bar * inv_cnt
            else:
                g_m_lab = g_m_carry
        else:
            g_m_lab = g_m_carry

        # Backprop m_lab = m_before_qend @ qend_t
        g_m_cur = tl.dot(g_m_lab, tl.trans(qend_t), input_precision="ieee")
        g_qend_t = tl.dot(tl.trans(m_before_qend), g_m_lab, input_precision="ieee")
        tl.store(GradQEndT_ptr + ((b * N_CHUNKS + c_idx) * H + h) * 256 + ij_off, g_qend_t)

        # Reverse intra-chunk steps
        for step_rev in range(chunk_len):
            step = chunk_len - 1 - step_rev
            t = start + step
            m_in = tl.load(MScratch_ptr + (pid * CHUNK + step) * 256 + ij_off)
            rst = tl.load(Reset_ptr + b * T + t)
            rst_flag = rst > 0.5
            h_at_step = tl.where(step < first_rst_step, h_in, 0.0)

            off = (b * T + t) * H + h
            al_v = tl.load(Alpha_ptr + off * 16 + j)
            be = tl.load(Beta_ptr + off)
            k_t = tl.load(KTilde_ptr + off * 16 + j)
            q_t = tl.load(QTilde_ptr + off * 16 + j)
            v_t = tl.load(V_ptr + off * 16 + i)
            go_t = tl.load(GradYOut_ptr + off * 16 + i)

            m_pre = m_in * al_v[None, :]
            pred = tl.sum(m_pre * k_t[None, :], axis=1)
            err = v_t - pred
            m_new = m_pre + (be * err)[:, None] * k_t[None, :]

            if ENABLE_OBS:
                g_gam_acc += go_t * h_at_step
                g_h_carry += go_t * g_h_param

            g_y_mem = go_t + g_y_sum
            gq_t = tl.sum(m_new * g_y_mem[:, None], axis=0)
            tl.store(GradQTilde_ptr + off * 16 + j, gq_t)
            g_m_new = g_m_cur + g_y_mem[:, None] * q_t[None, :]

            # m_new = m_pre + (be * err)[:, None] * k_t[None, :]
            g_be_err = tl.sum(g_m_new * k_t[None, :], axis=1)
            gbe_t = tl.sum(g_be_err * err)
            tl.store(GradBeta_ptr + off, gbe_t)

            g_err = be * g_be_err + g_e_sum
            tl.store(GradV_ptr + off * 16 + i, g_err)

            gk_t = tl.sum(g_m_new * (be * err)[:, None], axis=0) - tl.sum(m_pre * g_err[:, None], axis=0)
            tl.store(GradKTilde_ptr + off * 16 + j, gk_t)

            g_m_pre = g_m_new - g_err[:, None] * k_t[None, :]
            gal_v = tl.sum(g_m_pre * m_in, axis=0)
            tl.store(GradAlpha_ptr + off * 16 + j, gal_v)

            g_m_step_in = g_m_pre * al_v[None, :]
            g_m_cur = tl.where(rst_flag, 0.0, g_m_step_in)
            g_h_carry = tl.where(rst_flag, 0.0, g_h_carry)
            g_y_sum = tl.where(rst_flag, 0.0, g_y_sum)
            g_e_sum = tl.where(rst_flag, 0.0, g_e_sum)
        g_m_carry = g_m_cur

    tl.store(GradMInit_ptr + pid * 256 + ij_off, g_m_carry)
    tl.store(GradHInit_ptr + pid * 16 + i, g_h_carry)
    tl.store(GradYSumInit_ptr + pid * 16 + i, g_y_sum)
    tl.store(GradESumInit_ptr + pid * 16 + i, g_e_sum)

    if ENABLE_OBS:
        tl.atomic_add(GradWh_ptr + h * 256 + ij_off, g_wh_acc)
        tl.atomic_add(GradUy_ptr + h * 256 + ij_off, g_uy_acc)
        tl.atomic_add(GradUe_ptr + h * 256 + ij_off, g_ue_acc)
        tl.atomic_add(GradWObsL_ptr + h * 256 + ij_off, g_obsl_acc)
        tl.atomic_add(GradWObsR_ptr + h * 256 + ij_off, g_obsr_acc)
        tl.atomic_add(GradObsRmsW_ptr + h * 16 + i, g_rms_acc)
        tl.atomic_add(GradGammaH_ptr + h * 16 + i, g_gam_acc)


def _pad_wobs(W_obs: torch.Tensor) -> torch.Tensor:
    """Convert [H, 4, 3, 16] to [H, 16, 16] with row 0 of each 4-block zeroed."""
    H = W_obs.shape[0]
    out = W_obs.new_zeros((H, 4, 4, 16))
    out[:, :, 1:, :] = W_obs
    return out.view(H, 16, 16).contiguous()


class _TritonCGMScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        k_tilde: torch.Tensor,
        q_tilde: torch.Tensor,
        v: torch.Tensor,
        alpha_vec: torch.Tensor,
        beta: torch.Tensor,
        Q_end_T: torch.Tensor,
        reset: torch.Tensor,
        M_init: torch.Tensor,
        h_init: torch.Tensor,
        y_sum_init: torch.Tensor,
        e_sum_init: torch.Tensor,
        cnt_init: torch.Tensor,
        z_c: torch.Tensor,
        r_gate_c: torch.Tensor,
        W_h: torch.Tensor,
        U_y: torch.Tensor,
        U_e: torch.Tensor,
        obs_rms_w: torch.Tensor,
        W_obs_l: torch.Tensor,
        W_obs_r: torch.Tensor,
        gamma_h: torch.Tensor,
        s0: int,
        enable_observer: bool,
    ):
        B, T, H, D = k_tilde.shape
        assert D == 16
        N_BH = B * H
        n_chunks = Q_end_T.shape[1]
        dev = k_tilde.device
        if T == 0:
            return (
                k_tilde.new_empty((B, 0, H, 16)),
                M_init.clone(), h_init.clone(), y_sum_init.clone(), e_sum_init.clone(), cnt_init.clone(),
            )

        kt = k_tilde.float().contiguous()
        qt = q_tilde.float().contiguous()
        vt = v.float().contiguous()
        av = alpha_vec.float().contiguous()
        bt = beta.float().contiguous()
        qet = Q_end_T.float().contiguous()
        rst = reset.float().contiguous()
        mi = M_init.float().contiguous()
        hi = h_init.float().contiguous()
        ysi = y_sum_init.float().contiguous()
        esi = e_sum_init.float().contiguous()
        ci = cnt_init.float().contiguous()

        zc = z_c.float().contiguous()
        rgc = r_gate_c.float().contiguous()
        wh = W_h.float().contiguous()
        uy = U_y.float().contiguous()
        ue = U_e.float().contiguous()
        rmsw = obs_rms_w.float().contiguous()
        wobl = _pad_wobs(W_obs_l.float())
        wobr = _pad_wobs(W_obs_r.float())
        gam = gamma_h.float().contiguous()

        y_out = torch.empty((B, T, H, 16), dtype=torch.float32, device=dev)
        m_last = torch.empty((B, H, 16, 16), dtype=torch.float32, device=dev)
        h_last = torch.empty((B, H, 16), dtype=torch.float32, device=dev)
        ys_last = torch.empty((B, H, 16), dtype=torch.float32, device=dev)
        es_last = torch.empty((B, H, 16), dtype=torch.float32, device=dev)
        cnt_last = torch.empty((B,), dtype=torch.float32, device=dev)

        need_grad = any(ctx.needs_input_grad)
        m_bound = torch.empty((N_BH, n_chunks, 16, 16), dtype=torch.float32, device=dev) if need_grad else kt.new_empty(0)
        h_bound = torch.empty((N_BH, n_chunks, 16), dtype=torch.float32, device=dev) if need_grad else kt.new_empty(0)
        ys_bound = torch.empty((N_BH, n_chunks, 16), dtype=torch.float32, device=dev) if need_grad else kt.new_empty(0)
        es_bound = torch.empty((N_BH, n_chunks, 16), dtype=torch.float32, device=dev) if need_grad else kt.new_empty(0)
        cnt_bound = torch.empty((B, n_chunks), dtype=torch.float32, device=dev) if need_grad else kt.new_empty(0)

        with torch.cuda.device_of(kt):
            _cgm_fwd_kernel[(N_BH,)](
                kt, qt, vt, av, bt, qet, rst,
                zc, rgc, wh, uy, ue, rmsw, wobl, wobr, gam,
                mi, hi, ysi, esi, ci,
                y_out, m_last, h_last, ys_last, es_last, cnt_last,
                m_bound, h_bound, ys_bound, es_bound, cnt_bound,
                T=T, H=H, N_CHUNKS=n_chunks, S0=s0, CHUNK=CHUNK_SIZE,
                ENABLE_OBS=enable_observer, SAVE_HIST=need_grad,
                num_warps=2 if not enable_observer else 2, enable_fp_fusion=False,
            )

        ctx.meta = (B, T, H, n_chunks, s0, enable_observer)
        ctx.save_for_backward(
            kt, qt, vt, av, bt, qet, rst,
            zc, rgc, wh, uy, ue, rmsw, wobl, wobr, gam,
            m_bound, h_bound, ys_bound, es_bound, cnt_bound,
        )
        return y_out, m_last, h_last, ys_last, es_last, cnt_last

    @staticmethod
    def backward(ctx: Any, gy, gml, ghl, gysl, gesl, _gcl):
        B, T, H, n_chunks, s0, enable_observer = ctx.meta
        (
            kt, qt, vt, av, bt, qet, rst,
            zc, rgc, wh, uy, ue, rmsw, wobl, wobr, gam,
            m_bound, h_bound, ys_bound, es_bound, cnt_bound,
        ) = ctx.saved_tensors
        N_BH = B * H
        dev = kt.device

        gy_c = torch.zeros((B, T, H, 16), dtype=torch.float32, device=dev) if gy is None else gy.float().contiguous()
        gml_c = torch.zeros((B, H, 16, 16), dtype=torch.float32, device=dev) if gml is None else gml.float().contiguous()
        ghl_c = torch.zeros((B, H, 16), dtype=torch.float32, device=dev) if ghl is None else ghl.float().contiguous()
        gysl_c = torch.zeros((B, H, 16), dtype=torch.float32, device=dev) if gysl is None else gysl.float().contiguous()
        gesl_c = torch.zeros((B, H, 16), dtype=torch.float32, device=dev) if gesl is None else gesl.float().contiguous()

        m_scratch = torch.empty((N_BH, CHUNK_SIZE, 16, 16), dtype=torch.float32, device=dev)
        gkt = torch.empty_like(kt)
        gqt = torch.empty_like(qt)
        gvt = torch.empty_like(vt)
        gav = torch.empty_like(av)
        gbt = torch.empty_like(bt)
        gqet = torch.empty_like(qet)

        gzc = torch.zeros_like(zc)
        grgc = torch.zeros_like(rgc)
        gwh = torch.zeros_like(wh)
        guy = torch.zeros_like(uy)
        gue = torch.zeros_like(ue)
        grmsw = torch.zeros_like(rmsw)
        gwobl = torch.zeros_like(wobl)
        gwobr = torch.zeros_like(wobr)
        ggam = torch.zeros_like(gam)

        gmi = torch.empty((B, H, 16, 16), dtype=torch.float32, device=dev)
        ghi = torch.empty((B, H, 16), dtype=torch.float32, device=dev)
        gysi = torch.empty((B, H, 16), dtype=torch.float32, device=dev)
        gesi = torch.empty((B, H, 16), dtype=torch.float32, device=dev)

        with torch.cuda.device_of(kt):
            _cgm_bwd_kernel[(N_BH,)](
                kt, qt, vt, av, bt, qet, rst,
                zc, rgc, wh, uy, ue, rmsw, wobl, wobr, gam,
                m_bound, h_bound, ys_bound, es_bound, cnt_bound,
                m_scratch,
                gy_c, gml_c, ghl_c, gysl_c, gesl_c,
                gkt, gqt, gvt, gav, gbt, gqet,
                gzc, grgc, gwh, guy, gue, grmsw, gwobl, gwobr, ggam,
                gmi, ghi, gysi, gesi,
                T=T, H=H, N_CHUNKS=n_chunks, S0=s0, CHUNK=CHUNK_SIZE,
                ENABLE_OBS=enable_observer, num_warps=1, enable_fp_fusion=False,
            )

        gwobl_unpad = gwobl.view(H, 4, 4, 16)[:, :, 1:, :].contiguous()
        gwobr_unpad = gwobr.view(H, 4, 4, 16)[:, :, 1:, :].contiguous()

        return (
            gkt if ctx.needs_input_grad[0] else None,
            gqt if ctx.needs_input_grad[1] else None,
            gvt if ctx.needs_input_grad[2] else None,
            gav if ctx.needs_input_grad[3] else None,
            gbt if ctx.needs_input_grad[4] else None,
            gqet if ctx.needs_input_grad[5] else None,
            None,
            gmi if ctx.needs_input_grad[7] else None,
            ghi if ctx.needs_input_grad[8] else None,
            gysi if ctx.needs_input_grad[9] else None,
            gesi if ctx.needs_input_grad[10] else None,
            None,
            gzc if (enable_observer and ctx.needs_input_grad[12]) else None,
            grgc if (enable_observer and ctx.needs_input_grad[13]) else None,
            gwh if (enable_observer and ctx.needs_input_grad[14]) else None,
            guy if (enable_observer and ctx.needs_input_grad[15]) else None,
            gue if (enable_observer and ctx.needs_input_grad[16]) else None,
            grmsw if (enable_observer and ctx.needs_input_grad[17]) else None,
            gwobl_unpad if (enable_observer and ctx.needs_input_grad[18]) else None,
            gwobr_unpad if (enable_observer and ctx.needs_input_grad[19]) else None,
            ggam if (enable_observer and ctx.needs_input_grad[20]) else None,
            None,
            None,
        )


def triton_cgm_scan(
    k_tilde: torch.Tensor,
    q_tilde: torch.Tensor,
    v: torch.Tensor,
    alpha_vec: torch.Tensor,
    beta: torch.Tensor,
    Q_end_T: torch.Tensor,
    reset: torch.Tensor,
    M_init: torch.Tensor,
    h_init: torch.Tensor,
    y_sum_init: torch.Tensor,
    e_sum_init: torch.Tensor,
    cnt_init: torch.Tensor,
    z_c: torch.Tensor,
    r_gate_c: torch.Tensor,
    W_h: torch.Tensor,
    U_y: torch.Tensor,
    U_e: torch.Tensor,
    obs_rms_w: torch.Tensor,
    W_obs_l: torch.Tensor,
    W_obs_r: torch.Tensor,
    gamma_h: torch.Tensor,
    s0: int,
    enable_observer: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _TritonCGMScanFn.apply(
        k_tilde, q_tilde, v, alpha_vec, beta, Q_end_T, reset,
        M_init, h_init, y_sum_init, e_sum_init, cnt_init,
        z_c, r_gate_c, W_h, U_y, U_e, obs_rms_w, W_obs_l, W_obs_r, gamma_h,
        s0, enable_observer,
    )
