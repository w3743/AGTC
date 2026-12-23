"""Core operators for CGM v2 (Dual-Channel Fusion):
- Reused 32-way Warp-parallel Triton `pullback_so4` (forward + analytical quaternion adjoint)
- Fused Triton `fast_safe_l2_norm` (D in {4, 8, 16, 32})
- Hybrid smooth + cubic-polarized SO(4)^4 quaternion preparation (`polarize_quat_blocks`)
- Unified Dual-Channel Triton scan (`triton_cgm_v2_scan`):
  * Heads [0, H_mem): non-rotating GDN-NegEig / Delta memory, reset to 0
  * Heads [H_mem, H): co-moving SO(4)^4 pullback + chunk-boundary Q_end_T rotation, reset to I_16
- Exact FP64/FP32 lab-frame and co-moving PyTorch references for Gate 1 verification
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

from runs.neurofield_v7.cel_core import safe_l2_norm  # noqa: E402

CHUNK_SIZE = 8


# ------------------------------------------------------------------------------
# Quaternion & Chunk Helpers (PyTorch, exact in FP32 and FP64)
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


def block_diag_from_4x4(blocks4: torch.Tensor) -> torch.Tensor:
    """Assemble [..., 4, 4, 4] into [..., 16, 16] block-diagonal matrix (vectorized)."""
    lead = blocks4.shape[:-3]
    eye4 = torch.eye(4, dtype=blocks4.dtype, device=blocks4.device)
    return torch.einsum("ab,...brc->...arbc", eye4, blocks4).reshape(*lead, 16, 16)


def _chunk_slices(T: int, s0: int, chunk: int = CHUNK_SIZE) -> list[tuple[int, int]]:
    """Return list of (start, stop) chunk ranges for a sequence of length T starting at s0."""
    if T == 0:
        return []
    slices: list[tuple[int, int]] = []
    first_len = min(T, chunk - s0)
    slices.append((0, first_len))
    pos = first_len
    while pos < T:
        nxt = min(T, pos + chunk)
        slices.append((pos, nxt))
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


# ------------------------------------------------------------------------------
# Fused Triton safe_l2_norm (D in {4, 8, 16, 32})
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
    inv = 1.0 / tl.sqrt(tl.sum(u * u, axis=1) + e * e)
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
    inv = 1.0 / tl.sqrt(tl.sum(u * u, axis=1) + e * e)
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


def polarize_quat_blocks(lr_norm: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    """Apply hybrid smooth SO(4) (blocks 0,1) + cubic-polarized SO(3)⊂SO(4) (blocks 2,3, l=r)."""
    smooth = lr_norm[..., :2, :, :]
    pol_in = lr_norm[..., 2:, :, :]
    norm_fn = fast_safe_l2_norm if use_triton else safe_l2_norm
    q_diag = norm_fn(pol_in[..., 0, :] + pol_in[..., 1, :])
    w, v = q_diag.split((1, 3), dim=-1)
    v_sq = v.square().sum(dim=-1, keepdim=True)
    pol_raw = torch.cat((w * (w * w), v * v_sq), dim=-1)
    pol = norm_fn(pol_raw)
    pol_pair = torch.stack((pol, pol), dim=-2)
    return torch.cat((smooth, pol_pair), dim=-3)


# ------------------------------------------------------------------------------
# 32-way Warp-Parallel Triton SO(4)^4 Pullback Kernel (Fwd + Analytical Bwd)
# ------------------------------------------------------------------------------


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

    start = tl.maximum(c_idx * CHUNK - S0, 0)
    stop = tl.minimum((c_idx + 1) * CHUNK - S0, T)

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

    q_base = (((b * N_CHUNKS + c_idx) * H + h) * 4 + g4) * 16
    tl.store(QEndT_ptr + q_base + 0 * 4 + 0, rw * lw + rx * lx + ry * ly + rz * lz, mask=valid)
    tl.store(QEndT_ptr + q_base + 0 * 4 + 1, rw * lx - rx * lw + ry * lz - rz * ly, mask=valid)
    tl.store(QEndT_ptr + q_base + 0 * 4 + 2, rw * ly - rx * lz - ry * lw + rz * lx, mask=valid)
    tl.store(QEndT_ptr + q_base + 0 * 4 + 3, rw * lz + rx * ly - ry * lx - rz * lw, mask=valid)

    tl.store(QEndT_ptr + q_base + 1 * 4 + 0, rx * lw - rw * lx - rz * ly + ry * lz, mask=valid)
    tl.store(QEndT_ptr + q_base + 1 * 4 + 1, rx * lx + rw * lw - rz * lz - ry * ly, mask=valid)
    tl.store(QEndT_ptr + q_base + 1 * 4 + 2, rx * ly + rw * lz + rz * lw + ry * lx, mask=valid)
    tl.store(QEndT_ptr + q_base + 1 * 4 + 3, rx * lz - rw * ly + rz * lx - ry * lw, mask=valid)

    tl.store(QEndT_ptr + q_base + 2 * 4 + 0, ry * lw + rz * lx - rw * ly - rx * lz, mask=valid)
    tl.store(QEndT_ptr + q_base + 2 * 4 + 1, ry * lx - rz * lw - rw * lz + rx * ly, mask=valid)
    tl.store(QEndT_ptr + q_base + 2 * 4 + 2, ry * ly - rz * lz + rw * lw - rx * lx, mask=valid)
    tl.store(QEndT_ptr + q_base + 2 * 4 + 3, ry * lz + rz * ly + rw * lx + rx * lw, mask=valid)

    tl.store(QEndT_ptr + q_base + 3 * 4 + 0, rz * lw - ry * lx + rx * ly - rw * lz, mask=valid)
    tl.store(QEndT_ptr + q_base + 3 * 4 + 1, rz * lx + ry * lw + rx * lz + rw * ly, mask=valid)
    tl.store(QEndT_ptr + q_base + 3 * 4 + 2, rz * ly + ry * lz - rx * lw - rw * lx, mask=valid)
    tl.store(QEndT_ptr + q_base + 3 * 4 + 3, rz * lz - ry * ly - rx * lx + rw * lw, mask=valid)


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

    start = tl.maximum(c_idx * CHUNK - S0, 0)
    stop = tl.minimum((c_idx + 1) * CHUNK - S0, T)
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

    q_base = (((b * N_CHUNKS + c_idx) * H + h) * 4 + g4) * 16
    g00 = tl.load(GQEndT_ptr + q_base + 0 * 4 + 0, mask=valid, other=0.0)
    g01 = tl.load(GQEndT_ptr + q_base + 0 * 4 + 1, mask=valid, other=0.0)
    g02 = tl.load(GQEndT_ptr + q_base + 0 * 4 + 2, mask=valid, other=0.0)
    g03 = tl.load(GQEndT_ptr + q_base + 0 * 4 + 3, mask=valid, other=0.0)
    g10 = tl.load(GQEndT_ptr + q_base + 1 * 4 + 0, mask=valid, other=0.0)
    g11 = tl.load(GQEndT_ptr + q_base + 1 * 4 + 1, mask=valid, other=0.0)
    g12 = tl.load(GQEndT_ptr + q_base + 1 * 4 + 2, mask=valid, other=0.0)
    g13 = tl.load(GQEndT_ptr + q_base + 1 * 4 + 3, mask=valid, other=0.0)
    g20 = tl.load(GQEndT_ptr + q_base + 2 * 4 + 0, mask=valid, other=0.0)
    g21 = tl.load(GQEndT_ptr + q_base + 2 * 4 + 1, mask=valid, other=0.0)
    g22 = tl.load(GQEndT_ptr + q_base + 2 * 4 + 2, mask=valid, other=0.0)
    g23 = tl.load(GQEndT_ptr + q_base + 2 * 4 + 3, mask=valid, other=0.0)
    g30 = tl.load(GQEndT_ptr + q_base + 3 * 4 + 0, mask=valid, other=0.0)
    g31 = tl.load(GQEndT_ptr + q_base + 3 * 4 + 1, mask=valid, other=0.0)
    g32 = tl.load(GQEndT_ptr + q_base + 3 * 4 + 2, mask=valid, other=0.0)
    g33 = tl.load(GQEndT_ptr + q_base + 3 * 4 + 3, mask=valid, other=0.0)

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
        qend_t = torch.empty((B, n_chunks, H, 4, 4, 4), dtype=torch.float32, device=dev)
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
                HAS_RESET=has_reset, SAVE_HIST=need_grad, num_warps=1,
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
        gqet_c = torch.zeros((B, n_chunks, H, 4, 4, 4), dtype=torch.float32, device=kc.device) if gqend_t is None else gqend_t.float().contiguous()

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
                HAS_RESET=has_reset, num_warps=1,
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
    k: torch.Tensor,             # [B, T, H_rot, 16]
    q: torch.Tensor,             # [B, T, H_rot, 16]
    l_step: torch.Tensor,        # [B, T, H_rot, 4, 4]
    r_step: torch.Tensor,        # [B, T, H_rot, 4, 4]
    reset: torch.Tensor | None,  # [B, T] or None
    s0: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked O(log C) co-moving pullback for SO(4)^4 -> (k_tilde, q_tilde, Q_end_T [B, n_chunks, H_rot, 4, 4, 4])."""
    if k.is_cuda and k.dtype == torch.float32:
        return _TritonPullbackSO4Fn.apply(k, q, l_step, r_step, reset, s0)
    B, T, H, _ = k.shape
    rst_b = (reset > 0.5) if reset is not None else torch.zeros((B, T), dtype=torch.bool, device=k.device)
    slices = _chunk_slices(T, s0, CHUNK_SIZE)
    k_chunks, q_chunks, qend_t_list = [], [], []
    for start, stop in slices:
        lc, rc = _prefix_scan_quat_chunk(l_step[:, start:stop], r_step[:, start:stop], rst_b[:, start:stop])
        lc_bar = quat_conj(lc)
        k_4 = k[:, start:stop].unflatten(-1, (4, 4))
        q_4 = q[:, start:stop].unflatten(-1, (4, 4))
        k_chunks.append(quat_mul(quat_mul(lc_bar, k_4), rc).flatten(-2))
        q_chunks.append(quat_mul(quat_mul(lc_bar, q_4), rc).flatten(-2))
        q_end_4 = quat_pair_to_mat4(lc[:, -1], rc[:, -1])
        qend_t_list.append(q_end_4.transpose(-1, -2))
    return torch.cat(k_chunks, dim=1), torch.cat(q_chunks, dim=1), torch.stack(qend_t_list, dim=1)


# ------------------------------------------------------------------------------
# Exact Lab-Frame & Co-Moving Dual-Channel PyTorch References (FP32 / FP64)
# ------------------------------------------------------------------------------


def make_dual_init_M(
    B: int,
    h_mem: int,
    h_rot: int,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Create dual-channel initial M [B, H_mem+H_rot, 16, 16]: 0 for mem, I_16 for rot."""
    H = h_mem + h_rot
    M = torch.zeros((B, H, 16, 16), dtype=dtype, device=device)
    if h_rot > 0:
        eye = torch.eye(16, dtype=dtype, device=device)
        M[:, h_mem:, :, :] = eye.view(1, 1, 16, 16)
    return M


def pytorch_cgm_v2_lab_reference(
    k: torch.Tensor,         # [B, T, H, 16]
    q: torch.Tensor,         # [B, T, H, 16]
    v: torch.Tensor,         # [B, T, H, 16]
    Q_step_rot: torch.Tensor,# [B, T, H_rot, 16, 16]
    alpha_vec: torch.Tensor, # [B, T, H, 16]
    beta: torch.Tensor,      # [B, T, H]
    reset: torch.Tensor,     # [B, T]
    M_init: torch.Tensor,    # [B, H, 16, 16]
    h_mem: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact dtype-preserving (FP32 / FP64) step-by-step lab-frame reference for CGM v2."""
    B, T, H, _ = k.shape
    h_rot = H - h_mem
    assert Q_step_rot.shape[2] == h_rot
    M = M_init.clone()
    rst_b = reset > 0.5
    m_reset = make_dual_init_M(1, h_mem, h_rot, k.dtype, k.device)  # [1, H, 16, 16]
    outs = []
    for t in range(T):
        rst_t = rst_b[:, t]
        if rst_t.any():
            M = torch.where(rst_t.view(B, 1, 1, 1), m_reset.expand(B, H, 16, 16), M)

        if h_rot > 0:
            M_mem = M[:, :h_mem]
            M_rot = torch.matmul(M[:, h_mem:], Q_step_rot[:, t].transpose(-1, -2))
            M_rot_state = torch.cat((M_mem, M_rot), dim=1) if h_mem > 0 else M_rot
        else:
            M_rot_state = M

        M_pre = M_rot_state * alpha_vec[:, t].unsqueeze(-2)
        k_t = k[:, t]
        q_t = q[:, t]
        v_t = v[:, t]
        pred = torch.einsum("bhij,bhj->bhi", M_pre, k_t)
        err = v_t - pred
        M = M_pre + (beta[:, t].unsqueeze(-1) * err).unsqueeze(-1) * k_t.unsqueeze(-2)
        y_mem = torch.einsum("bhij,bhj->bhi", M, q_t)
        outs.append(y_mem)

    y_seq = torch.stack(outs, dim=1) if T > 0 else k.new_empty((B, 0, H, 16))
    return y_seq, M


def pytorch_cgm_v2_comoving_reference(
    k_scan: torch.Tensor,      # [B, T, H, 16]
    q_scan: torch.Tensor,      # [B, T, H, 16]
    v: torch.Tensor,           # [B, T, H, 16]
    alpha_vec: torch.Tensor,   # [B, T, H, 16]
    beta: torch.Tensor,        # [B, T, H]
    Q_end_T_rot: torch.Tensor, # [B, n_chunks, H_rot, 4, 4, 4]
    reset: torch.Tensor,       # [B, T]
    M_init: torch.Tensor,      # [B, H, 16, 16]
    s0: int,
    h_mem: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch co-moving chunked reference matching Triton CGM v2 scan semantics."""
    B, T, H, _ = k_scan.shape
    h_rot = H - h_mem
    M = M_init.clone()
    rst_b = reset > 0.5
    m_reset = make_dual_init_M(1, h_mem, h_rot, k_scan.dtype, k_scan.device)
    slices = _chunk_slices(T, s0, CHUNK_SIZE)
    outs = []
    for c_idx, (start, stop) in enumerate(slices):
        for t in range(start, stop):
            rst_t = rst_b[:, t]
            if rst_t.any():
                M = torch.where(rst_t.view(B, 1, 1, 1), m_reset.expand(B, H, 16, 16), M)
            M_pre = M * alpha_vec[:, t].unsqueeze(-2)
            k_t = k_scan[:, t]
            q_t = q_scan[:, t]
            v_t = v[:, t]
            pred = torch.einsum("bhij,bhj->bhi", M_pre, k_t)
            err = v_t - pred
            M = M_pre + (beta[:, t].unsqueeze(-1) * err).unsqueeze(-1) * k_t.unsqueeze(-2)
            y_mem = torch.einsum("bhij,bhj->bhi", M, q_t)
            outs.append(y_mem)

        if h_rot > 0:
            M_mem = M[:, :h_mem]
            M_rot = torch.einsum("bhigr,bhgrc->bhigc", M[:, h_mem:].unflatten(-1, (4, 4)), Q_end_T_rot[:, c_idx]).flatten(-2)
            M = torch.cat((M_mem, M_rot), dim=1) if h_mem > 0 else M_rot

    y_seq = torch.stack(outs, dim=1) if T > 0 else k_scan.new_empty((B, 0, H, 16))
    return y_seq, M


# ------------------------------------------------------------------------------
# Single-Kernel Fused Dual-Channel Triton Scan (`triton_cgm_v2_scan`)
# ------------------------------------------------------------------------------


@triton.jit
def _cgm_v2_fwd_kernel(
    KScan_ptr, QScan_ptr, V_ptr, Alpha_ptr, Beta_ptr, QEndT_ptr, Reset_ptr,
    MInit_ptr, YOut_ptr, MLast_ptr, MBound_ptr,
    T: tl.constexpr, H: tl.constexpr, H_MEM: tl.constexpr, H_ROT: tl.constexpr,
    N_CHUNKS: tl.constexpr, S0: tl.constexpr, CHUNK: tl.constexpr,
    HAS_RESET: tl.constexpr, SAVE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    i = tl.arange(0, 16)
    j = tl.arange(0, 16)
    ij_off = i[:, None] * 16 + j[None, :]
    q64 = tl.arange(0, 64)

    is_rot = h >= H_MEM
    eye16 = (i[:, None] == j[None, :]).to(tl.float32)
    m_reset = tl.where(is_rot, eye16, 0.0)
    m_cur = tl.load(MInit_ptr + pid * 256 + ij_off)

    for c_idx in range(N_CHUNKS):
        if SAVE_HIST:
            tl.store(MBound_ptr + (pid * N_CHUNKS + c_idx) * 256 + ij_off, m_cur)

        start = tl.maximum(c_idx * CHUNK - S0, 0)
        stop = tl.minimum((c_idx + 1) * CHUNK - S0, T)

        for t in range(start, stop):
            if HAS_RESET:
                rst = tl.load(Reset_ptr + b * T + t)
                m_cur = tl.where(rst > 0.5, m_reset, m_cur)

            off = (b * T + t) * H + h
            al_v = tl.load(Alpha_ptr + off * 16 + j)
            be = tl.load(Beta_ptr + off)
            k_t = tl.load(KScan_ptr + off * 16 + j)
            q_t = tl.load(QScan_ptr + off * 16 + j)
            v_t = tl.load(V_ptr + off * 16 + i)

            m_pre = m_cur * al_v[None, :]
            pred = tl.sum(m_pre * k_t[None, :], axis=1)
            err = v_t - pred
            m_cur = m_pre + (be * err)[:, None] * k_t[None, :]
            y_out = tl.sum(m_cur * q_t[None, :], axis=1)
            tl.store(YOut_ptr + off * 16 + i, y_out)

        if H_ROT > 0:
            h_rot = tl.maximum(h - H_MEM, 0)
            q_off = ((b * N_CHUNKS + c_idx) * H_ROT + h_rot) * 64 + q64
            q3 = tl.reshape(tl.load(QEndT_ptr + q_off, mask=is_rot, other=0.0), (4, 4, 4))
            m3 = tl.reshape(m_cur, (16, 4, 4))
            m_rot = tl.reshape(tl.sum(m3[:, :, :, None] * q3[None, :, :, :], axis=2), (16, 16))
            m_cur = tl.where(is_rot, m_rot, m_cur)

    tl.store(MLast_ptr + pid * 256 + ij_off, m_cur)


@triton.jit
def _cgm_v2_bwd_kernel(
    KScan_ptr, QScan_ptr, V_ptr, Alpha_ptr, Beta_ptr, QEndT_ptr, Reset_ptr,
    MBound_ptr, MScratch_ptr,
    GradYOut_ptr, GradMLast_ptr,
    GradKScan_ptr, GradQScan_ptr, GradV_ptr, GradAlpha_ptr, GradBeta_ptr, GradQEndT_ptr,
    GradMInit_ptr,
    T: tl.constexpr, H: tl.constexpr, H_MEM: tl.constexpr, H_ROT: tl.constexpr,
    N_CHUNKS: tl.constexpr, S0: tl.constexpr, CHUNK: tl.constexpr,
    HAS_RESET: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    i = tl.arange(0, 16)
    j = tl.arange(0, 16)
    ij_off = i[:, None] * 16 + j[None, :]
    q64 = tl.arange(0, 64)

    is_rot = h >= H_MEM
    eye16 = (i[:, None] == j[None, :]).to(tl.float32)
    m_reset = tl.where(is_rot, eye16, 0.0)
    g_m_carry = tl.load(GradMLast_ptr + pid * 256 + ij_off)

    for rev_c in range(N_CHUNKS):
        c_idx = N_CHUNKS - 1 - rev_c
        m_cur = tl.load(MBound_ptr + (pid * N_CHUNKS + c_idx) * 256 + ij_off)

        start = tl.maximum(c_idx * CHUNK - S0, 0)
        stop = tl.minimum((c_idx + 1) * CHUNK - S0, T)
        chunk_len = stop - start

        for step in range(chunk_len):
            t = start + step
            if HAS_RESET:
                rst = tl.load(Reset_ptr + b * T + t)
                m_cur = tl.where(rst > 0.5, m_reset, m_cur)
            tl.store(MScratch_ptr + (pid * CHUNK + step) * 256 + ij_off, m_cur)

            off = (b * T + t) * H + h
            al_v = tl.load(Alpha_ptr + off * 16 + j)
            be = tl.load(Beta_ptr + off)
            k_t = tl.load(KScan_ptr + off * 16 + j)
            v_t = tl.load(V_ptr + off * 16 + i)

            m_pre = m_cur * al_v[None, :]
            pred = tl.sum(m_pre * k_t[None, :], axis=1)
            err = v_t - pred
            m_cur = m_pre + (be * err)[:, None] * k_t[None, :]

        m_before_qend = m_cur
        if H_ROT > 0:
            h_rot = tl.maximum(h - H_MEM, 0)
            q_off = ((b * N_CHUNKS + c_idx) * H_ROT + h_rot) * 64 + q64
            q3 = tl.reshape(tl.load(QEndT_ptr + q_off, mask=is_rot, other=0.0), (4, 4, 4))
            gm3 = tl.reshape(g_m_carry, (16, 4, 4))
            mb3 = tl.reshape(m_before_qend, (16, 4, 4))
            g_m_rot = tl.reshape(tl.sum(gm3[:, :, None, :] * q3[None, :, :, :], axis=3), (16, 16))
            g_q3 = tl.sum(mb3[:, :, :, None] * gm3[:, :, None, :], axis=0)
            tl.store(GradQEndT_ptr + q_off, tl.reshape(g_q3, (64,)), mask=is_rot)
            g_m_cur = tl.where(is_rot, g_m_rot, g_m_carry)
        else:
            g_m_cur = g_m_carry

        for step_rev in range(chunk_len):
            step = chunk_len - 1 - step_rev
            t = start + step
            m_in = tl.load(MScratch_ptr + (pid * CHUNK + step) * 256 + ij_off)
            if HAS_RESET:
                rst_flag = tl.load(Reset_ptr + b * T + t) > 0.5
            else:
                rst_flag = False

            off = (b * T + t) * H + h
            al_v = tl.load(Alpha_ptr + off * 16 + j)
            be = tl.load(Beta_ptr + off)
            k_t = tl.load(KScan_ptr + off * 16 + j)
            q_t = tl.load(QScan_ptr + off * 16 + j)
            v_t = tl.load(V_ptr + off * 16 + i)
            go_t = tl.load(GradYOut_ptr + off * 16 + i)

            m_pre = m_in * al_v[None, :]
            pred = tl.sum(m_pre * k_t[None, :], axis=1)
            err = v_t - pred
            m_new = m_pre + (be * err)[:, None] * k_t[None, :]

            gq_t = tl.sum(m_new * go_t[:, None], axis=0)
            tl.store(GradQScan_ptr + off * 16 + j, gq_t)
            g_m_new = g_m_cur + go_t[:, None] * q_t[None, :]

            g_be_err = tl.sum(g_m_new * k_t[None, :], axis=1)
            gbe_t = tl.sum(g_be_err * err)
            tl.store(GradBeta_ptr + off, gbe_t)

            g_err = be * g_be_err
            tl.store(GradV_ptr + off * 16 + i, g_err)

            gk_t = tl.sum(g_m_new * (be * err)[:, None], axis=0) - tl.sum(m_pre * g_err[:, None], axis=0)
            tl.store(GradKScan_ptr + off * 16 + j, gk_t)

            g_m_pre = g_m_new - g_err[:, None] * k_t[None, :]
            gal_v = tl.sum(g_m_pre * m_in, axis=0)
            tl.store(GradAlpha_ptr + off * 16 + j, gal_v)

            g_m_step_in = g_m_pre * al_v[None, :]
            if HAS_RESET:
                g_m_cur = tl.where(rst_flag, 0.0, g_m_step_in)
            else:
                g_m_cur = g_m_step_in
        g_m_carry = g_m_cur

    tl.store(GradMInit_ptr + pid * 256 + ij_off, g_m_carry)


class _TritonCGMv2ScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        k_scan: torch.Tensor,
        q_scan: torch.Tensor,
        v: torch.Tensor,
        alpha_vec: torch.Tensor,
        beta: torch.Tensor,
        Q_end_T_rot: torch.Tensor,
        reset: torch.Tensor | None,
        M_init: torch.Tensor,
        s0: int,
        h_mem: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, D = k_scan.shape
        assert D == 16
        h_rot = H - h_mem
        N_BH = B * H
        slices = _chunk_slices(T, s0, CHUNK_SIZE)
        n_chunks = len(slices)
        dev = k_scan.device
        if T == 0:
            return k_scan.new_empty((B, 0, H, 16)), M_init.clone()

        ks = k_scan.float().contiguous()
        qs = q_scan.float().contiguous()
        vt = v.float().contiguous()
        av = alpha_vec.float().contiguous()
        bt = beta.float().contiguous()
        qet = Q_end_T_rot.float().contiguous()
        has_reset = reset is not None
        rst = reset.float().contiguous() if has_reset else ks.new_empty(0)
        mi = M_init.float().contiguous()

        y_out = torch.empty((B, T, H, 16), dtype=torch.float32, device=dev)
        m_last = torch.empty((B, H, 16, 16), dtype=torch.float32, device=dev)
        need_grad = any(ctx.needs_input_grad)
        m_bound = torch.empty((N_BH, n_chunks, 16, 16), dtype=torch.float32, device=dev) if need_grad else ks.new_empty(0)

        with torch.cuda.device_of(ks):
            _cgm_v2_fwd_kernel[(N_BH,)](
                ks, qs, vt, av, bt, qet, rst, mi,
                y_out, m_last, m_bound,
                T=T, H=H, H_MEM=h_mem, H_ROT=h_rot,
                N_CHUNKS=n_chunks, S0=s0, CHUNK=CHUNK_SIZE,
                HAS_RESET=has_reset, SAVE_HIST=need_grad, num_warps=2,
            )

        ctx.meta = (B, T, H, h_mem, h_rot, n_chunks, s0, has_reset)
        ctx.save_for_backward(ks, qs, vt, av, bt, qet, rst, m_bound)
        return y_out, m_last

    @staticmethod
    def backward(ctx: Any, gy: torch.Tensor | None, gml: torch.Tensor | None):
        B, T, H, h_mem, h_rot, n_chunks, s0, has_reset = ctx.meta
        ks, qs, vt, av, bt, qet, rst, m_bound = ctx.saved_tensors
        N_BH = B * H
        dev = ks.device

        gy_c = torch.zeros((B, T, H, 16), dtype=torch.float32, device=dev) if gy is None else gy.float().contiguous()
        gml_c = torch.zeros((B, H, 16, 16), dtype=torch.float32, device=dev) if gml is None else gml.float().contiguous()

        m_scratch = torch.empty((N_BH, CHUNK_SIZE, 16, 16), dtype=torch.float32, device=dev)
        gks = torch.empty_like(ks)
        gqs = torch.empty_like(qs)
        gvt = torch.empty_like(vt)
        gav = torch.empty_like(av)
        gbt = torch.empty_like(bt)
        gqet = torch.zeros((B, n_chunks, h_rot, 4, 4, 4), dtype=torch.float32, device=dev) if h_rot > 0 else qet.new_empty((B, n_chunks, 0, 4, 4, 4))
        gmi = torch.empty((B, H, 16, 16), dtype=torch.float32, device=dev)

        with torch.cuda.device_of(ks):
            _cgm_v2_bwd_kernel[(N_BH,)](
                ks, qs, vt, av, bt, qet, rst,
                m_bound, m_scratch,
                gy_c, gml_c,
                gks, gqs, gvt, gav, gbt, gqet,
                gmi,
                T=T, H=H, H_MEM=h_mem, H_ROT=h_rot,
                N_CHUNKS=n_chunks, S0=s0, CHUNK=CHUNK_SIZE,
                HAS_RESET=has_reset, num_warps=1,
            )

        return (
            gks if ctx.needs_input_grad[0] else None,
            gqs if ctx.needs_input_grad[1] else None,
            gvt if ctx.needs_input_grad[2] else None,
            gav if ctx.needs_input_grad[3] else None,
            gbt if ctx.needs_input_grad[4] else None,
            gqet if (ctx.needs_input_grad[5] and h_rot > 0) else None,
            None,
            gmi if ctx.needs_input_grad[7] else None,
            None,
            None,
        )


def triton_cgm_v2_scan(
    k_scan: torch.Tensor,
    q_scan: torch.Tensor,
    v: torch.Tensor,
    alpha_vec: torch.Tensor,
    beta: torch.Tensor,
    Q_end_T_rot: torch.Tensor,
    reset: torch.Tensor | None,
    M_init: torch.Tensor,
    s0: int,
    h_mem: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused dual-channel Triton scan for CGM v2."""
    return _TritonCGMv2ScanFn.apply(
        k_scan, q_scan, v, alpha_vec, beta, Q_end_T_rot, reset, M_init, s0, h_mem
    )
