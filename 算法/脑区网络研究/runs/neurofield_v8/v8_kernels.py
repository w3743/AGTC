"""Fused register-resident Triton + exact PyTorch reference kernels for NeuroField v8.

Two orthogonal, switchless primitives:
1. GDSO (Gauged Dissipative State Operator, 16x16 per head):
   Combines polar-decomposed Spin(3)/SO(3) gauge rotation R(u_t) with
   prior-centered Woodbury-Delta dissipative filtering in a single scan.
2. URSM (Unified Routed-Shifted Slot Memory, J=16 slots x 16 channels per head):
   Combines precision-weighted Sinkhorn slot permutation (PERMUTE on 0..7) and
   state-conditioned pushdown reduction (HOLD/PUSH/POP on 0..15) in a single scan.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


# ==============================================================================
# 1. GDSO: Gauged Dissipative State Operator
# ==============================================================================


def _apply_quad_rot_torch(M: torch.Tensor, w: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal [L(u), L(u), Ad(u), Ad(u)] rotation to M [..., 16, 16]."""
    # M: [B, H, 16, 16], w/x/y/z: [B, H]
    m = M.unflatten(-2, (4, 4))  # [B, H, 4_quads, 4_rows, 16]
    # Build 4x4 L(u) and Ad(u)
    L = torch.stack([
        torch.stack([w, -x, -y, -z], dim=-1),
        torch.stack([x,  w, -z,  y], dim=-1),
        torch.stack([y,  z,  w, -x], dim=-1),
        torch.stack([z, -y,  x,  w], dim=-1),
    ], dim=-2)  # [B, H, 4, 4]
    one = torch.ones_like(w)
    zero = torch.zeros_like(w)
    Ad = torch.stack([
        torch.stack([one, zero, zero, zero], dim=-1),
        torch.stack([zero, 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)], dim=-1),
        torch.stack([zero, 2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)], dim=-1),
        torch.stack([zero, 2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)], dim=-1),
    ], dim=-2)  # [B, H, 4, 4]
    rot_spin = torch.matmul(L.unsqueeze(-3), m[..., :2, :, :])
    rot_ad = torch.matmul(Ad.unsqueeze(-3), m[..., 2:, :, :])
    return torch.cat([rot_spin, rot_ad], dim=-3).flatten(-3, -2)


def pytorch_gdso_scan(
    k_hat: torch.Tensor,   # [B, T, H, 16]
    q_hat: torch.Tensor,   # [B, T, H, 16]
    v: torch.Tensor,       # [B, T, H, 16]
    u: torch.Tensor,       # [B, T, H, 4]
    alpha: torch.Tensor,   # [B, T, H]
    beta: torch.Tensor,    # [B, T, H]
    W0: torch.Tensor,      # [H, 16, 16]
    M_init: torch.Tensor,  # [B, H, 16, 16]
    reset: torch.Tensor,   # [B, T]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact dtype-preserving (FP32 / FP64) reference for GDSO."""
    B, T, H, D_H = k_hat.shape
    rst_b = (reset > 0.5).view(B, T, 1, 1, 1)
    m_cur = M_init
    w0_b = W0.unsqueeze(0).expand(B, -1, -1, -1)
    outs = []
    for t in range(T):
        m_in = torch.where(rst_b[:, t], w0_b, m_cur)
        al = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
        m_pre = al * m_in + (1.0 - al) * w0_b
        ut = u[:, t]
        m_rot = _apply_quad_rot_torch(m_pre, ut[..., 0], ut[..., 1], ut[..., 2], ut[..., 3])
        q_t = q_hat[:, t]
        k_t = k_hat[:, t]
        v_t = v[:, t]
        y_t = torch.einsum("bhmn,bhn->bhm", m_rot, q_t)
        pred = torch.einsum("bhmn,bhn->bhm", m_rot, k_t)
        delta = v_t - pred
        d_damp = torch.rsqrt(1.0 + (0.25 / D_H) * (delta * delta).sum(dim=-1, keepdim=True))
        m_cur = m_rot + (beta[:, t].unsqueeze(-1) * d_damp * delta).unsqueeze(-1) * k_t.unsqueeze(-2)
        outs.append(y_t)
    return torch.stack(outs, dim=1), m_cur


@triton.jit
def _apply_quad_rot_triton(M, w, x, y, z, idx, ri, is_spin):
    """Apply block-diagonal [L(u), L(u), Ad(u), Ad(u)] on [16, 16] M in registers."""
    l0 = tl.where(ri == 0, w, tl.where(ri == 1, x, tl.where(ri == 2, y, z)))
    l1 = tl.where(ri == 0, -x, tl.where(ri == 1, w, tl.where(ri == 2, z, -y)))
    l2 = tl.where(ri == 0, -y, tl.where(ri == 1, -z, tl.where(ri == 2, w, x)))
    l3 = tl.where(ri == 0, -z, tl.where(ri == 1, y, tl.where(ri == 2, -x, w)))

    a0 = tl.where(ri == 0, 1.0, 0.0)
    a1 = tl.where(
        ri == 0, 0.0,
        tl.where(ri == 1, 1.0 - 2.0 * (y * y + z * z),
        tl.where(ri == 2, 2.0 * (x * y + w * z), 2.0 * (x * z - w * y))),
    )
    a2 = tl.where(
        ri == 0, 0.0,
        tl.where(ri == 1, 2.0 * (x * y - w * z),
        tl.where(ri == 2, 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x))),
    )
    a3 = tl.where(
        ri == 0, 0.0,
        tl.where(ri == 1, 2.0 * (x * z + w * y),
        tl.where(ri == 2, 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y))),
    )

    c0 = tl.where(is_spin, l0, a0)[:, None]
    c1 = tl.where(is_spin, l1, a1)[:, None]
    c2 = tl.where(is_spin, l2, a2)[:, None]
    c3 = tl.where(is_spin, l3, a3)[:, None]

    return (
        c0 * tl.gather(M, idx, 0)
        + c1 * tl.gather(M, idx + 1, 0)
        + c2 * tl.gather(M, idx + 2, 0)
        + c3 * tl.gather(M, idx + 3, 0)
    )


@triton.jit
def _gdso_fwd_kernel(
    KHat_ptr, QHat_ptr, V_ptr, U_ptr, Alpha_ptr, Beta_ptr,
    W0_ptr, MInit_ptr, Reset_ptr, Y_ptr, MLast_ptr, MBound_ptr,
    T: tl.constexpr, H: tl.constexpr, D_H: tl.constexpr,
    CHUNK: tl.constexpr, SAVE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    i = tl.arange(0, 16)
    j = tl.arange(0, 16)
    ij_off = i[:, None] * 16 + j[None, :]
    ri = i % 4
    is_spin = i < 8
    idx = tl.broadcast_to(((i // 4) * 4)[:, None], (16, 16))
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK

    w0 = tl.load(W0_ptr + h * 256 + ij_off)
    m_cur = tl.load(MInit_ptr + pid * 256 + ij_off)

    for block in range(blocks):
        if SAVE_HIST:
            tl.store(MBound_ptr + (pid * blocks + block) * 256 + ij_off, m_cur)
        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        for t in range(start, stop):
            rst = tl.load(Reset_ptr + b * T + t)
            m_in = tl.where(rst > 0.5, w0, m_cur)

            off = (b * T + t) * H + h
            al = tl.load(Alpha_ptr + off)
            be = tl.load(Beta_ptr + off)
            uw = tl.load(U_ptr + off * 4 + 0)
            ux = tl.load(U_ptr + off * 4 + 1)
            uy = tl.load(U_ptr + off * 4 + 2)
            uz = tl.load(U_ptr + off * 4 + 3)
            k_t = tl.load(KHat_ptr + off * 16 + j)
            q_t = tl.load(QHat_ptr + off * 16 + j)
            v_t = tl.load(V_ptr + off * 16 + i)

            m_pre = al * m_in + (1.0 - al) * w0
            m_rot = _apply_quad_rot_triton(m_pre, uw, ux, uy, uz, idx, ri, is_spin)
            y_t = tl.sum(m_rot * q_t[None, :], axis=1)
            tl.store(Y_ptr + off * 16 + i, y_t)

            pred = tl.sum(m_rot * k_t[None, :], axis=1)
            delta = v_t - pred
            d_damp = tl.div_rn(1.0, tl.sqrt_rn(1.0 + (0.25 / 16.0) * tl.sum(delta * delta, axis=0)))
            m_cur = m_rot + (be * d_damp * delta)[:, None] * k_t[None, :]

    tl.store(MLast_ptr + pid * 256 + ij_off, m_cur)


@triton.jit
def _gdso_bwd_kernel(
    KHat_ptr, QHat_ptr, V_ptr, U_ptr, Alpha_ptr, Beta_ptr,
    W0_ptr, MBound_ptr, MScratch_ptr, Reset_ptr,
    GradY_ptr, GradMLast_ptr,
    GradKHat_ptr, GradQHat_ptr, GradV_ptr, GradU_ptr,
    GradAlpha_ptr, GradBeta_ptr, GradW0_ptr, GradMInit_ptr,
    T: tl.constexpr, H: tl.constexpr, CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    i = tl.arange(0, 16)
    j = tl.arange(0, 16)
    ij_off = i[:, None] * 16 + j[None, :]
    ri = i % 4
    is_spin = i < 8
    idx = tl.broadcast_to(((i // 4) * 4)[:, None], (16, 16))
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK

    w0 = tl.load(W0_ptr + h * 256 + ij_off)
    gw0_acc = tl.full((16, 16), 0.0, tl.float32)
    g_carry = tl.load(GradMLast_ptr + pid * 256 + ij_off)

    for reverse_block in range(blocks):
        block = blocks - 1 - reverse_block
        m_cur = tl.load(MBound_ptr + (pid * blocks + block) * 256 + ij_off)
        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        chunk_len = stop - start

        # Replay forward steps into scratch
        for step in range(chunk_len):
            t = start + step
            rst = tl.load(Reset_ptr + b * T + t)
            m_in = tl.where(rst > 0.5, w0, m_cur)
            tl.store(MScratch_ptr + (pid * CHUNK + step) * 256 + ij_off, m_in)
            off = (b * T + t) * H + h
            al = tl.load(Alpha_ptr + off)
            be = tl.load(Beta_ptr + off)
            uw = tl.load(U_ptr + off * 4 + 0)
            ux = tl.load(U_ptr + off * 4 + 1)
            uy = tl.load(U_ptr + off * 4 + 2)
            uz = tl.load(U_ptr + off * 4 + 3)
            k_t = tl.load(KHat_ptr + off * 16 + j)
            v_t = tl.load(V_ptr + off * 16 + i)

            m_pre = al * m_in + (1.0 - al) * w0
            m_rot = _apply_quad_rot_triton(m_pre, uw, ux, uy, uz, idx, ri, is_spin)
            pred = tl.sum(m_rot * k_t[None, :], axis=1)
            delta = v_t - pred
            d_damp = tl.div_rn(1.0, tl.sqrt_rn(1.0 + (0.25 / 16.0) * tl.sum(delta * delta, axis=0)))
            m_cur = m_rot + (be * d_damp * delta)[:, None] * k_t[None, :]

        for step_rev in range(chunk_len):
            step = chunk_len - 1 - step_rev
            t = start + step
            m_in = tl.load(MScratch_ptr + (pid * CHUNK + step) * 256 + ij_off)
            rst = tl.load(Reset_ptr + b * T + t)
            rst_flag = rst > 0.5

            off = (b * T + t) * H + h
            al = tl.load(Alpha_ptr + off)
            be = tl.load(Beta_ptr + off)
            uw = tl.load(U_ptr + off * 4 + 0)
            ux = tl.load(U_ptr + off * 4 + 1)
            uy = tl.load(U_ptr + off * 4 + 2)
            uz = tl.load(U_ptr + off * 4 + 3)
            k_t = tl.load(KHat_ptr + off * 16 + j)
            q_t = tl.load(QHat_ptr + off * 16 + j)
            v_t = tl.load(V_ptr + off * 16 + i)
            gy_t = tl.load(GradY_ptr + off * 16 + i)

            m_pre = al * m_in + (1.0 - al) * w0
            m_rot = _apply_quad_rot_triton(m_pre, uw, ux, uy, uz, idx, ri, is_spin)

            gq_t = tl.sum(m_rot * gy_t[:, None], axis=0)
            tl.store(GradQHat_ptr + off * 16 + j, gq_t)

            pred = tl.sum(m_rot * k_t[None, :], axis=1)
            delta = v_t - pred
            d_damp = tl.div_rn(1.0, tl.sqrt_rn(1.0 + (0.25 / 16.0) * tl.sum(delta * delta, axis=0)))
            w_vec = be * d_damp * delta

            g_w = tl.sum(g_carry * k_t[None, :], axis=1)
            gbe_t = tl.sum(g_w * (d_damp * delta))
            tl.store(GradBeta_ptr + off, gbe_t)

            gw_dot_d = tl.sum(g_w * delta)
            g_delta = (be * d_damp) * (g_w - (0.25 / 16.0) * (d_damp * d_damp) * gw_dot_d * delta)
            tl.store(GradV_ptr + off * 16 + i, g_delta)

            gk_t = tl.sum(g_carry * w_vec[:, None], axis=0) - tl.sum(m_rot * g_delta[:, None], axis=0)
            tl.store(GradKHat_ptr + off * 16 + j, gk_t)

            g_m_rot = g_carry + gy_t[:, None] * q_t[None, :] - g_delta[:, None] * k_t[None, :]

            # Block-diagonal G_R = g_m_rot @ m_pre^T columns 0..3 per row
            gr0 = tl.sum(g_m_rot * tl.gather(m_pre, idx + 0, 0), axis=1)
            gr1 = tl.sum(g_m_rot * tl.gather(m_pre, idx + 1, 0), axis=1)
            gr2 = tl.sum(g_m_rot * tl.gather(m_pre, idx + 2, 0), axis=1)
            gr3 = tl.sum(g_m_rot * tl.gather(m_pre, idx + 3, 0), axis=1)

            gw_s = tl.where(ri == 0, gr0, tl.where(ri == 1, gr1, tl.where(ri == 2, gr2, gr3)))
            gx_s = tl.where(ri == 0, -gr1, tl.where(ri == 1, gr0, tl.where(ri == 2, -gr3, gr2)))
            gy_s = tl.where(ri == 0, -gr2, tl.where(ri == 1, gr3, tl.where(ri == 2, gr0, -gr1)))
            gz_s = tl.where(ri == 0, -gr3, tl.where(ri == 1, -gr2, tl.where(ri == 2, gr1, gr0)))

            gw_a = tl.where(
                ri == 0, 0.0,
                tl.where(ri == 1, -2.0 * uz * gr2 + 2.0 * uy * gr3,
                tl.where(ri == 2, 2.0 * uz * gr1 - 2.0 * ux * gr3, -2.0 * uy * gr1 + 2.0 * ux * gr2)),
            )
            gx_a = tl.where(
                ri == 0, 0.0,
                tl.where(ri == 1, 2.0 * uy * gr2 + 2.0 * uz * gr3,
                tl.where(ri == 2, 2.0 * uy * gr1 - 4.0 * ux * gr2 - 2.0 * uw * gr3,
                         2.0 * uz * gr1 + 2.0 * uw * gr2 - 4.0 * ux * gr3)),
            )
            gy_a = tl.where(
                ri == 0, 0.0,
                tl.where(ri == 1, -4.0 * uy * gr1 + 2.0 * ux * gr2 + 2.0 * uw * gr3,
                tl.where(ri == 2, 2.0 * ux * gr1 + 2.0 * uz * gr3,
                         -2.0 * uw * gr1 + 2.0 * uz * gr2 - 4.0 * uy * gr3)),
            )
            gz_a = tl.where(
                ri == 0, 0.0,
                tl.where(ri == 1, -4.0 * uz * gr1 - 2.0 * uw * gr2 + 2.0 * ux * gr3,
                tl.where(ri == 2, 2.0 * uw * gr1 - 4.0 * uz * gr2 + 2.0 * uy * gr3,
                         2.0 * ux * gr1 + 2.0 * uy * gr2)),
            )

            tl.store(GradU_ptr + off * 4 + 0, tl.sum(tl.where(is_spin, gw_s, gw_a), axis=0))
            tl.store(GradU_ptr + off * 4 + 1, tl.sum(tl.where(is_spin, gx_s, gx_a), axis=0))
            tl.store(GradU_ptr + off * 4 + 2, tl.sum(tl.where(is_spin, gy_s, gy_a), axis=0))
            tl.store(GradU_ptr + off * 4 + 3, tl.sum(tl.where(is_spin, gz_s, gz_a), axis=0))

            # R(w, -x, -y, -z) == R^T(w, x, y, z) algebraically
            g_m_pre = _apply_quad_rot_triton(g_m_rot, uw, -ux, -uy, -uz, idx, ri, is_spin)
            gal_t = tl.sum(g_m_pre * (m_in - w0))
            tl.store(GradAlpha_ptr + off, gal_t)

            g_m_in = al * g_m_pre
            gw0_acc += (1.0 - al) * g_m_pre + tl.where(rst_flag, g_m_in, 0.0)
            g_carry = tl.where(rst_flag, 0.0, g_m_in)

    tl.store(GradW0_ptr + pid * 256 + ij_off, gw0_acc)
    tl.store(GradMInit_ptr + pid * 256 + ij_off, g_carry)


class _TritonGDSOScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, k_hat, q_hat, v, u, alpha, beta, W0, M_init, reset):
        B, T, H, D_H = k_hat.shape
        N_BH = B * H
        CHUNK = 16
        blocks = (T + CHUNK - 1) // CHUNK
        dev = k_hat.device

        k_c = k_hat.float().contiguous()
        q_c = q_hat.float().contiguous()
        v_c = v.float().contiguous()
        u_c = u.float().contiguous()
        al_c = alpha.float().contiguous()
        be_c = beta.float().contiguous()
        w0_c = W0.float().contiguous()
        mi_c = M_init.float().contiguous()
        rst_c = reset.to(torch.float32).contiguous()

        Y = torch.empty((B, T, H, D_H), dtype=torch.float32, device=dev)
        M_last = torch.empty((B, H, D_H, D_H), dtype=torch.float32, device=dev)
        need_grad = any(ctx.needs_input_grad)
        m_bound = torch.empty((N_BH, blocks, D_H, D_H), dtype=torch.float32, device=dev) if need_grad else k_c.new_empty(0)

        _gdso_fwd_kernel[(N_BH,)](
            k_c, q_c, v_c, u_c, al_c, be_c, w0_c, mi_c, rst_c, Y, M_last, m_bound,
            T=T, H=H, D_H=D_H, CHUNK=CHUNK, SAVE_HIST=need_grad, num_warps=2,
        )
        ctx.meta = (B, T, H, D_H, CHUNK)
        ctx.save_for_backward(k_c, q_c, v_c, u_c, al_c, be_c, w0_c, m_bound, rst_c)
        return Y, M_last

    @staticmethod
    def backward(ctx: Any, grad_Y, grad_M_last):
        B, T, H, D_H, CHUNK = ctx.meta
        k_c, q_c, v_c, u_c, al_c, be_c, w0_c, m_bound, rst_c = ctx.saved_tensors
        N_BH = B * H
        dev = k_c.device

        gy_c = torch.zeros((B, T, H, D_H), dtype=torch.float32, device=dev) if grad_Y is None else grad_Y.float().contiguous()
        gml_c = torch.zeros((B, H, D_H, D_H), dtype=torch.float32, device=dev) if grad_M_last is None else grad_M_last.float().contiguous()

        m_scratch = torch.empty((N_BH, CHUNK, D_H, D_H), dtype=torch.float32, device=dev)
        gk = torch.empty_like(k_c)
        gq = torch.empty_like(q_c)
        gv = torch.empty_like(v_c)
        gu = torch.empty_like(u_c)
        gal = torch.empty_like(al_c)
        gbe = torch.empty_like(be_c)
        gw0_b = torch.empty((B, H, D_H, D_H), dtype=torch.float32, device=dev)
        gmi = torch.empty((B, H, D_H, D_H), dtype=torch.float32, device=dev)

        _gdso_bwd_kernel[(N_BH,)](
            k_c, q_c, v_c, u_c, al_c, be_c, w0_c, m_bound, m_scratch, rst_c, gy_c, gml_c,
            gk, gq, gv, gu, gal, gbe, gw0_b, gmi,
            T=T, H=H, CHUNK=CHUNK, num_warps=1,
        )
        return (
            gk if ctx.needs_input_grad[0] else None,
            gq if ctx.needs_input_grad[1] else None,
            gv if ctx.needs_input_grad[2] else None,
            gu if ctx.needs_input_grad[3] else None,
            gal if ctx.needs_input_grad[4] else None,
            gbe if ctx.needs_input_grad[5] else None,
            gw0_b.sum(0) if ctx.needs_input_grad[6] else None,
            gmi if ctx.needs_input_grad[7] else None,
            None,
        )


def triton_gdso_scan(
    k_hat: torch.Tensor,
    q_hat: torch.Tensor,
    v: torch.Tensor,
    u: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    W0: torch.Tensor,
    M_init: torch.Tensor,
    reset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton GDSO scan with CHUNK=16 backward checkpointing."""
    if not k_hat.is_cuda:
        raise ValueError("triton_gdso_scan requires CUDA tensors")
    if k_hat.shape[1] == 0:
        return torch.empty_like(k_hat), M_init.clone()
    return _TritonGDSOScanFn.apply(k_hat, q_hat, v, u, alpha, beta, W0, M_init, reset)


# ==============================================================================
# 2. URSM: Unified Routed-Shifted Slot Memory (J=16 slots x 16 channels)
# ==============================================================================
# Pack scalar/vector per-step inputs into flat `drive [B, T, H, 85]`:
#   [0:4]   mode_base (perm, hold, push, pop)
#   [4:20]  lam (decay in (0, 1) for slots 0..15)
#   [20:28] g_write (write gate for slots 0..7 in PERMUTE)
#   [28:44] v_write (value vector [16] for PERMUTE)
#   [44:48] gates (ah, gh, ap, gp in (0, 1))
#   [48:64] push_in ([16])
#   [64:80] hold_in ([16])
#   [80:96] r_read ([16] softmax read weights over slots 0..15)
URSM_DRIVE_DIM = 96
URSM_TAU = 0.25


def pytorch_ursm_scan(
    P_perm: torch.Tensor,        # [B, T, H, 8, 8]
    drive: torch.Tensor,         # [B, T, H, 96]
    action_state: torch.Tensor,  # [H, 4, 16]
    pop_w1: torch.Tensor,        # [H, 32, 32]
    pop_w2: torch.Tensor,        # [H, 16, 32]
    mu0: torch.Tensor,           # [H, 16, 16]
    init_w: torch.Tensor,        # [B, H, 16]
    init_s: torch.Tensor,        # [B, H, 16, 16]
    reset: torch.Tensor | None = None,  # [B, T]
    collect_probs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact dtype-preserving (FP32 / FP64) reference for URSM."""
    B, T, H, _ = drive.shape
    if T == 0:
        return drive.new_empty((B, 0, H, 16)), init_w.clone(), init_s.clone(), (drive.new_empty((B, 0, H, 4)) if collect_probs else None)
    w = init_w
    s = init_s
    tau = URSM_TAU
    mu0_b = mu0.unsqueeze(0)
    outs, probs = [], []
    for t in range(T):
        if reset is not None:
            rst_b = (reset[:, t] > 0.5).view(B, 1, 1)
            w = w.masked_fill(rst_b, 0.0)
            s = s.masked_fill(rst_b.unsqueeze(-1), 0.0)
        x = drive[:, t]
        s_hat = (s + tau * mu0_b) / (w.unsqueeze(-1) + tau)
        child = s_hat[:, :, 0]
        parent = s_hat[:, :, 1]

        mode_base = x[..., 0:4]
        lam = x[..., 4:20]
        g_write = x[..., 20:28]
        v_write = x[..., 28:44]
        ah, gh, ap, gp = x[..., 44:48].unsqueeze(-1).unbind(-2)
        push_in = x[..., 48:64]
        hold_in = x[..., 64:80]
        r_read = x[..., 80:96]

        logits = mode_base + torch.einsum("hmc,bhc->bhm", action_state, child)
        p = logits.softmax(dim=-1)  # [B, H, 4]
        p_perm, p_hold, p_push, p_pop = (p[..., k] for k in range(4))

        # 1. PERMUTE
        P8 = P_perm[:, t]
        w_p8 = torch.einsum("bhij,bhj->bhi", P8, w[:, :, :8])
        s_p8 = torch.einsum("bhij,bhjc->bhic", P8, s[:, :, :8])
        w_perm = torch.cat([lam[:, :, :8] * w_p8 + g_write, lam[:, :, 8:] * w[:, :, 8:]], dim=-1)
        s_perm = torch.cat([
            lam[:, :, :8, None] * s_p8 + g_write[:, :, :, None] * v_write[:, :, None, :],
            lam[:, :, 8:, None] * s[:, :, 8:],
        ], dim=-2)

        # 2. HOLD
        w_hold_top = ah.squeeze(-1) * w[:, :, 0] + gh.squeeze(-1)
        s_hold_top = ah * s[:, :, 0] + gh * hold_in
        w_hold = torch.cat([w_hold_top.unsqueeze(-1), lam[:, :, 1:] * w[:, :, 1:]], dim=-1)
        s_hold = torch.cat([s_hold_top.unsqueeze(-2), lam[:, :, 1:, None] * s[:, :, 1:]], dim=-2)

        # 3. PUSH
        w_push = torch.cat([torch.ones_like(w[:, :, :1]), w[:, :, :-1]], dim=-1)
        s_push = torch.cat([push_in.unsqueeze(-2), s[:, :, :-1]], dim=-2)

        # 4. POP
        pair = torch.cat([parent, child], dim=-1)
        z = torch.einsum("hjc,bhc->bhj", pop_w1, pair)
        msg = torch.einsum("hcj,bhj->bhc", pop_w2, torch.nn.functional.silu(z))
        pop_top = ap * parent + gp * msg
        w_pop = torch.cat([torch.ones_like(w[:, :, :1]), w[:, :, 2:], torch.zeros_like(w[:, :, :1])], dim=-1)
        s_pop = torch.cat([pop_top.unsqueeze(-2), s[:, :, 2:], torch.zeros_like(s[:, :, :1])], dim=-2)

        w = (
            p_perm[:, :, None] * w_perm
            + p_hold[:, :, None] * w_hold
            + p_push[:, :, None] * w_push
            + p_pop[:, :, None] * w_pop
        )
        s = (
            p_perm[:, :, None, None] * s_perm
            + p_hold[:, :, None, None] * s_hold
            + p_push[:, :, None, None] * s_push
            + p_pop[:, :, None, None] * s_pop
        )
        s_hat_new = (s + tau * mu0_b) / (w.unsqueeze(-1) + tau)
        y_t = torch.einsum("bhj,bhjc->bhc", r_read, s_hat_new)
        outs.append(y_t)
        if collect_probs:
            probs.append(p)
    return torch.stack(outs, dim=1), w, s, (torch.stack(probs, dim=1) if collect_probs else None)


@triton.jit
def _ursm_values(w, s, p8, drive, aw, w1, w2, mu0, slot, chan, j32, m4, prev_idx, next_idx):
    tau = 0.25
    inv_denom = tl.div_rn(1.0, w + tau)
    s_hat = (s + tau * mu0) * inv_denom[:, None]
    child = tl.sum(tl.where(slot[:, None] == 0, s_hat, 0.0), axis=0)
    parent = tl.sum(tl.where(slot[:, None] == 1, s_hat, 0.0), axis=0)

    mode_base = tl.load(drive + m4)
    lam = tl.load(drive + 4 + slot)
    g_write = tl.load(drive + 20 + slot, slot < 8, 0.0)
    v_write = tl.load(drive + 28 + chan)
    ah = tl.load(drive + 44)
    gh = tl.load(drive + 45)
    ap = tl.load(drive + 46)
    gp = tl.load(drive + 47)
    push_in = tl.load(drive + 48 + chan)
    hold_in = tl.load(drive + 64 + chan)

    logits = mode_base + tl.sum(aw * child[None, :], axis=1)
    p = tl.exp(logits - tl.max(logits, 0))
    p = p / tl.sum(p, 0)

    # P16 = diag(P8, I8)
    s_mask = (slot[:, None] < 8) & (chan[None, :] < 8)
    p16 = tl.where(s_mask, p8, tl.where(slot[:, None] == chan[None, :], 1.0, 0.0))

    # 1. PERMUTE
    w_p = tl.sum(p16 * w[None, :], axis=1)
    s_p = tl.dot(p16, s, input_precision="ieee")
    w_perm = lam * w_p + g_write
    s_perm = lam[:, None] * s_p + g_write[:, None] * v_write[None, :]

    # 2. HOLD
    w0 = tl.sum(tl.where(slot == 0, w, 0.0), axis=0)
    s0 = tl.sum(tl.where(slot[:, None] == 0, s, 0.0), axis=0)
    w_hold = tl.where(slot == 0, ah * w0 + gh, lam * w)
    s_hold = tl.where(slot[:, None] == 0, (ah * s0 + gh * hold_in)[None, :], lam[:, None] * s)

    # 3. PUSH
    w_prev = tl.gather(w, tl.maximum(slot - 1, 0), 0)
    s_prev = tl.gather(s, prev_idx, 0)
    w_push = tl.where(slot == 0, 1.0, w_prev)
    s_push = tl.where(slot[:, None] == 0, push_in[None, :], s_prev)

    # 4. POP
    pair = tl.where(j32 < 16, tl.gather(parent, j32 % 16, 0), tl.gather(child, j32 % 16, 0))
    z = tl.sum(w1 * pair[None, :], axis=1)
    sig = tl.sigmoid(z)
    msg = tl.sum(w2 * (z * sig)[None, :], axis=1)
    pop_top = ap * parent + gp * msg
    w_next_s = tl.gather(w, tl.minimum(slot + 1, 15), 0)
    s_next_s = tl.gather(s, next_idx, 0)
    w_pop = tl.where(slot == 0, 1.0, tl.where(slot == 15, 0.0, w_next_s))
    s_pop = tl.where(slot[:, None] == 0, pop_top[None, :], tl.where(slot[:, None] == 15, 0.0, s_next_s))

    p0 = tl.sum(tl.where(m4 == 0, p, 0.0), axis=0)
    p1 = tl.sum(tl.where(m4 == 1, p, 0.0), axis=0)
    p2 = tl.sum(tl.where(m4 == 2, p, 0.0), axis=0)
    p3 = tl.sum(tl.where(m4 == 3, p, 0.0), axis=0)

    w_new = p0 * w_perm + p1 * w_hold + p2 * w_push + p3 * w_pop
    s_new = p0 * s_perm + p1 * s_hold + p2 * s_push + p3 * s_pop

    return (
        w_new, s_new, p, p0, p1, p2, p3,
        w_perm, w_hold, w_push, w_pop,
        s_perm, s_hold, s_push, s_pop,
        s_hat, inv_denom, child, parent, pair, z, sig, msg,
        lam, g_write, v_write, ah, gh, ap, gp, hold_in, p16, w0, s0,
    )


@triton.jit(do_not_specialize=["T"])
def _ursm_fwd_kernel(
    P_ptr, X_ptr, AW_ptr, W1_ptr, W2_ptr, MU0_ptr, INIT_W_ptr, INIT_S_ptr, RESET_ptr,
    Y_ptr, PROBS_ptr, CKPT_W_ptr, CKPT_S_ptr, END_W_ptr, END_S_ptr,
    T, H: tl.constexpr, CHUNK: tl.constexpr,
    HAS_RESET: tl.constexpr, SAVE: tl.constexpr, COLLECT: tl.constexpr,
):
    bh = tl.program_id(0)
    b, h = bh // H, bh % H
    slot = tl.arange(0, 16)
    chan = tl.arange(0, 16)
    j32 = tl.arange(0, 32)
    m4 = tl.arange(0, 4)
    sc_off = slot[:, None] * 16 + chan[None, :]
    prev_idx = tl.broadcast_to(tl.maximum(slot - 1, 0)[:, None], (16, 16))
    next_idx = tl.broadcast_to(tl.minimum(slot + 1, 15)[:, None], (16, 16))
    p8_mask = (slot[:, None] < 8) & (chan[None, :] < 8)
    p8_off = slot[:, None] * 8 + chan[None, :]

    aw = tl.load(AW_ptr + h * 64 + m4[:, None] * 16 + chan[None, :])
    w1 = tl.load(W1_ptr + h * 1024 + j32[:, None] * 32 + j32[None, :])
    w2 = tl.load(W2_ptr + h * 512 + chan[:, None] * 32 + j32[None, :])
    mu0 = tl.load(MU0_ptr + h * 256 + sc_off)
    w = tl.load(INIT_W_ptr + bh * 16 + slot)
    s = tl.load(INIT_S_ptr + bh * 256 + sc_off)
    chunks = tl.cdiv(T, CHUNK)

    for t in range(T):
        if SAVE:
            if t % CHUNK == 0:
                ck = (b * chunks + t // CHUNK) * H + h
                tl.store(CKPT_W_ptr + ck * 16 + slot, w)
                tl.store(CKPT_S_ptr + ck * 256 + sc_off, s)
        if HAS_RESET:
            rst = tl.load(RESET_ptr + b * T + t) > 0.5
            w = tl.where(rst, 0.0, w)
            s = tl.where(rst, 0.0, s)
        at = (b * T + t) * H + h
        p8 = tl.load(P_ptr + at * 64 + p8_off, p8_mask, 0.0)
        w, s, p, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ = _ursm_values(
            w, s, p8, X_ptr + at * 96, aw, w1, w2, mu0, slot, chan, j32, m4, prev_idx, next_idx,
        )
        r_read = tl.load(X_ptr + at * 96 + 80 + slot)
        s_hat_new = (s + 0.25 * mu0) * tl.div_rn(1.0, w + 0.25)[:, None]
        y_t = tl.sum(r_read[:, None] * s_hat_new, axis=0)
        tl.store(Y_ptr + at * 16 + chan, y_t)
        if COLLECT:
            tl.store(PROBS_ptr + at * 4 + m4, p)

    tl.store(END_W_ptr + bh * 16 + slot, w)
    tl.store(END_S_ptr + bh * 256 + sc_off, s)


@triton.jit(do_not_specialize=["T"])
def _ursm_bwd_kernel(
    P_ptr, X_ptr, AW_ptr, W1_ptr, W2_ptr, MU0_ptr, RESET_ptr,
    CKPT_W_ptr, CKPT_S_ptr, REPLAY_W_ptr, REPLAY_S_ptr,
    DY_ptr, DEW_ptr, DES_ptr, DP_OUT_ptr,
    DP_ptr, DX_ptr, DAW_ptr, DW1_ptr, DW2_ptr, DMU0_ptr, DIW_ptr, DIS_ptr,
    T, H: tl.constexpr, CHUNK: tl.constexpr, HAS_RESET: tl.constexpr,
    HAS_DY: tl.constexpr, HAS_DEW: tl.constexpr, HAS_DES: tl.constexpr, HAS_DP_OUT: tl.constexpr,
):
    bh = tl.program_id(0)
    b, h = bh // H, bh % H
    slot = tl.arange(0, 16)
    chan = tl.arange(0, 16)
    j32 = tl.arange(0, 32)
    m4 = tl.arange(0, 4)
    sc_off = slot[:, None] * 16 + chan[None, :]
    prev_idx = tl.broadcast_to(tl.maximum(slot - 1, 0)[:, None], (16, 16))
    next_idx = tl.broadcast_to(tl.minimum(slot + 1, 15)[:, None], (16, 16))
    p8_mask = (slot[:, None] < 8) & (chan[None, :] < 8)
    p8_off = slot[:, None] * 8 + chan[None, :]

    aw = tl.load(AW_ptr + h * 64 + m4[:, None] * 16 + chan[None, :])
    w1 = tl.load(W1_ptr + h * 1024 + j32[:, None] * 32 + j32[None, :])
    w2 = tl.load(W2_ptr + h * 512 + chan[:, None] * 32 + j32[None, :])
    mu0 = tl.load(MU0_ptr + h * 256 + sc_off)

    daw = tl.zeros((4, 16), tl.float32)
    dw1 = tl.zeros((32, 32), tl.float32)
    dw2 = tl.zeros((16, 32), tl.float32)
    dmu0 = tl.zeros((16, 16), tl.float32)
    dw_carry = tl.load(DEW_ptr + bh * 16 + slot) if HAS_DEW else tl.zeros((16,), tl.float32)
    ds_carry = tl.load(DES_ptr + bh * 256 + sc_off) if HAS_DES else tl.zeros((16, 16), tl.float32)

    chunks = tl.cdiv(T, CHUNK)
    for reverse_chunk in range(chunks):
        chunk = chunks - 1 - reverse_chunk
        start = chunk * CHUNK
        steps = tl.minimum(CHUNK, T - start)
        ck = (b * chunks + chunk) * H + h
        ew = tl.load(CKPT_W_ptr + ck * 16 + slot)
        es = tl.load(CKPT_S_ptr + ck * 256 + sc_off)

        if CHUNK > 1:
            w = ew
            s = es
            for k in range(steps - 1):
                t = start + k
                if HAS_RESET:
                    rst = tl.load(RESET_ptr + b * T + t) > 0.5
                    w = tl.where(rst, 0.0, w)
                    s = tl.where(rst, 0.0, s)
                at = (b * T + t) * H + h
                p8 = tl.load(P_ptr + at * 64 + p8_off, p8_mask, 0.0)
                w, s, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ = _ursm_values(
                    w, s, p8, X_ptr + at * 96, aw, w1, w2, mu0, slot, chan, j32, m4, prev_idx, next_idx,
                )
                tl.store(REPLAY_W_ptr + (bh * (CHUNK - 1) + k) * 16 + slot, w)
                tl.store(REPLAY_S_ptr + (bh * (CHUNK - 1) + k) * 256 + sc_off, s)

        for k in range(steps):
            offset = steps - 1 - k
            t = start + offset
            w = ew
            s = es
            if CHUNK > 1:
                w = tl.load(REPLAY_W_ptr + (bh * (CHUNK - 1) + offset - 1) * 16 + slot, offset > 0, ew)
                s = tl.load(REPLAY_S_ptr + (bh * (CHUNK - 1) + offset - 1) * 256 + sc_off, offset > 0, es)
            cut = False
            if HAS_RESET:
                cut = tl.load(RESET_ptr + b * T + t) > 0.5
                w = tl.where(cut, 0.0, w)
                s = tl.where(cut, 0.0, s)

            at = (b * T + t) * H + h
            p8 = tl.load(P_ptr + at * 64 + p8_off, p8_mask, 0.0)
            (
                w_new, s_new, p, p0, p1, p2, p3,
                w_perm, w_hold, w_push, w_pop,
                s_perm, s_hold, s_push, s_pop,
                s_hat, inv_denom, child, parent, pair, z, sig, msg,
                lam, g_write, v_write, ah, gh, ap, gp, hold_in, p16, w0, s0,
            ) = _ursm_values(
                w, s, p8, X_ptr + at * 96, aw, w1, w2, mu0, slot, chan, j32, m4, prev_idx, next_idx,
            )

            # Readout y_t = sum_j r_read[j] * s_hat_new[j]
            dw_tot = dw_carry
            ds_tot = ds_carry
            if HAS_DY:
                dy = tl.load(DY_ptr + at * 16 + chan)
                r_read = tl.load(X_ptr + at * 96 + 80 + slot)
                inv_dn = tl.div_rn(1.0, w_new + 0.25)
                s_hat_new = (s_new + 0.25 * mu0) * inv_dn[:, None]
                dr_read = tl.sum(s_hat_new * dy[None, :], axis=1)
                tl.store(DX_ptr + at * 96 + 80 + slot, dr_read)
                ds_hat_new = r_read[:, None] * dy[None, :]
                ds_from_y = ds_hat_new * inv_dn[:, None]
                dw_from_y = -tl.sum(ds_hat_new * s_hat_new, axis=1) * inv_dn
                dmu0 += 0.25 * ds_from_y
                ds_tot += ds_from_y
                dw_tot += dw_from_y
            else:
                tl.store(DX_ptr + at * 96 + 80 + slot, tl.zeros((16,), tl.float32))

            # Probabilities gradient
            dp_w = tl.where(m4 == 0, tl.sum(dw_tot * w_perm, 0),
                   tl.where(m4 == 1, tl.sum(dw_tot * w_hold, 0),
                   tl.where(m4 == 2, tl.sum(dw_tot * w_push, 0), tl.sum(dw_tot * w_pop, 0))))
            dp_s = tl.where(m4 == 0, tl.sum(ds_tot * s_perm),
                   tl.where(m4 == 1, tl.sum(ds_tot * s_hold),
                   tl.where(m4 == 2, tl.sum(ds_tot * s_push), tl.sum(ds_tot * s_pop))))
            dp = dp_w + dp_s
            if HAS_DP_OUT:
                dp += tl.load(DP_OUT_ptr + at * 4 + m4)
            dlogits = p * (dp - tl.sum(p * dp, axis=0))
            tl.store(DX_ptr + at * 96 + m4, dlogits)
            daw += dlogits[:, None] * child[None, :]
            dchild = tl.sum(aw * dlogits[:, None], axis=0)

            # Candidate gradients
            dw_perm = p0 * dw_tot
            ds_perm = p0 * ds_tot
            dw_hold = p1 * dw_tot
            ds_hold = p1 * ds_tot
            dw_push = p2 * dw_tot
            ds_push = p2 * ds_tot
            dw_pop = p3 * dw_tot
            ds_pop = p3 * ds_tot

            # 1. PERMUTE backward
            w_p = tl.sum(p16 * w[None, :], axis=1)
            s_p = tl.dot(p16, s, input_precision="ieee")
            dlam_perm = dw_perm * w_p + tl.sum(ds_perm * s_p, axis=1)
            # Vector per-slot gradient for g_write (slots 0..7):
            dg_write_vec = dw_perm + tl.sum(ds_perm * v_write[None, :], axis=1)
            tl.store(DX_ptr + at * 96 + 20 + slot, dg_write_vec, slot < 8)
            dv_write = tl.sum(tl.where(slot[:, None] < 8, ds_perm * g_write[:, None], 0.0), axis=0)
            tl.store(DX_ptr + at * 96 + 28 + chan, dv_write)

            dw_p = lam * dw_perm
            ds_p = lam[:, None] * ds_perm
            dp8 = dw_p[:, None] * w[None, :] + tl.dot(ds_p, tl.trans(s), input_precision="ieee")
            tl.store(DP_ptr + at * 64 + p8_off, dp8, p8_mask)
            dw_from_perm = tl.sum(p16 * dw_p[:, None], axis=0)
            ds_from_perm = tl.dot(tl.trans(p16), ds_p, input_precision="ieee")

            # 2. HOLD backward
            dw_hold0 = tl.sum(tl.where(slot == 0, dw_hold, 0.0), axis=0)
            ds_hold0 = tl.sum(tl.where(slot[:, None] == 0, ds_hold, 0.0), axis=0)
            dlam_hold = tl.where(slot > 0, dw_hold * w + tl.sum(ds_hold * s, axis=1), 0.0)
            tl.store(DX_ptr + at * 96 + 4 + slot, dlam_perm + dlam_hold)

            dah = dw_hold0 * w0 + tl.sum(ds_hold0 * s0, axis=0)
            dgh = dw_hold0 + tl.sum(ds_hold0 * hold_in, axis=0)
            dhold_in = gh * ds_hold0
            tl.store(DX_ptr + at * 96 + 64 + chan, dhold_in)
            dw_from_hold = tl.where(slot == 0, ah * dw_hold0, tl.where(slot > 0, lam * dw_hold, 0.0))
            ds_from_hold = tl.where(slot[:, None] == 0, (ah * ds_hold0)[None, :], tl.where(slot[:, None] > 0, lam[:, None] * ds_hold, 0.0))

            # 3. PUSH backward
            dpush_in = tl.sum(tl.where(slot[:, None] == 0, ds_push, 0.0), axis=0)
            tl.store(DX_ptr + at * 96 + 48 + chan, dpush_in)
            dw_push_next = tl.gather(dw_push, tl.minimum(slot + 1, 15), 0)
            ds_push_next = tl.gather(ds_push, next_idx, 0)
            dw_from_push = tl.where(slot < 15, dw_push_next, 0.0)
            ds_from_push = tl.where(slot[:, None] < 15, ds_push_next, 0.0)

            # 4. POP backward
            ds_pop0 = tl.sum(tl.where(slot[:, None] == 0, ds_pop, 0.0), axis=0)
            dap = tl.sum(ds_pop0 * parent, axis=0)
            dgp = tl.sum(ds_pop0 * msg, axis=0)
            tl.store(DX_ptr + at * 96 + 44, dah)
            tl.store(DX_ptr + at * 96 + 45, dgh)
            tl.store(DX_ptr + at * 96 + 46, dap)
            tl.store(DX_ptr + at * 96 + 47, dgp)

            dmsg = gp * ds_pop0
            dz = tl.sum(w2 * dmsg[:, None], axis=0) * sig * (1.0 + z * (1.0 - sig))
            dpair = tl.sum(w1 * dz[:, None], axis=0)
            dw2 += dmsg[:, None] * (z * sig)[None, :]
            dw1 += dz[:, None] * pair[None, :]
            dparent = ap * ds_pop0 + tl.gather(dpair, chan, 0)
            dchild += tl.gather(dpair, chan + 16, 0)

            dw_pop_prev = tl.gather(dw_pop, tl.maximum(slot - 1, 0), 0)
            ds_pop_prev = tl.gather(ds_pop, prev_idx, 0)
            dw_from_pop = tl.where(slot >= 2, dw_pop_prev, 0.0)
            ds_from_pop = tl.where(slot[:, None] >= 2, ds_pop_prev, 0.0)

            # Backprop through child = s_hat[0], parent = s_hat[1]
            # s_hat[0] = (s[0] + 0.25*mu0[0]) * inv_denom[0]
            ds_hat = tl.where(slot[:, None] == 0, dchild[None, :], tl.where(slot[:, None] == 1, dparent[None, :], 0.0))
            dmu0 += 0.25 * inv_denom[:, None] * ds_hat
            ds_from_hat = inv_denom[:, None] * ds_hat
            dw_from_hat = -tl.sum(ds_hat * s_hat, axis=1) * inv_denom

            dw_prev = dw_from_perm + dw_from_hold + dw_from_push + dw_from_pop + dw_from_hat
            ds_prev = ds_from_perm + ds_from_hold + ds_from_push + ds_from_pop + ds_from_hat
            if HAS_RESET:
                dw_carry = tl.where(cut, 0.0, dw_prev)
                ds_carry = tl.where(cut, 0.0, ds_prev)
            else:
                dw_carry = dw_prev
                ds_carry = ds_prev

    tl.store(DAW_ptr + bh * 64 + m4[:, None] * 16 + chan[None, :], daw)
    tl.store(DW1_ptr + bh * 1024 + j32[:, None] * 32 + j32[None, :], dw1)
    tl.store(DW2_ptr + bh * 512 + chan[:, None] * 32 + j32[None, :], dw2)
    tl.store(DMU0_ptr + bh * 256 + sc_off, dmu0)
    tl.store(DIW_ptr + bh * 16 + slot, dw_carry)
    tl.store(DIS_ptr + bh * 256 + sc_off, ds_carry)


class _TritonURSMScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, P_perm, drive, action_state, pop_w1, pop_w2, mu0, init_w, init_s, reset, collect_probs, save):
        B, T, H, _ = drive.shape
        CHUNK = 16
        dev = drive.device
        P_c = P_perm.float().contiguous()
        X_c = drive.float().contiguous()
        AW_c = action_state.float().contiguous()
        W1_c = pop_w1.float().contiguous()
        W2_c = pop_w2.float().contiguous()
        MU_c = mu0.float().contiguous()
        IW_c = init_w.float().contiguous()
        IS_c = init_s.float().contiguous()
        rst_c = reset.to(torch.float32).contiguous() if reset is not None else None

        Y = torch.empty((B, T, H, 16), dtype=torch.float32, device=dev)
        end_w = torch.empty_like(IW_c)
        end_s = torch.empty_like(IS_c)
        probs = torch.empty((B, T, H, 4), dtype=torch.float32, device=dev) if collect_probs else None
        chunks = triton.cdiv(T, CHUNK)
        ckpt_w = torch.empty((B, chunks, H, 16), dtype=torch.float32, device=dev) if save else None
        ckpt_s = torch.empty((B, chunks, H, 16, 16), dtype=torch.float32, device=dev) if save else None

        _ursm_fwd_kernel[(B * H,)](
            P_c, X_c, AW_c, W1_c, W2_c, MU_c, IW_c, IS_c, rst_c,
            Y, probs, ckpt_w, ckpt_s, end_w, end_s,
            T, H=H, CHUNK=CHUNK, HAS_RESET=rst_c is not None, SAVE=save, COLLECT=collect_probs, num_warps=1,
        )
        if save:
            ctx.save_for_backward(P_c, X_c, AW_c, W1_c, W2_c, MU_c, rst_c, ckpt_w, ckpt_s)
            ctx.meta = (B, T, H, CHUNK if T > 1 else 1)
            ctx.set_materialize_grads(False)
        return Y, end_w, end_s, probs

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, dy, dew, des, dp_out):
        P_c, X_c, AW_c, W1_c, W2_c, MU_c, rst_c, ckpt_w, ckpt_s = ctx.saved_tensors
        B, T, H, chunk = ctx.meta
        N_BH = B * H
        dev = X_c.device
        replay_w = X_c.new_empty((N_BH, chunk - 1, 16)) if chunk > 1 and T > 1 else None
        replay_s = X_c.new_empty((N_BH, chunk - 1, 16, 16)) if chunk > 1 and T > 1 else None
        dp = torch.empty_like(P_c)
        dx = torch.empty_like(X_c)
        daw = X_c.new_empty((B, *AW_c.shape))
        dw1 = X_c.new_empty((B, *W1_c.shape))
        dw2 = X_c.new_empty((B, *W2_c.shape))
        dmu0 = X_c.new_empty((B, *MU_c.shape))
        diw = X_c.new_empty((B, H, 16))
        dis = X_c.new_empty((B, H, 16, 16))

        _ursm_bwd_kernel[(N_BH,)](
            P_c, X_c, AW_c, W1_c, W2_c, MU_c, rst_c,
            ckpt_w, ckpt_s, replay_w, replay_s,
            dy.float().contiguous() if dy is not None else None,
            dew.float().contiguous() if dew is not None else None,
            des.float().contiguous() if des is not None else None,
            dp_out.float().contiguous() if dp_out is not None else None,
            dp, dx, daw, dw1, dw2, dmu0, diw, dis,
            T, H=H, CHUNK=chunk, HAS_RESET=rst_c is not None,
            HAS_DY=dy is not None, HAS_DEW=dew is not None, HAS_DES=des is not None,
            HAS_DP_OUT=dp_out is not None, num_warps=1,
        )
        return (
            dp, dx, daw.sum(0), dw1.sum(0), dw2.sum(0), dmu0.sum(0), diw, dis,
            None, None, None,
        )


def triton_ursm_scan(
    P_perm: torch.Tensor,
    drive: torch.Tensor,
    action_state: torch.Tensor,
    pop_w1: torch.Tensor,
    pop_w2: torch.Tensor,
    mu0: torch.Tensor,
    init_w: torch.Tensor,
    init_s: torch.Tensor,
    reset: torch.Tensor | None = None,
    collect_probs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused Triton URSM scan with CHUNK=16 backward checkpointing."""
    if not drive.is_cuda:
        raise ValueError("triton_ursm_scan requires CUDA tensors")
    B, T, H, _ = drive.shape
    if T == 0:
        return drive.new_empty((B, 0, H, 16)), init_w.clone(), init_s.clone(), (drive.new_empty((B, 0, H, 4)) if collect_probs else None)
    tensors = (P_perm, drive, action_state, pop_w1, pop_w2, mu0, init_w, init_s)
    save = torch.is_grad_enabled() and any(t.requires_grad for t in tensors)
    return _TritonURSMScanFn.apply(
        P_perm, drive, action_state, pop_w1, pop_w2, mu0, init_w, init_s,
        reset.detach().contiguous() if reset is not None else None,
        collect_probs, save,
    )
