"""Fused register-resident Triton forward+backward scan kernels for Gate 2b baselines.

Kernels:
1. GatedDeltaNetLayer:  S in R^{32 x 16} per (B, H)
2. DeltaProductLayer:   S in R^{32 x 16} per (B, H), n_h=2 sequential Householder steps in registers
3. FixedGaugeFieldLayer: M in R^{16 x 4} per (B, H, J), gauge rotation U in SO(4) + delta update in registers
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _gated_deltanet_fwd_kernel(
    S_init_ptr,   # [N_BH, 32, 16]
    K_ptr,        # [N_BH, T, 16]
    V_ptr,        # [N_BH, T, 32]
    Q_ptr,        # [N_BH, T, 16]
    Alpha_ptr,    # [N_BH, T]
    Beta_ptr,     # [N_BH, T]
    Reset_ptr,    # [B, T]
    O_ptr,        # [N_BH, T, 32]
    S_last_ptr,   # [N_BH, 32, 16]
    S_hist_ptr,   # [N_BH, T, 32, 16]
    T: tl.constexpr,
    H: tl.constexpr,
    SAVE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    iv = tl.arange(0, 32)
    ik = tl.arange(0, 16)

    s_off = pid * 512 + iv[:, None] * 16 + ik[None, :]
    S = tl.load(S_init_ptr + s_off)

    for t in range(T):
        if SAVE_HIST:
            tl.store(S_hist_ptr + (pid * T + t) * 512 + iv[:, None] * 16 + ik[None, :], S)
        rst = tl.load(Reset_ptr + b * T + t)
        a = tl.load(Alpha_ptr + pid * T + t) * (1.0 - rst)
        beta = tl.load(Beta_ptr + pid * T + t)
        S_eff = a * S

        k = tl.load(K_ptr + (pid * T + t) * 16 + ik)
        v = tl.load(V_ptr + (pid * T + t) * 32 + iv)
        q = tl.load(Q_ptr + (pid * T + t) * 16 + ik)

        o = tl.sum(S_eff * q[None, :], axis=1)
        tl.store(O_ptr + (pid * T + t) * 32 + iv, o)

        sk = tl.sum(S_eff * k[None, :], axis=1)
        err = v - sk
        S = S_eff + (beta * err)[:, None] * k[None, :]

    tl.store(S_last_ptr + s_off, S)


@triton.jit
def _gated_deltanet_bwd_kernel(
    K_ptr, V_ptr, Q_ptr, Alpha_ptr, Beta_ptr, Reset_ptr, S_hist_ptr,
    GO_ptr, GS_last_ptr,
    GK_ptr, GV_ptr, GQ_ptr, GAlpha_ptr, GBeta_ptr, GS_init_ptr,
    T: tl.constexpr,
    H: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    iv = tl.arange(0, 32)
    ik = tl.arange(0, 16)

    s_off = pid * 512 + iv[:, None] * 16 + ik[None, :]
    gS = tl.load(GS_last_ptr + s_off)

    for step_rev in range(T):
        t = T - 1 - step_rev
        S_prev = tl.load(S_hist_ptr + (pid * T + t) * 512 + iv[:, None] * 16 + ik[None, :])
        rst = tl.load(Reset_ptr + b * T + t)
        one_m_rst = 1.0 - rst
        a = tl.load(Alpha_ptr + pid * T + t)
        a_eff = a * one_m_rst
        beta = tl.load(Beta_ptr + pid * T + t)
        S_eff = a_eff * S_prev

        k = tl.load(K_ptr + (pid * T + t) * 16 + ik)
        v = tl.load(V_ptr + (pid * T + t) * 32 + iv)
        q = tl.load(Q_ptr + (pid * T + t) * 16 + ik)
        go = tl.load(GO_ptr + (pid * T + t) * 32 + iv)

        sk = tl.sum(S_eff * k[None, :], axis=1)
        err = v - sk
        gS_dot_k = tl.sum(gS * k[None, :], axis=1)
        g_err = beta * gS_dot_k
        g_beta = tl.sum(err * gS_dot_k, axis=0)

        gk = tl.sum((beta * err)[:, None] * gS, axis=0) - tl.sum(g_err[:, None] * S_eff, axis=0)
        gv = g_err
        gS_eff = gS - g_err[:, None] * k[None, :]

        # Readout backward: o = S_eff @ q
        gq = tl.sum(go[:, None] * S_eff, axis=0)
        gS_eff += go[:, None] * q[None, :]

        ga = one_m_rst * tl.sum(tl.sum(gS_eff * S_prev, axis=1), axis=0)
        gS = a_eff * gS_eff

        tl.store(GK_ptr + (pid * T + t) * 16 + ik, gk)
        tl.store(GV_ptr + (pid * T + t) * 32 + iv, gv)
        tl.store(GQ_ptr + (pid * T + t) * 16 + ik, gq)
        tl.store(GAlpha_ptr + pid * T + t, ga)
        tl.store(GBeta_ptr + pid * T + t, g_beta)

    tl.store(GS_init_ptr + s_off, gS)


class _TritonGatedDeltaNetFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, k: torch.Tensor, v: torch.Tensor, q: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor, S_init: torch.Tensor, reset: torch.Tensor):
        B, T, H, _ = k.shape
        N_BH = B * H
        dev = k.device
        k_f = k.permute(0, 2, 1, 3).contiguous().view(N_BH, T, 16)
        v_f = v.permute(0, 2, 1, 3).contiguous().view(N_BH, T, 32)
        q_f = q.permute(0, 2, 1, 3).contiguous().view(N_BH, T, 16)
        a_f = alpha.permute(0, 2, 1).contiguous().view(N_BH, T)
        b_f = beta.permute(0, 2, 1).contiguous().view(N_BH, T)
        si_f = S_init.contiguous().view(N_BH, 32, 16)
        rst_f = reset.to(torch.float32).contiguous()

        o_f = torch.empty((N_BH, T, 32), dtype=torch.float32, device=dev)
        sl_f = torch.empty((N_BH, 32, 16), dtype=torch.float32, device=dev)
        need_grad = any(ctx.needs_input_grad)
        sh_f = torch.empty((N_BH, T, 32, 16), dtype=torch.float32, device=dev) if need_grad else k_f.new_empty(0)

        _gated_deltanet_fwd_kernel[(N_BH,)](
            si_f, k_f, v_f, q_f, a_f, b_f, rst_f, o_f, sl_f, sh_f, T=T, H=H, SAVE_HIST=need_grad, num_warps=4
        )
        ctx.meta = (B, T, H)
        ctx.save_for_backward(k_f, v_f, q_f, a_f, b_f, rst_f, sh_f)
        return o_f.view(B, H, T, 32).permute(0, 2, 1, 3).contiguous(), sl_f.view(B, H, 32, 16)

    @staticmethod
    def backward(ctx: Any, go: torch.Tensor | None, gsl: torch.Tensor | None):
        B, T, H = ctx.meta
        k_f, v_f, q_f, a_f, b_f, rst_f, sh_f = ctx.saved_tensors
        N_BH = B * H
        dev = k_f.device
        go_f = torch.zeros((N_BH, T, 32), dtype=torch.float32, device=dev) if go is None else go.permute(0, 2, 1, 3).contiguous().view(N_BH, T, 32)
        gsl_f = torch.zeros((N_BH, 32, 16), dtype=torch.float32, device=dev) if gsl is None else gsl.contiguous().view(N_BH, 32, 16)

        gk_f = torch.empty_like(k_f)
        gv_f = torch.empty_like(v_f)
        gq_f = torch.empty_like(q_f)
        ga_f = torch.empty_like(a_f)
        gb_f = torch.empty_like(b_f)
        gsi_f = torch.empty((N_BH, 32, 16), dtype=torch.float32, device=dev)

        _gated_deltanet_bwd_kernel[(N_BH,)](
            k_f, v_f, q_f, a_f, b_f, rst_f, sh_f, go_f, gsl_f,
            gk_f, gv_f, gq_f, ga_f, gb_f, gsi_f, T=T, H=H, num_warps=4,
        )
        return (
            gk_f.view(B, H, T, 16).permute(0, 2, 1, 3).contiguous(),
            gv_f.view(B, H, T, 32).permute(0, 2, 1, 3).contiguous(),
            gq_f.view(B, H, T, 16).permute(0, 2, 1, 3).contiguous(),
            ga_f.view(B, H, T).permute(0, 2, 1).contiguous(),
            gb_f.view(B, H, T).permute(0, 2, 1).contiguous(),
            gsi_f.view(B, H, 32, 16),
            None,
        )


@triton.jit
def _deltaproduct_fwd_kernel(
    S_init_ptr,
    K0_ptr, V0_ptr, B0_ptr,
    K1_ptr, V1_ptr, B1_ptr,
    Q_ptr, Alpha_ptr, Reset_ptr,
    O_ptr, S_last_ptr, S_hist_ptr,
    T: tl.constexpr,
    H: tl.constexpr,
    SAVE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    iv = tl.arange(0, 32)
    ik = tl.arange(0, 16)

    s_off = pid * 512 + iv[:, None] * 16 + ik[None, :]
    S = tl.load(S_init_ptr + s_off)

    for t in range(T):
        if SAVE_HIST:
            tl.store(S_hist_ptr + (pid * T + t) * 512 + iv[:, None] * 16 + ik[None, :], S)
        rst = tl.load(Reset_ptr + b * T + t)
        a = tl.load(Alpha_ptr + pid * T + t) * (1.0 - rst)
        S0 = a * S

        q = tl.load(Q_ptr + (pid * T + t) * 16 + ik)
        o = tl.sum(S0 * q[None, :], axis=1)
        tl.store(O_ptr + (pid * T + t) * 32 + iv, o)

        k0 = tl.load(K0_ptr + (pid * T + t) * 16 + ik)
        v0 = tl.load(V0_ptr + (pid * T + t) * 32 + iv)
        b0 = tl.load(B0_ptr + pid * T + t)
        err0 = v0 - tl.sum(S0 * k0[None, :], axis=1)
        S1 = S0 + (b0 * err0)[:, None] * k0[None, :]

        k1 = tl.load(K1_ptr + (pid * T + t) * 16 + ik)
        v1 = tl.load(V1_ptr + (pid * T + t) * 32 + iv)
        b1 = tl.load(B1_ptr + pid * T + t)
        err1 = v1 - tl.sum(S1 * k1[None, :], axis=1)
        S = S1 + (b1 * err1)[:, None] * k1[None, :]

    tl.store(S_last_ptr + s_off, S)


@triton.jit
def _deltaproduct_bwd_kernel(
    K0_ptr, V0_ptr, B0_ptr,
    K1_ptr, V1_ptr, B1_ptr,
    Q_ptr, Alpha_ptr, Reset_ptr, S_hist_ptr,
    GO_ptr, GS_last_ptr,
    GK0_ptr, GV0_ptr, GB0_ptr,
    GK1_ptr, GV1_ptr, GB1_ptr,
    GQ_ptr, GAlpha_ptr, GS_init_ptr,
    T: tl.constexpr,
    H: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    iv = tl.arange(0, 32)
    ik = tl.arange(0, 16)

    s_off = pid * 512 + iv[:, None] * 16 + ik[None, :]
    gS = tl.load(GS_last_ptr + s_off)

    for step_rev in range(T):
        t = T - 1 - step_rev
        S_prev = tl.load(S_hist_ptr + (pid * T + t) * 512 + iv[:, None] * 16 + ik[None, :])
        rst = tl.load(Reset_ptr + b * T + t)
        one_m_rst = 1.0 - rst
        a = tl.load(Alpha_ptr + pid * T + t)
        a_eff = a * one_m_rst
        S0 = a_eff * S_prev

        k0 = tl.load(K0_ptr + (pid * T + t) * 16 + ik)
        v0 = tl.load(V0_ptr + (pid * T + t) * 32 + iv)
        b0 = tl.load(B0_ptr + pid * T + t)
        err0 = v0 - tl.sum(S0 * k0[None, :], axis=1)
        S1 = S0 + (b0 * err0)[:, None] * k0[None, :]

        k1 = tl.load(K1_ptr + (pid * T + t) * 16 + ik)
        v1 = tl.load(V1_ptr + (pid * T + t) * 32 + iv)
        b1 = tl.load(B1_ptr + pid * T + t)
        err1 = v1 - tl.sum(S1 * k1[None, :], axis=1)

        # Backward step 1 (S1 -> S2)
        gS_dot_k1 = tl.sum(gS * k1[None, :], axis=1)
        g_err1 = b1 * gS_dot_k1
        gb1 = tl.sum(err1 * gS_dot_k1, axis=0)
        gk1 = tl.sum((b1 * err1)[:, None] * gS, axis=0) - tl.sum(g_err1[:, None] * S1, axis=0)
        gv1 = g_err1
        gS1 = gS - g_err1[:, None] * k1[None, :]

        # Backward step 0 (S0 -> S1)
        gS1_dot_k0 = tl.sum(gS1 * k0[None, :], axis=1)
        g_err0 = b0 * gS1_dot_k0
        gb0 = tl.sum(err0 * gS1_dot_k0, axis=0)
        gk0 = tl.sum((b0 * err0)[:, None] * gS1, axis=0) - tl.sum(g_err0[:, None] * S0, axis=0)
        gv0 = g_err0
        gS0 = gS1 - g_err0[:, None] * k0[None, :]

        # Readout o = S0 @ q
        q = tl.load(Q_ptr + (pid * T + t) * 16 + ik)
        go = tl.load(GO_ptr + (pid * T + t) * 32 + iv)
        gq = tl.sum(go[:, None] * S0, axis=0)
        gS0 += go[:, None] * q[None, :]

        ga = one_m_rst * tl.sum(tl.sum(gS0 * S_prev, axis=1), axis=0)
        gS = a_eff * gS0

        tl.store(GK0_ptr + (pid * T + t) * 16 + ik, gk0)
        tl.store(GV0_ptr + (pid * T + t) * 32 + iv, gv0)
        tl.store(GB0_ptr + pid * T + t, gb0)
        tl.store(GK1_ptr + (pid * T + t) * 16 + ik, gk1)
        tl.store(GV1_ptr + (pid * T + t) * 32 + iv, gv1)
        tl.store(GB1_ptr + pid * T + t, gb1)
        tl.store(GQ_ptr + (pid * T + t) * 16 + ik, gq)
        tl.store(GAlpha_ptr + pid * T + t, ga)

    tl.store(GS_init_ptr + s_off, gS)


class _TritonDeltaProductFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, k0, v0, b0, k1, v1, b1, q, alpha, S_init, reset):
        B, T, H, _ = k0.shape
        N_BH = B * H
        dev = k0.device
        k0_f = k0.permute(0, 2, 1, 3).contiguous().view(N_BH, T, 16)
        v0_f = v0.permute(0, 2, 1, 3).contiguous().view(N_BH, T, 32)
        b0_f = b0.permute(0, 2, 1).contiguous().view(N_BH, T)
        k1_f = k1.permute(0, 2, 1, 3).contiguous().view(N_BH, T, 16)
        v1_f = v1.permute(0, 2, 1, 3).contiguous().view(N_BH, T, 32)
        b1_f = b1.permute(0, 2, 1).contiguous().view(N_BH, T)
        q_f = q.permute(0, 2, 1, 3).contiguous().view(N_BH, T, 16)
        a_f = alpha.permute(0, 2, 1).contiguous().view(N_BH, T)
        si_f = S_init.contiguous().view(N_BH, 32, 16)
        rst_f = reset.to(torch.float32).contiguous()

        o_f = torch.empty((N_BH, T, 32), dtype=torch.float32, device=dev)
        sl_f = torch.empty((N_BH, 32, 16), dtype=torch.float32, device=dev)
        need_grad = any(ctx.needs_input_grad)
        sh_f = torch.empty((N_BH, T, 32, 16), dtype=torch.float32, device=dev) if need_grad else k0_f.new_empty(0)

        _deltaproduct_fwd_kernel[(N_BH,)](
            si_f, k0_f, v0_f, b0_f, k1_f, v1_f, b1_f, q_f, a_f, rst_f,
            o_f, sl_f, sh_f, T=T, H=H, SAVE_HIST=need_grad, num_warps=4,
        )
        ctx.meta = (B, T, H)
        ctx.save_for_backward(k0_f, v0_f, b0_f, k1_f, v1_f, b1_f, q_f, a_f, rst_f, sh_f)
        return o_f.view(B, H, T, 32).permute(0, 2, 1, 3).contiguous(), sl_f.view(B, H, 32, 16)

    @staticmethod
    def backward(ctx: Any, go, gsl):
        B, T, H = ctx.meta
        k0_f, v0_f, b0_f, k1_f, v1_f, b1_f, q_f, a_f, rst_f, sh_f = ctx.saved_tensors
        N_BH = B * H
        dev = k0_f.device
        go_f = torch.zeros((N_BH, T, 32), dtype=torch.float32, device=dev) if go is None else go.permute(0, 2, 1, 3).contiguous().view(N_BH, T, 32)
        gsl_f = torch.zeros((N_BH, 32, 16), dtype=torch.float32, device=dev) if gsl is None else gsl.contiguous().view(N_BH, 32, 16)

        gk0_f, gv0_f, gb0_f = torch.empty_like(k0_f), torch.empty_like(v0_f), torch.empty_like(b0_f)
        gk1_f, gv1_f, gb1_f = torch.empty_like(k1_f), torch.empty_like(v1_f), torch.empty_like(b1_f)
        gq_f, ga_f = torch.empty_like(q_f), torch.empty_like(a_f)
        gsi_f = torch.empty((N_BH, 32, 16), dtype=torch.float32, device=dev)

        _deltaproduct_bwd_kernel[(N_BH,)](
            k0_f, v0_f, b0_f, k1_f, v1_f, b1_f, q_f, a_f, rst_f, sh_f, go_f, gsl_f,
            gk0_f, gv0_f, gb0_f, gk1_f, gv1_f, gb1_f, gq_f, ga_f, gsi_f, T=T, H=H, num_warps=4,
        )
        return (
            gk0_f.view(B, H, T, 16).permute(0, 2, 1, 3).contiguous(),
            gv0_f.view(B, H, T, 32).permute(0, 2, 1, 3).contiguous(),
            gb0_f.view(B, H, T).permute(0, 2, 1).contiguous(),
            gk1_f.view(B, H, T, 16).permute(0, 2, 1, 3).contiguous(),
            gv1_f.view(B, H, T, 32).permute(0, 2, 1, 3).contiguous(),
            gb1_f.view(B, H, T).permute(0, 2, 1).contiguous(),
            gq_f.view(B, H, T, 16).permute(0, 2, 1, 3).contiguous(),
            ga_f.view(B, H, T).permute(0, 2, 1).contiguous(),
            gsi_f.view(B, H, 32, 16),
            None,
        )


@triton.jit
def _fixed_gaugefield_fwd_kernel(
    M_init_ptr,  # [N_BHJ, 16, 4]
    K_ptr,       # [N_BHJ, T, 4]
    V_ptr,       # [N_BHJ, T, 16]
    Q_ptr,       # [N_BH, T, 4]
    Lam_ptr,     # [N_BHJ, T]
    Beta_ptr,    # [N_BHJ, T]
    U_ptr,       # [N_BHJ, T, 4, 4]
    Reset_ptr,   # [B, T]
    O_ptr,       # [N_BHJ, T, 16]
    M_last_ptr,  # [N_BHJ, 16, 4]
    M_hist_ptr,  # [N_BHJ, T, 16, 4]
    T: tl.constexpr,
    H: tl.constexpr,
    J: tl.constexpr,
    SAVE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = pid // J
    b = bh // H
    iv = tl.arange(0, 16)
    ik = tl.arange(0, 4)

    m_off = pid * 64 + iv[:, None] * 4 + ik[None, :]
    M = tl.load(M_init_ptr + m_off)

    for t in range(T):
        if SAVE_HIST:
            tl.store(M_hist_ptr + (pid * T + t) * 64 + iv[:, None] * 4 + ik[None, :], M)
        rst = tl.load(Reset_ptr + b * T + t)
        lam = tl.load(Lam_ptr + pid * T + t) * (1.0 - rst)
        beta = tl.load(Beta_ptr + pid * T + t)
        # U_T[ik, il] = U[il, ik] so (M @ U^T)[iv, il] = sum_k M[iv, k] * U[il, k]
        # Load U as [l, k] (rows=l, cols=k) -> M_rot = sum_k M[iv, None, ik] * U[None, il, ik]
        U = tl.load(U_ptr + (pid * T + t) * 16 + ik[:, None] * 4 + tl.arange(0, 4)[None, :])  # [4, 4] U[row, col]
        #Wait: (M @ U^T)[v, c] = sum_l M[v, l] * U[c, l] -> sum(M[v, None, l] * U[None, c, l], axis=2) -> use U^T via index:
        # Easier: load UT = U^T by swapping axes in pointer: row l, col c -> U[c, l]
        UT = tl.load(U_ptr + (pid * T + t) * 16 + tl.arange(0, 4)[None, :] * 4 + ik[:, None])  # [l, c]
        M_bar = lam * tl.sum(M[:, :, None] * UT[None, :, :], axis=1)

        q = tl.load(Q_ptr + (bh * T + t) * 4 + ik)
        o = tl.sum(M_bar * q[None, :], axis=1)
        tl.store(O_ptr + (pid * T + t) * 16 + iv, o)

        k = tl.load(K_ptr + (pid * T + t) * 4 + ik)
        v = tl.load(V_ptr + (pid * T + t) * 16 + iv)
        err = v - tl.sum(M_bar * k[None, :], axis=1)
        M = M_bar + (beta * err)[:, None] * k[None, :]

    tl.store(M_last_ptr + m_off, M)


@triton.jit
def _fixed_gaugefield_bwd_kernel(
    K_ptr, V_ptr, Q_ptr, Lam_ptr, Beta_ptr, U_ptr, Reset_ptr, M_hist_ptr,
    GO_ptr, GM_last_ptr,
    GK_ptr, GV_ptr, GQ_per_j_ptr, GLam_ptr, GBeta_ptr, GU_ptr, GM_init_ptr,
    T: tl.constexpr,
    H: tl.constexpr,
    J: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = pid // J
    b = bh // H
    iv = tl.arange(0, 16)
    ik = tl.arange(0, 4)

    m_off = pid * 64 + iv[:, None] * 4 + ik[None, :]
    gM = tl.load(GM_last_ptr + m_off)

    for step_rev in range(T):
        t = T - 1 - step_rev
        M_prev = tl.load(M_hist_ptr + (pid * T + t) * 64 + iv[:, None] * 4 + ik[None, :])
        rst = tl.load(Reset_ptr + b * T + t)
        one_m_rst = 1.0 - rst
        lam = tl.load(Lam_ptr + pid * T + t)
        lam_eff = lam * one_m_rst
        beta = tl.load(Beta_ptr + pid * T + t)

        UT = tl.load(U_ptr + (pid * T + t) * 16 + tl.arange(0, 4)[None, :] * 4 + ik[:, None])  # [l, c] = U[c, l]
        M_rot = tl.sum(M_prev[:, :, None] * UT[None, :, :], axis=1)  # M_prev @ U^T
        M_bar = lam_eff * M_rot

        k = tl.load(K_ptr + (pid * T + t) * 4 + ik)
        v = tl.load(V_ptr + (pid * T + t) * 16 + iv)
        q = tl.load(Q_ptr + (bh * T + t) * 4 + ik)
        go = tl.load(GO_ptr + (pid * T + t) * 16 + iv)

        err = v - tl.sum(M_bar * k[None, :], axis=1)
        gM_dot_k = tl.sum(gM * k[None, :], axis=1)
        g_err = beta * gM_dot_k
        g_beta = tl.sum(err * gM_dot_k, axis=0)
        gk = tl.sum((beta * err)[:, None] * gM, axis=0) - tl.sum(g_err[:, None] * M_bar, axis=0)
        gv = g_err
        gM_bar = gM - g_err[:, None] * k[None, :]

        gq = tl.sum(go[:, None] * M_bar, axis=0)
        gM_bar += go[:, None] * q[None, :]

        glam = one_m_rst * tl.sum(tl.sum(gM_bar * M_rot, axis=1), axis=0)
        # dL / dU[c, l] = sum_v lam_eff * gM_bar[v, c] * M_prev[v, l]
        gU = lam_eff * tl.sum(gM_bar[:, :, None] * M_prev[:, None, :], axis=0)  # [c, l]
        # gM = lam_eff * (gM_bar @ U) -> (gM_bar @ U)[v, l] = sum_c gM_bar[v, c] * U[c, l]
        U_mat = tl.load(U_ptr + (pid * T + t) * 16 + ik[:, None] * 4 + tl.arange(0, 4)[None, :])  # [c, l]
        gM = lam_eff * tl.sum(gM_bar[:, :, None] * U_mat[None, :, :], axis=1)

        tl.store(GK_ptr + (pid * T + t) * 4 + ik, gk)
        tl.store(GV_ptr + (pid * T + t) * 16 + iv, gv)
        tl.store(GQ_per_j_ptr + (pid * T + t) * 4 + ik, gq)
        tl.store(GLam_ptr + pid * T + t, glam)
        tl.store(GBeta_ptr + pid * T + t, g_beta)
        tl.store(GU_ptr + (pid * T + t) * 16 + ik[:, None] * 4 + tl.arange(0, 4)[None, :], gU)

    tl.store(GM_init_ptr + m_off, gM)


class _TritonFixedGaugeFieldFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, k, v, q, lam, beta, U_gauge, M_init, reset):
        B, T, H, J, _ = k.shape
        N_BHJ = B * H * J
        N_BH = B * H
        dev = k.device
        k_f = k.permute(0, 2, 3, 1, 4).contiguous().view(N_BHJ, T, 4)
        v_f = v.permute(0, 2, 3, 1, 4).contiguous().view(N_BHJ, T, 16)
        q_f = q.permute(0, 2, 1, 3).contiguous().view(N_BH, T, 4)
        l_f = lam.permute(0, 2, 3, 1).contiguous().view(N_BHJ, T)
        b_f = beta.permute(0, 2, 3, 1).contiguous().view(N_BHJ, T)
        u_f = U_gauge.permute(0, 2, 3, 1, 4, 5).contiguous().view(N_BHJ, T, 4, 4)
        mi_f = M_init.contiguous().view(N_BHJ, 16, 4)
        rst_f = reset.to(torch.float32).contiguous()

        o_f = torch.empty((N_BHJ, T, 16), dtype=torch.float32, device=dev)
        ml_f = torch.empty((N_BHJ, 16, 4), dtype=torch.float32, device=dev)
        need_grad = any(ctx.needs_input_grad)
        mh_f = torch.empty((N_BHJ, T, 16, 4), dtype=torch.float32, device=dev) if need_grad else k_f.new_empty(0)

        _fixed_gaugefield_fwd_kernel[(N_BHJ,)](
            mi_f, k_f, v_f, q_f, l_f, b_f, u_f, rst_f, o_f, ml_f, mh_f, T=T, H=H, J=J, SAVE_HIST=need_grad, num_warps=2,
        )
        ctx.meta = (B, T, H, J)
        ctx.save_for_backward(k_f, v_f, q_f, l_f, b_f, u_f, rst_f, mh_f)
        return o_f.view(B, H, J, T, 16).permute(0, 3, 1, 2, 4).contiguous(), ml_f.view(B, H, J, 16, 4)

    @staticmethod
    def backward(ctx: Any, go, gml):
        B, T, H, J = ctx.meta
        k_f, v_f, q_f, l_f, b_f, u_f, rst_f, mh_f = ctx.saved_tensors
        N_BHJ = B * H * J
        dev = k_f.device
        go_f = torch.zeros((N_BHJ, T, 16), dtype=torch.float32, device=dev) if go is None else go.permute(0, 2, 3, 1, 4).contiguous().view(N_BHJ, T, 16)
        gml_f = torch.zeros((N_BHJ, 16, 4), dtype=torch.float32, device=dev) if gml is None else gml.contiguous().view(N_BHJ, 16, 4)

        gk_f, gv_f = torch.empty_like(k_f), torch.empty_like(v_f)
        gq_j_f = torch.empty((N_BHJ, T, 4), dtype=torch.float32, device=dev)
        gl_f, gb_f, gu_f = torch.empty_like(l_f), torch.empty_like(b_f), torch.empty_like(u_f)
        gmi_f = torch.empty((N_BHJ, 16, 4), dtype=torch.float32, device=dev)

        _fixed_gaugefield_bwd_kernel[(N_BHJ,)](
            k_f, v_f, q_f, l_f, b_f, u_f, rst_f, mh_f, go_f, gml_f,
            gk_f, gv_f, gq_j_f, gl_f, gb_f, gu_f, gmi_f, T=T, H=H, J=J, num_warps=2,
        )
        gq_f = gq_j_f.view(B, H, J, T, 4).sum(dim=2).permute(0, 2, 1, 3).contiguous()
        return (
            gk_f.view(B, H, J, T, 4).permute(0, 3, 1, 2, 4).contiguous(),
            gv_f.view(B, H, J, T, 16).permute(0, 3, 1, 2, 4).contiguous(),
            gq_f,
            gl_f.view(B, H, J, T).permute(0, 3, 1, 2).contiguous(),
            gb_f.view(B, H, J, T).permute(0, 3, 1, 2).contiguous(),
            gu_f.view(B, H, J, T, 4, 4).permute(0, 3, 1, 2, 4, 5).contiguous(),
            gmi_f.view(B, H, J, 16, 4),
            None,
        )


def triton_gated_deltanet(k, v, q, alpha, beta, S_init, reset):
    return _TritonGatedDeltaNetFn.apply(k, v, q, alpha, beta, S_init, reset)


def triton_deltaproduct(k0, v0, b0, k1, v1, b1, q, alpha, S_init, reset):
    return _TritonDeltaProductFn.apply(k0, v0, b0, k1, v1, b1, q, alpha, S_init, reset)


def triton_fixed_gaugefield(k, v, q, lam, beta, U_gauge, M_init, reset):
    return _TritonFixedGaugeFieldFn.apply(k, v, q, lam, beta, U_gauge, M_init, reset)
