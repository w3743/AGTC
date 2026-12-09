"""Fused register-resident Triton kernels for NeuroField v7 CEL Mode H (v7.0-RC15 §1.3).

Holds per-slot C_phys (2x2 = 4 floats) and E_phys (m_a x 2 <= 8 x 2 floats)
in GPU SRAM registers across time t = 0..T-1 inside one fused forward kernel and
one fused backward kernel, eliminating Blelloch intermediate DRAM bandwidth.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _cel_mode_h_fwd_kernel(
    C_init_ptr,     # [N_BHA, 8, 4]
    E_init_ptr,     # [N_BHA, 8, M_PAD, 2]
    Lam_ptr,        # [N_BHA, T, 8]
    Omega_ptr,      # [N_BHA, T, 8, K]
    KHat_ptr,       # [N_BHA, T, K, 2]
    DvErr_ptr,      # [N_BHA, T, K, M_PAD]
    QHat_ptr,       # [N_BHA, T, K, 2]
    RRead_ptr,      # [N_BH, T, K, 8]
    Reset_ptr,      # [B, T]
    G_ptr,          # [N_BH, T, 8] int64
    YRes_ptr,       # [N_BHA, T, K, M_PAD]
    UBar_ptr,       # [N_BHA, T, K]
    CLast_ptr,      # [N_BHA, 8, 4]
    ELast_ptr,      # [N_BHA, 8, M_PAD, 2]
    ZPrevC_ptr,     # [N_BHA, T, 8, 4] (if SAVE_HIST)
    ZPrevE_ptr,     # [N_BHA, T, 8, M_PAD, 2] (if SAVE_HIST)
    T: tl.constexpr,
    H: tl.constexpr,
    A: tl.constexpr,
    M_A: tl.constexpr,
    M_PAD: tl.constexpr,
    K_PROPS: tl.constexpr,
    TAU: tl.constexpr,
    SAVE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = pid // A
    b = bh // H

    i = tl.arange(0, 8)
    m = tl.arange(0, M_PAD)
    m_mask = m < M_A

    c_base = pid * 32 + i * 4
    c00 = tl.load(C_init_ptr + c_base + 0)
    c01 = tl.load(C_init_ptr + c_base + 1)
    c10 = tl.load(C_init_ptr + c_base + 2)
    c11 = tl.load(C_init_ptr + c_base + 3)

    e_base = pid * (8 * M_PAD * 2) + i[:, None] * (M_PAD * 2) + m[None, :] * 2
    e0 = tl.load(E_init_ptr + e_base + 0, mask=m_mask[None, :], other=0.0)
    e1 = tl.load(E_init_ptr + e_base + 1, mask=m_mask[None, :], other=0.0)

    for t in range(T):
        if SAVE_HIST:
            zc_base = (pid * T + t) * 32 + i * 4
            tl.store(ZPrevC_ptr + zc_base + 0, c00)
            tl.store(ZPrevC_ptr + zc_base + 1, c01)
            tl.store(ZPrevC_ptr + zc_base + 2, c10)
            tl.store(ZPrevC_ptr + zc_base + 3, c11)
            ze_base = (pid * T + t) * (8 * M_PAD * 2) + i[:, None] * (M_PAD * 2) + m[None, :] * 2
            tl.store(ZPrevE_ptr + ze_base + 0, e0, mask=m_mask[None, :])
            tl.store(ZPrevE_ptr + ze_base + 1, e1, mask=m_mask[None, :])

        rst = tl.load(Reset_ptr + b * T + t)
        rst_flag = rst > 0.5
        g_i = tl.load(G_ptr + (bh * T + t) * 8 + i)
        lam_raw = tl.load(Lam_ptr + (pid * T + t) * 8 + g_i)

        cp00 = tl.where(rst_flag, 0.0, lam_raw * c00)
        cp01 = tl.where(rst_flag, 0.0, lam_raw * c01)
        cp10 = tl.where(rst_flag, 0.0, lam_raw * c10)
        cp11 = tl.where(rst_flag, 0.0, lam_raw * c11)
        ep0 = tl.where(rst_flag, 0.0, lam_raw[:, None] * e0)
        ep1 = tl.where(rst_flag, 0.0, lam_raw[:, None] * e1)

        # Stage 3: Pre-write 2x2 SPD ridge readout
        m00 = cp00 + TAU
        m01 = cp01
        m10 = cp10
        m11 = cp11 + TAU
        det = m00 * m11 - m01 * m10

        for p in tl.static_range(K_PROPS):
            q_off = ((pid * T + t) * K_PROPS + p) * 2
            q0 = tl.load(QHat_ptr + q_off + 0)
            q1 = tl.load(QHat_ptr + q_off + 1)
            q_fin = ((q0 * 0.0) == 0.0) & ((q1 * 0.0) == 0.0)
            q_sq = q0 * q0 + q1 * q1

            a0 = (m11 * q0 - m01 * q1) / det
            a1 = (-m10 * q0 + m00 * q1) / det
            a_fin = ((a0 * 0.0) == 0.0) & ((a1 * 0.0) == 0.0)

            y_slot = ep0 * a0[:, None] + ep1 * a1[:, None]
            e_fin = tl.sum(tl.where((y_slot * 0.0) == 0.0, 0, 1), axis=1) == 0
            solve_ok = q_fin & a_fin & e_fin

            y_slot = tl.where(solve_ok[:, None], y_slot, 0.0)
            u_slot = tl.where(
                q_fin,
                tl.where(solve_ok, TAU * (q0 * a0 + q1 * a1), q_sq),
                0.0,
            )

            r_i = tl.load(RRead_ptr + ((bh * T + t) * K_PROPS + p) * 8 + g_i)
            y_res = tl.sum(r_i[:, None] * y_slot, axis=0)
            u_bar = tl.sum(r_i * u_slot, axis=0)

            y_off = ((pid * T + t) * K_PROPS + p) * M_PAD + m
            tl.store(YRes_ptr + y_off, y_res, mask=m_mask)
            tl.store(UBar_ptr + (pid * T + t) * K_PROPS + p, u_bar)

        # Stage 4: Normal write accumulation
        dc00 = tl.zeros([8], dtype=tl.float32)
        dc01 = tl.zeros([8], dtype=tl.float32)
        dc10 = tl.zeros([8], dtype=tl.float32)
        dc11 = tl.zeros([8], dtype=tl.float32)
        de0 = tl.zeros([8, M_PAD], dtype=tl.float32)
        de1 = tl.zeros([8, M_PAD], dtype=tl.float32)

        for p in tl.static_range(K_PROPS):
            om = tl.load(Omega_ptr + ((pid * T + t) * K_PROPS * 8) + g_i * K_PROPS + p)
            k_off = ((pid * T + t) * K_PROPS + p) * 2
            k0 = tl.load(KHat_ptr + k_off + 0)
            k1 = tl.load(KHat_ptr + k_off + 1)
            dv = tl.load(DvErr_ptr + ((pid * T + t) * K_PROPS + p) * M_PAD + m, mask=m_mask, other=0.0)

            dc00 += om * (k0 * k0)
            dc01 += om * (k0 * k1)
            dc10 += om * (k1 * k0)
            dc11 += om * (k1 * k1)
            de0 += (om * k0)[:, None] * dv[None, :]
            de1 += (om * k1)[:, None] * dv[None, :]

        w_ok_c = ((dc00 * 0.0) == 0.0) & ((dc01 * 0.0) == 0.0) & ((dc10 * 0.0) == 0.0) & ((dc11 * 0.0) == 0.0)
        w_ok_e = (tl.sum(tl.where(((de0 * 0.0) == 0.0) & ((de1 * 0.0) == 0.0), 0, 1), axis=1) == 0)
        w_ok = w_ok_c & w_ok_e

        c00 = cp00 + tl.where(w_ok, dc00, 0.0)
        c01 = cp01 + tl.where(w_ok, dc01, 0.0)
        c10 = cp10 + tl.where(w_ok, dc10, 0.0)
        c11 = cp11 + tl.where(w_ok, dc11, 0.0)
        e0 = ep0 + tl.where(w_ok[:, None], de0, 0.0)
        e1 = ep1 + tl.where(w_ok[:, None], de1, 0.0)

    g_i_last = tl.load(G_ptr + (bh * T + (T - 1)) * 8 + i)
    c_out = pid * 32 + g_i_last * 4
    tl.store(CLast_ptr + c_out + 0, c00)
    tl.store(CLast_ptr + c_out + 1, c01)
    tl.store(CLast_ptr + c_out + 2, c10)
    tl.store(CLast_ptr + c_out + 3, c11)

    e_out = pid * (8 * M_PAD * 2) + g_i_last[:, None] * (M_PAD * 2) + m[None, :] * 2
    tl.store(ELast_ptr + e_out + 0, e0, mask=m_mask[None, :])
    tl.store(ELast_ptr + e_out + 1, e1, mask=m_mask[None, :])


@triton.jit
def _cel_mode_h_bwd_kernel(
    Lam_ptr,          # [N_BHA, T, 8]
    Omega_ptr,        # [N_BHA, T, 8, K]
    KHat_ptr,         # [N_BHA, T, K, 2]
    DvErr_ptr,        # [N_BHA, T, K, M_PAD]
    QHat_ptr,         # [N_BHA, T, K, 2]
    RRead_ptr,        # [N_BH, T, K, 8]
    Reset_ptr,        # [B, T]
    G_ptr,            # [N_BH, T, 8] int64
    GPrev_ptr,        # [N_BH, T, 8] int64
    ZPrevC_ptr,       # [N_BHA, T, 8, 4]
    ZPrevE_ptr,       # [N_BHA, T, 8, M_PAD, 2]
    GradYRes_ptr,     # [N_BHA, T, K, M_PAD]
    GradUBar_ptr,     # [N_BHA, T, K]
    GradCLast_ptr,    # [N_BHA, 8, 4]
    GradELast_ptr,    # [N_BHA, 8, M_PAD, 2]
    GradLam_ptr,      # [N_BHA, T, 8]
    GradOmega_ptr,    # [N_BHA, T, 8, K]
    GradKHat_ptr,     # [N_BHA, T, K, 2]
    GradDvErr_ptr,    # [N_BHA, T, K, M_PAD]
    GradQHat_ptr,     # [N_BHA, T, K, 2]
    GradR_ptr,        # [N_BHA, T, K, 8]
    GradCInit_ptr,    # [N_BHA, 8, 4]
    GradEInit_ptr,    # [N_BHA, 8, M_PAD, 2]
    TTargetA_ptr,     # [N_BHA, T, 8, 8] (only when HAS_ROUTE)
    T: tl.constexpr,
    H: tl.constexpr,
    A: tl.constexpr,
    M_A: tl.constexpr,
    M_PAD: tl.constexpr,
    K_PROPS: tl.constexpr,
    TAU: tl.constexpr,
    HAS_ROUTE: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = pid // A
    b = bh // H

    i = tl.arange(0, 8)
    m = tl.arange(0, M_PAD)
    m_mask = m < M_A

    # Load final upstream adjoint from logical g[T-1]
    g_last = tl.load(G_ptr + (bh * T + (T - 1)) * 8 + i)
    c_in = pid * 32 + g_last * 4
    gc00 = tl.load(GradCLast_ptr + c_in + 0)
    gc01 = tl.load(GradCLast_ptr + c_in + 1)
    gc10 = tl.load(GradCLast_ptr + c_in + 2)
    gc11 = tl.load(GradCLast_ptr + c_in + 3)

    e_in = pid * (8 * M_PAD * 2) + g_last[:, None] * (M_PAD * 2) + m[None, :] * 2
    ge0 = tl.load(GradELast_ptr + e_in + 0, mask=m_mask[None, :], other=0.0)
    ge1 = tl.load(GradELast_ptr + e_in + 1, mask=m_mask[None, :], other=0.0)

    for step_rev in range(T):
        t = T - 1 - step_rev
        rst = tl.load(Reset_ptr + b * T + t)
        rst_flag = rst > 0.5
        one_m_rst = tl.where(rst_flag, 0.0, 1.0)
        g_i = tl.load(G_ptr + (bh * T + t) * 8 + i)
        lam_raw = tl.load(Lam_ptr + (pid * T + t) * 8 + g_i)
        lam_i = tl.where(rst_flag, 0.0, lam_raw)

        # Load Z_prev_phys[t]
        zc_base = (pid * T + t) * 32 + i * 4
        c_prev00 = tl.where(rst_flag, 0.0, tl.load(ZPrevC_ptr + zc_base + 0))
        c_prev01 = tl.where(rst_flag, 0.0, tl.load(ZPrevC_ptr + zc_base + 1))
        c_prev10 = tl.where(rst_flag, 0.0, tl.load(ZPrevC_ptr + zc_base + 2))
        c_prev11 = tl.where(rst_flag, 0.0, tl.load(ZPrevC_ptr + zc_base + 3))

        ze_base = (pid * T + t) * (8 * M_PAD * 2) + i[:, None] * (M_PAD * 2) + m[None, :] * 2
        e_prev0 = tl.where(rst_flag, 0.0, tl.load(ZPrevE_ptr + ze_base + 0, mask=m_mask[None, :], other=0.0))
        e_prev1 = tl.where(rst_flag, 0.0, tl.load(ZPrevE_ptr + ze_base + 1, mask=m_mask[None, :], other=0.0))

        cp00 = lam_i * c_prev00
        cp01 = lam_i * c_prev01
        cp10 = lam_i * c_prev10
        cp11 = lam_i * c_prev11
        ep0 = lam_i[:, None] * e_prev0
        ep1 = lam_i[:, None] * e_prev1

        # Compute write_ok mask identical to forward, and write parameter gradients from (gc, ge)
        dc00 = tl.zeros([8], dtype=tl.float32)
        dc01 = tl.zeros([8], dtype=tl.float32)
        dc10 = tl.zeros([8], dtype=tl.float32)
        dc11 = tl.zeros([8], dtype=tl.float32)
        de0 = tl.zeros([8, M_PAD], dtype=tl.float32)
        de1 = tl.zeros([8, M_PAD], dtype=tl.float32)
        for p in tl.static_range(K_PROPS):
            om = tl.load(Omega_ptr + ((pid * T + t) * K_PROPS * 8) + g_i * K_PROPS + p)
            k_off = ((pid * T + t) * K_PROPS + p) * 2
            k0 = tl.load(KHat_ptr + k_off + 0)
            k1 = tl.load(KHat_ptr + k_off + 1)
            dv = tl.load(DvErr_ptr + ((pid * T + t) * K_PROPS + p) * M_PAD + m, mask=m_mask, other=0.0)
            dc00 += om * (k0 * k0)
            dc01 += om * (k0 * k1)
            dc10 += om * (k1 * k0)
            dc11 += om * (k1 * k1)
            de0 += (om * k0)[:, None] * dv[None, :]
            de1 += (om * k1)[:, None] * dv[None, :]

        w_ok_c = ((dc00 * 0.0) == 0.0) & ((dc01 * 0.0) == 0.0) & ((dc10 * 0.0) == 0.0) & ((dc11 * 0.0) == 0.0)
        w_ok_e = (tl.sum(tl.where(((de0 * 0.0) == 0.0) & ((de1 * 0.0) == 0.0), 0, 1), axis=1) == 0)
        w_ok = w_ok_c & w_ok_e

        for p in tl.static_range(K_PROPS):
            om = tl.load(Omega_ptr + ((pid * T + t) * K_PROPS * 8) + g_i * K_PROPS + p)
            k_off = ((pid * T + t) * K_PROPS + p) * 2
            k0 = tl.load(KHat_ptr + k_off + 0)
            k1 = tl.load(KHat_ptr + k_off + 1)
            dv = tl.load(DvErr_ptr + ((pid * T + t) * K_PROPS + p) * M_PAD + m, mask=m_mask, other=0.0)

            gom = (
                (k0 * k0) * gc00
                + (k0 * k1) * gc01
                + (k1 * k0) * gc10
                + (k1 * k1) * gc11
                + tl.sum((k0 * ge0 + k1 * ge1) * dv[None, :], axis=1)
            )
            gom = tl.where(w_ok, gom, 0.0)
            tl.store(GradOmega_ptr + ((pid * T + t) * K_PROPS * 8) + g_i * K_PROPS + p, gom)

            om_ok = tl.where(w_ok, om, 0.0)
            ge0_dot_dv = tl.sum(ge0 * dv[None, :], axis=1)
            ge1_dot_dv = tl.sum(ge1 * dv[None, :], axis=1)
            gk0 = tl.sum(om_ok * (2.0 * k0 * gc00 + k1 * (gc01 + gc10) + ge0_dot_dv), axis=0)
            gk1 = tl.sum(om_ok * (2.0 * k1 * gc11 + k0 * (gc01 + gc10) + ge1_dot_dv), axis=0)
            tl.store(GradKHat_ptr + k_off + 0, gk0)
            tl.store(GradKHat_ptr + k_off + 1, gk1)

            gdv = tl.sum((om_ok * k0)[:, None] * ge0 + (om_ok * k1)[:, None] * ge1, axis=0)
            tl.store(GradDvErr_ptr + ((pid * T + t) * K_PROPS + p) * M_PAD + m, gdv, mask=m_mask)

        # Propagate adjoint through readout to pre-write (cp, ep)
        gcp00 = gc00
        gcp01 = gc01
        gcp10 = gc10
        gcp11 = gc11
        gep0 = ge0
        gep1 = ge1

        m00 = cp00 + TAU
        m01 = cp01
        m10 = cp10
        m11 = cp11 + TAU
        det = m00 * m11 - m01 * m10

        for p in tl.static_range(K_PROPS):
            q_off = ((pid * T + t) * K_PROPS + p) * 2
            q0 = tl.load(QHat_ptr + q_off + 0)
            q1 = tl.load(QHat_ptr + q_off + 1)
            q_fin = ((q0 * 0.0) == 0.0) & ((q1 * 0.0) == 0.0)

            a0 = (m11 * q0 - m01 * q1) / det
            a1 = (-m10 * q0 + m00 * q1) / det
            a_fin = ((a0 * 0.0) == 0.0) & ((a1 * 0.0) == 0.0)

            y_slot = ep0 * a0[:, None] + ep1 * a1[:, None]
            e_fin = tl.sum(tl.where((y_slot * 0.0) == 0.0, 0, 1), axis=1) == 0
            solve_ok = q_fin & a_fin & e_fin
            y_slot = tl.where(solve_ok[:, None], y_slot, 0.0)
            u_slot = tl.where(q_fin, tl.where(solve_ok, TAU * (q0 * a0 + q1 * a1), q0 * q0 + q1 * q1), 0.0)

            r_i = tl.load(RRead_ptr + ((bh * T + t) * K_PROPS + p) * 8 + g_i)
            gy = tl.load(GradYRes_ptr + ((pid * T + t) * K_PROPS + p) * M_PAD + m, mask=m_mask, other=0.0)
            gu = tl.load(GradUBar_ptr + (pid * T + t) * K_PROPS + p)

            # grad_r_read at logical slot g_i
            gr = tl.sum(gy[None, :] * y_slot, axis=1) + gu * u_slot
            tl.store(GradR_ptr + ((pid * T + t) * K_PROPS + p) * 8 + g_i, gr)

            # Adjoint w.r.t. ep and alpha
            r_ok = tl.where(solve_ok, r_i, 0.0)
            gep0 += (r_ok * a0)[:, None] * gy[None, :]
            gep1 += (r_ok * a1)[:, None] * gy[None, :]

            gy_dot_e0 = tl.sum(ep0 * gy[None, :], axis=1)
            gy_dot_e1 = tl.sum(ep1 * gy[None, :], axis=1)
            ga0 = r_ok * (gy_dot_e0 + gu * TAU * q0)
            ga1 = r_ok * (gy_dot_e1 + gu * TAU * q1)

            # Solve M^T beta = ga
            beta0 = (m11 * ga0 - m10 * ga1) / det
            beta1 = (-m01 * ga0 + m00 * ga1) / det
            beta0 = tl.where(solve_ok, beta0, 0.0)
            beta1 = tl.where(solve_ok, beta1, 0.0)

            gcp00 -= beta0 * a0
            gcp01 -= beta0 * a1
            gcp10 -= beta1 * a0
            gcp11 -= beta1 * a1

            gq0_d = tl.where(q_fin, tl.where(solve_ok, beta0 + r_i * gu * TAU * a0, 2.0 * r_i * gu * q0), 0.0)
            gq1_d = tl.where(q_fin, tl.where(solve_ok, beta1 + r_i * gu * TAU * a1, 2.0 * r_i * gu * q1), 0.0)
            tl.store(GradQHat_ptr + q_off + 0, tl.sum(gq0_d, axis=0))
            tl.store(GradQHat_ptr + q_off + 1, tl.sum(gq1_d, axis=0))

        # Decay & reset adjoint
        ze00 = one_m_rst * c_prev00
        ze01 = one_m_rst * c_prev01
        ze10 = one_m_rst * c_prev10
        ze11 = one_m_rst * c_prev11
        zee0 = one_m_rst * e_prev0
        zee1 = one_m_rst * e_prev1

        glam = (
            gcp00 * ze00
            + gcp01 * ze01
            + gcp10 * ze10
            + gcp11 * ze11
            + tl.sum(gep0 * zee0 + gep1 * zee1, axis=1)
        )
        tl.store(GradLam_ptr + (pid * T + t) * 8 + g_i, glam)

        if HAS_ROUTE:
            gt00 = lam_raw * gcp00
            gt01 = lam_raw * gcp01
            gt10 = lam_raw * gcp10
            gt11 = lam_raw * gcp11
            gte0 = lam_raw[:, None] * gep0
            gte1 = lam_raw[:, None] * gep1

            t_phys = (
                gt00[:, None] * ze00[None, :]
                + gt01[:, None] * ze01[None, :]
                + gt10[:, None] * ze10[None, :]
                + gt11[:, None] * ze11[None, :]
                + tl.sum(gte0[:, None, :] * zee0[None, :, :], axis=2)
                + tl.sum(gte1[:, None, :] * zee1[None, :, :], axis=2)
            )
            g_prev_i = tl.load(GPrev_ptr + (bh * T + t) * 8 + i)
            tl.store(TTargetA_ptr + (pid * T + t) * 64 + g_i[:, None] * 8 + g_prev_i[None, :], t_phys)

        # Pass state adjoint back across lam_i to z_{t-1}
        gc00 = lam_i * gcp00
        gc01 = lam_i * gcp01
        gc10 = lam_i * gcp10
        gc11 = lam_i * gcp11
        ge0 = lam_i[:, None] * gep0
        ge1 = lam_i[:, None] * gep1

    c_init_off = pid * 32 + i * 4
    tl.store(GradCInit_ptr + c_init_off + 0, gc00)
    tl.store(GradCInit_ptr + c_init_off + 1, gc01)
    tl.store(GradCInit_ptr + c_init_off + 2, gc10)
    tl.store(GradCInit_ptr + c_init_off + 3, gc11)

    e_init_off = pid * (8 * M_PAD * 2) + i[:, None] * (M_PAD * 2) + m[None, :] * 2
    tl.store(GradEInit_ptr + e_init_off + 0, ge0, mask=m_mask[None, :])
    tl.store(GradEInit_ptr + e_init_off + 1, ge1, mask=m_mask[None, :])


class _TritonCELModeHFn(torch.autograd.Function):
    """Fused Triton forward+backward wrapper for CEL Mode H (b_a=2, m_a<=8)."""

    @staticmethod
    def forward(
        ctx: Any,
        lam: torch.Tensor,         # [B, T, H, 8, A]
        omega: torch.Tensor,       # [B, T, H, 8, A, K]
        k_hat: torch.Tensor,       # [B, T, H, K, A, 2]
        dv_err: torch.Tensor,      # [B, T, H, K, A, m_a]
        q_hat: torch.Tensor,       # [B, T, H, K, A, 2]
        r_read: torch.Tensor,      # [B, T, H, K, 8]
        C_init: torch.Tensor,      # [B, H, 8, A, 2, 2]
        E_init: torch.Tensor,      # [B, H, 8, A, m_a, 2]
        reset: torch.Tensor,       # [B, T]
        z_route: torch.Tensor | None,
        g: torch.Tensor,           # [B, T, H, 8]
        g_prev: torch.Tensor,      # [B, T, H, 8]
        route: str,
        tau: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from .cel_core import _compose_permutations  # unused here, just keeping package clean
        del _compose_permutations

        B, T, H, J, A, K = omega.shape
        m_a = E_init.shape[-2]
        M_PAD = 8
        assert J == 8 and b_a_check(k_hat) and m_a <= M_PAD

        N_BHA = B * H * A
        N_BH = B * H
        dev = lam.device

        # Pack to contiguous [N_BHA, T, ...] layout for coalesced SRAM register transfers
        lam_f = lam.permute(0, 2, 4, 1, 3).contiguous().view(N_BHA, T, 8)
        om_f = omega.permute(0, 2, 4, 1, 3, 5).contiguous().view(N_BHA, T, 8, K)
        k_f = k_hat.permute(0, 2, 4, 1, 3, 5).contiguous().view(N_BHA, T, K, 2)
        dv_f_unpad = dv_err.permute(0, 2, 4, 1, 3, 5).contiguous().view(N_BHA, T, K, m_a)
        if m_a < M_PAD:
            dv_f = torch.zeros((N_BHA, T, K, M_PAD), dtype=torch.float32, device=dev)
            dv_f[..., :m_a] = dv_f_unpad
        else:
            dv_f = dv_f_unpad
        q_f = q_hat.permute(0, 2, 4, 1, 3, 5).contiguous().view(N_BHA, T, K, 2)
        r_f = r_read.permute(0, 2, 1, 3, 4).contiguous().view(N_BH, T, K, 8)
        rst_f = reset.to(torch.float32).contiguous()
        g_f = g.permute(0, 2, 1, 3).contiguous().to(torch.int32).view(N_BH, T, 8)
        g_prev_f = g_prev.permute(0, 2, 1, 3).contiguous().to(torch.int32).view(N_BH, T, 8)

        ci_f = C_init.permute(0, 1, 3, 2, 4, 5).contiguous().view(N_BHA, 8, 4)
        ei_unpad = E_init.permute(0, 1, 3, 2, 4, 5).contiguous().view(N_BHA, 8, m_a, 2)
        if m_a < M_PAD:
            ei_f = torch.zeros((N_BHA, 8, M_PAD, 2), dtype=torch.float32, device=dev)
            ei_f[:, :, :m_a, :] = ei_unpad
        else:
            ei_f = ei_unpad

        y_res_f = torch.empty((N_BHA, T, K, M_PAD), dtype=torch.float32, device=dev)
        u_bar_f = torch.empty((N_BHA, T, K), dtype=torch.float32, device=dev)
        c_last_f = torch.empty((N_BHA, 8, 4), dtype=torch.float32, device=dev)
        e_last_f = torch.zeros((N_BHA, 8, M_PAD, 2), dtype=torch.float32, device=dev)

        need_grad = any(ctx.needs_input_grad)
        if need_grad:
            z_prev_c = torch.empty((N_BHA, T, 8, 4), dtype=torch.float32, device=dev)
            z_prev_e = torch.empty((N_BHA, T, 8, M_PAD, 2), dtype=torch.float32, device=dev)
        else:
            z_prev_c = lam_f.new_empty(0)
            z_prev_e = lam_f.new_empty(0)

        _cel_mode_h_fwd_kernel[(N_BHA,)](
            ci_f, ei_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f, g_f,
            y_res_f, u_bar_f, c_last_f, e_last_f, z_prev_c, z_prev_e,
            T=T, H=H, A=A, M_A=m_a, M_PAD=M_PAD, K_PROPS=K, TAU=float(tau), SAVE_HIST=need_grad,
            num_warps=1,
        )

        # Unpack to caller's shapes
        y_res = y_res_f[..., :m_a].contiguous().view(B, H, A, T, K, m_a).permute(0, 3, 1, 4, 2, 5).contiguous()
        u_bar = u_bar_f.view(B, H, A, T, K).permute(0, 3, 1, 4, 2).contiguous()
        C_last = c_last_f.view(B, H, A, 8, 2, 2).permute(0, 1, 3, 2, 4, 5).contiguous()
        E_last = e_last_f[:, :, :m_a, :].contiguous().view(B, H, A, 8, m_a, 2).permute(0, 1, 3, 2, 4, 5).contiguous()

        has_route = z_route is not None
        ctx.meta = (B, T, H, A, m_a, M_PAD, K, float(tau), route, has_route)
        zr_save = z_route if has_route else lam_f.new_empty(0)
        ctx.save_for_backward(lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f, g_f, g_prev_f, z_prev_c, z_prev_e, zr_save)
        return y_res, u_bar, C_last, E_last

    @staticmethod
    def backward(
        ctx: Any,
        grad_y_res: torch.Tensor | None,
        grad_u_bar: torch.Tensor | None,
        grad_C_last: torch.Tensor | None,
        grad_E_last: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        from .cel_core import _route_soft_grad

        B, T, H, A, m_a, M_PAD, K, tau, route, has_route = ctx.meta
        lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f, g_f, g_prev_f, z_prev_c, z_prev_e, z_route = ctx.saved_tensors
        N_BHA = B * H * A
        dev = lam_f.device

        if grad_y_res is None:
            gy_f = torch.zeros((N_BHA, T, K, M_PAD), dtype=torch.float32, device=dev)
        else:
            gy_unpad = grad_y_res.permute(0, 2, 4, 1, 3, 5).contiguous().view(N_BHA, T, K, m_a)
            if m_a < M_PAD:
                gy_f = torch.zeros((N_BHA, T, K, M_PAD), dtype=torch.float32, device=dev)
                gy_f[..., :m_a] = gy_unpad
            else:
                gy_f = gy_unpad

        gu_f = (
            torch.zeros((N_BHA, T, K), dtype=torch.float32, device=dev)
            if grad_u_bar is None
            else grad_u_bar.permute(0, 2, 4, 1, 3).contiguous().view(N_BHA, T, K)
        )
        gcl_f = (
            torch.zeros((N_BHA, 8, 4), dtype=torch.float32, device=dev)
            if grad_C_last is None
            else grad_C_last.permute(0, 1, 3, 2, 4, 5).contiguous().view(N_BHA, 8, 4)
        )
        if grad_E_last is None:
            gel_f = torch.zeros((N_BHA, 8, M_PAD, 2), dtype=torch.float32, device=dev)
        else:
            gel_unpad = grad_E_last.permute(0, 1, 3, 2, 4, 5).contiguous().view(N_BHA, 8, m_a, 2)
            if m_a < M_PAD:
                gel_f = torch.zeros((N_BHA, 8, M_PAD, 2), dtype=torch.float32, device=dev)
                gel_f[:, :, :m_a, :] = gel_unpad
            else:
                gel_f = gel_unpad

        glam_f = torch.empty_like(lam_f)
        gom_f = torch.empty_like(om_f)
        gk_f = torch.empty_like(k_f)
        gdv_f = torch.zeros_like(dv_f)
        gq_f = torch.empty_like(q_f)
        gr_f = torch.empty((N_BHA, T, K, 8), dtype=torch.float32, device=dev)
        gci_f = torch.empty((N_BHA, 8, 4), dtype=torch.float32, device=dev)
        gei_f = torch.zeros((N_BHA, 8, M_PAD, 2), dtype=torch.float32, device=dev)

        need_route_grad = has_route and ctx.needs_input_grad[9]
        if need_route_grad:
            t_target_a = torch.empty((N_BHA, T, 8, 8), dtype=torch.float32, device=dev)
        else:
            t_target_a = lam_f.new_empty(0)

        _cel_mode_h_bwd_kernel[(N_BHA,)](
            lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f, g_f, g_prev_f, z_prev_c, z_prev_e,
            gy_f, gu_f, gcl_f, gel_f,
            glam_f, gom_f, gk_f, gdv_f, gq_f, gr_f, gci_f, gei_f, t_target_a,
            T=T, H=H, A=A, M_A=m_a, M_PAD=M_PAD, K_PROPS=K, TAU=tau, HAS_ROUTE=need_route_grad,
            num_warps=1,
        )

        grad_lam = glam_f.view(B, H, A, T, 8).permute(0, 3, 1, 4, 2).contiguous()
        grad_om = gom_f.view(B, H, A, T, 8, K).permute(0, 3, 1, 4, 2, 5).contiguous()
        grad_k = gk_f.view(B, H, A, T, K, 2).permute(0, 3, 1, 4, 2, 5).contiguous()
        grad_dv = gdv_f[..., :m_a].contiguous().view(B, H, A, T, K, m_a).permute(0, 3, 1, 4, 2, 5).contiguous()
        grad_q = gq_f.view(B, H, A, T, K, 2).permute(0, 3, 1, 4, 2, 5).contiguous()
        grad_r = gr_f.view(B, H, A, T, K, 8).sum(dim=2).permute(0, 2, 1, 3, 4).contiguous()
        grad_ci = gci_f.view(B, H, A, 8, 2, 2).permute(0, 1, 3, 2, 4, 5).contiguous()
        grad_ei = gei_f[:, :, :m_a, :].contiguous().view(B, H, A, 8, m_a, 2).permute(0, 1, 3, 2, 4, 5).contiguous()

        grad_z_route = None
        if need_route_grad:
            T_target = t_target_a.view(B, H, A, T, 8, 8).sum(dim=2).permute(0, 2, 1, 3, 4).contiguous()
            with torch.no_grad():
                grad_z_route = _route_soft_grad(T_target, z_route, route)

        return (
            grad_lam,
            grad_om,
            grad_k,
            grad_dv,
            grad_q,
            grad_r,
            grad_ci,
            grad_ei,
            None,
            grad_z_route,
            None,
            None,
            None,
            None,
        )


def b_a_check(k_hat: torch.Tensor) -> bool:
    return k_hat.shape[-1] == 2


def triton_cel_mode_h_forward(
    lam: torch.Tensor,
    omega: torch.Tensor,
    k_hat: torch.Tensor,
    dv_err: torch.Tensor,
    q_hat: torch.Tensor,
    r_read: torch.Tensor,
    C_init: torch.Tensor,
    E_init: torch.Tensor,
    reset: torch.Tensor,
    z_route: torch.Tensor | None,
    pi: torch.Tensor,
    pi_inv: torch.Tensor,
    route: str,
    tau: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compose permutations G_t and launch fused Triton forward/backward."""
    from .cel_core import _compose_permutations

    B, T, H, J = pi.shape
    g, g_inv, _ = _compose_permutations(pi, pi_inv)
    base0 = torch.arange(J, dtype=torch.long, device=pi.device).view(1, 1, 1, J).expand(B, 1, H, J)
    g_prev = base0 if T == 1 else torch.cat([base0, g[:, :-1]], dim=1)
    return _TritonCELModeHFn.apply(
        lam, omega, k_hat, dv_err, q_hat, r_read, C_init, E_init, reset, z_route, g, g_prev, route, tau
    )


@triton.jit
def _cel_mode_s_fwd_kernel(
    P_ptr,         # [N_BH, T, 8, 8]
    Lam_ptr,       # [N_BHA, T, 8]
    DZ_ptr,        # [N_BHA, T, 8, 16]
    ZInit_ptr,     # [N_BHA, 8, 16]
    Reset_ptr,     # [B, T]
    ZPrime_ptr,    # [N_BHA, T, 8, 16]
    ZLast_ptr,     # [N_BHA, 8, 16]
    ZPrev_ptr,     # [N_BHA, T, 8, 16] (if SAVE_HIST)
    T: tl.constexpr,
    H: tl.constexpr,
    A: tl.constexpr,
    SAVE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = pid // A
    b = bh // H

    j = tl.arange(0, 8)
    k = tl.arange(0, 8)
    s = tl.arange(0, 16)

    z_off0 = pid * 128 + j[:, None] * 16 + s[None, :]
    z_cur = tl.load(ZInit_ptr + z_off0)

    for t in range(T):
        if SAVE_HIST:
            tl.store(ZPrev_ptr + (pid * T + t) * 128 + j[:, None] * 16 + s[None, :], z_cur)

        rst = tl.load(Reset_ptr + b * T + t)
        one_m_rst = 1.0 - rst
        lam_t = tl.load(Lam_ptr + (pid * T + t) * 8 + j)
        P_t = tl.load(P_ptr + (bh * T + t) * 64 + j[:, None] * 8 + k[None, :])
        dZ_t = tl.load(DZ_ptr + (pid * T + t) * 128 + j[:, None] * 16 + s[None, :])

        z_rot = tl.sum(P_t[:, :, None] * z_cur[None, :, :], axis=1)
        z_prime = (one_m_rst * lam_t)[:, None] * z_rot
        tl.store(ZPrime_ptr + (pid * T + t) * 128 + j[:, None] * 16 + s[None, :], z_prime)
        z_cur = z_prime + dZ_t

    tl.store(ZLast_ptr + z_off0, z_cur)


@triton.jit
def _cel_mode_s_bwd_kernel(
    P_ptr,          # [N_BH, T, 8, 8]
    Lam_ptr,        # [N_BHA, T, 8]
    ZPrev_ptr,      # [N_BHA, T, 8, 16]
    Reset_ptr,      # [B, T]
    GradZPrime_ptr, # [N_BHA, T, 8, 16]
    GradZLast_ptr,  # [N_BHA, 8, 16]
    GradPPerA_ptr,  # [N_BHA, T, 8, 8]
    GradLam_ptr,    # [N_BHA, T, 8]
    GradDZ_ptr,     # [N_BHA, T, 8, 16]
    GradZInit_ptr,  # [N_BHA, 8, 16]
    T: tl.constexpr,
    H: tl.constexpr,
    A: tl.constexpr,
    NEED_P_GRAD: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = pid // A
    b = bh // H

    j = tl.arange(0, 8)
    k = tl.arange(0, 8)
    s = tl.arange(0, 16)

    z_off0 = pid * 128 + j[:, None] * 16 + s[None, :]
    g_z = tl.load(GradZLast_ptr + z_off0)

    for step_rev in range(T):
        t = T - 1 - step_rev
        u_prime = tl.load(GradZPrime_ptr + (pid * T + t) * 128 + j[:, None] * 16 + s[None, :])
        g_zprime = g_z + u_prime
        tl.store(GradDZ_ptr + (pid * T + t) * 128 + j[:, None] * 16 + s[None, :], g_z)

        rst = tl.load(Reset_ptr + b * T + t)
        one_m_rst = 1.0 - rst
        lam_t = tl.load(Lam_ptr + (pid * T + t) * 8 + j)
        P_t = tl.load(P_ptr + (bh * T + t) * 64 + j[:, None] * 8 + k[None, :])
        z_prev = tl.load(ZPrev_ptr + (pid * T + t) * 128 + j[:, None] * 16 + s[None, :])

        z_rot = tl.sum(P_t[:, :, None] * z_prev[None, :, :], axis=1)
        glam = one_m_rst * tl.sum(g_zprime * z_rot, axis=1)
        tl.store(GradLam_ptr + (pid * T + t) * 8 + j, glam)

        g_rot = (one_m_rst * lam_t)[:, None] * g_zprime
        if NEED_P_GRAD:
            gp = tl.sum(g_rot[:, None, :] * z_prev[None, :, :], axis=2)
            tl.store(GradPPerA_ptr + (pid * T + t) * 64 + j[:, None] * 8 + k[None, :], gp)

        g_z = tl.sum(P_t[:, :, None] * g_rot[:, None, :], axis=0)

    tl.store(GradZInit_ptr + z_off0, g_z)


class _TritonCELModeSFn(torch.autograd.Function):
    """Fused register-resident Triton affine scan for CEL Mode S (J=8, S=16)."""

    @staticmethod
    def forward(
        ctx: Any,
        P_soft: torch.Tensor,  # [B, T, H, 8, 8]
        lam: torch.Tensor,     # [B, T, H, 8, A]
        dZ: torch.Tensor,      # [B, T, H, 8, A, 16]
        Z_init: torch.Tensor,  # [B, H, 8, A, 16]
        reset: torch.Tensor,   # [B, T]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, J, A, S = dZ.shape
        assert J == 8 and S == 16
        N_BH = B * H
        N_BHA = B * H * A
        dev = dZ.device

        p_f = P_soft.permute(0, 2, 1, 3, 4).contiguous().view(N_BH, T, 8, 8)
        lam_f = lam.permute(0, 2, 4, 1, 3).contiguous().view(N_BHA, T, 8)
        dz_f = dZ.permute(0, 2, 4, 1, 3, 5).contiguous().view(N_BHA, T, 8, 16)
        zi_f = Z_init.permute(0, 1, 3, 2, 4).contiguous().view(N_BHA, 8, 16)
        rst_f = reset.to(torch.float32).contiguous()

        z_prime_f = torch.empty((N_BHA, T, 8, 16), dtype=torch.float32, device=dev)
        z_last_f = torch.empty((N_BHA, 8, 16), dtype=torch.float32, device=dev)

        need_grad = any(ctx.needs_input_grad)
        z_prev_f = torch.empty((N_BHA, T, 8, 16), dtype=torch.float32, device=dev) if need_grad else dZ.new_empty(0)

        _cel_mode_s_fwd_kernel[(N_BHA,)](
            p_f, lam_f, dz_f, zi_f, rst_f, z_prime_f, z_last_f, z_prev_f,
            T=T, H=H, A=A, SAVE_HIST=need_grad, num_warps=1,
        )

        Z_prime = z_prime_f.view(B, H, A, T, 8, 16).permute(0, 3, 1, 4, 2, 5).contiguous()
        Z_last = z_last_f.view(B, H, A, 8, 16).permute(0, 1, 3, 2, 4).contiguous()

        ctx.meta = (B, T, H, A)
        ctx.save_for_backward(p_f, lam_f, z_prev_f, rst_f)
        return Z_prime, Z_last

    @staticmethod
    def backward(
        ctx: Any,
        grad_Z_prime: torch.Tensor | None,
        grad_Z_last: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        B, T, H, A = ctx.meta
        p_f, lam_f, z_prev_f, rst_f = ctx.saved_tensors
        N_BHA = B * H * A
        dev = p_f.device

        gzp_f = (
            torch.zeros((N_BHA, T, 8, 16), dtype=torch.float32, device=dev)
            if grad_Z_prime is None
            else grad_Z_prime.permute(0, 2, 4, 1, 3, 5).contiguous().view(N_BHA, T, 8, 16)
        )
        gzl_f = (
            torch.zeros((N_BHA, 8, 16), dtype=torch.float32, device=dev)
            if grad_Z_last is None
            else grad_Z_last.permute(0, 1, 3, 2, 4).contiguous().view(N_BHA, 8, 16)
        )

        need_p_grad = ctx.needs_input_grad[0]
        gp_per_a = torch.empty((N_BHA, T, 8, 8), dtype=torch.float32, device=dev) if need_p_grad else p_f.new_empty(0)
        glam_f = torch.empty((N_BHA, T, 8), dtype=torch.float32, device=dev)
        gdz_f = torch.empty((N_BHA, T, 8, 16), dtype=torch.float32, device=dev)
        gzi_f = torch.empty((N_BHA, 8, 16), dtype=torch.float32, device=dev)

        _cel_mode_s_bwd_kernel[(N_BHA,)](
            p_f, lam_f, z_prev_f, rst_f, gzp_f, gzl_f,
            gp_per_a, glam_f, gdz_f, gzi_f,
            T=T, H=H, A=A, NEED_P_GRAD=need_p_grad, num_warps=1,
        )

        grad_P = (
            gp_per_a.view(B, H, A, T, 8, 8).sum(dim=2).permute(0, 2, 1, 3, 4).contiguous()
            if need_p_grad
            else None
        )
        grad_lam = glam_f.view(B, H, A, T, 8).permute(0, 3, 1, 4, 2).contiguous()
        grad_dZ = gdz_f.view(B, H, A, T, 8, 16).permute(0, 3, 1, 4, 2, 5).contiguous()
        grad_Z_init = gzi_f.view(B, H, A, 8, 16).permute(0, 1, 3, 2, 4).contiguous()
        return grad_P, grad_lam, grad_dZ, grad_Z_init, None


def triton_cel_mode_s_scan(
    P_soft: torch.Tensor,
    lam: torch.Tensor,
    dZ: torch.Tensor,
    Z_init: torch.Tensor,
    reset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused register-resident Triton Mode S affine scan."""
    return _TritonCELModeSFn.apply(P_soft, lam, dZ, Z_init, reset)


@triton.jit
def _sinkhorn_8x8_fwd_kernel(
    Z_ptr,       # [N, 8, 8]
    Tau_ptr,     # [1] FP32 CUDA Graph safe scalar buffer
    POut_ptr,    # [N, 8, 8]
    LseC_ptr,    # [N, N_ITERS, 8] (if SAVE_HIST)
    LseR_ptr,    # [N, N_ITERS, 8] (if SAVE_HIST)
    Z_STRIDE: tl.constexpr,
    N_ITERS: tl.constexpr,
    SAVE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    r = tl.arange(0, 8)
    c = tl.arange(0, 8)
    rc_off = r[:, None] * 8 + c[None, :]

    tau = tl.load(Tau_ptr)
    z = tl.load(Z_ptr + pid * Z_STRIDE + rc_off).to(tl.float32)
    log_p = z / tau

    for it in range(N_ITERS):
        m_c = tl.max(log_p, axis=0)
        e_c = tl.exp(log_p - m_c[None, :])
        lse_c = m_c + tl.log(tl.sum(e_c, axis=0))
        log_p = log_p - lse_c[None, :]
        if SAVE_HIST:
            tl.store(LseC_ptr + (pid * N_ITERS + it) * 8 + c, lse_c)

        m_r = tl.max(log_p, axis=1)
        e_r = tl.exp(log_p - m_r[:, None])
        lse_r = m_r + tl.log(tl.sum(e_r, axis=1))
        log_p = log_p - lse_r[:, None]
        if SAVE_HIST:
            tl.store(LseR_ptr + (pid * N_ITERS + it) * 8 + r, lse_r)

    tl.store(POut_ptr + pid * 64 + rc_off, tl.exp(log_p))


@triton.jit
def _sinkhorn_8x8_bwd_kernel(
    Z_ptr,           # [N, 8, 8]
    Tau_ptr,         # [1]
    POut_ptr,        # [N, 8, 8]
    LseC_ptr,        # [N, N_ITERS, 8]
    LseR_ptr,        # [N, N_ITERS, 8]
    GradP_ptr,       # [N, 8, 8]
    GradZ_ptr,       # [N, 8, 8]
    GradTauBuf_ptr,  # [N]
    Z_STRIDE: tl.constexpr,
    N_ITERS: tl.constexpr,
    NEED_Z_GRAD: tl.constexpr,
    NEED_TAU_GRAD: tl.constexpr,
):
    pid = tl.program_id(0)
    r = tl.arange(0, 8)
    c = tl.arange(0, 8)
    rc_off = r[:, None] * 8 + c[None, :]

    tau = tl.load(Tau_ptr)
    p_out = tl.load(POut_ptr + pid * 64 + rc_off)
    gp = tl.load(GradP_ptr + pid * 64 + rc_off)
    G = gp * p_out

    z = tl.load(Z_ptr + pid * Z_STRIDE + rc_off).to(tl.float32)
    log_p = z / tau
    for it in range(N_ITERS):
        lc = tl.load(LseC_ptr + (pid * N_ITERS + it) * 8 + c)
        lr = tl.load(LseR_ptr + (pid * N_ITERS + it) * 8 + r)
        log_p = log_p - lc[None, :] - lr[:, None]

    for step_rev in range(N_ITERS):
        it = N_ITERS - 1 - step_rev
        p_row = tl.exp(log_p)
        G = G - p_row * tl.sum(G, axis=1)[:, None]
        lr = tl.load(LseR_ptr + (pid * N_ITERS + it) * 8 + r)
        log_p = log_p + lr[:, None]
        p_col = tl.exp(log_p)
        G = G - p_col * tl.sum(G, axis=0)[None, :]
        lc = tl.load(LseC_ptr + (pid * N_ITERS + it) * 8 + c)
        log_p = log_p + lc[None, :]

    if NEED_Z_GRAD:
        tl.store(GradZ_ptr + pid * 64 + rc_off, G / tau)
    if NEED_TAU_GRAD:
        gtau = -tl.sum(G * z) / (tau * tau)
        tl.store(GradTauBuf_ptr + pid, gtau)


class _TritonSinkhorn8x8Fn(torch.autograd.Function):
    """CUDA-Graph-safe register-resident Triton 8x8 log-domain Sinkhorn (8x smaller LSE history)."""

    @staticmethod
    def forward(
        ctx: Any,
        z_mat: torch.Tensor,
        tau_route: torch.Tensor,
        n_iters: int,
    ) -> torch.Tensor:
        prefix = z_mat.shape[:-2]
        assert z_mat.shape[-2:] == (8, 8)
        z_f = z_mat.reshape(-1, 8, 8)
        if z_f.stride()[-2:] != (8, 1):
            z_f = z_f.contiguous()
        N = z_f.shape[0]
        dev = z_f.device

        p_out = torch.empty((N, 8, 8), dtype=torch.float32, device=dev)
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        if need_grad:
            lse_c = torch.empty((N, n_iters, 8), dtype=torch.float32, device=dev)
            lse_r = torch.empty((N, n_iters, 8), dtype=torch.float32, device=dev)
        else:
            lse_c = z_f.new_empty(0)
            lse_r = z_f.new_empty(0)

        _sinkhorn_8x8_fwd_kernel[(N,)](
            z_f, tau_route, p_out, lse_c, lse_r,
            Z_STRIDE=z_f.stride(0), N_ITERS=n_iters, SAVE_HIST=need_grad, num_warps=1,
        )
        ctx.prefix = prefix
        ctx.n_iters = n_iters
        ctx.save_for_backward(z_f, tau_route, p_out, lse_c, lse_r)
        return p_out.view(*prefix, 8, 8)

    @staticmethod
    def backward(ctx: Any, grad_P: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        z_f, tau_route, p_out, lse_c, lse_r = ctx.saved_tensors
        N = z_f.shape[0]
        dev = z_f.device
        gp_f = grad_P.contiguous().view(N, 8, 8)

        need_z = ctx.needs_input_grad[0]
        need_tau = ctx.needs_input_grad[1]
        gz_f = z_f.new_empty((N, 8, 8)) if need_z else z_f.new_empty(0)
        gtau_buf = torch.empty((N,), dtype=torch.float32, device=dev) if need_tau else z_f.new_empty(0)

        _sinkhorn_8x8_bwd_kernel[(N,)](
            z_f, tau_route, p_out, lse_c, lse_r, gp_f, gz_f, gtau_buf,
            Z_STRIDE=z_f.stride(0), N_ITERS=ctx.n_iters, NEED_Z_GRAD=need_z, NEED_TAU_GRAD=need_tau, num_warps=1,
        )
        grad_z = gz_f.view(*ctx.prefix, 8, 8) if need_z else None
        grad_tau = gtau_buf.sum().to(tau_route.dtype) if need_tau else None
        return grad_z, grad_tau, None


def triton_sinkhorn_8x8(
    z_mat: torch.Tensor,
    tau_route: float | torch.Tensor = 1.0,
    n_iters: int = 8,
) -> torch.Tensor:
    """Fused 8x8 Sinkhorn forward+backward (FP32 arithmetic, CUDA-Graph-safe)."""
    if (
        isinstance(tau_route, torch.Tensor)
        and tau_route.is_cuda
        and tau_route.dtype == torch.float32
        and tau_route.ndim == 0
    ):
        tau_t = tau_route
    else:
        tau_t = torch.tensor(float(tau_route), dtype=torch.float32, device=z_mat.device)
    return _TritonSinkhorn8x8Fn.apply(z_mat, tau_t, n_iters)


@triton.jit
def _cel_mode_s_fused_fwd_kernel(
    C_init_ptr,     # [B, H, 8, A, 4]
    E_init_ptr,     # [B, H, 8, A, M_A, 2]
    CAnc_ptr,       # [H, 8, A, 4] (if HAS_ANCHOR)
    EAnc_ptr,       # [H, 8, A, M_A, 2] (if HAS_ANCHOR)
    P_ptr,          # [B, T, H, 8, 8]
    Lam_ptr,        # [B, T, H, 8, A]
    Omega_ptr,      # [B, T, H, 8, A, K]
    KHat_ptr,       # [B, T, H, K, A, 2]
    DvErr_ptr,      # [B, T, H, K, A, M_A]
    QHat_ptr,       # [B, T, H, K, A, 2]
    RRead_ptr,      # [B, T, H, K, 8]
    Reset_ptr,      # [B, T]
    YRes_ptr,       # [B, T, H, K, A, M_A]
    UBar_ptr,       # [B, T, H, K, A]
    CLast_ptr,      # [B, H, 8, A, 4]
    ELast_ptr,      # [B, H, 8, A, M_A, 2]
    ZBoundC_ptr,    # [N_BHA, BLOCKS, 8, 4] (if SAVE_HIST)
    ZBoundE_ptr,    # [N_BHA, BLOCKS, 8, M_PAD, 2] (if SAVE_HIST)
    T: tl.constexpr,
    H: tl.constexpr,
    A: tl.constexpr,
    M_A: tl.constexpr,
    M_PAD: tl.constexpr,
    K_PROPS: tl.constexpr,
    TAU: tl.constexpr,
    CHUNK: tl.constexpr,
    SAVE_HIST: tl.constexpr,
    HAS_ANCHOR: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = pid // A
    a = pid % A
    b = bh // H
    h = bh % H

    i = tl.arange(0, 8)
    k_idx = tl.arange(0, 8)
    m = tl.arange(0, M_PAD)
    m_mask = m < M_A
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK

    c_base = ((bh * 8 + i) * A + a) * 4
    c00 = tl.load(C_init_ptr + c_base + 0)
    c01 = tl.load(C_init_ptr + c_base + 1)
    c10 = tl.load(C_init_ptr + c_base + 2)
    c11 = tl.load(C_init_ptr + c_base + 3)

    e_base = (((bh * 8 + i[:, None]) * A + a) * M_A + m[None, :]) * 2
    e0 = tl.load(E_init_ptr + e_base + 0, mask=m_mask[None, :], other=0.0)
    e1 = tl.load(E_init_ptr + e_base + 1, mask=m_mask[None, :], other=0.0)

    if HAS_ANCHOR:
        ca_base = ((h * 8 + i) * A + a) * 4
        ca00 = tl.load(CAnc_ptr + ca_base + 0)
        ca01 = tl.load(CAnc_ptr + ca_base + 1)
        ca10 = tl.load(CAnc_ptr + ca_base + 2)
        ca11 = tl.load(CAnc_ptr + ca_base + 3)

        ea_base = (((h * 8 + i[:, None]) * A + a) * M_A + m[None, :]) * 2
        ea0 = tl.load(EAnc_ptr + ea_base + 0, mask=m_mask[None, :], other=0.0)
        ea1 = tl.load(EAnc_ptr + ea_base + 1, mask=m_mask[None, :], other=0.0)

    for block in range(blocks):
        if SAVE_HIST:
            zbc_base = (pid * blocks + block) * 32 + i * 4
            tl.store(ZBoundC_ptr + zbc_base + 0, c00)
            tl.store(ZBoundC_ptr + zbc_base + 1, c01)
            tl.store(ZBoundC_ptr + zbc_base + 2, c10)
            tl.store(ZBoundC_ptr + zbc_base + 3, c11)
            zbe_base = (pid * blocks + block) * (8 * M_PAD * 2) + i[:, None] * (M_PAD * 2) + m[None, :] * 2
            tl.store(ZBoundE_ptr + zbe_base + 0, e0, mask=m_mask[None, :])
            tl.store(ZBoundE_ptr + zbe_base + 1, e1, mask=m_mask[None, :])

        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        for t in range(start, stop):
            bth = (b * T + t) * H + h
            rst = tl.load(Reset_ptr + b * T + t)
            rst_flag = rst > 0.5
            lam_raw = tl.load(Lam_ptr + (bth * 8 + i) * A + a)
            P_t = tl.load(P_ptr + bth * 64 + i[:, None] * 8 + k_idx[None, :])

            if HAS_ANCHOR:
                cin00 = tl.where(rst_flag, ca00, c00)
                cin01 = tl.where(rst_flag, ca01, c01)
                cin10 = tl.where(rst_flag, ca10, c10)
                cin11 = tl.where(rst_flag, ca11, c11)
                ein0 = tl.where(rst_flag, ea0, e0)
                ein1 = tl.where(rst_flag, ea1, e1)
            else:
                cin00 = tl.where(rst_flag, 0.0, c00)
                cin01 = tl.where(rst_flag, 0.0, c01)
                cin10 = tl.where(rst_flag, 0.0, c10)
                cin11 = tl.where(rst_flag, 0.0, c11)
                ein0 = tl.where(rst_flag, 0.0, e0)
                ein1 = tl.where(rst_flag, 0.0, e1)

            c_rot00 = tl.sum(P_t * cin00[None, :], axis=1)
            c_rot01 = tl.sum(P_t * cin01[None, :], axis=1)
            c_rot10 = tl.sum(P_t * cin10[None, :], axis=1)
            c_rot11 = tl.sum(P_t * cin11[None, :], axis=1)
            e_rot0 = tl.sum(P_t[:, :, None] * ein0[None, :, :], axis=1)
            e_rot1 = tl.sum(P_t[:, :, None] * ein1[None, :, :], axis=1)

            cp00 = lam_raw * c_rot00
            cp01 = lam_raw * c_rot01
            cp10 = lam_raw * c_rot10
            cp11 = lam_raw * c_rot11
            ep0 = lam_raw[:, None] * e_rot0
            ep1 = lam_raw[:, None] * e_rot1

            # Stage 3: Pre-write 2x2 SPD ridge readout
            m00 = cp00 + TAU
            m01 = cp01
            m10 = cp10
            m11 = cp11 + TAU
            det = m00 * m11 - m01 * m10

            for p in tl.static_range(K_PROPS):
                ka_off = (bth * K_PROPS + p) * A + a
                q0 = tl.load(QHat_ptr + ka_off * 2 + 0)
                q1 = tl.load(QHat_ptr + ka_off * 2 + 1)
                q_fin = ((q0 * 0.0) == 0.0) & ((q1 * 0.0) == 0.0)
                q_sq = q0 * q0 + q1 * q1

                a0 = (m11 * q0 - m01 * q1) / det
                a1 = (-m10 * q0 + m00 * q1) / det
                a_fin = ((a0 * 0.0) == 0.0) & ((a1 * 0.0) == 0.0)

                y_slot = ep0 * a0[:, None] + ep1 * a1[:, None]
                e_fin = tl.sum(tl.where((y_slot * 0.0) == 0.0, 0, 1), axis=1) == 0
                solve_ok = q_fin & a_fin & e_fin

                y_slot = tl.where(solve_ok[:, None], y_slot, 0.0)
                u_slot = tl.where(
                    q_fin,
                    tl.where(solve_ok, TAU * (q0 * a0 + q1 * a1), q_sq),
                    0.0,
                )

                r_i = tl.load(RRead_ptr + (bth * K_PROPS + p) * 8 + i)
                y_res = tl.sum(r_i[:, None] * y_slot, axis=0)
                u_bar = tl.sum(r_i * u_slot, axis=0)

                tl.store(YRes_ptr + ka_off * M_A + m, y_res, mask=m_mask)
                tl.store(UBar_ptr + ka_off, u_bar)

            # Stage 4: Normal write accumulation
            dc00 = tl.zeros([8], dtype=tl.float32)
            dc01 = tl.zeros([8], dtype=tl.float32)
            dc10 = tl.zeros([8], dtype=tl.float32)
            dc11 = tl.zeros([8], dtype=tl.float32)
            de0 = tl.zeros([8, M_PAD], dtype=tl.float32)
            de1 = tl.zeros([8, M_PAD], dtype=tl.float32)

            for p in tl.static_range(K_PROPS):
                om = tl.load(Omega_ptr + ((bth * 8 + i) * A + a) * K_PROPS + p)
                ka_off = (bth * K_PROPS + p) * A + a
                k0 = tl.load(KHat_ptr + ka_off * 2 + 0)
                k1 = tl.load(KHat_ptr + ka_off * 2 + 1)
                dv = tl.load(DvErr_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)

                dc00 += om * (k0 * k0)
                dc01 += om * (k0 * k1)
                dc10 += om * (k1 * k0)
                dc11 += om * (k1 * k1)
                de0 += (om * k0)[:, None] * dv[None, :]
                de1 += (om * k1)[:, None] * dv[None, :]

            w_ok_c = ((dc00 * 0.0) == 0.0) & ((dc01 * 0.0) == 0.0) & ((dc10 * 0.0) == 0.0) & ((dc11 * 0.0) == 0.0)
            w_ok_e = (tl.sum(tl.where(((de0 * 0.0) == 0.0) & ((de1 * 0.0) == 0.0), 0, 1), axis=1) == 0)
            w_ok = w_ok_c & w_ok_e

            c00 = cp00 + tl.where(w_ok, dc00, 0.0)
            c01 = cp01 + tl.where(w_ok, dc01, 0.0)
            c10 = cp10 + tl.where(w_ok, dc10, 0.0)
            c11 = cp11 + tl.where(w_ok, dc11, 0.0)
            e0 = ep0 + tl.where(w_ok[:, None], de0, 0.0)
            e1 = ep1 + tl.where(w_ok[:, None], de1, 0.0)

    tl.store(CLast_ptr + c_base + 0, c00)
    tl.store(CLast_ptr + c_base + 1, c01)
    tl.store(CLast_ptr + c_base + 2, c10)
    tl.store(CLast_ptr + c_base + 3, c11)

    tl.store(ELast_ptr + e_base + 0, e0, mask=m_mask[None, :])
    tl.store(ELast_ptr + e_base + 1, e1, mask=m_mask[None, :])


@triton.jit
def _cel_mode_s_fused_bwd_kernel(
    CAnc_ptr,         # [H, 8, A, 4] (if HAS_ANCHOR)
    EAnc_ptr,         # [H, 8, A, M_A, 2] (if HAS_ANCHOR)
    P_ptr,            # [B, T, H, 8, 8]
    Lam_ptr,          # [B, T, H, 8, A]
    Omega_ptr,        # [B, T, H, 8, A, K]
    KHat_ptr,         # [B, T, H, K, A, 2]
    DvErr_ptr,        # [B, T, H, K, A, M_A]
    QHat_ptr,         # [B, T, H, K, A, 2]
    RRead_ptr,        # [B, T, H, K, 8]
    Reset_ptr,        # [B, T]
    ZBoundC_ptr,      # [N_BHA, BLOCKS, 8, 4]
    ZBoundE_ptr,      # [N_BHA, BLOCKS, 8, M_PAD, 2]
    GradYRes_ptr,     # [B, T, H, K, A, M_A]
    GradUBar_ptr,     # [B, T, H, K, A]
    GradCLast_ptr,    # [B, H, 8, A, 4]
    GradELast_ptr,    # [B, H, 8, A, M_A, 2]
    GradPPerA_ptr,    # [B, T, H, A, 8, 8] (if NEED_P_GRAD)
    GradLam_ptr,      # [B, T, H, 8, A]
    GradOmega_ptr,    # [B, T, H, 8, A, K]
    GradKHat_ptr,     # [B, T, H, K, A, 2]
    GradDvErr_ptr,    # [B, T, H, K, A, M_A]
    GradQHat_ptr,     # [B, T, H, K, A, 2]
    GradR_ptr,        # [B, T, H, A, K, 8]
    GradCInit_ptr,    # [B, H, 8, A, 4]
    GradEInit_ptr,    # [B, H, 8, A, M_A, 2]
    T: tl.constexpr,
    H: tl.constexpr,
    A: tl.constexpr,
    M_A: tl.constexpr,
    M_PAD: tl.constexpr,
    K_PROPS: tl.constexpr,
    TAU: tl.constexpr,
    CHUNK: tl.constexpr,
    NEED_P_GRAD: tl.constexpr,
    HAS_ANCHOR: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = pid // A
    a = pid % A
    b = bh // H
    h = bh % H

    i = tl.arange(0, 8)
    k_idx = tl.arange(0, 8)
    m = tl.arange(0, M_PAD)
    m_mask = m < M_A
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK

    c_base = ((bh * 8 + i) * A + a) * 4
    gc00 = tl.load(GradCLast_ptr + c_base + 0)
    gc01 = tl.load(GradCLast_ptr + c_base + 1)
    gc10 = tl.load(GradCLast_ptr + c_base + 2)
    gc11 = tl.load(GradCLast_ptr + c_base + 3)

    e_base = (((bh * 8 + i[:, None]) * A + a) * M_A + m[None, :]) * 2
    ge0 = tl.load(GradELast_ptr + e_base + 0, mask=m_mask[None, :], other=0.0)
    ge1 = tl.load(GradELast_ptr + e_base + 1, mask=m_mask[None, :], other=0.0)

    if HAS_ANCHOR:
        ca_base = ((h * 8 + i) * A + a) * 4
        ca00 = tl.load(CAnc_ptr + ca_base + 0)
        ca01 = tl.load(CAnc_ptr + ca_base + 1)
        ca10 = tl.load(CAnc_ptr + ca_base + 2)
        ca11 = tl.load(CAnc_ptr + ca_base + 3)

        ea_base = (((h * 8 + i[:, None]) * A + a) * M_A + m[None, :]) * 2
        ea0 = tl.load(EAnc_ptr + ea_base + 0, mask=m_mask[None, :], other=0.0)
        ea1 = tl.load(EAnc_ptr + ea_base + 1, mask=m_mask[None, :], other=0.0)

    for reverse_block in range(blocks):
        block = blocks - 1 - reverse_block
        zbc_base = (pid * blocks + block) * 32 + i * 4
        cb00 = tl.load(ZBoundC_ptr + zbc_base + 0)
        cb01 = tl.load(ZBoundC_ptr + zbc_base + 1)
        cb10 = tl.load(ZBoundC_ptr + zbc_base + 2)
        cb11 = tl.load(ZBoundC_ptr + zbc_base + 3)
        zbe_base = (pid * blocks + block) * (8 * M_PAD * 2) + i[:, None] * (M_PAD * 2) + m[None, :] * 2
        eb0 = tl.load(ZBoundE_ptr + zbe_base + 0, mask=m_mask[None, :], other=0.0)
        eb1 = tl.load(ZBoundE_ptr + zbe_base + 1, mask=m_mask[None, :], other=0.0)

        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        for step_rev in range(stop - start):
            t = stop - 1 - step_rev
            c00 = cb00
            c01 = cb01
            c10 = cb10
            c11 = cb11
            e0 = eb0
            e1 = eb1
            for prev in range(start, t):
                bth_p = (b * T + prev) * H + h
                rst_p = tl.load(Reset_ptr + b * T + prev)
                rst_p_flag = rst_p > 0.5
                lam_p = tl.load(Lam_ptr + (bth_p * 8 + i) * A + a)
                P_p = tl.load(P_ptr + bth_p * 64 + i[:, None] * 8 + k_idx[None, :])
                if HAS_ANCHOR:
                    cinp00 = tl.where(rst_p_flag, ca00, c00)
                    cinp01 = tl.where(rst_p_flag, ca01, c01)
                    cinp10 = tl.where(rst_p_flag, ca10, c10)
                    cinp11 = tl.where(rst_p_flag, ca11, c11)
                    einp0 = tl.where(rst_p_flag, ea0, e0)
                    einp1 = tl.where(rst_p_flag, ea1, e1)
                else:
                    cinp00 = tl.where(rst_p_flag, 0.0, c00)
                    cinp01 = tl.where(rst_p_flag, 0.0, c01)
                    cinp10 = tl.where(rst_p_flag, 0.0, c10)
                    cinp11 = tl.where(rst_p_flag, 0.0, c11)
                    einp0 = tl.where(rst_p_flag, 0.0, e0)
                    einp1 = tl.where(rst_p_flag, 0.0, e1)

                cpp00 = lam_p * tl.sum(P_p * cinp00[None, :], axis=1)
                cpp01 = lam_p * tl.sum(P_p * cinp01[None, :], axis=1)
                cpp10 = lam_p * tl.sum(P_p * cinp10[None, :], axis=1)
                cpp11 = lam_p * tl.sum(P_p * cinp11[None, :], axis=1)
                epp0 = lam_p[:, None] * tl.sum(P_p[:, :, None] * einp0[None, :, :], axis=1)
                epp1 = lam_p[:, None] * tl.sum(P_p[:, :, None] * einp1[None, :, :], axis=1)

                dcp00 = tl.zeros([8], dtype=tl.float32)
                dcp01 = tl.zeros([8], dtype=tl.float32)
                dcp10 = tl.zeros([8], dtype=tl.float32)
                dcp11 = tl.zeros([8], dtype=tl.float32)
                dep0 = tl.zeros([8, M_PAD], dtype=tl.float32)
                dep1 = tl.zeros([8, M_PAD], dtype=tl.float32)
                for p in tl.static_range(K_PROPS):
                    om_p = tl.load(Omega_ptr + ((bth_p * 8 + i) * A + a) * K_PROPS + p)
                    ka_p = (bth_p * K_PROPS + p) * A + a
                    kp0 = tl.load(KHat_ptr + ka_p * 2 + 0)
                    kp1 = tl.load(KHat_ptr + ka_p * 2 + 1)
                    dvp = tl.load(DvErr_ptr + ka_p * M_A + m, mask=m_mask, other=0.0)
                    dcp00 += om_p * (kp0 * kp0)
                    dcp01 += om_p * (kp0 * kp1)
                    dcp10 += om_p * (kp1 * kp0)
                    dcp11 += om_p * (kp1 * kp1)
                    dep0 += (om_p * kp0)[:, None] * dvp[None, :]
                    dep1 += (om_p * kp1)[:, None] * dvp[None, :]

                w_ok_cp = ((dcp00 * 0.0) == 0.0) & ((dcp01 * 0.0) == 0.0) & ((dcp10 * 0.0) == 0.0) & ((dcp11 * 0.0) == 0.0)
                w_ok_ep = (tl.sum(tl.where(((dep0 * 0.0) == 0.0) & ((dep1 * 0.0) == 0.0), 0, 1), axis=1) == 0)
                w_ok_p = w_ok_cp & w_ok_ep
                c00 = cpp00 + tl.where(w_ok_p, dcp00, 0.0)
                c01 = cpp01 + tl.where(w_ok_p, dcp01, 0.0)
                c10 = cpp10 + tl.where(w_ok_p, dcp10, 0.0)
                c11 = cpp11 + tl.where(w_ok_p, dcp11, 0.0)
                e0 = epp0 + tl.where(w_ok_p[:, None], dep0, 0.0)
                e1 = epp1 + tl.where(w_ok_p[:, None], dep1, 0.0)

            bth = (b * T + t) * H + h
            rst = tl.load(Reset_ptr + b * T + t)
            rst_flag = rst > 0.5
            lam_raw = tl.load(Lam_ptr + (bth * 8 + i) * A + a)
            P_t = tl.load(P_ptr + bth * 64 + i[:, None] * 8 + k_idx[None, :])

            if HAS_ANCHOR:
                cin00 = tl.where(rst_flag, ca00, c00)
                cin01 = tl.where(rst_flag, ca01, c01)
                cin10 = tl.where(rst_flag, ca10, c10)
                cin11 = tl.where(rst_flag, ca11, c11)
                ein0 = tl.where(rst_flag, ea0, e0)
                ein1 = tl.where(rst_flag, ea1, e1)
            else:
                cin00 = tl.where(rst_flag, 0.0, c00)
                cin01 = tl.where(rst_flag, 0.0, c01)
                cin10 = tl.where(rst_flag, 0.0, c10)
                cin11 = tl.where(rst_flag, 0.0, c11)
                ein0 = tl.where(rst_flag, 0.0, e0)
                ein1 = tl.where(rst_flag, 0.0, e1)

            c_rot00 = tl.sum(P_t * cin00[None, :], axis=1)
            c_rot01 = tl.sum(P_t * cin01[None, :], axis=1)
            c_rot10 = tl.sum(P_t * cin10[None, :], axis=1)
            c_rot11 = tl.sum(P_t * cin11[None, :], axis=1)
            e_rot0 = tl.sum(P_t[:, :, None] * ein0[None, :, :], axis=1)
            e_rot1 = tl.sum(P_t[:, :, None] * ein1[None, :, :], axis=1)

            cp00 = lam_raw * c_rot00
            cp01 = lam_raw * c_rot01
            cp10 = lam_raw * c_rot10
            cp11 = lam_raw * c_rot11
            ep0 = lam_raw[:, None] * e_rot0
            ep1 = lam_raw[:, None] * e_rot1

            # Recompute write_ok and write parameter grads from (gc, ge)
            dc00 = tl.zeros([8], dtype=tl.float32)
            dc01 = tl.zeros([8], dtype=tl.float32)
            dc10 = tl.zeros([8], dtype=tl.float32)
            dc11 = tl.zeros([8], dtype=tl.float32)
            de0 = tl.zeros([8, M_PAD], dtype=tl.float32)
            de1 = tl.zeros([8, M_PAD], dtype=tl.float32)
            for p in tl.static_range(K_PROPS):
                om = tl.load(Omega_ptr + ((bth * 8 + i) * A + a) * K_PROPS + p)
                ka_off = (bth * K_PROPS + p) * A + a
                k0 = tl.load(KHat_ptr + ka_off * 2 + 0)
                k1 = tl.load(KHat_ptr + ka_off * 2 + 1)
                dv = tl.load(DvErr_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)
                dc00 += om * (k0 * k0)
                dc01 += om * (k0 * k1)
                dc10 += om * (k1 * k0)
                dc11 += om * (k1 * k1)
                de0 += (om * k0)[:, None] * dv[None, :]
                de1 += (om * k1)[:, None] * dv[None, :]

            w_ok_c = ((dc00 * 0.0) == 0.0) & ((dc01 * 0.0) == 0.0) & ((dc10 * 0.0) == 0.0) & ((dc11 * 0.0) == 0.0)
            w_ok_e = (tl.sum(tl.where(((de0 * 0.0) == 0.0) & ((de1 * 0.0) == 0.0), 0, 1), axis=1) == 0)
            w_ok = w_ok_c & w_ok_e

            for p in tl.static_range(K_PROPS):
                om_ptr_off = ((bth * 8 + i) * A + a) * K_PROPS + p
                om = tl.load(Omega_ptr + om_ptr_off)
                ka_off = (bth * K_PROPS + p) * A + a
                k0 = tl.load(KHat_ptr + ka_off * 2 + 0)
                k1 = tl.load(KHat_ptr + ka_off * 2 + 1)
                dv = tl.load(DvErr_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)

                gom = (
                    (k0 * k0) * gc00
                    + (k0 * k1) * gc01
                    + (k1 * k0) * gc10
                    + (k1 * k1) * gc11
                    + tl.sum((k0 * ge0 + k1 * ge1) * dv[None, :], axis=1)
                )
                gom = tl.where(w_ok, gom, 0.0)
                tl.store(GradOmega_ptr + om_ptr_off, gom)

                om_ok = tl.where(w_ok, om, 0.0)
                ge0_dot_dv = tl.sum(ge0 * dv[None, :], axis=1)
                ge1_dot_dv = tl.sum(ge1 * dv[None, :], axis=1)
                gk0 = tl.sum(om_ok * (2.0 * k0 * gc00 + k1 * (gc01 + gc10) + ge0_dot_dv), axis=0)
                gk1 = tl.sum(om_ok * (2.0 * k1 * gc11 + k0 * (gc01 + gc10) + ge1_dot_dv), axis=0)
                tl.store(GradKHat_ptr + ka_off * 2 + 0, gk0)
                tl.store(GradKHat_ptr + ka_off * 2 + 1, gk1)

                gdv = tl.sum((om_ok * k0)[:, None] * ge0 + (om_ok * k1)[:, None] * ge1, axis=0)
                tl.store(GradDvErr_ptr + ka_off * M_A + m, gdv, mask=m_mask)

            # Readout adjoint into (gcp, gep)
            gcp00 = gc00
            gcp01 = gc01
            gcp10 = gc10
            gcp11 = gc11
            gep0 = ge0
            gep1 = ge1

            m00 = cp00 + TAU
            m01 = cp01
            m10 = cp10
            m11 = cp11 + TAU
            det = m00 * m11 - m01 * m10

            for p in tl.static_range(K_PROPS):
                ka_off = (bth * K_PROPS + p) * A + a
                q0 = tl.load(QHat_ptr + ka_off * 2 + 0)
                q1 = tl.load(QHat_ptr + ka_off * 2 + 1)
                q_fin = ((q0 * 0.0) == 0.0) & ((q1 * 0.0) == 0.0)

                a0 = (m11 * q0 - m01 * q1) / det
                a1 = (-m10 * q0 + m00 * q1) / det
                a_fin = ((a0 * 0.0) == 0.0) & ((a1 * 0.0) == 0.0)

                y_slot = ep0 * a0[:, None] + ep1 * a1[:, None]
                e_fin = tl.sum(tl.where((y_slot * 0.0) == 0.0, 0, 1), axis=1) == 0
                solve_ok = q_fin & a_fin & e_fin
                y_slot = tl.where(solve_ok[:, None], y_slot, 0.0)
                u_slot = tl.where(q_fin, tl.where(solve_ok, TAU * (q0 * a0 + q1 * a1), q0 * q0 + q1 * q1), 0.0)

                r_i = tl.load(RRead_ptr + (bth * K_PROPS + p) * 8 + i)
                gy = tl.load(GradYRes_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)
                gu = tl.load(GradUBar_ptr + ka_off)

                gr = tl.sum(gy[None, :] * y_slot, axis=1) + gu * u_slot
                tl.store(GradR_ptr + ((bth * A + a) * K_PROPS + p) * 8 + i, gr)

                r_ok = tl.where(solve_ok, r_i, 0.0)
                gep0 += (r_ok * a0)[:, None] * gy[None, :]
                gep1 += (r_ok * a1)[:, None] * gy[None, :]

                gy_dot_e0 = tl.sum(ep0 * gy[None, :], axis=1)
                gy_dot_e1 = tl.sum(ep1 * gy[None, :], axis=1)
                ga0 = r_ok * (gy_dot_e0 + gu * TAU * q0)
                ga1 = r_ok * (gy_dot_e1 + gu * TAU * q1)

                beta0 = (m11 * ga0 - m10 * ga1) / det
                beta1 = (-m01 * ga0 + m00 * ga1) / det
                beta0 = tl.where(solve_ok, beta0, 0.0)
                beta1 = tl.where(solve_ok, beta1, 0.0)

                gcp00 -= beta0 * a0
                gcp01 -= beta0 * a1
                gcp10 -= beta1 * a0
                gcp11 -= beta1 * a1

                gq0_d = tl.where(q_fin, tl.where(solve_ok, beta0 + r_i * gu * TAU * a0, 2.0 * r_i * gu * q0), 0.0)
                gq1_d = tl.where(q_fin, tl.where(solve_ok, beta1 + r_i * gu * TAU * a1, 2.0 * r_i * gu * q1), 0.0)
                tl.store(GradQHat_ptr + ka_off * 2 + 0, tl.sum(gq0_d, axis=0))
                tl.store(GradQHat_ptr + ka_off * 2 + 1, tl.sum(gq1_d, axis=0))

            # Propagate across z_prime = lam_raw * P_t @ z_in
            glam = (
                gcp00 * c_rot00
                + gcp01 * c_rot01
                + gcp10 * c_rot10
                + gcp11 * c_rot11
                + tl.sum(gep0 * e_rot0 + gep1 * e_rot1, axis=1)
            )
            tl.store(GradLam_ptr + (bth * 8 + i) * A + a, glam)

            grot00 = lam_raw * gcp00
            grot01 = lam_raw * gcp01
            grot10 = lam_raw * gcp10
            grot11 = lam_raw * gcp11
            grot_e0 = lam_raw[:, None] * gep0
            grot_e1 = lam_raw[:, None] * gep1

            if NEED_P_GRAD:
                gp = (
                    grot00[:, None] * cin00[None, :]
                    + grot01[:, None] * cin01[None, :]
                    + grot10[:, None] * cin10[None, :]
                    + grot11[:, None] * cin11[None, :]
                    + tl.sum(grot_e0[:, None, :] * ein0[None, :, :], axis=2)
                    + tl.sum(grot_e1[:, None, :] * ein1[None, :, :], axis=2)
                )
                tl.store(GradPPerA_ptr + (bth * A + a) * 64 + i[:, None] * 8 + k_idx[None, :], gp)

            gc00 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot00[:, None], axis=0))
            gc01 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot01[:, None], axis=0))
            gc10 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot10[:, None], axis=0))
            gc11 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot11[:, None], axis=0))
            ge0 = tl.where(rst_flag, 0.0, tl.sum(P_t[:, :, None] * grot_e0[:, None, :], axis=0))
            ge1 = tl.where(rst_flag, 0.0, tl.sum(P_t[:, :, None] * grot_e1[:, None, :], axis=0))

    tl.store(GradCInit_ptr + c_base + 0, gc00)
    tl.store(GradCInit_ptr + c_base + 1, gc01)
    tl.store(GradCInit_ptr + c_base + 2, gc10)
    tl.store(GradCInit_ptr + c_base + 3, gc11)

    tl.store(GradEInit_ptr + e_base + 0, ge0, mask=m_mask[None, :])
    tl.store(GradEInit_ptr + e_base + 1, ge1, mask=m_mask[None, :])


class _TritonCELModeSFusedFn(torch.autograd.Function):
    """Fused zero-permute, chunk-recomputed register-resident Triton forward+backward for CEL Mode S."""

    @staticmethod
    def forward(
        ctx: Any,
        P_soft: torch.Tensor,      # [B, T, H, 8, 8]
        lam: torch.Tensor,         # [B, T, H, 8, A]
        omega: torch.Tensor,       # [B, T, H, 8, A, K]
        k_hat: torch.Tensor,       # [B, T, H, K, A, 2]
        dv_err: torch.Tensor,      # [B, T, H, K, A, m_a]
        q_hat: torch.Tensor,       # [B, T, H, K, A, 2]
        r_read: torch.Tensor,      # [B, T, H, K, 8]
        C_init: torch.Tensor,      # [B, H, 8, A, 2, 2]
        E_init: torch.Tensor,      # [B, H, 8, A, m_a, 2]
        reset: torch.Tensor,       # [B, T]
        tau: float,
        C_anchor: torch.Tensor | None = None,  # [H, 8, A, 2, 2]
        E_anchor: torch.Tensor | None = None,  # [H, 8, A, m_a, 2]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, J, A, K = omega.shape
        m_a = E_init.shape[-2]
        M_PAD = 4 if m_a <= 4 else 8
        CHUNK = 8
        assert J == 8 and b_a_check(k_hat) and m_a <= M_PAD

        N_BHA = B * H * A
        dev = lam.device
        blocks = (T + CHUNK - 1) // CHUNK

        p_f = P_soft.contiguous()
        lam_f = lam.contiguous()
        om_f = omega.contiguous()
        k_f = k_hat.contiguous()
        dv_f = dv_err.contiguous()
        q_f = q_hat.contiguous()
        r_f = r_read.contiguous()
        ci_f = C_init.contiguous()
        ei_f = E_init.contiguous()
        rst_f = reset.to(torch.float32).contiguous()

        has_anchor = (C_anchor is not None) and (E_anchor is not None)
        if has_anchor:
            ca_f = C_anchor.contiguous()
            ea_f = E_anchor.contiguous()
        else:
            ca_f = lam_f.new_empty(0)
            ea_f = lam_f.new_empty(0)

        y_res = torch.empty((B, T, H, K, A, m_a), dtype=torch.float32, device=dev)
        u_bar = torch.empty((B, T, H, K, A), dtype=torch.float32, device=dev)
        C_last = torch.empty((B, H, 8, A, 2, 2), dtype=torch.float32, device=dev)
        E_last = torch.empty((B, H, 8, A, m_a, 2), dtype=torch.float32, device=dev)

        need_grad = any(ctx.needs_input_grad)
        if need_grad:
            z_bound_c = torch.empty((N_BHA, blocks, 8, 4), dtype=torch.float32, device=dev)
            z_bound_e = torch.empty((N_BHA, blocks, 8, M_PAD, 2), dtype=torch.float32, device=dev)
        else:
            z_bound_c = lam_f.new_empty(0)
            z_bound_e = lam_f.new_empty(0)

        _cel_mode_s_fused_fwd_kernel[(N_BHA,)](
            ci_f, ei_f, ca_f, ea_f, p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f,
            y_res, u_bar, C_last, E_last, z_bound_c, z_bound_e,
            T=T, H=H, A=A, M_A=m_a, M_PAD=M_PAD, K_PROPS=K, TAU=float(tau), CHUNK=CHUNK,
            SAVE_HIST=need_grad, HAS_ANCHOR=has_anchor,
            num_warps=2,
        )

        ctx.meta = (B, T, H, A, m_a, M_PAD, K, float(tau), CHUNK, has_anchor)
        ctx.save_for_backward(ca_f, ea_f, p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f, z_bound_c, z_bound_e)
        return y_res, u_bar, C_last, E_last

    @staticmethod
    def backward(
        ctx: Any,
        grad_y_res: torch.Tensor | None,
        grad_u_bar: torch.Tensor | None,
        grad_C_last: torch.Tensor | None,
        grad_E_last: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        B, T, H, A, m_a, M_PAD, K, tau, CHUNK, has_anchor = ctx.meta
        ca_f, ea_f, p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f, z_bound_c, z_bound_e = ctx.saved_tensors
        N_BHA = B * H * A
        dev = lam_f.device

        gy_f = torch.zeros((B, T, H, K, A, m_a), dtype=torch.float32, device=dev) if grad_y_res is None else grad_y_res.contiguous()
        gu_f = torch.zeros((B, T, H, K, A), dtype=torch.float32, device=dev) if grad_u_bar is None else grad_u_bar.contiguous()
        gcl_f = torch.zeros((B, H, 8, A, 2, 2), dtype=torch.float32, device=dev) if grad_C_last is None else grad_C_last.contiguous()
        gel_f = torch.zeros((B, H, 8, A, m_a, 2), dtype=torch.float32, device=dev) if grad_E_last is None else grad_E_last.contiguous()

        need_p_grad = ctx.needs_input_grad[0]
        gp_per_a = torch.empty((B, T, H, A, 8, 8), dtype=torch.float32, device=dev) if need_p_grad else p_f.new_empty(0)
        grad_lam = torch.empty_like(lam_f)
        grad_om = torch.empty_like(om_f)
        grad_k = torch.empty_like(k_f)
        grad_dv = torch.empty_like(dv_f)
        grad_q = torch.empty_like(q_f)
        gr_per_a = torch.empty((B, T, H, A, K, 8), dtype=torch.float32, device=dev)
        grad_ci = torch.empty((B, H, 8, A, 2, 2), dtype=torch.float32, device=dev)
        grad_ei = torch.empty((B, H, 8, A, m_a, 2), dtype=torch.float32, device=dev)

        _cel_mode_s_fused_bwd_kernel[(N_BHA,)](
            ca_f, ea_f, p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f, z_bound_c, z_bound_e,
            gy_f, gu_f, gcl_f, gel_f,
            gp_per_a, grad_lam, grad_om, grad_k, grad_dv, grad_q, gr_per_a, grad_ci, grad_ei,
            T=T, H=H, A=A, M_A=m_a, M_PAD=M_PAD, K_PROPS=K, TAU=tau, CHUNK=CHUNK,
            NEED_P_GRAD=need_p_grad, HAS_ANCHOR=has_anchor,
            num_warps=2,
        )

        grad_P = gp_per_a.sum(dim=3) if need_p_grad else None
        grad_r = gr_per_a.sum(dim=3)
        return grad_P, grad_lam, grad_om, grad_k, grad_dv, grad_q, grad_r, grad_ci, grad_ei, None, None, None, None


@triton.jit
def _cel_ms_par_fwd1_kernel(
    P_ptr,         # [B, T, H, 8, 8]
    Lam_ptr,       # [B, T, H, 8, A]
    Omega_ptr,     # [B, T, H, 8, A, K]
    KHat_ptr,      # [B, T, H, K, A, 2]
    DvErr_ptr,     # [B, T, H, K, A, M_A]
    Reset_ptr,     # [B, T]
    AChunk_ptr,    # [N_BHA, N_CHUNKS, 8, 8]
    BCChunk_ptr,   # [N_BHA, N_CHUNKS, 8, 4]
    BEChunk_ptr,   # [N_BHA, N_CHUNKS, 8, M_PAD, 2]
    T,
    N_CHUNKS,
    H: tl.constexpr,
    A: tl.constexpr,
    M_A: tl.constexpr,
    M_PAD: tl.constexpr,
    K_PROPS: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid_bha = tl.program_id(0)
    c = tl.program_id(1)
    bh = pid_bha // A
    a = pid_bha % A
    b = bh // H
    h = bh % H

    i = tl.arange(0, 8)
    k_idx = tl.arange(0, 8)
    m = tl.arange(0, M_PAD)
    m_mask = m < M_A

    a_acc = tl.where(i[:, None] == k_idx[None, :], 1.0, 0.0).to(tl.float32)
    c00 = tl.zeros([8], dtype=tl.float32)
    c01 = tl.zeros([8], dtype=tl.float32)
    c10 = tl.zeros([8], dtype=tl.float32)
    c11 = tl.zeros([8], dtype=tl.float32)
    e0 = tl.zeros([8, M_PAD], dtype=tl.float32)
    e1 = tl.zeros([8, M_PAD], dtype=tl.float32)

    start = c * CHUNK
    stop = tl.minimum(start + CHUNK, T)
    for t in range(start, stop):
        bth = (b * T + t) * H + h
        rst_flag = tl.load(Reset_ptr + b * T + t) > 0.5
        lam_raw = tl.load(Lam_ptr + (bth * 8 + i) * A + a)
        P_t = tl.load(P_ptr + bth * 64 + i[:, None] * 8 + k_idx[None, :])

        a_in = tl.where(rst_flag, 0.0, a_acc)
        cin00 = tl.where(rst_flag, 0.0, c00)
        cin01 = tl.where(rst_flag, 0.0, c01)
        cin10 = tl.where(rst_flag, 0.0, c10)
        cin11 = tl.where(rst_flag, 0.0, c11)
        ein0 = tl.where(rst_flag, 0.0, e0)
        ein1 = tl.where(rst_flag, 0.0, e1)

        T_mat = lam_raw[:, None] * P_t
        a_acc = tl.sum(T_mat[:, :, None] * a_in[None, :, :], axis=1)

        cp00 = tl.sum(T_mat * cin00[None, :], axis=1)
        cp01 = tl.sum(T_mat * cin01[None, :], axis=1)
        cp10 = tl.sum(T_mat * cin10[None, :], axis=1)
        cp11 = tl.sum(T_mat * cin11[None, :], axis=1)
        ep0 = tl.sum(T_mat[:, :, None] * ein0[None, :, :], axis=1)
        ep1 = tl.sum(T_mat[:, :, None] * ein1[None, :, :], axis=1)

        dc00 = tl.zeros([8], dtype=tl.float32)
        dc01 = tl.zeros([8], dtype=tl.float32)
        dc10 = tl.zeros([8], dtype=tl.float32)
        dc11 = tl.zeros([8], dtype=tl.float32)
        de0 = tl.zeros([8, M_PAD], dtype=tl.float32)
        de1 = tl.zeros([8, M_PAD], dtype=tl.float32)
        for p in tl.static_range(K_PROPS):
            om = tl.load(Omega_ptr + ((bth * 8 + i) * A + a) * K_PROPS + p)
            ka_off = (bth * K_PROPS + p) * A + a
            k0 = tl.load(KHat_ptr + ka_off * 2 + 0)
            k1 = tl.load(KHat_ptr + ka_off * 2 + 1)
            dv = tl.load(DvErr_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)
            dc00 += om * (k0 * k0)
            dc01 += om * (k0 * k1)
            dc10 += om * (k1 * k0)
            dc11 += om * (k1 * k1)
            de0 += (om * k0)[:, None] * dv[None, :]
            de1 += (om * k1)[:, None] * dv[None, :]

        w_ok_c = ((dc00 * 0.0) == 0.0) & ((dc01 * 0.0) == 0.0) & ((dc10 * 0.0) == 0.0) & ((dc11 * 0.0) == 0.0)
        w_ok_e = (tl.sum(tl.where(((de0 * 0.0) == 0.0) & ((de1 * 0.0) == 0.0), 0, 1), axis=1) == 0)
        w_ok = w_ok_c & w_ok_e

        c00 = cp00 + tl.where(w_ok, dc00, 0.0)
        c01 = cp01 + tl.where(w_ok, dc01, 0.0)
        c10 = cp10 + tl.where(w_ok, dc10, 0.0)
        c11 = cp11 + tl.where(w_ok, dc11, 0.0)
        e0 = ep0 + tl.where(w_ok[:, None], de0, 0.0)
        e1 = ep1 + tl.where(w_ok[:, None], de1, 0.0)

    idx_c = pid_bha * N_CHUNKS + c
    tl.store(AChunk_ptr + idx_c * 64 + i[:, None] * 8 + k_idx[None, :], a_acc)
    bc_off = idx_c * 32 + i * 4
    tl.store(BCChunk_ptr + bc_off + 0, c00)
    tl.store(BCChunk_ptr + bc_off + 1, c01)
    tl.store(BCChunk_ptr + bc_off + 2, c10)
    tl.store(BCChunk_ptr + bc_off + 3, c11)
    be_off = idx_c * (8 * M_PAD * 2) + i[:, None] * (M_PAD * 2) + m[None, :] * 2
    tl.store(BEChunk_ptr + be_off + 0, e0, mask=m_mask[None, :])
    tl.store(BEChunk_ptr + be_off + 1, e1, mask=m_mask[None, :])


@triton.jit
def _cel_ms_par_fwd2_kernel(
    C_init_ptr,    # [B, H, 8, A, 4]
    E_init_ptr,    # [B, H, 8, A, M_A, 2]
    AChunk_ptr,    # [N_BHA, N_CHUNKS, 8, 8]
    BCChunk_ptr,   # [N_BHA, N_CHUNKS, 8, 4]
    BEChunk_ptr,   # [N_BHA, N_CHUNKS, 8, M_PAD, 2]
    ZCInit_ptr,    # [N_BHA, N_CHUNKS, 8, 4]
    ZEInit_ptr,    # [N_BHA, N_CHUNKS, 8, M_PAD, 2]
    CLast_ptr,     # [B, H, 8, A, 4]
    ELast_ptr,     # [B, H, 8, A, M_A, 2]
    N_CHUNKS,
    A: tl.constexpr,
    M_A: tl.constexpr,
    M_PAD: tl.constexpr,
):
    pid_bha = tl.program_id(0)
    bh = pid_bha // A
    a = pid_bha % A
    i = tl.arange(0, 8)
    k_idx = tl.arange(0, 8)
    m = tl.arange(0, M_PAD)
    m_mask = m < M_A

    c_base = ((bh * 8 + i) * A + a) * 4
    c00 = tl.load(C_init_ptr + c_base + 0)
    c01 = tl.load(C_init_ptr + c_base + 1)
    c10 = tl.load(C_init_ptr + c_base + 2)
    c11 = tl.load(C_init_ptr + c_base + 3)

    e_base = (((bh * 8 + i[:, None]) * A + a) * M_A + m[None, :]) * 2
    e0 = tl.load(E_init_ptr + e_base + 0, mask=m_mask[None, :], other=0.0)
    e1 = tl.load(E_init_ptr + e_base + 1, mask=m_mask[None, :], other=0.0)

    for c in range(N_CHUNKS):
        idx_c = pid_bha * N_CHUNKS + c
        zc_off = idx_c * 32 + i * 4
        tl.store(ZCInit_ptr + zc_off + 0, c00)
        tl.store(ZCInit_ptr + zc_off + 1, c01)
        tl.store(ZCInit_ptr + zc_off + 2, c10)
        tl.store(ZCInit_ptr + zc_off + 3, c11)
        ze_off = idx_c * (8 * M_PAD * 2) + i[:, None] * (M_PAD * 2) + m[None, :] * 2
        tl.store(ZEInit_ptr + ze_off + 0, e0, mask=m_mask[None, :])
        tl.store(ZEInit_ptr + ze_off + 1, e1, mask=m_mask[None, :])

        Ac = tl.load(AChunk_ptr + idx_c * 64 + i[:, None] * 8 + k_idx[None, :])
        bc00 = tl.load(BCChunk_ptr + zc_off + 0)
        bc01 = tl.load(BCChunk_ptr + zc_off + 1)
        bc10 = tl.load(BCChunk_ptr + zc_off + 2)
        bc11 = tl.load(BCChunk_ptr + zc_off + 3)
        be0 = tl.load(BEChunk_ptr + ze_off + 0, mask=m_mask[None, :], other=0.0)
        be1 = tl.load(BEChunk_ptr + ze_off + 1, mask=m_mask[None, :], other=0.0)

        c00 = tl.sum(Ac * c00[None, :], axis=1) + bc00
        c01 = tl.sum(Ac * c01[None, :], axis=1) + bc01
        c10 = tl.sum(Ac * c10[None, :], axis=1) + bc10
        c11 = tl.sum(Ac * c11[None, :], axis=1) + bc11
        e0 = tl.sum(Ac[:, :, None] * e0[None, :, :], axis=1) + be0
        e1 = tl.sum(Ac[:, :, None] * e1[None, :, :], axis=1) + be1

    tl.store(CLast_ptr + c_base + 0, c00)
    tl.store(CLast_ptr + c_base + 1, c01)
    tl.store(CLast_ptr + c_base + 2, c10)
    tl.store(CLast_ptr + c_base + 3, c11)
    tl.store(ELast_ptr + e_base + 0, e0, mask=m_mask[None, :])
    tl.store(ELast_ptr + e_base + 1, e1, mask=m_mask[None, :])


@triton.jit
def _cel_ms_par_fwd3_kernel(
    ZCInit_ptr,    # [N_BHA, N_CHUNKS, 8, 4]
    ZEInit_ptr,    # [N_BHA, N_CHUNKS, 8, M_PAD, 2]
    P_ptr,         # [B, T, H, 8, 8]
    Lam_ptr,       # [B, T, H, 8, A]
    Omega_ptr,     # [B, T, H, 8, A, K]
    KHat_ptr,      # [B, T, H, K, A, 2]
    DvErr_ptr,     # [B, T, H, K, A, M_A]
    QHat_ptr,      # [B, T, H, K, A, 2]
    RRead_ptr,     # [B, T, H, K, 8]
    Reset_ptr,     # [B, T]
    YRes_ptr,      # [B, T, H, K, A, M_A]
    UBar_ptr,      # [B, T, H, K, A]
    T,
    N_CHUNKS,
    H: tl.constexpr,
    A: tl.constexpr,
    M_A: tl.constexpr,
    M_PAD: tl.constexpr,
    K_PROPS: tl.constexpr,
    TAU: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid_bha = tl.program_id(0)
    c = tl.program_id(1)
    bh = pid_bha // A
    a = pid_bha % A
    b = bh // H
    h = bh % H

    i = tl.arange(0, 8)
    k_idx = tl.arange(0, 8)
    m = tl.arange(0, M_PAD)
    m_mask = m < M_A

    idx_c = pid_bha * N_CHUNKS + c
    zc_off = idx_c * 32 + i * 4
    c00 = tl.load(ZCInit_ptr + zc_off + 0)
    c01 = tl.load(ZCInit_ptr + zc_off + 1)
    c10 = tl.load(ZCInit_ptr + zc_off + 2)
    c11 = tl.load(ZCInit_ptr + zc_off + 3)
    ze_off = idx_c * (8 * M_PAD * 2) + i[:, None] * (M_PAD * 2) + m[None, :] * 2
    e0 = tl.load(ZEInit_ptr + ze_off + 0, mask=m_mask[None, :], other=0.0)
    e1 = tl.load(ZEInit_ptr + ze_off + 1, mask=m_mask[None, :], other=0.0)

    start = c * CHUNK
    stop = tl.minimum(start + CHUNK, T)
    for t in range(start, stop):
        bth = (b * T + t) * H + h
        rst_flag = tl.load(Reset_ptr + b * T + t) > 0.5
        lam_raw = tl.load(Lam_ptr + (bth * 8 + i) * A + a)
        P_t = tl.load(P_ptr + bth * 64 + i[:, None] * 8 + k_idx[None, :])

        cin00 = tl.where(rst_flag, 0.0, c00)
        cin01 = tl.where(rst_flag, 0.0, c01)
        cin10 = tl.where(rst_flag, 0.0, c10)
        cin11 = tl.where(rst_flag, 0.0, c11)
        ein0 = tl.where(rst_flag, 0.0, e0)
        ein1 = tl.where(rst_flag, 0.0, e1)

        T_mat = lam_raw[:, None] * P_t
        cp00 = tl.sum(T_mat * cin00[None, :], axis=1)
        cp01 = tl.sum(T_mat * cin01[None, :], axis=1)
        cp10 = tl.sum(T_mat * cin10[None, :], axis=1)
        cp11 = tl.sum(T_mat * cin11[None, :], axis=1)
        ep0 = tl.sum(T_mat[:, :, None] * ein0[None, :, :], axis=1)
        ep1 = tl.sum(T_mat[:, :, None] * ein1[None, :, :], axis=1)

        m00 = cp00 + TAU
        m01 = cp01
        m10 = cp10
        m11 = cp11 + TAU
        det = m00 * m11 - m01 * m10

        for p in tl.static_range(K_PROPS):
            ka_off = (bth * K_PROPS + p) * A + a
            q0 = tl.load(QHat_ptr + ka_off * 2 + 0)
            q1 = tl.load(QHat_ptr + ka_off * 2 + 1)
            q_fin = ((q0 * 0.0) == 0.0) & ((q1 * 0.0) == 0.0)
            q_sq = q0 * q0 + q1 * q1

            a0 = (m11 * q0 - m01 * q1) / det
            a1 = (-m10 * q0 + m00 * q1) / det
            a_fin = ((a0 * 0.0) == 0.0) & ((a1 * 0.0) == 0.0)

            y_slot = ep0 * a0[:, None] + ep1 * a1[:, None]
            e_fin = tl.sum(tl.where((y_slot * 0.0) == 0.0, 0, 1), axis=1) == 0
            solve_ok = q_fin & a_fin & e_fin

            y_slot = tl.where(solve_ok[:, None], y_slot, 0.0)
            u_slot = tl.where(q_fin, tl.where(solve_ok, TAU * (q0 * a0 + q1 * a1), q_sq), 0.0)

            r_i = tl.load(RRead_ptr + (bth * K_PROPS + p) * 8 + i)
            y_res = tl.sum(r_i[:, None] * y_slot, axis=0)
            u_bar = tl.sum(r_i * u_slot, axis=0)
            tl.store(YRes_ptr + ka_off * M_A + m, y_res, mask=m_mask)
            tl.store(UBar_ptr + ka_off, u_bar)

        dc00 = tl.zeros([8], dtype=tl.float32)
        dc01 = tl.zeros([8], dtype=tl.float32)
        dc10 = tl.zeros([8], dtype=tl.float32)
        dc11 = tl.zeros([8], dtype=tl.float32)
        de0 = tl.zeros([8, M_PAD], dtype=tl.float32)
        de1 = tl.zeros([8, M_PAD], dtype=tl.float32)
        for p in tl.static_range(K_PROPS):
            om = tl.load(Omega_ptr + ((bth * 8 + i) * A + a) * K_PROPS + p)
            ka_off = (bth * K_PROPS + p) * A + a
            k0 = tl.load(KHat_ptr + ka_off * 2 + 0)
            k1 = tl.load(KHat_ptr + ka_off * 2 + 1)
            dv = tl.load(DvErr_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)
            dc00 += om * (k0 * k0)
            dc01 += om * (k0 * k1)
            dc10 += om * (k1 * k0)
            dc11 += om * (k1 * k1)
            de0 += (om * k0)[:, None] * dv[None, :]
            de1 += (om * k1)[:, None] * dv[None, :]

        w_ok_c = ((dc00 * 0.0) == 0.0) & ((dc01 * 0.0) == 0.0) & ((dc10 * 0.0) == 0.0) & ((dc11 * 0.0) == 0.0)
        w_ok_e = (tl.sum(tl.where(((de0 * 0.0) == 0.0) & ((de1 * 0.0) == 0.0), 0, 1), axis=1) == 0)
        w_ok = w_ok_c & w_ok_e
        c00 = cp00 + tl.where(w_ok, dc00, 0.0)
        c01 = cp01 + tl.where(w_ok, dc01, 0.0)
        c10 = cp10 + tl.where(w_ok, dc10, 0.0)
        c11 = cp11 + tl.where(w_ok, dc11, 0.0)
        e0 = ep0 + tl.where(w_ok[:, None], de0, 0.0)
        e1 = ep1 + tl.where(w_ok[:, None], de1, 0.0)


@triton.jit
def _cel_ms_par_bwd1_kernel(
    ZCInit_ptr,       # [N_BHA, N_CHUNKS, 8, 4]
    ZEInit_ptr,       # [N_BHA, N_CHUNKS, 8, M_PAD, 2]
    P_ptr,            # [B, T, H, 8, 8]
    Lam_ptr,          # [B, T, H, 8, A]
    Omega_ptr,        # [B, T, H, 8, A, K]
    KHat_ptr,         # [B, T, H, K, A, 2]
    DvErr_ptr,        # [B, T, H, K, A, M_A]
    QHat_ptr,         # [B, T, H, K, A, 2]
    RRead_ptr,        # [B, T, H, K, 8]
    Reset_ptr,        # [B, T]
    GradYRes_ptr,     # [B, T, H, K, A, M_A]
    GradUBar_ptr,     # [B, T, H, K, A]
    GradQHat_ptr,     # [B, T, H, K, A, 2]
    GradR_ptr,        # [B, T, H, A, K, 8]
    ZInC_tmp_ptr,     # [N_BHA, T, 8, 4]
    ZInE_tmp_ptr,     # [N_BHA, T, 8, M_PAD, 2]
    GCpReadC_ptr,     # [N_BHA, T, 8, 4]
    GCpReadE_ptr,     # [N_BHA, T, 8, M_PAD, 2]
    RCChunk_ptr,      # [N_BHA, N_CHUNKS, 8, 4]
    REChunk_ptr,      # [N_BHA, N_CHUNKS, 8, M_PAD, 2]
    T,
    N_CHUNKS,
    H: tl.constexpr,
    A: tl.constexpr,
    M_A: tl.constexpr,
    M_PAD: tl.constexpr,
    K_PROPS: tl.constexpr,
    TAU: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid_bha = tl.program_id(0)
    c = tl.program_id(1)
    bh = pid_bha // A
    a = pid_bha % A
    b = bh // H
    h = bh % H

    i = tl.arange(0, 8)
    k_idx = tl.arange(0, 8)
    m = tl.arange(0, M_PAD)
    m_mask = m < M_A

    idx_c = pid_bha * N_CHUNKS + c
    zc_off = idx_c * 32 + i * 4
    c00 = tl.load(ZCInit_ptr + zc_off + 0)
    c01 = tl.load(ZCInit_ptr + zc_off + 1)
    c10 = tl.load(ZCInit_ptr + zc_off + 2)
    c11 = tl.load(ZCInit_ptr + zc_off + 3)
    ze_off = idx_c * (8 * M_PAD * 2) + i[:, None] * (M_PAD * 2) + m[None, :] * 2
    e0 = tl.load(ZEInit_ptr + ze_off + 0, mask=m_mask[None, :], other=0.0)
    e1 = tl.load(ZEInit_ptr + ze_off + 1, mask=m_mask[None, :], other=0.0)

    M_acc = tl.where(i[:, None] == k_idx[None, :], 1.0, 0.0).to(tl.float32)
    rc00 = tl.zeros([8], dtype=tl.float32)
    rc01 = tl.zeros([8], dtype=tl.float32)
    rc10 = tl.zeros([8], dtype=tl.float32)
    rc11 = tl.zeros([8], dtype=tl.float32)
    re0 = tl.zeros([8, M_PAD], dtype=tl.float32)
    re1 = tl.zeros([8, M_PAD], dtype=tl.float32)

    start = c * CHUNK
    stop = tl.minimum(start + CHUNK, T)
    for t in range(start, stop):
        bth = (b * T + t) * H + h
        rst_flag = tl.load(Reset_ptr + b * T + t) > 0.5
        lam_raw = tl.load(Lam_ptr + (bth * 8 + i) * A + a)
        P_t = tl.load(P_ptr + bth * 64 + i[:, None] * 8 + k_idx[None, :])

        M_in = tl.where(rst_flag, 0.0, M_acc)
        cin00 = tl.where(rst_flag, 0.0, c00)
        cin01 = tl.where(rst_flag, 0.0, c01)
        cin10 = tl.where(rst_flag, 0.0, c10)
        cin11 = tl.where(rst_flag, 0.0, c11)
        ein0 = tl.where(rst_flag, 0.0, e0)
        ein1 = tl.where(rst_flag, 0.0, e1)

        tc_off = (pid_bha * T + t) * 32 + i * 4
        tl.store(ZInC_tmp_ptr + tc_off + 0, cin00)
        tl.store(ZInC_tmp_ptr + tc_off + 1, cin01)
        tl.store(ZInC_tmp_ptr + tc_off + 2, cin10)
        tl.store(ZInC_tmp_ptr + tc_off + 3, cin11)
        te_off = (pid_bha * T + t) * (8 * M_PAD * 2) + i[:, None] * (M_PAD * 2) + m[None, :] * 2
        tl.store(ZInE_tmp_ptr + te_off + 0, ein0, mask=m_mask[None, :])
        tl.store(ZInE_tmp_ptr + te_off + 1, ein1, mask=m_mask[None, :])

        T_mat = lam_raw[:, None] * P_t
        M_cp = tl.sum(T_mat[:, :, None] * M_in[None, :, :], axis=1)
        cp00 = tl.sum(T_mat * cin00[None, :], axis=1)
        cp01 = tl.sum(T_mat * cin01[None, :], axis=1)
        cp10 = tl.sum(T_mat * cin10[None, :], axis=1)
        cp11 = tl.sum(T_mat * cin11[None, :], axis=1)
        ep0 = tl.sum(T_mat[:, :, None] * ein0[None, :, :], axis=1)
        ep1 = tl.sum(T_mat[:, :, None] * ein1[None, :, :], axis=1)

        gcp00 = tl.zeros([8], dtype=tl.float32)
        gcp01 = tl.zeros([8], dtype=tl.float32)
        gcp10 = tl.zeros([8], dtype=tl.float32)
        gcp11 = tl.zeros([8], dtype=tl.float32)
        gep0 = tl.zeros([8, M_PAD], dtype=tl.float32)
        gep1 = tl.zeros([8, M_PAD], dtype=tl.float32)

        m00 = cp00 + TAU
        m01 = cp01
        m10 = cp10
        m11 = cp11 + TAU
        det = m00 * m11 - m01 * m10

        for p in tl.static_range(K_PROPS):
            ka_off = (bth * K_PROPS + p) * A + a
            q0 = tl.load(QHat_ptr + ka_off * 2 + 0)
            q1 = tl.load(QHat_ptr + ka_off * 2 + 1)
            q_fin = ((q0 * 0.0) == 0.0) & ((q1 * 0.0) == 0.0)
            a0 = (m11 * q0 - m01 * q1) / det
            a1 = (-m10 * q0 + m00 * q1) / det
            a_fin = ((a0 * 0.0) == 0.0) & ((a1 * 0.0) == 0.0)

            y_slot = ep0 * a0[:, None] + ep1 * a1[:, None]
            e_fin = tl.sum(tl.where((y_slot * 0.0) == 0.0, 0, 1), axis=1) == 0
            solve_ok = q_fin & a_fin & e_fin
            y_slot = tl.where(solve_ok[:, None], y_slot, 0.0)
            u_slot = tl.where(q_fin, tl.where(solve_ok, TAU * (q0 * a0 + q1 * a1), q0 * q0 + q1 * q1), 0.0)

            r_i = tl.load(RRead_ptr + (bth * K_PROPS + p) * 8 + i)
            gy = tl.load(GradYRes_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)
            gu = tl.load(GradUBar_ptr + ka_off)

            gr = tl.sum(gy[None, :] * y_slot, axis=1) + gu * u_slot
            tl.store(GradR_ptr + ((bth * A + a) * K_PROPS + p) * 8 + i, gr)

            r_ok = tl.where(solve_ok, r_i, 0.0)
            gep0 += (r_ok * a0)[:, None] * gy[None, :]
            gep1 += (r_ok * a1)[:, None] * gy[None, :]
            gy_dot_e0 = tl.sum(ep0 * gy[None, :], axis=1)
            gy_dot_e1 = tl.sum(ep1 * gy[None, :], axis=1)
            ga0 = r_ok * (gy_dot_e0 + gu * TAU * q0)
            ga1 = r_ok * (gy_dot_e1 + gu * TAU * q1)
            beta0 = tl.where(solve_ok, (m11 * ga0 - m10 * ga1) / det, 0.0)
            beta1 = tl.where(solve_ok, (-m01 * ga0 + m00 * ga1) / det, 0.0)

            gcp00 -= beta0 * a0
            gcp01 -= beta0 * a1
            gcp10 -= beta1 * a0
            gcp11 -= beta1 * a1

            gq0_d = tl.where(q_fin, tl.where(solve_ok, beta0 + r_i * gu * TAU * a0, 2.0 * r_i * gu * q0), 0.0)
            gq1_d = tl.where(q_fin, tl.where(solve_ok, beta1 + r_i * gu * TAU * a1, 2.0 * r_i * gu * q1), 0.0)
            tl.store(GradQHat_ptr + ka_off * 2 + 0, tl.sum(gq0_d, axis=0))
            tl.store(GradQHat_ptr + ka_off * 2 + 1, tl.sum(gq1_d, axis=0))

        tl.store(GCpReadC_ptr + tc_off + 0, gcp00)
        tl.store(GCpReadC_ptr + tc_off + 1, gcp01)
        tl.store(GCpReadC_ptr + tc_off + 2, gcp10)
        tl.store(GCpReadC_ptr + tc_off + 3, gcp11)
        tl.store(GCpReadE_ptr + te_off + 0, gep0, mask=m_mask[None, :])
        tl.store(GCpReadE_ptr + te_off + 1, gep1, mask=m_mask[None, :])

        # Inject readout adjoint into chunk boundary R_chunk via M_cp^T
        rc00 += tl.sum(M_cp * gcp00[:, None], axis=0)
        rc01 += tl.sum(M_cp * gcp01[:, None], axis=0)
        rc10 += tl.sum(M_cp * gcp10[:, None], axis=0)
        rc11 += tl.sum(M_cp * gcp11[:, None], axis=0)
        re0 += tl.sum(M_cp[:, :, None] * gep0[:, None, :], axis=0)
        re1 += tl.sum(M_cp[:, :, None] * gep1[:, None, :], axis=0)

        M_acc = M_cp
        dc00 = tl.zeros([8], dtype=tl.float32)
        dc01 = tl.zeros([8], dtype=tl.float32)
        dc10 = tl.zeros([8], dtype=tl.float32)
        dc11 = tl.zeros([8], dtype=tl.float32)
        de0 = tl.zeros([8, M_PAD], dtype=tl.float32)
        de1 = tl.zeros([8, M_PAD], dtype=tl.float32)
        for p in tl.static_range(K_PROPS):
            om = tl.load(Omega_ptr + ((bth * 8 + i) * A + a) * K_PROPS + p)
            ka_off = (bth * K_PROPS + p) * A + a
            k0 = tl.load(KHat_ptr + ka_off * 2 + 0)
            k1 = tl.load(KHat_ptr + ka_off * 2 + 1)
            dv = tl.load(DvErr_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)
            dc00 += om * (k0 * k0)
            dc01 += om * (k0 * k1)
            dc10 += om * (k1 * k0)
            dc11 += om * (k1 * k1)
            de0 += (om * k0)[:, None] * dv[None, :]
            de1 += (om * k1)[:, None] * dv[None, :]

        w_ok_c = ((dc00 * 0.0) == 0.0) & ((dc01 * 0.0) == 0.0) & ((dc10 * 0.0) == 0.0) & ((dc11 * 0.0) == 0.0)
        w_ok_e = (tl.sum(tl.where(((de0 * 0.0) == 0.0) & ((de1 * 0.0) == 0.0), 0, 1), axis=1) == 0)
        w_ok = w_ok_c & w_ok_e
        c00 = cp00 + tl.where(w_ok, dc00, 0.0)
        c01 = cp01 + tl.where(w_ok, dc01, 0.0)
        c10 = cp10 + tl.where(w_ok, dc10, 0.0)
        c11 = cp11 + tl.where(w_ok, dc11, 0.0)
        e0 = ep0 + tl.where(w_ok[:, None], de0, 0.0)
        e1 = ep1 + tl.where(w_ok[:, None], de1, 0.0)

    tl.store(RCChunk_ptr + zc_off + 0, rc00)
    tl.store(RCChunk_ptr + zc_off + 1, rc01)
    tl.store(RCChunk_ptr + zc_off + 2, rc10)
    tl.store(RCChunk_ptr + zc_off + 3, rc11)
    tl.store(REChunk_ptr + ze_off + 0, re0, mask=m_mask[None, :])
    tl.store(REChunk_ptr + ze_off + 1, re1, mask=m_mask[None, :])


@triton.jit
def _cel_ms_par_bwd2_kernel(
    GradCLast_ptr,  # [B, H, 8, A, 4]
    GradELast_ptr,  # [B, H, 8, A, M_A, 2]
    AChunk_ptr,     # [N_BHA, N_CHUNKS, 8, 8]
    RCChunk_ptr,    # [N_BHA, N_CHUNKS, 8, 4]
    REChunk_ptr,    # [N_BHA, N_CHUNKS, 8, M_PAD, 2]
    GCEnd_ptr,      # [N_BHA, N_CHUNKS, 8, 4]
    GEEnd_ptr,      # [N_BHA, N_CHUNKS, 8, M_PAD, 2]
    GradCInit_ptr,  # [B, H, 8, A, 4]
    GradEInit_ptr,  # [B, H, 8, A, M_A, 2]
    N_CHUNKS,
    A: tl.constexpr,
    M_A: tl.constexpr,
    M_PAD: tl.constexpr,
):
    pid_bha = tl.program_id(0)
    bh = pid_bha // A
    a = pid_bha % A
    i = tl.arange(0, 8)
    k_idx = tl.arange(0, 8)
    m = tl.arange(0, M_PAD)
    m_mask = m < M_A

    c_base = ((bh * 8 + i) * A + a) * 4
    gc00 = tl.load(GradCLast_ptr + c_base + 0)
    gc01 = tl.load(GradCLast_ptr + c_base + 1)
    gc10 = tl.load(GradCLast_ptr + c_base + 2)
    gc11 = tl.load(GradCLast_ptr + c_base + 3)
    e_base = (((bh * 8 + i[:, None]) * A + a) * M_A + m[None, :]) * 2
    ge0 = tl.load(GradELast_ptr + e_base + 0, mask=m_mask[None, :], other=0.0)
    ge1 = tl.load(GradELast_ptr + e_base + 1, mask=m_mask[None, :], other=0.0)

    for rev_c in range(N_CHUNKS):
        c = N_CHUNKS - 1 - rev_c
        idx_c = pid_bha * N_CHUNKS + c
        zc_off = idx_c * 32 + i * 4
        tl.store(GCEnd_ptr + zc_off + 0, gc00)
        tl.store(GCEnd_ptr + zc_off + 1, gc01)
        tl.store(GCEnd_ptr + zc_off + 2, gc10)
        tl.store(GCEnd_ptr + zc_off + 3, gc11)
        ze_off = idx_c * (8 * M_PAD * 2) + i[:, None] * (M_PAD * 2) + m[None, :] * 2
        tl.store(GEEnd_ptr + ze_off + 0, ge0, mask=m_mask[None, :])
        tl.store(GEEnd_ptr + ze_off + 1, ge1, mask=m_mask[None, :])

        Ac = tl.load(AChunk_ptr + idx_c * 64 + i[:, None] * 8 + k_idx[None, :])
        rc00 = tl.load(RCChunk_ptr + zc_off + 0)
        rc01 = tl.load(RCChunk_ptr + zc_off + 1)
        rc10 = tl.load(RCChunk_ptr + zc_off + 2)
        rc11 = tl.load(RCChunk_ptr + zc_off + 3)
        re0 = tl.load(REChunk_ptr + ze_off + 0, mask=m_mask[None, :], other=0.0)
        re1 = tl.load(REChunk_ptr + ze_off + 1, mask=m_mask[None, :], other=0.0)

        gc00 = tl.sum(Ac * gc00[:, None], axis=0) + rc00
        gc01 = tl.sum(Ac * gc01[:, None], axis=0) + rc01
        gc10 = tl.sum(Ac * gc10[:, None], axis=0) + rc10
        gc11 = tl.sum(Ac * gc11[:, None], axis=0) + rc11
        ge0 = tl.sum(Ac[:, :, None] * ge0[:, None, :], axis=0) + re0
        ge1 = tl.sum(Ac[:, :, None] * ge1[:, None, :], axis=0) + re1

    tl.store(GradCInit_ptr + c_base + 0, gc00)
    tl.store(GradCInit_ptr + c_base + 1, gc01)
    tl.store(GradCInit_ptr + c_base + 2, gc10)
    tl.store(GradCInit_ptr + c_base + 3, gc11)
    tl.store(GradEInit_ptr + e_base + 0, ge0, mask=m_mask[None, :])
    tl.store(GradEInit_ptr + e_base + 1, ge1, mask=m_mask[None, :])


@triton.jit
def _cel_ms_par_bwd3_kernel(
    P_ptr,            # [B, T, H, 8, 8]
    Lam_ptr,          # [B, T, H, 8, A]
    Omega_ptr,        # [B, T, H, 8, A, K]
    KHat_ptr,         # [B, T, H, K, A, 2]
    DvErr_ptr,        # [B, T, H, K, A, M_A]
    Reset_ptr,        # [B, T]
    ZInC_tmp_ptr,     # [N_BHA, T, 8, 4]
    ZInE_tmp_ptr,     # [N_BHA, T, 8, M_PAD, 2]
    GCpReadC_ptr,     # [N_BHA, T, 8, 4]
    GCpReadE_ptr,     # [N_BHA, T, 8, M_PAD, 2]
    GCEnd_ptr,        # [N_BHA, N_CHUNKS, 8, 4]
    GEEnd_ptr,        # [N_BHA, N_CHUNKS, 8, M_PAD, 2]
    GradPPerA_ptr,    # [B, T, H, A, 8, 8]
    GradLam_ptr,      # [B, T, H, 8, A]
    GradOmega_ptr,    # [B, T, H, 8, A, K]
    GradKHat_ptr,     # [B, T, H, K, A, 2]
    GradDvErr_ptr,    # [B, T, H, K, A, M_A]
    T,
    N_CHUNKS,
    H: tl.constexpr,
    A: tl.constexpr,
    M_A: tl.constexpr,
    M_PAD: tl.constexpr,
    K_PROPS: tl.constexpr,
    CHUNK: tl.constexpr,
    NEED_P_GRAD: tl.constexpr,
):
    pid_bha = tl.program_id(0)
    c = tl.program_id(1)
    bh = pid_bha // A
    a = pid_bha % A
    b = bh // H
    h = bh % H

    i = tl.arange(0, 8)
    k_idx = tl.arange(0, 8)
    m = tl.arange(0, M_PAD)
    m_mask = m < M_A

    idx_c = pid_bha * N_CHUNKS + c
    zc_off = idx_c * 32 + i * 4
    gc00 = tl.load(GCEnd_ptr + zc_off + 0)
    gc01 = tl.load(GCEnd_ptr + zc_off + 1)
    gc10 = tl.load(GCEnd_ptr + zc_off + 2)
    gc11 = tl.load(GCEnd_ptr + zc_off + 3)
    ze_off = idx_c * (8 * M_PAD * 2) + i[:, None] * (M_PAD * 2) + m[None, :] * 2
    ge0 = tl.load(GEEnd_ptr + ze_off + 0, mask=m_mask[None, :], other=0.0)
    ge1 = tl.load(GEEnd_ptr + ze_off + 1, mask=m_mask[None, :], other=0.0)

    start = c * CHUNK
    stop = tl.minimum(start + CHUNK, T)
    for step_rev in range(stop - start):
        t = stop - 1 - step_rev
        bth = (b * T + t) * H + h
        rst_flag = tl.load(Reset_ptr + b * T + t) > 0.5
        lam_raw = tl.load(Lam_ptr + (bth * 8 + i) * A + a)
        P_t = tl.load(P_ptr + bth * 64 + i[:, None] * 8 + k_idx[None, :])

        dc00 = tl.zeros([8], dtype=tl.float32)
        dc01 = tl.zeros([8], dtype=tl.float32)
        dc10 = tl.zeros([8], dtype=tl.float32)
        dc11 = tl.zeros([8], dtype=tl.float32)
        de0 = tl.zeros([8, M_PAD], dtype=tl.float32)
        de1 = tl.zeros([8, M_PAD], dtype=tl.float32)
        for p in tl.static_range(K_PROPS):
            om = tl.load(Omega_ptr + ((bth * 8 + i) * A + a) * K_PROPS + p)
            ka_off = (bth * K_PROPS + p) * A + a
            k0 = tl.load(KHat_ptr + ka_off * 2 + 0)
            k1 = tl.load(KHat_ptr + ka_off * 2 + 1)
            dv = tl.load(DvErr_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)
            dc00 += om * (k0 * k0)
            dc01 += om * (k0 * k1)
            dc10 += om * (k1 * k0)
            dc11 += om * (k1 * k1)
            de0 += (om * k0)[:, None] * dv[None, :]
            de1 += (om * k1)[:, None] * dv[None, :]

        w_ok_c = ((dc00 * 0.0) == 0.0) & ((dc01 * 0.0) == 0.0) & ((dc10 * 0.0) == 0.0) & ((dc11 * 0.0) == 0.0)
        w_ok_e = (tl.sum(tl.where(((de0 * 0.0) == 0.0) & ((de1 * 0.0) == 0.0), 0, 1), axis=1) == 0)
        w_ok = w_ok_c & w_ok_e

        for p in tl.static_range(K_PROPS):
            om_ptr_off = ((bth * 8 + i) * A + a) * K_PROPS + p
            om = tl.load(Omega_ptr + om_ptr_off)
            ka_off = (bth * K_PROPS + p) * A + a
            k0 = tl.load(KHat_ptr + ka_off * 2 + 0)
            k1 = tl.load(KHat_ptr + ka_off * 2 + 1)
            dv = tl.load(DvErr_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)

            gom = (
                (k0 * k0) * gc00 + (k0 * k1) * gc01 + (k1 * k0) * gc10 + (k1 * k1) * gc11
                + tl.sum((k0 * ge0 + k1 * ge1) * dv[None, :], axis=1)
            )
            tl.store(GradOmega_ptr + om_ptr_off, tl.where(w_ok, gom, 0.0))

            om_ok = tl.where(w_ok, om, 0.0)
            ge0_dot_dv = tl.sum(ge0 * dv[None, :], axis=1)
            ge1_dot_dv = tl.sum(ge1 * dv[None, :], axis=1)
            gk0 = tl.sum(om_ok * (2.0 * k0 * gc00 + k1 * (gc01 + gc10) + ge0_dot_dv), axis=0)
            gk1 = tl.sum(om_ok * (2.0 * k1 * gc11 + k0 * (gc01 + gc10) + ge1_dot_dv), axis=0)
            tl.store(GradKHat_ptr + ka_off * 2 + 0, gk0)
            tl.store(GradKHat_ptr + ka_off * 2 + 1, gk1)
            gdv = tl.sum((om_ok * k0)[:, None] * ge0 + (om_ok * k1)[:, None] * ge1, axis=0)
            tl.store(GradDvErr_ptr + ka_off * M_A + m, gdv, mask=m_mask)

        tc_off = (pid_bha * T + t) * 32 + i * 4
        te_off = (pid_bha * T + t) * (8 * M_PAD * 2) + i[:, None] * (M_PAD * 2) + m[None, :] * 2
        cin00 = tl.load(ZInC_tmp_ptr + tc_off + 0)
        cin01 = tl.load(ZInC_tmp_ptr + tc_off + 1)
        cin10 = tl.load(ZInC_tmp_ptr + tc_off + 2)
        cin11 = tl.load(ZInC_tmp_ptr + tc_off + 3)
        ein0 = tl.load(ZInE_tmp_ptr + te_off + 0, mask=m_mask[None, :], other=0.0)
        ein1 = tl.load(ZInE_tmp_ptr + te_off + 1, mask=m_mask[None, :], other=0.0)

        gcp00 = gc00 + tl.load(GCpReadC_ptr + tc_off + 0)
        gcp01 = gc01 + tl.load(GCpReadC_ptr + tc_off + 1)
        gcp10 = gc10 + tl.load(GCpReadC_ptr + tc_off + 2)
        gcp11 = gc11 + tl.load(GCpReadC_ptr + tc_off + 3)
        gep0 = ge0 + tl.load(GCpReadE_ptr + te_off + 0, mask=m_mask[None, :], other=0.0)
        gep1 = ge1 + tl.load(GCpReadE_ptr + te_off + 1, mask=m_mask[None, :], other=0.0)

        c_rot00 = tl.sum(P_t * cin00[None, :], axis=1)
        c_rot01 = tl.sum(P_t * cin01[None, :], axis=1)
        c_rot10 = tl.sum(P_t * cin10[None, :], axis=1)
        c_rot11 = tl.sum(P_t * cin11[None, :], axis=1)
        e_rot0 = tl.sum(P_t[:, :, None] * ein0[None, :, :], axis=1)
        e_rot1 = tl.sum(P_t[:, :, None] * ein1[None, :, :], axis=1)

        glam = (
            gcp00 * c_rot00 + gcp01 * c_rot01 + gcp10 * c_rot10 + gcp11 * c_rot11
            + tl.sum(gep0 * e_rot0 + gep1 * e_rot1, axis=1)
        )
        tl.store(GradLam_ptr + (bth * 8 + i) * A + a, glam)

        grot00 = lam_raw * gcp00
        grot01 = lam_raw * gcp01
        grot10 = lam_raw * gcp10
        grot11 = lam_raw * gcp11
        grot_e0 = lam_raw[:, None] * gep0
        grot_e1 = lam_raw[:, None] * gep1

        if NEED_P_GRAD:
            gp = (
                grot00[:, None] * cin00[None, :] + grot01[:, None] * cin01[None, :]
                + grot10[:, None] * cin10[None, :] + grot11[:, None] * cin11[None, :]
                + tl.sum(grot_e0[:, None, :] * ein0[None, :, :], axis=2)
                + tl.sum(grot_e1[:, None, :] * ein1[None, :, :], axis=2)
            )
            tl.store(GradPPerA_ptr + (bth * A + a) * 64 + i[:, None] * 8 + k_idx[None, :], gp)

        gc00 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot00[:, None], axis=0))
        gc01 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot01[:, None], axis=0))
        gc10 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot10[:, None], axis=0))
        gc11 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot11[:, None], axis=0))
        ge0 = tl.where(rst_flag, 0.0, tl.sum(P_t[:, :, None] * grot_e0[:, None, :], axis=0))
        ge1 = tl.where(rst_flag, 0.0, tl.sum(P_t[:, :, None] * grot_e1[:, None, :], axis=0))


class _TritonCELModeSParallelFn(torch.autograd.Function):
    """2-level chunkwise parallel scan for CEL Mode S (T >= 64, no anchor)."""

    @staticmethod
    def forward(
        ctx: Any,
        P_soft: torch.Tensor,
        lam: torch.Tensor,
        omega: torch.Tensor,
        k_hat: torch.Tensor,
        dv_err: torch.Tensor,
        q_hat: torch.Tensor,
        r_read: torch.Tensor,
        C_init: torch.Tensor,
        E_init: torch.Tensor,
        reset: torch.Tensor,
        tau: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, J, A, K = omega.shape
        m_a = E_init.shape[-2]
        M_PAD = 4 if m_a <= 4 else 8
        CHUNK = 32
        assert J == 8 and b_a_check(k_hat) and m_a <= M_PAD
        N_BHA = B * H * A
        n_chunks = (T + CHUNK - 1) // CHUNK
        dev = lam.device

        p_f = P_soft.contiguous()
        lam_f = lam.contiguous()
        om_f = omega.contiguous()
        k_f = k_hat.contiguous()
        dv_f = dv_err.contiguous()
        q_f = q_hat.contiguous()
        r_f = r_read.contiguous()
        ci_f = C_init.contiguous()
        ei_f = E_init.contiguous()
        rst_f = reset.to(torch.float32).contiguous()

        a_chunk = torch.empty((N_BHA, n_chunks, 8, 8), dtype=torch.float32, device=dev)
        bc_chunk = torch.empty((N_BHA, n_chunks, 8, 4), dtype=torch.float32, device=dev)
        be_chunk = torch.empty((N_BHA, n_chunks, 8, M_PAD, 2), dtype=torch.float32, device=dev)
        zc_init = torch.empty((N_BHA, n_chunks, 8, 4), dtype=torch.float32, device=dev)
        ze_init = torch.empty((N_BHA, n_chunks, 8, M_PAD, 2), dtype=torch.float32, device=dev)

        y_res = torch.empty((B, T, H, K, A, m_a), dtype=torch.float32, device=dev)
        u_bar = torch.empty((B, T, H, K, A), dtype=torch.float32, device=dev)
        C_last = torch.empty((B, H, 8, A, 2, 2), dtype=torch.float32, device=dev)
        E_last = torch.empty((B, H, 8, A, m_a, 2), dtype=torch.float32, device=dev)

        _cel_ms_par_fwd1_kernel[(N_BHA, n_chunks)](
            p_f, lam_f, om_f, k_f, dv_f, rst_f, a_chunk, bc_chunk, be_chunk,
            T, n_chunks, H=H, A=A, M_A=m_a, M_PAD=M_PAD, K_PROPS=K, CHUNK=CHUNK, num_warps=1,
        )
        _cel_ms_par_fwd2_kernel[(N_BHA,)](
            ci_f, ei_f, a_chunk, bc_chunk, be_chunk, zc_init, ze_init, C_last, E_last,
            n_chunks, A=A, M_A=m_a, M_PAD=M_PAD, num_warps=1,
        )
        _cel_ms_par_fwd3_kernel[(N_BHA, n_chunks)](
            zc_init, ze_init, p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f, y_res, u_bar,
            T, n_chunks, H=H, A=A, M_A=m_a, M_PAD=M_PAD, K_PROPS=K, TAU=float(tau), CHUNK=CHUNK, num_warps=1,
        )

        ctx.meta = (B, T, H, A, m_a, M_PAD, K, float(tau), CHUNK, n_chunks)
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f, a_chunk, zc_init, ze_init)
        else:
            ctx.save_for_backward()
        return y_res, u_bar, C_last, E_last

    @staticmethod
    def backward(
        ctx: Any,
        grad_y_res: torch.Tensor | None,
        grad_u_bar: torch.Tensor | None,
        grad_C_last: torch.Tensor | None,
        grad_E_last: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        B, T, H, A, m_a, M_PAD, K, tau, CHUNK, n_chunks = ctx.meta
        p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f, a_chunk, zc_init, ze_init = ctx.saved_tensors
        N_BHA = B * H * A
        dev = lam_f.device

        gy_f = torch.zeros((B, T, H, K, A, m_a), dtype=torch.float32, device=dev) if grad_y_res is None else grad_y_res.contiguous()
        gu_f = torch.zeros((B, T, H, K, A), dtype=torch.float32, device=dev) if grad_u_bar is None else grad_u_bar.contiguous()
        gcl_f = torch.zeros((B, H, 8, A, 2, 2), dtype=torch.float32, device=dev) if grad_C_last is None else grad_C_last.contiguous()
        gel_f = torch.zeros((B, H, 8, A, m_a, 2), dtype=torch.float32, device=dev) if grad_E_last is None else grad_E_last.contiguous()

        need_p_grad = ctx.needs_input_grad[0]
        gp_per_a = torch.empty((B, T, H, A, 8, 8), dtype=torch.float32, device=dev) if need_p_grad else p_f.new_empty(0)
        grad_lam = torch.empty_like(lam_f)
        grad_om = torch.empty_like(om_f)
        grad_k = torch.empty_like(k_f)
        grad_dv = torch.empty_like(dv_f)
        grad_q = torch.empty_like(q_f)
        gr_per_a = torch.empty((B, T, H, A, K, 8), dtype=torch.float32, device=dev)
        grad_ci = torch.empty((B, H, 8, A, 2, 2), dtype=torch.float32, device=dev)
        grad_ei = torch.empty((B, H, 8, A, m_a, 2), dtype=torch.float32, device=dev)

        zinc_tmp = torch.empty((N_BHA, T, 8, 4), dtype=torch.float32, device=dev)
        zine_tmp = torch.empty((N_BHA, T, 8, M_PAD, 2), dtype=torch.float32, device=dev)
        gcpc_tmp = torch.empty((N_BHA, T, 8, 4), dtype=torch.float32, device=dev)
        gcpe_tmp = torch.empty((N_BHA, T, 8, M_PAD, 2), dtype=torch.float32, device=dev)
        rc_chunk = torch.empty((N_BHA, n_chunks, 8, 4), dtype=torch.float32, device=dev)
        re_chunk = torch.empty((N_BHA, n_chunks, 8, M_PAD, 2), dtype=torch.float32, device=dev)
        gc_end = torch.empty((N_BHA, n_chunks, 8, 4), dtype=torch.float32, device=dev)
        ge_end = torch.empty((N_BHA, n_chunks, 8, M_PAD, 2), dtype=torch.float32, device=dev)

        _cel_ms_par_bwd1_kernel[(N_BHA, n_chunks)](
            zc_init, ze_init, p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f,
            gy_f, gu_f, grad_q, gr_per_a, zinc_tmp, zine_tmp, gcpc_tmp, gcpe_tmp, rc_chunk, re_chunk,
            T, n_chunks, H=H, A=A, M_A=m_a, M_PAD=M_PAD, K_PROPS=K, TAU=tau, CHUNK=CHUNK, num_warps=1,
        )
        _cel_ms_par_bwd2_kernel[(N_BHA,)](
            gcl_f, gel_f, a_chunk, rc_chunk, re_chunk, gc_end, ge_end, grad_ci, grad_ei,
            n_chunks, A=A, M_A=m_a, M_PAD=M_PAD, num_warps=1,
        )
        _cel_ms_par_bwd3_kernel[(N_BHA, n_chunks)](
            p_f, lam_f, om_f, k_f, dv_f, rst_f, zinc_tmp, zine_tmp, gcpc_tmp, gcpe_tmp, gc_end, ge_end,
            gp_per_a, grad_lam, grad_om, grad_k, grad_dv,
            T, n_chunks, H=H, A=A, M_A=m_a, M_PAD=M_PAD, K_PROPS=K, CHUNK=CHUNK, NEED_P_GRAD=need_p_grad, num_warps=1,
        )

        grad_P = gp_per_a.sum(dim=3) if need_p_grad else None
        grad_r = gr_per_a.sum(dim=3)
        return grad_P, grad_lam, grad_om, grad_k, grad_dv, grad_q, grad_r, grad_ci, grad_ei, None, None


@triton.jit
def _cel_mode_s_ba4_fwd_kernel(
    CAnc_ptr,       # [H, 8, A, 16] (if HAS_ANCHOR)
    EAnc_ptr,       # [H, 8, A, M_A, 4] (if HAS_ANCHOR)
    CInit_ptr,      # [B, H, 8, A, 16]
    EInit_ptr,      # [B, H, 8, A, M_A, 4]
    P_ptr,          # [B, T, H, 8, 8]
    Lam_ptr,        # [B, T, H, 8, A]
    Omega_ptr,      # [B, T, H, 8, A, K]
    KHat_ptr,       # [B, T, H, K, A, 4]
    DvErr_ptr,      # [B, T, H, K, A, M_A]
    QHat_ptr,       # [B, T, H, K, A, 4]
    RRead_ptr,      # [B, T, H, K, 8]
    Reset_ptr,      # [B, T]
    YRes_ptr,       # [B, T, H, K, A, M_A]
    UBar_ptr,       # [B, T, H, K, A]
    CLast_ptr,      # [B, H, 8, A, 16]
    ELast_ptr,      # [B, H, 8, A, M_A, 4]
    ZBoundC_ptr,    # [N_BHA, BLOCKS, 8, 10]
    ZBoundE_ptr,    # [N_BHA, BLOCKS, 8, M_PAD, 4]
    T: tl.constexpr,
    H: tl.constexpr,
    A: tl.constexpr,
    M_A: tl.constexpr,
    M_PAD: tl.constexpr,
    K_PROPS: tl.constexpr,
    TAU: tl.constexpr,
    CHUNK: tl.constexpr,
    SAVE_HIST: tl.constexpr,
    HAS_ANCHOR: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = pid // A
    a = pid % A
    b = bh // H
    h = bh % H

    i = tl.arange(0, 8)
    k_idx = tl.arange(0, 8)
    m = tl.arange(0, M_PAD)
    m_mask = m < M_A
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK

    c_base = ((bh * 8 + i) * A + a) * 16
    c00 = tl.load(CInit_ptr + c_base + 0)
    c10 = 0.5 * (tl.load(CInit_ptr + c_base + 1) + tl.load(CInit_ptr + c_base + 4))
    c11 = tl.load(CInit_ptr + c_base + 5)
    c20 = 0.5 * (tl.load(CInit_ptr + c_base + 2) + tl.load(CInit_ptr + c_base + 8))
    c21 = 0.5 * (tl.load(CInit_ptr + c_base + 6) + tl.load(CInit_ptr + c_base + 9))
    c22 = tl.load(CInit_ptr + c_base + 10)
    c30 = 0.5 * (tl.load(CInit_ptr + c_base + 3) + tl.load(CInit_ptr + c_base + 12))
    c31 = 0.5 * (tl.load(CInit_ptr + c_base + 7) + tl.load(CInit_ptr + c_base + 13))
    c32 = 0.5 * (tl.load(CInit_ptr + c_base + 11) + tl.load(CInit_ptr + c_base + 14))
    c33 = tl.load(CInit_ptr + c_base + 15)

    e_base = (((bh * 8 + i[:, None]) * A + a) * M_A + m[None, :]) * 4
    e0 = tl.load(EInit_ptr + e_base + 0, mask=m_mask[None, :], other=0.0)
    e1 = tl.load(EInit_ptr + e_base + 1, mask=m_mask[None, :], other=0.0)
    e2 = tl.load(EInit_ptr + e_base + 2, mask=m_mask[None, :], other=0.0)
    e3 = tl.load(EInit_ptr + e_base + 3, mask=m_mask[None, :], other=0.0)

    if HAS_ANCHOR:
        ca_base = ((h * 8 + i) * A + a) * 16
        ca00 = tl.load(CAnc_ptr + ca_base + 0)
        ca10 = 0.5 * (tl.load(CAnc_ptr + ca_base + 1) + tl.load(CAnc_ptr + ca_base + 4))
        ca11 = tl.load(CAnc_ptr + ca_base + 5)
        ca20 = 0.5 * (tl.load(CAnc_ptr + ca_base + 2) + tl.load(CAnc_ptr + ca_base + 8))
        ca21 = 0.5 * (tl.load(CAnc_ptr + ca_base + 6) + tl.load(CAnc_ptr + ca_base + 9))
        ca22 = tl.load(CAnc_ptr + ca_base + 10)
        ca30 = 0.5 * (tl.load(CAnc_ptr + ca_base + 3) + tl.load(CAnc_ptr + ca_base + 12))
        ca31 = 0.5 * (tl.load(CAnc_ptr + ca_base + 7) + tl.load(CAnc_ptr + ca_base + 13))
        ca32 = 0.5 * (tl.load(CAnc_ptr + ca_base + 11) + tl.load(CAnc_ptr + ca_base + 14))
        ca33 = tl.load(CAnc_ptr + ca_base + 15)

        ea_base = (((h * 8 + i[:, None]) * A + a) * M_A + m[None, :]) * 4
        ea0 = tl.load(EAnc_ptr + ea_base + 0, mask=m_mask[None, :], other=0.0)
        ea1 = tl.load(EAnc_ptr + ea_base + 1, mask=m_mask[None, :], other=0.0)
        ea2 = tl.load(EAnc_ptr + ea_base + 2, mask=m_mask[None, :], other=0.0)
        ea3 = tl.load(EAnc_ptr + ea_base + 3, mask=m_mask[None, :], other=0.0)

    for block in range(blocks):
        if SAVE_HIST:
            zbc_base = (pid * blocks + block) * 80 + i * 10
            tl.store(ZBoundC_ptr + zbc_base + 0, c00)
            tl.store(ZBoundC_ptr + zbc_base + 1, c10)
            tl.store(ZBoundC_ptr + zbc_base + 2, c11)
            tl.store(ZBoundC_ptr + zbc_base + 3, c20)
            tl.store(ZBoundC_ptr + zbc_base + 4, c21)
            tl.store(ZBoundC_ptr + zbc_base + 5, c22)
            tl.store(ZBoundC_ptr + zbc_base + 6, c30)
            tl.store(ZBoundC_ptr + zbc_base + 7, c31)
            tl.store(ZBoundC_ptr + zbc_base + 8, c32)
            tl.store(ZBoundC_ptr + zbc_base + 9, c33)
            zbe_base = (pid * blocks + block) * (8 * M_PAD * 4) + i[:, None] * (M_PAD * 4) + m[None, :] * 4
            tl.store(ZBoundE_ptr + zbe_base + 0, e0, mask=m_mask[None, :])
            tl.store(ZBoundE_ptr + zbe_base + 1, e1, mask=m_mask[None, :])
            tl.store(ZBoundE_ptr + zbe_base + 2, e2, mask=m_mask[None, :])
            tl.store(ZBoundE_ptr + zbe_base + 3, e3, mask=m_mask[None, :])

        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        for t in range(start, stop):
            bth = (b * T + t) * H + h
            rst = tl.load(Reset_ptr + b * T + t)
            rst_flag = rst > 0.5
            lam_raw = tl.load(Lam_ptr + (bth * 8 + i) * A + a)
            P_t = tl.load(P_ptr + bth * 64 + i[:, None] * 8 + k_idx[None, :])

            if HAS_ANCHOR:
                cin00 = tl.where(rst_flag, ca00, c00)
                cin10 = tl.where(rst_flag, ca10, c10)
                cin11 = tl.where(rst_flag, ca11, c11)
                cin20 = tl.where(rst_flag, ca20, c20)
                cin21 = tl.where(rst_flag, ca21, c21)
                cin22 = tl.where(rst_flag, ca22, c22)
                cin30 = tl.where(rst_flag, ca30, c30)
                cin31 = tl.where(rst_flag, ca31, c31)
                cin32 = tl.where(rst_flag, ca32, c32)
                cin33 = tl.where(rst_flag, ca33, c33)
                ein0 = tl.where(rst_flag, ea0, e0)
                ein1 = tl.where(rst_flag, ea1, e1)
                ein2 = tl.where(rst_flag, ea2, e2)
                ein3 = tl.where(rst_flag, ea3, e3)
            else:
                cin00 = tl.where(rst_flag, 0.0, c00)
                cin10 = tl.where(rst_flag, 0.0, c10)
                cin11 = tl.where(rst_flag, 0.0, c11)
                cin20 = tl.where(rst_flag, 0.0, c20)
                cin21 = tl.where(rst_flag, 0.0, c21)
                cin22 = tl.where(rst_flag, 0.0, c22)
                cin30 = tl.where(rst_flag, 0.0, c30)
                cin31 = tl.where(rst_flag, 0.0, c31)
                cin32 = tl.where(rst_flag, 0.0, c32)
                cin33 = tl.where(rst_flag, 0.0, c33)
                ein0 = tl.where(rst_flag, 0.0, e0)
                ein1 = tl.where(rst_flag, 0.0, e1)
                ein2 = tl.where(rst_flag, 0.0, e2)
                ein3 = tl.where(rst_flag, 0.0, e3)

            M_mat = lam_raw[:, None] * P_t
            cp00 = tl.sum(M_mat * cin00[None, :], axis=1)
            cp10 = tl.sum(M_mat * cin10[None, :], axis=1)
            cp11 = tl.sum(M_mat * cin11[None, :], axis=1)
            cp20 = tl.sum(M_mat * cin20[None, :], axis=1)
            cp21 = tl.sum(M_mat * cin21[None, :], axis=1)
            cp22 = tl.sum(M_mat * cin22[None, :], axis=1)
            cp30 = tl.sum(M_mat * cin30[None, :], axis=1)
            cp31 = tl.sum(M_mat * cin31[None, :], axis=1)
            cp32 = tl.sum(M_mat * cin32[None, :], axis=1)
            cp33 = tl.sum(M_mat * cin33[None, :], axis=1)

            M_e = M_mat[:, :, None]
            ep0 = tl.sum(M_e * ein0[None, :, :], axis=1)
            ep1 = tl.sum(M_e * ein1[None, :, :], axis=1)
            ep2 = tl.sum(M_e * ein2[None, :, :], axis=1)
            ep3 = tl.sum(M_e * ein3[None, :, :], axis=1)

            # Exact branchless 4x4 Cholesky L L^T = C_p + TAU * I_4
            inv_l00 = 1.0 / tl.sqrt_rn(tl.maximum(cp00 + TAU, 1e-12))
            l10 = cp10 * inv_l00
            l20 = cp20 * inv_l00
            l30 = cp30 * inv_l00

            inv_l11 = 1.0 / tl.sqrt_rn(tl.maximum((cp11 + TAU) - l10 * l10, 1e-12))
            l21 = (cp21 - l20 * l10) * inv_l11
            l31 = (cp31 - l30 * l10) * inv_l11

            inv_l22 = 1.0 / tl.sqrt_rn(tl.maximum((cp22 + TAU) - l20 * l20 - l21 * l21, 1e-12))
            l32 = (cp32 - l30 * l20 - l31 * l21) * inv_l22

            inv_l33 = 1.0 / tl.sqrt_rn(tl.maximum((cp33 + TAU) - l30 * l30 - l31 * l31 - l32 * l32, 1e-12))

            for p in tl.static_range(K_PROPS):
                ka_off = (bth * K_PROPS + p) * A + a
                q0 = tl.load(QHat_ptr + ka_off * 4 + 0)
                q1 = tl.load(QHat_ptr + ka_off * 4 + 1)
                q2 = tl.load(QHat_ptr + ka_off * 4 + 2)
                q3 = tl.load(QHat_ptr + ka_off * 4 + 3)
                q_fin = ((q0 * 0.0) == 0.0) & ((q1 * 0.0) == 0.0) & ((q2 * 0.0) == 0.0) & ((q3 * 0.0) == 0.0)
                q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3

                y0_s = q0 * inv_l00
                y1_s = (q1 - l10 * y0_s) * inv_l11
                y2_s = (q2 - l20 * y0_s - l21 * y1_s) * inv_l22
                y3_s = (q3 - l30 * y0_s - l31 * y1_s - l32 * y2_s) * inv_l33

                a3 = y3_s * inv_l33
                a2 = (y2_s - l32 * a3) * inv_l22
                a1 = (y1_s - l21 * a2 - l31 * a3) * inv_l11
                a0 = (y0_s - l10 * a1 - l20 * a2 - l30 * a3) * inv_l00
                a_fin = ((a0 * 0.0) == 0.0) & ((a1 * 0.0) == 0.0) & ((a2 * 0.0) == 0.0) & ((a3 * 0.0) == 0.0)

                y_slot = ep0 * a0[:, None] + ep1 * a1[:, None] + ep2 * a2[:, None] + ep3 * a3[:, None]
                e_fin = tl.sum(tl.where((y_slot * 0.0) == 0.0, 0, 1), axis=1) == 0
                solve_ok = q_fin & a_fin & e_fin

                y_slot = tl.where(solve_ok[:, None], y_slot, 0.0)
                u_slot = tl.where(
                    q_fin,
                    tl.where(solve_ok, TAU * (q0 * a0 + q1 * a1 + q2 * a2 + q3 * a3), q_sq),
                    0.0,
                )

                r_i = tl.load(RRead_ptr + (bth * K_PROPS + p) * 8 + i)
                y_res = tl.sum(r_i[:, None] * y_slot, axis=0)
                u_bar = tl.sum(r_i * u_slot, axis=0)

                tl.store(YRes_ptr + ka_off * M_A + m, y_res, mask=m_mask)
                tl.store(UBar_ptr + ka_off, u_bar)

            dc00 = tl.zeros([8], dtype=tl.float32)
            dc10 = tl.zeros([8], dtype=tl.float32)
            dc11 = tl.zeros([8], dtype=tl.float32)
            dc20 = tl.zeros([8], dtype=tl.float32)
            dc21 = tl.zeros([8], dtype=tl.float32)
            dc22 = tl.zeros([8], dtype=tl.float32)
            dc30 = tl.zeros([8], dtype=tl.float32)
            dc31 = tl.zeros([8], dtype=tl.float32)
            dc32 = tl.zeros([8], dtype=tl.float32)
            dc33 = tl.zeros([8], dtype=tl.float32)
            de0 = tl.zeros([8, M_PAD], dtype=tl.float32)
            de1 = tl.zeros([8, M_PAD], dtype=tl.float32)
            de2 = tl.zeros([8, M_PAD], dtype=tl.float32)
            de3 = tl.zeros([8, M_PAD], dtype=tl.float32)

            for p in tl.static_range(K_PROPS):
                om = tl.load(Omega_ptr + ((bth * 8 + i) * A + a) * K_PROPS + p)
                ka_off = (bth * K_PROPS + p) * A + a
                k0 = tl.load(KHat_ptr + ka_off * 4 + 0)
                k1 = tl.load(KHat_ptr + ka_off * 4 + 1)
                k2 = tl.load(KHat_ptr + ka_off * 4 + 2)
                k3 = tl.load(KHat_ptr + ka_off * 4 + 3)
                dv = tl.load(DvErr_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)

                dc00 += om * (k0 * k0)
                dc10 += om * (k1 * k0)
                dc11 += om * (k1 * k1)
                dc20 += om * (k2 * k0)
                dc21 += om * (k2 * k1)
                dc22 += om * (k2 * k2)
                dc30 += om * (k3 * k0)
                dc31 += om * (k3 * k1)
                dc32 += om * (k3 * k2)
                dc33 += om * (k3 * k3)
                de0 += (om * k0)[:, None] * dv[None, :]
                de1 += (om * k1)[:, None] * dv[None, :]
                de2 += (om * k2)[:, None] * dv[None, :]
                de3 += (om * k3)[:, None] * dv[None, :]

            w_ok_c = (
                ((dc00 * 0.0) == 0.0)
                & ((dc10 * 0.0) == 0.0)
                & ((dc11 * 0.0) == 0.0)
                & ((dc20 * 0.0) == 0.0)
                & ((dc21 * 0.0) == 0.0)
                & ((dc22 * 0.0) == 0.0)
                & ((dc30 * 0.0) == 0.0)
                & ((dc31 * 0.0) == 0.0)
                & ((dc32 * 0.0) == 0.0)
                & ((dc33 * 0.0) == 0.0)
            )
            w_ok_e = (
                tl.sum(
                    tl.where(
                        ((de0 * 0.0) == 0.0) & ((de1 * 0.0) == 0.0) & ((de2 * 0.0) == 0.0) & ((de3 * 0.0) == 0.0),
                        0,
                        1,
                    ),
                    axis=1,
                )
                == 0
            )
            w_ok = w_ok_c & w_ok_e

            c00 = cp00 + tl.where(w_ok, dc00, 0.0)
            c10 = cp10 + tl.where(w_ok, dc10, 0.0)
            c11 = cp11 + tl.where(w_ok, dc11, 0.0)
            c20 = cp20 + tl.where(w_ok, dc20, 0.0)
            c21 = cp21 + tl.where(w_ok, dc21, 0.0)
            c22 = cp22 + tl.where(w_ok, dc22, 0.0)
            c30 = cp30 + tl.where(w_ok, dc30, 0.0)
            c31 = cp31 + tl.where(w_ok, dc31, 0.0)
            c32 = cp32 + tl.where(w_ok, dc32, 0.0)
            c33 = cp33 + tl.where(w_ok, dc33, 0.0)
            e0 = ep0 + tl.where(w_ok[:, None], de0, 0.0)
            e1 = ep1 + tl.where(w_ok[:, None], de1, 0.0)
            e2 = ep2 + tl.where(w_ok[:, None], de2, 0.0)
            e3 = ep3 + tl.where(w_ok[:, None], de3, 0.0)

    tl.store(CLast_ptr + c_base + 0, c00)
    tl.store(CLast_ptr + c_base + 1, c10)
    tl.store(CLast_ptr + c_base + 2, c20)
    tl.store(CLast_ptr + c_base + 3, c30)
    tl.store(CLast_ptr + c_base + 4, c10)
    tl.store(CLast_ptr + c_base + 5, c11)
    tl.store(CLast_ptr + c_base + 6, c21)
    tl.store(CLast_ptr + c_base + 7, c31)
    tl.store(CLast_ptr + c_base + 8, c20)
    tl.store(CLast_ptr + c_base + 9, c21)
    tl.store(CLast_ptr + c_base + 10, c22)
    tl.store(CLast_ptr + c_base + 11, c32)
    tl.store(CLast_ptr + c_base + 12, c30)
    tl.store(CLast_ptr + c_base + 13, c31)
    tl.store(CLast_ptr + c_base + 14, c32)
    tl.store(CLast_ptr + c_base + 15, c33)

    tl.store(ELast_ptr + e_base + 0, e0, mask=m_mask[None, :])
    tl.store(ELast_ptr + e_base + 1, e1, mask=m_mask[None, :])
    tl.store(ELast_ptr + e_base + 2, e2, mask=m_mask[None, :])
    tl.store(ELast_ptr + e_base + 3, e3, mask=m_mask[None, :])


@triton.jit
def _cel_mode_s_ba4_bwd_kernel(
    CAnc_ptr,         # [H, 8, A, 16] (if HAS_ANCHOR)
    EAnc_ptr,         # [H, 8, A, M_A, 4] (if HAS_ANCHOR)
    P_ptr,            # [B, T, H, 8, 8]
    Lam_ptr,          # [B, T, H, 8, A]
    Omega_ptr,        # [B, T, H, 8, A, K]
    KHat_ptr,         # [B, T, H, K, A, 4]
    DvErr_ptr,        # [B, T, H, K, A, M_A]
    QHat_ptr,         # [B, T, H, K, A, 4]
    RRead_ptr,        # [B, T, H, K, 8]
    Reset_ptr,        # [B, T]
    ZBoundC_ptr,      # [N_BHA, BLOCKS, 8, 10]
    ZBoundE_ptr,      # [N_BHA, BLOCKS, 8, M_PAD, 4]
    ScratchC_ptr,     # [N_BHA, CHUNK, 8, 10]
    ScratchE_ptr,     # [N_BHA, CHUNK, 8, M_PAD, 4]
    GradYRes_ptr,     # [B, T, H, K, A, M_A]
    GradUBar_ptr,     # [B, T, H, K, A]
    GradCLast_ptr,    # [B, H, 8, A, 16]
    GradELast_ptr,    # [B, H, 8, A, M_A, 4]
    GradPPerA_ptr,    # [B, T, H, A, 8, 8] (if NEED_P_GRAD)
    GradLam_ptr,      # [B, T, H, 8, A]
    GradOmega_ptr,    # [B, T, H, 8, A, K]
    GradKHat_ptr,     # [B, T, H, K, A, 4]
    GradDvErr_ptr,    # [B, T, H, K, A, M_A]
    GradQHat_ptr,     # [B, T, H, K, A, 4]
    GradR_ptr,        # [B, T, H, A, K, 8]
    GradCInit_ptr,    # [B, H, 8, A, 16]
    GradEInit_ptr,    # [B, H, 8, A, M_A, 4]
    T: tl.constexpr,
    H: tl.constexpr,
    A: tl.constexpr,
    M_A: tl.constexpr,
    M_PAD: tl.constexpr,
    K_PROPS: tl.constexpr,
    TAU: tl.constexpr,
    CHUNK: tl.constexpr,
    NEED_P_GRAD: tl.constexpr,
    HAS_ANCHOR: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = pid // A
    a = pid % A
    b = bh // H
    h = bh % H

    i = tl.arange(0, 8)
    k_idx = tl.arange(0, 8)
    m = tl.arange(0, M_PAD)
    m_mask = m < M_A
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK

    c_base = ((bh * 8 + i) * A + a) * 16
    gc00 = tl.load(GradCLast_ptr + c_base + 0)
    gc10 = 0.5 * (tl.load(GradCLast_ptr + c_base + 1) + tl.load(GradCLast_ptr + c_base + 4))
    gc11 = tl.load(GradCLast_ptr + c_base + 5)
    gc20 = 0.5 * (tl.load(GradCLast_ptr + c_base + 2) + tl.load(GradCLast_ptr + c_base + 8))
    gc21 = 0.5 * (tl.load(GradCLast_ptr + c_base + 6) + tl.load(GradCLast_ptr + c_base + 9))
    gc22 = tl.load(GradCLast_ptr + c_base + 10)
    gc30 = 0.5 * (tl.load(GradCLast_ptr + c_base + 3) + tl.load(GradCLast_ptr + c_base + 12))
    gc31 = 0.5 * (tl.load(GradCLast_ptr + c_base + 7) + tl.load(GradCLast_ptr + c_base + 13))
    gc32 = 0.5 * (tl.load(GradCLast_ptr + c_base + 11) + tl.load(GradCLast_ptr + c_base + 14))
    gc33 = tl.load(GradCLast_ptr + c_base + 15)

    e_base = (((bh * 8 + i[:, None]) * A + a) * M_A + m[None, :]) * 4
    ge0 = tl.load(GradELast_ptr + e_base + 0, mask=m_mask[None, :], other=0.0)
    ge1 = tl.load(GradELast_ptr + e_base + 1, mask=m_mask[None, :], other=0.0)
    ge2 = tl.load(GradELast_ptr + e_base + 2, mask=m_mask[None, :], other=0.0)
    ge3 = tl.load(GradELast_ptr + e_base + 3, mask=m_mask[None, :], other=0.0)

    if HAS_ANCHOR:
        ca_base = ((h * 8 + i) * A + a) * 16
        ca00 = tl.load(CAnc_ptr + ca_base + 0)
        ca10 = 0.5 * (tl.load(CAnc_ptr + ca_base + 1) + tl.load(CAnc_ptr + ca_base + 4))
        ca11 = tl.load(CAnc_ptr + ca_base + 5)
        ca20 = 0.5 * (tl.load(CAnc_ptr + ca_base + 2) + tl.load(CAnc_ptr + ca_base + 8))
        ca21 = 0.5 * (tl.load(CAnc_ptr + ca_base + 6) + tl.load(CAnc_ptr + ca_base + 9))
        ca22 = tl.load(CAnc_ptr + ca_base + 10)
        ca30 = 0.5 * (tl.load(CAnc_ptr + ca_base + 3) + tl.load(CAnc_ptr + ca_base + 12))
        ca31 = 0.5 * (tl.load(CAnc_ptr + ca_base + 7) + tl.load(CAnc_ptr + ca_base + 13))
        ca32 = 0.5 * (tl.load(CAnc_ptr + ca_base + 11) + tl.load(CAnc_ptr + ca_base + 14))
        ca33 = tl.load(CAnc_ptr + ca_base + 15)

        ea_base = (((h * 8 + i[:, None]) * A + a) * M_A + m[None, :]) * 4
        ea0 = tl.load(EAnc_ptr + ea_base + 0, mask=m_mask[None, :], other=0.0)
        ea1 = tl.load(EAnc_ptr + ea_base + 1, mask=m_mask[None, :], other=0.0)
        ea2 = tl.load(EAnc_ptr + ea_base + 2, mask=m_mask[None, :], other=0.0)
        ea3 = tl.load(EAnc_ptr + ea_base + 3, mask=m_mask[None, :], other=0.0)

    for reverse_block in range(blocks):
        block = blocks - 1 - reverse_block
        zbc_base = (pid * blocks + block) * 80 + i * 10
        c00 = tl.load(ZBoundC_ptr + zbc_base + 0)
        c10 = tl.load(ZBoundC_ptr + zbc_base + 1)
        c11 = tl.load(ZBoundC_ptr + zbc_base + 2)
        c20 = tl.load(ZBoundC_ptr + zbc_base + 3)
        c21 = tl.load(ZBoundC_ptr + zbc_base + 4)
        c22 = tl.load(ZBoundC_ptr + zbc_base + 5)
        c30 = tl.load(ZBoundC_ptr + zbc_base + 6)
        c31 = tl.load(ZBoundC_ptr + zbc_base + 7)
        c32 = tl.load(ZBoundC_ptr + zbc_base + 8)
        c33 = tl.load(ZBoundC_ptr + zbc_base + 9)
        zbe_base = (pid * blocks + block) * (8 * M_PAD * 4) + i[:, None] * (M_PAD * 4) + m[None, :] * 4
        e0 = tl.load(ZBoundE_ptr + zbe_base + 0, mask=m_mask[None, :], other=0.0)
        e1 = tl.load(ZBoundE_ptr + zbe_base + 1, mask=m_mask[None, :], other=0.0)
        e2 = tl.load(ZBoundE_ptr + zbe_base + 2, mask=m_mask[None, :], other=0.0)
        e3 = tl.load(ZBoundE_ptr + zbe_base + 3, mask=m_mask[None, :], other=0.0)

        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        c_len = stop - start

        # Phase 1: Single O(CHUNK) forward replay storing post-reset (cin, ein) to L2 scratch
        for s in range(c_len):
            t_r = start + s
            bth_r = (b * T + t_r) * H + h
            rst_r = tl.load(Reset_ptr + b * T + t_r) > 0.5
            lam_r = tl.load(Lam_ptr + (bth_r * 8 + i) * A + a)
            P_r = tl.load(P_ptr + bth_r * 64 + i[:, None] * 8 + k_idx[None, :])
            if HAS_ANCHOR:
                cin00 = tl.where(rst_r, ca00, c00)
                cin10 = tl.where(rst_r, ca10, c10)
                cin11 = tl.where(rst_r, ca11, c11)
                cin20 = tl.where(rst_r, ca20, c20)
                cin21 = tl.where(rst_r, ca21, c21)
                cin22 = tl.where(rst_r, ca22, c22)
                cin30 = tl.where(rst_r, ca30, c30)
                cin31 = tl.where(rst_r, ca31, c31)
                cin32 = tl.where(rst_r, ca32, c32)
                cin33 = tl.where(rst_r, ca33, c33)
                ein0 = tl.where(rst_r, ea0, e0)
                ein1 = tl.where(rst_r, ea1, e1)
                ein2 = tl.where(rst_r, ea2, e2)
                ein3 = tl.where(rst_r, ea3, e3)
            else:
                cin00 = tl.where(rst_r, 0.0, c00)
                cin10 = tl.where(rst_r, 0.0, c10)
                cin11 = tl.where(rst_r, 0.0, c11)
                cin20 = tl.where(rst_r, 0.0, c20)
                cin21 = tl.where(rst_r, 0.0, c21)
                cin22 = tl.where(rst_r, 0.0, c22)
                cin30 = tl.where(rst_r, 0.0, c30)
                cin31 = tl.where(rst_r, 0.0, c31)
                cin32 = tl.where(rst_r, 0.0, c32)
                cin33 = tl.where(rst_r, 0.0, c33)
                ein0 = tl.where(rst_r, 0.0, e0)
                ein1 = tl.where(rst_r, 0.0, e1)
                ein2 = tl.where(rst_r, 0.0, e2)
                ein3 = tl.where(rst_r, 0.0, e3)

            scc_base = (pid * CHUNK + s) * 80 + i * 10
            tl.store(ScratchC_ptr + scc_base + 0, cin00)
            tl.store(ScratchC_ptr + scc_base + 1, cin10)
            tl.store(ScratchC_ptr + scc_base + 2, cin11)
            tl.store(ScratchC_ptr + scc_base + 3, cin20)
            tl.store(ScratchC_ptr + scc_base + 4, cin21)
            tl.store(ScratchC_ptr + scc_base + 5, cin22)
            tl.store(ScratchC_ptr + scc_base + 6, cin30)
            tl.store(ScratchC_ptr + scc_base + 7, cin31)
            tl.store(ScratchC_ptr + scc_base + 8, cin32)
            tl.store(ScratchC_ptr + scc_base + 9, cin33)
            sce_base = (pid * CHUNK + s) * (8 * M_PAD * 4) + i[:, None] * (M_PAD * 4) + m[None, :] * 4
            tl.store(ScratchE_ptr + sce_base + 0, ein0, mask=m_mask[None, :])
            tl.store(ScratchE_ptr + sce_base + 1, ein1, mask=m_mask[None, :])
            tl.store(ScratchE_ptr + sce_base + 2, ein2, mask=m_mask[None, :])
            tl.store(ScratchE_ptr + sce_base + 3, ein3, mask=m_mask[None, :])

            if s + 1 < c_len:
                M_r = lam_r[:, None] * P_r
                cp00_r = tl.sum(M_r * cin00[None, :], axis=1)
                cp10_r = tl.sum(M_r * cin10[None, :], axis=1)
                cp11_r = tl.sum(M_r * cin11[None, :], axis=1)
                cp20_r = tl.sum(M_r * cin20[None, :], axis=1)
                cp21_r = tl.sum(M_r * cin21[None, :], axis=1)
                cp22_r = tl.sum(M_r * cin22[None, :], axis=1)
                cp30_r = tl.sum(M_r * cin30[None, :], axis=1)
                cp31_r = tl.sum(M_r * cin31[None, :], axis=1)
                cp32_r = tl.sum(M_r * cin32[None, :], axis=1)
                cp33_r = tl.sum(M_r * cin33[None, :], axis=1)
                M_re = M_r[:, :, None]
                ep0_r = tl.sum(M_re * ein0[None, :, :], axis=1)
                ep1_r = tl.sum(M_re * ein1[None, :, :], axis=1)
                ep2_r = tl.sum(M_re * ein2[None, :, :], axis=1)
                ep3_r = tl.sum(M_re * ein3[None, :, :], axis=1)

                dc00 = tl.zeros([8], dtype=tl.float32)
                dc10 = tl.zeros([8], dtype=tl.float32)
                dc11 = tl.zeros([8], dtype=tl.float32)
                dc20 = tl.zeros([8], dtype=tl.float32)
                dc21 = tl.zeros([8], dtype=tl.float32)
                dc22 = tl.zeros([8], dtype=tl.float32)
                dc30 = tl.zeros([8], dtype=tl.float32)
                dc31 = tl.zeros([8], dtype=tl.float32)
                dc32 = tl.zeros([8], dtype=tl.float32)
                dc33 = tl.zeros([8], dtype=tl.float32)
                de0 = tl.zeros([8, M_PAD], dtype=tl.float32)
                de1 = tl.zeros([8, M_PAD], dtype=tl.float32)
                de2 = tl.zeros([8, M_PAD], dtype=tl.float32)
                de3 = tl.zeros([8, M_PAD], dtype=tl.float32)
                for p in tl.static_range(K_PROPS):
                    om = tl.load(Omega_ptr + ((bth_r * 8 + i) * A + a) * K_PROPS + p)
                    ka_r = (bth_r * K_PROPS + p) * A + a
                    k0 = tl.load(KHat_ptr + ka_r * 4 + 0)
                    k1 = tl.load(KHat_ptr + ka_r * 4 + 1)
                    k2 = tl.load(KHat_ptr + ka_r * 4 + 2)
                    k3 = tl.load(KHat_ptr + ka_r * 4 + 3)
                    dv = tl.load(DvErr_ptr + ka_r * M_A + m, mask=m_mask, other=0.0)
                    dc00 += om * (k0 * k0)
                    dc10 += om * (k1 * k0)
                    dc11 += om * (k1 * k1)
                    dc20 += om * (k2 * k0)
                    dc21 += om * (k2 * k1)
                    dc22 += om * (k2 * k2)
                    dc30 += om * (k3 * k0)
                    dc31 += om * (k3 * k1)
                    dc32 += om * (k3 * k2)
                    dc33 += om * (k3 * k3)
                    de0 += (om * k0)[:, None] * dv[None, :]
                    de1 += (om * k1)[:, None] * dv[None, :]
                    de2 += (om * k2)[:, None] * dv[None, :]
                    de3 += (om * k3)[:, None] * dv[None, :]

                w_ok_c = (
                    ((dc00 * 0.0) == 0.0)
                    & ((dc10 * 0.0) == 0.0)
                    & ((dc11 * 0.0) == 0.0)
                    & ((dc20 * 0.0) == 0.0)
                    & ((dc21 * 0.0) == 0.0)
                    & ((dc22 * 0.0) == 0.0)
                    & ((dc30 * 0.0) == 0.0)
                    & ((dc31 * 0.0) == 0.0)
                    & ((dc32 * 0.0) == 0.0)
                    & ((dc33 * 0.0) == 0.0)
                )
                w_ok_e = (
                    tl.sum(
                        tl.where(
                            ((de0 * 0.0) == 0.0) & ((de1 * 0.0) == 0.0) & ((de2 * 0.0) == 0.0) & ((de3 * 0.0) == 0.0),
                            0,
                            1,
                        ),
                        axis=1,
                    )
                    == 0
                )
                w_ok = w_ok_c & w_ok_e
                c00 = cp00_r + tl.where(w_ok, dc00, 0.0)
                c10 = cp10_r + tl.where(w_ok, dc10, 0.0)
                c11 = cp11_r + tl.where(w_ok, dc11, 0.0)
                c20 = cp20_r + tl.where(w_ok, dc20, 0.0)
                c21 = cp21_r + tl.where(w_ok, dc21, 0.0)
                c22 = cp22_r + tl.where(w_ok, dc22, 0.0)
                c30 = cp30_r + tl.where(w_ok, dc30, 0.0)
                c31 = cp31_r + tl.where(w_ok, dc31, 0.0)
                c32 = cp32_r + tl.where(w_ok, dc32, 0.0)
                c33 = cp33_r + tl.where(w_ok, dc33, 0.0)
                e0 = ep0_r + tl.where(w_ok[:, None], de0, 0.0)
                e1 = ep1_r + tl.where(w_ok[:, None], de1, 0.0)
                e2 = ep2_r + tl.where(w_ok[:, None], de2, 0.0)
                e3 = ep3_r + tl.where(w_ok[:, None], de3, 0.0)

        # Phase 2: Linear O(CHUNK) reverse sweep reading from scratch
        for step_rev in range(c_len):
            s = c_len - 1 - step_rev
            t = start + s
            scc_base = (pid * CHUNK + s) * 80 + i * 10
            cin00 = tl.load(ScratchC_ptr + scc_base + 0)
            cin10 = tl.load(ScratchC_ptr + scc_base + 1)
            cin11 = tl.load(ScratchC_ptr + scc_base + 2)
            cin20 = tl.load(ScratchC_ptr + scc_base + 3)
            cin21 = tl.load(ScratchC_ptr + scc_base + 4)
            cin22 = tl.load(ScratchC_ptr + scc_base + 5)
            cin30 = tl.load(ScratchC_ptr + scc_base + 6)
            cin31 = tl.load(ScratchC_ptr + scc_base + 7)
            cin32 = tl.load(ScratchC_ptr + scc_base + 8)
            cin33 = tl.load(ScratchC_ptr + scc_base + 9)
            sce_base = (pid * CHUNK + s) * (8 * M_PAD * 4) + i[:, None] * (M_PAD * 4) + m[None, :] * 4
            ein0 = tl.load(ScratchE_ptr + sce_base + 0, mask=m_mask[None, :], other=0.0)
            ein1 = tl.load(ScratchE_ptr + sce_base + 1, mask=m_mask[None, :], other=0.0)
            ein2 = tl.load(ScratchE_ptr + sce_base + 2, mask=m_mask[None, :], other=0.0)
            ein3 = tl.load(ScratchE_ptr + sce_base + 3, mask=m_mask[None, :], other=0.0)

            bth = (b * T + t) * H + h
            rst_flag = tl.load(Reset_ptr + b * T + t) > 0.5
            lam_raw = tl.load(Lam_ptr + (bth * 8 + i) * A + a)
            P_t = tl.load(P_ptr + bth * 64 + i[:, None] * 8 + k_idx[None, :])

            c_rot00 = tl.sum(P_t * cin00[None, :], axis=1)
            c_rot10 = tl.sum(P_t * cin10[None, :], axis=1)
            c_rot11 = tl.sum(P_t * cin11[None, :], axis=1)
            c_rot20 = tl.sum(P_t * cin20[None, :], axis=1)
            c_rot21 = tl.sum(P_t * cin21[None, :], axis=1)
            c_rot22 = tl.sum(P_t * cin22[None, :], axis=1)
            c_rot30 = tl.sum(P_t * cin30[None, :], axis=1)
            c_rot31 = tl.sum(P_t * cin31[None, :], axis=1)
            c_rot32 = tl.sum(P_t * cin32[None, :], axis=1)
            c_rot33 = tl.sum(P_t * cin33[None, :], axis=1)
            P_e = P_t[:, :, None]
            e_rot0 = tl.sum(P_e * ein0[None, :, :], axis=1)
            e_rot1 = tl.sum(P_e * ein1[None, :, :], axis=1)
            e_rot2 = tl.sum(P_e * ein2[None, :, :], axis=1)
            e_rot3 = tl.sum(P_e * ein3[None, :, :], axis=1)

            cp00 = lam_raw * c_rot00
            cp10 = lam_raw * c_rot10
            cp11 = lam_raw * c_rot11
            cp20 = lam_raw * c_rot20
            cp21 = lam_raw * c_rot21
            cp22 = lam_raw * c_rot22
            cp30 = lam_raw * c_rot30
            cp31 = lam_raw * c_rot31
            cp32 = lam_raw * c_rot32
            cp33 = lam_raw * c_rot33
            ep0 = lam_raw[:, None] * e_rot0
            ep1 = lam_raw[:, None] * e_rot1
            ep2 = lam_raw[:, None] * e_rot2
            ep3 = lam_raw[:, None] * e_rot3

            dc00 = tl.zeros([8], dtype=tl.float32)
            dc10 = tl.zeros([8], dtype=tl.float32)
            dc11 = tl.zeros([8], dtype=tl.float32)
            dc20 = tl.zeros([8], dtype=tl.float32)
            dc21 = tl.zeros([8], dtype=tl.float32)
            dc22 = tl.zeros([8], dtype=tl.float32)
            dc30 = tl.zeros([8], dtype=tl.float32)
            dc31 = tl.zeros([8], dtype=tl.float32)
            dc32 = tl.zeros([8], dtype=tl.float32)
            dc33 = tl.zeros([8], dtype=tl.float32)
            de0 = tl.zeros([8, M_PAD], dtype=tl.float32)
            de1 = tl.zeros([8, M_PAD], dtype=tl.float32)
            de2 = tl.zeros([8, M_PAD], dtype=tl.float32)
            de3 = tl.zeros([8, M_PAD], dtype=tl.float32)
            for p in tl.static_range(K_PROPS):
                om = tl.load(Omega_ptr + ((bth * 8 + i) * A + a) * K_PROPS + p)
                ka_off = (bth * K_PROPS + p) * A + a
                k0 = tl.load(KHat_ptr + ka_off * 4 + 0)
                k1 = tl.load(KHat_ptr + ka_off * 4 + 1)
                k2 = tl.load(KHat_ptr + ka_off * 4 + 2)
                k3 = tl.load(KHat_ptr + ka_off * 4 + 3)
                dv = tl.load(DvErr_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)
                dc00 += om * (k0 * k0)
                dc10 += om * (k1 * k0)
                dc11 += om * (k1 * k1)
                dc20 += om * (k2 * k0)
                dc21 += om * (k2 * k1)
                dc22 += om * (k2 * k2)
                dc30 += om * (k3 * k0)
                dc31 += om * (k3 * k1)
                dc32 += om * (k3 * k2)
                dc33 += om * (k3 * k3)
                de0 += (om * k0)[:, None] * dv[None, :]
                de1 += (om * k1)[:, None] * dv[None, :]
                de2 += (om * k2)[:, None] * dv[None, :]
                de3 += (om * k3)[:, None] * dv[None, :]

            w_ok_c = (
                ((dc00 * 0.0) == 0.0)
                & ((dc10 * 0.0) == 0.0)
                & ((dc11 * 0.0) == 0.0)
                & ((dc20 * 0.0) == 0.0)
                & ((dc21 * 0.0) == 0.0)
                & ((dc22 * 0.0) == 0.0)
                & ((dc30 * 0.0) == 0.0)
                & ((dc31 * 0.0) == 0.0)
                & ((dc32 * 0.0) == 0.0)
                & ((dc33 * 0.0) == 0.0)
            )
            w_ok_e = (
                tl.sum(
                    tl.where(
                        ((de0 * 0.0) == 0.0) & ((de1 * 0.0) == 0.0) & ((de2 * 0.0) == 0.0) & ((de3 * 0.0) == 0.0),
                        0,
                        1,
                    ),
                    axis=1,
                )
                == 0
            )
            w_ok = w_ok_c & w_ok_e

            for p in tl.static_range(K_PROPS):
                om_ptr_off = ((bth * 8 + i) * A + a) * K_PROPS + p
                om = tl.load(Omega_ptr + om_ptr_off)
                ka_off = (bth * K_PROPS + p) * A + a
                k0 = tl.load(KHat_ptr + ka_off * 4 + 0)
                k1 = tl.load(KHat_ptr + ka_off * 4 + 1)
                k2 = tl.load(KHat_ptr + ka_off * 4 + 2)
                k3 = tl.load(KHat_ptr + ka_off * 4 + 3)
                dv = tl.load(DvErr_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)

                gom = (
                    (k0 * k0) * gc00
                    + (k1 * k1) * gc11
                    + (k2 * k2) * gc22
                    + (k3 * k3) * gc33
                    + 2.0
                    * (
                        (k1 * k0) * gc10
                        + (k2 * k0) * gc20
                        + (k2 * k1) * gc21
                        + (k3 * k0) * gc30
                        + (k3 * k1) * gc31
                        + (k3 * k2) * gc32
                    )
                    + tl.sum((k0 * ge0 + k1 * ge1 + k2 * ge2 + k3 * ge3) * dv[None, :], axis=1)
                )
                gom = tl.where(w_ok, gom, 0.0)
                tl.store(GradOmega_ptr + om_ptr_off, gom)

                om_ok = tl.where(w_ok, om, 0.0)
                ge0_dv = tl.sum(ge0 * dv[None, :], axis=1)
                ge1_dv = tl.sum(ge1 * dv[None, :], axis=1)
                ge2_dv = tl.sum(ge2 * dv[None, :], axis=1)
                ge3_dv = tl.sum(ge3 * dv[None, :], axis=1)

                gk0 = tl.sum(om_ok * (2.0 * (gc00 * k0 + gc10 * k1 + gc20 * k2 + gc30 * k3) + ge0_dv), axis=0)
                gk1 = tl.sum(om_ok * (2.0 * (gc10 * k0 + gc11 * k1 + gc21 * k2 + gc31 * k3) + ge1_dv), axis=0)
                gk2 = tl.sum(om_ok * (2.0 * (gc20 * k0 + gc21 * k1 + gc22 * k2 + gc32 * k3) + ge2_dv), axis=0)
                gk3 = tl.sum(om_ok * (2.0 * (gc30 * k0 + gc31 * k1 + gc32 * k2 + gc33 * k3) + ge3_dv), axis=0)
                tl.store(GradKHat_ptr + ka_off * 4 + 0, gk0)
                tl.store(GradKHat_ptr + ka_off * 4 + 1, gk1)
                tl.store(GradKHat_ptr + ka_off * 4 + 2, gk2)
                tl.store(GradKHat_ptr + ka_off * 4 + 3, gk3)

                gdv = tl.sum(
                    (om_ok * k0)[:, None] * ge0
                    + (om_ok * k1)[:, None] * ge1
                    + (om_ok * k2)[:, None] * ge2
                    + (om_ok * k3)[:, None] * ge3,
                    axis=0,
                )
                tl.store(GradDvErr_ptr + ka_off * M_A + m, gdv, mask=m_mask)

            # Readout adjoint via exact Cholesky factor L
            gcp00, gcp10, gcp11 = gc00, gc10, gc11
            gcp20, gcp21, gcp22 = gc20, gc21, gc22
            gcp30, gcp31, gcp32, gcp33 = gc30, gc31, gc32, gc33
            gep0, gep1, gep2, gep3 = ge0, ge1, ge2, ge3

            inv_l00 = 1.0 / tl.sqrt_rn(tl.maximum(cp00 + TAU, 1e-12))
            l10 = cp10 * inv_l00
            l20 = cp20 * inv_l00
            l30 = cp30 * inv_l00

            inv_l11 = 1.0 / tl.sqrt_rn(tl.maximum((cp11 + TAU) - l10 * l10, 1e-12))
            l21 = (cp21 - l20 * l10) * inv_l11
            l31 = (cp31 - l30 * l10) * inv_l11

            inv_l22 = 1.0 / tl.sqrt_rn(tl.maximum((cp22 + TAU) - l20 * l20 - l21 * l21, 1e-12))
            l32 = (cp32 - l30 * l20 - l31 * l21) * inv_l22

            inv_l33 = 1.0 / tl.sqrt_rn(tl.maximum((cp33 + TAU) - l30 * l30 - l31 * l31 - l32 * l32, 1e-12))

            for p in tl.static_range(K_PROPS):
                ka_off = (bth * K_PROPS + p) * A + a
                q0 = tl.load(QHat_ptr + ka_off * 4 + 0)
                q1 = tl.load(QHat_ptr + ka_off * 4 + 1)
                q2 = tl.load(QHat_ptr + ka_off * 4 + 2)
                q3 = tl.load(QHat_ptr + ka_off * 4 + 3)
                q_fin = ((q0 * 0.0) == 0.0) & ((q1 * 0.0) == 0.0) & ((q2 * 0.0) == 0.0) & ((q3 * 0.0) == 0.0)

                y0_s = q0 * inv_l00
                y1_s = (q1 - l10 * y0_s) * inv_l11
                y2_s = (q2 - l20 * y0_s - l21 * y1_s) * inv_l22
                y3_s = (q3 - l30 * y0_s - l31 * y1_s - l32 * y2_s) * inv_l33

                a3 = y3_s * inv_l33
                a2 = (y2_s - l32 * a3) * inv_l22
                a1 = (y1_s - l21 * a2 - l31 * a3) * inv_l11
                a0 = (y0_s - l10 * a1 - l20 * a2 - l30 * a3) * inv_l00
                a_fin = ((a0 * 0.0) == 0.0) & ((a1 * 0.0) == 0.0) & ((a2 * 0.0) == 0.0) & ((a3 * 0.0) == 0.0)

                y_slot = ep0 * a0[:, None] + ep1 * a1[:, None] + ep2 * a2[:, None] + ep3 * a3[:, None]
                e_fin = tl.sum(tl.where((y_slot * 0.0) == 0.0, 0, 1), axis=1) == 0
                solve_ok = q_fin & a_fin & e_fin
                y_slot = tl.where(solve_ok[:, None], y_slot, 0.0)
                u_slot = tl.where(
                    q_fin,
                    tl.where(solve_ok, TAU * (q0 * a0 + q1 * a1 + q2 * a2 + q3 * a3), q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3),
                    0.0,
                )

                r_i = tl.load(RRead_ptr + (bth * K_PROPS + p) * 8 + i)
                gy = tl.load(GradYRes_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)
                gu = tl.load(GradUBar_ptr + ka_off)

                gr = tl.sum(gy[None, :] * y_slot, axis=1) + gu * u_slot
                tl.store(GradR_ptr + ((bth * A + a) * K_PROPS + p) * 8 + i, gr)

                r_ok = tl.where(solve_ok, r_i, 0.0)
                gep0 += (r_ok * a0)[:, None] * gy[None, :]
                gep1 += (r_ok * a1)[:, None] * gy[None, :]
                gep2 += (r_ok * a2)[:, None] * gy[None, :]
                gep3 += (r_ok * a3)[:, None] * gy[None, :]

                ga0 = r_ok * (tl.sum(ep0 * gy[None, :], axis=1) + gu * TAU * q0)
                ga1 = r_ok * (tl.sum(ep1 * gy[None, :], axis=1) + gu * TAU * q1)
                ga2 = r_ok * (tl.sum(ep2 * gy[None, :], axis=1) + gu * TAU * q2)
                ga3 = r_ok * (tl.sum(ep3 * gy[None, :], axis=1) + gu * TAU * q3)

                by0 = ga0 * inv_l00
                by1 = (ga1 - l10 * by0) * inv_l11
                by2 = (ga2 - l20 * by0 - l21 * by1) * inv_l22
                by3 = (ga3 - l30 * by0 - l31 * by1 - l32 * by2) * inv_l33

                b3 = tl.where(solve_ok, by3 * inv_l33, 0.0)
                b2 = tl.where(solve_ok, (by2 - l32 * b3) * inv_l22, 0.0)
                b1 = tl.where(solve_ok, (by1 - l21 * b2 - l31 * b3) * inv_l11, 0.0)
                b0 = tl.where(solve_ok, (by0 - l10 * b1 - l20 * b2 - l30 * b3) * inv_l00, 0.0)

                gcp00 -= b0 * a0
                gcp10 -= 0.5 * (b1 * a0 + b0 * a1)
                gcp11 -= b1 * a1
                gcp20 -= 0.5 * (b2 * a0 + b0 * a2)
                gcp21 -= 0.5 * (b2 * a1 + b1 * a2)
                gcp22 -= b2 * a2
                gcp30 -= 0.5 * (b3 * a0 + b0 * a3)
                gcp31 -= 0.5 * (b3 * a1 + b1 * a3)
                gcp32 -= 0.5 * (b3 * a2 + b2 * a3)
                gcp33 -= b3 * a3

                gq0_d = tl.where(q_fin, tl.where(solve_ok, b0 + r_i * gu * TAU * a0, 2.0 * r_i * gu * q0), 0.0)
                gq1_d = tl.where(q_fin, tl.where(solve_ok, b1 + r_i * gu * TAU * a1, 2.0 * r_i * gu * q1), 0.0)
                gq2_d = tl.where(q_fin, tl.where(solve_ok, b2 + r_i * gu * TAU * a2, 2.0 * r_i * gu * q2), 0.0)
                gq3_d = tl.where(q_fin, tl.where(solve_ok, b3 + r_i * gu * TAU * a3, 2.0 * r_i * gu * q3), 0.0)
                tl.store(GradQHat_ptr + ka_off * 4 + 0, tl.sum(gq0_d, axis=0))
                tl.store(GradQHat_ptr + ka_off * 4 + 1, tl.sum(gq1_d, axis=0))
                tl.store(GradQHat_ptr + ka_off * 4 + 2, tl.sum(gq2_d, axis=0))
                tl.store(GradQHat_ptr + ka_off * 4 + 3, tl.sum(gq3_d, axis=0))

            glam = (
                gcp00 * c_rot00
                + gcp11 * c_rot11
                + gcp22 * c_rot22
                + gcp33 * c_rot33
                + 2.0
                * (
                    gcp10 * c_rot10
                    + gcp20 * c_rot20
                    + gcp21 * c_rot21
                    + gcp30 * c_rot30
                    + gcp31 * c_rot31
                    + gcp32 * c_rot32
                )
                + tl.sum(gep0 * e_rot0 + gep1 * e_rot1 + gep2 * e_rot2 + gep3 * e_rot3, axis=1)
            )
            tl.store(GradLam_ptr + (bth * 8 + i) * A + a, glam)

            grot00 = lam_raw * gcp00
            grot10 = lam_raw * gcp10
            grot11 = lam_raw * gcp11
            grot20 = lam_raw * gcp20
            grot21 = lam_raw * gcp21
            grot22 = lam_raw * gcp22
            grot30 = lam_raw * gcp30
            grot31 = lam_raw * gcp31
            grot32 = lam_raw * gcp32
            grot33 = lam_raw * gcp33
            grot_e0 = lam_raw[:, None] * gep0
            grot_e1 = lam_raw[:, None] * gep1
            grot_e2 = lam_raw[:, None] * gep2
            grot_e3 = lam_raw[:, None] * gep3

            if NEED_P_GRAD:
                gp = (
                    grot00[:, None] * cin00[None, :]
                    + grot11[:, None] * cin11[None, :]
                    + grot22[:, None] * cin22[None, :]
                    + grot33[:, None] * cin33[None, :]
                    + 2.0
                    * (
                        grot10[:, None] * cin10[None, :]
                        + grot20[:, None] * cin20[None, :]
                        + grot21[:, None] * cin21[None, :]
                        + grot30[:, None] * cin30[None, :]
                        + grot31[:, None] * cin31[None, :]
                        + grot32[:, None] * cin32[None, :]
                    )
                    + tl.sum(grot_e0[:, None, :] * ein0[None, :, :], axis=2)
                    + tl.sum(grot_e1[:, None, :] * ein1[None, :, :], axis=2)
                    + tl.sum(grot_e2[:, None, :] * ein2[None, :, :], axis=2)
                    + tl.sum(grot_e3[:, None, :] * ein3[None, :, :], axis=2)
                )
                tl.store(GradPPerA_ptr + (bth * A + a) * 64 + i[:, None] * 8 + k_idx[None, :], gp)

            gc00 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot00[:, None], axis=0))
            gc10 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot10[:, None], axis=0))
            gc11 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot11[:, None], axis=0))
            gc20 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot20[:, None], axis=0))
            gc21 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot21[:, None], axis=0))
            gc22 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot22[:, None], axis=0))
            gc30 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot30[:, None], axis=0))
            gc31 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot31[:, None], axis=0))
            gc32 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot32[:, None], axis=0))
            gc33 = tl.where(rst_flag, 0.0, tl.sum(P_t * grot33[:, None], axis=0))
            P_ge = P_t[:, :, None]
            ge0 = tl.where(rst_flag, 0.0, tl.sum(P_ge * grot_e0[:, None, :], axis=0))
            ge1 = tl.where(rst_flag, 0.0, tl.sum(P_ge * grot_e1[:, None, :], axis=0))
            ge2 = tl.where(rst_flag, 0.0, tl.sum(P_ge * grot_e2[:, None, :], axis=0))
            ge3 = tl.where(rst_flag, 0.0, tl.sum(P_ge * grot_e3[:, None, :], axis=0))

    tl.store(GradCInit_ptr + c_base + 0, gc00)
    tl.store(GradCInit_ptr + c_base + 1, gc10)
    tl.store(GradCInit_ptr + c_base + 2, gc20)
    tl.store(GradCInit_ptr + c_base + 3, gc30)
    tl.store(GradCInit_ptr + c_base + 4, gc10)
    tl.store(GradCInit_ptr + c_base + 5, gc11)
    tl.store(GradCInit_ptr + c_base + 6, gc21)
    tl.store(GradCInit_ptr + c_base + 7, gc31)
    tl.store(GradCInit_ptr + c_base + 8, gc20)
    tl.store(GradCInit_ptr + c_base + 9, gc21)
    tl.store(GradCInit_ptr + c_base + 10, gc22)
    tl.store(GradCInit_ptr + c_base + 11, gc32)
    tl.store(GradCInit_ptr + c_base + 12, gc30)
    tl.store(GradCInit_ptr + c_base + 13, gc31)
    tl.store(GradCInit_ptr + c_base + 14, gc32)
    tl.store(GradCInit_ptr + c_base + 15, gc33)

    tl.store(GradEInit_ptr + e_base + 0, ge0, mask=m_mask[None, :])
    tl.store(GradEInit_ptr + e_base + 1, ge1, mask=m_mask[None, :])
    tl.store(GradEInit_ptr + e_base + 2, ge2, mask=m_mask[None, :])
    tl.store(GradEInit_ptr + e_base + 3, ge3, mask=m_mask[None, :])


class _TritonCELModeSBA4Fn(torch.autograd.Function):
    """Fused 4x4 SPD Cholesky + O(CHUNK) L2-scratch register-resident Triton kernel for b_a=4 Mode S."""

    @staticmethod
    def forward(
        ctx: Any,
        P_soft: torch.Tensor,      # [B, T, H, 8, 8]
        lam: torch.Tensor,         # [B, T, H, 8, A]
        omega: torch.Tensor,       # [B, T, H, 8, A, K]
        k_hat: torch.Tensor,       # [B, T, H, K, A, 4]
        dv_err: torch.Tensor,      # [B, T, H, K, A, m_a]
        q_hat: torch.Tensor,       # [B, T, H, K, A, 4]
        r_read: torch.Tensor,      # [B, T, H, K, 8]
        C_init: torch.Tensor,      # [B, H, 8, A, 4, 4]
        E_init: torch.Tensor,      # [B, H, 8, A, m_a, 4]
        reset: torch.Tensor,       # [B, T]
        tau: float,
        C_anchor: torch.Tensor | None = None,
        E_anchor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, J, A, K = omega.shape
        m_a = E_init.shape[-2]
        M_PAD = 4 if m_a <= 4 else 8
        CHUNK = 16
        assert J == 8 and k_hat.shape[-1] == 4 and m_a <= M_PAD

        N_BHA = B * H * A
        dev = lam.device
        blocks = (T + CHUNK - 1) // CHUNK

        p_f = P_soft.contiguous()
        lam_f = lam.contiguous()
        om_f = omega.contiguous()
        k_f = k_hat.contiguous()
        dv_f = dv_err.contiguous()
        q_f = q_hat.contiguous()
        r_f = r_read.contiguous()
        ci_f = C_init.contiguous()
        ei_f = E_init.contiguous()
        rst_f = reset.to(torch.float32).contiguous()

        has_anchor = (C_anchor is not None) and (E_anchor is not None)
        if has_anchor:
            ca_f = C_anchor.contiguous()
            ea_f = E_anchor.contiguous()
        else:
            ca_f = lam_f.new_empty(0)
            ea_f = lam_f.new_empty(0)

        y_res = torch.empty((B, T, H, K, A, m_a), dtype=torch.float32, device=dev)
        u_bar = torch.empty((B, T, H, K, A), dtype=torch.float32, device=dev)
        C_last = torch.empty((B, H, 8, A, 4, 4), dtype=torch.float32, device=dev)
        E_last = torch.empty((B, H, 8, A, m_a, 4), dtype=torch.float32, device=dev)

        need_grad = any(ctx.needs_input_grad)
        if need_grad:
            z_bound_c = torch.empty((N_BHA, blocks, 8, 10), dtype=torch.float32, device=dev)
            z_bound_e = torch.empty((N_BHA, blocks, 8, M_PAD, 4), dtype=torch.float32, device=dev)
        else:
            z_bound_c = lam_f.new_empty(0)
            z_bound_e = lam_f.new_empty(0)

        _cel_mode_s_ba4_fwd_kernel[(N_BHA,)](
            ca_f, ea_f, ci_f, ei_f, p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f,
            y_res, u_bar, C_last, E_last, z_bound_c, z_bound_e,
            T=T, H=H, A=A, M_A=m_a, M_PAD=M_PAD, K_PROPS=K, TAU=float(tau), CHUNK=CHUNK,
            SAVE_HIST=need_grad, HAS_ANCHOR=has_anchor,
            num_warps=1,
        )

        ctx.meta = (B, T, H, A, m_a, M_PAD, K, float(tau), CHUNK, has_anchor)
        ctx.save_for_backward(ca_f, ea_f, p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f, z_bound_c, z_bound_e)
        return y_res, u_bar, C_last, E_last

    @staticmethod
    def backward(
        ctx: Any,
        grad_y_res: torch.Tensor | None,
        grad_u_bar: torch.Tensor | None,
        grad_C_last: torch.Tensor | None,
        grad_E_last: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        B, T, H, A, m_a, M_PAD, K, tau, CHUNK, has_anchor = ctx.meta
        ca_f, ea_f, p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f, z_bound_c, z_bound_e = ctx.saved_tensors
        N_BHA = B * H * A
        dev = lam_f.device

        gy_f = torch.zeros((B, T, H, K, A, m_a), dtype=torch.float32, device=dev) if grad_y_res is None else grad_y_res.contiguous()
        gu_f = torch.zeros((B, T, H, K, A), dtype=torch.float32, device=dev) if grad_u_bar is None else grad_u_bar.contiguous()
        gcl_f = torch.zeros((B, H, 8, A, 4, 4), dtype=torch.float32, device=dev) if grad_C_last is None else grad_C_last.contiguous()
        gel_f = torch.zeros((B, H, 8, A, m_a, 4), dtype=torch.float32, device=dev) if grad_E_last is None else grad_E_last.contiguous()

        need_p_grad = ctx.needs_input_grad[0]
        gp_per_a = torch.empty((B, T, H, A, 8, 8), dtype=torch.float32, device=dev) if need_p_grad else p_f.new_empty(0)
        grad_lam = torch.empty_like(lam_f)
        grad_om = torch.empty_like(om_f)
        grad_k = torch.empty_like(k_f)
        grad_dv = torch.empty_like(dv_f)
        grad_q = torch.empty_like(q_f)
        gr_per_a = torch.empty((B, T, H, A, K, 8), dtype=torch.float32, device=dev)
        grad_ci = torch.empty((B, H, 8, A, 4, 4), dtype=torch.float32, device=dev)
        grad_ei = torch.empty((B, H, 8, A, m_a, 4), dtype=torch.float32, device=dev)

        scratch_c = torch.empty((N_BHA, CHUNK, 8, 10), dtype=torch.float32, device=dev)
        scratch_e = torch.empty((N_BHA, CHUNK, 8, M_PAD, 4), dtype=torch.float32, device=dev)

        _cel_mode_s_ba4_bwd_kernel[(N_BHA,)](
            ca_f, ea_f, p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f,
            z_bound_c, z_bound_e, scratch_c, scratch_e,
            gy_f, gu_f, gcl_f, gel_f,
            gp_per_a, grad_lam, grad_om, grad_k, grad_dv, grad_q, gr_per_a, grad_ci, grad_ei,
            T=T, H=H, A=A, M_A=m_a, M_PAD=M_PAD, K_PROPS=K, TAU=tau, CHUNK=CHUNK,
            NEED_P_GRAD=need_p_grad, HAS_ANCHOR=has_anchor,
            num_warps=1,
        )

        grad_P = gp_per_a.sum(dim=3) if need_p_grad else None
        grad_r = gr_per_a.sum(dim=3)
        return grad_P, grad_lam, grad_om, grad_k, grad_dv, grad_q, grad_r, grad_ci, grad_ei, None, None, None, None


# Symmetric C stores the lower triangle in row order. Each off-diagonal
# adjoint is the average of its two dense entries. Transport applies the same
# slot operator to every entry; contractions into scalar inputs count both.

@triton.jit
def _cel_ba4_zero_state(M_PAD: tl.constexpr):
    c = tl.zeros((8,), tl.float32)
    e = tl.zeros((8, M_PAD), tl.float32)
    return (c, c, c, c, c, c, c, c, c, c), (e, e, e, e)


@triton.jit
def _cel_ba4_clear_state(c, e, reset):
    out_c = ()
    out_e = ()
    for entry in tl.static_range(10):
        out_c += (tl.where(reset, 0.0, c[entry]),)
    for col in tl.static_range(4):
        out_e += (tl.where(reset, 0.0, e[col]),)
    return out_c, out_e


@triton.jit
def _cel_ba4_add_state(c, e, dc, de):
    out_c = ()
    out_e = ()
    for entry in tl.static_range(10):
        out_c += (c[entry] + dc[entry],)
    for col in tl.static_range(4):
        out_e += (e[col] + de[col],)
    return out_c, out_e


@triton.jit
def _cel_ba4_transport(matrix, c, e):
    out_c = ()
    out_e = ()
    for entry in tl.static_range(10):
        out_c += (tl.sum(matrix * c[entry][None, :], axis=1),)
    for col in tl.static_range(4):
        out_e += (tl.sum(matrix[:, :, None] * e[col][None, :, :], axis=1),)
    return out_c, out_e


@triton.jit
def _cel_ba4_load_packed(C_ptr, E_ptr, index, i, m, M_PAD: tl.constexpr, M_A: tl.constexpr):
    c_base = index * 80 + i * 10
    e_base = ((index * 8 + i[:, None]) * M_PAD + m[None, :]) * 4
    c = ()
    e = ()
    for entry in tl.static_range(10):
        c += (tl.load(C_ptr + c_base + entry),)
    for col in tl.static_range(4):
        e += (tl.load(E_ptr + e_base + col, mask=m[None, :] < M_A, other=0.0),)
    return c, e


@triton.jit
def _cel_ba4_store_packed(C_ptr, E_ptr, index, i, m, c, e, M_PAD: tl.constexpr, M_A: tl.constexpr):
    c_base = index * 80 + i * 10
    e_base = ((index * 8 + i[:, None]) * M_PAD + m[None, :]) * 4
    for entry in tl.static_range(10):
        tl.store(C_ptr + c_base + entry, c[entry])
    for col in tl.static_range(4):
        tl.store(E_ptr + e_base + col, e[col], mask=m[None, :] < M_A)


@triton.jit
def _cel_ba4_load_dense(C_ptr, E_ptr, bh, a, i, m, A: tl.constexpr, M_A: tl.constexpr):
    c_base = ((bh * 8 + i) * A + a) * 16
    e_base = (((bh * 8 + i[:, None]) * A + a) * M_A + m[None, :]) * 4
    c = ()
    e = ()
    for row in tl.static_range(4):
        for col in tl.static_range(row + 1):
            lo = tl.load(C_ptr + c_base + 4 * row + col)
            if row != col:
                hi = tl.load(C_ptr + c_base + 4 * col + row)
                lo = 0.5 * (lo + hi)
            c += (lo,)
    for col in tl.static_range(4):
        e += (tl.load(E_ptr + e_base + col, mask=m[None, :] < M_A, other=0.0),)
    return c, e


@triton.jit
def _cel_ba4_store_dense(C_ptr, E_ptr, bh, a, i, m, c, e, A: tl.constexpr, M_A: tl.constexpr):
    c_base = ((bh * 8 + i) * A + a) * 16
    e_base = (((bh * 8 + i[:, None]) * A + a) * M_A + m[None, :]) * 4
    for row in tl.static_range(4):
        for col in tl.static_range(row + 1):
            value = c[row * (row + 1) // 2 + col]
            tl.store(C_ptr + c_base + 4 * row + col, value)
            if row != col:
                tl.store(C_ptr + c_base + 4 * col + row, value)
    for col in tl.static_range(4):
        tl.store(E_ptr + e_base + col, e[col], mask=m[None, :] < M_A)


@triton.jit
def _cel_ba4_write(
    Omega_ptr, KHat_ptr, DvErr_ptr, bth, a, i, m,
    A: tl.constexpr, M_A: tl.constexpr, M_PAD: tl.constexpr, K_PROPS: tl.constexpr,
):
    m_mask = m < M_A
    dc00 = tl.zeros([8], dtype=tl.float32)
    dc10 = tl.zeros([8], dtype=tl.float32)
    dc11 = tl.zeros([8], dtype=tl.float32)
    dc20 = tl.zeros([8], dtype=tl.float32)
    dc21 = tl.zeros([8], dtype=tl.float32)
    dc22 = tl.zeros([8], dtype=tl.float32)
    dc30 = tl.zeros([8], dtype=tl.float32)
    dc31 = tl.zeros([8], dtype=tl.float32)
    dc32 = tl.zeros([8], dtype=tl.float32)
    dc33 = tl.zeros([8], dtype=tl.float32)
    de0 = tl.zeros([8, M_PAD], dtype=tl.float32)
    de1 = tl.zeros([8, M_PAD], dtype=tl.float32)
    de2 = tl.zeros([8, M_PAD], dtype=tl.float32)
    de3 = tl.zeros([8, M_PAD], dtype=tl.float32)

    for p in tl.static_range(K_PROPS):
        om = tl.load(Omega_ptr + ((bth * 8 + i) * A + a) * K_PROPS + p)
        ka_off = (bth * K_PROPS + p) * A + a
        k0 = tl.load(KHat_ptr + ka_off * 4 + 0)
        k1 = tl.load(KHat_ptr + ka_off * 4 + 1)
        k2 = tl.load(KHat_ptr + ka_off * 4 + 2)
        k3 = tl.load(KHat_ptr + ka_off * 4 + 3)
        dv = tl.load(DvErr_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)

        dc00 += om * (k0 * k0)
        dc10 += om * (k1 * k0)
        dc11 += om * (k1 * k1)
        dc20 += om * (k2 * k0)
        dc21 += om * (k2 * k1)
        dc22 += om * (k2 * k2)
        dc30 += om * (k3 * k0)
        dc31 += om * (k3 * k1)
        dc32 += om * (k3 * k2)
        dc33 += om * (k3 * k3)
        de0 += (om * k0)[:, None] * dv[None, :]
        de1 += (om * k1)[:, None] * dv[None, :]
        de2 += (om * k2)[:, None] * dv[None, :]
        de3 += (om * k3)[:, None] * dv[None, :]

    w_ok_c = (
        ((dc00 * 0.0) == 0.0)
        & ((dc10 * 0.0) == 0.0)
        & ((dc11 * 0.0) == 0.0)
        & ((dc20 * 0.0) == 0.0)
        & ((dc21 * 0.0) == 0.0)
        & ((dc22 * 0.0) == 0.0)
        & ((dc30 * 0.0) == 0.0)
        & ((dc31 * 0.0) == 0.0)
        & ((dc32 * 0.0) == 0.0)
        & ((dc33 * 0.0) == 0.0)
    )
    w_ok_e = (
        tl.sum(
            tl.where(
                ((de0 * 0.0) == 0.0) & ((de1 * 0.0) == 0.0) & ((de2 * 0.0) == 0.0) & ((de3 * 0.0) == 0.0),
                0,
                1,
            ),
            axis=1,
        )
        == 0
    )
    w_ok = w_ok_c & w_ok_e
    dc = (dc00, dc10, dc11, dc20, dc21, dc22, dc30, dc31, dc32, dc33)
    de = (de0, de1, de2, de3)
    return dc, de, w_ok


@triton.jit
def _cel_ba4_advance(C, E, matrix, dc, de, w_ok, reset):
    cin, ein = _cel_ba4_clear_state(C, E, reset)
    cp, ep = _cel_ba4_transport(matrix, cin, ein)
    dc = (tl.where(w_ok, dc[0], 0.0), tl.where(w_ok, dc[1], 0.0), tl.where(w_ok, dc[2], 0.0),
          tl.where(w_ok, dc[3], 0.0), tl.where(w_ok, dc[4], 0.0), tl.where(w_ok, dc[5], 0.0),
          tl.where(w_ok, dc[6], 0.0), tl.where(w_ok, dc[7], 0.0), tl.where(w_ok, dc[8], 0.0),
          tl.where(w_ok, dc[9], 0.0))
    de = (tl.where(w_ok[:, None], de[0], 0.0), tl.where(w_ok[:, None], de[1], 0.0),
          tl.where(w_ok[:, None], de[2], 0.0), tl.where(w_ok[:, None], de[3], 0.0))
    c, e = _cel_ba4_add_state(cp, ep, dc, de)
    return c, e, cin, ein, cp, ep


@triton.jit
def _cel_ba4_tick(P_ptr, Lam_ptr, Reset_ptr, t, b, h, a, i, T, H: tl.constexpr, A: tl.constexpr):
    bth = (b * T + t) * H + h
    rst = tl.load(Reset_ptr + b * T + t) > 0.5
    lam = tl.load(Lam_ptr + (bth * 8 + i) * A + a)
    p = tl.load(P_ptr + bth * 64 + i[:, None] * 8 + i[None, :])
    return bth, rst, lam, p

@triton.jit
def _cel_ba4_cholesky(cp, TAU: tl.constexpr):
    cp00, cp10, cp11, cp20, cp21, cp22, cp30, cp31, cp32, cp33 = cp
    inv_l00 = 1.0 / tl.sqrt_rn(tl.maximum(cp00 + TAU, 1e-12))
    l10 = cp10 * inv_l00
    l20 = cp20 * inv_l00
    l30 = cp30 * inv_l00

    inv_l11 = 1.0 / tl.sqrt_rn(tl.maximum((cp11 + TAU) - l10 * l10, 1e-12))
    l21 = (cp21 - l20 * l10) * inv_l11
    l31 = (cp31 - l30 * l10) * inv_l11

    inv_l22 = 1.0 / tl.sqrt_rn(tl.maximum((cp22 + TAU) - l20 * l20 - l21 * l21, 1e-12))
    l32 = (cp32 - l30 * l20 - l31 * l21) * inv_l22

    inv_l33 = 1.0 / tl.sqrt_rn(tl.maximum((cp33 + TAU) - l30 * l30 - l31 * l31 - l32 * l32, 1e-12))
    return inv_l00, l10, l20, l30, inv_l11, l21, l31, inv_l22, l32, inv_l33


@triton.jit
def _cel_ba4_solve(q0, q1, q2, q3, factor):
    inv_l00, l10, l20, l30, inv_l11, l21, l31, inv_l22, l32, inv_l33 = factor
    y0_s = q0 * inv_l00
    y1_s = (q1 - l10 * y0_s) * inv_l11
    y2_s = (q2 - l20 * y0_s - l21 * y1_s) * inv_l22
    y3_s = (q3 - l30 * y0_s - l31 * y1_s - l32 * y2_s) * inv_l33

    a3 = y3_s * inv_l33
    a2 = (y2_s - l32 * a3) * inv_l22
    a1 = (y1_s - l21 * a2 - l31 * a3) * inv_l11
    a0 = (y0_s - l10 * a1 - l20 * a2 - l30 * a3) * inv_l00
    return a0, a1, a2, a3


@triton.jit
def _cel_ba4_read_fwd(
    QHat_ptr, RRead_ptr, YRes_ptr, UBar_ptr, bth, a, i, m, cp, ep,
    A: tl.constexpr, M_A: tl.constexpr, K_PROPS: tl.constexpr, TAU: tl.constexpr,
):
    m_mask = m < M_A
    ep0, ep1, ep2, ep3 = ep
    factor = _cel_ba4_cholesky(cp, TAU)
    for p in tl.static_range(K_PROPS):
        ka_off = (bth * K_PROPS + p) * A + a
        q0 = tl.load(QHat_ptr + ka_off * 4 + 0)
        q1 = tl.load(QHat_ptr + ka_off * 4 + 1)
        q2 = tl.load(QHat_ptr + ka_off * 4 + 2)
        q3 = tl.load(QHat_ptr + ka_off * 4 + 3)
        q_fin = ((q0 * 0.0) == 0.0) & ((q1 * 0.0) == 0.0) & ((q2 * 0.0) == 0.0) & ((q3 * 0.0) == 0.0)
        q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3

        a0, a1, a2, a3 = _cel_ba4_solve(q0, q1, q2, q3, factor)
        a_fin = ((a0 * 0.0) == 0.0) & ((a1 * 0.0) == 0.0) & ((a2 * 0.0) == 0.0) & ((a3 * 0.0) == 0.0)

        y_slot = ep0 * a0[:, None] + ep1 * a1[:, None] + ep2 * a2[:, None] + ep3 * a3[:, None]
        e_fin = tl.sum(tl.where((y_slot * 0.0) == 0.0, 0, 1), axis=1) == 0
        solve_ok = q_fin & a_fin & e_fin

        y_slot = tl.where(solve_ok[:, None], y_slot, 0.0)
        u_slot = tl.where(
            q_fin,
            tl.where(solve_ok, TAU * (q0 * a0 + q1 * a1 + q2 * a2 + q3 * a3), q_sq),
            0.0,
        )

        r_i = tl.load(RRead_ptr + (bth * K_PROPS + p) * 8 + i)
        y_res = tl.sum(r_i[:, None] * y_slot, axis=0)
        u_bar = tl.sum(r_i * u_slot, axis=0)

        tl.store(YRes_ptr + ka_off * M_A + m, y_res, mask=m_mask)
        tl.store(UBar_ptr + ka_off, u_bar)


@triton.jit
def _cel_ba4_read_bwd(
    QHat_ptr, RRead_ptr, GradYRes_ptr, GradUBar_ptr, GradQHat_ptr, GradR_ptr,
    bth, a, i, m, cp, ep, A: tl.constexpr, M_A: tl.constexpr, K_PROPS: tl.constexpr, TAU: tl.constexpr,
):
    m_mask = m < M_A
    ep0, ep1, ep2, ep3 = ep
    c_zero = tl.zeros((8,), tl.float32)
    e_zero = tl.zeros_like(ep0)
    gcp00, gcp10, gcp11, gcp20, gcp21, gcp22, gcp30, gcp31, gcp32, gcp33 = (c_zero,) * 10
    gep0, gep1, gep2, gep3 = (e_zero,) * 4
    factor = _cel_ba4_cholesky(cp, TAU)
    for p in tl.static_range(K_PROPS):
        ka_off = (bth * K_PROPS + p) * A + a
        q0 = tl.load(QHat_ptr + ka_off * 4 + 0)
        q1 = tl.load(QHat_ptr + ka_off * 4 + 1)
        q2 = tl.load(QHat_ptr + ka_off * 4 + 2)
        q3 = tl.load(QHat_ptr + ka_off * 4 + 3)
        q_fin = ((q0 * 0.0) == 0.0) & ((q1 * 0.0) == 0.0) & ((q2 * 0.0) == 0.0) & ((q3 * 0.0) == 0.0)

        a0, a1, a2, a3 = _cel_ba4_solve(q0, q1, q2, q3, factor)
        a_fin = ((a0 * 0.0) == 0.0) & ((a1 * 0.0) == 0.0) & ((a2 * 0.0) == 0.0) & ((a3 * 0.0) == 0.0)

        y_slot = ep0 * a0[:, None] + ep1 * a1[:, None] + ep2 * a2[:, None] + ep3 * a3[:, None]
        e_fin = tl.sum(tl.where((y_slot * 0.0) == 0.0, 0, 1), axis=1) == 0
        solve_ok = q_fin & a_fin & e_fin
        y_slot = tl.where(solve_ok[:, None], y_slot, 0.0)
        u_slot = tl.where(
            q_fin,
            tl.where(solve_ok, TAU * (q0 * a0 + q1 * a1 + q2 * a2 + q3 * a3), q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3),
            0.0,
        )

        r_i = tl.load(RRead_ptr + (bth * K_PROPS + p) * 8 + i)
        gy = tl.load(GradYRes_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)
        gu = tl.load(GradUBar_ptr + ka_off)

        gr = tl.sum(gy[None, :] * y_slot, axis=1) + gu * u_slot
        tl.store(GradR_ptr + ((bth * A + a) * K_PROPS + p) * 8 + i, gr)

        r_ok = tl.where(solve_ok, r_i, 0.0)
        gep0 += (r_ok * tl.where(solve_ok, a0, 0.0))[:, None] * gy[None, :]
        gep1 += (r_ok * tl.where(solve_ok, a1, 0.0))[:, None] * gy[None, :]
        gep2 += (r_ok * tl.where(solve_ok, a2, 0.0))[:, None] * gy[None, :]
        gep3 += (r_ok * tl.where(solve_ok, a3, 0.0))[:, None] * gy[None, :]

        ga0 = r_ok * (tl.sum(ep0 * gy[None, :], axis=1) + gu * TAU * q0)
        ga1 = r_ok * (tl.sum(ep1 * gy[None, :], axis=1) + gu * TAU * q1)
        ga2 = r_ok * (tl.sum(ep2 * gy[None, :], axis=1) + gu * TAU * q2)
        ga3 = r_ok * (tl.sum(ep3 * gy[None, :], axis=1) + gu * TAU * q3)

        b0, b1, b2, b3 = _cel_ba4_solve(ga0, ga1, ga2, ga3, factor)
        b0 = tl.where(solve_ok, b0, 0.0)
        b1 = tl.where(solve_ok, b1, 0.0)
        b2 = tl.where(solve_ok, b2, 0.0)
        b3 = tl.where(solve_ok, b3, 0.0)
        a0 = tl.where(solve_ok, a0, 0.0)
        a1 = tl.where(solve_ok, a1, 0.0)
        a2 = tl.where(solve_ok, a2, 0.0)
        a3 = tl.where(solve_ok, a3, 0.0)

        gcp00 -= b0 * a0
        gcp10 -= 0.5 * (b1 * a0 + b0 * a1)
        gcp11 -= b1 * a1
        gcp20 -= 0.5 * (b2 * a0 + b0 * a2)
        gcp21 -= 0.5 * (b2 * a1 + b1 * a2)
        gcp22 -= b2 * a2
        gcp30 -= 0.5 * (b3 * a0 + b0 * a3)
        gcp31 -= 0.5 * (b3 * a1 + b1 * a3)
        gcp32 -= 0.5 * (b3 * a2 + b2 * a3)
        gcp33 -= b3 * a3

        gq0_d = tl.where(q_fin, tl.where(solve_ok, b0 + r_i * gu * TAU * a0, 2.0 * r_i * gu * q0), 0.0)
        gq1_d = tl.where(q_fin, tl.where(solve_ok, b1 + r_i * gu * TAU * a1, 2.0 * r_i * gu * q1), 0.0)
        gq2_d = tl.where(q_fin, tl.where(solve_ok, b2 + r_i * gu * TAU * a2, 2.0 * r_i * gu * q2), 0.0)
        gq3_d = tl.where(q_fin, tl.where(solve_ok, b3 + r_i * gu * TAU * a3, 2.0 * r_i * gu * q3), 0.0)
        tl.store(GradQHat_ptr + ka_off * 4 + 0, tl.sum(gq0_d, axis=0))
        tl.store(GradQHat_ptr + ka_off * 4 + 1, tl.sum(gq1_d, axis=0))
        tl.store(GradQHat_ptr + ka_off * 4 + 2, tl.sum(gq2_d, axis=0))
        tl.store(GradQHat_ptr + ka_off * 4 + 3, tl.sum(gq3_d, axis=0))
    return (gcp00, gcp10, gcp11, gcp20, gcp21, gcp22, gcp30, gcp31, gcp32, gcp33), (gep0, gep1, gep2, gep3)

@triton.jit
def _cel_ba4_par_fwd1_kernel(
    P_ptr, Lam_ptr, Omega_ptr, KHat_ptr, DvErr_ptr, Reset_ptr,
    AChunk_ptr, BCChunk_ptr, BEChunk_ptr, ResetChunk_ptr, T, N_CHUNKS,
    H: tl.constexpr, A: tl.constexpr, M_A: tl.constexpr, M_PAD: tl.constexpr,
    K_PROPS: tl.constexpr, CHUNK: tl.constexpr,
):
    # Summarize each chunk as Z_end = A_chunk @ Z_start + B_chunk.
    pid, chunk = tl.program_id(0), tl.program_id(1)
    bh, a = pid // A, pid % A
    b, h = bh // H, bh % H
    i, m = tl.arange(0, 8), tl.arange(0, M_PAD)
    mat_offset = i[:, None] * 8 + i[None, :]
    chunk_mat = (i[:, None] == i[None, :]).to(tl.float32)
    c, e = _cel_ba4_zero_state(M_PAD)
    any_reset = False
    start = chunk * CHUNK
    for t in range(start, tl.minimum(start + CHUNK, T)):
        bth, rst, lam, p = _cel_ba4_tick(P_ptr, Lam_ptr, Reset_ptr, t, b, h, a, i, T, H, A)
        matrix = lam[:, None] * p
        chunk_in = tl.where(rst, 0.0, chunk_mat)
        chunk_mat = tl.sum(matrix[:, :, None] * chunk_in[None, :, :], axis=1)
        dc, de, w_ok = _cel_ba4_write(Omega_ptr, KHat_ptr, DvErr_ptr, bth, a, i, m, A, M_A, M_PAD, K_PROPS)
        c, e, _, _, _, _ = _cel_ba4_advance(c, e, matrix, dc, de, w_ok, rst)
        any_reset = any_reset | rst
    index = pid * N_CHUNKS + chunk
    tl.store(AChunk_ptr + index * 64 + mat_offset, chunk_mat)
    tl.store(ResetChunk_ptr + index, any_reset)
    _cel_ba4_store_packed(BCChunk_ptr, BEChunk_ptr, index, i, m, c, e, M_PAD, M_A)


@triton.jit
def _cel_ba4_par_fwd2_kernel(
    CInit_ptr, EInit_ptr, AChunk_ptr, BCChunk_ptr, BEChunk_ptr, ResetChunk_ptr,
    ZCInit_ptr, ZEInit_ptr, CLast_ptr, ELast_ptr, N_CHUNKS,
    A: tl.constexpr, M_A: tl.constexpr, M_PAD: tl.constexpr,
):
    # Resolve each chunk's true initial state and the dense final state.
    pid = tl.program_id(0)
    bh, a = pid // A, pid % A
    i, m = tl.arange(0, 8), tl.arange(0, M_PAD)
    mat_offset = i[:, None] * 8 + i[None, :]
    c, e = _cel_ba4_load_dense(CInit_ptr, EInit_ptr, bh, a, i, m, A, M_A)
    for chunk in range(N_CHUNKS):
        index = pid * N_CHUNKS + chunk
        _cel_ba4_store_packed(ZCInit_ptr, ZEInit_ptr, index, i, m, c, e, M_PAD, M_A)
        matrix = tl.load(AChunk_ptr + index * 64 + mat_offset)
        bc, be = _cel_ba4_load_packed(BCChunk_ptr, BEChunk_ptr, index, i, m, M_PAD, M_A)
        c, e = _cel_ba4_clear_state(c, e, tl.load(ResetChunk_ptr + index))
        cp, ep = _cel_ba4_transport(matrix, c, e)
        c, e = _cel_ba4_add_state(cp, ep, bc, be)
    _cel_ba4_store_dense(CLast_ptr, ELast_ptr, bh, a, i, m, c, e, A, M_A)


@triton.jit
def _cel_ba4_par_fwd3_kernel(
    ZCInit_ptr, ZEInit_ptr, P_ptr, Lam_ptr, Omega_ptr, KHat_ptr, DvErr_ptr,
    QHat_ptr, RRead_ptr, Reset_ptr, YRes_ptr, UBar_ptr, T, N_CHUNKS,
    H: tl.constexpr, A: tl.constexpr, M_A: tl.constexpr, M_PAD: tl.constexpr,
    K_PROPS: tl.constexpr, TAU: tl.constexpr, CHUNK: tl.constexpr,
):
    pid, chunk = tl.program_id(0), tl.program_id(1)
    bh, a = pid // A, pid % A
    b, h = bh // H, bh % H
    i, m = tl.arange(0, 8), tl.arange(0, M_PAD)
    c, e = _cel_ba4_load_packed(ZCInit_ptr, ZEInit_ptr, pid * N_CHUNKS + chunk, i, m, M_PAD, M_A)
    start = chunk * CHUNK
    for t in range(start, tl.minimum(start + CHUNK, T)):
        bth, rst, lam, p = _cel_ba4_tick(P_ptr, Lam_ptr, Reset_ptr, t, b, h, a, i, T, H, A)
        dc, de, w_ok = _cel_ba4_write(Omega_ptr, KHat_ptr, DvErr_ptr, bth, a, i, m, A, M_A, M_PAD, K_PROPS)
        c, e, _, _, cp, ep = _cel_ba4_advance(c, e, lam[:, None] * p, dc, de, w_ok, rst)
        _cel_ba4_read_fwd(QHat_ptr, RRead_ptr, YRes_ptr, UBar_ptr, bth, a, i, m, cp, ep, A, M_A, K_PROPS, TAU)


@triton.jit
def _cel_ba4_par_bwd1_kernel(
    ZCInit_ptr, ZEInit_ptr, P_ptr, Lam_ptr, Omega_ptr, KHat_ptr, DvErr_ptr, QHat_ptr, RRead_ptr, Reset_ptr,
    GradYRes_ptr, GradUBar_ptr, GradQHat_ptr, GradR_ptr,
    CinC_ptr, CinE_ptr, GReadC_ptr, GReadE_ptr, RCChunk_ptr, REChunk_ptr, T, N_CHUNKS,
    H: tl.constexpr, A: tl.constexpr, M_A: tl.constexpr, M_PAD: tl.constexpr,
    K_PROPS: tl.constexpr, TAU: tl.constexpr, CHUNK: tl.constexpr,
):
    # Replay the read points and compute their adjoints and chunk-local boundary contributions.
    pid, chunk = tl.program_id(0), tl.program_id(1)
    bh, a = pid // A, pid % A
    b, h = bh // H, bh % H
    i, m = tl.arange(0, 8), tl.arange(0, M_PAD)
    index = pid * N_CHUNKS + chunk
    c, e = _cel_ba4_load_packed(ZCInit_ptr, ZEInit_ptr, index, i, m, M_PAD, M_A)
    start = chunk * CHUNK
    stop = tl.minimum(start + CHUNK, T)
    for t in range(start, stop):
        bth, rst, lam, p = _cel_ba4_tick(P_ptr, Lam_ptr, Reset_ptr, t, b, h, a, i, T, H, A)
        dc, de, w_ok = _cel_ba4_write(Omega_ptr, KHat_ptr, DvErr_ptr, bth, a, i, m, A, M_A, M_PAD, K_PROPS)
        c, e, cin, ein, cp, ep = _cel_ba4_advance(c, e, lam[:, None] * p, dc, de, w_ok, rst)
        rc, re = _cel_ba4_read_bwd(
            QHat_ptr, RRead_ptr, GradYRes_ptr, GradUBar_ptr, GradQHat_ptr, GradR_ptr,
            bth, a, i, m, cp, ep, A, M_A, K_PROPS, TAU,
        )
        _cel_ba4_store_packed(CinC_ptr, CinE_ptr, pid * T + t, i, m, cin, ein, M_PAD, M_A)
        _cel_ba4_store_packed(GReadC_ptr, GReadE_ptr, pid * T + t, i, m, rc, re, M_PAD, M_A)

    gc, ge = _cel_ba4_zero_state(M_PAD)
    for step in range(stop - start):
        t = stop - 1 - step
        _, rst, lam, p = _cel_ba4_tick(P_ptr, Lam_ptr, Reset_ptr, t, b, h, a, i, T, H, A)
        rc, re = _cel_ba4_load_packed(GReadC_ptr, GReadE_ptr, pid * T + t, i, m, M_PAD, M_A)
        gcp, gep = _cel_ba4_add_state(gc, ge, rc, re)
        gc, ge = _cel_ba4_transport(tl.trans(lam[:, None] * p), gcp, gep)
        gc, ge = _cel_ba4_clear_state(gc, ge, rst)
    _cel_ba4_store_packed(RCChunk_ptr, REChunk_ptr, index, i, m, gc, ge, M_PAD, M_A)


@triton.jit
def _cel_ba4_par_bwd2_kernel(
    GradCLast_ptr, GradELast_ptr, AChunk_ptr, ResetChunk_ptr, RCChunk_ptr, REChunk_ptr,
    GCEnd_ptr, GEEnd_ptr, GradCInit_ptr, GradEInit_ptr, N_CHUNKS,
    A: tl.constexpr, M_A: tl.constexpr, M_PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    bh, a = pid // A, pid % A
    i, m = tl.arange(0, 8), tl.arange(0, M_PAD)
    mat_offset = i[:, None] * 8 + i[None, :]
    gc, ge = _cel_ba4_load_dense(GradCLast_ptr, GradELast_ptr, bh, a, i, m, A, M_A)
    for step in range(N_CHUNKS):
        index = pid * N_CHUNKS + N_CHUNKS - 1 - step
        _cel_ba4_store_packed(GCEnd_ptr, GEEnd_ptr, index, i, m, gc, ge, M_PAD, M_A)
        matrix = tl.load(AChunk_ptr + index * 64 + mat_offset)
        rc, re = _cel_ba4_load_packed(RCChunk_ptr, REChunk_ptr, index, i, m, M_PAD, M_A)
        gc, ge = _cel_ba4_transport(tl.trans(matrix), gc, ge)
        gc, ge = _cel_ba4_clear_state(gc, ge, tl.load(ResetChunk_ptr + index))
        gc, ge = _cel_ba4_add_state(gc, ge, rc, re)
    _cel_ba4_store_dense(GradCInit_ptr, GradEInit_ptr, bh, a, i, m, gc, ge, A, M_A)


@triton.jit
def _cel_ba4_par_bwd3_kernel(
    P_ptr, Lam_ptr, Omega_ptr, KHat_ptr, DvErr_ptr, Reset_ptr,
    CinC_ptr, CinE_ptr, GReadC_ptr, GReadE_ptr, GCEnd_ptr, GEEnd_ptr,
    GradPPerA_ptr, GradLam_ptr, GradOmega_ptr, GradKHat_ptr, GradDvErr_ptr, T, N_CHUNKS,
    H: tl.constexpr, A: tl.constexpr, M_A: tl.constexpr, M_PAD: tl.constexpr,
    K_PROPS: tl.constexpr, CHUNK: tl.constexpr, NEED_P_GRAD: tl.constexpr,
):
    # Recover per-tick input adjoints using the true terminal gradient for each chunk.
    pid, chunk = tl.program_id(0), tl.program_id(1)
    bh, a = pid // A, pid % A
    b, h = bh // H, bh % H
    i, m = tl.arange(0, 8), tl.arange(0, M_PAD)
    k_idx = i
    m_mask = m < M_A
    index = pid * N_CHUNKS + chunk
    gc, ge = _cel_ba4_load_packed(GCEnd_ptr, GEEnd_ptr, index, i, m, M_PAD, M_A)
    start = chunk * CHUNK
    stop = tl.minimum(start + CHUNK, T)
    for step in range(stop - start):
        t = stop - 1 - step
        bth, rst, lam_raw, P_t = _cel_ba4_tick(P_ptr, Lam_ptr, Reset_ptr, t, b, h, a, i, T, H, A)
        cin, ein = _cel_ba4_load_packed(CinC_ptr, CinE_ptr, pid * T + t, i, m, M_PAD, M_A)
        rc, re = _cel_ba4_load_packed(GReadC_ptr, GReadE_ptr, pid * T + t, i, m, M_PAD, M_A)
        _, _, w_ok = _cel_ba4_write(Omega_ptr, KHat_ptr, DvErr_ptr, bth, a, i, m, A, M_A, M_PAD, K_PROPS)
        gc00, gc10, gc11, gc20, gc21, gc22, gc30, gc31, gc32, gc33 = gc
        ge0, ge1, ge2, ge3 = ge
        for p in tl.static_range(K_PROPS):
            om_ptr_off = ((bth * 8 + i) * A + a) * K_PROPS + p
            om = tl.load(Omega_ptr + om_ptr_off)
            ka_off = (bth * K_PROPS + p) * A + a
            k0 = tl.load(KHat_ptr + ka_off * 4 + 0)
            k1 = tl.load(KHat_ptr + ka_off * 4 + 1)
            k2 = tl.load(KHat_ptr + ka_off * 4 + 2)
            k3 = tl.load(KHat_ptr + ka_off * 4 + 3)
            dv = tl.load(DvErr_ptr + ka_off * M_A + m, mask=m_mask, other=0.0)

            gom = (
                (k0 * k0) * gc00
                + (k1 * k1) * gc11
                + (k2 * k2) * gc22
                + (k3 * k3) * gc33
                + 2.0
                * (
                    (k1 * k0) * gc10
                    + (k2 * k0) * gc20
                    + (k2 * k1) * gc21
                    + (k3 * k0) * gc30
                    + (k3 * k1) * gc31
                    + (k3 * k2) * gc32
                )
                + tl.sum((k0 * ge0 + k1 * ge1 + k2 * ge2 + k3 * ge3) * dv[None, :], axis=1)
            )
            gom = tl.where(w_ok, gom, 0.0)
            tl.store(GradOmega_ptr + om_ptr_off, gom)

            om_ok = tl.where(w_ok, om, 0.0)
            ge0_dv = tl.sum(ge0 * dv[None, :], axis=1)
            ge1_dv = tl.sum(ge1 * dv[None, :], axis=1)
            ge2_dv = tl.sum(ge2 * dv[None, :], axis=1)
            ge3_dv = tl.sum(ge3 * dv[None, :], axis=1)

            gk0 = tl.sum(om_ok * (2.0 * (gc00 * k0 + gc10 * k1 + gc20 * k2 + gc30 * k3) + ge0_dv), axis=0)
            gk1 = tl.sum(om_ok * (2.0 * (gc10 * k0 + gc11 * k1 + gc21 * k2 + gc31 * k3) + ge1_dv), axis=0)
            gk2 = tl.sum(om_ok * (2.0 * (gc20 * k0 + gc21 * k1 + gc22 * k2 + gc32 * k3) + ge2_dv), axis=0)
            gk3 = tl.sum(om_ok * (2.0 * (gc30 * k0 + gc31 * k1 + gc32 * k2 + gc33 * k3) + ge3_dv), axis=0)
            tl.store(GradKHat_ptr + ka_off * 4 + 0, gk0)
            tl.store(GradKHat_ptr + ka_off * 4 + 1, gk1)
            tl.store(GradKHat_ptr + ka_off * 4 + 2, gk2)
            tl.store(GradKHat_ptr + ka_off * 4 + 3, gk3)

            gdv = tl.sum(
                (om_ok * k0)[:, None] * ge0
                + (om_ok * k1)[:, None] * ge1
                + (om_ok * k2)[:, None] * ge2
                + (om_ok * k3)[:, None] * ge3,
                axis=0,
            )
            tl.store(GradDvErr_ptr + ka_off * M_A + m, gdv, mask=m_mask)

        gcp, gep = _cel_ba4_add_state(gc, ge, rc, re)
        c_rot, e_rot = _cel_ba4_transport(P_t, cin, ein)
        gcp00, gcp10, gcp11, gcp20, gcp21, gcp22, gcp30, gcp31, gcp32, gcp33 = gcp
        gep0, gep1, gep2, gep3 = gep
        cin00, cin10, cin11, cin20, cin21, cin22, cin30, cin31, cin32, cin33 = cin
        ein0, ein1, ein2, ein3 = ein
        c_rot00, c_rot10, c_rot11, c_rot20, c_rot21, c_rot22, c_rot30, c_rot31, c_rot32, c_rot33 = c_rot
        e_rot0, e_rot1, e_rot2, e_rot3 = e_rot
        glam = (
            gcp00 * c_rot00
            + gcp11 * c_rot11
            + gcp22 * c_rot22
            + gcp33 * c_rot33
            + 2.0
            * (
                gcp10 * c_rot10
                + gcp20 * c_rot20
                + gcp21 * c_rot21
                + gcp30 * c_rot30
                + gcp31 * c_rot31
                + gcp32 * c_rot32
            )
            + tl.sum(gep0 * e_rot0 + gep1 * e_rot1 + gep2 * e_rot2 + gep3 * e_rot3, axis=1)
        )
        tl.store(GradLam_ptr + (bth * 8 + i) * A + a, glam)

        grot00 = lam_raw * gcp00
        grot10 = lam_raw * gcp10
        grot11 = lam_raw * gcp11
        grot20 = lam_raw * gcp20
        grot21 = lam_raw * gcp21
        grot22 = lam_raw * gcp22
        grot30 = lam_raw * gcp30
        grot31 = lam_raw * gcp31
        grot32 = lam_raw * gcp32
        grot33 = lam_raw * gcp33
        grot_e0 = lam_raw[:, None] * gep0
        grot_e1 = lam_raw[:, None] * gep1
        grot_e2 = lam_raw[:, None] * gep2
        grot_e3 = lam_raw[:, None] * gep3

        if NEED_P_GRAD:
            gp = (
                grot00[:, None] * cin00[None, :]
                + grot11[:, None] * cin11[None, :]
                + grot22[:, None] * cin22[None, :]
                + grot33[:, None] * cin33[None, :]
                + 2.0
                * (
                    grot10[:, None] * cin10[None, :]
                    + grot20[:, None] * cin20[None, :]
                    + grot21[:, None] * cin21[None, :]
                    + grot30[:, None] * cin30[None, :]
                    + grot31[:, None] * cin31[None, :]
                    + grot32[:, None] * cin32[None, :]
                )
                + tl.sum(grot_e0[:, None, :] * ein0[None, :, :], axis=2)
                + tl.sum(grot_e1[:, None, :] * ein1[None, :, :], axis=2)
                + tl.sum(grot_e2[:, None, :] * ein2[None, :, :], axis=2)
                + tl.sum(grot_e3[:, None, :] * ein3[None, :, :], axis=2)
            )
            tl.store(GradPPerA_ptr + (bth * A + a) * 64 + i[:, None] * 8 + k_idx[None, :], gp)

        gc, ge = _cel_ba4_transport(tl.trans(lam_raw[:, None] * P_t), gcp, gep)
        gc, ge = _cel_ba4_clear_state(gc, ge, rst)


class _TritonCELModeSBA4ParallelFn(torch.autograd.Function):
    """Two-level parallel Mode S scan for symmetric 4x4 evidence."""

    @staticmethod
    def forward(
        ctx: Any,
        P_soft: torch.Tensor,
        lam: torch.Tensor,
        omega: torch.Tensor,
        k_hat: torch.Tensor,
        dv_err: torch.Tensor,
        q_hat: torch.Tensor,
        r_read: torch.Tensor,
        C_init: torch.Tensor,
        E_init: torch.Tensor,
        reset: torch.Tensor,
        tau: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, J, A, K = omega.shape
        m_a = E_init.shape[-2]
        M_PAD = 4 if m_a <= 4 else 8
        CHUNK = 32
        assert J == 8 and k_hat.shape[-1] == 4 and m_a <= M_PAD
        N_BHA = B * H * A
        n_chunks = (T + CHUNK - 1) // CHUNK
        dev = lam.device

        p_f = P_soft.contiguous()
        lam_f = lam.contiguous()
        om_f = omega.contiguous()
        k_f = k_hat.contiguous()
        dv_f = dv_err.contiguous()
        q_f = q_hat.contiguous()
        r_f = r_read.contiguous()
        ci_f = C_init.contiguous()
        ei_f = E_init.contiguous()
        rst_f = reset.to(torch.float32).contiguous()

        a_chunk = torch.empty((N_BHA, n_chunks, 8, 8), dtype=torch.float32, device=dev)
        reset_chunk = torch.empty((N_BHA, n_chunks), dtype=torch.bool, device=dev)
        bc_chunk = torch.empty((N_BHA, n_chunks, 8, 10), dtype=torch.float32, device=dev)
        be_chunk = torch.empty((N_BHA, n_chunks, 8, M_PAD, 4), dtype=torch.float32, device=dev)
        zc_init = torch.empty((N_BHA, n_chunks, 8, 10), dtype=torch.float32, device=dev)
        ze_init = torch.empty((N_BHA, n_chunks, 8, M_PAD, 4), dtype=torch.float32, device=dev)

        y_res = torch.empty((B, T, H, K, A, m_a), dtype=torch.float32, device=dev)
        u_bar = torch.empty((B, T, H, K, A), dtype=torch.float32, device=dev)
        C_last = torch.empty((B, H, 8, A, 4, 4), dtype=torch.float32, device=dev)
        E_last = torch.empty((B, H, 8, A, m_a, 4), dtype=torch.float32, device=dev)

        _cel_ba4_par_fwd1_kernel[(N_BHA, n_chunks)](
            p_f, lam_f, om_f, k_f, dv_f, rst_f, a_chunk, bc_chunk, be_chunk, reset_chunk,
            T, n_chunks, H=H, A=A, M_A=m_a, M_PAD=M_PAD, K_PROPS=K, CHUNK=CHUNK, num_warps=1,
        )
        _cel_ba4_par_fwd2_kernel[(N_BHA,)](
            ci_f, ei_f, a_chunk, bc_chunk, be_chunk, reset_chunk, zc_init, ze_init, C_last, E_last,
            n_chunks, A=A, M_A=m_a, M_PAD=M_PAD, num_warps=1,
        )
        _cel_ba4_par_fwd3_kernel[(N_BHA, n_chunks)](
            zc_init, ze_init, p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f, y_res, u_bar,
            T, n_chunks, H=H, A=A, M_A=m_a, M_PAD=M_PAD, K_PROPS=K, TAU=float(tau), CHUNK=CHUNK, num_warps=1,
        )

        ctx.meta = (B, T, H, A, m_a, M_PAD, K, float(tau), CHUNK, n_chunks)
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f, a_chunk, reset_chunk, zc_init, ze_init)
        else:
            ctx.save_for_backward()
        return y_res, u_bar, C_last, E_last

    @staticmethod
    def backward(
        ctx: Any,
        grad_y_res: torch.Tensor | None,
        grad_u_bar: torch.Tensor | None,
        grad_C_last: torch.Tensor | None,
        grad_E_last: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        B, T, H, A, m_a, M_PAD, K, tau, CHUNK, n_chunks = ctx.meta
        p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f, a_chunk, reset_chunk, zc_init, ze_init = ctx.saved_tensors
        N_BHA = B * H * A
        dev = lam_f.device

        gy_f = torch.zeros((B, T, H, K, A, m_a), dtype=torch.float32, device=dev) if grad_y_res is None else grad_y_res.contiguous()
        gu_f = torch.zeros((B, T, H, K, A), dtype=torch.float32, device=dev) if grad_u_bar is None else grad_u_bar.contiguous()
        gcl_f = torch.zeros((B, H, 8, A, 4, 4), dtype=torch.float32, device=dev) if grad_C_last is None else grad_C_last.contiguous()
        gel_f = torch.zeros((B, H, 8, A, m_a, 4), dtype=torch.float32, device=dev) if grad_E_last is None else grad_E_last.contiguous()

        need_p_grad = ctx.needs_input_grad[0]
        gp_per_a = torch.empty((B, T, H, A, 8, 8), dtype=torch.float32, device=dev) if need_p_grad else p_f.new_empty(0)
        grad_lam = torch.empty_like(lam_f)
        grad_om = torch.empty_like(om_f)
        grad_k = torch.empty_like(k_f)
        grad_dv = torch.empty_like(dv_f)
        grad_q = torch.empty_like(q_f)
        gr_per_a = torch.empty((B, T, H, A, K, 8), dtype=torch.float32, device=dev)
        grad_ci = torch.empty((B, H, 8, A, 4, 4), dtype=torch.float32, device=dev)
        grad_ei = torch.empty((B, H, 8, A, m_a, 4), dtype=torch.float32, device=dev)

        cin_c = torch.empty((N_BHA, T, 8, 10), dtype=torch.float32, device=dev)
        cin_e = torch.empty((N_BHA, T, 8, M_PAD, 4), dtype=torch.float32, device=dev)
        gread_c = torch.empty((N_BHA, T, 8, 10), dtype=torch.float32, device=dev)
        gread_e = torch.empty((N_BHA, T, 8, M_PAD, 4), dtype=torch.float32, device=dev)
        rc_chunk = torch.empty((N_BHA, n_chunks, 8, 10), dtype=torch.float32, device=dev)
        re_chunk = torch.empty((N_BHA, n_chunks, 8, M_PAD, 4), dtype=torch.float32, device=dev)
        gc_end = torch.empty((N_BHA, n_chunks, 8, 10), dtype=torch.float32, device=dev)
        ge_end = torch.empty((N_BHA, n_chunks, 8, M_PAD, 4), dtype=torch.float32, device=dev)

        _cel_ba4_par_bwd1_kernel[(N_BHA, n_chunks)](
            zc_init, ze_init, p_f, lam_f, om_f, k_f, dv_f, q_f, r_f, rst_f,
            gy_f, gu_f, grad_q, gr_per_a, cin_c, cin_e, gread_c, gread_e, rc_chunk, re_chunk,
            T, n_chunks, H=H, A=A, M_A=m_a, M_PAD=M_PAD, K_PROPS=K, TAU=tau, CHUNK=CHUNK, num_warps=1,
        )
        _cel_ba4_par_bwd2_kernel[(N_BHA,)](
            gcl_f, gel_f, a_chunk, reset_chunk, rc_chunk, re_chunk, gc_end, ge_end, grad_ci, grad_ei,
            n_chunks, A=A, M_A=m_a, M_PAD=M_PAD, num_warps=1,
        )
        _cel_ba4_par_bwd3_kernel[(N_BHA, n_chunks)](
            p_f, lam_f, om_f, k_f, dv_f, rst_f, cin_c, cin_e, gread_c, gread_e, gc_end, ge_end,
            gp_per_a, grad_lam, grad_om, grad_k, grad_dv,
            T, n_chunks, H=H, A=A, M_A=m_a, M_PAD=M_PAD, K_PROPS=K, CHUNK=CHUNK, NEED_P_GRAD=need_p_grad, num_warps=1,
        )

        grad_P = gp_per_a.sum(dim=3) if need_p_grad else None
        grad_r = gr_per_a.sum(dim=3)
        return grad_P, grad_lam, grad_om, grad_k, grad_dv, grad_q, grad_r, grad_ci, grad_ei, None, None


def triton_cel_mode_s_forward(
    P_soft: torch.Tensor,
    lam: torch.Tensor,
    omega: torch.Tensor,
    k_hat: torch.Tensor,
    dv_err: torch.Tensor,
    q_hat: torch.Tensor,
    r_read: torch.Tensor,
    C_init: torch.Tensor,
    E_init: torch.Tensor,
    reset: torch.Tensor,
    tau: float,
    C_anchor: torch.Tensor | None = None,
    E_anchor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch fused end-to-end register-resident Triton Mode S forward/backward."""
    T = int(lam.shape[1])
    b_a = int(k_hat.shape[-1])
    if b_a == 4:
        if T >= 64 and C_anchor is None and E_anchor is None:
            return _TritonCELModeSBA4ParallelFn.apply(
                P_soft, lam, omega, k_hat, dv_err, q_hat, r_read, C_init, E_init, reset, float(tau)
            )
        return _TritonCELModeSBA4Fn.apply(
            P_soft, lam, omega, k_hat, dv_err, q_hat, r_read, C_init, E_init, reset, float(tau), C_anchor, E_anchor
        )
    if T >= 64 and C_anchor is None and E_anchor is None:
        return _TritonCELModeSParallelFn.apply(
            P_soft, lam, omega, k_hat, dv_err, q_hat, r_read, C_init, E_init, reset, float(tau)
        )
    return _TritonCELModeSFusedFn.apply(
        P_soft, lam, omega, k_hat, dv_err, q_hat, r_read, C_init, E_init, reset, float(tau), C_anchor, E_anchor
    )


@triton.jit
def _frame_fwd_kernel(
    P_ptr,         # [N_BH, T, 8, 8]
    GInit_ptr,     # [N_BH, 8, 8]
    Reset_ptr,     # [B, T]
    GSeq_ptr,      # [N_BH, T, 8, 8]
    GLast_ptr,     # [N_BH, 8, 8]
    GPrev_ptr,     # [N_BH, T, 8, 8] (if SAVE_HIST)
    T: tl.constexpr,
    H: tl.constexpr,
    SAVE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    r = tl.arange(0, 8)
    c = tl.arange(0, 8)
    rc_off = r[:, None] * 8 + c[None, :]
    eye8 = tl.where(r[:, None] == c[None, :], 1.0, 0.0)

    g_cur = tl.load(GInit_ptr + pid * 64 + rc_off)
    for t in range(T):
        if SAVE_HIST:
            tl.store(GPrev_ptr + (pid * T + t) * 64 + rc_off, g_cur)
        rst = tl.load(Reset_ptr + b * T + t)
        rst_flag = rst > 0.5
        g_in = tl.where(rst_flag, eye8, g_cur)
        P_t = tl.load(P_ptr + (pid * T + t) * 64 + rc_off)
        m = tl.sum(P_t[:, :, None] * g_in[None, :, :], axis=1)
        u = m * (0.25 + 0.75 * m)
        inv_s = tl.div_rn(1.0, tl.sum(u, axis=1) + 1e-8)
        g_cur = u * inv_s[:, None]
        tl.store(GSeq_ptr + (pid * T + t) * 64 + rc_off, g_cur)

    tl.store(GLast_ptr + pid * 64 + rc_off, g_cur)


@triton.jit
def _frame_bwd_kernel(
    P_ptr,          # [N_BH, T, 8, 8]
    GPrev_ptr,      # [N_BH, T, 8, 8]
    Reset_ptr,      # [B, T]
    GradGSeq_ptr,   # [N_BH, T, 8, 8]
    GradGLast_ptr,  # [N_BH, 8, 8]
    GradP_ptr,      # [N_BH, T, 8, 8]
    GradGInit_ptr,  # [N_BH, 8, 8]
    T: tl.constexpr,
    H: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    r = tl.arange(0, 8)
    c = tl.arange(0, 8)
    rc_off = r[:, None] * 8 + c[None, :]
    eye8 = tl.where(r[:, None] == c[None, :], 1.0, 0.0)

    g_carry = tl.load(GradGLast_ptr + pid * 64 + rc_off)
    for step_rev in range(T):
        t = T - 1 - step_rev
        rst = tl.load(Reset_ptr + b * T + t)
        rst_flag = rst > 0.5
        g_prev = tl.load(GPrev_ptr + (pid * T + t) * 64 + rc_off)
        g_in = tl.where(rst_flag, eye8, g_prev)
        P_t = tl.load(P_ptr + (pid * T + t) * 64 + rc_off)

        m = tl.sum(P_t[:, :, None] * g_in[None, :, :], axis=1)
        u = m * (0.25 + 0.75 * m)
        inv_s = tl.div_rn(1.0, tl.sum(u, axis=1) + 1e-8)
        g_t = u * inv_s[:, None]

        gg_t = tl.load(GradGSeq_ptr + (pid * T + t) * 64 + rc_off)
        g_tot = gg_t + g_carry
        dot = tl.sum(g_tot * g_t, axis=1)
        g_u = (g_tot - dot[:, None]) * inv_s[:, None]
        g_m = g_u * (0.25 + 1.5 * m)

        grad_p = tl.sum(g_m[:, None, :] * g_in[None, :, :], axis=2)
        tl.store(GradP_ptr + (pid * T + t) * 64 + rc_off, grad_p)

        g_in_grad = tl.sum(P_t[:, :, None] * g_m[:, None, :], axis=0)
        g_carry = tl.where(rst_flag, 0.0, g_in_grad)

    tl.store(GradGInit_ptr + pid * 64 + rc_off, g_carry)


class _TritonFrameScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        P_soft: torch.Tensor,  # [B, T, H, 8, 8]
        G_init: torch.Tensor,  # [B, H, 8, 8]
        reset: torch.Tensor,   # [B, T]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, J, _ = P_soft.shape
        assert J == 8
        N_BH = B * H
        dev = P_soft.device

        p_f = P_soft.permute(0, 2, 1, 3, 4).contiguous().view(N_BH, T, 8, 8)
        gi_f = G_init.contiguous().view(N_BH, 8, 8)
        rst_f = reset.to(torch.float32).contiguous()

        g_seq_f = torch.empty((N_BH, T, 8, 8), dtype=torch.float32, device=dev)
        g_last_f = torch.empty((N_BH, 8, 8), dtype=torch.float32, device=dev)
        need_grad = any(ctx.needs_input_grad)
        g_prev_f = torch.empty((N_BH, T, 8, 8), dtype=torch.float32, device=dev) if need_grad else p_f.new_empty(0)

        _frame_fwd_kernel[(N_BH,)](
            p_f, gi_f, rst_f, g_seq_f, g_last_f, g_prev_f,
            T=T, H=H, SAVE_HIST=need_grad, num_warps=1,
        )

        G_seq = g_seq_f.view(B, H, T, 8, 8).permute(0, 2, 1, 3, 4).contiguous()
        G_last = g_last_f.view(B, H, 8, 8)
        ctx.meta = (B, T, H)
        ctx.save_for_backward(p_f, g_prev_f, rst_f)
        return G_seq, G_last

    @staticmethod
    def backward(
        ctx: Any,
        grad_G_seq: torch.Tensor | None,
        grad_G_last: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        B, T, H = ctx.meta
        p_f, g_prev_f, rst_f = ctx.saved_tensors
        N_BH = B * H
        dev = p_f.device

        ggs_f = (
            torch.zeros((N_BH, T, 8, 8), dtype=torch.float32, device=dev)
            if grad_G_seq is None
            else grad_G_seq.permute(0, 2, 1, 3, 4).contiguous().view(N_BH, T, 8, 8)
        )
        ggl_f = (
            torch.zeros((N_BH, 8, 8), dtype=torch.float32, device=dev)
            if grad_G_last is None
            else grad_G_last.contiguous().view(N_BH, 8, 8)
        )
        gp_f = torch.empty((N_BH, T, 8, 8), dtype=torch.float32, device=dev)
        ggi_f = torch.empty((N_BH, 8, 8), dtype=torch.float32, device=dev)

        _frame_bwd_kernel[(N_BH,)](
            p_f, g_prev_f, rst_f, ggs_f, ggl_f, gp_f, ggi_f,
            T=T, H=H, num_warps=1,
        )

        grad_P = gp_f.view(B, H, T, 8, 8).permute(0, 2, 1, 3, 4).contiguous() if ctx.needs_input_grad[0] else None
        grad_G_init = ggi_f.view(B, H, 8, 8) if ctx.needs_input_grad[1] else None
        return grad_P, grad_G_init, None


def triton_frame_scan(
    P_soft: torch.Tensor,
    G_init: torch.Tensor,
    reset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Self-cleaning co-moving frame scan via register-resident Triton kernel."""
    return _TritonFrameScanFn.apply(P_soft, G_init, reset)


def pytorch_frame_scan(
    P_soft: torch.Tensor,
    G_init: torch.Tensor,
    reset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for self-cleaning co-moving frame scan with NaN-safe reset."""
    B, T, H, J, _ = P_soft.shape
    eye8 = torch.eye(J, dtype=P_soft.dtype, device=P_soft.device).view(1, 1, J, J).expand(B, H, J, J)
    rst_b = (reset > 0.5).view(B, T, 1, 1, 1)
    g_cur = G_init
    outs = []
    for t in range(T):
        g_in = torch.where(rst_b[:, t], eye8, g_cur)
        m = torch.matmul(P_soft[:, t], g_in)
        u = m * (0.25 + 0.75 * m)
        g_cur = u / (u.sum(dim=-1, keepdim=True) + 1e-8)
        outs.append(g_cur)
    return torch.stack(outs, dim=1), g_cur


@triton.jit
def _assoc_evidence_fwd_kernel(
    KHat_ptr,     # [B, T, H, D_H]
    QHat_ptr,     # [B, T, H, D_H]
    VErr_ptr,     # [B, T, H, D_H]
    Alpha_ptr,    # [B, T, H]
    Beta_ptr,     # [B, T, H]
    MInit_ptr,    # [B, H, D_H, D_H]
    Reset_ptr,    # [B, T]
    YRes_ptr,     # [B, T, H, D_H]
    MLast_ptr,    # [B, H, D_H, D_H]
    MBound_ptr,   # [N_BH, BLOCKS, D_H, D_H] (if SAVE_HIST)
    T: tl.constexpr,
    H: tl.constexpr,
    D_H: tl.constexpr,
    CHUNK: tl.constexpr,
    SAVE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    i = tl.arange(0, D_H)
    j = tl.arange(0, D_H)
    ij_off = i[:, None] * D_H + j[None, :]
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK

    m_cur = tl.load(MInit_ptr + pid * (D_H * D_H) + ij_off)
    for block in range(blocks):
        if SAVE_HIST:
            tl.store(MBound_ptr + (pid * blocks + block) * (D_H * D_H) + ij_off, m_cur)
        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        for t in range(start, stop):
            rst = tl.load(Reset_ptr + b * T + t)
            rst_flag = rst > 0.5
            m_in = tl.where(rst_flag, 0.0, m_cur)

            off = (b * T + t) * H + h
            al = tl.load(Alpha_ptr + off)
            be = tl.load(Beta_ptr + off)
            k_t = tl.load(KHat_ptr + off * D_H + j)
            q_t = tl.load(QHat_ptr + off * D_H + j)
            v_t = tl.load(VErr_ptr + off * D_H + i)

            m_dec = al * m_in
            y_res = tl.sum(m_dec * q_t[None, :], axis=1)
            tl.store(YRes_ptr + off * D_H + i, y_res)
            pred = tl.sum(m_dec * k_t[None, :], axis=1)
            delta = v_t - pred
            d_damp = tl.div_rn(1.0, tl.sqrt_rn(1.0 + (0.25 / D_H) * tl.sum(delta * delta, axis=0)))
            m_cur = m_dec + (be * d_damp * delta)[:, None] * k_t[None, :]

    tl.store(MLast_ptr + pid * (D_H * D_H) + ij_off, m_cur)


@triton.jit
def _assoc_evidence_bwd_kernel(
    KHat_ptr,       # [B, T, H, D_H]
    QHat_ptr,       # [B, T, H, D_H]
    VErr_ptr,       # [B, T, H, D_H]
    Alpha_ptr,      # [B, T, H]
    Beta_ptr,       # [B, T, H]
    MBound_ptr,     # [N_BH, BLOCKS, D_H, D_H]
    MScratch_ptr,   # [N_BH, CHUNK, D_H, D_H]
    Reset_ptr,      # [B, T]
    GradYRes_ptr,   # [B, T, H, D_H]
    GradMLast_ptr,  # [B, H, D_H, D_H]
    GradKHat_ptr,   # [B, T, H, D_H]
    GradQHat_ptr,   # [B, T, H, D_H]
    GradVErr_ptr,   # [B, T, H, D_H]
    GradAlpha_ptr,  # [B, T, H]
    GradBeta_ptr,   # [B, T, H]
    GradMInit_ptr,  # [B, H, D_H, D_H]
    T: tl.constexpr,
    H: tl.constexpr,
    D_H: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    i = tl.arange(0, D_H)
    j = tl.arange(0, D_H)
    ij_off = i[:, None] * D_H + j[None, :]
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK

    g_carry = tl.load(GradMLast_ptr + pid * (D_H * D_H) + ij_off)
    for reverse_block in range(blocks):
        block = blocks - 1 - reverse_block
        m_cur = tl.load(MBound_ptr + (pid * blocks + block) * (D_H * D_H) + ij_off)
        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        chunk_len = stop - start

        # O(CHUNK) linear forward pass storing chunk m_in into L2-resident scratch
        for step in range(chunk_len):
            t = start + step
            rst = tl.load(Reset_ptr + b * T + t)
            m_in = tl.where(rst > 0.5, 0.0, m_cur)
            tl.store(MScratch_ptr + (pid * CHUNK + step) * (D_H * D_H) + ij_off, m_in)
            off = (b * T + t) * H + h
            al = tl.load(Alpha_ptr + off)
            be = tl.load(Beta_ptr + off)
            k_t = tl.load(KHat_ptr + off * D_H + j)
            v_t = tl.load(VErr_ptr + off * D_H + i)
            m_dec = al * m_in
            pred = tl.sum(m_dec * k_t[None, :], axis=1)
            delta = v_t - pred
            d_damp = tl.div_rn(1.0, tl.sqrt_rn(1.0 + (0.25 / D_H) * tl.sum(delta * delta, axis=0)))
            m_cur = m_dec + (be * d_damp * delta)[:, None] * k_t[None, :]

        for step_rev in range(chunk_len):
            step = chunk_len - 1 - step_rev
            t = start + step
            m_in = tl.load(MScratch_ptr + (pid * CHUNK + step) * (D_H * D_H) + ij_off)
            rst = tl.load(Reset_ptr + b * T + t)
            rst_flag = rst > 0.5

            off = (b * T + t) * H + h
            al = tl.load(Alpha_ptr + off)
            be = tl.load(Beta_ptr + off)
            k_t = tl.load(KHat_ptr + off * D_H + j)
            q_t = tl.load(QHat_ptr + off * D_H + j)
            v_t = tl.load(VErr_ptr + off * D_H + i)
            gy_t = tl.load(GradYRes_ptr + off * D_H + i)

            m_dec = al * m_in
            pred = tl.sum(m_dec * k_t[None, :], axis=1)
            delta = v_t - pred
            d_damp = tl.div_rn(1.0, tl.sqrt_rn(1.0 + (0.25 / D_H) * tl.sum(delta * delta, axis=0)))
            w_vec = be * d_damp * delta

            gq_t = tl.sum(m_dec * gy_t[:, None], axis=0)
            tl.store(GradQHat_ptr + off * D_H + j, gq_t)

            g_w = tl.sum(g_carry * k_t[None, :], axis=1)
            gbe_t = tl.sum(g_w * (d_damp * delta))
            tl.store(GradBeta_ptr + off, gbe_t)

            gw_dot_d = tl.sum(g_w * delta)
            g_delta = (be * d_damp) * (g_w - (0.25 / D_H) * (d_damp * d_damp) * gw_dot_d * delta)
            tl.store(GradVErr_ptr + off * D_H + i, g_delta)

            gk_t = tl.sum(g_carry * w_vec[:, None], axis=0) - tl.sum(m_dec * g_delta[:, None], axis=0)
            tl.store(GradKHat_ptr + off * D_H + j, gk_t)

            g_m_dec = g_carry + gy_t[:, None] * q_t[None, :] - g_delta[:, None] * k_t[None, :]
            gal_t = tl.sum(g_m_dec * m_in)
            tl.store(GradAlpha_ptr + off, gal_t)

            g_carry = tl.where(rst_flag, 0.0, al * g_m_dec)

    tl.store(GradMInit_ptr + pid * (D_H * D_H) + ij_off, g_carry)


class _TritonAssocEvidenceScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        k_hat: torch.Tensor,   # [B, T, H, D_H]
        q_hat: torch.Tensor,   # [B, T, H, D_H]
        v_err: torch.Tensor,   # [B, T, H, D_H]
        alpha: torch.Tensor,   # [B, T, H]
        beta: torch.Tensor,    # [B, T, H]
        M_init: torch.Tensor,  # [B, H, D_H, D_H]
        reset: torch.Tensor,   # [B, T]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, D_H = k_hat.shape
        N_BH = B * H
        CHUNK = 16
        blocks = (T + CHUNK - 1) // CHUNK
        dev = k_hat.device

        k_c = k_hat.contiguous()
        q_c = q_hat.contiguous()
        v_c = v_err.contiguous()
        al_c = alpha.contiguous()
        be_c = beta.contiguous()
        mi_c = M_init.contiguous()
        rst_c = reset.to(torch.float32).contiguous()

        Y_res = torch.empty((B, T, H, D_H), dtype=torch.float32, device=dev)
        M_last = torch.empty((B, H, D_H, D_H), dtype=torch.float32, device=dev)
        need_grad = any(ctx.needs_input_grad)
        m_bound = torch.empty((N_BH, blocks, D_H, D_H), dtype=torch.float32, device=dev) if need_grad else k_c.new_empty(0)

        _assoc_evidence_fwd_kernel[(N_BH,)](
            k_c, q_c, v_c, al_c, be_c, mi_c, rst_c, Y_res, M_last, m_bound,
            T=T, H=H, D_H=D_H, CHUNK=CHUNK, SAVE_HIST=need_grad, num_warps=2,
        )

        ctx.meta = (B, T, H, D_H, CHUNK)
        ctx.save_for_backward(k_c, q_c, v_c, al_c, be_c, m_bound, rst_c)
        return Y_res, M_last

    @staticmethod
    def backward(
        ctx: Any,
        grad_Y_res: torch.Tensor | None,
        grad_M_last: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        B, T, H, D_H, CHUNK = ctx.meta
        k_c, q_c, v_c, al_c, be_c, m_bound, rst_c = ctx.saved_tensors
        N_BH = B * H
        dev = k_c.device

        gy_c = torch.zeros((B, T, H, D_H), dtype=torch.float32, device=dev) if grad_Y_res is None else grad_Y_res.contiguous()
        gml_c = torch.zeros((B, H, D_H, D_H), dtype=torch.float32, device=dev) if grad_M_last is None else grad_M_last.contiguous()

        m_scratch = torch.empty((N_BH, CHUNK, D_H, D_H), dtype=torch.float32, device=dev)
        gk = torch.empty_like(k_c)
        gq = torch.empty_like(q_c)
        gv = torch.empty_like(v_c)
        gal = torch.empty_like(al_c)
        gbe = torch.empty_like(be_c)
        gmi = torch.empty((B, H, D_H, D_H), dtype=torch.float32, device=dev)

        _assoc_evidence_bwd_kernel[(N_BH,)](
            k_c, q_c, v_c, al_c, be_c, m_bound, m_scratch, rst_c, gy_c, gml_c,
            gk, gq, gv, gal, gbe, gmi,
            T=T, H=H, D_H=D_H, CHUNK=CHUNK, num_warps=1,
        )

        return (
            gk if ctx.needs_input_grad[0] else None,
            gq if ctx.needs_input_grad[1] else None,
            gv if ctx.needs_input_grad[2] else None,
            gal if ctx.needs_input_grad[3] else None,
            gbe if ctx.needs_input_grad[4] else None,
            gmi if ctx.needs_input_grad[5] else None,
            None,
        )


def triton_assoc_evidence_scan(
    k_hat: torch.Tensor,
    q_hat: torch.Tensor,
    v_err: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    M_init: torch.Tensor,
    reset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Continuous prior-centered Woodbury-Delta evidence scan via Triton."""
    return _TritonAssocEvidenceScanFn.apply(k_hat, q_hat, v_err, alpha, beta, M_init, reset)


def pytorch_assoc_evidence_scan(
    k_hat: torch.Tensor,
    q_hat: torch.Tensor,
    v_err: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    M_init: torch.Tensor,
    reset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for continuous Woodbury-Delta evidence scan with NaN-safe reset."""
    B, T, H, _ = k_hat.shape
    rst_b = (reset > 0.5).view(B, T, 1, 1, 1)
    m_cur = M_init
    outs = []
    for t in range(T):
        m_in = torch.where(rst_b[:, t], torch.zeros_like(m_cur), m_cur)
        m_dec = alpha[:, t].unsqueeze(-1).unsqueeze(-1) * m_in
        k_t = k_hat[:, t]
        q_t = q_hat[:, t]
        v_t = v_err[:, t]
        y_res = torch.einsum("bhmn,bhn->bhm", m_dec, q_t)
        pred = torch.einsum("bhmn,bhn->bhm", m_dec, k_t)
        delta = v_t - pred
        d_damp = torch.rsqrt(1.0 + (0.25 / delta.shape[-1]) * (delta * delta).sum(dim=-1, keepdim=True))
        m_cur = m_dec + (beta[:, t].unsqueeze(-1) * d_damp * delta).unsqueeze(-1) * k_t.unsqueeze(-2)
        outs.append(y_res)
    return torch.stack(outs, dim=1), m_cur


@triton.jit
def _ortho_frame_fwd_kernel(
    U1_ptr,      # [N_BH, T, 4]
    U2_ptr,      # [N_BH, T, 4]
    QInit_ptr,   # [N_BH, 4, 4]
    Reset_ptr,   # [B, T]
    QSeq_ptr,    # [N_BH, T, 4, 4]
    QLast_ptr,   # [N_BH, 4, 4]
    QPrev_ptr,   # [N_BH, T, 4, 4] (if SAVE_HIST)
    T: tl.constexpr,
    H: tl.constexpr,
    SAVE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    r = tl.arange(0, 4)
    c = tl.arange(0, 4)
    rc_off = r[:, None] * 4 + c[None, :]
    eye4 = tl.where(r[:, None] == c[None, :], 1.0, 0.0)

    q_cur = tl.load(QInit_ptr + pid * 16 + rc_off)
    for t in range(T):
        if SAVE_HIST:
            tl.store(QPrev_ptr + (pid * T + t) * 16 + rc_off, q_cur)
        rst = tl.load(Reset_ptr + b * T + t)
        rst_flag = rst > 0.5
        q_in = tl.where(rst_flag, eye4, q_cur)
        a = tl.load(U1_ptr + (pid * T + t) * 4 + r)
        u = tl.load(U2_ptr + (pid * T + t) * 4 + r)
        s1 = tl.sum(a[:, None] * q_in, axis=0)
        q_mid = q_in - 2.0 * a[:, None] * s1[None, :]
        s2 = tl.sum(u[:, None] * q_mid, axis=0)
        q_cur = q_mid - 2.0 * u[:, None] * s2[None, :]
        tl.store(QSeq_ptr + (pid * T + t) * 16 + rc_off, q_cur)

    tl.store(QLast_ptr + pid * 16 + rc_off, q_cur)


@triton.jit
def _ortho_frame_bwd_kernel(
    U1_ptr,         # [N_BH, T, 4]
    U2_ptr,         # [N_BH, T, 4]
    QPrev_ptr,      # [N_BH, T, 4, 4]
    Reset_ptr,      # [B, T]
    GradQSeq_ptr,   # [N_BH, T, 4, 4]
    GradQLast_ptr,  # [N_BH, 4, 4]
    GradU1_ptr,     # [N_BH, T, 4]
    GradU2_ptr,     # [N_BH, T, 4]
    GradQInit_ptr,  # [N_BH, 4, 4]
    T: tl.constexpr,
    H: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    r = tl.arange(0, 4)
    c = tl.arange(0, 4)
    rc_off = r[:, None] * 4 + c[None, :]
    eye4 = tl.where(r[:, None] == c[None, :], 1.0, 0.0)

    g_carry = tl.load(GradQLast_ptr + pid * 16 + rc_off)
    for step_rev in range(T):
        t = T - 1 - step_rev
        rst = tl.load(Reset_ptr + b * T + t)
        rst_flag = rst > 0.5
        q_prev = tl.load(QPrev_ptr + (pid * T + t) * 16 + rc_off)
        q_in = tl.where(rst_flag, eye4, q_prev)
        a = tl.load(U1_ptr + (pid * T + t) * 4 + r)
        u = tl.load(U2_ptr + (pid * T + t) * 4 + r)
        s1 = tl.sum(a[:, None] * q_in, axis=0)
        q_mid = q_in - 2.0 * a[:, None] * s1[None, :]
        s2 = tl.sum(u[:, None] * q_mid, axis=0)

        gq_t = tl.load(GradQSeq_ptr + (pid * T + t) * 16 + rc_off)
        g_tot = gq_t + g_carry

        p2 = tl.sum(u[:, None] * g_tot, axis=0)
        gu2 = -2.0 * (tl.sum(g_tot * s2[None, :], axis=1) + tl.sum(q_mid * p2[None, :], axis=1))
        tl.store(GradU2_ptr + (pid * T + t) * 4 + r, gu2)
        g_mid = g_tot - 2.0 * u[:, None] * p2[None, :]

        p1 = tl.sum(a[:, None] * g_mid, axis=0)
        gu1 = -2.0 * (tl.sum(g_mid * s1[None, :], axis=1) + tl.sum(q_in * p1[None, :], axis=1))
        tl.store(GradU1_ptr + (pid * T + t) * 4 + r, gu1)
        g_in = g_mid - 2.0 * a[:, None] * p1[None, :]

        g_carry = tl.where(rst_flag, 0.0, g_in)

    tl.store(GradQInit_ptr + pid * 16 + rc_off, g_carry)


class _TritonOrthoFrameScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        u1: torch.Tensor,      # [B, T, H, 4]
        u2: torch.Tensor,      # [B, T, H, 4]
        Q_init: torch.Tensor,  # [B, H, 4, 4]
        reset: torch.Tensor,   # [B, T]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, D = u1.shape
        assert D == 4
        N_BH = B * H
        dev = u1.device

        u1_f = u1.permute(0, 2, 1, 3).contiguous().view(N_BH, T, 4)
        u2_f = u2.permute(0, 2, 1, 3).contiguous().view(N_BH, T, 4)
        qi_f = Q_init.contiguous().view(N_BH, 4, 4)
        rst_f = reset.to(torch.float32).contiguous()

        q_seq_f = torch.empty((N_BH, T, 4, 4), dtype=torch.float32, device=dev)
        q_last_f = torch.empty((N_BH, 4, 4), dtype=torch.float32, device=dev)
        need_grad = any(ctx.needs_input_grad)
        q_prev_f = torch.empty((N_BH, T, 4, 4), dtype=torch.float32, device=dev) if need_grad else u1_f.new_empty(0)

        _ortho_frame_fwd_kernel[(N_BH,)](
            u1_f, u2_f, qi_f, rst_f, q_seq_f, q_last_f, q_prev_f,
            T=T, H=H, SAVE_HIST=need_grad, num_warps=1,
        )

        Q_seq = q_seq_f.view(B, H, T, 4, 4).permute(0, 2, 1, 3, 4).contiguous()
        Q_last = q_last_f.view(B, H, 4, 4)
        ctx.meta = (B, T, H)
        ctx.save_for_backward(u1_f, u2_f, q_prev_f, rst_f)
        return Q_seq, Q_last

    @staticmethod
    def backward(
        ctx: Any,
        grad_Q_seq: torch.Tensor | None,
        grad_Q_last: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        B, T, H = ctx.meta
        u1_f, u2_f, q_prev_f, rst_f = ctx.saved_tensors
        N_BH = B * H
        dev = u1_f.device

        gqs_f = (
            torch.zeros((N_BH, T, 4, 4), dtype=torch.float32, device=dev)
            if grad_Q_seq is None
            else grad_Q_seq.permute(0, 2, 1, 3, 4).contiguous().view(N_BH, T, 4, 4)
        )
        gql_f = (
            torch.zeros((N_BH, 4, 4), dtype=torch.float32, device=dev)
            if grad_Q_last is None
            else grad_Q_last.contiguous().view(N_BH, 4, 4)
        )
        gu1_f = torch.empty((N_BH, T, 4), dtype=torch.float32, device=dev)
        gu2_f = torch.empty((N_BH, T, 4), dtype=torch.float32, device=dev)
        gqi_f = torch.empty((N_BH, 4, 4), dtype=torch.float32, device=dev)

        _ortho_frame_bwd_kernel[(N_BH,)](
            u1_f, u2_f, q_prev_f, rst_f, gqs_f, gql_f, gu1_f, gu2_f, gqi_f,
            T=T, H=H, num_warps=1,
        )

        grad_u1 = gu1_f.view(B, H, T, 4).permute(0, 2, 1, 3).contiguous() if ctx.needs_input_grad[0] else None
        grad_u2 = gu2_f.view(B, H, T, 4).permute(0, 2, 1, 3).contiguous() if ctx.needs_input_grad[1] else None
        grad_Q_init = gqi_f.view(B, H, 4, 4) if ctx.needs_input_grad[2] else None
        return grad_u1, grad_u2, grad_Q_init, None


def triton_ortho_frame_scan(
    u1: torch.Tensor,
    u2: torch.Tensor,
    Q_init: torch.Tensor,
    reset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact SO(4) 2-reflection Householder co-moving gauge frame scan via Triton."""
    return _TritonOrthoFrameScanFn.apply(u1, u2, Q_init, reset)


def pytorch_ortho_frame_scan(
    u1: torch.Tensor,
    u2: torch.Tensor,
    Q_init: torch.Tensor,
    reset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for SO(4) Householder gauge frame scan with NaN-safe reset."""
    B, T, H, _ = u1.shape
    eye4 = torch.eye(4, dtype=Q_init.dtype, device=Q_init.device).view(1, 1, 4, 4).expand(B, H, 4, 4)
    rst_b = (reset > 0.5).view(B, T, 1, 1, 1)
    q_cur = Q_init
    outs = []
    for t in range(T):
        q_in = torch.where(rst_b[:, t], eye4, q_cur)
        a = u1[:, t]
        u = u2[:, t]
        s1 = torch.einsum("bhi,bhij->bhj", a, q_in)
        q_mid = q_in - 2.0 * a.unsqueeze(-1) * s1.unsqueeze(-2)
        s2 = torch.einsum("bhi,bhij->bhj", u, q_mid)
        q_cur = q_mid - 2.0 * u.unsqueeze(-1) * s2.unsqueeze(-2)
        outs.append(q_cur)
    return torch.stack(outs, dim=1), q_cur


@triton.jit
def _rotor_frame_fwd_kernel(
    DQ_ptr,      # [B, T, H, 4]
    QInit_ptr,   # [B, H, 4]
    Reset_ptr,   # [B, T]
    QSeq_ptr,    # [B, T, H, 4]
    QLast_ptr,   # [B, H, 4]
    QBound_ptr,  # [N_BH, BLOCKS, 4] (if SAVE_HIST)
    T: tl.constexpr,
    H: tl.constexpr,
    CHUNK: tl.constexpr,
    SAVE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK

    q0 = tl.load(QInit_ptr + pid * 4 + 0)
    q1 = tl.load(QInit_ptr + pid * 4 + 1)
    q2 = tl.load(QInit_ptr + pid * 4 + 2)
    q3 = tl.load(QInit_ptr + pid * 4 + 3)

    for block in range(blocks):
        if SAVE_HIST:
            b_off = (pid * blocks + block) * 4
            tl.store(QBound_ptr + b_off + 0, q0)
            tl.store(QBound_ptr + b_off + 1, q1)
            tl.store(QBound_ptr + b_off + 2, q2)
            tl.store(QBound_ptr + b_off + 3, q3)
        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        for t in range(start, stop):
            rst = tl.load(Reset_ptr + b * T + t)
            rst_flag = rst > 0.5
            qi0 = tl.where(rst_flag, 1.0, q0)
            qi1 = tl.where(rst_flag, 0.0, q1)
            qi2 = tl.where(rst_flag, 0.0, q2)
            qi3 = tl.where(rst_flag, 0.0, q3)

            off4 = ((b * T + t) * H + h) * 4
            p0 = tl.load(DQ_ptr + off4 + 0)
            p1 = tl.load(DQ_ptr + off4 + 1)
            p2 = tl.load(DQ_ptr + off4 + 2)
            p3 = tl.load(DQ_ptr + off4 + 3)

            r0 = p0 * qi0 - p1 * qi1 - p2 * qi2 - p3 * qi3
            r1 = p0 * qi1 + p1 * qi0 + p2 * qi3 - p3 * qi2
            r2 = p0 * qi2 - p1 * qi3 + p2 * qi0 + p3 * qi1
            r3 = p0 * qi3 + p1 * qi2 - p2 * qi1 + p3 * qi0
            inv_n = tl.div_rn(1.0, tl.sqrt_rn(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + 1e-12))
            q0 = r0 * inv_n
            q1 = r1 * inv_n
            q2 = r2 * inv_n
            q3 = r3 * inv_n

            tl.store(QSeq_ptr + off4 + 0, q0)
            tl.store(QSeq_ptr + off4 + 1, q1)
            tl.store(QSeq_ptr + off4 + 2, q2)
            tl.store(QSeq_ptr + off4 + 3, q3)

    tl.store(QLast_ptr + pid * 4 + 0, q0)
    tl.store(QLast_ptr + pid * 4 + 1, q1)
    tl.store(QLast_ptr + pid * 4 + 2, q2)
    tl.store(QLast_ptr + pid * 4 + 3, q3)


@triton.jit
def _rotor_frame_bwd_kernel(
    DQ_ptr,         # [B, T, H, 4]
    QBound_ptr,     # [N_BH, BLOCKS, 4]
    Reset_ptr,      # [B, T]
    GradQSeq_ptr,   # [B, T, H, 4]
    GradQLast_ptr,  # [B, H, 4]
    GradDQ_ptr,     # [B, T, H, 4]
    GradQInit_ptr,  # [B, H, 4]
    T: tl.constexpr,
    H: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK

    gc0 = tl.load(GradQLast_ptr + pid * 4 + 0)
    gc1 = tl.load(GradQLast_ptr + pid * 4 + 1)
    gc2 = tl.load(GradQLast_ptr + pid * 4 + 2)
    gc3 = tl.load(GradQLast_ptr + pid * 4 + 3)

    for reverse_block in range(blocks):
        block = blocks - 1 - reverse_block
        b_off = (pid * blocks + block) * 4
        qb0 = tl.load(QBound_ptr + b_off + 0)
        qb1 = tl.load(QBound_ptr + b_off + 1)
        qb2 = tl.load(QBound_ptr + b_off + 2)
        qb3 = tl.load(QBound_ptr + b_off + 3)
        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        for step_rev in range(stop - start):
            t = stop - 1 - step_rev
            qc0 = qb0
            qc1 = qb1
            qc2 = qb2
            qc3 = qb3
            for prev in range(start, t):
                rst_p = tl.load(Reset_ptr + b * T + prev)
                rst_p_flag = rst_p > 0.5
                qpi0 = tl.where(rst_p_flag, 1.0, qc0)
                qpi1 = tl.where(rst_p_flag, 0.0, qc1)
                qpi2 = tl.where(rst_p_flag, 0.0, qc2)
                qpi3 = tl.where(rst_p_flag, 0.0, qc3)
                off_p4 = ((b * T + prev) * H + h) * 4
                pp0 = tl.load(DQ_ptr + off_p4 + 0)
                pp1 = tl.load(DQ_ptr + off_p4 + 1)
                pp2 = tl.load(DQ_ptr + off_p4 + 2)
                pp3 = tl.load(DQ_ptr + off_p4 + 3)
                rp0 = pp0 * qpi0 - pp1 * qpi1 - pp2 * qpi2 - pp3 * qpi3
                rp1 = pp0 * qpi1 + pp1 * qpi0 + pp2 * qpi3 - pp3 * qpi2
                rp2 = pp0 * qpi2 - pp1 * qpi3 + pp2 * qpi0 + pp3 * qpi1
                rp3 = pp0 * qpi3 + pp1 * qpi2 - pp2 * qpi1 + pp3 * qpi0
                inv_np = tl.div_rn(1.0, tl.sqrt_rn(rp0 * rp0 + rp1 * rp1 + rp2 * rp2 + rp3 * rp3 + 1e-12))
                qc0 = rp0 * inv_np
                qc1 = rp1 * inv_np
                qc2 = rp2 * inv_np
                qc3 = rp3 * inv_np

            rst = tl.load(Reset_ptr + b * T + t)
            rst_flag = rst > 0.5
            qi0 = tl.where(rst_flag, 1.0, qc0)
            qi1 = tl.where(rst_flag, 0.0, qc1)
            qi2 = tl.where(rst_flag, 0.0, qc2)
            qi3 = tl.where(rst_flag, 0.0, qc3)

            off4 = ((b * T + t) * H + h) * 4
            p0 = tl.load(DQ_ptr + off4 + 0)
            p1 = tl.load(DQ_ptr + off4 + 1)
            p2 = tl.load(DQ_ptr + off4 + 2)
            p3 = tl.load(DQ_ptr + off4 + 3)

            r0 = p0 * qi0 - p1 * qi1 - p2 * qi2 - p3 * qi3
            r1 = p0 * qi1 + p1 * qi0 + p2 * qi3 - p3 * qi2
            r2 = p0 * qi2 - p1 * qi3 + p2 * qi0 + p3 * qi1
            r3 = p0 * qi3 + p1 * qi2 - p2 * qi1 + p3 * qi0
            inv_n = tl.div_rn(1.0, tl.sqrt_rn(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + 1e-12))
            q0 = r0 * inv_n
            q1 = r1 * inv_n
            q2 = r2 * inv_n
            q3 = r3 * inv_n

            gt0 = tl.load(GradQSeq_ptr + off4 + 0) + gc0
            gt1 = tl.load(GradQSeq_ptr + off4 + 1) + gc1
            gt2 = tl.load(GradQSeq_ptr + off4 + 2) + gc2
            gt3 = tl.load(GradQSeq_ptr + off4 + 3) + gc3

            dot = gt0 * q0 + gt1 * q1 + gt2 * q2 + gt3 * q3
            gr0 = (gt0 - dot * q0) * inv_n
            gr1 = (gt1 - dot * q1) * inv_n
            gr2 = (gt2 - dot * q2) * inv_n
            gr3 = (gt3 - dot * q3) * inv_n

            gp0 =  gr0 * qi0 + gr1 * qi1 + gr2 * qi2 + gr3 * qi3
            gp1 = -gr0 * qi1 + gr1 * qi0 - gr2 * qi3 + gr3 * qi2
            gp2 = -gr0 * qi2 + gr1 * qi3 + gr2 * qi0 - gr3 * qi1
            gp3 = -gr0 * qi3 - gr1 * qi2 + gr2 * qi1 + gr3 * qi0
            tl.store(GradDQ_ptr + off4 + 0, gp0)
            tl.store(GradDQ_ptr + off4 + 1, gp1)
            tl.store(GradDQ_ptr + off4 + 2, gp2)
            tl.store(GradDQ_ptr + off4 + 3, gp3)

            gq0 =  gr0 * p0 + gr1 * p1 + gr2 * p2 + gr3 * p3
            gq1 = -gr0 * p1 + gr1 * p0 + gr2 * p3 - gr3 * p2
            gq2 = -gr0 * p2 - gr1 * p3 + gr2 * p0 + gr3 * p1
            gq3 = -gr0 * p3 + gr1 * p2 - gr2 * p1 + gr3 * p0
            gc0 = tl.where(rst_flag, 0.0, gq0)
            gc1 = tl.where(rst_flag, 0.0, gq1)
            gc2 = tl.where(rst_flag, 0.0, gq2)
            gc3 = tl.where(rst_flag, 0.0, gq3)

    tl.store(GradQInit_ptr + pid * 4 + 0, gc0)
    tl.store(GradQInit_ptr + pid * 4 + 1, gc1)
    tl.store(GradQInit_ptr + pid * 4 + 2, gc2)
    tl.store(GradQInit_ptr + pid * 4 + 3, gc3)


class _TritonRotorFrameScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        dq: torch.Tensor,      # [B, T, H, 4]
        q_init: torch.Tensor,  # [B, H, 4]
        reset: torch.Tensor,   # [B, T]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, D = dq.shape
        assert D == 4
        N_BH = B * H
        CHUNK = 8
        blocks = (T + CHUNK - 1) // CHUNK
        dev = dq.device

        dq_c = dq.contiguous()
        qi_c = q_init.contiguous()
        rst_c = reset.to(torch.float32).contiguous()

        q_seq = torch.empty((B, T, H, 4), dtype=torch.float32, device=dev)
        q_last = torch.empty((B, H, 4), dtype=torch.float32, device=dev)
        need_grad = any(ctx.needs_input_grad)
        q_bound = torch.empty((N_BH, blocks, 4), dtype=torch.float32, device=dev) if need_grad else dq_c.new_empty(0)

        _rotor_frame_fwd_kernel[(N_BH,)](
            dq_c, qi_c, rst_c, q_seq, q_last, q_bound,
            T=T, H=H, CHUNK=CHUNK, SAVE_HIST=need_grad, num_warps=1,
        )

        ctx.meta = (B, T, H, CHUNK)
        ctx.save_for_backward(dq_c, q_bound, rst_c)
        return q_seq, q_last

    @staticmethod
    def backward(
        ctx: Any,
        grad_q_seq: torch.Tensor | None,
        grad_q_last: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        B, T, H, CHUNK = ctx.meta
        dq_c, q_bound, rst_c = ctx.saved_tensors
        N_BH = B * H
        dev = dq_c.device

        gqs_c = torch.zeros((B, T, H, 4), dtype=torch.float32, device=dev) if grad_q_seq is None else grad_q_seq.contiguous()
        gql_c = torch.zeros((B, H, 4), dtype=torch.float32, device=dev) if grad_q_last is None else grad_q_last.contiguous()
        gdq = torch.empty((B, T, H, 4), dtype=torch.float32, device=dev)
        gqi = torch.empty((B, H, 4), dtype=torch.float32, device=dev)

        _rotor_frame_bwd_kernel[(N_BH,)](
            dq_c, q_bound, rst_c, gqs_c, gql_c, gdq, gqi,
            T=T, H=H, CHUNK=CHUNK, num_warps=1,
        )

        return (
            gdq if ctx.needs_input_grad[0] else None,
            gqi if ctx.needs_input_grad[1] else None,
            None,
        )


def triton_rotor_frame_scan(
    dq: torch.Tensor,
    q_init: torch.Tensor,
    reset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Spin(3) co-moving unit-rotor frame scan via register-resident Triton kernel."""
    return _TritonRotorFrameScanFn.apply(dq, q_init, reset)


def pytorch_rotor_frame_scan(
    dq: torch.Tensor,
    q_init: torch.Tensor,
    reset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for Spin(3) unit-rotor frame scan with NaN-safe reset."""
    B, T, H, _ = dq.shape
    eye_q = dq.new_tensor([1.0, 0.0, 0.0, 0.0], dtype=q_init.dtype).view(1, 1, 4).expand(B, H, 4)
    rst_b = (reset > 0.5).view(B, T, 1, 1)
    q_cur = q_init
    outs = []
    for t in range(T):
        qi = torch.where(rst_b[:, t], eye_q, q_cur)
        p0, p1, p2, p3 = dq[:, t].unbind(-1)
        q0, q1, q2, q3 = qi.unbind(-1)
        r = torch.stack(
            (
                p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
                p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2,
                p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1,
                p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0,
            ),
            dim=-1,
        )
        q_cur = r * torch.rsqrt((r * r).sum(dim=-1, keepdim=True) + 1e-12)
        outs.append(q_cur)
    return torch.stack(outs, dim=1), q_cur


# ==============================================================================
# Step 2: Deterministic Fused Elementwise / W0 / Post-Gate / Rotor Triton Kernels
# ==============================================================================


@triton.jit
def _safe_l2_norm_fwd_kernel(
    X_ptr,
    Out_ptr,
    N_ROWS,
    EPS: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tl.arange(0, D_PAD)
    r_mask = r < N_ROWS
    c_mask = c < D
    rc_mask = r_mask[:, None] & c_mask[None, :]
    off = r[:, None] * D + c[None, :]

    x = tl.load(X_ptr + off, mask=rc_mask, other=0.0).to(tl.float32)
    nonfin_cnt = tl.sum(tl.where(c_mask[None, :] & ((x * 0.0) != 0.0), 1, 0), axis=1)
    fin_row = nonfin_cnt == 0
    s = tl.max(tl.where(c_mask[None, :], tl.abs(x), 0.0), axis=1)
    is_zero = fin_row & (s == 0.0)
    d = tl.maximum(s, EPS)
    u = x / d[:, None]
    e = EPS / d
    denom = tl.sqrt_rn(tl.sum(u * u, axis=1) + e * e)
    res = u / denom[:, None]
    nan_v = tl.full([], float("nan"), tl.float32)
    out = tl.where(is_zero[:, None], 0.0, tl.where(fin_row[:, None], res, nan_v))
    tl.store(Out_ptr + off, out.to(Out_ptr.dtype.element_ty), mask=rc_mask)


@triton.jit
def _safe_l2_norm_bwd_kernel(
    X_ptr,
    GradOut_ptr,
    GradX_ptr,
    N_ROWS,
    EPS: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tl.arange(0, D_PAD)
    r_mask = r < N_ROWS
    c_mask = c < D
    rc_mask = r_mask[:, None] & c_mask[None, :]
    off = r[:, None] * D + c[None, :]

    x = tl.load(X_ptr + off, mask=rc_mask, other=0.0).to(tl.float32)
    go = tl.load(GradOut_ptr + off, mask=rc_mask, other=0.0).to(tl.float32)
    s = tl.max(tl.where(c_mask[None, :], tl.abs(x), 0.0), axis=1)
    is_zero = s == 0.0
    d = tl.maximum(s, EPS)
    u = x / d[:, None]
    e = EPS / d
    denom = tl.sqrt_rn(tl.sum(u * u, axis=1) + e * e)
    y = u / denom[:, None]
    dot = tl.sum(tl.where(c_mask[None, :], go * y, 0.0), axis=1)
    gx = tl.where(is_zero[:, None], 0.0, (go - y * dot[:, None]) / (d * denom)[:, None])
    tl.store(GradX_ptr + off, gx.to(GradX_ptr.dtype.element_ty), mask=rc_mask)


class _TritonSafeL2NormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        D = x.shape[-1]
        D_PAD = max(2, 1 << (D - 1).bit_length())
        x_c = x.contiguous()
        N_ROWS = x_c.numel() // D
        out = torch.empty_like(x_c)
        BLOCK_R = 128
        grid = ((N_ROWS + BLOCK_R - 1) // BLOCK_R,)
        _safe_l2_norm_fwd_kernel[grid](x_c, out, N_ROWS, EPS=float(eps), D=D, D_PAD=D_PAD, BLOCK_R=BLOCK_R)
        ctx.meta = (N_ROWS, float(eps), D, D_PAD, BLOCK_R)
        ctx.save_for_backward(x_c)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        (x_c,) = ctx.saved_tensors
        N_ROWS, eps, D, D_PAD, BLOCK_R = ctx.meta
        go_c = grad_out.contiguous()
        gx = torch.empty_like(x_c)
        grid = ((N_ROWS + BLOCK_R - 1) // BLOCK_R,)
        _safe_l2_norm_bwd_kernel[grid](x_c, go_c, gx, N_ROWS, EPS=eps, D=D, D_PAD=D_PAD, BLOCK_R=BLOCK_R)
        return gx, None


def triton_safe_l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _TritonSafeL2NormFn.apply(x, eps)


@triton.jit
def _radial_l2_clip_fwd_kernel(
    V_ptr,
    Out_ptr,
    N_ROWS,
    V_MAX: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tl.arange(0, D_PAD)
    r_mask = r < N_ROWS
    c_mask = c < D
    rc_mask = r_mask[:, None] & c_mask[None, :]
    off = r[:, None] * D + c[None, :]

    v = tl.load(V_ptr + off, mask=rc_mask, other=0.0).to(tl.float32)
    nonfin_cnt = tl.sum(tl.where(c_mask[None, :] & ((v * 0.0) != 0.0), 1, 0), axis=1)
    fin_row = nonfin_cnt == 0
    s_v = tl.max(tl.where(c_mask[None, :], tl.abs(v), 0.0), axis=1)
    is_zero = fin_row & (s_v == 0.0)
    d_v = tl.maximum(s_v, V_MAX)
    u_v = v / d_v[:, None]
    e_v = V_MAX / d_v
    denom = tl.sqrt_rn(tl.sum(u_v * u_v, axis=1) + e_v * e_v)
    res = (V_MAX / denom[:, None]) * u_v
    nan_v = tl.full([], float("nan"), tl.float32)
    out = tl.where(is_zero[:, None], 0.0, tl.where(fin_row[:, None], res, nan_v))
    tl.store(Out_ptr + off, out.to(Out_ptr.dtype.element_ty), mask=rc_mask)


@triton.jit
def _radial_l2_clip_bwd_kernel(
    V_ptr,
    GradOut_ptr,
    GradV_ptr,
    N_ROWS,
    V_MAX: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tl.arange(0, D_PAD)
    r_mask = r < N_ROWS
    c_mask = c < D
    rc_mask = r_mask[:, None] & c_mask[None, :]
    off = r[:, None] * D + c[None, :]

    v = tl.load(V_ptr + off, mask=rc_mask, other=0.0).to(tl.float32)
    go = tl.load(GradOut_ptr + off, mask=rc_mask, other=0.0).to(tl.float32)
    s_v = tl.max(tl.where(c_mask[None, :], tl.abs(v), 0.0), axis=1)
    is_zero = s_v == 0.0
    d_v = tl.maximum(s_v, V_MAX)
    u_v = v / d_v[:, None]
    e_v = V_MAX / d_v
    denom = tl.sqrt_rn(tl.sum(u_v * u_v, axis=1) + e_v * e_v)
    y = (V_MAX / denom[:, None]) * u_v
    dot_y = tl.sum(tl.where(c_mask[None, :], go * y, 0.0), axis=1)
    gv = tl.where(
        is_zero[:, None],
        0.0,
        (V_MAX / (d_v * denom)[:, None]) * (go - y * (dot_y / (V_MAX * V_MAX))[:, None]),
    )
    tl.store(GradV_ptr + off, gv.to(GradV_ptr.dtype.element_ty), mask=rc_mask)


class _TritonRadialL2ClipFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, v: torch.Tensor, v_max: float = 8.0) -> torch.Tensor:
        D = v.shape[-1]
        D_PAD = max(2, 1 << (D - 1).bit_length())
        v_c = v.contiguous()
        N_ROWS = v_c.numel() // D
        out = torch.empty_like(v_c)
        BLOCK_R = 128
        grid = ((N_ROWS + BLOCK_R - 1) // BLOCK_R,)
        _radial_l2_clip_fwd_kernel[grid](v_c, out, N_ROWS, V_MAX=float(v_max), D=D, D_PAD=D_PAD, BLOCK_R=BLOCK_R)
        ctx.meta = (N_ROWS, float(v_max), D, D_PAD, BLOCK_R)
        ctx.save_for_backward(v_c)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        (v_c,) = ctx.saved_tensors
        N_ROWS, v_max, D, D_PAD, BLOCK_R = ctx.meta
        go_c = grad_out.contiguous()
        gv = torch.empty_like(v_c)
        grid = ((N_ROWS + BLOCK_R - 1) // BLOCK_R,)
        _radial_l2_clip_bwd_kernel[grid](v_c, go_c, gv, N_ROWS, V_MAX=v_max, D=D, D_PAD=D_PAD, BLOCK_R=BLOCK_R)
        return gv, None


def triton_radial_l2_clip(v: torch.Tensor, v_max: float = 8.0) -> torch.Tensor:
    return _TritonRadialL2ClipFn.apply(v, v_max)


@triton.jit
def _assoc_prep_w0_fwd_kernel(
    QKV_ptr,      # [BT, 3, H, D_H]
    QBias_ptr,    # [H, D_H]
    KBias_ptr,    # [H, D_H]
    W0_ptr,       # [H, D_H, D_H]
    QHat_ptr,     # [BT, H, D_H]
    KHat_ptr,     # [BT, H, D_H]
    VErr_ptr,     # [BT, H, D_H]
    YPrior_ptr,   # [BT, H, D_H]
    BT,
    H: tl.constexpr,
    D_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EPS: tl.constexpr,
):
    tile = tl.program_id(0)
    h = tl.program_id(1)
    n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    d = tl.arange(0, D_H)
    n_mask = n < BT
    nd_mask = n_mask[:, None]

    qb = tl.load(QBias_ptr + h * D_H + d).to(tl.float32)
    kb = tl.load(KBias_ptr + h * D_H + d).to(tl.float32)
    W0_T = tl.trans(tl.load(W0_ptr + h * (D_H * D_H) + d[:, None] * D_H + d[None, :]).to(tl.float32))

    adim = H * D_H
    base_3 = n[:, None] * (3 * adim) + h * D_H + d[None, :]
    q_raw = tl.load(QKV_ptr + base_3, mask=nd_mask, other=0.0).to(tl.float32) + qb[None, :]
    k_raw = tl.load(QKV_ptr + base_3 + adim, mask=nd_mask, other=0.0).to(tl.float32) + kb[None, :]
    v_raw = tl.load(QKV_ptr + base_3 + 2 * adim, mask=nd_mask, other=0.0).to(tl.float32)

    sq = tl.max(tl.abs(q_raw), axis=1)
    dq = tl.maximum(sq, EPS)
    uq = q_raw / dq[:, None]
    eq = EPS / dq
    rq = tl.sqrt_rn(tl.sum(uq * uq, axis=1) + eq * eq)
    q_hat = tl.where((sq == 0.0)[:, None], 0.0, uq / rq[:, None])

    sk = tl.max(tl.abs(k_raw), axis=1)
    dk = tl.maximum(sk, EPS)
    uk = k_raw / dk[:, None]
    ek = EPS / dk
    rk = tl.sqrt_rn(tl.sum(uk * uk, axis=1) + ek * ek)
    k_hat = tl.where((sk == 0.0)[:, None], 0.0, uk / rk[:, None])

    w0k = tl.dot(k_hat, W0_T, input_precision="ieee")
    y_prior = tl.dot(q_hat, W0_T, input_precision="ieee")
    v_err = v_raw - w0k

    out_off = (n[:, None] * H + h) * D_H + d[None, :]
    tl.store(QHat_ptr + out_off, q_hat, mask=nd_mask)
    tl.store(KHat_ptr + out_off, k_hat, mask=nd_mask)
    tl.store(VErr_ptr + out_off, v_err, mask=nd_mask)
    tl.store(YPrior_ptr + out_off, y_prior, mask=nd_mask)


@triton.jit
def _assoc_prep_w0_bwd_kernel(
    QKV_ptr,        # [BT, 3, H, D_H]
    QBias_ptr,      # [H, D_H]
    KBias_ptr,      # [H, D_H]
    W0_ptr,         # [H, D_H, D_H]
    GQHat_ptr,      # [BT, H, D_H]
    GKHat_ptr,      # [BT, H, D_H]
    GVErr_ptr,      # [BT, H, D_H]
    GYPrior_ptr,    # [BT, H, D_H]
    GQKV_ptr,       # [BT, 3, H, D_H]
    PartGQB_ptr,    # [N_TILES, H, D_H]
    PartGKB_ptr,    # [N_TILES, H, D_H]
    PartGW0_ptr,    # [N_TILES, H, D_H, D_H]
    BT,
    H: tl.constexpr,
    D_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EPS: tl.constexpr,
):
    tile = tl.program_id(0)
    h = tl.program_id(1)
    n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    d = tl.arange(0, D_H)
    n_mask = n < BT
    nd_mask = n_mask[:, None]

    qb = tl.load(QBias_ptr + h * D_H + d).to(tl.float32)
    kb = tl.load(KBias_ptr + h * D_H + d).to(tl.float32)
    W0 = tl.load(W0_ptr + h * (D_H * D_H) + d[:, None] * D_H + d[None, :]).to(tl.float32)

    adim = H * D_H
    base_3 = n[:, None] * (3 * adim) + h * D_H + d[None, :]
    q_in = tl.load(QKV_ptr + base_3, mask=nd_mask, other=0.0).to(tl.float32) + qb[None, :]
    k_in = tl.load(QKV_ptr + base_3 + adim, mask=nd_mask, other=0.0).to(tl.float32) + kb[None, :]

    in_off = (n[:, None] * H + h) * D_H + d[None, :]
    gq_hat = tl.load(GQHat_ptr + in_off, mask=nd_mask, other=0.0)
    gk_hat = tl.load(GKHat_ptr + in_off, mask=nd_mask, other=0.0)
    gv_err = tl.load(GVErr_ptr + in_off, mask=nd_mask, other=0.0)
    gy_prior = tl.load(GYPrior_ptr + in_off, mask=nd_mask, other=0.0)

    # Recompute q_hat, k_hat
    sq = tl.max(tl.abs(q_in), axis=1)
    dq = tl.maximum(sq, EPS)
    uq = q_in / dq[:, None]
    eq = EPS / dq
    rq = tl.sqrt_rn(tl.sum(uq * uq, axis=1) + eq * eq)
    q_hat = tl.where((sq == 0.0)[:, None], 0.0, uq / rq[:, None])

    sk = tl.max(tl.abs(k_in), axis=1)
    dk = tl.maximum(sk, EPS)
    uk = k_in / dk[:, None]
    ek = EPS / dk
    rk = tl.sqrt_rn(tl.sum(uk * uk, axis=1) + ek * ek)
    k_hat = tl.where((sk == 0.0)[:, None], 0.0, uk / rk[:, None])

    gq_eff = gq_hat + tl.dot(gy_prior, W0, input_precision="ieee")
    gk_eff = gk_hat - tl.dot(gv_err, W0, input_precision="ieee")

    dot_q = tl.sum(gq_eff * q_hat, axis=1)
    gq_in = tl.where((sq == 0.0)[:, None], 0.0, (gq_eff - q_hat * dot_q[:, None]) / (dq * rq)[:, None])
    gq_in = tl.where(nd_mask, gq_in, 0.0)

    dot_k = tl.sum(gk_eff * k_hat, axis=1)
    gk_in = tl.where((sk == 0.0)[:, None], 0.0, (gk_eff - k_hat * dot_k[:, None]) / (dk * rk)[:, None])
    gk_in = tl.where(nd_mask, gk_in, 0.0)

    gv_raw = tl.where(nd_mask, gv_err, 0.0)

    tl.store(GQKV_ptr + base_3, gq_in.to(GQKV_ptr.dtype.element_ty), mask=nd_mask)
    tl.store(GQKV_ptr + base_3 + adim, gk_in.to(GQKV_ptr.dtype.element_ty), mask=nd_mask)
    tl.store(GQKV_ptr + base_3 + 2 * adim, gv_raw.to(GQKV_ptr.dtype.element_ty), mask=nd_mask)

    tl.store(PartGQB_ptr + (tile * H + h) * D_H + d, tl.sum(gq_in, axis=0))
    tl.store(PartGKB_ptr + (tile * H + h) * D_H + d, tl.sum(gk_in, axis=0))
    gw0 = tl.dot(tl.trans(tl.where(nd_mask, gy_prior, 0.0)), q_hat, input_precision="ieee") - tl.dot(
        tl.trans(gv_raw), k_hat, input_precision="ieee"
    )
    tl.store(PartGW0_ptr + (tile * H + h) * (D_H * D_H) + d[:, None] * D_H + d[None, :], gw0)


class _TritonAssocPrepW0Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        qkv: torch.Tensor,     # [B, T, 3 * H * D_H]
        q_bias: torch.Tensor,  # [H * D_H] or [H, D_H]
        k_bias: torch.Tensor,  # [H * D_H] or [H, D_H]
        W0: torch.Tensor,      # [H, D_H, D_H]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, total_dim = qkv.shape
        H, D_H, _ = W0.shape
        assert total_dim == 3 * H * D_H and D_H == 16
        BT = B * T
        BLOCK_N = 128
        n_tiles = (BT + BLOCK_N - 1) // BLOCK_N
        dev = qkv.device

        qkv_c = qkv.contiguous()
        qb_c = q_bias.contiguous().view(H, D_H)
        kb_c = k_bias.contiguous().view(H, D_H)
        w0_c = W0.contiguous()

        q_hat = torch.empty((B, T, H, D_H), dtype=torch.float32, device=dev)
        k_hat = torch.empty((B, T, H, D_H), dtype=torch.float32, device=dev)
        v_err = torch.empty((B, T, H, D_H), dtype=torch.float32, device=dev)
        y_prior = torch.empty((B, T, H, D_H), dtype=torch.float32, device=dev)

        _assoc_prep_w0_fwd_kernel[(n_tiles, H)](
            qkv_c, qb_c, kb_c, w0_c, q_hat, k_hat, v_err, y_prior,
            BT, H=H, D_H=D_H, BLOCK_N=BLOCK_N, EPS=1e-6, num_warps=4,
        )
        ctx.meta = (B, T, BT, H, D_H, BLOCK_N, n_tiles, q_bias.shape, k_bias.shape)
        ctx.save_for_backward(qkv_c, qb_c, kb_c, w0_c)
        return q_hat, k_hat, v_err, y_prior

    @staticmethod
    def backward(
        ctx: Any,
        grad_q_hat: torch.Tensor | None,
        grad_k_hat: torch.Tensor | None,
        grad_v_err: torch.Tensor | None,
        grad_y_prior: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        B, T, BT, H, D_H, BLOCK_N, n_tiles, qb_shape, kb_shape = ctx.meta
        qkv_c, qb_c, kb_c, w0_c = ctx.saved_tensors
        dev = qkv_c.device

        def _zero_or_c(g: torch.Tensor | None) -> torch.Tensor:
            return torch.zeros((B, T, H, D_H), dtype=torch.float32, device=dev) if g is None else g.contiguous()

        gq = _zero_or_c(grad_q_hat)
        gk = _zero_or_c(grad_k_hat)
        gv = _zero_or_c(grad_v_err)
        gyp = _zero_or_c(grad_y_prior)

        gqkv = torch.empty_like(qkv_c)
        part_qb = torch.empty((n_tiles, H, D_H), dtype=torch.float32, device=dev)
        part_kb = torch.empty((n_tiles, H, D_H), dtype=torch.float32, device=dev)
        part_w0 = torch.empty((n_tiles, H, D_H, D_H), dtype=torch.float32, device=dev)

        _assoc_prep_w0_bwd_kernel[(n_tiles, H)](
            qkv_c, qb_c, kb_c, w0_c, gq, gk, gv, gyp, gqkv, part_qb, part_kb, part_w0,
            BT, H=H, D_H=D_H, BLOCK_N=BLOCK_N, EPS=1e-6, num_warps=4,
        )
        return (
            gqkv if ctx.needs_input_grad[0] else None,
            part_qb.sum(dim=0).view(qb_shape).to(q_bias_dtype(qb_c)) if ctx.needs_input_grad[1] else None,
            part_kb.sum(dim=0).view(kb_shape).to(k_bias_dtype(kb_c)) if ctx.needs_input_grad[2] else None,
            part_w0.sum(dim=0).to(w0_c.dtype) if ctx.needs_input_grad[3] else None,
        )


def q_bias_dtype(t: torch.Tensor) -> torch.dtype:
    return t.dtype


def k_bias_dtype(t: torch.Tensor) -> torch.dtype:
    return t.dtype


def triton_assoc_prep_w0(
    qkv: torch.Tensor,
    q_bias: torch.Tensor,
    k_bias: torch.Tensor,
    W0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _TritonAssocPrepW0Fn.apply(qkv, q_bias, k_bias, W0)


@triton.jit
def _assoc_post_gate_fwd_kernel(
    YPrior_ptr,  # [BT, H, D_H]
    YRes_ptr,    # [BT, H, D_H]
    RW_ptr,      # [H, D_H]
    Gate_ptr,    # [BT, H, D_H]
    Rotor_ptr,   # [BT, H, D_H]
    Out_ptr,     # [BT, H, D_H]
    BT,
    H: tl.constexpr,
    D_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_ROTOR: tl.constexpr,
):
    tile = tl.program_id(0)
    h = tl.program_id(1)
    n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    d = tl.arange(0, D_H)
    nd_mask = (n < BT)[:, None]
    off = (n[:, None] * H + h) * D_H + d[None, :]

    yp = tl.load(YPrior_ptr + off, mask=nd_mask, other=0.0).to(tl.float32)
    yr = tl.load(YRes_ptr + off, mask=nd_mask, other=0.0).to(tl.float32)
    rw = tl.load(RW_ptr + h * D_H + d).to(tl.float32)
    gr = tl.load(Gate_ptr + off, mask=nd_mask, other=0.0).to(tl.float32)

    ya = yp + yr
    r_inv = tl.rsqrt(1.0 + tl.sum(ya * ya, axis=1) / D_H)
    yn = ya * r_inv[:, None] * rw[None, :]
    og = gr * tl.sigmoid(gr)
    out = yn * og
    if HAS_ROTOR:
        out = out + tl.load(Rotor_ptr + off, mask=nd_mask, other=0.0).to(tl.float32)
    tl.store(Out_ptr + off, out.to(Out_ptr.dtype.element_ty), mask=nd_mask)


@triton.jit
def _assoc_post_gate_bwd_kernel(
    YPrior_ptr,  # [BT, H, D_H]
    YRes_ptr,    # [BT, H, D_H]
    RW_ptr,      # [H, D_H]
    Gate_ptr,    # [BT, H, D_H]
    GOut_ptr,    # [BT, H, D_H]
    GYA_ptr,     # [BT, H, D_H]
    GRes_ptr,    # [BT, H, D_H] if SEPARATE_RES
    GRotor_ptr,  # [BT, H, D_H] if CAST_ROTOR_GRAD
    GGate_ptr,   # [BT, H, D_H]
    PartGRW_ptr, # [N_TILES, H, D_H]
    BT,
    H: tl.constexpr,
    D_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SEPARATE_RES: tl.constexpr,
    CAST_ROTOR_GRAD: tl.constexpr,
):
    tile = tl.program_id(0)
    h = tl.program_id(1)
    n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    d = tl.arange(0, D_H)
    nd_mask = (n < BT)[:, None]
    off = (n[:, None] * H + h) * D_H + d[None, :]

    yp = tl.load(YPrior_ptr + off, mask=nd_mask, other=0.0).to(tl.float32)
    yr = tl.load(YRes_ptr + off, mask=nd_mask, other=0.0).to(tl.float32)
    rw = tl.load(RW_ptr + h * D_H + d).to(tl.float32)
    gr = tl.load(Gate_ptr + off, mask=nd_mask, other=0.0).to(tl.float32)
    go = tl.load(GOut_ptr + off, mask=nd_mask, other=0.0).to(tl.float32)

    ya = yp + yr
    r_inv = tl.rsqrt(1.0 + tl.sum(ya * ya, axis=1) / D_H)
    y_norm_u = ya * r_inv[:, None]
    yn = y_norm_u * rw[None, :]
    sig = tl.sigmoid(gr)
    og = gr * sig

    g_gate = tl.where(nd_mask, go * yn * sig * (1.0 + gr * (1.0 - sig)), 0.0)
    g_yn = tl.where(nd_mask, go * og, 0.0)
    tl.store(GGate_ptr + off, g_gate.to(GGate_ptr.dtype.element_ty), mask=nd_mask)
    tl.store(PartGRW_ptr + (tile * H + h) * D_H + d, tl.sum(g_yn * y_norm_u, axis=0))

    g_z = g_yn * rw[None, :]
    dot = tl.sum(g_z * y_norm_u, axis=1) / D_H
    g_ya = r_inv[:, None] * (g_z - y_norm_u * dot[:, None])
    tl.store(GYA_ptr + off, g_ya, mask=nd_mask)
    if SEPARATE_RES:
        tl.store(GRes_ptr + off, g_ya, mask=nd_mask)
    if CAST_ROTOR_GRAD:
        tl.store(GRotor_ptr + off, go, mask=nd_mask)


class _TritonAssocPostGateFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        y_prior: torch.Tensor,      # [B, T, H, D_H]
        y_res: torch.Tensor,        # [B, T, H, D_H]
        read_weight: torch.Tensor,  # [H, D_H]
        gate_raw: torch.Tensor,     # [B, T, H * D_H]
        rotor_read: torch.Tensor | None = None,  # [B, T, H, D_H]
    ) -> torch.Tensor:
        B, T, H, D_H = y_prior.shape
        BT = B * T
        BLOCK_N = 128
        n_tiles = (BT + BLOCK_N - 1) // BLOCK_N
        dev = y_prior.device

        yp_c = y_prior.contiguous()
        yr_c = y_res.contiguous()
        rw_c = read_weight.contiguous()
        gr_c = gate_raw.contiguous()
        has_rotor = rotor_read is not None
        rr_c = rotor_read.contiguous() if has_rotor else yp_c.new_empty(0)

        out = torch.empty((B, T, H * D_H), dtype=gr_c.dtype, device=dev)
        _assoc_post_gate_fwd_kernel[(n_tiles, H)](
            yp_c, yr_c, rw_c, gr_c, rr_c, out,
            BT, H=H, D_H=D_H, BLOCK_N=BLOCK_N, HAS_ROTOR=has_rotor, num_warps=4,
        )
        ctx.meta = (B, T, BT, H, D_H, BLOCK_N, n_tiles, rotor_read.dtype if has_rotor else None)
        ctx.save_for_backward(yp_c, yr_c, rw_c, gr_c)
        return out

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        B, T, BT, H, D_H, BLOCK_N, n_tiles, rotor_dtype = ctx.meta
        yp_c, yr_c, rw_c, gr_c = ctx.saved_tensors
        dev = yp_c.device

        go_c = grad_out.contiguous()
        g_ya = torch.empty_like(yp_c)
        separate_res = ctx.needs_input_grad[1] and yr_c.dtype != yp_c.dtype
        g_res = torch.empty_like(yr_c) if separate_res else g_ya
        need_rotor = rotor_dtype is not None and ctx.needs_input_grad[4]
        cast_rotor_grad = need_rotor and rotor_dtype != go_c.dtype
        g_rotor = go_c.new_empty((B, T, H, D_H), dtype=rotor_dtype) if cast_rotor_grad else go_c.view(B, T, H, D_H)
        g_gate = torch.empty_like(gr_c)
        part_rw = torch.empty((n_tiles, H, D_H), dtype=torch.float32, device=dev)

        _assoc_post_gate_bwd_kernel[(n_tiles, H)](
            yp_c, yr_c, rw_c, gr_c, go_c, g_ya, g_res, g_rotor, g_gate, part_rw,
            BT, H=H, D_H=D_H, BLOCK_N=BLOCK_N, SEPARATE_RES=separate_res,
            CAST_ROTOR_GRAD=cast_rotor_grad, num_warps=4,
        )
        return (
            g_ya if ctx.needs_input_grad[0] else None,
            g_res if ctx.needs_input_grad[1] else None,
            part_rw.sum(dim=0).to(rw_c.dtype) if ctx.needs_input_grad[2] else None,
            g_gate if ctx.needs_input_grad[3] else None,
            g_rotor if need_rotor else None,
        )


def triton_assoc_post_gate(
    y_prior: torch.Tensor,
    y_res: torch.Tensor,
    read_weight: torch.Tensor,
    gate_raw: torch.Tensor,
    rotor_read: torch.Tensor | None = None,
) -> torch.Tensor:
    return _TritonAssocPostGateFn.apply(y_prior, y_res, read_weight, gate_raw, rotor_read)


@triton.jit
def _rotor_prep_fwd_kernel(
    DqRaw_ptr,  # [BT, H, 4]
    Bias_ptr,   # [H, 4]
    Out_ptr,    # [BT, H, 4]
    BT,
    H: tl.constexpr,
    N_POL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EPS: tl.constexpr,
):
    tile = tl.program_id(0)
    h = tl.program_id(1)
    n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    c = tl.arange(0, 4)
    n_mask = n < BT
    nc_mask = n_mask[:, None]
    off = (n[:, None] * H + h) * 4 + c[None, :]

    b0 = tl.load(Bias_ptr + h * 4 + 0).to(tl.float32)
    b1 = tl.load(Bias_ptr + h * 4 + 1).to(tl.float32)
    b2 = tl.load(Bias_ptr + h * 4 + 2).to(tl.float32)
    b3 = tl.load(Bias_ptr + h * 4 + 3).to(tl.float32)

    off0 = (n * H + h) * 4
    x0 = tl.load(DqRaw_ptr + off0 + 0, mask=n_mask, other=0.0).to(tl.float32) + b0
    x1 = tl.load(DqRaw_ptr + off0 + 1, mask=n_mask, other=0.0).to(tl.float32) + b1
    x2 = tl.load(DqRaw_ptr + off0 + 2, mask=n_mask, other=0.0).to(tl.float32) + b2
    x3 = tl.load(DqRaw_ptr + off0 + 3, mask=n_mask, other=0.0).to(tl.float32) + b3

    s = tl.maximum(tl.maximum(tl.abs(x0), tl.abs(x1)), tl.maximum(tl.abs(x2), tl.abs(x3)))
    is_zero = s == 0.0
    d = tl.maximum(s, EPS)
    u0 = x0 / d
    u1 = x1 / d
    u2 = x2 / d
    u3 = x3 / d
    e = EPS / d
    r = tl.sqrt_rn(u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3 + e * e)
    i0 = tl.where(is_zero, 0.0, u0 / r)
    i1 = tl.where(is_zero, 0.0, u1 / r)
    i2 = tl.where(is_zero, 0.0, u2 / r)
    i3 = tl.where(is_zero, 0.0, u3 / r)

    if h < N_POL:
        i0_2 = i0 * i0
        o0 = i0_2 * i0_2 * i0
        ax_sq = i1 * i1 + i2 * i2 + i3 * i3
        ax_4 = ax_sq * ax_sq
        o1 = i1 * ax_4
        o2 = i2 * ax_4
        o3 = i3 * ax_4
    else:
        o0, o1, o2, o3 = i0, i1, i2, i3

    tl.store(Out_ptr + off0 + 0, o0, mask=n_mask)
    tl.store(Out_ptr + off0 + 1, o1, mask=n_mask)
    tl.store(Out_ptr + off0 + 2, o2, mask=n_mask)
    tl.store(Out_ptr + off0 + 3, o3, mask=n_mask)


@triton.jit
def _rotor_prep_bwd_kernel(
    DqRaw_ptr,     # [BT, H, 4]
    Bias_ptr,      # [H, 4]
    GradOut_ptr,   # [BT, H, 4]
    GradRaw_ptr,   # [BT, H, 4]
    PartGB_ptr,    # [N_TILES, H, 4]
    BT,
    H: tl.constexpr,
    N_POL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EPS: tl.constexpr,
):
    tile = tl.program_id(0)
    h = tl.program_id(1)
    n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n < BT
    off0 = (n * H + h) * 4

    b0 = tl.load(Bias_ptr + h * 4 + 0).to(tl.float32)
    b1 = tl.load(Bias_ptr + h * 4 + 1).to(tl.float32)
    b2 = tl.load(Bias_ptr + h * 4 + 2).to(tl.float32)
    b3 = tl.load(Bias_ptr + h * 4 + 3).to(tl.float32)

    x0 = tl.load(DqRaw_ptr + off0 + 0, mask=n_mask, other=0.0).to(tl.float32) + b0
    x1 = tl.load(DqRaw_ptr + off0 + 1, mask=n_mask, other=0.0).to(tl.float32) + b1
    x2 = tl.load(DqRaw_ptr + off0 + 2, mask=n_mask, other=0.0).to(tl.float32) + b2
    x3 = tl.load(DqRaw_ptr + off0 + 3, mask=n_mask, other=0.0).to(tl.float32) + b3

    s = tl.maximum(tl.maximum(tl.abs(x0), tl.abs(x1)), tl.maximum(tl.abs(x2), tl.abs(x3)))
    is_zero = s == 0.0
    d = tl.maximum(s, EPS)
    u0 = x0 / d
    u1 = x1 / d
    u2 = x2 / d
    u3 = x3 / d
    e = EPS / d
    r = tl.sqrt_rn(u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3 + e * e)
    i0 = tl.where(is_zero, 0.0, u0 / r)
    i1 = tl.where(is_zero, 0.0, u1 / r)
    i2 = tl.where(is_zero, 0.0, u2 / r)
    i3 = tl.where(is_zero, 0.0, u3 / r)

    go0 = tl.load(GradOut_ptr + off0 + 0, mask=n_mask, other=0.0)
    go1 = tl.load(GradOut_ptr + off0 + 1, mask=n_mask, other=0.0)
    go2 = tl.load(GradOut_ptr + off0 + 2, mask=n_mask, other=0.0)
    go3 = tl.load(GradOut_ptr + off0 + 3, mask=n_mask, other=0.0)

    if h < N_POL:
        i0_2 = i0 * i0
        gi0 = go0 * (5.0 * i0_2 * i0_2)
        ax_sq = i1 * i1 + i2 * i2 + i3 * i3
        ax_4 = ax_sq * ax_sq
        g_dot_ax = go1 * i1 + go2 * i2 + go3 * i3
        c_ax = 4.0 * ax_sq * g_dot_ax
        gi1 = go1 * ax_4 + c_ax * i1
        gi2 = go2 * ax_4 + c_ax * i2
        gi3 = go3 * ax_4 + c_ax * i3
    else:
        gi0, gi1, gi2, gi3 = go0, go1, go2, go3

    dot_i = gi0 * i0 + gi1 * i1 + gi2 * i2 + gi3 * i3
    inv_den = tl.div_rn(1.0, d * r)
    gx0 = tl.where(n_mask & (~is_zero), (gi0 - i0 * dot_i) * inv_den, 0.0)
    gx1 = tl.where(n_mask & (~is_zero), (gi1 - i1 * dot_i) * inv_den, 0.0)
    gx2 = tl.where(n_mask & (~is_zero), (gi2 - i2 * dot_i) * inv_den, 0.0)
    gx3 = tl.where(n_mask & (~is_zero), (gi3 - i3 * dot_i) * inv_den, 0.0)

    tl.store(GradRaw_ptr + off0 + 0, gx0.to(GradRaw_ptr.dtype.element_ty), mask=n_mask)
    tl.store(GradRaw_ptr + off0 + 1, gx1.to(GradRaw_ptr.dtype.element_ty), mask=n_mask)
    tl.store(GradRaw_ptr + off0 + 2, gx2.to(GradRaw_ptr.dtype.element_ty), mask=n_mask)
    tl.store(GradRaw_ptr + off0 + 3, gx3.to(GradRaw_ptr.dtype.element_ty), mask=n_mask)

    gb_off = (tile * H + h) * 4
    tl.store(PartGB_ptr + gb_off + 0, tl.sum(gx0))
    tl.store(PartGB_ptr + gb_off + 1, tl.sum(gx1))
    tl.store(PartGB_ptr + gb_off + 2, tl.sum(gx2))
    tl.store(PartGB_ptr + gb_off + 3, tl.sum(gx3))


class _TritonRotorPrepFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        dq_raw: torch.Tensor,     # [B, T, H * 4]
        frame_bias: torch.Tensor, # [H, 4]
        n_pol: int = 2,
    ) -> torch.Tensor:
        B, T, d_tot = dq_raw.shape
        H, four = frame_bias.shape
        assert d_tot == H * 4 and four == 4
        BT = B * T
        BLOCK_N = 128
        n_tiles = (BT + BLOCK_N - 1) // BLOCK_N
        dev = dq_raw.device

        dq_c = dq_raw.contiguous()
        fb_c = frame_bias.contiguous()
        out = torch.empty((B, T, H, 4), dtype=torch.float32, device=dev)
        _rotor_prep_fwd_kernel[(n_tiles, H)](
            dq_c, fb_c, out, BT, H=H, N_POL=n_pol, BLOCK_N=BLOCK_N, EPS=1e-6, num_warps=4,
        )
        ctx.meta = (B, T, BT, H, n_pol, BLOCK_N, n_tiles)
        ctx.save_for_backward(dq_c, fb_c)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        B, T, BT, H, n_pol, BLOCK_N, n_tiles = ctx.meta
        dq_c, fb_c = ctx.saved_tensors
        dev = dq_c.device

        go_c = grad_out.contiguous()
        g_raw = torch.empty_like(dq_c)
        part_gb = torch.empty((n_tiles, H, 4), dtype=torch.float32, device=dev)
        _rotor_prep_bwd_kernel[(n_tiles, H)](
            dq_c, fb_c, go_c, g_raw, part_gb, BT, H=H, N_POL=n_pol, BLOCK_N=BLOCK_N, EPS=1e-6, num_warps=4,
        )
        return (
            g_raw if ctx.needs_input_grad[0] else None,
            part_gb.sum(dim=0).to(fb_c.dtype) if ctx.needs_input_grad[1] else None,
            None,
        )


def triton_rotor_prep(dq_raw: torch.Tensor, frame_bias: torch.Tensor, n_pol: int = 2) -> torch.Tensor:
    return _TritonRotorPrepFn.apply(dq_raw, frame_bias, n_pol)


@triton.jit
def _rotor_readout_fwd_kernel(
    GSeq_ptr,     # [BT, H, 4]
    Proj_ptr,     # [H, 16, D_H]
    Gamma_ptr,    # [H]
    Out_ptr,      # [BT, H, D_H]
    BT,
    RES_SCALE: tl.constexpr,
    H: tl.constexpr,
    D_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tile = tl.program_id(0)
    h = tl.program_id(1)
    n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    s = tl.arange(0, 16)
    d = tl.arange(0, D_H)
    n_mask = n < BT

    off4 = (n * H + h) * 4
    g0 = tl.load(GSeq_ptr + off4 + 0, mask=n_mask, other=0.0)
    g1 = tl.load(GSeq_ptr + off4 + 1, mask=n_mask, other=0.0)
    g2 = tl.load(GSeq_ptr + off4 + 2, mask=n_mask, other=0.0)
    g3 = tl.load(GSeq_ptr + off4 + 3, mask=n_mask, other=0.0)

    r_idx = s // 4
    c_idx = s % 4
    gr = tl.where(r_idx == 0, g0[:, None], tl.where(r_idx == 1, g1[:, None], tl.where(r_idx == 2, g2[:, None], g3[:, None])))
    gc = tl.where(c_idx == 0, g0[:, None], tl.where(c_idx == 1, g1[:, None], tl.where(c_idx == 2, g2[:, None], g3[:, None])))
    outer = gr * gc - tl.where(r_idx == c_idx, 0.25, 0.0)[None, :]

    proj = tl.load(Proj_ptr + h * (16 * D_H) + s[:, None] * D_H + d[None, :]).to(tl.float32)
    scale_h = RES_SCALE * tl.load(Gamma_ptr + h).to(tl.float32)
    out = tl.dot(outer, proj, input_precision="ieee") * scale_h
    tl.store(Out_ptr + (n[:, None] * H + h) * D_H + d[None, :], out, mask=n_mask[:, None])


@triton.jit
def _rotor_readout_bwd_kernel(
    GSeq_ptr,      # [BT, H, 4]
    Proj_ptr,      # [H, 16, D_H]
    Gamma_ptr,     # [H]
    GOut_ptr,      # [BT, H, D_H]
    GGSeq_ptr,     # [BT, H, 4]
    PartGProj_ptr, # [N_TILES, H, 16, D_H]
    PartGGam_ptr,  # [N_TILES, H]
    BT,
    RES_SCALE: tl.constexpr,
    H: tl.constexpr,
    D_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tile = tl.program_id(0)
    h = tl.program_id(1)
    n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    s = tl.arange(0, 16)
    d = tl.arange(0, D_H)
    n_mask = n < BT
    nd_mask = n_mask[:, None]

    off4 = (n * H + h) * 4
    g0 = tl.load(GSeq_ptr + off4 + 0, mask=n_mask, other=0.0)
    g1 = tl.load(GSeq_ptr + off4 + 1, mask=n_mask, other=0.0)
    g2 = tl.load(GSeq_ptr + off4 + 2, mask=n_mask, other=0.0)
    g3 = tl.load(GSeq_ptr + off4 + 3, mask=n_mask, other=0.0)

    r_idx = s // 4
    c_idx = s % 4
    gr = tl.where(r_idx == 0, g0[:, None], tl.where(r_idx == 1, g1[:, None], tl.where(r_idx == 2, g2[:, None], g3[:, None])))
    gc = tl.where(c_idx == 0, g0[:, None], tl.where(c_idx == 1, g1[:, None], tl.where(c_idx == 2, g2[:, None], g3[:, None])))
    outer = tl.where(nd_mask, gr * gc - tl.where(r_idx == c_idx, 0.25, 0.0)[None, :], 0.0)

    proj = tl.load(Proj_ptr + h * (16 * D_H) + s[:, None] * D_H + d[None, :]).to(tl.float32)
    gam = tl.load(Gamma_ptr + h).to(tl.float32)
    scale_h = RES_SCALE * gam
    go = tl.load(GOut_ptr + (n[:, None] * H + h) * D_H + d[None, :], mask=nd_mask, other=0.0)

    raw = tl.dot(outer, proj, input_precision="ieee")
    tl.store(PartGGam_ptr + tile * H + h, RES_SCALE * tl.sum(go * raw))

    g_raw = tl.where(nd_mask, go * scale_h, 0.0)
    tl.store(PartGProj_ptr + (tile * H + h) * (16 * D_H) + s[:, None] * D_H + d[None, :], tl.dot(tl.trans(outer), g_raw, input_precision="ieee"))

    g_out16 = tl.dot(g_raw, tl.trans(proj), input_precision="ieee")  # [BLOCK_N, 16]
    # gg_k = sum_c (g_out[k, c] + g_out[c, k]) * g_c
    # Decompose indices r*4+c cleanly for each k=0..3:
    gg0 = (
        2.0 * tl.sum(tl.where(s == 0, g_out16, 0.0), axis=1) * g0
        + tl.sum(tl.where((s == 1) | (s == 4), g_out16, 0.0), axis=1) * g1
        + tl.sum(tl.where((s == 2) | (s == 8), g_out16, 0.0), axis=1) * g2
        + tl.sum(tl.where((s == 3) | (s == 12), g_out16, 0.0), axis=1) * g3
    )
    gg1 = (
        tl.sum(tl.where((s == 1) | (s == 4), g_out16, 0.0), axis=1) * g0
        + 2.0 * tl.sum(tl.where(s == 5, g_out16, 0.0), axis=1) * g1
        + tl.sum(tl.where((s == 6) | (s == 9), g_out16, 0.0), axis=1) * g2
        + tl.sum(tl.where((s == 7) | (s == 13), g_out16, 0.0), axis=1) * g3
    )
    gg2 = (
        tl.sum(tl.where((s == 2) | (s == 8), g_out16, 0.0), axis=1) * g0
        + tl.sum(tl.where((s == 6) | (s == 9), g_out16, 0.0), axis=1) * g1
        + 2.0 * tl.sum(tl.where(s == 10, g_out16, 0.0), axis=1) * g2
        + tl.sum(tl.where((s == 11) | (s == 14), g_out16, 0.0), axis=1) * g3
    )
    gg3 = (
        tl.sum(tl.where((s == 3) | (s == 12), g_out16, 0.0), axis=1) * g0
        + tl.sum(tl.where((s == 7) | (s == 13), g_out16, 0.0), axis=1) * g1
        + tl.sum(tl.where((s == 11) | (s == 14), g_out16, 0.0), axis=1) * g2
        + 2.0 * tl.sum(tl.where(s == 15, g_out16, 0.0), axis=1) * g3
    )
    tl.store(GGSeq_ptr + off4 + 0, gg0, mask=n_mask)
    tl.store(GGSeq_ptr + off4 + 1, gg1, mask=n_mask)
    tl.store(GGSeq_ptr + off4 + 2, gg2, mask=n_mask)
    tl.store(GGSeq_ptr + off4 + 3, gg3, mask=n_mask)


class _TritonRotorReadoutFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        G_seq: torch.Tensor,       # [B, T, H, 4]
        rotor_proj: torch.Tensor,  # [H, 16, D_H]
        gamma_frame: torch.Tensor, # [H]
        residual_scale: float,
    ) -> torch.Tensor:
        B, T, H, four = G_seq.shape
        D_H = rotor_proj.shape[-1]
        assert four == 4 and D_H == 16
        BT = B * T
        BLOCK_N = 64
        n_tiles = (BT + BLOCK_N - 1) // BLOCK_N
        dev = G_seq.device

        gs_c = G_seq.contiguous()
        rp_c = rotor_proj.contiguous()
        gf_c = gamma_frame.contiguous()
        out = torch.empty((B, T, H, D_H), dtype=torch.float32, device=dev)

        _rotor_readout_fwd_kernel[(n_tiles, H)](
            gs_c, rp_c, gf_c, out, BT, RES_SCALE=float(residual_scale), H=H, D_H=D_H, BLOCK_N=BLOCK_N, num_warps=4,
        )
        ctx.meta = (B, T, BT, H, D_H, float(residual_scale), BLOCK_N, n_tiles)
        ctx.save_for_backward(gs_c, rp_c, gf_c)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        B, T, BT, H, D_H, res_scale, BLOCK_N, n_tiles = ctx.meta
        gs_c, rp_c, gf_c = ctx.saved_tensors
        dev = gs_c.device

        go_c = grad_out.contiguous()
        g_gs = torch.empty_like(gs_c)
        part_proj = torch.empty((n_tiles, H, 16, D_H), dtype=torch.float32, device=dev)
        part_gam = torch.empty((n_tiles, H), dtype=torch.float32, device=dev)

        _rotor_readout_bwd_kernel[(n_tiles, H)](
            gs_c, rp_c, gf_c, go_c, g_gs, part_proj, part_gam,
            BT, RES_SCALE=res_scale, H=H, D_H=D_H, BLOCK_N=BLOCK_N, num_warps=4,
        )
        return (
            g_gs if ctx.needs_input_grad[0] else None,
            part_proj.sum(dim=0).to(rp_c.dtype) if ctx.needs_input_grad[1] else None,
            part_gam.sum(dim=0).to(gf_c.dtype) if ctx.needs_input_grad[2] else None,
            None,
        )


def triton_rotor_readout(
    G_seq: torch.Tensor,
    rotor_proj: torch.Tensor,
    gamma_frame: torch.Tensor,
    residual_scale: float,
) -> torch.Tensor:
    return _TritonRotorReadoutFn.apply(G_seq, rotor_proj, gamma_frame, residual_scale)


@triton.jit
def _cel_write_gate_soft_fwd_kernel(
    Eta_ptr,       # [N, 8, A] (strided outer N)
    Ell_ptr,       # [N, 8, A]
    UW_ptr,        # [N, 8, A]
    Tau_ptr,       # [1]
    Lam_ptr,       # [N, 8, A]
    Omega_ptr,     # [N, 8, A, 1]
    N_BTH,
    STRIDE_ETA,
    STRIDE_ELL,
    STRIDE_UW,
    A: tl.constexpr,
    C_A: tl.constexpr,
    EPS_G: tl.constexpr,
    COMPETE: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // A
    a = pid % A
    j = tl.arange(0, 8)
    tau = tl.load(Tau_ptr)

    eta = tl.load(Eta_ptr + n * STRIDE_ETA + j * A + a).to(tl.float32)
    ell = tl.load(Ell_ptr + n * STRIDE_ELL + j * A + a).to(tl.float32)
    uw = tl.load(UW_ptr + n * STRIDE_UW + j * A + a).to(tl.float32)

    z = eta / tau
    if COMPETE:
        m = tl.maximum(0.0, tl.max(z, axis=0))
        ez = tl.exp(z - m)
        denom = tl.exp(-m) + tl.sum(ez, axis=0)
        g = ez / denom
    else:
        g = tl.sigmoid(z)

    tlam = tl.sigmoid(ell)
    rho = tl.sigmoid(uw)
    lam = 1.0 - g * (1.0 - tlam)
    om = rho * C_A * (1.0 - lam) * (g / (g + EPS_G))

    out_off = pid * 8 + j  # wait: output layout must be [N, 8, A] -> (n * 8 + j) * A + a
    off_na = (n * 8 + j) * A + a
    tl.store(Lam_ptr + off_na, lam)
    tl.store(Omega_ptr + off_na, om)


@triton.jit
def _cel_write_gate_soft_bwd_kernel(
    Eta_ptr,       # [N, 8, A]
    Ell_ptr,       # [N, 8, A]
    UW_ptr,        # [N, 8, A]
    Tau_ptr,       # [1]
    GLam_ptr,      # [N, 8, A]
    GOmega_ptr,    # [N, 8, A, 1]
    GEta_ptr,      # [N, 8, A]
    GEll_ptr,      # [N, 8, A]
    GUW_ptr,       # [N, 8, A]
    PartGTau_ptr,  # [N_NA]
    STRIDE_ETA,
    STRIDE_ELL,
    STRIDE_UW,
    A: tl.constexpr,
    C_A: tl.constexpr,
    EPS_G: tl.constexpr,
    COMPETE: tl.constexpr,
    NEED_TAU_G: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // A
    a = pid % A
    j = tl.arange(0, 8)
    tau = tl.load(Tau_ptr)

    eta = tl.load(Eta_ptr + n * STRIDE_ETA + j * A + a).to(tl.float32)
    ell = tl.load(Ell_ptr + n * STRIDE_ELL + j * A + a).to(tl.float32)
    uw = tl.load(UW_ptr + n * STRIDE_UW + j * A + a).to(tl.float32)

    z = eta / tau
    if COMPETE:
        m = tl.maximum(0.0, tl.max(z, axis=0))
        ez = tl.exp(z - m)
        denom = tl.exp(-m) + tl.sum(ez, axis=0)
        g = ez / denom
    else:
        g = tl.sigmoid(z)

    tlam = tl.sigmoid(ell)
    rho = tl.sigmoid(uw)
    one_m_tlam = 1.0 - tlam
    lam = 1.0 - g * one_m_tlam
    one_m_lam = 1.0 - lam
    g_pe = g + EPS_G
    q = g / g_pe

    off_na = (n * 8 + j) * A + a
    glam = tl.load(GLam_ptr + off_na)
    gom = tl.load(GOmega_ptr + off_na)

    grho = gom * C_A * one_m_lam
    guw = grho * rho * (1.0 - rho)

    glam_tot = glam - gom * (rho * C_A * q)
    gtlam = glam_tot * g
    gell = gtlam * tlam * one_m_tlam

    gg = glam_tot * (-one_m_tlam) + gom * (rho * C_A * one_m_lam) * (EPS_G / (g_pe * g_pe))
    if COMPETE:
        dot_g = tl.sum(g * gg, axis=0)
        gz = g * (gg - dot_g)
    else:
        gz = gg * g * (1.0 - g)

    geta = gz / tau
    tl.store(GEta_ptr + off_na, geta.to(GEta_ptr.dtype.element_ty))
    tl.store(GEll_ptr + off_na, gell.to(GEll_ptr.dtype.element_ty))
    tl.store(GUW_ptr + off_na, guw.to(GUW_ptr.dtype.element_ty))
    if NEED_TAU_G:
        tl.store(PartGTau_ptr + pid, -tl.sum(gz * z, axis=0) / tau)


class _TritonCELWriteGateSoftFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        eta: torch.Tensor,   # [B, T, H, 8, A, 1]
        ell: torch.Tensor,   # [B, T, H, 8, A]
        u_w: torch.Tensor,   # [B, T, H, 8, A]
        tau_gate: torch.Tensor,
        c_a: float,
        slot_compete_write: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, J, A, K = eta.shape
        assert J == 8 and K == 1
        N_BTH = B * T * H
        N_NA = N_BTH * A
        dev = eta.device

        eta_v = eta.squeeze(-1).reshape(N_BTH, 8, A)
        if eta_v.stride(-1) != 1 or eta_v.stride(-2) != A:
            eta_v = eta_v.contiguous()
        ell_r = ell.reshape(N_BTH, 8, A)
        if ell_r.stride(-1) != 1 or ell_r.stride(-2) != A:
            ell_r = ell_r.contiguous()
        u_w_r = u_w.reshape(N_BTH, 8, A)
        if u_w_r.stride(-1) != 1 or u_w_r.stride(-2) != A:
            u_w_r = u_w_r.contiguous()
        s_eta = eta_v.stride(0)
        s_ell = ell_r.stride(0)
        s_uw = u_w_r.stride(0)

        tau_t = (
            tau_gate
            if (isinstance(tau_gate, torch.Tensor) and tau_gate.is_cuda and tau_gate.dtype == torch.float32 and tau_gate.ndim == 0)
            else torch.tensor(float(tau_gate), dtype=torch.float32, device=dev)
        )

        lam = torch.empty((B, T, H, 8, A), dtype=torch.float32, device=dev)
        omega = torch.empty((B, T, H, 8, A, 1), dtype=torch.float32, device=dev)
        _cel_write_gate_soft_fwd_kernel[(N_NA,)](
            eta_v, ell_r, u_w_r, tau_t, lam, omega, N_BTH, s_eta, s_ell, s_uw,
            A=A, C_A=float(c_a), EPS_G=1e-8, COMPETE=slot_compete_write, num_warps=1,
        )
        ctx.meta = (B, T, H, A, N_NA, s_eta, s_ell, s_uw, float(c_a), slot_compete_write)
        ctx.save_for_backward(eta_v, ell_r, u_w_r, tau_t)
        return lam, omega

    @staticmethod
    def backward(
        ctx: Any,
        grad_lam: torch.Tensor | None,
        grad_omega: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None]:
        B, T, H, A, N_NA, s_eta, s_ell, s_uw, c_a, compete = ctx.meta
        eta_v, ell_r, u_w_r, tau_t = ctx.saved_tensors
        dev = eta_v.device

        glam_c = torch.zeros((B, T, H, 8, A), dtype=torch.float32, device=dev) if grad_lam is None else grad_lam.contiguous()
        gom_c = torch.zeros((B, T, H, 8, A, 1), dtype=torch.float32, device=dev) if grad_omega is None else grad_omega.contiguous()

        geta = torch.empty((B, T, H, 8, A, 1), dtype=eta_v.dtype, device=dev)
        gell = torch.empty((B, T, H, 8, A), dtype=ell_r.dtype, device=dev)
        guw = torch.empty((B, T, H, 8, A), dtype=u_w_r.dtype, device=dev)
        need_tau_g = ctx.needs_input_grad[3]
        part_tau = torch.empty((N_NA,), dtype=torch.float32, device=dev) if need_tau_g else glam_c.new_empty(0)

        _cel_write_gate_soft_bwd_kernel[(N_NA,)](
            eta_v, ell_r, u_w_r, tau_t, glam_c, gom_c, geta, gell, guw, part_tau,
            s_eta, s_ell, s_uw, A=A, C_A=c_a, EPS_G=1e-8, COMPETE=compete, NEED_TAU_G=need_tau_g, num_warps=1,
        )
        gtau = part_tau.sum().to(tau_t.dtype) if need_tau_g else None
        return (
            geta if ctx.needs_input_grad[0] else None,
            gell if ctx.needs_input_grad[1] else None,
            guw if ctx.needs_input_grad[2] else None,
            gtau,
            None,
            None,
        )


def triton_cel_write_gate_soft(
    eta: torch.Tensor,
    ell: torch.Tensor,
    u_w: torch.Tensor,
    tau_gate: torch.Tensor | float,
    c_a: float,
    slot_compete_write: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _TritonCELWriteGateSoftFn.apply(eta, ell, u_w, tau_gate, c_a, slot_compete_write)


@triton.jit
def _rmsnorm_causal_conv4_fwd_kernel(
    X_ptr,        # [B, T, W]
    WNorm_ptr,    # [W]
    CW_ptr,       # [W, 4]
    Tail_ptr,     # [B, 3, W]
    Local_ptr,    # [B, T, W]
    NormX_ptr,    # [B, T, W]
    NewTail_ptr,  # [B, 3, W] fp32
    T,
    W: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_T: tl.constexpr,
    EPS: tl.constexpr,
):
    b = tl.program_id(0)
    tile = tl.program_id(1)
    t0 = tile * BLOCK_T
    w = tl.arange(0, BLOCK_W)
    w_mask = w < W
    inv_w = 1.0 / W

    wn = tl.load(WNorm_ptr + w, mask=w_mask, other=0.0).to(tl.float32)
    cw0 = tl.load(CW_ptr + w * 4 + 0, mask=w_mask, other=0.0).to(tl.float32)
    cw1 = tl.load(CW_ptr + w * 4 + 1, mask=w_mask, other=0.0).to(tl.float32)
    cw2 = tl.load(CW_ptr + w * 4 + 2, mask=w_mask, other=0.0).to(tl.float32)
    cw3 = tl.load(CW_ptr + w * 4 + 3, mask=w_mask, other=0.0).to(tl.float32)

    base_x = b * T * W
    base_tail = b * 3 * W

    # Preload 3 historical normalized vectors (t0 - 3, t0 - 2, t0 - 1)
    r_m3 = tl.zeros((BLOCK_W,), dtype=tl.float32)
    r_m2 = tl.zeros((BLOCK_W,), dtype=tl.float32)
    r_m1 = tl.zeros((BLOCK_W,), dtype=tl.float32)

    for back in tl.static_range(3):
        t_h = t0 - 3 + back
        if t_h < 0:
            v_h = tl.load(Tail_ptr + base_tail + (t_h + 3) * W + w, mask=w_mask, other=0.0).to(tl.float32)
        else:
            x_h = tl.load(X_ptr + base_x + t_h * W + w, mask=w_mask, other=0.0).to(tl.float32)
            r_h = tl.rsqrt(tl.sum(x_h * x_h, axis=0) * inv_w + EPS)
            v_h = x_h * r_h * wn
        if back == 0:
            r_m3 = v_h
        elif back == 1:
            r_m2 = v_h
        else:
            r_m1 = v_h

    for k in range(BLOCK_T):
        t = t0 + k
        if t < T:
            x_cur = tl.load(X_ptr + base_x + t * W + w, mask=w_mask, other=0.0).to(tl.float32)
            r_inv = tl.rsqrt(tl.sum(x_cur * x_cur, axis=0) * inv_w + EPS)
            r_cur = x_cur * r_inv * wn
            loc = cw0 * r_m3 + cw1 * r_m2 + cw2 * r_m1 + cw3 * r_cur
            off_cur = base_x + t * W + w
            tl.store(NormX_ptr + off_cur, r_cur.to(NormX_ptr.dtype.element_ty), mask=w_mask)
            tl.store(Local_ptr + off_cur, loc.to(Local_ptr.dtype.element_ty), mask=w_mask)
            if t >= T - 3:
                tl.store(NewTail_ptr + base_tail + (t - (T - 3)) * W + w, r_cur, mask=w_mask)
            r_m3 = r_m2
            r_m2 = r_m1
            r_m1 = r_cur


@triton.jit
def _rmsnorm_causal_conv4_bwd_kernel(
    X_ptr,         # [B, T, W]
    WNorm_ptr,     # [W]
    CW_ptr,        # [W, 4]
    Tail_ptr,      # [B, 3, W]
    GLoc_ptr,      # [B, T, W]
    GNormX_ptr,    # [B, T, W]
    GNewTail_ptr,  # [B, 3, W]
    GX_ptr,        # [B, T, W]
    GTail_ptr,     # [B, 3, W]
    PartGWN_ptr,   # [N_TILES_TOT, W]
    PartGCW_ptr,   # [N_TILES_TOT, W, 4]
    T,
    N_TILES,
    W: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_T: tl.constexpr,
    EPS: tl.constexpr,
    HAS_GNX: tl.constexpr,
    HAS_GNT: tl.constexpr,
):
    b = tl.program_id(0)
    tile = tl.program_id(1)
    t0 = tile * BLOCK_T
    pid_tot = b * N_TILES + tile
    w = tl.arange(0, BLOCK_W)
    w_mask = w < W
    inv_w = 1.0 / W

    wn = tl.load(WNorm_ptr + w, mask=w_mask, other=0.0).to(tl.float32)
    cw0 = tl.load(CW_ptr + w * 4 + 0, mask=w_mask, other=0.0).to(tl.float32)
    cw1 = tl.load(CW_ptr + w * 4 + 1, mask=w_mask, other=0.0).to(tl.float32)
    cw2 = tl.load(CW_ptr + w * 4 + 2, mask=w_mask, other=0.0).to(tl.float32)
    cw3 = tl.load(CW_ptr + w * 4 + 3, mask=w_mask, other=0.0).to(tl.float32)

    base_x = b * T * W
    base_tail = b * 3 * W

    if tile == 0:
        gl0 = tl.load(GLoc_ptr + base_x + 0 * W + w, mask=w_mask, other=0.0).to(tl.float32)
        gl1 = tl.load(GLoc_ptr + base_x + 1 * W + w, mask=w_mask, other=0.0).to(tl.float32)
        gl2 = tl.load(GLoc_ptr + base_x + 2 * W + w, mask=w_mask, other=0.0).to(tl.float32)
        tl.store(GTail_ptr + base_tail + 0 * W + w, cw0 * gl0, mask=w_mask)
        tl.store(GTail_ptr + base_tail + 1 * W + w, cw0 * gl1 + cw1 * gl0, mask=w_mask)
        tl.store(GTail_ptr + base_tail + 2 * W + w, cw0 * gl2 + cw1 * gl1 + cw2 * gl0, mask=w_mask)

    r_m3 = tl.zeros((BLOCK_W,), dtype=tl.float32)
    r_m2 = tl.zeros((BLOCK_W,), dtype=tl.float32)
    r_m1 = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for back in tl.static_range(3):
        t_h = t0 - 3 + back
        if t_h < 0:
            v_h = tl.load(Tail_ptr + base_tail + (t_h + 3) * W + w, mask=w_mask, other=0.0).to(tl.float32)
        else:
            x_h = tl.load(X_ptr + base_x + t_h * W + w, mask=w_mask, other=0.0).to(tl.float32)
            r_h = tl.rsqrt(tl.sum(x_h * x_h, axis=0) * inv_w + EPS)
            v_h = x_h * r_h * wn
        if back == 0:
            r_m3 = v_h
        elif back == 1:
            r_m2 = v_h
        else:
            r_m1 = v_h

    acc_gwn = tl.zeros((BLOCK_W,), dtype=tl.float32)
    acc_cw0 = tl.zeros((BLOCK_W,), dtype=tl.float32)
    acc_cw1 = tl.zeros((BLOCK_W,), dtype=tl.float32)
    acc_cw2 = tl.zeros((BLOCK_W,), dtype=tl.float32)
    acc_cw3 = tl.zeros((BLOCK_W,), dtype=tl.float32)

    for k in range(BLOCK_T):
        t = t0 + k
        if t < T:
            x_cur = tl.load(X_ptr + base_x + t * W + w, mask=w_mask, other=0.0).to(tl.float32)
            r_inv = tl.rsqrt(tl.sum(x_cur * x_cur, axis=0) * inv_w + EPS)
            x_hat = x_cur * r_inv
            r_cur = x_hat * wn

            gl0 = tl.load(GLoc_ptr + base_x + t * W + w, mask=w_mask, other=0.0).to(tl.float32)
            gl1 = tl.load(GLoc_ptr + base_x + (t + 1) * W + w, mask=w_mask & (t + 1 < T), other=0.0).to(tl.float32)
            gl2 = tl.load(GLoc_ptr + base_x + (t + 2) * W + w, mask=w_mask & (t + 2 < T), other=0.0).to(tl.float32)
            gl3 = tl.load(GLoc_ptr + base_x + (t + 3) * W + w, mask=w_mask & (t + 3 < T), other=0.0).to(tl.float32)

            acc_cw0 += gl0 * r_m3
            acc_cw1 += gl0 * r_m2
            acc_cw2 += gl0 * r_m1
            acc_cw3 += gl0 * r_cur

            g_norm = cw3 * gl0 + cw2 * gl1 + cw1 * gl2 + cw0 * gl3
            if HAS_GNX:
                g_norm += tl.load(GNormX_ptr + base_x + t * W + w, mask=w_mask, other=0.0).to(tl.float32)
            if HAS_GNT:
                if t >= T - 3:
                    g_norm += tl.load(GNewTail_ptr + base_tail + (t - (T - 3)) * W + w, mask=w_mask, other=0.0).to(tl.float32)

            acc_gwn += g_norm * x_hat
            w_g = g_norm * wn
            dot_c = tl.sum(w_g * x_hat, axis=0) * inv_w
            gx = r_inv * (w_g - x_hat * dot_c)
            tl.store(GX_ptr + base_x + t * W + w, gx.to(GX_ptr.dtype.element_ty), mask=w_mask)

            r_m3 = r_m2
            r_m2 = r_m1
            r_m1 = r_cur

    tl.store(PartGWN_ptr + pid_tot * W + w, acc_gwn, mask=w_mask)
    off_cw = pid_tot * W * 4 + w * 4
    tl.store(PartGCW_ptr + off_cw + 0, acc_cw0, mask=w_mask)
    tl.store(PartGCW_ptr + off_cw + 1, acc_cw1, mask=w_mask)
    tl.store(PartGCW_ptr + off_cw + 2, acc_cw2, mask=w_mask)
    tl.store(PartGCW_ptr + off_cw + 3, acc_cw3, mask=w_mask)


class _TritonRMSNormCausalConv4Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        conv_weight: torch.Tensor,
        tail: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, W = x.shape
        BLOCK_W = triton.next_power_of_2(W)
        BLOCK_T = 16 if T >= 16 else max(4, T)
        n_tiles = (T + BLOCK_T - 1) // BLOCK_T
        dev = x.device

        x_c = x.contiguous()
        wn_c = norm_weight.contiguous()
        cw_c = conv_weight.contiguous()
        tail_c = tail.contiguous()

        local = torch.empty_like(x_c)
        norm_x = torch.empty_like(x_c)
        new_tail = torch.empty((B, 3, W), dtype=torch.float32, device=dev)

        _rmsnorm_causal_conv4_fwd_kernel[(B, n_tiles)](
            x_c, wn_c, cw_c, tail_c, local, norm_x, new_tail,
            T, W=W, BLOCK_W=BLOCK_W, BLOCK_T=BLOCK_T, EPS=float(eps), num_warps=2,
        )
        ctx.meta = (B, T, W, BLOCK_W, BLOCK_T, n_tiles, float(eps))
        ctx.save_for_backward(x_c, wn_c, cw_c, tail_c)
        return local, norm_x, new_tail

    @staticmethod
    def backward(
        ctx: Any,
        grad_local: torch.Tensor | None,
        grad_norm_x: torch.Tensor | None,
        grad_new_tail: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        B, T, W, BLOCK_W, BLOCK_T, n_tiles, eps = ctx.meta
        x_c, wn_c, cw_c, tail_c = ctx.saved_tensors
        dev = x_c.device

        gl_c = torch.zeros_like(x_c) if grad_local is None else grad_local.contiguous()
        has_gnx = grad_norm_x is not None
        gnx_c = grad_norm_x.contiguous() if has_gnx else gl_c.new_empty(0)
        has_gnt = grad_new_tail is not None
        gnt_c = grad_new_tail.contiguous() if has_gnt else tail_c.new_empty(0)

        gx = torch.empty_like(x_c)
        gtail = torch.empty_like(tail_c)
        part_gwn = torch.empty((B * n_tiles, W), dtype=torch.float32, device=dev)
        part_gcw = torch.empty((B * n_tiles, W, 4), dtype=torch.float32, device=dev)

        _rmsnorm_causal_conv4_bwd_kernel[(B, n_tiles)](
            x_c, wn_c, cw_c, tail_c, gl_c, gnx_c, gnt_c, gx, gtail, part_gwn, part_gcw,
            T, n_tiles, W=W, BLOCK_W=BLOCK_W, BLOCK_T=BLOCK_T, EPS=eps,
            HAS_GNX=has_gnx, HAS_GNT=has_gnt, num_warps=2,
        )
        return (
            gx if ctx.needs_input_grad[0] else None,
            part_gwn.sum(dim=0).to(wn_c.dtype) if ctx.needs_input_grad[1] else None,
            part_gcw.sum(dim=0).to(cw_c.dtype) if ctx.needs_input_grad[2] else None,
            gtail if ctx.needs_input_grad[3] else None,
            None,
        )


def triton_rmsnorm_causal_conv4(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    tail: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _TritonRMSNormCausalConv4Fn.apply(x, norm_weight, conv_weight, tail, eps)


@triton.jit
def _cel_prep_w0_fwd_kernel(
    U_ptr,        # [BT, H, P_IN]
    W0_ptr,       # [H, A, M_A, B_A]
    KHat_ptr,     # [BT, H, A, B_A]
    DvErr_ptr,    # [BT, H, A, M_A]
    QHat_ptr,     # [BT, H, A, B_A]
    YPrior_ptr,   # [BT, H, A, M_A]
    RRead_ptr,    # [BT, H, 8]
    BT,
    H: tl.constexpr,
    A: tl.constexpr,
    P_IN: tl.constexpr,
    PROP_OFF: tl.constexpr,
    B_A: tl.constexpr,
    M_A: tl.constexpr,
    B_PAD: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_R: tl.constexpr,
    EPS: tl.constexpr,
    V_MAX: tl.constexpr,
):
    tile = tl.program_id(0)
    h = tl.program_id(1)
    a = tl.program_id(2)
    r = tile * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r < BT

    bb = tl.arange(0, B_PAD)
    mm = tl.arange(0, M_PAD)
    b_mask = bb < B_A
    m_mask = mm < M_A
    rb_mask = r_mask[:, None] & b_mask[None, :]
    rm_mask = r_mask[:, None] & m_mask[None, :]

    base_u = (r * H + h) * P_IN + PROP_OFF
    k_off = base_u[:, None] + a * B_A + bb[None, :]
    v_off = base_u[:, None] + A * B_A + a * M_A + mm[None, :]
    q_off = base_u[:, None] + A * (B_A + M_A) + a * B_A + bb[None, :]

    k_raw = tl.load(U_ptr + k_off, mask=rb_mask, other=0.0).to(tl.float32)
    v_raw = tl.load(U_ptr + v_off, mask=rm_mask, other=0.0).to(tl.float32)
    q_raw = tl.load(U_ptr + q_off, mask=rb_mask, other=0.0).to(tl.float32)

    w0 = tl.load(
        W0_ptr + (h * A + a) * (M_A * B_A) + mm[:, None] * B_A + bb[None, :],
        mask=m_mask[:, None] & b_mask[None, :],
        other=0.0,
    ).to(tl.float32)  # [M_PAD, B_PAD]

    # safe_l2_norm(k)
    k_nf = tl.sum(tl.where(b_mask[None, :] & ((k_raw * 0.0) != 0.0), 1, 0), axis=1) == 0
    s_k = tl.max(tl.where(b_mask[None, :], tl.abs(k_raw), 0.0), axis=1)
    kz = k_nf & (s_k == 0.0)
    dk = tl.maximum(s_k, EPS)
    uk = k_raw / dk[:, None]
    ek = EPS / dk
    k_hat = uk / tl.sqrt_rn(tl.sum(uk * uk, axis=1) + ek * ek)[:, None]
    nan_v = tl.full([], float("nan"), tl.float32)
    k_hat = tl.where(kz[:, None], 0.0, tl.where(k_nf[:, None], k_hat, nan_v))

    # radial_l2_clip(v)
    v_nf = tl.sum(tl.where(m_mask[None, :] & ((v_raw * 0.0) != 0.0), 1, 0), axis=1) == 0
    s_v = tl.max(tl.where(m_mask[None, :], tl.abs(v_raw), 0.0), axis=1)
    vz = v_nf & (s_v == 0.0)
    dv_s = tl.maximum(s_v, V_MAX)
    uv = v_raw / dv_s[:, None]
    ev = V_MAX / dv_s
    v_tilde = (V_MAX / tl.sqrt_rn(tl.sum(uv * uv, axis=1) + ev * ev)[:, None]) * uv
    v_tilde = tl.where(vz[:, None], 0.0, tl.where(v_nf[:, None], v_tilde, nan_v))

    # safe_l2_norm(q)
    q_nf = tl.sum(tl.where(b_mask[None, :] & ((q_raw * 0.0) != 0.0), 1, 0), axis=1) == 0
    s_q = tl.max(tl.where(b_mask[None, :], tl.abs(q_raw), 0.0), axis=1)
    qz = q_nf & (s_q == 0.0)
    dq = tl.maximum(s_q, EPS)
    uq = q_raw / dq[:, None]
    eq = EPS / dq
    q_hat = uq / tl.sqrt_rn(tl.sum(uq * uq, axis=1) + eq * eq)[:, None]
    q_hat = tl.where(qz[:, None], 0.0, tl.where(q_nf[:, None], q_hat, nan_v))

    # W0 matmuls: [BLOCK_R, B_PAD] @ [B_PAD, M_PAD] -> [BLOCK_R, M_PAD]
    k_for_w0 = tl.where(b_mask[None, :], k_hat, 0.0)
    q_for_w0 = tl.where(q_nf[:, None] & b_mask[None, :], q_hat, 0.0)
    w0_k = tl.sum(k_for_w0[:, None, :] * w0[None, :, :], axis=2)
    dv_err = v_tilde - w0_k
    y_prior = tl.where(q_nf[:, None], tl.sum(q_for_w0[:, None, :] * w0[None, :, :], axis=2), 0.0)

    out_b = ((r * H + h) * A + a)[:, None] * B_A + bb[None, :]
    out_m = ((r * H + h) * A + a)[:, None] * M_A + mm[None, :]
    tl.store(KHat_ptr + out_b, k_hat, mask=rb_mask)
    tl.store(QHat_ptr + out_b, q_hat, mask=rb_mask)
    tl.store(DvErr_ptr + out_m, dv_err, mask=rm_mask)
    tl.store(YPrior_ptr + out_m, y_prior, mask=rm_mask)

    if a == 0:
        jj = tl.arange(0, 8)
        s_off = base_u[:, None] + A * (2 * B_A + M_A) + 8 * A + jj[None, :]
        rj_mask = r_mask[:, None] & (jj[None, :] < 8)
        s_read = tl.load(U_ptr + s_off, mask=rj_mask, other=-1e9).to(tl.float32)
        s_max = tl.max(s_read, axis=1)[:, None]
        ex = tl.exp(s_read - s_max)
        r_read = ex / tl.sum(ex, axis=1)[:, None]
        tl.store(RRead_ptr + (r * H + h)[:, None] * 8 + jj[None, :], r_read, mask=r_mask[:, None])


@triton.jit
def _cel_prep_w0_bwd_kernel(
    U_ptr,         # [BT, H, P_IN]
    W0_ptr,        # [H, A, M_A, B_A]
    RRead_ptr,     # [BT, H, 8]
    GKHat_ptr,     # [BT, H, A, B_A]
    GDvErr_ptr,    # [BT, H, A, M_A]
    GQHat_ptr,     # [BT, H, A, B_A]
    GYPrior_ptr,   # [BT, H, A, M_A]
    GRRead_ptr,    # [BT, H, 8]
    GU_ptr,        # [BT, H, P_IN]
    PartGW0_ptr,   # [N_TILES, H, A, M_A, B_A]
    BT,
    H: tl.constexpr,
    A: tl.constexpr,
    P_IN: tl.constexpr,
    PROP_OFF: tl.constexpr,
    B_A: tl.constexpr,
    M_A: tl.constexpr,
    B_PAD: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_R: tl.constexpr,
    EPS: tl.constexpr,
    V_MAX: tl.constexpr,
    NEED_W0: tl.constexpr,
    HAS_GK: tl.constexpr,
    HAS_GDV: tl.constexpr,
    HAS_GQ: tl.constexpr,
    HAS_GYP: tl.constexpr,
    HAS_GR: tl.constexpr,
):
    tile = tl.program_id(0)
    h = tl.program_id(1)
    a = tl.program_id(2)
    r = tile * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r < BT

    bb = tl.arange(0, B_PAD)
    mm = tl.arange(0, M_PAD)
    b_mask = bb < B_A
    m_mask = mm < M_A
    rb_mask = r_mask[:, None] & b_mask[None, :]
    rm_mask = r_mask[:, None] & m_mask[None, :]

    base_u = (r * H + h) * P_IN + PROP_OFF
    k_off = base_u[:, None] + a * B_A + bb[None, :]
    v_off = base_u[:, None] + A * B_A + a * M_A + mm[None, :]
    q_off = base_u[:, None] + A * (B_A + M_A) + a * B_A + bb[None, :]

    k_raw = tl.load(U_ptr + k_off, mask=rb_mask, other=0.0).to(tl.float32)
    v_raw = tl.load(U_ptr + v_off, mask=rm_mask, other=0.0).to(tl.float32)
    q_raw = tl.load(U_ptr + q_off, mask=rb_mask, other=0.0).to(tl.float32)
    w0 = tl.load(
        W0_ptr + (h * A + a) * (M_A * B_A) + mm[:, None] * B_A + bb[None, :],
        mask=m_mask[:, None] & b_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    s_k = tl.max(tl.where(b_mask[None, :], tl.abs(k_raw), 0.0), axis=1)
    kz = s_k == 0.0
    dk = tl.maximum(s_k, EPS)
    uk = k_raw / dk[:, None]
    ek = EPS / dk
    k_den = tl.sqrt_rn(tl.sum(uk * uk, axis=1) + ek * ek)
    k_hat = tl.where(kz[:, None], 0.0, uk / k_den[:, None])

    s_v = tl.max(tl.where(m_mask[None, :], tl.abs(v_raw), 0.0), axis=1)
    vz = s_v == 0.0
    dv_s = tl.maximum(s_v, V_MAX)
    uv = v_raw / dv_s[:, None]
    ev = V_MAX / dv_s
    v_den = tl.sqrt_rn(tl.sum(uv * uv, axis=1) + ev * ev)
    v_tilde = tl.where(vz[:, None], 0.0, (V_MAX / v_den[:, None]) * uv)

    s_q = tl.max(tl.where(b_mask[None, :], tl.abs(q_raw), 0.0), axis=1)
    qz = s_q == 0.0
    dq = tl.maximum(s_q, EPS)
    uq = q_raw / dq[:, None]
    eq = EPS / dq
    q_den = tl.sqrt_rn(tl.sum(uq * uq, axis=1) + eq * eq)
    q_hat = tl.where(qz[:, None], 0.0, uq / q_den[:, None])

    in_b = ((r * H + h) * A + a)[:, None] * B_A + bb[None, :]
    in_m = ((r * H + h) * A + a)[:, None] * M_A + mm[None, :]
    gk = tl.load(GKHat_ptr + in_b, mask=rb_mask, other=0.0).to(tl.float32) if HAS_GK else tl.zeros((BLOCK_R, B_PAD), dtype=tl.float32)
    gdv = tl.load(GDvErr_ptr + in_m, mask=rm_mask, other=0.0).to(tl.float32) if HAS_GDV else tl.zeros((BLOCK_R, M_PAD), dtype=tl.float32)
    gq = tl.load(GQHat_ptr + in_b, mask=rb_mask, other=0.0).to(tl.float32) if HAS_GQ else tl.zeros((BLOCK_R, B_PAD), dtype=tl.float32)
    gyp = tl.load(GYPrior_ptr + in_m, mask=rm_mask, other=0.0).to(tl.float32) if HAS_GYP else tl.zeros((BLOCK_R, M_PAD), dtype=tl.float32)

    # Grad through W0 matmuls: dv_err = v_tilde - k_hat @ W0^T, y_prior = q_hat @ W0^T
    gk_tot = gk - tl.sum(gdv[:, :, None] * w0[None, :, :], axis=1)
    gq_tot = gq + tl.sum(gyp[:, :, None] * w0[None, :, :], axis=1)

    dot_k = tl.sum(tl.where(b_mask[None, :], gk_tot * k_hat, 0.0), axis=1)
    gk_raw = tl.where(kz[:, None], 0.0, (gk_tot - k_hat * dot_k[:, None]) / (dk * k_den)[:, None])

    dot_q = tl.sum(tl.where(b_mask[None, :], gq_tot * q_hat, 0.0), axis=1)
    gq_raw = tl.where(qz[:, None], 0.0, (gq_tot - q_hat * dot_q[:, None]) / (dq * q_den)[:, None])

    dot_v = tl.sum(tl.where(m_mask[None, :], gdv * v_tilde, 0.0), axis=1)
    gv_raw = tl.where(vz[:, None], 0.0, (V_MAX / (dv_s * v_den)[:, None]) * (gdv - v_tilde * (dot_v / (V_MAX * V_MAX))[:, None]))

    tl.store(GU_ptr + k_off, gk_raw, mask=rb_mask)
    tl.store(GU_ptr + v_off, gv_raw, mask=rm_mask)
    tl.store(GU_ptr + q_off, gq_raw, mask=rb_mask)

    if NEED_W0:
        r_m_eff = tl.where(rm_mask, gyp, 0.0)[:, :, None] * tl.where(rb_mask, q_hat, 0.0)[:, None, :] - tl.where(rm_mask, gdv, 0.0)[:, :, None] * tl.where(rb_mask, k_hat, 0.0)[:, None, :]
        gw0_blk = tl.sum(r_m_eff, axis=0)
        tl.store(
            PartGW0_ptr + ((tile * H + h) * A + a) * (M_A * B_A) + mm[:, None] * B_A + bb[None, :],
            gw0_blk,
            mask=m_mask[:, None] & b_mask[None, :],
        )

    if a == 0 and HAS_GR:
        jj = tl.arange(0, 8)
        s_off = base_u[:, None] + A * (2 * B_A + M_A) + 8 * A + jj[None, :]
        rr = tl.load(RRead_ptr + (r * H + h)[:, None] * 8 + jj[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
        gr = tl.load(GRRead_ptr + (r * H + h)[:, None] * 8 + jj[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
        g_sr = rr * (gr - tl.sum(gr * rr, axis=1)[:, None])
        tl.store(GU_ptr + s_off, g_sr, mask=r_mask[:, None])


class _TritonCELPrepW0Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        U: torch.Tensor,
        W0: torch.Tensor,
        prop_off: int,
        H: int,
        A: int,
        b_a: int,
        m_a: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, d_u = U.shape
        p_in = d_u // H
        BT = B * T
        B_PAD = max(2, 1 << (b_a - 1).bit_length())
        M_PAD = max(4, 1 << (m_a - 1).bit_length())
        BLOCK_R = 128 if BT >= 256 else 64
        n_tiles = (BT + BLOCK_R - 1) // BLOCK_R
        dev = U.device

        U_c = U.contiguous()
        W0_c = W0.contiguous()
        k_hat = torch.empty((B, T, H, 1, A, b_a), dtype=torch.float32, device=dev)
        dv_err = torch.empty((B, T, H, 1, A, m_a), dtype=torch.float32, device=dev)
        q_hat = torch.empty((B, T, H, 1, A, b_a), dtype=torch.float32, device=dev)
        y_prior = torch.empty((B, T, H, 1, A, m_a), dtype=torch.float32, device=dev)
        r_read = torch.empty((B, T, H, 1, 8), dtype=torch.float32, device=dev)

        _cel_prep_w0_fwd_kernel[(n_tiles, H, A)](
            U_c, W0_c, k_hat, dv_err, q_hat, y_prior, r_read,
            BT, H=H, A=A, P_IN=p_in, PROP_OFF=prop_off, B_A=b_a, M_A=m_a,
            B_PAD=B_PAD, M_PAD=M_PAD, BLOCK_R=BLOCK_R, EPS=1e-6, V_MAX=8.0, num_warps=4,
        )
        ctx.meta = (B, T, BT, H, A, p_in, prop_off, b_a, m_a, B_PAD, M_PAD, BLOCK_R, n_tiles)
        ctx.save_for_backward(U_c, W0_c, r_read)
        return k_hat, dv_err, q_hat, y_prior, r_read

    @staticmethod
    def backward(
        ctx: Any,
        gk: torch.Tensor | None,
        gdv: torch.Tensor | None,
        gq: torch.Tensor | None,
        gyp: torch.Tensor | None,
        gr: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None, None]:
        B, T, BT, H, A, p_in, prop_off, b_a, m_a, B_PAD, M_PAD, BLOCK_R, n_tiles = ctx.meta
        U_c, W0_c, r_read = ctx.saved_tensors
        dev = U_c.device

        gU = torch.zeros_like(U_c)
        need_w0 = ctx.needs_input_grad[1]
        part_gw0 = torch.empty((n_tiles, H, A, m_a, b_a), dtype=torch.float32, device=dev) if need_w0 else U_c.new_empty(0)
        dummy = U_c.new_empty(0)
        gk_c = gk.contiguous() if gk is not None else dummy
        gdv_c = gdv.contiguous() if gdv is not None else dummy
        gq_c = gq.contiguous() if gq is not None else dummy
        gyp_c = gyp.contiguous() if gyp is not None else dummy
        gr_c = gr.contiguous() if gr is not None else dummy

        _cel_prep_w0_bwd_kernel[(n_tiles, H, A)](
            U_c, W0_c, r_read, gk_c, gdv_c, gq_c, gyp_c, gr_c, gU, part_gw0,
            BT, H=H, A=A, P_IN=p_in, PROP_OFF=prop_off, B_A=b_a, M_A=m_a,
            B_PAD=B_PAD, M_PAD=M_PAD, BLOCK_R=BLOCK_R, EPS=1e-6, V_MAX=8.0,
            NEED_W0=need_w0, HAS_GK=gk is not None, HAS_GDV=gdv is not None,
            HAS_GQ=gq is not None, HAS_GYP=gyp is not None, HAS_GR=gr is not None,
            num_warps=4,
        )
        return (
            gU if ctx.needs_input_grad[0] else None,
            part_gw0.sum(dim=0) if need_w0 else None,
            None, None, None, None, None,
        )


def triton_cel_prep_w0(
    U: torch.Tensor,
    W0: torch.Tensor,
    prop_off: int,
    H: int,
    A: int,
    b_a: int,
    m_a: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _TritonCELPrepW0Fn.apply(U, W0, prop_off, H, A, b_a, m_a)


@triton.jit
def _cel_post_w0_fwd_kernel(
    YPrior_ptr,  # [N, M_A]
    YRes_ptr,    # [N, M_A]
    UBar_ptr,    # [N]
    OPa_ptr,     # [N, M_A + 1]
    N_ROWS,
    M_A: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    m = tl.arange(0, M_PAD)
    r_mask = r < N_ROWS
    rm_mask = r_mask[:, None] & (m[None, :] < M_A)
    yp = tl.load(YPrior_ptr + r[:, None] * M_A + m[None, :], mask=rm_mask, other=0.0).to(tl.float32)
    yr = tl.load(YRes_ptr + r[:, None] * M_A + m[None, :], mask=rm_mask, other=0.0).to(tl.float32)
    tl.store(OPa_ptr + r[:, None] * (M_A + 1) + m[None, :], yp + yr, mask=rm_mask)
    ub = tl.load(UBar_ptr + r, mask=r_mask, other=0.0)
    tl.store(OPa_ptr + r * (M_A + 1) + M_A, ub, mask=r_mask)


@triton.jit
def _cel_post_w0_bwd_kernel(
    GO_ptr,      # [N, M_A + 1]
    GPrior_ptr,  # [N, M_A]
    GRes_ptr,    # [N, M_A] if SEPARATE_RES
    GU_ptr,      # [N]
    N_ROWS,
    M_A: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SEPARATE_RES: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    m = tl.arange(0, M_PAD)
    r_mask = r < N_ROWS
    rm_mask = r_mask[:, None] & (m[None, :] < M_A)
    gm = tl.load(GO_ptr + r[:, None] * (M_A + 1) + m[None, :], mask=rm_mask, other=0.0)
    off = r[:, None] * M_A + m[None, :]
    tl.store(GPrior_ptr + off, gm, mask=rm_mask)
    if SEPARATE_RES:
        tl.store(GRes_ptr + off, gm, mask=rm_mask)
    gu = tl.load(GO_ptr + r * (M_A + 1) + M_A, mask=r_mask, other=0.0)
    tl.store(GU_ptr + r, gu, mask=r_mask)


class _TritonCELPostW0Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, y_prior: torch.Tensor, y_res: torch.Tensor, u_bar: torch.Tensor, dtype: torch.dtype,
    ) -> torch.Tensor:
        B, T, H, K, A, M_A = y_prior.shape
        N_ROWS = B * T * H * K * A
        M_PAD = max(4, 1 << (M_A - 1).bit_length())
        BLOCK_R = 128
        grid = ((N_ROWS + BLOCK_R - 1) // BLOCK_R,)
        yp_c = y_prior.contiguous()
        yr_c = y_res.contiguous()
        ub_c = u_bar.contiguous()
        out = torch.empty((B, T, H * K * A * (M_A + 1)), dtype=dtype, device=y_prior.device)
        _cel_post_w0_fwd_kernel[grid](
            yp_c, yr_c, ub_c, out, N_ROWS, M_A=M_A, M_PAD=M_PAD, BLOCK_R=BLOCK_R, num_warps=4,
        )
        ctx.meta = (
            y_prior.shape, u_bar.shape, y_prior.dtype, y_res.dtype, u_bar.dtype, N_ROWS, M_A, M_PAD, BLOCK_R, grid,
        )
        return out

    @staticmethod
    def backward(
        ctx: Any, grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        y_shape, u_shape, prior_dtype, res_dtype, u_dtype, N_ROWS, M_A, M_PAD, BLOCK_R, grid = ctx.meta
        go_c = grad_out.contiguous()
        gp = go_c.new_empty(y_shape, dtype=prior_dtype)
        separate_res = ctx.needs_input_grad[1] and res_dtype != prior_dtype
        gr = go_c.new_empty(y_shape, dtype=res_dtype) if separate_res else gp
        gu = go_c.new_empty(u_shape, dtype=u_dtype)
        _cel_post_w0_bwd_kernel[grid](
            go_c, gp, gr, gu, N_ROWS, M_A=M_A, M_PAD=M_PAD, BLOCK_R=BLOCK_R, SEPARATE_RES=separate_res, num_warps=4,
        )
        return (
            gp if ctx.needs_input_grad[0] else None,
            gr if ctx.needs_input_grad[1] else None,
            gu if ctx.needs_input_grad[2] else None,
            None,
        )


def triton_cel_post_w0(
    y_prior: torch.Tensor, y_res: torch.Tensor, u_bar: torch.Tensor, *, dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return _TritonCELPostW0Fn.apply(y_prior, y_res, u_bar, y_prior.dtype if dtype is None else dtype)


@triton.jit
def _swiglu_act_fwd_kernel(
    GU_ptr,   # [N_ROWS, 2 * I]
    Out_ptr,  # [N_ROWS, I]
    N_ROWS,
    I_DIM,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    tr = tl.program_id(0)
    tc = tl.program_id(1)
    r = tr * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tc * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (r[:, None] < N_ROWS) & (c[None, :] < I_DIM)
    base = r[:, None] * (2 * I_DIM) + c[None, :]
    g = tl.load(GU_ptr + base, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU_ptr + base + I_DIM, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    out = (g * sig) * u
    tl.store(Out_ptr + r[:, None] * I_DIM + c[None, :], out.to(Out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _swiglu_act_bwd_kernel(
    GU_ptr,   # [N_ROWS, 2 * I]
    GO_ptr,   # [N_ROWS, I]
    GGU_ptr,  # [N_ROWS, 2 * I]
    N_ROWS,
    I_DIM,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    tr = tl.program_id(0)
    tc = tl.program_id(1)
    r = tr * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tc * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (r[:, None] < N_ROWS) & (c[None, :] < I_DIM)
    base = r[:, None] * (2 * I_DIM) + c[None, :]
    g = tl.load(GU_ptr + base, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU_ptr + base + I_DIM, mask=mask, other=0.0).to(tl.float32)
    go = tl.load(GO_ptr + r[:, None] * I_DIM + c[None, :], mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    silu_g = g * sig
    dg = go * u * (sig + silu_g * (1.0 - sig))
    du = go * silu_g
    tl.store(GGU_ptr + base, dg.to(GGU_ptr.dtype.element_ty), mask=mask)
    tl.store(GGU_ptr + base + I_DIM, du.to(GGU_ptr.dtype.element_ty), mask=mask)


class _TritonSwiGLUActFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate_up: torch.Tensor) -> torch.Tensor:
        orig_shape = gate_up.shape
        two_i = orig_shape[-1]
        assert two_i % 2 == 0
        i_dim = two_i // 2
        gu_c = gate_up.contiguous()
        n_rows = gu_c.numel() // two_i
        out = torch.empty((*orig_shape[:-1], i_dim), dtype=gu_c.dtype, device=gu_c.device)
        BLOCK_R, BLOCK_C = 32, 64
        grid = ((n_rows + BLOCK_R - 1) // BLOCK_R, (i_dim + BLOCK_C - 1) // BLOCK_C)
        _swiglu_act_fwd_kernel[grid](gu_c, out, n_rows, i_dim, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, num_warps=4)
        ctx.meta = (n_rows, i_dim, BLOCK_R, BLOCK_C, grid)
        ctx.save_for_backward(gu_c)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
        (gu_c,) = ctx.saved_tensors
        n_rows, i_dim, BLOCK_R, BLOCK_C, grid = ctx.meta
        go_c = grad_out.contiguous()
        ggu = torch.empty_like(gu_c)
        _swiglu_act_bwd_kernel[grid](gu_c, go_c, ggu, n_rows, i_dim, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, num_warps=4)
        return ggu


def triton_swiglu_act(gate_up: torch.Tensor) -> torch.Tensor:
    return _TritonSwiGLUActFn.apply(gate_up)


_SOFT_STACK_CHUNK = 16


@triton.jit
def _soft_stack_values(s, drive, aw, w1, w2, i, c, j, e, GATE: tl.constexpr):
    child = tl.gather(s, c * 16, 0)
    parent = tl.gather(s, c * 16 + 1, 0)
    pair = tl.where(j < 16, tl.gather(parent, j % 16, 0), tl.gather(child, j % 16, 0))
    z = tl.sum(w1 * pair[None, :], 1)
    sig = tl.sigmoid(z)
    message = tl.sum(w2 * (z * sig)[None, :], 1)

    logits = tl.load(drive + e, e < 3, 0.) + tl.sum(aw * child[None, :], 1)
    logits = tl.where(e < 3, logits, -float("inf"))
    p = tl.exp(logits - tl.max(logits, 0))
    p /= tl.sum(p, 0)
    gates = tl.sigmoid(tl.load(drive + GATE + e))
    ah, gh = tl.sum(tl.where(e == 0, gates, 0.), 0), tl.sum(tl.where(e == 1, gates, 0.), 0)
    ap, gp = tl.sum(tl.where(e == 2, gates, 0.), 0), tl.sum(tl.where(e == 3, gates, 0.), 0)
    push_input = tl.load(drive + GATE + 4 + c)
    hold_input = tl.load(drive + GATE + 20 + c)

    slot = i % 16
    hold = tl.where(slot == 0, tl.gather(ah * child + gh * hold_input, i // 16, 0), s)
    push = tl.where(slot == 0, tl.gather(push_input, i // 16, 0), tl.gather(s, tl.maximum(i - 1, 0), 0))
    pop = tl.where(
        slot == 0, tl.gather(ap * parent + gp * message, i // 16, 0),
        tl.where(slot == 15, 0., tl.gather(s, tl.minimum(i + 1, 255), 0)),
    )
    return p, gates, hold, push, pop, child, parent, pair, z, sig, message, hold_input, ah, gh, ap, gp


@triton.jit
def _soft_stack_step(s, drive, aw, w1, w2, i, c, j, e, GATE: tl.constexpr):
    p, _, hold, push, pop, _, _, _, _, _, _, _, _, _, _, _ = _soft_stack_values(
        s, drive, aw, w1, w2, i, c, j, e, GATE,
    )
    ph = tl.sum(tl.where(e == 0, p, 0.), 0)
    pp = tl.sum(tl.where(e == 1, p, 0.), 0)
    po = tl.sum(tl.where(e == 2, p, 0.), 0)
    return ph * hold + pp * push + po * pop, p


@triton.jit(do_not_specialize=["T"])
def _soft_stack_fwd(
    X, A, W1, W2, INIT, RESET, TOP, PROBS, S_CKPT, END, T,
    H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
    HAS_RESET: tl.constexpr, SAVE: tl.constexpr, COLLECT: tl.constexpr,
):
    bh = tl.program_id(0)
    b, h = bh // H, bh % H
    i, c, j, e = tl.arange(0, 256), tl.arange(0, 16), tl.arange(0, 32), tl.arange(0, 4)
    aw = tl.load(A + h * 48 + e[:, None] * 16 + c[None, :], e[:, None] < 3, 0.)
    w1 = tl.load(W1 + h * 1024 + j[:, None] * 32 + j[None, :])
    w2 = tl.load(W2 + h * 512 + c[:, None] * 32 + j[None, :])
    s = tl.load(INIT + bh * 256 + i)
    chunks = tl.cdiv(T, CHUNK)
    for t in range(T):
        if SAVE:
            if t % CHUNK == 0:
                tl.store(S_CKPT + ((b * chunks + t // CHUNK) * H + h) * 256 + i, s)
        if HAS_RESET:
            s = tl.where(tl.load(RESET + b * T + t) > 0.5, 0., s)
        at = (b * T + t) * H + h
        s, p = _soft_stack_step(s, X + at * D, aw, w1, w2, i, c, j, e, D - 36)
        tl.store(TOP + at * 16 + c, tl.gather(s, c * 16, 0))
        if COLLECT:
            tl.store(PROBS + at * 3 + e, p, e < 3)
    tl.store(END + bh * 256 + i, s)


@triton.jit(do_not_specialize=["T"])
def _soft_stack_bwd(
    X, A, W1, W2, RESET, S_CKPT, REPLAY, DY, DE, DP, DX, DA, D1, D2, DI, T,
    H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr, HAS_RESET: tl.constexpr,
    HAS_DY: tl.constexpr, HAS_DE: tl.constexpr, HAS_DP: tl.constexpr,
):
    bh = tl.program_id(0)
    b, h = bh // H, bh % H
    i, c, j, e = tl.arange(0, 256), tl.arange(0, 16), tl.arange(0, 32), tl.arange(0, 4)
    ai = e[:, None] * 16 + c[None, :]
    wi = j[:, None] * 32 + j[None, :]
    vi = c[:, None] * 32 + j[None, :]
    aw = tl.load(A + h * 48 + ai, e[:, None] < 3, 0.)
    w1 = tl.load(W1 + h * 1024 + wi)
    w2 = tl.load(W2 + h * 512 + vi)
    da = tl.full((4, 16), 0., tl.float32)
    dw = tl.full((32, 32), 0., tl.float32)
    dv = tl.full((16, 32), 0., tl.float32)
    ds = tl.zeros((256,), tl.float32)
    if HAS_DE:
        ds = tl.load(DE + bh * 256 + i)
    slot = i % 16
    chunks = tl.cdiv(T, CHUNK)
    for reverse_chunk in range(chunks):
        chunk = chunks - 1 - reverse_chunk
        start = chunk * CHUNK
        steps = tl.minimum(CHUNK, T - start)
        entry = tl.load(S_CKPT + ((b * chunks + chunk) * H + h) * 256 + i)
        if CHUNK > 1:
            # Every program reuses its own fixed-size workspace across chunks.
            # Replay the carry-ins, leaving reset handling to the same step as in forward.
            s = entry
            for k in range(steps - 1):
                t = start + k
                if HAS_RESET:
                    s = tl.where(tl.load(RESET + b * T + t) > 0.5, 0., s)
                s, _ = _soft_stack_step(
                    s, X + ((b * T + t) * H + h) * D, aw, w1, w2, i, c, j, e, D - 36,
                )
                tl.store(REPLAY + (bh * (CHUNK - 1) + k) * 256 + i, s)
        for k in range(steps):
            offset = steps - 1 - k
            t = start + offset
            s = entry
            if CHUNK > 1:
                s = tl.load(REPLAY + (bh * (CHUNK - 1) + offset - 1) * 256 + i, offset > 0, entry)
            if HAS_RESET:
                cut = tl.load(RESET + b * T + t) > 0.5
                s = tl.where(cut, 0., s)
            at = (b * T + t) * H + h
            p, gates, hold, push, pop, child, parent, pair, z, sig, message, hold_input, ah, gh, ap, gp = (
                _soft_stack_values(s, X + at * D, aw, w1, w2, i, c, j, e, D - 36)
            )
            ph = tl.sum(tl.where(e == 0, p, 0.), 0)
            pp = tl.sum(tl.where(e == 1, p, 0.), 0)
            po = tl.sum(tl.where(e == 2, p, 0.), 0)
            if HAS_DY:
                dy = tl.load(DY + at * 16 + c)
                ds += tl.where(slot == 0, tl.gather(dy, i // 16, 0), 0.)
            top = tl.gather(ds, c * 16, 0)
            dp = tl.where(e == 0, tl.sum(ds * hold, 0),
                 tl.where(e == 1, tl.sum(ds * push, 0), tl.sum(ds * pop, 0)))
            if HAS_DP:
                dp += tl.load(DP + at * 3 + e, e < 3, 0.)
            dl = p * (dp - tl.sum(p * dp, 0))
            dg = tl.where(e == 0, ph * tl.sum(top * child, 0),
                 tl.where(e == 1, ph * tl.sum(top * hold_input, 0),
                 tl.where(e == 2, po * tl.sum(top * parent, 0), po * tl.sum(top * message, 0))))
            if D == 40:
                tl.store(DX + at * D + e, tl.where(e < 3, dl, 0.))
            else:
                tl.store(DX + at * D + e, dl, e < 3)
            tl.store(DX + at * D + (D - 36) + e, dg * gates * (1. - gates))
            tl.store(DX + at * D + (D - 32) + c, pp * top)
            tl.store(DX + at * D + (D - 16) + c, ph * gh * top)

            dm = po * gp * top
            dz = tl.sum(w2 * dm[:, None], 0) * sig * (1. + z * (1. - sig))
            dpair = tl.sum(w1 * dz[:, None], 0)
            dv += dm[:, None] * (z * sig)[None, :]
            dw += dz[:, None] * pair[None, :]
            da += dl[:, None] * child[None, :]
            dchild = ph * ah * top + tl.sum(aw * dl[:, None], 0) + tl.gather(dpair, c + 16, 0)
            dparent = po * ap * top + tl.gather(dpair, c, 0)
            ds = (tl.where(slot == 0, tl.gather(dchild, i // 16, 0), ph * ds)
                  + tl.where(slot < 15, pp * tl.gather(ds, tl.minimum(i + 1, 255), 0), 0.)
                  + tl.where(slot == 1, tl.gather(dparent, i // 16, 0),
                             tl.where(slot > 1, po * tl.gather(ds, tl.maximum(i - 1, 0), 0), 0.)))
            if HAS_RESET:
                ds = tl.where(cut, 0., ds)

    tl.store(DA + bh * 48 + ai, da, e[:, None] < 3)
    tl.store(D1 + bh * 1024 + wi, dw)
    tl.store(D2 + bh * 512 + vi, dv)
    tl.store(DI + bh * 256 + i, ds)


class _TritonSoftStackScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, drive, aw, w1, w2, initial, reset, collect_probs, save):
        b, t, h, d = drive.shape
        chunk = _SOFT_STACK_CHUNK
        top = drive.new_empty((b, t, h, 16))
        end = torch.empty_like(initial)
        probs = drive.new_empty((b, t, h, 3)) if collect_probs else None
        checkpoints = drive.new_empty((b, triton.cdiv(t, chunk), h, 16, 16)) if save else None
        _soft_stack_fwd[(b * h,)](
            drive, aw, w1, w2, initial, reset, top, probs, checkpoints, end, t,
            h, d, chunk, reset is not None, save, collect_probs, num_warps=1,
        )
        if save:
            ctx.save_for_backward(drive, aw, w1, w2, reset, checkpoints)
            ctx.chunk = chunk
            ctx.set_materialize_grads(False)
        return top, end, probs

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dtop, dend, dprobs):
        drive, aw, w1, w2, reset, checkpoints = ctx.saved_tensors
        b, t, h, d = drive.shape
        chunk = ctx.chunk
        replay = drive.new_empty((b * h, chunk - 1, 256)) if chunk > 1 and t > 1 else None
        da, d1, d2 = (drive.new_empty((b, *w.shape)) for w in (aw, w1, w2))
        dx, di = torch.empty_like(drive), drive.new_empty((b, h, 16, 16))
        _soft_stack_bwd[(b * h,)](
            drive, aw, w1, w2, reset, checkpoints, replay,
            dtop.contiguous() if dtop is not None else None,
            dend.contiguous() if dend is not None else None,
            dprobs.contiguous() if dprobs is not None else None, dx, da, d1, d2, di, t,
            h, d, chunk if t > 1 else 1, reset is not None,
            dtop is not None, dend is not None, dprobs is not None, num_warps=1,
        )
        return dx, da.sum(0), d1.sum(0), d2.sum(0), di, None, None, None


def _validate_soft_stack_inputs(drive, action_state, pop_first, pop_second, initial, reset_mask):
    if drive.ndim != 4 or drive.shape[-1] not in (39, 40):
        raise ValueError("SoftStack drive must have shape [B, T, H_s, 39 or 40]")
    b, t, h, _ = drive.shape
    if b < 1 or h < 1:
        raise ValueError("SoftStack requires positive batch size and head count")
    for name, value, shape in (
        ("action_state", action_state, (h, 3, 16)),
        ("pop_first", pop_first, (h, 32, 32)),
        ("pop_second", pop_second, (h, 16, 32)),
        ("initial", initial, (b, h, 16, 16)),
    ):
        if value.shape != shape or value.device != drive.device or value.dtype != drive.dtype:
            raise ValueError(f"SoftStack {name} must have shape {shape} and match drive device and dtype")
    if reset_mask is not None and (reset_mask.shape != (b, t) or reset_mask.device != drive.device):
        raise ValueError(f"SoftStack reset_mask must have shape {(b, t)} on the drive device")


def triton_soft_stack_scan(
    drive: torch.Tensor,
    action_state: torch.Tensor,
    pop_first: torch.Tensor,
    pop_second: torch.Tensor,
    initial: torch.Tensor,
    reset_mask: torch.Tensor | None = None,
    collect_probs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Scan an FP32 CUDA SoftStack with state layout [B, H_s, channel, slot].

    Drive contains hold/push/pop logits, optional padding, four gate logits
    (ah, gh, ap, gp), and push and hold vectors. Resets above 0.5 clear the
    carry-in before the step. The outputs are top, final state, and optional
    differentiable action probabilities.
    """
    _validate_soft_stack_inputs(drive, action_state, pop_first, pop_second, initial, reset_mask)
    if not drive.is_cuda or drive.dtype != torch.float32:
        raise ValueError("triton_soft_stack_scan requires CUDA FP32 tensors")
    if drive.shape[1] == 0:
        return drive[..., -32:-16], initial.clone(), drive[..., :3] if collect_probs else None
    tensors = (drive, action_state, pop_first, pop_second, initial)
    save = torch.is_grad_enabled() and any(value.requires_grad for value in tensors)
    return _TritonSoftStackScanFn.apply(
        *(value.contiguous() for value in tensors),
        reset_mask.detach().contiguous() if reset_mask is not None else None,
        collect_probs, save,
    )


def pytorch_soft_stack_scan(
    drive: torch.Tensor,
    action_state: torch.Tensor,
    pop_first: torch.Tensor,
    pop_second: torch.Tensor,
    initial: torch.Tensor,
    reset_mask: torch.Tensor | None = None,
    collect_probs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Serial, dtype-preserving SoftStack reference, including FP64."""
    _validate_soft_stack_inputs(drive, action_state, pop_first, pop_second, initial, reset_mask)
    if drive.shape[1] == 0:
        return drive[..., -32:-16], initial.clone(), drive[..., :3] if collect_probs else None

    state = initial.transpose(-1, -2)  # [B, H_s, slot, channel]
    tops, probs = [], []
    for t, x in enumerate(drive.unbind(1)):
        if reset_mask is not None:
            state = state.masked_fill((reset_mask[:, t] > 0.5)[:, None, None, None], 0.)
        child, parent = state[:, :, 0], state[:, :, 1]
        p = (x[..., :3] + torch.einsum("hij,bhj->bhi", action_state, child)).softmax(-1)
        ah, gh, ap, gp = x[..., -36:-32].sigmoid().unsqueeze(-1).unbind(-2)
        push_input, hold_input = x[..., -32:].split(16, dim=-1)
        hold = torch.cat(((ah * child + gh * hold_input).unsqueeze(-2), state[:, :, 1:]), -2)
        push = torch.cat((push_input.unsqueeze(-2), state[:, :, :-1]), -2)
        pair = torch.cat((parent, child), -1)
        hidden = torch.einsum("hij,bhj->bhi", pop_first, pair)
        message = torch.einsum("hij,bhj->bhi", pop_second, torch.nn.functional.silu(hidden))
        pop = torch.cat(((ap * parent + gp * message).unsqueeze(-2), state[:, :, 2:],
                         torch.zeros_like(state[:, :, :1])), -2)
        ph, pp, po = p[..., None, None].unbind(-3)
        state = ph * hold + pp * push + po * pop
        tops.append(state[:, :, 0])
        if collect_probs:
            probs.append(p)
    return torch.stack(tops, 1), state.transpose(-1, -2).contiguous(), torch.stack(probs, 1) if collect_probs else None
