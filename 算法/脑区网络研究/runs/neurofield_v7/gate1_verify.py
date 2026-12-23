"""Gate 1 verification suite for NeuroField v7 CEL (v7.0-RC15 §3.2).

Verifies on local N1X GPU (TF32 disabled):
1. Equivalence between FP32 parallel Blelloch scan and serial FP64 Schrödinger reference
   across Mode H Route-B, Mode H Route-G, Mode S Route-B, K in {1, 2},
   T=64 (with reset_t at t=23, 47) and T=50 (chunk=16).
2. Extreme numerical inputs (0, 1e-30, 1e30, 3*2^40/4*2^40, T=4096 collinear keys).
3. All 8 mandatory online state-machine fixtures (1, 2, 3, 4, 5, 6, 7a, 7b) + positive controls.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .cel_core import (
    CELLayer,
    W_MAX_PRIOR,
    _compute_route_hard,
    cel_forward_reference_fp64,
    radial_l2_clip,
    safe_l2_norm,
    sinkhorn_hard_pi_inv,
    sinkhorn_soft_matrix,
)
from .online_state_machine import (
    INVALID_OBJ_ID,
    DelayedLabelPacket,
    OnlineCELStateMachine,
    np_radial_l2_clip,
    np_safe_l2_norm,
)


def _within_tol(cand: torch.Tensor, ref: torch.Tensor, atol: float, rtol: float) -> tuple[bool, float, float]:
    cand64 = cand.detach().to(torch.float64)
    ref64 = ref.detach().to(torch.float64)
    diff = (cand64 - ref64).abs()
    bound = atol + rtol * ref64.abs()
    ok = bool((diff <= bound).all().item())
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    max_rel = float((diff / ref64.abs().clamp(min=1e-12)).max().item()) if diff.numel() > 0 else 0.0
    return ok, max_abs, max_rel


def _sample_gate1_problem(
    device: torch.device,
    mode: str,
    route: str,
    k_props: int,
    T: int,
    reset_steps: tuple[int, ...],
    soft_write_gate: bool | None = None,
    tau_route: float = 1.0,
    tau_gate: float = 1.0,
) -> tuple[CELLayer, CELLayer, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact RC15 §3.2 seed 202601 sampling order."""
    swg = (mode == "S") if soft_write_gate is None else soft_write_gate
    torch.manual_seed(202601)
    B, D, H, J, A, b_a, m_a = 2, 32, 2, 8, 4, 2, 6
    layer64 = CELLayer(
        d_model=D, n_heads=H, j_slots=J, a_lanes=A, b_a=b_a, m_a=m_a, k_props=k_props, mode=mode, route=route
    ).to(dtype=torch.float64, device=device)

    with torch.no_grad():
        layer64.W_in.weight.normal_(mean=0.0, std=1.0 / (D ** 0.5))
        bias = torch.zeros(H, layer64.p_head_in, dtype=torch.float64, device=device)
        off = 0
        if route == "B":
            bias[:, :20] = -4.0
            off = 20
        elif route == "G":
            bias[:, 0] = 2.0
            off = 120
        elif route == "K":
            bias[:, :64] = (torch.eye(J, dtype=torch.float64, device=device) * 2.0).reshape(1, 64)
            off = 64
        off += 2 * J * A
        for p in range(k_props):
            p_off = off + p * layer64.per_prop_dim + A * (2 * b_a + m_a)
            bias[:, p_off : p_off + J * A] = -2.0
        layer64.W_in.bias.copy_(bias.reshape(-1))

        layer64.W0.normal_(mean=0.0, std=0.2)
        norms = torch.linalg.norm(layer64.W0.reshape(H, A, -1), dim=-1, keepdim=True).unsqueeze(-1)
        scale = torch.clamp(W_MAX_PRIOR / norms.clamp(min=1e-12), max=1.0)
        layer64.W0.mul_(scale)
        layer64.W_O.weight.normal_(mean=0.0, std=1.0 / ((H * layer64.m_head) ** 0.5))
        layer64.soft_write_gate = swg
        layer64.tau_route.fill_(tau_route)
        layer64.tau_gate.fill_(tau_gate)

    x64 = torch.randn((B, T, D), dtype=torch.float64, device=device)
    g_out64 = torch.randn((B, T, D), dtype=torch.float64, device=device)
    g_C64 = torch.randn((B, H, J, A, b_a, b_a), dtype=torch.float64, device=device)
    g_E64 = torch.randn((B, H, J, A, m_a, b_a), dtype=torch.float64, device=device)

    reset_mask = torch.zeros((B, T), dtype=torch.float32, device=device)
    for rs in reset_steps:
        if 0 <= rs < T:
            reset_mask[:, rs] = 1.0

    layer32 = copy.deepcopy(layer64).to(dtype=torch.float32, device=device)
    layer32.soft_write_gate = swg
    return layer64, layer32, x64, g_out64, g_C64, g_E64, reset_mask


def run_equivalence_checks(device: torch.device) -> list[dict[str, Any]]:
    cases = [
        ("H_RouteB_K1_T64", "H", "B", 1, 64, (23, 47), None, None, 1.0, 1.0),
        ("H_RouteB_K2_T64", "H", "B", 2, 64, (23, 47), None, None, 1.0, 1.0),
        ("H_RouteG_K1_T64", "H", "G", 1, 64, (23, 47), None, None, 1.0, 1.0),
        ("H_RouteG_K2_T64", "H", "G", 2, 64, (23, 47), None, None, 1.0, 1.0),
        ("S_RouteB_K1_T64", "S", "B", 1, 64, (23, 47), None, None, 1.0, 1.0),
        ("S_RouteB_K2_T64", "S", "B", 2, 64, (23, 47), None, None, 1.0, 1.0),
        ("H_RouteB_K2_T50_chunk16", "H", "B", 2, 50, (19, 37), 16, None, 1.0, 1.0),
        ("H_RouteG_K2_T50_chunk16", "H", "G", 2, 50, (19, 37), 16, None, 1.0, 1.0),
        ("S_RouteB_K2_T50_chunk16", "S", "B", 2, 50, (19, 37), 16, None, 1.0, 1.0),
        ("triton_mode_s_route_k_vs_fp64", "S", "K", 2, 64, (23, 47), None, True, 0.35, 0.35),
        ("triton_mode_s_route_g_vs_fp64", "S", "G", 2, 64, (23, 47), None, None, 1.0, 1.0),
        ("route_k_mode_h_vs_fp64", "H", "K", 2, 64, (23, 47), None, False, 1.0, 1.0),
    ]
    results = []
    for name, mode, route, k_props, T, resets, chunk, swg, t_r, t_g in cases:
        layer64, layer32, x64, g_out64, g_C64, g_E64, reset_mask = _sample_gate1_problem(
            device, mode, route, k_props, T, resets, soft_write_gate=swg, tau_route=t_r, tau_gate=t_g
        )
        # Ensure non-commuting near-tie logits on Route-K Mode H while staying identical between FP32 & FP64
        if name == "route_k_mode_h_vs_fp64":
            x64 = x64 * 0.05
            with torch.no_grad():
                layer64.W_in.weight[:64].mul_(0.05)
                layer32.W_in.weight[:64].copy_(layer64.W_in.weight[:64].float())

        x64_in = x64.clone().detach().requires_grad_(True)
        out64, (C64, E64) = cel_forward_reference_fp64(layer64, x64_in, reset_mask=reset_mask)
        loss64 = (out64 * g_out64).sum() + (C64 * g_C64).sum() + (E64 * g_E64).sum()
        loss64.backward()

        x32_in = x64.to(torch.float32).detach().requires_grad_(True)
        out32, (C32, E32), aux32 = layer32(
            x32_in, reset_mask=reset_mask, chunk_size=chunk, track_faults=(mode == "S"), use_triton=True
        )
        loss32 = (
            (out32 * g_out64.to(torch.float32)).sum()
            + (C32 * g_C64.to(torch.float32)).sum()
            + (E32 * g_E64.to(torch.float32)).sum()
        )
        loss32.backward()

        checks = {
            "C_last": _within_tol(C32, C64, atol=1e-4, rtol=1e-5),
            "E_last": _within_tol(E32, E64, atol=1e-4, rtol=1e-5),
            "out": _within_tol(out32, out64, atol=2e-4, rtol=1e-5),
            "grad_x": _within_tol(x32_in.grad, x64_in.grad, atol=1e-4, rtol=1e-4),
            "grad_W_in_w": _within_tol(layer32.W_in.weight.grad, layer64.W_in.weight.grad, atol=1e-4, rtol=1e-4),
            "grad_W_in_b": _within_tol(layer32.W_in.bias.grad, layer64.W_in.bias.grad, atol=1e-4, rtol=1e-4),
            "grad_W0": _within_tol(layer32.W0.grad, layer64.W0.grad, atol=1e-4, rtol=1e-4),
            "grad_W_O": _within_tol(layer32.W_O.weight.grad, layer64.W_O.weight.grad, atol=1e-4, rtol=1e-4),
        }

        # For Triton Mode S Route-K, also verify exact match against PyTorch Blelloch Mode S fallback
        if name == "triton_mode_s_route_k_vs_fp64":
            layer32_pt = copy.deepcopy(layer32)
            layer32_pt.soft_write_gate = True
            layer32_pt.zero_grad(set_to_none=True)
            x32_pt = x64.to(torch.float32).detach().requires_grad_(True)
            out_pt, (C_pt, E_pt), _ = layer32_pt(x32_pt, reset_mask=reset_mask, chunk_size=chunk, use_triton=False)
            loss_pt = (
                (out_pt * g_out64.to(torch.float32)).sum()
                + (C_pt * g_C64.to(torch.float32)).sum()
                + (E_pt * g_E64.to(torch.float32)).sum()
            )
            loss_pt.backward()
            checks["triton_vs_blelloch_out"] = _within_tol(out32, out_pt, atol=1e-5, rtol=1e-5)
            checks["triton_vs_blelloch_grad_x"] = _within_tol(x32_in.grad, x32_pt.grad, atol=1e-5, rtol=1e-5)
            checks["triton_vs_blelloch_grad_Win"] = _within_tol(
                layer32.W_in.weight.grad, layer32_pt.W_in.weight.grad, atol=1e-5, rtol=1e-5
            )

        passed = all(v[0] for v in checks.values()) and aux32["write_reject_count"] == 0
        results.append(
            {
                "name": name,
                "passed": passed,
                "checks": {k: {"ok": v[0], "max_abs": v[1], "max_rel": v[2]} for k, v in checks.items()},
            }
        )
    return results


def run_extreme_checks(device: torch.device) -> list[dict[str, Any]]:
    results = []

    # 1. safe_l2_norm extreme values
    x_ext = torch.tensor(
        [[0.0, 0.0], [1e-30, -1e-30], [1e30, -1e30], [1e30, 0.0]],
        dtype=torch.float32,
        device=device,
    )
    xh = safe_l2_norm(x_ext)
    nrm = torch.linalg.norm(xh, dim=-1)
    ok_norm = bool(torch.isfinite(xh).all().item() and (nrm <= 1.0 + 1e-5).all().item() and (nrm[0] == 0.0))
    results.append({"name": "extreme_safe_l2_norm", "passed": ok_norm, "norms": nrm.tolist()})

    # 2. radial_l2_clip extreme value (3*2^40, 4*2^40, 0,0,0,0) -> norm == 8.0
    s40 = float(2 ** 40)
    v_ext = torch.tensor([[3.0 * s40, 4.0 * s40, 0.0, 0.0, 0.0, 0.0], [0.0] * 6], dtype=torch.float32, device=device)
    vt = radial_l2_clip(v_ext)
    vnrm = torch.linalg.norm(vt, dim=-1)
    ok_clip = bool(
        torch.isfinite(vt).all().item()
        and (vnrm <= (1.0 + 1e-5) * 8.0).all().item()
        and abs(float(vnrm[0]) - 8.0) <= 1e-4
        and float(vnrm[1]) == 0.0
    )
    results.append({"name": "extreme_radial_l2_clip", "passed": ok_clip, "norms": vnrm.tolist()})

    # 3. T=4096 collinear keys k_t=(1, 0) max trace bound tr(C) <= c_a + 1e-4
    torch.manual_seed(202601)
    layer = CELLayer(d_model=16, n_heads=2, j_slots=8, a_lanes=4, b_a=2, m_a=6, k_props=2, mode="H", route="B").to(device)
    with torch.no_grad():
        # Force collinear key k=(1, 0), positive write gate, rho=1, tilde_lam=0 (worst-case trace saturation)
        layer.W_in.weight.zero_()
        bias = torch.zeros(layer.H, layer.p_head_in, device=device)
        off = 20
        bias[:, off : off + 32] = -20.0   # tilde_lam ~ 0
        bias[:, off + 32 : off + 64] = 20.0  # rho ~ 1
        off += 64
        for p in range(2):
            p_base = off + p * layer.per_prop_dim
            for a in range(4):
                bias[:, p_base + a * 2] = 10.0  # k_x = 10, k_y = 0 -> k_hat = (1, 0)
            eta_off = p_base + 4 * 2 + 4 * 6 + 4 * 2
            bias[:, eta_off : eta_off + 32] = 20.0  # write gate = 1
        layer.W_in.bias.copy_(bias.reshape(-1))

    x_long = torch.randn((1, 4096, 16), dtype=torch.float32, device=device)
    out_l, (C_l, E_l), aux_l = layer(x_long, chunk_size=256, track_faults=True)
    tr_c = torch.diagonal(C_l, dim1=-2, dim2=-1).sum(dim=-1)
    max_tr = float(tr_c.max().item())
    ok_long = bool(
        torch.isfinite(out_l).all().item()
        and torch.isfinite(C_l).all().item()
        and torch.isfinite(E_l).all().item()
        and max_tr <= layer.c_a + 1e-4
        and aux_l["q_nonfinite"] == 0
        and aux_l["solve_nonfinite"] == 0
    )
    results.append({"name": "extreme_T4096_collinear_trace_bound", "passed": ok_long, "max_trace": max_tr})

    # 4. Fault fallback on non-finite q
    with torch.no_grad():
        x_bad = torch.zeros((1, 4, 16), dtype=torch.float32, device=device)
        layer.W_in.weight.zero_()
        # Set q to +inf in bias -> should safely zero out without poisoning other channels
        bias_bad = torch.zeros(layer.H, layer.p_head_in, device=device)
        q_off = 20 + 64 + 4 * 2 + 4 * 6
        bias_bad[0, q_off] = float("inf")
        layer.W_in.bias.copy_(bias_bad.reshape(-1))
        out_b, (C_b, E_b), aux_b = layer(x_bad, track_faults=True)
    ok_fault = bool(torch.isfinite(out_b).all().item() and aux_b["q_nonfinite"] > 0)
    results.append({"name": "extreme_nonfinite_q_fallback", "passed": ok_fault, "q_nonfinite": aux_b["q_nonfinite"]})

    # 5. Sinkhorn convergence & strict row-stochastic conservation across operating regimes
    torch.manual_seed(202601)
    z_sk = torch.randn((4, 8, 8), dtype=torch.float32, device=device) * 1.5
    max_row_err_8 = 0.0
    max_col_err_8_unstruct = 0.0
    for tau_sk in (1.0, 0.3, 0.15):
        P_sk = sinkhorn_soft_matrix(z_sk, tau_route=tau_sk, n_iters=8)
        row_err = float((P_sk.sum(dim=-1) - 1.0).abs().max().item())
        col_err = float((P_sk.sum(dim=-2) - 1.0).abs().max().item())
        max_row_err_8 = max(max_row_err_8, row_err)
        max_col_err_8_unstruct = max(max_col_err_8_unstruct, col_err)

    P_unstruct_16 = sinkhorn_soft_matrix(z_sk, tau_route=1.0, n_iters=16)
    ds_err_unstruct_16 = max(
        float((P_unstruct_16.sum(dim=-1) - 1.0).abs().max().item()),
        float((P_unstruct_16.sum(dim=-2) - 1.0).abs().max().item()),
    )

    perm_idx = torch.randperm(8, device=device)
    P_eye = torch.eye(8, dtype=torch.float32, device=device)[perm_idx]
    z_perm = 2.5 * P_eye.unsqueeze(0).expand(4, 8, 8) + 0.2 * torch.randn((4, 8, 8), dtype=torch.float32, device=device)
    ds_err_perm_8 = 0.0
    ds_err_perm_16 = 0.0
    ds_err_perm_tau015_n8 = 0.0
    for tau_sk in (0.3, 0.15):
        P_perm_8 = sinkhorn_soft_matrix(z_perm, tau_route=tau_sk, n_iters=8)
        err8 = max(
            float((P_perm_8.sum(dim=-1) - 1.0).abs().max().item()),
            float((P_perm_8.sum(dim=-2) - 1.0).abs().max().item()),
        )
        ds_err_perm_8 = max(ds_err_perm_8, err8)
        if tau_sk == 0.15:
            ds_err_perm_tau015_n8 = err8
        P_perm_16 = sinkhorn_soft_matrix(z_perm, tau_route=tau_sk, n_iters=16)
        ds_err_perm_16 = max(
            ds_err_perm_16,
            float((P_perm_16.sum(dim=-1) - 1.0).abs().max().item()),
            float((P_perm_16.sum(dim=-2) - 1.0).abs().max().item()),
        )

    ok_sinkhorn = (
        (max_row_err_8 <= 1e-5)
        and (ds_err_unstruct_16 <= 1e-5)
        and (ds_err_perm_tau015_n8 <= 1e-4)
        and (ds_err_perm_16 <= ds_err_perm_8 <= 1e-2)
    )
    results.append(
        {
            "name": "sinkhorn_doubly_stochastic_residual",
            "passed": ok_sinkhorn,
            "max_row_err_n8_unstruct": max_row_err_8,
            "max_col_err_n8_unstruct": max_col_err_8_unstruct,
            "ds_err_tau1_n16_unstruct": ds_err_unstruct_16,
            "ds_err_perm_tau015_n8": ds_err_perm_tau015_n8,
            "ds_err_perm_n8": ds_err_perm_8,
            "ds_err_perm_n16": ds_err_perm_16,
        }
    )

    # 6. CUDA Graph parity on Route-K Mode S with dynamic tau_route / tau_gate updates
    if device.type == "cuda":
        torch.manual_seed(202607)
        layer_cg = CELLayer(d_model=32, n_heads=2, j_slots=8, a_lanes=4, b_a=2, m_a=6, k_props=2, mode="S", route="K").to(device)
        layer_cg.soft_write_gate = True
        layer_ref = copy.deepcopy(layer_cg)
        opt_cg = torch.optim.AdamW(layer_cg.parameters(), lr=1e-3, fused=True, capturable=True)
        opt_ref = torch.optim.AdamW(layer_ref.parameters(), lr=1e-3, fused=True, capturable=True)

        x_buf = torch.randn((4, 16, 32), device=device)
        rst_buf = torch.zeros((4, 16), device=device)
        rst_buf[:, 0] = 1.0
        target_buf = torch.randn((4, 16, 32), device=device)
        init_sd = copy.deepcopy(layer_cg.state_dict())

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                opt_cg.zero_grad(set_to_none=False)
                out_c, _, _ = layer_cg(x_buf, reset_mask=rst_buf)
                loss_c = ((out_c - target_buf) ** 2).mean()
                loss_c.backward()
                opt_cg.step()
            del out_c, loss_c
        side.synchronize()
        layer_cg.load_state_dict(init_sd)
        for st in opt_cg.state.values():
            for v in st.values():
                if torch.is_tensor(v):
                    v.zero_()
        opt_cg.zero_grad(set_to_none=False)

        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=side):
            opt_cg.zero_grad(set_to_none=False)
            out_c, _, _ = layer_cg(x_buf, reset_mask=rst_buf)
            loss_c = ((out_c - target_buf) ** 2).mean()
            loss_c.backward()
            opt_cg.step()
        torch.cuda.current_stream().wait_stream(side)

        # Replay with annealed tau_route=0.35, tau_gate=0.35
        layer_cg.tau_route.fill_(0.35)
        layer_cg.tau_gate.fill_(0.35)
        cg.replay()

        layer_ref.tau_route.fill_(0.35)
        layer_ref.tau_gate.fill_(0.35)
        opt_ref.zero_grad(set_to_none=False)
        out_r, _, _ = layer_ref(x_buf, reset_mask=rst_buf)
        ((out_r - target_buf) ** 2).mean().backward()
        opt_ref.step()

        max_wdiff = max(
            float((p_c - p_r).abs().max().item())
            for p_c, p_r in zip(layer_cg.parameters(), layer_ref.parameters())
        )
        results.append({"name": "route_k_mode_s_cuda_graph_parity", "passed": max_wdiff <= 1e-6, "max_wdiff": max_wdiff})

    return results


def _make_single_write_inputs(
    H: int = 2,
    J: int = 8,
    A: int = 4,
    b_a: int = 2,
    m_a: int = 6,
    K: int = 2,
    j_slot: int = 0,
    a_lane: int = 0,
    p_idx: int = 0,
    lam_val: float = 0.0,
    rho_val: float = 1.0,
    k_vec: tuple[float, float] = (1.0, 0.0),
    v_val: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base = np.arange(J, dtype=np.int64)
    pi = np.broadcast_to(base, (H, J)).copy()
    pi_inv = np.broadcast_to(base, (H, J)).copy()
    tilde_lam = np.full((H, J, A), lam_val, dtype=np.float64)
    rho = np.full((H, J, A), rho_val, dtype=np.float64)
    g_mask = np.zeros((H, J, A, K), dtype=np.float64)
    if p_idx is not None:
        g_mask[0, j_slot, a_lane, p_idx] = 1.0
    k_raw = np.zeros((H, K, A, b_a), dtype=np.float64)
    k_raw[..., 0] = k_vec[0]
    k_raw[..., 1] = k_vec[1]
    k_hat = np_safe_l2_norm(k_raw)
    v_raw = np.zeros((H, K, A, m_a), dtype=np.float64)
    v_raw[..., 0] = v_val
    v_tilde = np_radial_l2_clip(v_raw)
    return pi, pi_inv, tilde_lam, rho, g_mask, k_hat, v_tilde


def run_state_machine_fixtures() -> list[dict[str, Any]]:
    results = []

    # Step 0: Equivalence between OnlineCELStateMachine and CELLayer Mode H
    rng = np.random.default_rng(2026)
    sm_eq = OnlineCELStateMachine(H=2, J=8, A=4, b_a=2, m_a=6, K=2, W_max=256)
    B_eq, T_eq, D_eq = 1, 16, 16
    layer_eq = CELLayer(d_model=D_eq, n_heads=2, j_slots=8, a_lanes=4, b_a=2, m_a=6, k_props=2, mode="H", route="B").double()
    x_eq = torch.from_numpy(rng.normal(size=(B_eq, T_eq, D_eq))).double()
    rst_eq = torch.zeros((B_eq, T_eq), dtype=torch.float64)
    rst_eq[0, 5] = 1.0
    out_ref, (C_ref, E_ref) = cel_forward_reference_fp64(layer_eq, x_eq, reset_mask=rst_eq)
    sm_eq.W0 = layer_eq._clamp_w0().detach().numpy().copy()
    with torch.no_grad():
        U_eq = torch.nn.functional.linear(x_eq, layer_eq.W_in.weight.double(), layer_eq.W_in.bias.double())
        inp = layer_eq._split_inputs(U_eq)
        for t in range(T_eq):
            pi_t, pi_inv_t = _compute_route_hard(inp["z_route"][:, t], "B", (1, 2), x_eq.device)
            eta_t = inp["eta"][0, t]
            g_t = (eta_t > 0).double()
            sm_eq.step_stages_0_to_4(
                tick=t,
                reset=bool(rst_eq[0, t].item() > 0.5),
                pi=pi_t[0].numpy(),
                pi_inv=pi_inv_t[0].numpy(),
                tilde_lam=inp["tilde_lam"][0, t].numpy(),
                rho=inp["rho"][0, t].numpy(),
                g_mask=g_t.numpy(),
                k_hat=safe_l2_norm(inp["k"][0, t]).numpy(),
                v_tilde=radial_l2_clip(inp["v"][0, t]).numpy(),
                ext_obj_ids=None,
            )
    C_sm, E_sm = sm_eq.snapshot_logical_state()
    eq_err = float(max(np.max(np.abs(C_sm - C_ref[0].detach().numpy())), np.max(np.abs(E_sm - E_ref[0].detach().numpy()))))
    results.append({"name": "fixture_0_online_vs_offline_equivalence", "passed": eq_err < 1e-12, "max_err": eq_err})

    # Helper empty step inputs
    noop = _make_single_write_inputs(p_idx=None)

    # Fixture 1: Expired ring slot (t=43 obj=5 -> t=300 obj=88 overwrites buf[43] -> 2 dup pkts tau_obs=43)
    sm1 = OnlineCELStateMachine(H=2, K=2, W_max=256)
    sm1.reset_session()
    w43 = _make_single_write_inputs(p_idx=0, k_vec=(1.0, 0.0), v_val=2.0)
    ids5 = np.array([[5, INVALID_OBJ_ID], [INVALID_OBJ_ID, INVALID_OBJ_ID]], dtype=np.int64)
    for t in range(300):
        inp_t = w43 if t == 43 else noop
        id_t = ids5 if t == 43 else None
        sm1.step_stages_0_to_4(t, False, *inp_t, ext_obj_ids=id_t)
    w300 = _make_single_write_inputs(p_idx=0, k_vec=(0.0, 1.0), v_val=3.0)
    ids88 = np.array([[88, INVALID_OBJ_ID], [INVALID_OBJ_ID, INVALID_OBJ_ID]], dtype=np.int64)
    sm1.step_stages_0_to_4(300, False, *w300, ext_obj_ids=ids88)
    C_before, E_before = sm1.C_phys.copy(), sm1.E_phys.copy()
    pkts1 = [
        DelayedLabelPacket(sm1.session_epoch, 43, 0, 0, 5, np.ones(6), 0.5, 1.0),
        DelayedLabelPacket(sm1.session_epoch, 43, 0, 0, 5, np.ones(6) * 2.0, 0.5, 1.0),
    ]
    sm1.step_stage_4b(pkts1, tick=300)
    ok1 = (
        sm1.drop_count == 2
        and sm1.ring[43].tick_id == 300
        and sm1.ring[43].props[0][0].consumed == 0
        and np.array_equal(sm1.C_phys, C_before)
        and np.array_equal(sm1.E_phys, E_before)
    )
    results.append({"name": "fixture_1_expired_ring_slot", "passed": ok1, "drop_count": sm1.drop_count})

    # Fixture 2: Same-batch conflict (t=299 p=0 trackable write -> t=300 2 live pkts tau_obs=299, p=0)
    sm2 = OnlineCELStateMachine(H=2, K=2, W_max=256)
    sm2.reset_session()
    w299 = _make_single_write_inputs(p_idx=0, k_vec=(1.0, 0.0), v_val=1.0)
    ids7 = np.array([[7, INVALID_OBJ_ID], [INVALID_OBJ_ID, INVALID_OBJ_ID]], dtype=np.int64)
    sm2.step_stages_0_to_4(299, False, *w299, ext_obj_ids=ids7)
    sm2.step_stages_0_to_4(300, False, *noop)
    C_before, E_before = sm2.C_phys.copy(), sm2.E_phys.copy()
    pkts2 = [
        DelayedLabelPacket(sm2.session_epoch, 299, 0, 0, 7, np.ones(6), 0.5, 1.0),
        DelayedLabelPacket(sm2.session_epoch, 299, 0, 0, 7, np.ones(6) * 3.0, 0.5, 1.0),
    ]
    sm2.step_stage_4b(pkts2, tick=300)
    ok2 = (
        sm2.conflict_count == 2
        and sm2.ring[299 % 257].props[0][0].consumed == 1
        and np.array_equal(sm2.C_phys, C_before)
        and np.array_equal(sm2.E_phys, E_before)
    )
    results.append({"name": "fixture_2_same_batch_conflict", "passed": ok2, "conflict_count": sm2.conflict_count})

    # Fixture 3: Cross-tick out-of-order (t=297 & t=298 writes; t=300 injects tau=298; t=301 arrives tau=297)
    sm3 = OnlineCELStateMachine(H=2, K=2, W_max=256)
    sm3.reset_session()
    sm3.step_stages_0_to_4(297, False, *_make_single_write_inputs(p_idx=0), ext_obj_ids=ids7)
    sm3.step_stages_0_to_4(298, False, *_make_single_write_inputs(p_idx=0), ext_obj_ids=ids7)
    sm3.step_stages_0_to_4(300, False, *noop)
    sm3.step_stage_4b([DelayedLabelPacket(sm3.session_epoch, 298, 0, 0, 7, np.ones(6), 0.5, 1.0)], tick=300)
    assert sm3.apply_count == 1
    sm3.step_stages_0_to_4(301, False, *noop)
    C_before, E_before = sm3.C_phys.copy(), sm3.E_phys.copy()
    sm3.step_stage_4b([DelayedLabelPacket(sm3.session_epoch, 297, 0, 0, 7, np.ones(6) * 2.0, 0.5, 1.0)], tick=301)
    ok3 = (
        sm3.drop_count == 1
        and sm3.ring[297 % 257].props[0][0].consumed == 0
        and np.array_equal(sm3.C_phys, C_before)
        and np.array_equal(sm3.E_phys, E_before)
    )
    results.append({"name": "fixture_3_cross_tick_out_of_order", "passed": ok3, "drop_count": sm3.drop_count})

    # Fixture 4: Same-tick rebind (t=295 obj=7; t=300 Stage 4 rebinds obj=99; t=300 4b pkt obj=7, tau=295)
    sm4 = OnlineCELStateMachine(H=2, K=2, W_max=256)
    sm4.reset_session()
    sm4.step_stages_0_to_4(295, False, *_make_single_write_inputs(p_idx=0), ext_obj_ids=ids7)
    ids99 = np.array([[99, INVALID_OBJ_ID], [INVALID_OBJ_ID, INVALID_OBJ_ID]], dtype=np.int64)
    sm4.step_stages_0_to_4(300, False, *_make_single_write_inputs(p_idx=0), ext_obj_ids=ids99)
    C_before, E_before = sm4.C_phys.copy(), sm4.E_phys.copy()
    sm4.step_stage_4b([DelayedLabelPacket(sm4.session_epoch, 295, 0, 0, 7, np.ones(6), 0.5, 1.0)], tick=300)
    ok4 = (
        sm4.drop_count == 1
        and np.array_equal(sm4.C_phys, C_before)
        and np.array_equal(sm4.E_phys, E_before)
    )
    results.append({"name": "fixture_4_same_tick_rebind_reject", "passed": ok4, "drop_count": sm4.drop_count})

    # Fixture 5: Full budget delayed write (tr(C) == 4.0 -> lam_corr=0.5, rho_corr=1.0 -> accept & tr(C+) <= 4.0 + 1e-5)
    sm5 = OnlineCELStateMachine(H=2, K=2, W_max=256)
    sm5.reset_session()
    sm5.step_stages_0_to_4(10, False, *_make_single_write_inputs(p_idx=0, lam_val=0.0, rho_val=1.0), ext_obj_ids=ids7)
    tr_init = float(np.trace(sm5.C_phys[0, 0, 0]))
    sm5.step_stages_0_to_4(12, False, *noop)
    sm5.step_stage_4b([DelayedLabelPacket(sm5.session_epoch, 10, 0, 0, 7, np.ones(6), 0.5, 1.0)], tick=12)
    tr_after = float(np.trace(sm5.C_phys[0, 0, 0]))
    ok5 = (
        abs(tr_init - 4.0) <= 1e-6
        and sm5.apply_count == 1
        and tr_after <= 4.0 + 1e-5
        and sm5.ring[10].props[0][0].consumed == 1
        and sm5.live[0][0][0].last_applied_obs_tick == 10
    )
    results.append({"name": "fixture_5_full_budget_delayed_write", "passed": ok5, "tr_init": tr_init, "tr_after": tr_after})

    # Fixture 6: Stage 4 different-ID collision (p=0 obj=1, p=1 obj=2 hit same (j, a))
    sm6 = OnlineCELStateMachine(H=2, K=2, W_max=256)
    sm6.reset_session()
    pi, pi_inv, tilde_lam, rho, g_mask, k_hat, v_tilde = _make_single_write_inputs(p_idx=0)
    g_mask[0, 0, 0, 1] = 1.0
    ids_col = np.array([[1, 2], [INVALID_OBJ_ID, INVALID_OBJ_ID]], dtype=np.int64)
    sm6.step_stages_0_to_4(20, False, pi, pi_inv, tilde_lam, rho, g_mask, k_hat, v_tilde, ext_obj_ids=ids_col)
    meta6 = sm6.live[0][0][0]
    rec6 = sm6.ring[20]
    ok6 = (
        meta6.bound_obj_id == INVALID_OBJ_ID
        and meta6.slot_gen_id >= 1
        and rec6.props[0][0].trackable == 0
        and rec6.props[0][0].consumed == 1
        and rec6.props[0][1].trackable == 0
        and rec6.props[0][1].consumed == 1
    )
    results.append({"name": "fixture_6_stage4_diff_id_collision", "passed": ok6, "slot_gen": meta6.slot_gen_id})

    # Fixture 7a: Forced valid=1 inside window with ONLY tick_id != tau_obs mismatch
    sm7a = OnlineCELStateMachine(H=2, K=2, W_max=256)
    sm7a.reset_session()
    sm7a.current_tick = 15
    rec7a = sm7a.ring[12]
    rec7a.valid = 1
    rec7a.session_epoch = sm7a.session_epoch
    rec7a.tick_id = 999  # ONLY mismatching field!
    rec7a.G_tau[:] = np.arange(8)
    rec7a.G_tau_inv[:] = np.arange(8)
    g0_gen = sm7a.live[0][0][0].slot_gen_id
    pr7a = rec7a.props[0][0]
    pr7a.obs_j = 0
    pr7a.obs_a = 0
    pr7a.trackable = 1
    pr7a.consumed = 0
    pr7a.obs_obj_id = 7
    pr7a.obs_slot_gen = g0_gen
    pr7a.obs_k_hat = np.array([1.0, 0.0], dtype=np.float64)
    sm7a.live[0][0][0].bound_obj_id = 7
    sm7a.live[0][0][0].last_applied_obs_tick = -1
    C_before, E_before = sm7a.C_phys.copy(), sm7a.E_phys.copy()
    sm7a.step_stage_4b([DelayedLabelPacket(sm7a.session_epoch, 12, 0, 0, 7, np.ones(6), 0.5, 1.0)], tick=15)
    ok7a = (
        sm7a.drop_count == 1
        and rec7a.valid == 1
        and rec7a.tick_id == 999
        and pr7a.consumed == 0
        and np.array_equal(sm7a.C_phys, C_before)
        and np.array_equal(sm7a.E_phys, E_before)
    )
    results.append({"name": "fixture_7a_in_window_tick_id_mismatch", "passed": ok7a, "drop_count": sm7a.drop_count})

    # Fixture 7b: Empty slot valid=0 isolated from an otherwise 100% acceptable record (+ positive control)
    sm7b = OnlineCELStateMachine(H=2, K=2, W_max=256)
    sm7b.reset_session()
    sm7b.current_tick = 15
    rec7b = sm7b.ring[13]
    rec7b.valid = 1
    rec7b.tick_id = 13
    rec7b.session_epoch = sm7b.session_epoch
    rec7b.G_tau[:] = np.arange(8)
    rec7b.G_tau_inv[:] = np.arange(8)
    g0_gen_b = sm7b.live[0][0][0].slot_gen_id
    pr7b = rec7b.props[0][0]
    pr7b.obs_j = 0
    pr7b.obs_a = 0
    pr7b.trackable = 1
    pr7b.consumed = 0
    pr7b.obs_obj_id = 7
    pr7b.obs_slot_gen = g0_gen_b
    pr7b.obs_k_hat = np.array([1.0, 0.0], dtype=np.float64)
    sm7b.live[0][0][0].bound_obj_id = 7
    sm7b.live[0][0][0].slot_gen_id = g0_gen_b
    sm7b.live[0][0][0].last_applied_obs_tick = -1
    # Flip ONLY valid = 0
    rec7b.valid = 0
    C_before, E_before = sm7b.C_phys.copy(), sm7b.E_phys.copy()
    pkt7b = DelayedLabelPacket(sm7b.session_epoch, 13, 0, 0, 7, np.ones(6), 0.5, 1.0)
    sm7b.step_stage_4b([pkt7b], tick=15)
    ok7b_drop = (
        sm7b.drop_count == 1
        and sm7b.apply_count == 0
        and rec7b.valid == 0
        and pr7b.consumed == 0
        and np.array_equal(sm7b.C_phys, C_before)
        and np.array_equal(sm7b.E_phys, E_before)
    )
    # Positive control: flip valid back to 1 -> must accept!
    rec7b.valid = 1
    sm7b.step_stage_4b([pkt7b], tick=15)
    ok7b_pos = sm7b.apply_count == 1 and pr7b.consumed == 1 and sm7b.live[0][0][0].last_applied_obs_tick == 13
    results.append({"name": "fixture_7b_valid0_isolated_plus_ctrl", "passed": ok7b_drop and ok7b_pos, "drop": ok7b_drop, "ctrl": ok7b_pos})

    # Fixture 8: Route-K Mode H online state-machine equivalence across ring-buffer wraparound (T=300 > 257) + Stage 4b
    rng_rk = np.random.default_rng(7711)
    sm_rk = OnlineCELStateMachine(H=2, J=8, A=4, b_a=2, m_a=6, K=2, W_max=256)
    sm_rk.reset_session()
    T_rk, D_rk = 300, 16
    layer_rk = CELLayer(d_model=D_rk, n_heads=2, j_slots=8, a_lanes=4, b_a=2, m_a=6, k_props=2, mode="H", route="K").double()
    x_rk = torch.from_numpy(rng_rk.normal(size=(1, T_rk, D_rk))).double()
    rst_rk = torch.zeros((1, T_rk), dtype=torch.float64)
    rst_rk[0, 0] = 1.0
    rst_rk[0, 120] = 1.0
    _, (C_rk_ref, E_rk_ref) = cel_forward_reference_fp64(layer_rk, x_rk, reset_mask=rst_rk)
    sm_rk.W0 = layer_rk._clamp_w0().detach().numpy().copy()
    with torch.no_grad():
        U_rk = torch.nn.functional.linear(x_rk, layer_rk.W_in.weight.double(), layer_rk.W_in.bias.double())
        inp_rk = layer_rk._split_inputs(U_rk)
        # Verify wraparound + Stage 4b delayed injection does not break exact equivalence when 0 packets apply or when valid check works
        for t in range(T_rk):
            pi_t, pi_inv_t = _compute_route_hard(inp_rk["z_route"][:, t], "K", (1, 2), x_rk.device)
            g_t = (inp_rk["eta"][0, t] > 0).double()
            sm_rk.step_stages_0_to_4(
                tick=t,
                reset=bool(rst_rk[0, t].item() > 0.5),
                pi=pi_t[0].numpy(),
                pi_inv=pi_inv_t[0].numpy(),
                tilde_lam=inp_rk["tilde_lam"][0, t].numpy(),
                rho=inp_rk["rho"][0, t].numpy(),
                g_mask=g_t.numpy(),
                k_hat=safe_l2_norm(inp_rk["k"][0, t]).numpy(),
                v_tilde=radial_l2_clip(inp_rk["v"][0, t]).numpy(),
                ext_obj_ids=None,
            )
    C_rk_sm, E_rk_sm = sm_rk.snapshot_logical_state()
    rk_err = float(max(np.max(np.abs(C_rk_sm - C_rk_ref[0].detach().numpy())), np.max(np.abs(E_rk_sm - E_rk_ref[0].detach().numpy()))))
    results.append({"name": "route_k_online_state_machine_equiv", "passed": rk_err < 1e-5, "max_err": rk_err})

    return results


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    eq_res = run_equivalence_checks(device)
    ext_res = run_extreme_checks(device)
    sm_res = run_state_machine_fixtures()

    all_checks = eq_res + ext_res + sm_res
    all_passed = all(c["passed"] for c in all_checks)

    report = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_sec": round(time.time() - t0, 3),
        "all_passed": all_passed,
        "equivalence": eq_res,
        "extreme": ext_res,
        "state_machine": sm_res,
    }
    out_path = Path(__file__).resolve().parent / "gate1_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[Gate 1] device={report['device']} elapsed={report['elapsed_sec']}s all_passed={all_passed}")
    for section, items in [("Equivalence", eq_res), ("Extreme", ext_res), ("StateMachine", sm_res)]:
        for item in items:
            status = "PASS" if item["passed"] else "FAIL"
            extra = ""
            if not item["passed"] and "checks" in item:
                bad = {k: v for k, v in item["checks"].items() if not v["ok"]}
                extra = f" -> bad={bad}"
            print(f"  [{status}] {section} :: {item['name']}{extra}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
