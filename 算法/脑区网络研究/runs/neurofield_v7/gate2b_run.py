"""Gate 2b training, evaluation, 2x2 hardening diagnostics, AUROC, and stratified bootstrap runner (v7.1)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .cel_core import Q_MIN_VALID, safe_l2_norm
from .gate2_models import (
    ALL_GATE2_MODELS,
    FORMAL_GATE2_MODELS,
    DeltaProductLayer,
    FixedGaugeFieldLayer,
    GatedDeltaNetLayer,
    Gate2SequenceModel,
    rodrigues_so3,
)
from .gate2_tasks import (
    ARG_PAD,
    ATTR_PAD,
    OP_BIND,
    OP_PAD,
    OP_PERM,
    S5_SEEN,
    TASK_NAMES,
    TEST_LENGTHS,
    VAL_PAD,
    generate_sequence,
    generate_test_dataset,
    generate_train_dataset,
    paired_wilcoxon,
    wmw_auroc,
)

BASELINES = (
    "no_transport_cel",
    "fixed_slot_adapter",
    "fixed_gaugefield",
    "gated_deltanet",
    "deltaproduct_nh2",
)
CANDIDATES = ("cel_route_k", "cel_route_g")
ROUTED_CEL_MODELS = ("cel_route_k", "cel_route_g", "cel_route_b")


def verify_baseline_scans_vs_serial(device: torch.device) -> None:
    """Verify Triton AND Blelloch baseline scans match serial loops on BOTH forward and backward (<1e-4)."""
    torch.manual_seed(1234)
    B, T, D = 2, 16, 128
    x = torch.randn((B, T, D), device=device)
    rst = torch.zeros((B, T), device=device)
    rst[:, 6] = 1.0
    g_out = torch.randn((B, T, D), device=device)

    for cls in (FixedGaugeFieldLayer, GatedDeltaNetLayer, DeltaProductLayer):
        m_tri = cls(D).to(device)
        m_ref = copy.deepcopy(m_tri)
        x_tri = x.clone().detach().requires_grad_(True)
        x_ref = x.clone().detach().requires_grad_(True)
        o_t, s_t, _ = m_tri(x_tri, reset_mask=rst, use_triton=True)
        o_r, s_r, _ = m_ref(x_ref, reset_mask=rst, use_triton=False)
        assert (o_t - o_r).abs().max().item() < 1e-4, f"{cls.__name__} fwd out diff"
        assert (s_t - s_r).abs().max().item() < 1e-4, f"{cls.__name__} fwd state diff"

        gs = torch.randn_like(s_r)
        ((o_t * g_out).sum() + (s_t * gs).sum()).backward()
        ((o_r * g_out).sum() + (s_r * gs).sum()).backward()
        assert (x_tri.grad - x_ref.grad).abs().max().item() < 1e-4, f"{cls.__name__} bwd x diff"
        assert (m_tri.W_in.weight.grad - m_ref.W_in.weight.grad).abs().max().item() < 1e-4, f"{cls.__name__} bwd W_in diff"
        assert (m_tri.W_O.weight.grad - m_ref.W_O.weight.grad).abs().max().item() < 1e-4, f"{cls.__name__} bwd W_O diff"


def pack_train_dataset(samples: list[dict[str, Any]], device: torch.device, max_len: int = 16) -> dict[str, torch.Tensor]:
    N = len(samples)
    toks = np.zeros((N, max_len, 7), dtype=np.int64)
    toks[..., 0] = OP_PAD
    toks[..., 1] = ARG_PAD
    toks[..., 2] = ATTR_PAD
    toks[..., 3] = VAL_PAD
    toks[..., 4] = ARG_PAD
    toks[..., 5] = ATTR_PAD
    toks[..., 6] = VAL_PAD
    rst = np.zeros((N, max_len), dtype=np.float32)
    y0 = np.empty(N, dtype=np.int64)
    y1 = np.empty(N, dtype=np.int64)
    is_dual = np.zeros(N, dtype=bool)
    for i, s in enumerate(samples):
        L = s["tokens"].shape[0]
        assert L <= max_len, f"Train sequence L={L} > max_len={max_len}"
        off = max_len - L
        toks[i, off:] = s["tokens"]
        rst[i, off] = 1.0
        y0[i] = s["y0"]
        y1[i] = s["y1"]
        is_dual[i] = (s["meta"]["task"] == "dual")
    return {
        "tokens": torch.from_numpy(toks).to(device),
        "reset_mask": torch.from_numpy(rst).to(device),
        "y0": torch.from_numpy(y0).to(device),
        "y1": torch.from_numpy(y1).to(device),
        "is_dual": torch.from_numpy(is_dual).to(device),
    }


def _generate_m0_only_stage1(seed: int, n_per_task: int = 2000) -> list[dict[str, Any]]:
    rng = np.random.default_rng(1000 + seed)
    samples = []
    for task in TASK_NAMES:
        for _ in range(n_per_task):
            samples.append(generate_sequence(rng, task=task, m_perm=0, n_interf=0, perm_pool=S5_SEEN, is_train=True))
    return samples


def _set_cel_exec_mode(
    model: Gate2SequenceModel,
    eval_mode: str,
    soft_write: bool,
    tau_r: float = 0.15,
    tau_g: float = 0.15,
) -> None:
    if model.model_name not in ROUTED_CEL_MODELS:
        return
    for lyr in model.layers:
        lyr.mode = eval_mode
        lyr.soft_write_gate = soft_write
        lyr.tau_route.fill_(tau_r)
        lyr.tau_gate.fill_(tau_g)


def _compute_tilde_gamma_from_c_prime(
    C_prime: torch.Tensor, q_hat: torch.Tensor, tau: float, c_a: float
) -> torch.Tensor:
    """Compute tilde_gamma [N, H, J] for a given C_prime [N, H, J, 2, 2] and q_hat [N, H, 2]."""
    eye = torch.eye(2, dtype=C_prime.dtype, device=C_prime.device)
    M = C_prime + tau * eye
    m00, m01 = M[..., 0, 0], M[..., 0, 1]
    m10, m11 = M[..., 1, 0], M[..., 1, 1]
    det = m00 * m11 - m01 * m10
    qh = q_hat.unsqueeze(-2)  # [N, H, 1, 2]
    q0, q1 = qh[..., 0], qh[..., 1]
    a0 = (m11 * q0 - m01 * q1) / det
    a1 = (-m10 * q0 + m00 * q1) / det
    alpha = torch.stack([a0, a1], dim=-1)
    q_sq = (qh * qh).sum(dim=-1)
    gamma = q_sq - tau * (qh * alpha).sum(dim=-1)
    tg = gamma / q_sq.clamp(min=1e-12)
    return tg.clamp(0.0, c_a / (tau + c_a))


def _compute_all_layer_dir_scores(
    pfx_layers: list[dict[str, Any]],
    q_layers: list[dict[str, Any]],
    w_tick: torch.Tensor,
    tau: float,
    c_a: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute omega-weighted normalized all-layer directional tilde_gamma on (obs vs orth) keys."""
    N = w_tick.shape[0]
    dev = w_tick.device
    idx_n = torch.arange(N, device=dev)
    so_all = torch.zeros(N, dtype=torch.float32, device=dev)
    sr_all = torch.zeros(N, dtype=torch.float32, device=dev)
    wsum_all = torch.zeros(N, dtype=torch.float32, device=dev)
    k_all_ok = torch.ones(N, dtype=torch.bool, device=dev)

    for pfx_ax, q_ax in zip(pfx_layers, q_layers):
        om_w = pfx_ax["omega"][idx_n, w_tick].sum(dim=2)  # [N, H, A, K]
        k_all = pfx_ax["k"][idx_n, w_tick]                # [N, H, K, A, 2]
        k_hat_all = safe_l2_norm(k_all)
        wsum_l = om_w.flatten(1).sum(dim=-1)
        active_l = wsum_l > 0
        k_fin_valid = (
            torch.isfinite(k_all).flatten(1).all(dim=-1)
            & (torch.linalg.norm(k_all, dim=-1).flatten(1).amax(dim=-1) >= Q_MIN_VALID)
        )
        k_all_ok = k_all_ok & ((~active_l) | k_fin_valid)
        wsum_all = wsum_all + wsum_l

        for a in range(4):
            C_dir_a = q_ax["C_prime"][idx_n, 0, :, :, a, :, :]  # [N, H, J, 2, 2]
            for p in range(2):
                k_hat_ap = k_hat_all[:, :, p, a, :]
                k_orth_ap = torch.stack([-k_hat_ap[..., 1], k_hat_ap[..., 0]], dim=-1)
                r_dir_p = q_ax["r_read"][idx_n, 0, :, p, :]
                s_obs = (r_dir_p * _compute_tilde_gamma_from_c_prime(C_dir_a, k_hat_ap, tau=tau, c_a=c_a)).sum(dim=-1)
                s_orth = (r_dir_p * _compute_tilde_gamma_from_c_prime(C_dir_a, k_orth_ap, tau=tau, c_a=c_a)).sum(dim=-1)
                so_all = so_all + (om_w[:, :, a, p] * s_obs).sum(dim=-1)
                sr_all = sr_all + (om_w[:, :, a, p] * s_orth).sum(dim=-1)

    valid_mask = (wsum_all > 0) & k_all_ok
    w_denom = wsum_all.clamp(min=1e-12)
    return so_all / w_denom, sr_all / w_denom, valid_mask


@torch.no_grad()
def _eval_hardening_grid_l64(
    model: Gate2SequenceModel,
    main_strata: dict[tuple[str, int], list[dict[str, Any]]],
    unseen: dict[int, list[dict[str, Any]]],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Evaluate 2x2 (route mode S/H x write gate S/H) on L=64 for routed CEL models."""
    grid: dict[str, dict[str, float]] = {}
    configs = (
        ("S_S", "S", True),
        ("H_S", "H", True),
        ("S_H", "S", False),
        ("H_H", "H", False),
    )
    for cname, r_mode, s_gate in configs:
        _set_cel_exec_mode(model, eval_mode=r_mode, soft_write=s_gate, tau_r=0.03, tau_g=0.03)
        entry: dict[str, float] = {}
        all_sc: list[float] = []
        g_perm_vals: list[float] = []
        for task in TASK_NAMES:
            samples = main_strata[(task, 64)]
            N = len(samples)
            toks = torch.from_numpy(np.stack([s["tokens"] for s in samples], axis=0)).to(device)
            rst = torch.zeros((N, 63), dtype=torch.float32, device=device)
            rst[:, 0] = 1.0
            need_g = (task == "extrap")
            _, _, states_prev, aux_pfx = model(toks[:, :-1], reset_mask=rst, return_last_aux=need_g)
            if need_g:
                perm_mask = (toks[:, :-1, 0] == OP_PERM)
                if perm_mask.any():
                    pfx_ls = aux_pfx.get("layers", [aux_pfx])
                    g_vals = sum(lx["g_mask"].mean(dim=(-3, -2, -1)) for lx in pfx_ls) / float(len(pfx_ls))
                    g_perm_vals.append(float(g_vals[perm_mask].mean().item()))

            rst_1 = torch.zeros((N, 1), dtype=torch.float32, device=device)
            l0, l1, _, _ = model(toks[:, -1:], states=states_prev, reset_mask=rst_1, return_last_aux=False)
            p0 = l0[:, 0].argmax(dim=-1).cpu().numpy()
            p1 = l1[:, 0].argmax(dim=-1).cpu().numpy()
            y0 = np.array([s["y0"] for s in samples], dtype=np.int64)
            y1 = np.array([s["y1"] for s in samples], dtype=np.int64)

            if task == "dual":
                sc = ((p0 == y0) & (p1 == y1)).astype(np.float64)
            elif task in ("attr_corr", "cf"):
                u_toks = torch.from_numpy(
                    np.stack([s["meta"]["untouched_token"] for s in samples], axis=0)
                ).unsqueeze(1).to(device)
                lu, _, _, _ = model(u_toks, states=states_prev, reset_mask=rst_1, return_last_aux=False)
                pu = lu[:, 0].argmax(dim=-1).cpu().numpy()
                yu = np.array([s["meta"]["untouched_target"] for s in samples], dtype=np.int64)
                sc = 0.5 * (p0 == y0).astype(np.float64) + 0.5 * (pu == yu).astype(np.float64)
            else:
                sc = (p0 == y0).astype(np.float64)
            entry[task] = round(float(np.mean(sc)), 4)
            all_sc.extend(sc.tolist())

        # Unseen L64
        u_samples = unseen[64]
        N_u = len(u_samples)
        toks_u = torch.from_numpy(np.stack([s["tokens"] for s in u_samples], axis=0)).to(device)
        rst_u = torch.zeros((N_u, 64), dtype=torch.float32, device=device)
        rst_u[:, 0] = 1.0
        ul0, _, _, _ = model(toks_u, reset_mask=rst_u, return_last_aux=False)
        pu0 = ul0[:, -1].argmax(dim=-1).cpu().numpy()
        yu0 = np.array([s["y0"] for s in u_samples], dtype=np.int64)
        entry["unseen"] = round(float(np.mean(pu0 == yu0)), 4)
        entry["overall"] = round(float(np.mean(all_sc)), 4)
        if g_perm_vals:
            entry["g_perm"] = round(float(np.mean(g_perm_vals)), 4)
        grid[cname] = entry

    # Restore primary Mode H evaluation state
    _set_cel_exec_mode(model, eval_mode="H", soft_write=False, tau_r=0.03, tau_g=0.03)
    return grid


@torch.no_grad()
def evaluate_model_on_seed(
    model: Gate2SequenceModel,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    _set_cel_exec_mode(model, eval_mode="H", soft_write=False, tau_r=0.03, tau_g=0.03)
    main_strata, unseen = generate_test_dataset(seed=seed, n_strat=200)
    tau = 0.25
    c_a = 4.0

    strata_scores: list[list[float]] = []
    strata_summary: dict[str, float] = {}
    extrap_moved_hits: list[float] = []
    attr_edited_hits: list[float] = []
    attr_misedits: list[float] = []
    attr_both_hits: list[float] = []
    cf_edited_hits: list[float] = []
    cf_misedits: list[float] = []
    cf_both_hits: list[float] = []
    dual_slot_hits: list[float] = []
    g_perm_rates: list[float] = []

    pos_obs_list: list[np.ndarray] = []
    neg_obs_list: list[np.ndarray] = []
    obs_total_pairs = 0
    obs_valid_pairs = 0

    pos_hard_list: list[np.ndarray] = []
    neg_hard_list: list[np.ndarray] = []
    hard_total_pairs = 0
    hard_valid_pairs = 0

    dir_obs_list: list[np.ndarray] = []
    dir_orth_list: list[np.ndarray] = []
    dir_total_pairs = 0
    dir_valid_pairs = 0
    dir_mb_obs_list: list[np.ndarray] = []
    dir_mb_orth_list: list[np.ndarray] = []
    dir_mb_total = 0
    dir_mb_valid = 0

    for task in TASK_NAMES:
        for L in TEST_LENGTHS:
            samples = main_strata[(task, L)]
            N = len(samples)
            toks = torch.from_numpy(np.stack([s["tokens"] for s in samples], axis=0)).to(device)
            rst = torch.zeros((N, L - 1), dtype=torch.float32, device=device)
            rst[:, 0] = 1.0

            _, _, states_prev, aux_pfx = model(toks[:, :-1], reset_mask=rst, return_last_aux=True)

            rst_1 = torch.zeros((N, 1), dtype=torch.float32, device=device)
            logits0_q, logits1_q, _, aux_q = model(
                toks[:, -1:], states=states_prev, reset_mask=rst_1, return_last_aux=True
            )
            pred0 = logits0_q[:, 0].argmax(dim=-1).cpu().numpy()
            pred1 = logits1_q[:, 0].argmax(dim=-1).cpu().numpy()
            y0 = np.array([s["y0"] for s in samples], dtype=np.int64)
            y1 = np.array([s["y1"] for s in samples], dtype=np.int64)

            if task == "dual":
                h0 = (pred0 == y0).astype(np.float64)
                h1 = (pred1 == y1).astype(np.float64)
                sc = h0 * h1  # primary metric: ordered pair exact match
                dual_slot_hits.extend(h0.tolist())
                dual_slot_hits.extend(h1.tolist())
            elif task in ("attr_corr", "cf"):
                u_toks = torch.from_numpy(
                    np.stack([s["meta"]["untouched_token"] for s in samples], axis=0)
                ).unsqueeze(1).to(device)
                logits0_u, _, _, _ = model(u_toks, states=states_prev, reset_mask=rst_1, return_last_aux=False)
                pred_u = logits0_u[:, 0].argmax(dim=-1).cpu().numpy()
                tgt_u = np.array([s["meta"]["untouched_target"] for s in samples], dtype=np.int64)

                ed_hit = (pred0 == y0).astype(np.float64)
                un_hit = (pred_u == tgt_u).astype(np.float64)
                sc = 0.5 * ed_hit + 0.5 * un_hit
                me = (1.0 - un_hit).tolist()
                both = (ed_hit * un_hit).tolist()
                if task == "attr_corr":
                    attr_edited_hits.extend(ed_hit.tolist())
                    attr_misedits.extend(me)
                    attr_both_hits.extend(both)
                else:
                    cf_edited_hits.extend(ed_hit.tolist())
                    cf_misedits.extend(me)
                    cf_both_hits.extend(both)
            else:
                sc = (pred0 == y0).astype(np.float64)
                moved_mask = np.array([bool(s["meta"]["moved"]) for s in samples], dtype=bool)
                if moved_mask.any():
                    extrap_moved_hits.extend(sc[moved_mask].tolist())

            strata_scores.append(sc.tolist())
            strata_summary[f"{task}_L{L}"] = float(np.mean(sc))

            # AUROC_obs, hard AUROC_obs, AUROC_dir, & g(PERM) sparsity on extrap for CEL-family models (all-layer aggregated)
            if task == "extrap" and model.is_cel_family:
                pfx_layers = aux_pfx.get("layers", [aux_pfx])
                q_layers = aux_q.get("layers", [aux_q])
                perm_mask = (toks[:, :-1, 0] == OP_PERM)
                if perm_mask.any():
                    g_vals = sum(lx["g_mask"].mean(dim=(-3, -2, -1)) for lx in pfx_layers) / float(len(pfx_layers))
                    g_perm_rates.append(float(g_vals[perm_mask].mean().item()))

                for pair_idx in (0, 1):
                    tok_p = torch.from_numpy(
                        np.stack([s["meta"]["probe_pairs"][pair_idx][0] for s in samples], axis=0)
                    ).unsqueeze(1).to(device)
                    tok_n = torch.from_numpy(
                        np.stack([s["meta"]["probe_pairs"][pair_idx][1] for s in samples], axis=0)
                    ).unsqueeze(1).to(device)
                    _, _, _, aux_p = model(tok_p, states=states_prev, reset_mask=rst_1, return_last_aux=True)
                    _, _, _, aux_n = model(tok_n, states=states_prev, reset_mask=rst_1, return_last_aux=True)
                    p_layers = aux_p.get("layers", [aux_p])
                    n_layers = aux_n.get("layers", [aux_n])

                    q_fin_all = torch.ones(N, dtype=torch.bool, device=device)
                    q_max_norm = torch.zeros(N, dtype=torch.float32, device=device)
                    score_p = torch.zeros(N, dtype=torch.float32, device=device)
                    score_n = torch.zeros(N, dtype=torch.float32, device=device)
                    for pl, nl in zip(p_layers, n_layers):
                        qp_raw = pl["q"][:, 0]
                        q_fin_all = q_fin_all & torch.isfinite(qp_raw).flatten(1).all(dim=-1)
                        q_max_norm = torch.maximum(q_max_norm, torch.linalg.norm(qp_raw, dim=-1).flatten(1).amax(dim=-1))
                        score_p = score_p + (pl["r_read"][:, 0].unsqueeze(-1) * pl["tilde_gamma"][:, 0]).sum(dim=-2).mean(dim=(-3, -2, -1))
                        score_n = score_n + (nl["r_read"][:, 0].unsqueeze(-1) * nl["tilde_gamma"][:, 0]).sum(dim=-2).mean(dim=(-3, -2, -1))
                    valid_mask = q_fin_all & (q_max_norm >= Q_MIN_VALID)

                    vm_np = valid_mask.cpu().numpy()
                    obs_total_pairs += N
                    obs_valid_pairs += int(vm_np.sum())
                    pos_obs_list.append(score_p.cpu().numpy()[vm_np])
                    neg_obs_list.append(score_n.cpu().numpy()[vm_np])

                    # Hard negative probe: same bound object jp, unbound attr a_unused
                    hp_tok_n = torch.from_numpy(
                        np.stack([s["meta"]["hard_probe_pairs"][pair_idx][1] for s in samples], axis=0)
                    ).unsqueeze(1).to(device)
                    _, _, _, aux_hn = model(hp_tok_n, states=states_prev, reset_mask=rst_1, return_last_aux=True)
                    hn_layers = aux_hn.get("layers", [aux_hn])
                    hn_fin_all = torch.ones(N, dtype=torch.bool, device=device)
                    hn_max_norm = torch.zeros(N, dtype=torch.float32, device=device)
                    score_hn = torch.zeros(N, dtype=torch.float32, device=device)
                    for hnl in hn_layers:
                        qhn_raw = hnl["q"][:, 0]
                        hn_fin_all = hn_fin_all & torch.isfinite(qhn_raw).flatten(1).all(dim=-1)
                        hn_max_norm = torch.maximum(hn_max_norm, torch.linalg.norm(qhn_raw, dim=-1).flatten(1).amax(dim=-1))
                        score_hn = score_hn + (hnl["r_read"][:, 0].unsqueeze(-1) * hnl["tilde_gamma"][:, 0]).sum(dim=-2).mean(dim=(-3, -2, -1))
                    valid_hm = valid_mask & hn_fin_all & (hn_max_norm >= Q_MIN_VALID)
                    vhm_np = valid_hm.cpu().numpy()
                    hard_total_pairs += N
                    hard_valid_pairs += int(vhm_np.sum())
                    pos_hard_list.append(score_p.cpu().numpy()[vhm_np])
                    neg_hard_list.append(score_hn.cpu().numpy()[vhm_np])

                # Well-posed single-bind prefix AUROC_dir across all L in {32,64,128} permutations + multi-bind diagnostic
                w_tick = torch.tensor([s["meta"]["write_tick"] for s in samples], dtype=torch.long, device=device)
                toks_1bind = toks.clone()
                pad_tok = torch.tensor([OP_PAD, ARG_PAD, ATTR_PAD, VAL_PAD, ARG_PAD, ATTR_PAD, VAL_PAD], dtype=toks.dtype, device=device)
                for n_i, s_i in enumerate(samples):
                    wt_i = int(s_i["meta"]["write_tick"])
                    comp_mask = (toks_1bind[n_i, :-1, 0] == OP_BIND)
                    comp_mask[wt_i] = False
                    if comp_mask.any():
                        toks_1bind[n_i, :-1][comp_mask] = pad_tok
                _, _, st_1b, aux_pfx_1b = model(toks_1bind[:, :-1], reset_mask=rst, return_last_aux=True)
                _, _, _, aux_q_1b = model(toks_1bind[:, -1:], states=st_1b, reset_mask=rst_1, return_last_aux=True)
                s_obs_1b, s_orth_1b, vdm_1b = _compute_all_layer_dir_scores(
                    aux_pfx_1b.get("layers", [aux_pfx_1b]),
                    aux_q_1b.get("layers", [aux_q_1b]),
                    w_tick,
                    tau=tau,
                    c_a=c_a,
                )
                vdm_np = vdm_1b.cpu().numpy()
                dir_total_pairs += N
                dir_valid_pairs += int(vdm_np.sum())
                dir_obs_list.append(s_obs_1b.cpu().numpy()[vdm_np])
                dir_orth_list.append(s_orth_1b.cpu().numpy()[vdm_np])

                s_obs_mb, s_orth_mb, vdm_mb = _compute_all_layer_dir_scores(pfx_layers, q_layers, w_tick, tau=tau, c_a=c_a)
                vmb_np = vdm_mb.cpu().numpy()
                dir_mb_total += N
                dir_mb_valid += int(vmb_np.sum())
                dir_mb_obs_list.append(s_obs_mb.cpu().numpy()[vmb_np])
                dir_mb_orth_list.append(s_orth_mb.cpu().numpy()[vmb_np])

    # Unseen diagnostic (S5_unseen extrap L in {32, 64, 128})
    unseen_scores: list[float] = []
    unseen_moved_scores: list[float] = []
    for L in TEST_LENGTHS:
        u_samples = unseen[L]
        N = len(u_samples)
        toks = torch.from_numpy(np.stack([s["tokens"] for s in u_samples], axis=0)).to(device)
        rst = torch.zeros((N, L), dtype=torch.float32, device=device)
        rst[:, 0] = 1.0
        logits0_u, _, _, _ = model(toks, reset_mask=rst, return_last_aux=False)
        pred0 = logits0_u[:, -1].argmax(dim=-1).cpu().numpy()
        y0 = np.array([s["y0"] for s in u_samples], dtype=np.int64)
        hits = (pred0 == y0).astype(np.float64)
        unseen_scores.extend(hits.tolist())
        mm = np.array([bool(s["meta"]["moved"]) for s in u_samples], dtype=bool)
        if mm.any():
            unseen_moved_scores.extend(hits[mm].tolist())

    res: dict[str, Any] = {
        "model": model.model_name,
        "seed": seed,
        "state_bytes_per_layer": model.state_bytes_per_layer(),
        "overall_acc": float(np.mean(strata_scores)),
        "task_means": {
            task: float(np.mean([strata_summary[f"{task}_L{L}"] for L in TEST_LENGTHS])) for task in TASK_NAMES
        },
        "strata_means": strata_summary,
        "strata_scores": strata_scores,  # [12, 200]
        "extrap_moved_acc": float(np.mean(extrap_moved_hits)),
        "unseen_extrap_acc": float(np.mean(unseen_scores)),
        "unseen_moved_acc": float(np.mean(unseen_moved_scores)),
        "attr_edited_acc": float(np.mean(attr_edited_hits)),
        "attr_misedit_rate": float(np.mean(attr_misedits)),
        "attr_both_acc": float(np.mean(attr_both_hits)),
        "cf_edited_acc": float(np.mean(cf_edited_hits)),
        "cf_misedit_rate": float(np.mean(cf_misedits)),
        "cf_both_acc": float(np.mean(cf_both_hits)),
        "dual_slot_acc": float(np.mean(dual_slot_hits)),
    }

    if model.is_cel_family:
        cov_obs = obs_valid_pairs / obs_total_pairs if obs_total_pairs > 0 else 0.0
        cov_hard = hard_valid_pairs / hard_total_pairs if hard_total_pairs > 0 else 0.0
        cov_dir = dir_valid_pairs / dir_total_pairs if dir_total_pairs > 0 else 0.0
        cov_dir_mb = dir_mb_valid / dir_mb_total if dir_mb_total > 0 else 0.0
        pos_all = np.concatenate(pos_obs_list, axis=0)
        neg_all = np.concatenate(neg_obs_list, axis=0)
        pos_h = np.concatenate(pos_hard_list, axis=0)
        neg_h = np.concatenate(neg_hard_list, axis=0)
        d_obs_all = np.concatenate(dir_obs_list, axis=0)
        d_orth_all = np.concatenate(dir_orth_list, axis=0)
        d_mb_obs = np.concatenate(dir_mb_obs_list, axis=0)
        d_mb_orth = np.concatenate(dir_mb_orth_list, axis=0)
        res.update(
            {
                "cov_obs": cov_obs,
                "auroc_obs": wmw_auroc(pos_all, neg_all) if (cov_obs > 0 and pos_all.size > 0 and neg_all.size > 0) else 0.0,
                "cov_obs_hard": cov_hard,
                "auroc_obs_hard": wmw_auroc(pos_h, neg_h) if (cov_hard > 0 and pos_h.size > 0 and neg_h.size > 0) else 0.0,
                "cov_dir": cov_dir,
                "auroc_dir": paired_wilcoxon(d_obs_all, d_orth_all) if (cov_dir > 0 and d_obs_all.size > 0) else 0.0,
                "cov_dir_multibind": cov_dir_mb,
                "auroc_dir_multibind": paired_wilcoxon(d_mb_obs, d_mb_orth) if (cov_dir_mb > 0 and d_mb_obs.size > 0) else 0.0,
                "g_perm_rate": float(np.mean(g_perm_rates)) if g_perm_rates else 0.0,
            }
        )
    else:
        res.update(
            {
                "cov_obs": None,
                "auroc_obs": None,
                "cov_obs_hard": None,
                "auroc_obs_hard": None,
                "cov_dir": None,
                "auroc_dir": None,
                "cov_dir_multibind": None,
                "auroc_dir_multibind": None,
                "g_perm_rate": None,
            }
        )

    if model.model_name in ROUTED_CEL_MODELS:
        res["hardening_grid_L64"] = _eval_hardening_grid_l64(model, main_strata, unseen, device)
    else:
        res["hardening_grid_L64"] = None
    return res


def train_and_eval_one(
    model_name: str,
    seed: int,
    steps: int,
    batch_size: int,
    out_dir: Path,
    device: torch.device,
    eval_only: bool = False,
    use_compile: bool = False,
    skip_existing: bool = False,
    use_cuda_graph: bool = True,
    warmup_mode: str = "two_stage",
) -> dict[str, Any]:
    suffix = "" if warmup_mode == "two_stage" else f"_{warmup_mode}"
    out_json = out_dir / f"{model_name}_s{seed}{suffix}.json"
    ckpt_path = out_dir / f"{model_name}_s{seed}{suffix}.pt"
    if skip_existing and out_json.exists() and ckpt_path.exists():
        ev = json.loads(out_json.read_text(encoding="utf-8"))
        print(f"[SKIP] {model_name:20s} s={seed} overall={ev['overall_acc']:.4f}", flush=True)
        return ev

    torch.manual_seed(seed)
    model = Gate2SequenceModel(model_name=model_name, d_model=128, n_layers=2, num_classes=16).to(device)
    is_smooth_to_hard = model_name in ROUTED_CEL_MODELS
    if is_smooth_to_hard:
        _set_cel_exec_mode(model, eval_mode="S", soft_write=True, tau_r=1.0, tau_g=1.0)
    train_net: torch.nn.Module = torch.compile(model) if use_compile else model

    t0 = time.time()
    train_loss_final = None
    if eval_only and ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    else:
        stage1_end = int(0.2 * steps)
        if warmup_mode == "two_stage":
            data1 = pack_train_dataset(generate_train_dataset(seed=seed, stage=1, n_per_task=2000), device=device, max_len=16)
        elif warmup_mode == "m0_only":
            data1 = pack_train_dataset(_generate_m0_only_stage1(seed=seed, n_per_task=2000), device=device, max_len=16)
        elif warmup_mode == "no_warmup":
            stage1_end = 0
            data1 = None
        else:
            raise ValueError(f"Unknown warmup_mode={warmup_mode}")
        data2 = pack_train_dataset(generate_train_dataset(seed=seed, stage=2, n_per_task=25000), device=device, max_len=16)

        # Shared LR schedule: 500 warmup -> cosine to 1e-4 from peak 1e-3
        lr_vals = [
            (1e-3 * float(s + 1) / 500.0)
            if s < 500
            else (1e-4 + (1e-3 - 1e-4) * 0.5 * (1.0 + math.cos(math.pi * float(s - 500) / max(1, steps - 500))))
            for s in range(steps)
        ]
        # Cosine temperature anneal: tau_route & tau_gate 1.0 -> 0.03 over [0.25, 0.85] * steps, holding 0.03 in final 15%
        tau_start_step = int(0.25 * steps)
        tau_end_step = int(0.85 * steps)
        tau_route_vals = [
            1.0
            if s < tau_start_step
            else (
                0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * float(s - tau_start_step) / max(1, tau_end_step - tau_start_step)))
                if s < tau_end_step
                else 0.03
            )
            for s in range(steps)
        ]
        tau_gate_vals = list(tau_route_vals)
        # Generic write-sparsity regularizer beta: 0 in stage [0, 0.25), linear ramp 0 -> 0.20 over [0.25, 0.70], then 0.20
        beta_start_step = int(0.25 * steps)
        beta_peak_step = int(0.70 * steps)
        beta_vals = [
            0.0
            if s < beta_start_step
            else (
                0.20 * float(s - beta_start_step) / max(1, beta_peak_step - beta_start_step)
                if s < beta_peak_step
                else 0.20
            )
            for s in range(steps)
        ]
        # Generic Birkhoff routing sharpness regularizer gamma: 0 before 0.25, linear ramp 0 -> 0.05 over [0.25, 0.75], then 0.05
        gamma_start_step = int(0.25 * steps)
        gamma_peak_step = int(0.75 * steps)
        gamma_vals = [
            0.0
            if s < gamma_start_step
            else (
                0.05 * float(s - gamma_start_step) / max(1, gamma_peak_step - gamma_start_step)
                if s < gamma_peak_step
                else 0.05
            )
            for s in range(steps)
        ]

        shuf_gen = torch.Generator(device="cpu").manual_seed(5000 + seed)
        order1 = torch.randperm(data1["tokens"].shape[0], generator=shuf_gen).to(device) if data1 is not None else None
        order2 = torch.randperm(data2["tokens"].shape[0], generator=shuf_gen).to(device)
        ptr1, ptr2 = 0, 0

        model.train()
        ema_loss = 0.0

        if use_cuda_graph and device.type == "cuda" and (not use_compile):
            lr_sched = torch.tensor(lr_vals, dtype=torch.float32, device=device)
            lr_t = torch.tensor(lr_vals[0], dtype=torch.float32, device=device)
            tau_route_sched = torch.tensor(tau_route_vals, dtype=torch.float32, device=device)
            tau_gate_sched = torch.tensor(tau_gate_vals, dtype=torch.float32, device=device)
            beta_sched = torch.tensor(beta_vals, dtype=torch.float32, device=device)
            beta_t = torch.tensor(beta_vals[0], dtype=torch.float32, device=device)
            gamma_sched = torch.tensor(gamma_vals, dtype=torch.float32, device=device)
            gamma_t = torch.tensor(gamma_vals[0], dtype=torch.float32, device=device)
            opt = torch.optim.AdamW(
                model.parameters(),
                lr=lr_t,
                betas=(0.9, 0.95),
                weight_decay=0.01,
                fused=True,
                capturable=True,
            )
            toks_buf = torch.zeros((batch_size, 16, 7), dtype=torch.long, device=device)
            rst_buf = torch.zeros((batch_size, 16), dtype=torch.float32, device=device)
            rst_buf[:, 0] = 1.0
            y0_buf = torch.zeros((batch_size,), dtype=torch.long, device=device)
            y1_buf = torch.zeros((batch_size,), dtype=torch.long, device=device)
            dual_buf = torch.zeros((batch_size,), dtype=torch.bool, device=device)
            loss_buf = torch.zeros((), dtype=torch.float32, device=device)

            init_state = copy.deepcopy(model.state_dict())
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    opt.zero_grad(set_to_none=False)
                    l0, l1, _, aux_tr = model(toks_buf, reset_mask=rst_buf, return_last_aux=False)
                    lvec = torch.where(
                        dual_buf,
                        F.cross_entropy(l0[:, -1], y0_buf, reduction="none") + F.cross_entropy(l1[:, -1], y1_buf, reduction="none"),
                        F.cross_entropy(l0[:, -1], y0_buf, reduction="none"),
                    )
                    loss_step = lvec.mean()
                    if model.is_cel_family and "s_hit_soft_mean" in aux_tr:
                        loss_step = loss_step + beta_t * aux_tr["s_hit_soft_mean"]
                    if is_smooth_to_hard and "route_ent_mean" in aux_tr:
                        loss_step = loss_step + gamma_t * aux_tr["route_ent_mean"]
                    loss_step.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                del l0, l1, aux_tr, lvec, loss_step
            side.synchronize()

            model.load_state_dict(init_state)
            for st in opt.state.values():
                for v in st.values():
                    if torch.is_tensor(v):
                        v.zero_()
            opt.zero_grad(set_to_none=False)

            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=side):
                opt.zero_grad(set_to_none=False)
                l0, l1, _, aux_tr = model(toks_buf, reset_mask=rst_buf, return_last_aux=False)
                lvec = torch.where(
                    dual_buf,
                    F.cross_entropy(l0[:, -1], y0_buf, reduction="none") + F.cross_entropy(l1[:, -1], y1_buf, reduction="none"),
                    F.cross_entropy(l0[:, -1], y0_buf, reduction="none"),
                )
                loss_step = lvec.mean()
                if model.is_cel_family and "s_hit_soft_mean" in aux_tr:
                    loss_step = loss_step + beta_t * aux_tr["s_hit_soft_mean"]
                if is_smooth_to_hard and "route_ent_mean" in aux_tr:
                    loss_step = loss_step + gamma_t * aux_tr["route_ent_mean"]
                loss_buf.copy_(loss_step)
                loss_step.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            torch.cuda.current_stream().wait_stream(side)

            for step in range(steps):
                if data1 is not None and step < stage1_end:
                    assert order1 is not None
                    if ptr1 + batch_size > order1.numel():
                        order1 = torch.randperm(data1["tokens"].shape[0], generator=shuf_gen).to(device)
                        ptr1 = 0
                    idx = order1[ptr1 : ptr1 + batch_size]
                    ptr1 += batch_size
                    src = data1
                else:
                    if ptr2 + batch_size > order2.numel():
                        order2 = torch.randperm(data2["tokens"].shape[0], generator=shuf_gen).to(device)
                        ptr2 = 0
                    idx = order2[ptr2 : ptr2 + batch_size]
                    ptr2 += batch_size
                    src = data2

                toks_buf.copy_(src["tokens"][idx])
                rst_buf.copy_(src["reset_mask"][idx])
                y0_buf.copy_(src["y0"][idx])
                y1_buf.copy_(src["y1"][idx])
                dual_buf.copy_(src["is_dual"][idx])
                lr_t.copy_(lr_sched[step])
                if model.is_cel_family:
                    beta_t.copy_(beta_sched[step])
                if is_smooth_to_hard:
                    gamma_t.copy_(gamma_sched[step])
                    tr_v = tau_route_sched[step]
                    tg_v = tau_gate_sched[step]
                    for lyr in model.layers:
                        lyr.tau_route.copy_(tr_v)
                        lyr.tau_gate.copy_(tg_v)
                cg.replay()

                if step == 0 or (step + 1) % 500 == 0:
                    l_val = float(loss_buf.item())
                    if not math.isfinite(l_val):
                        raise RuntimeError(f"Non-finite training loss at step={step} for {model_name} seed={seed}")
                    ema_loss = l_val if step == 0 else (0.7 * ema_loss + 0.3 * l_val)
                if (step + 1) % 2500 == 0:
                    print(
                        f"  [{model_name} s={seed}] step={step+1}/{steps} lr={lr_vals[step]:.2e} tau=({tau_route_vals[step]:.2f},{tau_gate_vals[step]:.2f}) ema_loss={ema_loss:.4f} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
        else:
            opt = torch.optim.AdamW(
                model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01, fused=(device.type == "cuda")
            )
            for step in range(steps):
                if data1 is not None and step < stage1_end:
                    assert order1 is not None
                    if ptr1 + batch_size > order1.numel():
                        order1 = torch.randperm(data1["tokens"].shape[0], generator=shuf_gen).to(device)
                        ptr1 = 0
                    idx = order1[ptr1 : ptr1 + batch_size]
                    ptr1 += batch_size
                    src = data1
                else:
                    if ptr2 + batch_size > order2.numel():
                        order2 = torch.randperm(data2["tokens"].shape[0], generator=shuf_gen).to(device)
                        ptr2 = 0
                    idx = order2[ptr2 : ptr2 + batch_size]
                    ptr2 += batch_size
                    src = data2

                lr = lr_vals[step]
                for pg in opt.param_groups:
                    pg["lr"] = lr
                if is_smooth_to_hard:
                    for lyr in model.layers:
                        lyr.tau_route.fill_(tau_route_vals[step])
                        lyr.tau_gate.fill_(tau_gate_vals[step])

                logits0, logits1, _, aux_tr = train_net(src["tokens"][idx], reset_mask=src["reset_mask"][idx], return_last_aux=False)
                loss_0 = F.cross_entropy(logits0[:, -1], src["y0"][idx], reduction="none")
                loss_1 = F.cross_entropy(logits1[:, -1], src["y1"][idx], reduction="none")
                loss_vec = torch.where(src["is_dual"][idx], loss_0 + loss_1, loss_0)
                loss = loss_vec.mean()
                if model.is_cel_family and "s_hit_soft_mean" in aux_tr:
                    loss = loss + beta_vals[step] * aux_tr["s_hit_soft_mean"]
                if is_smooth_to_hard and "route_ent_mean" in aux_tr:
                    loss = loss + gamma_vals[step] * aux_tr["route_ent_mean"]

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                if step == 0 or (step + 1) % 500 == 0:
                    l_val = float(loss.item())
                    if not math.isfinite(l_val):
                        raise RuntimeError(f"Non-finite training loss at step={step} for {model_name} seed={seed}")
                    ema_loss = l_val if step == 0 else (0.7 * ema_loss + 0.3 * l_val)
                if (step + 1) % 2500 == 0:
                    print(
                        f"  [{model_name} s={seed}] step={step+1}/{steps} lr={lr:.2e} ema_loss={ema_loss:.4f} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )

        train_loss_final = ema_loss
        torch.save(model.state_dict(), ckpt_path)

    ev = evaluate_model_on_seed(model, seed=seed, device=device)
    ev["warmup_mode"] = warmup_mode
    ev["elapsed_sec"] = round(time.time() - t0, 2)
    ev["train_ema_loss"] = train_loss_final
    ev["n_params"] = sum(p.numel() for p in model.parameters())
    out_json.write_text(json.dumps(ev, indent=2), encoding="utf-8")

    au_str = (
        f"cov_obs={ev['cov_obs']:.4f} auroc_obs={ev['auroc_obs']:.4f} "
        f"auroc_obs_hard={ev['auroc_obs_hard']:.4f} cov_dir={ev['cov_dir']:.4f} "
        f"auroc_dir={ev['auroc_dir']:.4f} g_perm={ev['g_perm_rate']:.4f}"
        if ev["auroc_obs"] is not None
        else "auroc=N/A"
    )
    print(
        f"[DONE] {model_name:20s} s={seed} overall={ev['overall_acc']:.4f} "
        f"(ex={ev['task_means']['extrap']:.3f}, ac={ev['task_means']['attr_corr']:.3f}, cf={ev['task_means']['cf']:.3f}, du={ev['task_means']['dual']:.3f}) "
        f"unseen={ev['unseen_extrap_acc']:.3f}(mv={ev['unseen_moved_acc']:.3f}) "
        f"me_ac={ev['attr_misedit_rate']:.3f} me_cf={ev['cf_misedit_rate']:.3f} {au_str} ({ev['elapsed_sec']}s)",
        flush=True,
    )
    if ev["hardening_grid_L64"] is not None:
        hg = ev["hardening_grid_L64"]
        print(
            f"  [2x2 L64 {model_name}] S_S={hg['S_S']['overall']:.4f}(u={hg['S_S']['unseen']:.3f}) "
            f"H_S={hg['H_S']['overall']:.4f}(u={hg['H_S']['unseen']:.3f}) "
            f"S_H={hg['S_H']['overall']:.4f}(u={hg['S_H']['unseen']:.3f}) "
            f"H_H={hg['H_H']['overall']:.4f}(u={hg['H_H']['unseen']:.3f})",
            flush=True,
        )
    return ev


def summarize_results(out_dir: Path, seeds: list[int]) -> dict[str, Any]:
    """Aggregate all completed models and test formal Gate 2b pass criteria (§3.3)."""
    loaded: dict[str, list[dict[str, Any]]] = {}
    for m in FORMAL_GATE2_MODELS:
        rows = []
        for s in seeds:
            p = out_dir / f"{m}_s{s}.json"
            if p.exists():
                rows.append(json.loads(p.read_text(encoding="utf-8")))
        if len(rows) == len(seeds):
            loaded[m] = rows

    summary: dict[str, Any] = {"seeds": seeds, "models": {}}
    for m, rows in loaded.items():
        s_entry: dict[str, Any] = {
            "overall_mean": float(np.mean([r["overall_acc"] for r in rows])),
            "overall_per_seed": [r["overall_acc"] for r in rows],
            "unseen_mean": float(np.mean([r["unseen_extrap_acc"] for r in rows])),
            "unseen_moved_mean": float(np.mean([r["unseen_moved_acc"] for r in rows])),
            "task_means": {t: float(np.mean([r["task_means"][t] for r in rows])) for t in TASK_NAMES},
            "attr_misedit_max": float(np.max([r["attr_misedit_rate"] for r in rows])),
            "cf_misedit_max": float(np.max([r["cf_misedit_rate"] for r in rows])),
            "n_params": rows[0]["n_params"],
            "state_bytes_per_layer": rows[0]["state_bytes_per_layer"],
        }
        if rows[0]["auroc_obs"] is not None:
            s_entry["auroc_obs_min"] = float(np.min([r["auroc_obs"] for r in rows]))
            s_entry["auroc_obs_hard_min"] = float(np.min([r["auroc_obs_hard"] for r in rows]))
            s_entry["cov_obs_min"] = float(np.min([r["cov_obs"] for r in rows]))
            s_entry["auroc_dir_min"] = float(np.min([r["auroc_dir"] for r in rows]))
            s_entry["cov_dir_min"] = float(np.min([r["cov_dir"] for r in rows]))
            s_entry["g_perm_max"] = float(np.max([r["g_perm_rate"] for r in rows]))
        summary["models"][m] = s_entry

    if all(b in loaded for b in BASELINES):
        b_means = {b: summary["models"][b]["overall_mean"] for b in BASELINES}
        best_b_val = max(b_means.values())
        tied_best = [b for b, val in b_means.items() if abs(val - best_b_val) <= 1e-12]

        model_strata_arr: dict[str, np.ndarray] = {}
        for m, rows in loaded.items():
            per_stratum = [np.concatenate([np.asarray(r["strata_scores"][k]) for r in rows]) for k in range(12)]
            model_strata_arr[m] = np.stack(per_stratum, axis=0)

        verdicts: dict[str, Any] = {}
        for cand in CANDIDATES:
            if cand not in loaded:
                continue
            c_rows = loaded[cand]
            c_mean = summary["models"][cand]["overall_mean"]
            wins_all = {
                b: all(c_rows[i]["overall_acc"] > loaded[b][i]["overall_acc"] for i in range(len(seeds)))
                for b in BASELINES
            }

            rng_boot = np.random.Generator(np.random.PCG64(2026))
            B_boot = 10000
            N_per_stratum = model_strata_arr[cand].shape[1]
            vs_best: dict[str, Any] = {}
            all_bstar_ok = True
            for b_star in tied_best:
                b_mean = b_means[b_star]
                net_gain = c_mean - b_mean
                err_c = max(1e-12, 1.0 - c_mean)
                err_b = 1.0 - b_mean
                err_ratio = err_b / err_c

                deltas = np.zeros(B_boot, dtype=np.float64)
                c_arr = model_strata_arr[cand]
                b_arr = model_strata_arr[b_star]
                for stratum_idx in range(12):
                    idx_bs = rng_boot.integers(0, N_per_stratum, size=(B_boot, N_per_stratum))
                    deltas += (c_arr[stratum_idx][idx_bs].mean(axis=1) - b_arr[stratum_idx][idx_bs].mean(axis=1)) / 12.0
                ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5], method="linear")
                ok_bs = ((net_gain >= 0.15) or (err_ratio >= 2.0)) and (ci_lo > 0.0)
                if not ok_bs:
                    all_bstar_ok = False
                vs_best[b_star] = {
                    "net_gain": float(net_gain),
                    "err_ratio": float(err_ratio),
                    "boot_ci95_low": float(ci_lo),
                    "boot_ci95_high": float(ci_hi),
                    "passed": bool(ok_bs),
                }

            me_ok = (
                summary["models"][cand]["attr_misedit_max"] < 0.05
                and summary["models"][cand]["cf_misedit_max"] < 0.05
            )
            au_ok = (
                summary["models"][cand]["auroc_obs_min"] >= 0.90
                and summary["models"][cand]["cov_obs_min"] >= 0.99
                and summary["models"][cand]["auroc_dir_min"] >= 0.90
                and summary["models"][cand]["cov_dir_min"] >= 0.99
            )
            cand_pass = all(wins_all.values()) and all_bstar_ok and me_ok and au_ok
            verdicts[cand] = {
                "passed": bool(cand_pass),
                "wins_all_baselines_all_seeds": wins_all,
                "tied_strongest_baselines": tied_best,
                "vs_tied_best": vs_best,
                "misedit_lt_5pct_all_seeds": bool(me_ok),
                "auroc_ge_090_cov_099_all_seeds": bool(au_ok),
            }
        summary["verdicts"] = verdicts

    sum_path = out_dir.parent / "gate2b_summary.json"
    tmp_path = out_dir.parent / f"gate2b_summary.tmp.{os.getpid()}.json"
    tmp_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tmp_path.replace(sum_path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=",".join(FORMAL_GATE2_MODELS))
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out-dir", default="runs/neurofield_v7/gate2b_out")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--skip-serial-check", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--warmup-mode", default="two_stage", choices=("two_stage", "m0_only", "no_warmup"))
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    if args.summarize:
        s = summarize_results(out_dir, seeds=seeds)
        print(json.dumps({k: v for k, v in s.items() if k != "models"}, indent=2))
        return 0

    if not args.skip_serial_check:
        verify_baseline_scans_vs_serial(device)
        print("[Check] FixedGaugeField / GatedDeltaNet / DeltaProduct Blelloch == serial loop (<1e-4) OK", flush=True)

    models = list(FORMAL_GATE2_MODELS) if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        for s in seeds:
            train_and_eval_one(
                model_name=m,
                seed=s,
                steps=args.steps,
                batch_size=args.batch_size,
                out_dir=out_dir,
                device=device,
                eval_only=args.eval_only,
                use_compile=args.compile,
                skip_existing=args.skip_existing,
                use_cuda_graph=(not args.no_cuda_graph),
                warmup_mode=args.warmup_mode,
            )

    if args.warmup_mode == "two_stage":
        summarize_results(out_dir, seeds=seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
