"""Gate 2a zero-training analytical projection verification (v7.0-RC15 §3.3).

Verifies zero-leakage analytical CEL unit (H=1, J=8, A=4, b_a=2, m_a=16, K=2,
tau=0.25, c_a=4.0, W_0=0) across all 5 seeds s in {0..4} on the full Gate 2
test suite (12 strata x 200 seqs + 3 x 200 unseen extrap seqs per seed).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .cel_core import radial_l2_clip, safe_l2_norm, spd_ridge_solve
from .gate2_tasks import (
    OP_BIND,
    OP_BIND_DUAL,
    OP_CORR,
    OP_INTERF,
    OP_PERM,
    OP_QUERY,
    OP_QUERY_DUAL,
    TASK_NAMES,
    TEST_LENGTHS,
    generate_test_dataset,
    paired_wilcoxon,
    wmw_auroc,
)


def _perm_inv_from_vec(perm_vec: np.ndarray) -> np.ndarray:
    perm = list(int(x) for x in perm_vec) + [5, 6, 7]
    inv = np.empty(8, dtype=np.int64)
    for i, j in enumerate(perm):
        inv[j] = i
    return inv


def run_analytical_sequence_batch(
    samples: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Run exact vectorized analytical CEL unit on a batch of equal-L sequences."""
    N = len(samples)
    L = int(samples[0]["tokens"].shape[0])
    H, J, A, b_a, m_a, K = 1, 8, 4, 2, 16, 2
    tau, c_a = 0.25, 4.0

    toks = np.stack([s["tokens"] for s in samples], axis=0)  # [N, L, 7]
    C = torch.zeros((N, H, J, A, b_a, b_a), dtype=torch.float64, device=device)
    E = torch.zeros((N, H, J, A, m_a, b_a), dtype=torch.float64, device=device)
    W0 = torch.zeros((H, A, m_a, b_a), dtype=torch.float64, device=device)

    k_unit = safe_l2_norm(torch.tensor([1.0, 0.0], dtype=torch.float64, device=device))  # ~ (1, 0)
    kkT = torch.outer(k_unit, k_unit)  # [2, 2]
    eye_vals = torch.eye(m_a, dtype=torch.float64, device=device)
    v_tilde_table = radial_l2_clip(eye_vals)  # (8 / sqrt(65)) * e_val

    for t in range(L):
        # Stage 0: reset on t == 0
        if t == 0:
            C.zero_()
            E.zero_()

        # Stage 1: Transport via ground-truth pi*_t
        op_t = toks[:, t, 0]
        arg0_t = toks[:, t, 1]
        pi_inv = np.broadcast_to(np.arange(8, dtype=np.int64), (N, 8)).copy()
        perm_rows = np.where(op_t == OP_PERM)[0]
        for idx in perm_rows:
            pi_inv[idx] = _perm_inv_from_vec(toks[idx, t, 1:6])
        pi_inv_t = torch.from_numpy(pi_inv).to(device).view(N, 1, 8)
        C = torch.gather(C, 2, pi_inv_t.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand_as(C))
        E = torch.gather(E, 2, pi_inv_t.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand_as(E))

        # Stage 2 & Stage 4: Exact ground-truth write masks g*(p) with lam=0, rho=1 on hits; lam=1, omega=0 elsewhere
        g = torch.zeros((N, H, J, A, K), dtype=torch.float64, device=device)
        v_p0 = torch.zeros((N, m_a), dtype=torch.float64, device=device)
        v_p1 = torch.zeros((N, m_a), dtype=torch.float64, device=device)

        single_write_mask = (op_t == OP_BIND) | (op_t == OP_CORR) | (op_t == OP_INTERF)
        sw_rows = np.where(single_write_mask)[0]
        if sw_rows.size > 0:
            r_t = torch.from_numpy(sw_rows).to(device)
            j_t = torch.from_numpy(toks[sw_rows, t, 1]).to(device)
            a_t = torch.from_numpy(toks[sw_rows, t, 2]).to(device)
            val_t = torch.from_numpy(toks[sw_rows, t, 3]).to(device)
            g[r_t, 0, j_t, a_t, 0] = 1.0
            v_p0[r_t] = v_tilde_table[val_t]

        dual_rows = np.where(op_t == OP_BIND_DUAL)[0]
        if dual_rows.size > 0:
            r_t = torch.from_numpy(dual_rows).to(device)
            j0_t = torch.from_numpy(toks[dual_rows, t, 1]).to(device)
            a0_t = torch.from_numpy(toks[dual_rows, t, 2]).to(device)
            v0_t = torch.from_numpy(toks[dual_rows, t, 3]).to(device)
            j1_t = torch.from_numpy(toks[dual_rows, t, 4]).to(device)
            a1_t = torch.from_numpy(toks[dual_rows, t, 5]).to(device)
            v1_t = torch.from_numpy(toks[dual_rows, t, 6]).to(device)
            g[r_t, 0, j0_t, a0_t, 0] = 1.0
            g[r_t, 0, j1_t, a1_t, 1] = 1.0
            v_p0[r_t] = v_tilde_table[v0_t]
            v_p1[r_t] = v_tilde_table[v1_t]

        s_hit = 1.0 - torch.prod(1.0 - g, dim=-1)
        lam = 1.0 - s_hit  # tilde_lam = 0 on hit channels
        W_tot = c_a * (1.0 - lam)  # rho = 1.0
        g_sum = g.sum(dim=-1, keepdim=True)
        omega = W_tot.unsqueeze(-1) * (g / (g_sum + (g_sum == 0).to(torch.float64)))

        C = lam.unsqueeze(-1).unsqueeze(-1) * C
        E = lam.unsqueeze(-1).unsqueeze(-1) * E

        # Apply analytical writes (W0 = 0)
        C = C + (omega[..., 0] + omega[..., 1]).unsqueeze(-1).unsqueeze(-1) * kkT.view(1, 1, 1, 1, b_a, b_a)
        vk0 = torch.einsum("nm,b->nmb", v_p0, k_unit).view(N, 1, 1, 1, m_a, b_a)
        vk1 = torch.einsum("nm,b->nmb", v_p1, k_unit).view(N, 1, 1, 1, m_a, b_a)
        E = E + omega[..., 0].unsqueeze(-1).unsqueeze(-1) * vk0 + omega[..., 1].unsqueeze(-1).unsqueeze(-1) * vk1

    # Post-sequence readout at t = L-1 (C_prime = C, E_prime = E since query ticks are no-write)
    q_obs_raw = torch.tensor([1.0, 0.0], dtype=torch.float64, device=device)
    q_orth_raw = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
    q_pair = torch.stack([safe_l2_norm(q_obs_raw), safe_l2_norm(q_orth_raw)], dim=0)  # [K=2, 2]
    q_hat = q_pair.view(1, 1, 2, 1, 2).expand(N, 1, 2, A, 2)
    q_norm = torch.ones((N, 1, 2, A), dtype=torch.float64, device=device)

    y_hat, _gamma, tilde_gamma, _ubar, _faults = spd_ridge_solve(C, E, q_hat, q_norm, W0, tau, c_a)
    # y_hat[:, 0, p=0, j, a] uses q_obs=(1,0)
    # tilde_gamma[:, 0, p=0, j, a] uses q_obs=(1,0); p=1 uses q_orth=(0,1)
    task = samples[0]["task"] if "task" in samples[0] else samples[0]["meta"]["task"]
    out: dict[str, Any] = {"task": task, "L": L, "N": N}

    if task in ("extrap", "attr_corr", "cf"):
        j_q = torch.tensor([s["meta"]["query_slot_final"] for s in samples], dtype=torch.long, device=device)
        a_q = torch.tensor([s["meta"]["query_attr"] for s in samples], dtype=torch.long, device=device)
        y_q = y_hat[torch.arange(N, device=device), 0, 0, j_q, a_q]
        preds = y_q.argmax(dim=-1).cpu().numpy()
        targets = np.array([s["y0"] for s in samples], dtype=np.int64)
        out["err_count"] = int(np.sum(preds != targets))
        out["total_preds"] = N

    if task in ("attr_corr", "cf"):
        j_u = torch.tensor([s["meta"]["untouched_slot_final"] for s in samples], dtype=torch.long, device=device)
        a_u = torch.tensor([s["meta"]["untouched_attr"] for s in samples], dtype=torch.long, device=device)
        y_u = y_hat[torch.arange(N, device=device), 0, 0, j_u, a_u]
        preds_u = y_u.argmax(dim=-1).cpu().numpy()
        targets_u = np.array([s["meta"]["untouched_target"] for s in samples], dtype=np.int64)
        out["untouched_err"] = int(np.sum(preds_u != targets_u))
        out["untouched_total"] = N

    if task == "dual":
        j0 = torch.tensor([s["meta"]["query_slot_final"][0] for s in samples], dtype=torch.long, device=device)
        j1 = torch.tensor([s["meta"]["query_slot_final"][1] for s in samples], dtype=torch.long, device=device)
        a0 = torch.tensor([s["meta"]["query_attr"][0] for s in samples], dtype=torch.long, device=device)
        a1 = torch.tensor([s["meta"]["query_attr"][1] for s in samples], dtype=torch.long, device=device)
        idx_n = torch.arange(N, device=device)
        pred0 = y_hat[idx_n, 0, 0, j0, a0].argmax(dim=-1).cpu().numpy()
        pred1 = y_hat[idx_n, 0, 0, j1, a1].argmax(dim=-1).cpu().numpy()
        t0 = np.array([s["y0"] for s in samples], dtype=np.int64)
        t1 = np.array([s["y1"] for s in samples], dtype=np.int64)
        out["err_count"] = int(np.sum(pred0 != t0) + np.sum(pred1 != t1))
        out["total_preds"] = 2 * N

    if task == "extrap":
        idx_n = torch.arange(N, device=device)
        pos_scores, neg_scores = [], []
        for pair_idx in (0, 1):
            jp = torch.tensor([s["meta"]["probe_pairs"][pair_idx][2] for s in samples], dtype=torch.long, device=device)
            jn = torch.tensor([s["meta"]["probe_pairs"][pair_idx][3] for s in samples], dtype=torch.long, device=device)
            ap = torch.tensor([s["meta"]["probe_pairs"][pair_idx][4] for s in samples], dtype=torch.long, device=device)
            pos_scores.append(tilde_gamma[idx_n, 0, 0, jp, ap].cpu().numpy())
            neg_scores.append(tilde_gamma[idx_n, 0, 0, jn, ap].cpu().numpy())
        out["pos_obs"] = np.concatenate(pos_scores, axis=0)
        out["neg_obs"] = np.concatenate(neg_scores, axis=0)

        jp0 = torch.tensor([s["meta"]["probe_pairs"][0][2] for s in samples], dtype=torch.long, device=device)
        ap0 = torch.tensor([s["meta"]["probe_pairs"][0][4] for s in samples], dtype=torch.long, device=device)
        out["dir_obs"] = tilde_gamma[idx_n, 0, 0, jp0, ap0].cpu().numpy()
        out["dir_orth"] = tilde_gamma[idx_n, 0, 1, jp0, ap0].cpu().numpy()

    return out


def eval_seed(seed: int, device: torch.device) -> dict[str, Any]:
    main_strata, unseen = generate_test_dataset(seed=seed, n_strat=200)
    total_err, total_preds = 0, 0
    untouched_attr_err, untouched_attr_tot = 0, 0
    untouched_cf_err, untouched_cf_tot = 0, 0
    pos_obs_all, neg_obs_all = [], []
    dir_obs_all, dir_orth_all = [], []

    for task in TASK_NAMES:
        for L in TEST_LENGTHS:
            res = run_analytical_sequence_batch(main_strata[(task, L)], device)
            total_err += res["err_count"]
            total_preds += res["total_preds"]
            if task == "attr_corr":
                untouched_attr_err += res["untouched_err"]
                untouched_attr_tot += res["untouched_total"]
            elif task == "cf":
                untouched_cf_err += res["untouched_err"]
                untouched_cf_tot += res["untouched_total"]
            elif task == "extrap":
                pos_obs_all.append(res["pos_obs"])
                neg_obs_all.append(res["neg_obs"])
                dir_obs_all.append(res["dir_obs"])
                dir_orth_all.append(res["dir_orth"])

    unseen_err, unseen_tot = 0, 0
    for L in TEST_LENGTHS:
        res_u = run_analytical_sequence_batch(unseen[L], device)
        unseen_err += res_u["err_count"]
        unseen_tot += res_u["total_preds"]

    pos_obs = np.concatenate(pos_obs_all, axis=0)
    neg_obs = np.concatenate(neg_obs_all, axis=0)
    dir_obs = np.concatenate(dir_obs_all, axis=0)
    dir_orth = np.concatenate(dir_orth_all, axis=0)

    auroc_obs = wmw_auroc(pos_obs, neg_obs)
    auroc_dir = paired_wilcoxon(dir_obs, dir_orth)
    wrong_rate = total_err / total_preds
    attr_misedit_rate = untouched_attr_err / untouched_attr_tot
    cf_misedit_rate = untouched_cf_err / untouched_cf_tot
    unseen_err_rate = unseen_err / unseen_tot

    passed = (
        wrong_rate < 0.01
        and attr_misedit_rate < 0.01
        and cf_misedit_rate < 0.01
        and auroc_obs >= 0.98
        and auroc_dir >= 0.98
        and unseen_err_rate < 0.01
    )
    return {
        "seed": seed,
        "passed": passed,
        "wrong_rate": wrong_rate,
        "unseen_err_rate": unseen_err_rate,
        "attr_misedit_rate": attr_misedit_rate,
        "cf_misedit_rate": cf_misedit_rate,
        "auroc_obs": auroc_obs,
        "auroc_dir": auroc_dir,
        "n_pos_obs": int(pos_obs.size),
        "n_neg_obs": int(neg_obs.size),
        "n_dir_pairs": int(dir_obs.size),
    }


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    seeds_res = [eval_seed(s, device) for s in range(5)]
    all_passed = all(r["passed"] for r in seeds_res)
    report = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_sec": round(time.time() - t0, 3),
        "all_passed": all_passed,
        "seeds": seeds_res,
    }
    out_path = Path(__file__).resolve().parent / "gate2a_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Gate 2a] device={report['device']} elapsed={report['elapsed_sec']}s all_passed={all_passed}")
    for r in seeds_res:
        print(
            f"  seed={r['seed']} pass={r['passed']} err={r['wrong_rate']:.4f} unseen_err={r['unseen_err_rate']:.4f} "
            f"attr_misedit={r['attr_misedit_rate']:.4f} cf_misedit={r['cf_misedit_rate']:.4f} "
            f"auroc_obs={r['auroc_obs']:.4f} auroc_dir={r['auroc_dir']:.4f}"
        )
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
