"""Experiment 3 Supplement: 7-arm NeuroField v7.50/v7.60 ablation (adding spin_assoc),
5-seed Parity/A4, 3-seed Stage 2B / ListOps / WikiText-2 / MQAR-256,
two-level hierarchical paired Bootstrap 95% CI, and Parity L256 flip + Spin(3) drift diagnostics.

Runs on local NVIDIA RTX Spark N1X. Strictly read-only with respect to all protected directories.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from itertools import islice
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
import time
import types
from typing import Any

if sys.platform == "win32" and "fcntl" not in sys.modules:
    sys.modules["fcntl"] = types.ModuleType("fcntl")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_write_json, protected_snapshot, setup_gpu
from .exp3_v7_ablation import (
    ARMS as BASE_ARMS,
    OUT as EXP3_BASE_OUT,
    TASK_SPECS,
    AblatedSeqModel,
    AblatedV7Backbone,
    AblatedV7Layer,
    listops_bank,
)
from runs.neurofield_v1 import run_suite as v1  # noqa: E402
from runs.neurofield_v7.backbone import causal_conv_cut_mask  # noqa: E402
from runs.neurofield_v7.cel_core import safe_l2_norm  # noqa: E402
from runs.neurofield_v7.gate2_models import TokenEmbedder  # noqa: E402
from runs.neurofield_v7.gate2_tasks import (  # noqa: E402
    OP_PERM,
    TASK_NAMES as G2_TASKS,
    TEST_LENGTHS as G2_LENGTHS,
    generate_test_dataset,
    generate_train_dataset,
)
from runs.neurofield_v7.gate2b_run import pack_train_dataset  # noqa: E402
from runs.neurofield_v7.triton_cel import pytorch_rotor_frame_scan, triton_rotor_prep  # noqa: E402
from sequence_data import ListOpsData, SyntheticData, WikiData, generator  # noqa: E402

TRACK = v1.TRACK
OUT = Path(__file__).with_name("exp3_supplement_results.json")
STAGE2B_OUT = Path(__file__).with_name("exp3_stage2b_results.json")
DIAG_OUT = Path(__file__).with_name("exp3_parity_flip_diagnostics.json")


def make_adamw(params, lr: float, weight_decay: float = 0.01, betas=(0.9, 0.999)) -> torch.optim.Optimizer:
    try:
        return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay, fused=True)
    except (RuntimeError, TypeError):
        return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)

ARMS = {
    "full_v750": BASE_ARMS["full_v750"],
    "no_softstack": BASE_ARMS["no_softstack"],
    "no_cel": BASE_ARMS["no_cel"],
    "spin_assoc": dict(enable_cel=False, enable_spin=True, enable_assoc=True, enable_softstack=False),
    "no_spin": BASE_ARMS["no_spin"],
    "no_assoc": BASE_ARMS["no_assoc"],
    "only_assoc": BASE_ARMS["only_assoc"],
}
ARM_ORDER = ("full_v750", "no_softstack", "no_cel", "spin_assoc", "no_spin", "no_assoc", "only_assoc")

TRACK_SEEDS = (0, 1, 2, 3, 4)  # 5 seeds for Parity & A4
SEQ_SEEDS = (0, 1, 2)          # 3 seeds for MQAR-256, WikiText-2, ListOps, Stage 2B
PARITY_SWEEP_LENGTHS = (16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 384, 512)
PHASE_LENGTHS = (1, 2, 4, 8, 16, 32, 64, 96, 128, 160, 192, 224, 256)


# ------------------------------------------------------------------------------
# Stateful Ablated Backbone & Stage 2B Model
# ------------------------------------------------------------------------------


class StatefulAblatedV7Backbone(AblatedV7Backbone):
    """AblatedV7Backbone supporting multi-chunk recurrent state carry (required by Stage 2B)."""

    def forward(
        self,
        x: torch.Tensor,
        reset: torch.Tensor | None = None,
        state: tuple | None = None,
        return_state: bool = False,
        reference: bool = False,
    ):
        B, T, _ = x.shape
        if state is None:
            C, E, G, M, tail, S = self.initial(B, x.device)
        else:
            C, E, G, M, tail, S = state

        reset_b = torch.zeros((B, T), device=x.device, dtype=torch.bool) if reset is None else reset.bool()
        cut_mask = None if reset is None else causal_conv_cut_mask(reset_b)
        reset_f = reset_b.float()

        new_Cs, new_Es, new_Gs, new_Ms, new_tails, new_Ss = [], [], [], [], [], []
        for i, blk in enumerate(self.blocks):
            x, nC, nE, nG, nM, ntail, nS = blk(
                x,
                C[:, i] if C is not None else None,
                E[:, i] if E is not None else None,
                G[:, i] if G is not None else None,
                M[:, i] if M is not None else None,
                tail[:, i],
                S[:, i] if S is not None else None,
                reset_f,
                cut_mask,
                reference=reference,
            )
            if return_state:
                new_Cs.append(nC)
                new_Es.append(nE)
                new_Gs.append(nG)
                new_Ms.append(nM)
                new_tails.append(ntail)
                new_Ss.append(nS)

        with torch.autocast(x.device.type, enabled=False):
            x = x * torch.rsqrt(1.0 + (x / 1024.0).square())

        if not return_state:
            return x
        next_state = (
            torch.stack(new_Cs, dim=1) if self.flags["enable_cel"] else None,
            torch.stack(new_Es, dim=1) if self.flags["enable_cel"] else None,
            torch.stack(new_Gs, dim=1) if self.flags["enable_spin"] else None,
            torch.stack(new_Ms, dim=1) if self.flags["enable_assoc"] else None,
            torch.stack(new_tails, dim=1),
            torch.stack(new_Ss, dim=1) if self.flags["enable_softstack"] else None,
        )
        return x, next_state


class AblatedStage2Model(nn.Module):
    def __init__(self, inner: int, flags: dict[str, bool], d_model: int = 128, layers: int = 2, assoc_heads: int = 8, num_classes: int = 16) -> None:
        super().__init__()
        self.embedder = TokenEmbedder(d_model=d_model)
        self.core = StatefulAblatedV7Backbone(d_model, inner, layers, assoc_heads, **flags)
        self.norm = nn.RMSNorm(d_model, eps=1e-6)
        self.cls0 = nn.Linear(d_model, num_classes)
        self.cls1 = nn.Linear(d_model, num_classes)

    def forward(self, tokens: torch.Tensor, reset: torch.Tensor | None = None, state=None, reference: bool = False):
        h = self.embedder(tokens)
        out, next_state = self.core(h, reset=reset, state=state, return_state=True, reference=reference)
        with torch.autocast(out.device.type, enabled=False):
            normed = self.norm(out.float())
        return self.cls0(normed.to(self.cls0.weight.dtype)), self.cls1(normed.to(self.cls1.weight.dtype)), next_state


def choose_inner_task(task: str, arm_name: str) -> dict[str, Any]:
    spec = TASK_SPECS[task]
    flags = ARMS[arm_name]
    with torch.device("meta"):
        p1 = sum(p.numel() for p in AblatedSeqModel(task, 1, flags).parameters())
        p2 = sum(p.numel() for p in AblatedSeqModel(task, 2, flags).parameters())
        stride = p2 - p1
        inner = max(1, 1 + round((spec["budget"] - p1) / stride))
        cnt = sum(p.numel() for p in AblatedSeqModel(task, inner, flags).parameters())
    frac = (cnt - spec["budget"]) / spec["budget"]
    assert abs(frac) <= 0.01, f"{task}/{arm_name}: {cnt} vs {spec['budget']}"
    return {"arm": arm_name, "task": task, "inner": inner, "parameters": cnt, "budget": spec["budget"], "delta_frac": frac}


def plan_stage2b_geometries() -> dict[str, dict[str, Any]]:
    with torch.device("meta"):
        budget = sum(p.numel() for p in AblatedStage2Model(256, ARMS["full_v750"]).parameters())
        geoms = {}
        for arm in ARM_ORDER:
            flags = ARMS[arm]
            p1 = sum(p.numel() for p in AblatedStage2Model(1, flags).parameters())
            p2 = sum(p.numel() for p in AblatedStage2Model(2, flags).parameters())
            stride = p2 - p1
            inner = max(1, 1 + round((budget - p1) / stride))
            cnt = sum(p.numel() for p in AblatedStage2Model(inner, flags).parameters())
            frac = (cnt - budget) / budget
            assert abs(frac) <= 0.01, f"Stage2B/{arm}: {cnt} vs {budget}"
            geoms[arm] = {"arm": arm, "task": "Stage2B", "inner": inner, "parameters": cnt, "budget": budget, "delta_frac": frac}
    return geoms


def verify_supplement_modules() -> dict[str, Any]:
    torch.manual_seed(2026)
    res: dict[str, Any] = {}

    # 1. spin_assoc forward & backward parity vs PyTorch reference
    m = AblatedSeqModel("MQAR-256", 64, ARMS["spin_assoc"]).cuda()
    x = torch.randint(0, 128, (2, 16), device="cuda")
    y_ref = m(x, reference=True)
    y_tri = m(x, reference=False)
    err = (y_tri - y_ref).abs().max().item()
    assert err < 1e-5 and torch.isfinite(y_tri).all(), f"spin_assoc fwd err={err}"
    (y_tri.square().mean()).backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"spin_assoc bad grad {n}"
    res["spin_assoc_seq_fwd_max_abs"] = err

    # 2. Stateful multi-chunk parity (T=15 -> state -> T=1) across ALL 7 arms for Stage 2B
    toks = torch.zeros((2, 16, 7), dtype=torch.long, device="cuda")
    toks[..., 0] = 1
    toks[..., 1] = torch.randint(0, 16, (2, 16), device="cuda")
    toks[..., 2] = torch.randint(0, 4, (2, 16), device="cuda")
    toks[..., 3] = torch.randint(0, 16, (2, 16), device="cuda")
    rst = torch.zeros((2, 16), dtype=torch.float32, device="cuda")
    rst[:, 0] = 1.0
    stateful_errs = {}
    for arm in ARM_ORDER:
        torch.manual_seed(2026)
        s2m = AblatedStage2Model(128, ARMS[arm]).cuda().eval()
        with torch.no_grad():
            f0, f1, _ = s2m(toks, reset=rst, reference=True)
            _, _, st_prev = s2m(toks[:, :-1], reset=rst[:, :-1], reference=False)
            c0, c1, _ = s2m(toks[:, -1:], reset=rst[:, -1:], state=st_prev, reference=False)
            e0 = (c0[:, 0] - f0[:, -1]).abs().max().item()
            e1 = (c1[:, 0] - f1[:, -1]).abs().max().item()
            e = max(e0, e1)
            assert e < 1e-4 and torch.isfinite(c0).all() and torch.isfinite(c1).all(), f"Stage2B {arm} stateful err={e}"
            stateful_errs[arm] = e
    res["stage2b_stateful_split_max_abs"] = stateful_errs
    return res


# ------------------------------------------------------------------------------
# Parity L256 Systematic-Flip & Spin(3) Rotation-Angle / Phase Drift Diagnostics
# ------------------------------------------------------------------------------


def _extract_dq_all_layers(model: AblatedSeqModel, x_tok: torch.Tensor) -> list[torch.Tensor]:
    """Run forward and capture step quaternions dq[l] shape [B, T, H_frame, 4] for each layer when spin is enabled."""
    bb = model.backbone
    B, T = x_tok.shape
    h = model.input(x_tok)
    C, E, G, M, tail, S = bb.initial(B, h.device)
    reset_b = torch.zeros((B, T), device=h.device, dtype=torch.bool)
    cut_mask = causal_conv_cut_mask(reset_b)
    reset_f = reset_b.float()
    dqs: list[torch.Tensor] = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i, blk in enumerate(bb.blocks):
            xf = h.to(torch.bfloat16 if (blk.width >= 64) else torch.float32)
            local, norm_x, _ = blk.causal_conv(xf, tail[:, i], cut_mask, use_triton=False)
            if blk.enable_spin:
                with torch.autocast("cuda", enabled=False):
                    nx_f = norm_x.float()
                    dq_raw = blk.frame_in(nx_f).unflatten(-1, (blk.frame_heads, 4))
                    inc = safe_l2_norm(dq_raw + blk.frame_bias)
                    n_pol = min(2, blk.frame_heads)
                    pol = inc[:, :, :n_pol]
                    sc, ax = pol.split((1, 3), dim=-1)
                    ax_sq = ax.square().sum(dim=-1, keepdim=True)
                    pol = torch.cat((sc.pow(5), ax * (ax_sq * ax_sq)), dim=-1)
                    dq = pol if n_pol == blk.frame_heads else torch.cat((pol, inc[:, :, n_pol:]), dim=-2)
                    dqs.append(dq.float())
            h, _, _, _, _, _, _ = blk(
                h,
                C[:, i] if C is not None else None,
                E[:, i] if E is not None else None,
                G[:, i] if G is not None else None,
                M[:, i] if M is not None else None,
                tail[:, i],
                S[:, i] if S is not None else None,
                reset_f,
                cut_mask,
                reference=True,
            )
    return dqs


def _quat_angles_and_axes(dq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return SO(3) angle theta in [0, 2*pi] (from 2*arccos(w)) and unit axes [..., 3]."""
    w = dq[..., 0].clamp(-1.0, 1.0)
    v = dq[..., 1:]
    v_norm = torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(1e-12)
    axes = v / v_norm
    theta = 2.0 * torch.arccos(w)
    return theta, axes


@torch.inference_mode()
def diagnose_parity_model(model: AblatedSeqModel, table: torch.Tensor, arm: str, seed: int, acc_l256: float) -> dict[str, Any]:
    """Measure accuracy/flip curve across lengths and Spin(3) angle/sign drift."""
    model.eval()
    length_sweep = []
    for L in PARITY_SWEEP_LENGTHS:
        hx, hy = TRACK.heldout(table, L, 47_000_013 + L)
        logits_list = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for bx in hx.split(128):
                logits_list.append(model(bx, (slice(None), -1)).float())
        logits = torch.cat(logits_list, dim=0)
        preds = logits.argmax(-1)
        correct = (preds == hy)
        acc = float(correct.float().mean().item())
        sign_y = (2.0 * hy.float() - 1.0)
        signed_margin = float((sign_y * (logits[:, 1] - logits[:, 0])).mean().item())
        tn = int(((preds == 0) & (hy == 0)).sum().item())
        fp = int(((preds == 1) & (hy == 0)).sum().item())
        fn = int(((preds == 0) & (hy == 1)).sum().item())
        tp = int(((preds == 1) & (hy == 1)).sum().item())
        length_sweep.append({
            "L": L,
            "acc": acc,
            "flip_rate": 1.0 - acc,
            "pred_pos_rate": float((preds == 1).float().mean().item()),
            "true_pos_rate": float((hy == 1).float().mean().item()),
            "mean_signed_margin": signed_margin,
            "confusion": [[tn, fp], [fn, tp]],
        })

    spin_probe: dict[str, Any] = {}
    if model.backbone.flags["enable_spin"]:
        x0 = torch.zeros((1, 256), dtype=torch.long, device="cuda")
        x1 = torch.ones((1, 256), dtype=torch.long, device="cuda")
        dqs0 = _extract_dq_all_layers(model, x0)
        dqs1 = _extract_dq_all_layers(model, x1)
        layer_rows = []
        for l_idx, (dq0, dq1) in enumerate(zip(dqs0, dqs1)):
            # Skip first 4 steps so conv4 transient settles, average t=4..255
            th0, ax0 = _quat_angles_and_axes(dq0[:, 4:])  # [1, 252, H]
            th1, ax1 = _quat_angles_and_axes(dq1[:, 4:])
            geo0 = torch.minimum(th0, 2.0 * math.pi - th0)
            geo1_err = (th1 - math.pi).abs()
            axis_cos = (ax0 * ax1).sum(dim=-1).abs()

            # Cumulative rotor scan on full all-ones (1, 256, H, 4) -> track geodesic distance from Identity at even t
            G0 = torch.zeros((1, dq1.shape[2], 4), device="cuda", dtype=torch.float32)
            G0[..., 0] = 1.0
            rst = torch.zeros((1, 256), device="cuda", dtype=torch.float32)
            G_seq, _ = pytorch_rotor_frame_scan(dq1, G0, rst)  # [1, 256, H, 4]
            # Even step k -> expected SO(3) is Identity (2*arccos(|w|) == 0); sign flip in SU(2) vs SO(3) flip
            even_phase_drift = {}
            for t in (2, 4, 8, 16, 32, 64, 96, 128, 160, 192, 224, 256):
                w_t = G_seq[0, t - 1, :, 0].clamp(-1.0, 1.0)
                ang_so3 = 2.0 * torch.arccos(w_t.abs())
                ang_su2 = 2.0 * torch.arccos(w_t)
                even_phase_drift[str(t)] = {
                    "so3_err_rad": ang_so3.cpu().tolist(),
                    "su2_angle_rad": ang_su2.cpu().tolist(),
                    "max_so3_err_rad": float(ang_so3.max().item()),
                }

            layer_rows.append({
                "layer": l_idx,
                "theta_on_0_mean_rad": th0.mean(dim=(0, 1)).cpu().tolist(),
                "geo_err_on_0_rad": geo0.mean(dim=(0, 1)).cpu().tolist(),
                "theta_on_1_mean_rad": th1.mean(dim=(0, 1)).cpu().tolist(),
                "err_from_pi_on_1_rad": geo1_err.mean(dim=(0, 1)).cpu().tolist(),
                "axis_abs_cos_0_vs_1": axis_cos.mean(dim=(0, 1)).cpu().tolist(),
                "all_ones_even_t_drift": even_phase_drift,
            })
        spin_probe["layers"] = layer_rows

    return {
        "arm": arm,
        "seed": seed,
        "l256_acc": acc_l256,
        "classification": "systematic_flip" if acc_l256 < 0.20 else ("partial_collapse" if acc_l256 < 0.80 else "passing_reference"),
        "length_sweep": length_sweep,
        "spin_probe": spin_probe,
    }


# ------------------------------------------------------------------------------
# Task Trainers
# ------------------------------------------------------------------------------


def eval_tracking_per_sample(model: nn.Module, table: torch.Tensor, length: int) -> tuple[float, list[int]]:
    hx, hy = TRACK.heldout(table, length, 47_000_013 + length)
    preds = []
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for bx in hx.split(128):
            preds.append(model(bx, (slice(None), -1)).argmax(-1))
    correct = (torch.cat(preds) == hy).to(torch.int32).cpu().tolist()
    return sum(correct) / len(correct), correct


def run_tracking_task(task: str, arm: str, seed: int, geom: dict[str, Any], diag_collector: list[dict[str, Any]] | None = None, ref_recorded: set[str] | None = None) -> dict[str, Any]:
    spec = TASK_SPECS[task]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    model = AblatedSeqModel(task, geom["inner"], ARMS[arm]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.01, fused=True)
    table = TRACK.multiplication(task, "cuda")
    rng = torch.Generator(device="cuda").manual_seed(seed + 1_500_017)
    val = TRACK.heldout(table, 32, 42_000_017, count=2048)
    positions = torch.arange(32, device="cuda")
    best_val, best_state = -1.0, None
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
            model.eval()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                acc = TRACK.accuracy(model, *val)
            if acc >= best_val:
                best_val = acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    target_len = 256 if task == "Parity" else 128
    acc, vec = eval_tracking_per_sample(model, table, target_len)

    if task == "Parity" and diag_collector is not None:
        need_flip = acc < 0.80
        need_ref = (acc > 0.99) and (ref_recorded is not None) and (arm in ("no_softstack", "spin_assoc", "full_v750")) and (arm not in ref_recorded)
        if need_flip or need_ref:
            diag = diagnose_parity_model(model, table, arm, seed, acc)
            diag_collector.append(diag)
            if need_ref and ref_recorded is not None:
                ref_recorded.add(arm)

    elapsed = time.monotonic() - t0
    del model, opt, best_state
    torch.cuda.empty_cache()
    return {"task": task, "arm": arm, "seed": seed, "metric": acc, "per_item": vec, "elapsed_seconds": elapsed}


def run_mqar_task(arm: str, seed: int, geom: dict[str, Any], data: SyntheticData) -> dict[str, Any]:
    spec = TASK_SPECS["MQAR-256"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    model = AblatedSeqModel("MQAR-256", geom["inner"], ARMS[arm]).cuda()
    weights = [p for p in model.parameters() if p.ndim > 1]
    biases = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": weights}, {"params": biases, "weight_decay": 0.0}], lr=spec["lr"], weight_decay=0.01, fused=True)
    epochs, batch, steps, warmup = 20, 64, 250, 1
    best_val, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        factor = (ep + 1) / warmup if ep < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, epochs - warmup - 1)))
        for g in opt.param_groups:
            g["lr"] = spec["lr"] * factor
        rng = generator(8_000_000 * seed + ep)
        for x, y, select in data.batches("train", batch, rng, steps=steps):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, select).float()
                loss = F.cross_entropy(logits.flatten(0, -2), y.flatten(), ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        vg = generator(32231)
        hits, tot = 0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x, y, select in data.batches("valid", batch, vg, length=256):
                pred = model(x, select).argmax(-1)
                hits += int((pred == y).sum().item())
                tot += y.numel()
        vacc = hits / tot
        if vacc >= best_val:
            best_val = vacc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    model.eval()
    tg = generator(43981)
    per_seq = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, y, select in data.batches("test", batch, tg, length=512):
            pred = model(x, select).argmax(-1)
            per_seq.extend((pred == y).float().mean(dim=-1).cpu().tolist())
    elapsed = time.monotonic() - t0
    del model, opt, best_state
    torch.cuda.empty_cache()
    return {"task": "MQAR-256", "arm": arm, "seed": seed, "metric": mean(per_seq), "per_item": per_seq, "elapsed_seconds": elapsed}


def run_wiki_task(arm: str, seed: int, geom: dict[str, Any], data: WikiData) -> dict[str, Any]:
    spec = TASK_SPECS["WikiText-2"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    model = AblatedSeqModel("WikiText-2", geom["inner"], ARMS[arm]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.01, fused=True)
    epochs, batch, steps, warmup = 12, 64, 250, 1
    best_val, best_state = float("inf"), None

    def eval_split(split: str):
        model.eval()
        g = generator(32231 if split == "valid" else 43981)
        win_nll, win_cnt = [], []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x, y, _ in data.batches(split, batch, g):
                logits = model(x).float()
                loss_tok = F.cross_entropy(logits.flatten(0, -2), y.flatten(), reduction="none", ignore_index=-100).view_as(y)
                valid_mask = y != -100
                win_nll.extend(loss_tok.sum(dim=1).cpu().tolist())
                win_cnt.extend(valid_mask.sum(dim=1).cpu().tolist())
        bpb = sum(win_nll) / max(1, sum(win_cnt)) / math.log(2.0)
        return bpb, win_nll, win_cnt

    for ep in range(epochs):
        model.train()
        factor = (ep + 1) / warmup if ep < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, epochs - warmup - 1)))
        for g in opt.param_groups:
            g["lr"] = spec["lr"] * factor
        rng = generator(8_000_000 * seed + ep)
        for x, y, _ in islice(data.batches("train", batch, rng, steps=steps), steps):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).float()
                loss = F.cross_entropy(logits.flatten(0, -2), y.flatten(), ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        vbpb, _, _ = eval_split("valid")
        if vbpb < best_val:
            best_val = vbpb
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    tbpb, win_nll, win_cnt = eval_split("test")
    elapsed = time.monotonic() - t0
    del model, opt, best_state
    torch.cuda.empty_cache()
    return {"task": "WikiText-2", "arm": arm, "seed": seed, "metric": tbpb, "win_nll": win_nll, "win_cnt": win_cnt, "elapsed_seconds": elapsed}


def run_listops_task(arm: str, seed: int, geom: dict[str, Any], data: ListOpsData, steps_per_seed: int) -> dict[str, Any]:
    spec = TASK_SPECS["ListOps"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    model = AblatedSeqModel("ListOps", geom["inner"], ARMS[arm]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.01, fused=True)
    batches = []
    ep = 0
    while len(batches) < steps_per_seed:
        batches.extend(listops_bank(data, "train", 8_000_000 * seed + ep))
        ep += 1
    batches = batches[:steps_per_seed]
    val_batches = listops_bank(data, "valid", 32231)
    test_batches = listops_bank(data, "test", 43981)

    warmup = min(150, max(1, steps_per_seed // 10))
    eval_every = 500 if steps_per_seed >= 1500 else max(250, steps_per_seed // 3)
    best_val, best_state = -1.0, None
    for step, (x, y, select) in enumerate(batches, 1):
        model.train()
        factor = step / warmup if step <= warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps_per_seed - warmup)))
        for g in opt.param_groups:
            g["lr"] = spec["lr"] * factor
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, select).float()
            loss = F.cross_entropy(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % eval_every == 0 or step == steps_per_seed:
            model.eval()
            hits, cnt = 0, 0
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for vx, vy, vsel in val_batches:
                    hits += int((model(vx, vsel).argmax(-1) == vy).sum().item())
                    cnt += vy.numel()
            vacc = hits / cnt
            if vacc >= best_val:
                best_val = vacc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    model.eval()
    per_item = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for tx, ty, tsel in test_batches:
            per_item.extend((model(tx, tsel).argmax(-1) == ty).to(torch.int32).cpu().tolist())
    elapsed = time.monotonic() - t0
    del model, opt, best_state
    torch.cuda.empty_cache()
    return {"task": "ListOps", "arm": arm, "seed": seed, "metric": mean(per_item), "per_item": per_item, "steps": steps_per_seed, "elapsed_seconds": elapsed}


@torch.inference_mode()
def eval_stage2b_per_item(model: AblatedStage2Model) -> dict[str, Any]:
    model.eval()
    dev = torch.device("cuda")
    main_strata, unseen = generate_test_dataset(seed=20260, n_strat=200)
    per_item_overall: list[float] = []
    moved_hits: list[float] = []
    cf_misedits: list[float] = []
    cf_both: list[float] = []
    for task in G2_TASKS:
        for L in G2_LENGTHS:
            samples = main_strata[(task, L)]
            N = len(samples)
            toks = torch.from_numpy(np.stack([s["tokens"] for s in samples], axis=0)).to(dev)
            rst = torch.zeros((N, L - 1), dtype=torch.float32, device=dev)
            rst[:, 0] = 1.0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, _, states_prev = model(toks[:, :-1], reset=rst)
                rst_1 = torch.zeros((N, 1), dtype=torch.float32, device=dev)
                l0, l1, _ = model(toks[:, -1:], reset=rst_1, state=states_prev)
            p0 = l0[:, 0].argmax(-1).cpu().numpy()
            p1 = l1[:, 0].argmax(-1).cpu().numpy()
            y0 = np.array([s["y0"] for s in samples], dtype=np.int64)
            y1 = np.array([s["y1"] for s in samples], dtype=np.int64)
            if task == "dual":
                sc = ((p0 == y0) & (p1 == y1)).astype(np.float64)
            elif task in ("attr_corr", "cf"):
                u_toks = torch.from_numpy(np.stack([s["meta"]["untouched_token"] for s in samples], axis=0)).unsqueeze(1).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lu, _, _ = model(u_toks, reset=rst_1, state=states_prev)
                pu = lu[:, 0].argmax(-1).cpu().numpy()
                yu = np.array([s["meta"]["untouched_target"] for s in samples], dtype=np.int64)
                ed = (p0 == y0).astype(np.float64)
                un = (pu == yu).astype(np.float64)
                sc = 0.5 * ed + 0.5 * un
                if task == "cf":
                    cf_misedits.extend((1.0 - un).tolist())
                    cf_both.extend((ed * un).tolist())
            else:
                sc = (p0 == y0).astype(np.float64)
                mm = np.array([bool(s["meta"]["moved"]) for s in samples], dtype=bool)
                if mm.any():
                    moved_hits.extend(sc[mm].tolist())
            per_item_overall.extend(sc.tolist())

    unseen_hits: list[float] = []
    for L in G2_LENGTHS:
        us = unseen[L]
        toks = torch.from_numpy(np.stack([s["tokens"] for s in us], axis=0)).to(dev)
        rst = torch.zeros((len(us), L), dtype=torch.float32, device=dev)
        rst[:, 0] = 1.0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l0, _, _ = model(toks, reset=rst)
        pred = l0[:, -1].argmax(-1).cpu().numpy()
        y0 = np.array([s["y0"] for s in us], dtype=np.int64)
        unseen_hits.extend((pred == y0).astype(np.float64).tolist())

    return {
        "overall_acc": float(np.mean(per_item_overall)),
        "extrap_moved_acc": float(np.mean(moved_hits)),
        "unseen_extrap_acc": float(np.mean(unseen_hits)),
        "cf_both_acc": float(np.mean(cf_both)),
        "cf_misedit_rate": float(np.mean(cf_misedits)),
        "per_item": per_item_overall,
        "unseen_per_item": unseen_hits,
    }


def measure_stage2b_step_ms(geom: dict[str, Any]) -> float:
    dev = torch.device("cuda")
    model = AblatedStage2Model(geom["inner"], ARMS["full_v750"]).to(dev)
    data1 = pack_train_dataset(generate_train_dataset(seed=0, stage=1, n_per_task=256), device=dev, max_len=16)
    opt = make_adamw(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
    times = []
    for i in range(13):
        idx = torch.arange(128, device=dev) % data1["tokens"].shape[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l0, l1, _ = model(data1["tokens"][idx], reset=data1["reset_mask"][idx])
            lvec = torch.where(
                data1["is_dual"][idx],
                F.cross_entropy(l0[:, -1], data1["y0"][idx], reduction="none") + F.cross_entropy(l1[:, -1], data1["y1"][idx], reduction="none"),
                F.cross_entropy(l0[:, -1], data1["y0"][idx], reduction="none"),
            )
            loss = lvec.mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        if i >= 3:
            times.append((time.perf_counter() - t0) * 1000.0)
    del model, opt
    torch.cuda.empty_cache()
    return sum(times) / len(times)


def run_stage2b_task(arm: str, seed: int, geom: dict[str, Any], steps: int = 10_000, batch_size: int = 128) -> dict[str, Any]:
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    model = AblatedStage2Model(geom["inner"], ARMS[arm]).to(dev)
    data1 = pack_train_dataset(generate_train_dataset(seed=seed, stage=1, n_per_task=2000), device=dev, max_len=16)
    data2 = pack_train_dataset(generate_train_dataset(seed=seed, stage=2, n_per_task=25000), device=dev, max_len=16)
    stage1_end = int(0.2 * steps)
    opt = make_adamw(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
    shuf = torch.Generator(device="cpu").manual_seed(5000 + seed)
    o1 = torch.randperm(data1["tokens"].shape[0], generator=shuf).to(dev)
    o2 = torch.randperm(data2["tokens"].shape[0], generator=shuf).to(dev)
    p1 = p2 = 0
    for step in range(steps):
        lr = 1e-3 * (step + 1) / 500.0 if step < 500 else 1e-4 + 9e-4 * 0.5 * (1.0 + math.cos(math.pi * (step - 500) / max(1, steps - 500)))
        for g in opt.param_groups:
            g["lr"] = lr
        if step < stage1_end:
            if p1 + batch_size > o1.numel():
                o1 = torch.randperm(data1["tokens"].shape[0], generator=shuf).to(dev)
                p1 = 0
            idx = o1[p1 : p1 + batch_size]
            p1 += batch_size
            src = data1
        else:
            if p2 + batch_size > o2.numel():
                o2 = torch.randperm(data2["tokens"].shape[0], generator=shuf).to(dev)
                p2 = 0
            idx = o2[p2 : p2 + batch_size]
            p2 += batch_size
            src = data2
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l0, l1, _ = model(src["tokens"][idx], reset=src["reset_mask"][idx])
            lvec = torch.where(
                src["is_dual"][idx],
                F.cross_entropy(l0[:, -1], src["y0"][idx], reduction="none") + F.cross_entropy(l1[:, -1], src["y1"][idx], reduction="none"),
                F.cross_entropy(l0[:, -1], src["y0"][idx], reduction="none"),
            )
            loss = lvec.mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    ev = eval_stage2b_per_item(model)
    elapsed = time.monotonic() - t0
    del model, opt
    torch.cuda.empty_cache()
    return {
        "task": "Stage2B",
        "arm": arm,
        "seed": seed,
        "metric": ev["overall_acc"],
        **ev,
        "elapsed_seconds": elapsed,
    }


# ------------------------------------------------------------------------------
# Two-Level Hierarchical Paired Bootstrap (Seed -> Item/Window)
# ------------------------------------------------------------------------------


def hierarchical_paired_bootstrap_ci(items_a: list[np.ndarray], items_b: list[np.ndarray], n_boot: int = 10000, seed: int = 2026) -> dict[str, Any]:
    """Two-level hierarchical paired bootstrap: resample S seeds with replacement, then N paired items inside each seed."""
    S = len(items_a)
    N = len(items_a[0])
    A = np.stack(items_a, axis=0).astype(np.float64)
    B = np.stack(items_b, axis=0).astype(np.float64)
    D = A - B  # (S, N)
    obs = float(D.mean())
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    chunk = 250
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        s_idx = rng.integers(0, S, size=(m, S, 1), dtype=np.int32)
        n_idx = rng.integers(0, N, size=(m, S, N), dtype=np.int32)
        boots[start : start + m] = D[s_idx, n_idx].mean(axis=(1, 2))
    # Also report flat pooled item bootstrap for methodological contrast
    flat_d = D.reshape(-1)
    idx_f = rng.integers(0, flat_d.size, size=(n_boot, flat_d.size), dtype=np.int32)
    flat_boots = flat_d[idx_f].mean(axis=1)
    per_seed_diff = D.mean(axis=1).tolist()
    return {
        "diff_mean": obs,
        "ci95_low": float(np.percentile(boots, 2.5)),
        "ci95_high": float(np.percentile(boots, 97.5)),
        "flat_pooled_ci95_low": float(np.percentile(flat_boots, 2.5)),
        "flat_pooled_ci95_high": float(np.percentile(flat_boots, 97.5)),
        "n_seeds": S,
        "n_items_per_seed": N,
        "per_seed_diff": per_seed_diff,
        "seed_mean_diff": float(mean(per_seed_diff)),
        "seed_std_diff": float(stdev(per_seed_diff)) if S > 1 else 0.0,
        "method": "two_level_seed_then_item_paired",
    }


def hierarchical_paired_bootstrap_bpb_ci(
    nll_a: list[np.ndarray], cnt_a: list[np.ndarray], nll_b: list[np.ndarray], cnt_b: list[np.ndarray],
    n_boot: int = 10000, seed: int = 2026,
) -> dict[str, Any]:
    S = len(nll_a)
    W = len(nll_a[0])
    A = np.stack(nll_a, axis=0)
    B = np.stack(nll_b, axis=0)
    C = np.stack(cnt_a, axis=0)
    obs = float((A.sum() - B.sum()) / C.sum() / math.log(2.0))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    chunk = 250
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        s_idx = rng.integers(0, S, size=(m, S, 1), dtype=np.int32)
        w_idx = rng.integers(0, W, size=(m, S, W), dtype=np.int32)
        boots[start : start + m] = (A[s_idx, w_idx].sum(axis=(1, 2)) - B[s_idx, w_idx].sum(axis=(1, 2))) / C[s_idx, w_idx].sum(axis=(1, 2)) / math.log(2.0)
    fa = A.reshape(-1)
    fb = B.reshape(-1)
    fc = C.reshape(-1)
    flat_boots = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = rng.integers(0, fa.size, size=(m, fa.size), dtype=np.int32)
        flat_boots[start : start + m] = (fa[idx].sum(axis=1) - fb[idx].sum(axis=1)) / fc[idx].sum(axis=1) / math.log(2.0)
    per_seed_diff = [float((A[s].sum() - B[s].sum()) / C[s].sum() / math.log(2.0)) for s in range(S)]
    return {
        "diff_mean": obs,
        "ci95_low": float(np.percentile(boots, 2.5)),
        "ci95_high": float(np.percentile(boots, 97.5)),
        "flat_pooled_ci95_low": float(np.percentile(flat_boots, 2.5)),
        "flat_pooled_ci95_high": float(np.percentile(flat_boots, 97.5)),
        "n_seeds": S,
        "n_items_per_seed": W,
        "per_seed_diff": per_seed_diff,
        "seed_mean_diff": float(mean(per_seed_diff)),
        "seed_std_diff": float(stdev(per_seed_diff)) if S > 1 else 0.0,
        "method": "two_level_seed_then_window_paired",
    }


def mqar_hierarchical_conservative_ci(seeds_a: list[float], seeds_b: list[float], n_items_per_seed: int, n_boot: int = 10000, seed: int = 2026) -> dict[str, Any]:
    """Outer seed-level paired resample + conservative independent binomial variance draw when per_item arrays came from base summary."""
    S = len(seeds_a)
    pa = np.array(seeds_a, dtype=np.float64)
    pb = np.array(seeds_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    s_idx = rng.integers(0, S, size=(n_boot, S))
    a_s = pa[s_idx]
    b_s = pb[s_idx]
    se_a = np.sqrt(np.clip(a_s * (1.0 - a_s), 0.0, 0.25) / n_items_per_seed)
    se_b = np.sqrt(np.clip(b_s * (1.0 - b_s), 0.0, 0.25) / n_items_per_seed)
    a_draw = a_s + rng.normal(0.0, 1.0, size=(n_boot, S)) * se_a
    b_draw = b_s + rng.normal(0.0, 1.0, size=(n_boot, S)) * se_b
    boots = (a_draw - b_draw).mean(axis=1)
    per_seed_diff = (pa - pb).tolist()
    return {
        "diff_mean": float(np.mean(per_seed_diff)),
        "ci95_low": float(np.percentile(boots, 2.5)),
        "ci95_high": float(np.percentile(boots, 97.5)),
        "n_seeds": S,
        "n_items_per_seed": n_items_per_seed,
        "per_seed_diff": per_seed_diff,
        "seed_mean_diff": float(mean(per_seed_diff)),
        "seed_std_diff": float(stdev(per_seed_diff)) if S > 1 else 0.0,
        "method": "hier_bootstrap_conservative_inner",
    }


def record_task_summary(
    report: dict[str, Any],
    task: str,
    seeds: tuple[int, ...],
    raw_store: dict[tuple[str, str, int], dict[str, Any]],
    out_path: Path,
    base_exp3: dict[str, Any] | None = None,
    mq_n_items: int | None = None,
) -> None:
    report["summary"][task] = {}
    for arm in ARM_ORDER:
        if task == "MQAR-256" and arm != "spin_assoc":
            assert base_exp3 is not None
            report["summary"][task][arm] = base_exp3["summary"]["MQAR-256"][arm]
        else:
            vals = [raw_store[(task, arm, s)]["metric"] for s in seeds]
            report["summary"][task][arm] = {
                "per_seed": vals,
                "mean": mean(vals),
                "std": stdev(vals),
                "mean_elapsed_seconds": mean(raw_store[(task, arm, s)]["elapsed_seconds"] for s in seeds),
            }
    if task == "Stage2B":
        for arm in ARM_ORDER:
            report["stage2b_submetrics"][arm] = {
                k: {
                    "per_seed": [raw_store[("Stage2B", arm, s)][k] for s in seeds],
                    "mean": mean(raw_store[("Stage2B", arm, s)][k] for s in seeds),
                    "std": stdev(raw_store[("Stage2B", arm, s)][k] for s in seeds),
                }
                for k in ("overall_acc", "extrap_moved_acc", "unseen_extrap_acc", "cf_both_acc", "cf_misedit_rate")
            }

    for ref_name, out_dict in (
        ("full_v750", report["hier_bootstrap_vs_full"]),
        ("spin_assoc", report["hier_bootstrap_vs_spin_assoc"]),
        ("no_softstack", report["hier_bootstrap_vs_no_softstack"]),
    ):
        out_dict[task] = {}
        for arm in ARM_ORDER:
            if arm == ref_name:
                continue
            if task == "WikiText-2":
                boot = hierarchical_paired_bootstrap_bpb_ci(
                    [np.array(raw_store[(task, arm, s)]["win_nll"]) for s in seeds],
                    [np.array(raw_store[(task, arm, s)]["win_cnt"]) for s in seeds],
                    [np.array(raw_store[(task, ref_name, s)]["win_nll"]) for s in seeds],
                    [np.array(raw_store[(task, ref_name, s)]["win_cnt"]) for s in seeds],
                )
            elif task == "MQAR-256":
                assert mq_n_items is not None
                sa = report["summary"][task][arm]["per_seed"]
                sb = report["summary"][task][ref_name]["per_seed"]
                boot = mqar_hierarchical_conservative_ci(sa, sb, mq_n_items)
            else:
                boot = hierarchical_paired_bootstrap_ci(
                    [np.array(raw_store[(task, arm, s)]["per_item"], dtype=np.float64) for s in seeds],
                    [np.array(raw_store[(task, ref_name, s)]["per_item"], dtype=np.float64) for s in seeds],
                )
            out_dict[task][arm] = boot
    atomic_write_json(out_path, report)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard-only", action="store_true")
    parser.add_argument("--skip-stage2b", action="store_true")
    parser.add_argument("--only-stage2b", action="store_true")
    parser.add_argument("--gpu-filter", type=str, default="N1X")
    parser.add_argument("--listops-steps", type=int, default=750)
    parser.add_argument("--stage2b-steps", type=int, default=10_000)
    args = parser.parse_args()
    assert not (args.skip_stage2b and args.only_stage2b)

    out_path = STAGE2B_OUT if args.only_stage2b else OUT
    started = time.monotonic()
    runtime = setup_gpu(args.gpu_filter if args.gpu_filter.lower() != "none" else None)
    before_count, before_hash = protected_snapshot()

    report: dict[str, Any] = {
        "experiment": "exp3_stage2b_7arm" if args.only_stage2b else "exp3_supplement_7arm",
        "status": "running",
        "runtime": runtime,
        "protected_before": {"count": before_count, "sha256": before_hash},
        "geometries": {},
        "stage2b_guard": {},
        "summary": {},
        "stage2b_submetrics": {},
        "hier_bootstrap_vs_full": {},
        "hier_bootstrap_vs_spin_assoc": {},
        "hier_bootstrap_vs_no_softstack": {},
    }
    diag_report: dict[str, Any] = {
        "experiment": "exp3_parity_flip_diagnostics",
        "status": "running",
        "runtime": runtime,
        "diagnostics": [],
    }

    try:
        report["supplement_verification"] = verify_supplement_modules()
        print(f"[Exp3-Supp] Verification PASS: {report['supplement_verification']}", flush=True)

        active_tasks = ("Stage2B",) if args.only_stage2b else tuple(TASK_SPECS)
        if not args.only_stage2b:
            for task in TASK_SPECS:
                report["geometries"][task] = {arm: choose_inner_task(task, arm) for arm in ARM_ORDER}
        if not args.skip_stage2b:
            report["geometries"]["Stage2B"] = plan_stage2b_geometries()
        for task in report["geometries"]:
            print(f"[Exp3-Supp] Geometry {task}: " + ", ".join(f"{a}={report['geometries'][task][a]['parameters']}(I={report['geometries'][task][a]['inner']})" for a in ARM_ORDER), flush=True)

        if not args.skip_stage2b:
            s2b_ms = measure_stage2b_step_ms(report["geometries"]["Stage2B"]["full_v750"])
            s2b_est_run = s2b_ms * args.stage2b_steps / 1000.0 / 60.0
            report["stage2b_guard"] = {
                "ms_per_step": s2b_ms,
                "steps_per_seed": args.stage2b_steps,
                "est_min_per_run": s2b_est_run,
                "est_total_min_21_runs": s2b_est_run * len(ARM_ORDER) * len(SEQ_SEEDS),
            }
            print(f"[Exp3-Supp] Stage2B Guard: {s2b_ms:.2f} ms/step -> {s2b_est_run:.2f} min/run ({s2b_est_run*21:.1f} min for 21 runs)", flush=True)

        if args.guard_only:
            report["status"] = "guard_only_completed"
            atomic_write_json(out_path, report)
            return

        raw_store: dict[tuple[str, str, int], dict[str, Any]] = {}
        if not args.only_stage2b:
            base_exp3 = json.loads(EXP3_BASE_OUT.read_text(encoding="utf-8"))
            assert base_exp3["status"] == "completed", f"Base exp3 status={base_exp3['status']}"
            ref_recorded: set[str] = set()

            # 1. Parity & A4 (5 seeds, all 7 arms) + automatic Parity flip diagnostics
            for task in ("Parity", "A4"):
                for arm in ARM_ORDER:
                    geom = report["geometries"][task][arm]
                    for seed in TRACK_SEEDS:
                        res = run_tracking_task(
                            task, arm, seed, geom,
                            diag_collector=diag_report["diagnostics"] if task == "Parity" else None,
                            ref_recorded=ref_recorded if task == "Parity" else None,
                        )
                        raw_store[(task, arm, seed)] = res
                        print(f"  [Exp3-Supp] {task:<10} | {arm:<13} | s{seed} | metric={res['metric']:.4f} | {res['elapsed_seconds']:.1f}s", flush=True)
                record_task_summary(report, task, TRACK_SEEDS, raw_store, out_path)
                if task == "Parity":
                    diag_report["status"] = "completed"
                    atomic_write_json(DIAG_OUT, diag_report)

            # 2. MQAR-256: run spin_assoc (3 seeds) & record seq_count; reuse base 6 arms' 3 seeds
            mq_data = SyntheticData("MQAR-256", "cuda")
            for seed in SEQ_SEEDS:
                res = run_mqar_task("spin_assoc", seed, report["geometries"]["MQAR-256"]["spin_assoc"], mq_data)
                raw_store[("MQAR-256", "spin_assoc", seed)] = res
                print(f"  [Exp3-Supp] {'MQAR-256':<10} | {'spin_assoc':<13} | s{seed} | metric={res['metric']:.4f} | {res['elapsed_seconds']:.1f}s", flush=True)
            mq_n_items = len(raw_store[("MQAR-256", "spin_assoc", 0)]["per_item"])
            record_task_summary(report, "MQAR-256", SEQ_SEEDS, raw_store, out_path, base_exp3=base_exp3, mq_n_items=mq_n_items)

            # 3. WikiText-2 & ListOps (all 7 arms x 3 seeds -> exact paired two-level bootstrap)
            wk_data = WikiData("cuda")
            for arm in ARM_ORDER:
                for seed in SEQ_SEEDS:
                    res = run_wiki_task(arm, seed, report["geometries"]["WikiText-2"][arm], wk_data)
                    raw_store[("WikiText-2", arm, seed)] = res
                    print(f"  [Exp3-Supp] {'WikiText-2':<10} | {arm:<13} | s{seed} | metric={res['metric']:.4f} | {res['elapsed_seconds']:.1f}s", flush=True)
            record_task_summary(report, "WikiText-2", SEQ_SEEDS, raw_store, out_path)

            lo_data = ListOpsData("cuda")
            for arm in ARM_ORDER:
                for seed in SEQ_SEEDS:
                    res = run_listops_task(arm, seed, report["geometries"]["ListOps"][arm], lo_data, args.listops_steps)
                    raw_store[("ListOps", arm, seed)] = res
                    print(f"  [Exp3-Supp] {'ListOps':<10} | {arm:<13} | s{seed} | metric={res['metric']:.4f} | {res['elapsed_seconds']:.1f}s", flush=True)
            record_task_summary(report, "ListOps", SEQ_SEEDS, raw_store, out_path)

        # 4. Stage 2B (all 7 arms x 3 seeds -> exact paired two-level bootstrap)
        if not args.skip_stage2b:
            for arm in ARM_ORDER:
                for seed in SEQ_SEEDS:
                    res = run_stage2b_task(arm, seed, report["geometries"]["Stage2B"][arm], steps=args.stage2b_steps)
                    raw_store[("Stage2B", arm, seed)] = res
                    print(
                        f"  [Exp3-Supp] {'Stage2B':<10} | {arm:<13} | s{seed} | overall={res['overall_acc']:.4f} "
                        f"moved={res['extrap_moved_acc']:.4f} unseen={res['unseen_extrap_acc']:.4f} "
                        f"cf_misedit={res['cf_misedit_rate']:.4f} | {res['elapsed_seconds']:.1f}s",
                        flush=True,
                    )
            record_task_summary(report, "Stage2B", SEQ_SEEDS, raw_store, out_path)

        report["status"] = "completed"
    except BaseException as err:
        report["status"] = "failed"
        report["error"] = f"{type(err).__name__}: {err}"
        if not args.only_stage2b:
            diag_report["status"] = "failed"
            diag_report["error"] = report["error"]
            atomic_write_json(DIAG_OUT, diag_report)
        raise
    finally:
        after_count, after_hash = protected_snapshot()
        report["protected_after"] = {"count": after_count, "sha256": after_hash}
        report["protected_unchanged"] = (before_count == after_count) and (before_hash == after_hash)
        report["total_wall_seconds"] = round(time.monotonic() - started, 3)
        atomic_write_json(out_path, report)
        print(f"[Exp3-Supp] DONE status={report['status']} wall={report['total_wall_seconds']}s protected_unchanged={report['protected_unchanged']}", flush=True)
        if not report["protected_unchanged"]:
            raise RuntimeError("Protected files changed!")


if __name__ == "__main__":
    main()
