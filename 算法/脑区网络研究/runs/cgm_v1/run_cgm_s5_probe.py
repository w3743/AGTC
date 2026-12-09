"""Step 4: Focused diagnostic probe for CGM-SO4 on A5 and CGM-SO8 on S5 (4 layers, W=64, L_train ~ U{4..32}, 6,000 steps).

Does NOT re-run any baselines; compares against saved exp1/exp1b JSONs and external Icosian reference.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from runs.neurofield_audit.common import RESEARCH, atomic_write_json, protected_snapshot, setup_n1x  # noqa: E402
from runs.neurofield_audit.exp1b_a5_and_dp20k import a5_sample, a5_table_and_perms  # noqa: E402
from sequence_data import generator, s5, s5_table  # noqa: E402
from .cgm_model import CGMSeqModel

OUT = Path(__file__).with_name("cgm_s5_probe_results.json")
STEPS = 6000
BATCH = 128
LR = 2e-3
EVAL_LENGTHS = (32, 128, 256)


def lr_for_step(step: int, total_steps: int) -> float:
    if step < 100:
        return LR * (step + 1) / 100.0
    progress = (step - 100) / max(1, total_steps - 100)
    return LR * (0.05 + 0.475 * (1.0 + math.cos(math.pi * min(1.0, progress))))


@torch.inference_mode()
def evaluate_group(model: nn.Module, group: str, table: torch.Tensor, seed: int = 99999) -> dict[str, Any]:
    model.eval()
    rng = generator(seed, "cuda")
    out = {}
    for L in EVAL_LENGTHS:
        preds, trues = [], []
        for _ in range(16):  # 2048 sequences
            if group == "A5":
                x, y = a5_sample(128, L, rng, "cuda", table)
            else:
                x, y, _ = s5(128, L, rng, "cuda", table)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).float()
            preds.append(logits.argmax(-1))
            trues.append(y)
        p = torch.cat(preds, dim=0)
        t = torch.cat(trues, dim=0)
        eq = (p == t).float()
        out[str(L)] = {
            "prefix_accuracy": float(eq.mean().item()),
            "final_accuracy": float(eq[:, -1].mean().item()),
            "accuracy_t0_to_t5": [float(eq[:, k].mean().item()) for k in range(6)],
            "sequences": int(p.shape[0]),
        }
    return out


def run_probe(name: str, group: str, gauge_dim: int) -> dict[str, Any]:
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    if group == "A5":
        table, _, _ = a5_table_and_perms()
        table = table.cuda()
        vocab = 60
    else:
        table = s5_table().cuda()
        vocab = 120

    model = CGMSeqModel(
        vocab=vocab,
        outputs=vocab,
        width=64,
        inner=128,
        layers=4,
        heads=4,
        gauge_dim=gauge_dim,
        enable_observer=True,
    ).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01, fused=True)
    rng = generator(2026 + gauge_dim, "cuda")
    positions = torch.arange(32, device="cuda")

    t0 = time.monotonic()
    checkpoints = []
    for step in range(1, STEPS + 1):
        lr = lr_for_step(step - 1, STEPS)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        if group == "A5":
            x, y = a5_sample(BATCH, 32, rng, "cuda", table)
        else:
            x, y, _ = s5(BATCH, 32, rng, "cuda", table)
        lengths = torch.randint(4, 33, (BATCH, 1), device="cuda", generator=rng)
        mask = positions < lengths

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            losses = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
            loss = (losses * mask).sum() / mask.sum()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 1500 == 0 or step == STEPS:
            ev = evaluate_group(model, group, table, seed=88888)
            checkpoints.append({
                "step": step,
                "train_loss": float(loss.item()),
                "L32_prefix": ev["32"]["prefix_accuracy"],
                "L32_final": ev["32"]["final_accuracy"],
                "L32_t0_to_t5": ev["32"]["accuracy_t0_to_t5"],
            })
            print(
                f"[Probe {name} | {group} | {step:>4}/{STEPS}] loss={loss.item():.4f} "
                f"L32_final={ev['32']['final_accuracy']:.4f} t0..5={[round(v, 3) for v in ev['32']['accuracy_t0_to_t5']]}",
                flush=True,
            )

    test = evaluate_group(model, group, table, seed=99999)
    elapsed = time.monotonic() - t0
    del model, opt
    torch.cuda.empty_cache()
    return {
        "name": name,
        "group": group,
        "gauge_dim": gauge_dim,
        "layers": 4,
        "width": 64,
        "inner": 128,
        "heads": 4,
        "parameters": n_params,
        "steps": STEPS,
        "train_length_range": "U{4..32}",
        "elapsed_seconds": elapsed,
        "checkpoints": checkpoints,
        "test": test,
    }


def main() -> None:
    rt = setup_n1x()
    cnt_b, sha_b = protected_snapshot()

    e1 = json.loads((RESEARCH / "runs" / "neurofield_audit" / "exp1_s5_controls_results.json").read_text(encoding="utf-8"))
    e1b = json.loads((RESEARCH / "runs" / "neurofield_audit" / "exp1b_a5_and_dp20k_results.json").read_text(encoding="utf-8"))

    arms = {
        "cgm_so4_a5": run_probe("cgm_so4_a5", "A5", gauge_dim=4),
        "cgm_so8_s5": run_probe("cgm_so8_s5", "S5", gauge_dim=8),
    }

    cnt_a, sha_a = protected_snapshot()
    assert cnt_b == cnt_a and sha_b == sha_a

    payload = {
        "experiment": "cgm_v1_a5_s5_probe",
        "status": "completed",
        "runtime": rt,
        "protected_before": {"count": cnt_b, "sha256": sha_b},
        "arms": arms,
        "saved_exp1_reference": {
            "pos_ctrl_exact_so5_L256": e1["arms"]["pos_ctrl_exact_so5"]["test"]["256"]["final_accuracy"],
            "so5_h16_wd005_l8_fixed_L32": e1["arms"]["so5_h16_wd005_l8_fixed"]["test"]["32"]["final_accuracy"],
            "pos_ctrl_a5_so3_L256": e1b["arms"]["pos_ctrl_a5_so3"]["test"]["256"]["final_accuracy"],
            "spin3_a5_h16_l8_L32": e1b["arms"]["spin3_a5_h16_l8"]["test"]["32"]["final_accuracy"],
            "deltaproduct_nh4_2layer_20k_L32": e1b["arms"]["deltaproduct_nh4_2layer_20k"]["test"]["32"]["final_accuracy"],
        },
        "protected_after": {"count": cnt_a, "sha256": sha_a},
        "protected_unchanged": True,
    }
    atomic_write_json(OUT, payload)
    print("S5/A5 PROBE COMPLETED:", OUT)


if __name__ == "__main__":
    main()
