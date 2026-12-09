"""Step 2: CGM v1 evaluation on Parity (5s + length sweep), A4 (5s), MQAR-256 (3s), and WikiText-2 (3s).

Does NOT re-run any baselines; reads saved baseline results from:
  - runs/neurofield_audit/exp2_fair_algebra_baselines_results.json
  - runs/neurofield_audit/exp3_supplement_results.json
  - runs/neurofield_v7/realworld_results.json
"""

from __future__ import annotations

from itertools import islice
import json
import math
from pathlib import Path
from statistics import mean, stdev
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from runs.neurofield_audit.common import RESEARCH, atomic_write_json, protected_snapshot, setup_n1x  # noqa: E402
from runs.neurofield_audit.exp3_supplement import (  # noqa: E402
    PARITY_SWEEP_LENGTHS,
    SEQ_SEEDS,
    TRACK_SEEDS,
    hierarchical_paired_bootstrap_bpb_ci,
    hierarchical_paired_bootstrap_ci,
    make_adamw,
)
from runs.neurofield_audit.exp3_v7_ablation import TASK_SPECS, TRACK  # noqa: E402
from sequence_data import SyntheticData, WikiData, generator  # noqa: E402
from .cgm_model import CGMSeqModel

OUT = Path(__file__).with_name("cgm_suite_results.json")

MODELS: dict[str, dict[str, Any]] = {
    "CGM-SO4": dict(gauge_dim=4, enable_observer=True),
    "CGM-SO4-noObs": dict(gauge_dim=4, enable_observer=False),
    "CGM-SO8": dict(gauge_dim=8, enable_observer=True),
}

TASK_MODELS: dict[str, tuple[str, ...]] = {
    "Parity": ("CGM-SO4", "CGM-SO4-noObs", "CGM-SO8"),
    "A4": ("CGM-SO4", "CGM-SO4-noObs", "CGM-SO8"),
    "MQAR-256": ("CGM-SO4", "CGM-SO8"),
    "WikiText-2": ("CGM-SO4", "CGM-SO4-noObs", "CGM-SO8"),
}


def choose_inner_cgm(task: str, model_name: str) -> dict[str, Any]:
    sp = TASK_SPECS[task]
    cfg = MODELS[model_name]
    heads = sp["assoc_heads"]
    with torch.device("meta"):
        p1 = sum(p.numel() for p in CGMSeqModel(sp["vocab"], sp["outputs"], sp["width"], 1, sp["layers"], heads, **cfg).parameters())
        p2 = sum(p.numel() for p in CGMSeqModel(sp["vocab"], sp["outputs"], sp["width"], 2, sp["layers"], heads, **cfg).parameters())
        stride = p2 - p1
        inner = max(1, 1 + round((sp["budget"] - p1) / stride))
        cnt = sum(p.numel() for p in CGMSeqModel(sp["vocab"], sp["outputs"], sp["width"], inner, sp["layers"], heads, **cfg).parameters())
    frac = (cnt - sp["budget"]) / sp["budget"]
    assert abs(frac) <= 0.01, f"{task}/{model_name}: {cnt} vs {sp['budget']}"
    return {"model": model_name, "task": task, "inner": inner, "parameters": cnt, "budget": sp["budget"], "delta_frac": frac}


def build_cgm_seq_model(task: str, model_name: str, inner: int) -> CGMSeqModel:
    sp = TASK_SPECS[task]
    cfg = MODELS[model_name]
    return CGMSeqModel(
        vocab=sp["vocab"],
        outputs=sp["outputs"],
        width=sp["width"],
        inner=inner,
        layers=sp["layers"],
        heads=sp["assoc_heads"],
        **cfg,
    )


def verify_models_parity() -> dict[str, float]:
    errs = {}
    for m_name, cfg in MODELS.items():
        torch.manual_seed(2026)
        m = CGMSeqModel(128, 64, 64, 64, 4, 4, **cfg).cuda()
        x = torch.randint(0, 128, (2, 16), device="cuda")
        y_ref = m(x, mode="lab_ref")
        y_tri = m(x, mode="triton")
        err = (y_tri - y_ref).abs().max().item()
        assert err < 1e-4 and torch.isfinite(y_tri).all(), f"{m_name}: err={err}"
        y_tri.square().mean().backward()
        for n, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{m_name} bad grad {n}"
        errs[m_name] = err
    return errs


def eval_tracking_per_sample(model: nn.Module, table: torch.Tensor, length: int) -> tuple[float, list[int]]:
    hx, hy = TRACK.heldout(table, length, 47_000_013 + length)
    preds = []
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for bx in hx.split(128):
            preds.append(model(bx, (slice(None), -1)).argmax(-1))
    correct = (torch.cat(preds) == hy).to(torch.int32).cpu().tolist()
    return sum(correct) / len(correct), correct


def eval_parity_length_sweep(model: nn.Module, table: torch.Tensor) -> list[dict[str, Any]]:
    rows = []
    model.eval()
    with torch.inference_mode():
        for L in PARITY_SWEEP_LENGTHS:
            hx, hy = TRACK.heldout(table, L, 47_000_013 + L)
            logits_list = []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for bx in hx.split(128):
                    logits_list.append(model(bx, (slice(None), -1)).float())
            logits = torch.cat(logits_list, dim=0)
            preds = logits.argmax(-1)
            acc = float((preds == hy).float().mean().item())
            sign_y = 2.0 * hy.float() - 1.0
            signed_margin = float((sign_y * (logits[:, 1] - logits[:, 0])).mean().item())
            rows.append({
                "L": L,
                "acc": acc,
                "flip_rate": 1.0 - acc,
                "mean_signed_margin": signed_margin,
            })
    return rows


def run_tracking_task(task: str, model_name: str, seed: int, geom: dict[str, Any]) -> dict[str, Any]:
    sp = TASK_SPECS[task]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    model = build_cgm_seq_model(task, model_name, geom["inner"]).cuda()
    opt = make_adamw(model.parameters(), lr=sp["lr"], weight_decay=0.01)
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
    extra: dict[str, Any] = {}
    if task == "Parity":
        extra["length_sweep"] = eval_parity_length_sweep(model, table)
    else:
        a32, _ = eval_tracking_per_sample(model, table, 32)
        a64, _ = eval_tracking_per_sample(model, table, 64)
        extra["L32"] = a32
        extra["L64"] = a64
        extra["L128"] = acc
    elapsed = time.monotonic() - t0
    del model, opt, best_state
    torch.cuda.empty_cache()
    return {
        "task": task, "model": model_name, "seed": seed, "metric": acc,
        "per_item": vec, "elapsed_seconds": elapsed, **extra,
    }


def run_mqar_task(model_name: str, seed: int, geom: dict[str, Any], data: SyntheticData) -> dict[str, Any]:
    sp = TASK_SPECS["MQAR-256"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    model = build_cgm_seq_model("MQAR-256", model_name, geom["inner"]).cuda()
    weights = [p for p in model.parameters() if p.ndim >= 2]
    biases = [p for p in model.parameters() if p.ndim < 2]
    opt = make_adamw([{"params": weights}, {"params": biases, "weight_decay": 0.0}], lr=sp["lr"], weight_decay=0.01)
    epochs, batch, steps, warmup = 20, 64, 250, 1
    rng = generator(10000 + seed)
    best_val, best_state = -1.0, None
    for ep in range(epochs):
        factor = (ep + 1) / warmup if ep < warmup else 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, epochs - warmup)))
        for g in opt.param_groups:
            g["lr"] = sp["lr"] * factor
        model.train()
        for x, y, select in data.batches("train", batch, rng, steps=steps):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x, select).flatten(0, -2), y.flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        vg = generator(20000)
        tot, hit = 0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x, y, select in data.batches("valid", batch, vg, length=256):
                pred = model(x, select).argmax(-1)
                hit += int((pred == y).sum().item())
                tot += y.numel()
        vacc = hit / tot
        if vacc >= best_val:
            best_val = vacc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    model.eval()
    tg = generator(30000)
    per_seq = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, y, select in data.batches("test", batch, tg, length=512):
            pred = model(x, select).argmax(-1)
            per_seq.extend((pred == y).float().mean(dim=-1).cpu().tolist())
    elapsed = time.monotonic() - t0
    del model, opt, best_state
    torch.cuda.empty_cache()
    return {"task": "MQAR-256", "model": model_name, "seed": seed, "metric": mean(per_seq), "per_item": per_seq, "elapsed_seconds": elapsed}


def run_wiki_task(model_name: str, seed: int, geom: dict[str, Any], data: WikiData) -> dict[str, Any]:
    sp = TASK_SPECS["WikiText-2"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    model = build_cgm_seq_model("WikiText-2", model_name, geom["inner"]).cuda()
    opt = make_adamw(model.parameters(), lr=sp["lr"], weight_decay=0.01)
    epochs, batch, steps, warmup = 12, 64, 250, 1
    rng = generator(10000 + seed)
    best_val, best_state = math.inf, None

    def eval_split(split: str):
        g = generator(20000 if split == "valid" else 30000)
        nlls, cnts = [], []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x, y, _ in data.batches(split, batch, g):
                lf = F.cross_entropy(model(x).flatten(0, -2), y.flatten(), reduction="none", ignore_index=-100).view_as(y)
                nlls.extend(lf.sum(dim=1, dtype=torch.float64).cpu().tolist())
                cnts.extend((y != -100).sum(dim=1).cpu().tolist())
        return sum(nlls) / sum(cnts) / math.log(2.0), nlls, cnts

    for ep in range(epochs):
        factor = (ep + 1) / warmup if ep < warmup else 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, epochs - warmup)))
        for g in opt.param_groups:
            g["lr"] = sp["lr"] * factor
        model.train()
        for x, y, _ in islice(data.batches("train", batch, rng, steps=steps), steps):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x).flatten(0, -2), y.flatten(), ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        vbpb, _, _ = eval_split("valid")
        if vbpb <= best_val:
            best_val = vbpb
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    model.eval()
    tbpb, nlls, cnts = eval_split("test")
    elapsed = time.monotonic() - t0
    del model, opt, best_state
    torch.cuda.empty_cache()
    return {
        "task": "WikiText-2", "model": model_name, "seed": seed, "metric": tbpb,
        "win_nll": nlls, "win_cnt": cnts, "elapsed_seconds": elapsed,
    }


def seed_paired_bootstrap(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 2026) -> dict[str, Any]:
    S = min(len(a), len(b))
    da = np.array(a[:S], dtype=np.float64)
    db = np.array(b[:S], dtype=np.float64)
    d = da - db
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, S, size=(n_boot, S))
    boots = d[idx].mean(axis=1)
    return {
        "diff_mean": float(d.mean()),
        "ci95_low": float(np.percentile(boots, 2.5)),
        "ci95_high": float(np.percentile(boots, 97.5)),
        "per_seed_diff": d.tolist(),
        "seed_std_diff": float(stdev(d.tolist())) if S > 1 else 0.0,
        "n_seeds": S,
        "method": "seed_level_paired_bootstrap",
    }


def load_existing_baselines() -> dict[str, Any]:
    e2 = json.loads((RESEARCH / "runs" / "neurofield_audit" / "exp2_fair_algebra_baselines_results.json").read_text(encoding="utf-8"))
    e3 = json.loads((RESEARCH / "runs" / "neurofield_audit" / "exp3_supplement_results.json").read_text(encoding="utf-8"))
    rw = json.loads((RESEARCH / "runs" / "neurofield_v7" / "realworld_results.json").read_text(encoding="utf-8"))
    return {
        "exp2_algebra": {
            fam: {
                "Parity": e2["summary"][fam]["Parity"]["per_seed_raw"],
                "A4": e2["summary"][fam]["A4"]["per_seed_raw"],
            }
            for fam in ("GatedDeltaNet-NegEig", "DeltaProduct-nh4")
        },
        "exp3_v7_arms": {
            t: {arm: e3["summary"][t][arm] for arm in ("full_v750", "no_softstack", "no_cel", "spin_assoc", "only_assoc")}
            for t in ("Parity", "A4", "MQAR-256", "WikiText-2")
        },
        "v7_realworld_wikitext": {
            k: rw["summary"]["WikiText-2"][k]
            for k in ("NeuroField v6", "NeuroField v7.20", "RoPE-Transformer")
        },
    }


def main() -> None:
    rt = setup_n1x()
    cnt_b, sha_b = protected_snapshot()
    geoms = {t: {m: choose_inner_cgm(t, m) for m in TASK_MODELS[t]} for t in TASK_MODELS}
    verif = verify_models_parity()
    baselines = load_existing_baselines()

    payload: dict[str, Any] = {
        "experiment": "cgm_v1_suite",
        "status": "running",
        "runtime": rt,
        "protected_before": {"count": cnt_b, "sha256": sha_b},
        "geometries": geoms,
        "verification": verif,
        "baselines_loaded_readonly": baselines,
        "summary": {},
        "within_cgm_hierarchical_ci": {},
        "vs_saved_baselines_seed_ci": {},
    }
    atomic_write_json(OUT, payload)

    t_all = time.monotonic()
    raw_items: dict[str, dict[str, list[Any]]] = {}

    # 1. Parity (5 seeds + length sweep) & A4 (5 seeds)
    for task in ("Parity", "A4"):
        raw_items[task] = {}
        payload["summary"][task] = {}
        for m_name in TASK_MODELS[task]:
            runs = [run_tracking_task(task, m_name, s, geoms[task][m_name]) for s in TRACK_SEEDS]
            scores = [r["metric"] for r in runs]
            raw_items[task][m_name] = [np.array(r["per_item"], dtype=np.float64) for r in runs]
            row: dict[str, Any] = {
                "per_seed": scores,
                "mean": mean(scores),
                "std": stdev(scores),
                "mean_elapsed_seconds": mean(r["elapsed_seconds"] for r in runs),
            }
            if task == "Parity":
                # Aggregate length sweep mean +/- std across 5 seeds
                sweep_agg = []
                for li, L in enumerate(PARITY_SWEEP_LENGTHS):
                    accs = [r["length_sweep"][li]["acc"] for r in runs]
                    margins = [r["length_sweep"][li]["mean_signed_margin"] for r in runs]
                    sweep_agg.append({
                        "L": L,
                        "mean_acc": mean(accs),
                        "std_acc": stdev(accs),
                        "per_seed_acc": accs,
                        "mean_signed_margin": mean(margins),
                    })
                row["length_sweep"] = sweep_agg
            payload["summary"][task][m_name] = row
            atomic_write_json(OUT, payload)
            print(f"[{task}] {m_name}: {mean(scores):.4f} +/- {stdev(scores):.4f} seeds={[round(x, 4) for x in scores]}")

    # 2. MQAR-256 (3 seeds)
    raw_items["MQAR-256"] = {}
    payload["summary"]["MQAR-256"] = {}
    syn = SyntheticData("MQAR-256", "cuda")
    for m_name in TASK_MODELS["MQAR-256"]:
        runs = [run_mqar_task(m_name, s, geoms["MQAR-256"][m_name], syn) for s in SEQ_SEEDS]
        scores = [r["metric"] for r in runs]
        raw_items["MQAR-256"][m_name] = [np.array(r["per_item"], dtype=np.float64) for r in runs]
        payload["summary"]["MQAR-256"][m_name] = {
            "per_seed": scores,
            "mean": mean(scores),
            "std": stdev(scores),
            "mean_elapsed_seconds": mean(r["elapsed_seconds"] for r in runs),
        }
        atomic_write_json(OUT, payload)
        print(f"[MQAR-256] {m_name}: {mean(scores):.4f} +/- {stdev(scores):.4f}")

    # 3. WikiText-2 (3 seeds, held-out)
    raw_items["WikiText-2"] = {}
    payload["summary"]["WikiText-2"] = {}
    wiki = WikiData("cuda")
    for m_name in TASK_MODELS["WikiText-2"]:
        runs = [run_wiki_task(m_name, s, geoms["WikiText-2"][m_name], wiki) for s in SEQ_SEEDS]
        scores = [r["metric"] for r in runs]
        raw_items["WikiText-2"][m_name] = [
            (np.array(r["win_nll"], dtype=np.float64), np.array(r["win_cnt"], dtype=np.float64)) for r in runs
        ]
        payload["summary"]["WikiText-2"][m_name] = {
            "per_seed": scores,
            "mean": mean(scores),
            "std": stdev(scores),
            "mean_elapsed_seconds": mean(r["elapsed_seconds"] for r in runs),
        }
        atomic_write_json(OUT, payload)
        print(f"[WikiText-2] {m_name}: {mean(scores):.4f} +/- {stdev(scores):.4f} bpb")

    # Statistical comparisons
    for task in ("Parity", "A4", "MQAR-256", "WikiText-2"):
        w_ci = {}
        b_ci = {}
        models_t = TASK_MODELS[task]
        for cand in ("CGM-SO4", "CGM-SO8"):
            if task == "WikiText-2":
                if "CGM-SO4-noObs" in models_t and cand == "CGM-SO4":
                    nlla = [x[0] for x in raw_items[task][cand]]
                    cnta = [x[1] for x in raw_items[task][cand]]
                    nllb = [x[0] for x in raw_items[task]["CGM-SO4-noObs"]]
                    cntb = [x[1] for x in raw_items[task]["CGM-SO4-noObs"]]
                    w_ci[f"{cand}_vs_noObs"] = hierarchical_paired_bootstrap_bpb_ci(nlla, cnta, nllb, cntb)
                if cand == "CGM-SO8":
                    nlla = [x[0] for x in raw_items[task]["CGM-SO8"]]
                    cnta = [x[1] for x in raw_items[task]["CGM-SO8"]]
                    nllb = [x[0] for x in raw_items[task]["CGM-SO4"]]
                    cntb = [x[1] for x in raw_items[task]["CGM-SO4"]]
                    w_ci["CGM-SO8_vs_SO4"] = hierarchical_paired_bootstrap_bpb_ci(nlla, cnta, nllb, cntb)
            else:
                if "CGM-SO4-noObs" in models_t and cand == "CGM-SO4":
                    w_ci[f"{cand}_vs_noObs"] = hierarchical_paired_bootstrap_ci(raw_items[task][cand], raw_items[task]["CGM-SO4-noObs"])
                if cand == "CGM-SO8":
                    w_ci["CGM-SO8_vs_SO4"] = hierarchical_paired_bootstrap_ci(raw_items[task]["CGM-SO8"], raw_items[task]["CGM-SO4"])

            # Compare against saved exp3 baselines (seed-level)
            b_ci[cand] = {}
            cand_seeds = payload["summary"][task][cand]["per_seed"]
            for base_arm, base_row in baselines["exp3_v7_arms"][task].items():
                b_ci[cand][base_arm] = seed_paired_bootstrap(cand_seeds, base_row["per_seed"])
            if task in ("Parity", "A4"):
                for fam, fdict in baselines["exp2_algebra"].items():
                    b_ci[cand][fam] = seed_paired_bootstrap(cand_seeds, fdict[task])
        payload["within_cgm_hierarchical_ci"][task] = w_ci
        payload["vs_saved_baselines_seed_ci"][task] = b_ci

    cnt_a, sha_a = protected_snapshot()
    assert cnt_b == cnt_a and sha_b == sha_a, "Protected files modified!"
    payload["protected_after"] = {"count": cnt_a, "sha256": sha_a}
    payload["protected_unchanged"] = True
    payload["total_wall_seconds"] = round(time.monotonic() - t_all, 3)
    payload["status"] = "completed"
    atomic_write_json(OUT, payload)
    print("CGM SUITE COMPLETED:", OUT, f"wall={payload['total_wall_seconds']}s")


if __name__ == "__main__":
    main()
