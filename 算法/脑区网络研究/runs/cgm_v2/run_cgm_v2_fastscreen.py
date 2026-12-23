"""Fast-screen evaluation for CGM v2 (Dual-Channel Fusion) on RTX 5070 Ti:
1. MQAR-256 (3 seeds: 0, 1, 2; target >= 0.99)
2. A4 (5 seeds: 0..4; target >= 0.95)
3. Parity (5 seeds: 0..4 + length sweep L=16..512; target L=256: 0 flips <0.5 & mean > 0.73)
Optional: --with-wikitext to also evaluate WikiText-2 (3 seeds) if data cache is present.
"""

from __future__ import annotations

import argparse
from itertools import islice
import math
from pathlib import Path
from statistics import mean, stdev
import sys
import time
import types
from typing import Any

if sys.platform == "win32" and "fcntl" not in sys.modules:
    sys.modules["fcntl"] = types.ModuleType("fcntl")

import torch
from torch import nn
from torch.nn import functional as F

from runs.neurofield_audit.common import atomic_write_json, protected_snapshot, setup_gpu  # noqa: E402
from runs.neurofield_audit.exp3_supplement import (  # noqa: E402
    PARITY_SWEEP_LENGTHS,
    SEQ_SEEDS,
    TRACK_SEEDS,
    make_adamw,
)
from runs.neurofield_audit.exp3_v7_ablation import TASK_SPECS, TRACK  # noqa: E402
from sequence_data import SyntheticData, WikiData, generator  # noqa: E402
from .cgm_v2_model import CGMv2SeqModel, split_heads

OUT = Path(__file__).with_name("cgm_v2_fastscreen_results.json")


def choose_inner_cgm_v2(task: str) -> dict[str, Any]:
    sp = TASK_SPECS[task]
    heads = sp["assoc_heads"]
    with torch.device("meta"):
        p1 = sum(p.numel() for p in CGMv2SeqModel(sp["vocab"], sp["outputs"], sp["width"], 1, sp["layers"], heads).parameters())
        p2 = sum(p.numel() for p in CGMv2SeqModel(sp["vocab"], sp["outputs"], sp["width"], 2, sp["layers"], heads).parameters())
        stride = p2 - p1
        inner = max(1, 1 + round((sp["budget"] - p1) / stride))
        cnt = sum(p.numel() for p in CGMv2SeqModel(sp["vocab"], sp["outputs"], sp["width"], inner, sp["layers"], heads).parameters())
    frac = (cnt - sp["budget"]) / sp["budget"]
    assert abs(frac) <= 0.01, f"{task}: {cnt} vs {sp['budget']}"
    h_mem, h_rot = split_heads(heads)
    return {
        "model": "CGM-v2",
        "task": task,
        "width": sp["width"],
        "layers": sp["layers"],
        "heads": heads,
        "h_mem": h_mem,
        "h_rot": h_rot,
        "total_heads": h_mem + h_rot,
        "inner": inner,
        "parameters": cnt,
        "budget": sp["budget"],
        "delta_frac": frac,
    }


def build_cgm_v2_seq_model(task: str, inner: int) -> CGMv2SeqModel:
    sp = TASK_SPECS[task]
    return CGMv2SeqModel(
        vocab=sp["vocab"],
        outputs=sp["outputs"],
        width=sp["width"],
        inner=inner,
        layers=sp["layers"],
        heads=sp["assoc_heads"],
    )


def verify_model_parity() -> dict[str, float]:
    errs = {}
    for name, w, h in (("W48_H3", 48, 3), ("W64_H4", 64, 4)):
        torch.manual_seed(2026 + h)
        m = CGMv2SeqModel(128, 64, w, 64, 4, h).cuda()
        x = torch.randint(0, 128, (2, 16), device="cuda")
        y_ref = m(x, mode="lab_ref")
        y_tri = m(x, mode="triton")
        err = (y_tri - y_ref).abs().max().item()
        assert err < 1e-4 and torch.isfinite(y_tri).all(), f"{name}: err={err}"
        y_tri.square().mean().backward()
        for n, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{name} bad grad {n}"
        errs[name] = err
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


def run_tracking_task(task: str, seed: int, geom: dict[str, Any]) -> dict[str, Any]:
    sp = TASK_SPECS[task]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    model = build_cgm_v2_seq_model(task, geom["inner"]).cuda()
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
        "task": task, "model": "CGM-v2", "seed": seed, "metric": acc,
        "per_item": vec, "elapsed_seconds": elapsed, **extra,
    }


def run_mqar_task(seed: int, geom: dict[str, Any], data: SyntheticData, log_epochs: bool = False) -> dict[str, Any]:
    sp = TASK_SPECS["MQAR-256"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    model = build_cgm_v2_seq_model("MQAR-256", geom["inner"]).cuda()
    weights = [p for p in model.parameters() if p.ndim >= 2]
    biases = [p for p in model.parameters() if p.ndim < 2]
    opt = make_adamw([{"params": weights}, {"params": biases, "weight_decay": 0.0}], lr=sp["lr"], weight_decay=0.01)
    epochs, batch, steps, warmup = 20, 64, 250, 1
    rng = generator(10000 + seed)
    best_val, best_state = -1.0, None
    for ep in range(epochs):
        factor = (ep + 1) / warmup if ep < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, epochs - warmup - 1)))
        for g in opt.param_groups:
            g["lr"] = sp["lr"] * factor
        model.train()
        for x, y, select in data.batches("train", batch, rng, steps=steps):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, select).float()
                loss = F.cross_entropy(logits.flatten(0, -2), y.flatten())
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
        if log_epochs and ((ep + 1) % 5 == 0 or ep == 0 or ep == epochs - 1):
            print(f"  [MQAR-probe s{seed} ep {ep+1:>2}/{epochs}] valid_acc={vacc:.4f}", flush=True)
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
    return {"task": "MQAR-256", "model": "CGM-v2", "seed": seed, "metric": mean(per_seq), "per_item": per_seq, "elapsed_seconds": elapsed}


def run_wiki_task(seed: int, geom: dict[str, Any], data: WikiData) -> dict[str, Any]:
    sp = TASK_SPECS["WikiText-2"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    model = build_cgm_v2_seq_model("WikiText-2", geom["inner"]).cuda()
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
        "task": "WikiText-2", "model": "CGM-v2", "seed": seed, "metric": tbpb,
        "elapsed_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-wikitext", action="store_true")
    parser.add_argument("--wikitext-only", action="store_true")
    parser.add_argument("--mqar-probe", action="store_true")
    args = parser.parse_args()

    rt = setup_gpu("5070")
    cnt_b, sha_b = protected_snapshot()

    if args.mqar_probe:
        geom = choose_inner_cgm_v2("MQAR-256")
        verif = verify_model_parity()
        print("MQAR probe geom:", geom, "verif:", verif, flush=True)
        syn = SyntheticData("MQAR-256", "cuda")
        res = run_mqar_task(0, geom, syn, log_epochs=True)
        print(f"MQAR-256 PROBE seed=0 test_L512_acc={res['metric']:.4f} elapsed={res['elapsed_seconds']:.1f}s", flush=True)
        return

    tasks = ["WikiText-2"] if args.wikitext_only else ["MQAR-256", "A4", "Parity"]
    if args.with_wikitext and not args.wikitext_only:
        tasks.append("WikiText-2")

    geoms = {t: choose_inner_cgm_v2(t) for t in tasks}
    verif = verify_model_parity()

    payload: dict[str, Any] = {
        "experiment": "cgm_v2_fastscreen",
        "status": "running",
        "runtime": rt,
        "protected_before": {"count": cnt_b, "sha256": sha_b},
        "geometries": geoms,
        "verification": verif,
        "summary": {},
        "gates": {},
    }
    atomic_write_json(OUT, payload)

    t_all = time.monotonic()

    if "MQAR-256" in tasks:
        syn = SyntheticData("MQAR-256", "cuda")
        runs = [run_mqar_task(s, geoms["MQAR-256"], syn) for s in SEQ_SEEDS]
        scores = [r["metric"] for r in runs]
        payload["summary"]["MQAR-256"] = {
            "per_seed": scores,
            "mean": mean(scores),
            "std": stdev(scores),
            "mean_elapsed_seconds": mean(r["elapsed_seconds"] for r in runs),
        }
        atomic_write_json(OUT, payload)
        print(f"[MQAR-256] CGM-v2: {mean(scores):.4f} +/- {stdev(scores):.4f} seeds={[round(x, 4) for x in scores]}", flush=True)

    if "A4" in tasks:
        runs = [run_tracking_task("A4", s, geoms["A4"]) for s in TRACK_SEEDS]
        scores = [r["metric"] for r in runs]
        payload["summary"]["A4"] = {
            "per_seed": scores,
            "mean": mean(scores),
            "std": stdev(scores),
            "L32_per_seed": [r["L32"] for r in runs],
            "L64_per_seed": [r["L64"] for r in runs],
            "mean_elapsed_seconds": mean(r["elapsed_seconds"] for r in runs),
        }
        atomic_write_json(OUT, payload)
        print(f"[A4] CGM-v2: {mean(scores):.4f} +/- {stdev(scores):.4f} seeds={[round(x, 4) for x in scores]}", flush=True)

    if "Parity" in tasks:
        runs = [run_tracking_task("Parity", s, geoms["Parity"]) for s in TRACK_SEEDS]
        scores = [r["metric"] for r in runs]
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
        flips = sum(1 for s in scores if s < 0.5)
        payload["summary"]["Parity"] = {
            "per_seed": scores,
            "mean": mean(scores),
            "std": stdev(scores),
            "flips_lt_0_5": flips,
            "mean_elapsed_seconds": mean(r["elapsed_seconds"] for r in runs),
            "length_sweep": sweep_agg,
        }
        atomic_write_json(OUT, payload)
        print(f"[Parity L=256] CGM-v2: {mean(scores):.4f} +/- {stdev(scores):.4f} flips(<0.5)={flips}/5 seeds={[round(x, 4) for x in scores]}", flush=True)

    if "WikiText-2" in tasks:
        try:
            wiki = WikiData("cuda")
            runs = [run_wiki_task(s, geoms["WikiText-2"], wiki) for s in SEQ_SEEDS]
            scores = [r["metric"] for r in runs]
            payload["summary"]["WikiText-2"] = {
                "per_seed": scores,
                "mean": mean(scores),
                "std": stdev(scores),
                "mean_elapsed_seconds": mean(r["elapsed_seconds"] for r in runs),
            }
            print(f"[WikiText-2] CGM-v2: {mean(scores):.4f} +/- {stdev(scores):.4f} bpb", flush=True)
        except Exception as exc:
            payload["summary"]["WikiText-2"] = {"status": "skipped", "reason": str(exc)}
            print(f"[WikiText-2] skipped: {exc}", flush=True)

    if not args.wikitext_only:
        mqar_ok = payload["summary"]["MQAR-256"]["mean"] >= 0.99
        a4_ok = payload["summary"]["A4"]["mean"] >= 0.95
        par_row = payload["summary"]["Parity"]
        par_ok = (par_row["flips_lt_0_5"] == 0) and (par_row["mean"] > 0.78)
        payload["gates"] = {
            "mqar_ge_0_99": mqar_ok,
            "a4_ge_0_95": a4_ok,
            "parity_0_flips_gt_0_78": par_ok,
            "all_passed": bool(mqar_ok and a4_ok and par_ok),
        }

    cnt_a, sha_a = protected_snapshot()
    assert cnt_b == cnt_a and sha_b == sha_a, "Protected files modified!"
    payload["protected_after"] = {"count": cnt_a, "sha256": sha_a}
    payload["protected_unchanged"] = True
    payload["total_wall_seconds"] = round(time.monotonic() - t_all, 3)
    payload["status"] = "completed"
    atomic_write_json(OUT, payload)
    print("FASTSCREEN COMPLETED:", OUT, f"wall={payload['total_wall_seconds']}s gates={payload['gates']}")


if __name__ == "__main__":
    main()
