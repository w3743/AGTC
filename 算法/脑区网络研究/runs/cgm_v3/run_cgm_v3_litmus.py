"""~10-minute Single-Seed Litmus Screen for CGM v3 on RTX 5070 Ti.

Tests 4 orthogonal hypotheses simultaneously before committing multi-seed/multi-GPU compute:
  Gate 0: Triton vs lab_ref numerical parity & finite grads
  Litmus 1: enwik8 2.5M (1000 steps, lr=3e-3, seed=0) vs GDN-NegEig (1.94962) & GDN-NegEig+SWA (1.91723)
  Litmus 2: A4 L=128 (exp3 TRACK protocol, seed=0) vs GDN-NegEig (0.0846)
  Litmus 3: MQAR-256 (exp3 protocol, seed=0)
  Litmus 4: Public Chomsky Parity & Mod. Arithm. w/o Brackets (5k steps, B=1024, L_train<=40 -> L_test=40..256)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import sys
import time
import types
from typing import Any

if sys.platform == "win32" and "fcntl" not in sys.modules:
    sys.modules["fcntl"] = types.ModuleType("fcntl")

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from runs.cgm_v2.run_cgm_v2_chomsky_public import (  # noqa: E402
    BATCH_SIZE as CH_BATCH,
    N_TEST as CH_N_TEST,
    N_VAL as CH_N_VAL,
    TASK_CFG as CH_TASK_CFG,
    BatchSource,
    build_fixed_eval_set,
    cosine_lr as ch_cosine_lr,
    evaluate_dataset as ch_evaluate_dataset,
    run_task_self_checks,
)
from runs.cgm_v2.run_cgm_v2_enwik8 import (  # noqa: E402
    BATCH as EN_BATCH,
    EVAL_EVERY as EN_EVAL_EVERY,
    FULL_STEPS as EN_FULL_STEPS,
    HEADS as EN_HEADS,
    LAYERS as EN_LAYERS,
    SPLITS as EN_SPLITS,
    SWA_WINDOW,
    SWEEP_STEPS as EN_SWEEP_STEPS,
    TARGET_PARAMS,
    TRAIN_CTX,
    VALID_PREFIX,
    VOCAB as EN_VOCAB,
    WARMUP as EN_WARMUP,
    WIDTH as EN_WIDTH,
    evaluate_enwik8,
    load_corpus,
    run_step as en_run_step,
)
from runs.cgm_v2.run_cgm_v2_fastscreen import (  # noqa: E402
    TASK_SPECS,
    TRACK,
    SyntheticData,
    eval_tracking_per_sample,
    generator,
)
from runs.neurofield_audit.common import RESEARCH, atomic_write_json, protected_snapshot, setup_gpu  # noqa: E402
from runs.neurofield_audit.exp3_supplement import make_adamw  # noqa: E402
from runs.neurofield_v7.frontier_v740_bench import choose_inner, lr_factor  # noqa: E402
from runs.neurofield_v7.realworld_bench import Config, SeqClassifierLM  # noqa: E402
from runs.neurofield_v7.scale_v760_bench import train_batch  # noqa: E402
from .cgm_v3_model import CGMv3Backbone, CGMv3PlusSWAAdapter, CGMv3SeqModel, split_heads_v3

OUT = Path(__file__).with_name("cgm_v3_litmus_results.json")


class CGMv3BackboneAdapter(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.width = config.width
        self.core = CGMv3Backbone(width=config.width, inner=config.inner, layers=config.depth, heads=config.heads)

    def state_bytes(self) -> int:
        return self.core.state_bytes()

    def forward(self, x: torch.Tensor, reference: bool = False):
        y, _ = self.core(x, mode="lab_ref" if reference else "triton")
        return y, ()


def build_enwik8_lm(family: str, inner: int) -> SeqClassifierLM:
    cfg = Config(EN_WIDTH, EN_LAYERS, inner, EN_HEADS)
    if family == "CGM-v3":
        adapter = CGMv3BackboneAdapter(cfg)
    elif family == "CGM-v3+SWA":
        adapter = CGMv3PlusSWAAdapter(cfg, swa_period=4, window=SWA_WINDOW)
    else:
        raise ValueError(family)
    return SeqClassifierLM(adapter, EN_VOCAB, EN_VOCAB)


def safe_attn_v3(model: nn.Module):
    if isinstance(getattr(model, "backbone", None), CGMv3PlusSWAAdapter):
        return sdpa_kernel([
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ])
    return nullcontext()


def verify_gate0() -> dict[str, Any]:
    print("[Gate 0] Checking CGMv3 triton vs lab_ref parity & SWA grads...", flush=True)
    res: dict[str, Any] = {}
    for label, w, h in (("W48_H3", 48, 3), ("W256_H16", 256, 16)):
        torch.manual_seed(2026 + h)
        m = CGMv3SeqModel(128, 32, w, w * 2, 3, h).cuda()
        x = torch.randint(0, 128, (2, 16), device="cuda")
        y_ref = m(x, mode="lab_ref")
        y_tri = m(x, mode="triton")
        err = float((y_tri - y_ref).abs().max().item())
        assert err < 1e-4 and torch.isfinite(y_tri).all(), f"{label} parity err={err}"
        y_tri.square().mean().backward()
        for n, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{label} bad grad {n}"
        res[label] = {"fwd_max_abs_err": err, "params": sum(p.numel() for p in m.parameters())}
        del m
    # Verify CGMv3PlusSWAAdapter
    swa_m = build_enwik8_lm("CGM-v3+SWA", 350).cuda()
    xs = torch.randint(0, EN_VOCAB, (2, 64), device="cuda")
    with safe_attn_v3(swa_m):
        ys = swa_m(xs)
        ys.square().mean().backward()
    assert torch.isfinite(ys).all()
    res["CGM-v3+SWA_smoke"] = "ok"
    del swa_m
    torch.cuda.empty_cache()
    print(f"[Gate 0] PASSED: {res}", flush=True)
    return res


def run_litmus_enwik8() -> dict[str, Any]:
    print("\n=== Litmus 1: enwik8 2.5M (1000 steps, lr=3e-3, seed=0) ===", flush=True)
    default_zip = RESEARCH / "enwik8.zip"
    raw, _ = load_corpus(default_zip if default_zip.exists() else None)
    data = torch.frombuffer(raw, dtype=torch.uint8).cuda()
    offsets = torch.arange(TRAIN_CTX, device="cuda")
    rng0 = torch.Generator(device="cpu").manual_seed(0)
    starts = torch.randint(EN_SPLITS["train"][0], EN_SPLITS["train"][1] - TRAIN_CTX, (EN_SWEEP_STEPS, EN_BATCH), generator=rng0).cuda()

    out: dict[str, Any] = {}
    for fam in ("CGM-v3", "CGM-v3+SWA"):
        inner, count = choose_inner(lambda inn: build_enwik8_lm(fam, inn), TARGET_PARAMS)
        assert abs((count - TARGET_PARAMS) / TARGET_PARAMS) <= 0.005, (fam, count)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.cuda.reset_peak_memory_stats()
        model = build_enwik8_lm(fam, inner).cuda()
        opt = make_adamw(model.parameters(), lr=3e-3, weight_decay=0.01)
        curve = []
        t0 = time.perf_counter()
        step_ms = []
        for step in range(1, EN_SWEEP_STEPS + 1):
            model.train()
            x, y = train_batch(data, starts[step - 1], offsets)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with safe_attn_v3(model):
                loss = en_run_step(model, opt, x, y, 3e-3 * lr_factor(step - 1, EN_FULL_STEPS, EN_WARMUP))
            torch.cuda.synchronize()
            dt = (time.perf_counter() - ts) * 1000.0
            if step > 10:
                step_ms.append(dt)
            assert math.isfinite(loss.item())
            if step % EN_EVAL_EVERY == 0 or step == EN_SWEEP_STEPS:
                with safe_attn_v3(model):
                    vrow = evaluate_enwik8(model, data, "valid", TRAIN_CTX, length=VALID_PREFIX)
                curve.append({"step": step, "valid_bpb": vrow["bpb"]})
                print(f"  [{fam:<11} | {step:>4}/{EN_SWEEP_STEPS}] valid_bpb={vrow['bpb']:.5f}", flush=True)
        bb = model.backbone
        sb = bb.state_bytes(4096) if isinstance(bb, CGMv3PlusSWAAdapter) else bb.state_bytes()
        out[fam] = {
            "inner": inner,
            "parameters": count,
            "state_bytes_4096": sb,
            "ms_per_step": sum(step_ms) / len(step_ms),
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
            "valid_bpb_1000": curve[-1]["valid_bpb"],
            "curve": curve,
            "wall_s": time.perf_counter() - t0,
        }
        del model, opt
        torch.cuda.empty_cache()
    del data, starts, offsets
    torch.cuda.empty_cache()
    return out


def run_litmus_a4() -> dict[str, Any]:
    print("\n=== Litmus 2: A4 L=128 (exp3 TRACK protocol, seed=0) ===", flush=True)
    sp = TASK_SPECS["A4"]
    heads = sp["assoc_heads"]  # 3 (W=48 -> 2 mem + 1 rot)
    with torch.device("meta"):
        p1 = sum(p.numel() for p in CGMv3SeqModel(sp["vocab"], sp["outputs"], sp["width"], 1, sp["layers"], heads).parameters())
        p2 = sum(p.numel() for p in CGMv3SeqModel(sp["vocab"], sp["outputs"], sp["width"], 2, sp["layers"], heads).parameters())
        inner = max(1, 1 + round((sp["budget"] - p1) / (p2 - p1)))
        cnt = sum(p.numel() for p in CGMv3SeqModel(sp["vocab"], sp["outputs"], sp["width"], inner, sp["layers"], heads).parameters())

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    t0 = time.monotonic()
    model = CGMv3SeqModel(sp["vocab"], sp["outputs"], sp["width"], inner, sp["layers"], heads).cuda()
    opt = make_adamw(model.parameters(), lr=sp["lr"], weight_decay=0.01)
    table = TRACK.multiplication("A4", "cuda")
    rng = torch.Generator(device="cuda").manual_seed(1_500_017)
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
    a128, _ = eval_tracking_per_sample(model, table, 128)
    print(f"  [CGM-v3 A4] params={cnt:,}, val_L32={best_val:.4f}, test_L128={a128:.4f}", flush=True)
    del model, opt, best_state
    torch.cuda.empty_cache()
    return {"params": cnt, "inner": inner, "val_L32": best_val, "test_L128": a128, "wall_s": time.monotonic() - t0}


def run_litmus_mqar() -> dict[str, Any]:
    print("\n=== Litmus 3: MQAR-256 (exp3 protocol, seed=0) ===", flush=True)
    sp = TASK_SPECS["MQAR-256"]
    heads = sp["assoc_heads"]  # 4 (W=64 -> 3 mem + 1 rot)
    with torch.device("meta"):
        p1 = sum(p.numel() for p in CGMv3SeqModel(sp["vocab"], sp["outputs"], sp["width"], 1, sp["layers"], heads).parameters())
        p2 = sum(p.numel() for p in CGMv3SeqModel(sp["vocab"], sp["outputs"], sp["width"], 2, sp["layers"], heads).parameters())
        inner = max(1, 1 + round((sp["budget"] - p1) / (p2 - p1)))
        cnt = sum(p.numel() for p in CGMv3SeqModel(sp["vocab"], sp["outputs"], sp["width"], inner, sp["layers"], heads).parameters())

    syn = SyntheticData("MQAR-256", "cuda")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    t0 = time.monotonic()
    model = CGMv3SeqModel(sp["vocab"], sp["outputs"], sp["width"], inner, sp["layers"], heads).cuda()
    weights = [p for p in model.parameters() if p.ndim >= 2]
    biases = [p for p in model.parameters() if p.ndim < 2]
    opt = make_adamw([{"params": weights}, {"params": biases, "weight_decay": 0.0}], lr=sp["lr"], weight_decay=0.01)
    epochs, batch, steps, warmup = 20, 64, 250, 1
    rng = generator(10000)
    best_val, best_state = -1.0, None
    for ep in range(epochs):
        factor = (ep + 1) / warmup if ep < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, epochs - warmup - 1)))
        for g in opt.param_groups:
            g["lr"] = sp["lr"] * factor
        model.train()
        for x, y, select in syn.batches("train", batch, rng, steps=steps):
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
            for x, y, select in syn.batches("valid", batch, vg, length=256):
                pred = model(x, select).argmax(-1)
                hit += int((pred == y).sum().item())
                tot += y.numel()
        vacc = hit / tot
        if (ep + 1) % 5 == 0 or ep == 0 or ep == epochs - 1:
            print(f"  [CGM-v3 MQAR ep {ep+1:>2}/{epochs}] valid_acc={vacc:.4f}", flush=True)
        if vacc >= best_val:
            best_val = vacc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    model.eval()
    tg = generator(30000)
    per_seq = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, y, select in syn.batches("test", batch, tg, length=512):
            pred = model(x, select).argmax(-1)
            per_seq.extend((pred == y).float().mean(dim=-1).cpu().tolist())
    test_acc = sum(per_seq) / len(per_seq)
    print(f"  [CGM-v3 MQAR-256] params={cnt:,}, val_L256={best_val:.4f}, test_L512={test_acc:.4f}", flush=True)
    del model, opt, best_state
    torch.cuda.empty_cache()
    return {"params": cnt, "inner": inner, "val_L256": best_val, "test_L512": test_acc, "wall_s": time.monotonic() - t0}


def run_litmus_chomsky(steps: int = 5000) -> dict[str, Any]:
    print(f"\n=== Litmus 4: Public Chomsky Parity & ModArith w/o Brackets (steps={steps}, seed=0, lr=3e-3) ===", flush=True)
    run_task_self_checks()
    results: dict[str, Any] = {}
    for task_idx, task in enumerate(("parity", "mod_arith_no_brackets")):
        cfg = CH_TASK_CFG[task]
        val_ds = build_fixed_eval_set(task, CH_N_VAL, cfg["train_range"], seed=10100 + task_idx)
        test_ds = build_fixed_eval_set(task, CH_N_TEST, cfg["test_range"], seed=202501 + task_idx)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        model = CGMv3SeqModel(cfg["vocab"], cfg["outputs"], 128, 256, 3, 8).cuda()
        params = sum(p.numel() for p in model.parameters())
        opt = make_adamw(model.parameters(), lr=3e-3, weight_decay=0.1)
        feeder = BatchSource(task, seed=50000 + task_idx)
        t0 = time.perf_counter()
        for step in range(steps):
            model.train()
            cur_lr = ch_cosine_lr(step, steps, 3e-3, min_lr=1e-6)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            xb, pb, yb = feeder.next_batch(CH_BATCH)
            bidx = torch.arange(xb.shape[0], device=xb.device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb, select=(bidx, pb)).float()
                loss = F.cross_entropy(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if (step + 1) % 1000 == 0 or (step + 1) == steps:
                vrow = ch_evaluate_dataset(model, val_ds, cfg["acc_rand"])
                print(f"  [CGM-v3 {task:<22} | {step+1:>4}/{steps}] loss={loss.item():.4f} id_val_scaled={vrow['scaled_acc']:.4f}", flush=True)
        id_final = ch_evaluate_dataset(model, val_ds, cfg["acc_rand"])
        ood_final = ch_evaluate_dataset(model, test_ds, cfg["acc_rand"], compute_buckets=True)
        print(f"  --> [CGM-v3 {task}] ID={id_final['scaled_acc']:.4f} OOD_L40..256={ood_final['scaled_acc']:.4f}", flush=True)
        results[task] = {
            "params": params,
            "steps": steps,
            "lr": 3e-3,
            "id_scaled": id_final["scaled_acc"],
            "ood_scaled": ood_final["scaled_acc"],
            "ood_raw": ood_final["raw_acc"],
            "length_buckets": ood_final["length_buckets"],
            "wall_s": time.perf_counter() - t0,
        }
        del model, opt, feeder
        torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chomsky-steps", type=int, default=5000)
    args = parser.parse_args()

    t_wall0 = time.monotonic()
    rt = setup_gpu("5070")
    cnt_b, sha_b = protected_snapshot()

    report: dict[str, Any] = {
        "experiment": "cgm_v3_litmus_screen",
        "status": "running",
        "runtime": rt,
        "protected_before": {"count": cnt_b, "sha256": sha_b},
        "references": {
            "enwik8_1000step_exp4": {"GDN-NegEig": 1.94962, "GDN-NegEig+SWA": 1.91723, "CGM-v2": 1.97132, "CGM-v2+SWA": 1.96865},
            "A4_exp3": {"GDN-NegEig": 0.0846, "CGM-v2": 0.9960},
            "MQAR_exp3": {"CGM-v1": 0.0204, "CGM-v2": 0.9944},
            "Chomsky_published_best3": {
                "DeltaNet_neg": {"parity": 0.982, "mod_wo": 0.915},
                "DeltaProduct_4_neg": {"parity": 0.982, "mod_wo": 0.893},
                "CGM_v2_s0": {"parity": 1.0000, "mod_wo": 0.3277},
            },
        },
        "gate0": verify_gate0(),
    }
    atomic_write_json(OUT, report)

    report["litmus_enwik8"] = run_litmus_enwik8()
    atomic_write_json(OUT, report)

    report["litmus_a4"] = run_litmus_a4()
    atomic_write_json(OUT, report)

    report["litmus_mqar"] = run_litmus_mqar()
    atomic_write_json(OUT, report)

    report["litmus_chomsky"] = run_litmus_chomsky(steps=args.chomsky_steps)

    cnt_a, sha_a = protected_snapshot()
    report["protected_after"] = {"count": cnt_a, "sha256": sha_a}
    report["protected_unchanged"] = (cnt_b == cnt_a and sha_b == sha_a)
    assert report["protected_unchanged"], "Protected snapshot changed!"
    report["status"] = "completed"
    report["total_wall_seconds"] = time.monotonic() - t_wall0
    atomic_write_json(OUT, report)
    print(f"\n[DONE] CGM v3 Litmus Screen completed in {report['total_wall_seconds']:.1f}s | protected_unchanged={report['protected_unchanged']}", flush=True)


if __name__ == "__main__":
    main()
