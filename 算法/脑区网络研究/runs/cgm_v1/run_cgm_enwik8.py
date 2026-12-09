"""Step 3: CGM v1 on strictly held-out enwik8 2.5M (3-LR sweep + 3 seeds x 3,000 steps).

Does NOT re-run any baselines; reads saved baseline results from:
  - runs/neurofield_audit/exp4_enwik8_fair_scaling_results.json
Note: exp4 baselines ran on RTX 5070 Ti (Windows); CGM runs on RTX Spark N1X (WSL2).
Both disable TF32 and share identical deterministic batch streams; wall-clock ms/step
are reported separately per GPU and NEVER compared across different GPUs.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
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
from torch.nn.attention import SDPBackend, sdpa_kernel

from runs.neurofield_audit.common import RESEARCH, atomic_write_json, protected_snapshot, setup_n1x  # noqa: E402
from runs.neurofield_audit.exp3_supplement import hierarchical_paired_bootstrap_bpb_ci  # noqa: E402
from runs.neurofield_audit.exp4_enwik8_fair_scaling import (  # noqa: E402
    EVAL_CTXS,
    EVAL_EVERY,
    FULL_STEPS,
    HEADS,
    LAYERS,
    LR_GRID,
    SEEDS,
    SWA_WINDOW,
    SWEEP_STEPS,
    TARGET_PARAMS,
    TRAIN_CTX,
    VALID_PREFIX,
    VOCAB,
    WIDTH,
    interpolate_curve,
    load_corpus,
    make_adamw,
)
from runs.neurofield_v7.frontier_v740_bench import autocast, choose_inner, lr_factor, param_count, set_lr  # noqa: E402
from runs.neurofield_v7.realworld_bench import Config, SeqClassifierLM  # noqa: E402
from runs.neurofield_v7.scale_v760_bench import BATCH, SPLITS, WARMUP, train_batch  # noqa: E402
from .cgm_model import CGMBackbone, CGMPlusSWAAdapter

OUT = Path(__file__).with_name("cgm_enwik8_results.json")
FAMILIES = ("CGM-SO4", "CGM-SO4+SWA")
CGM_HEADS = 8


class CGMBackboneAdapter(nn.Module):
    def __init__(self, config: Config, gauge_dim: int = 4, enable_observer: bool = True) -> None:
        super().__init__()
        self.width = config.width
        self.core = CGMBackbone(
            width=config.width,
            inner=config.inner,
            layers=config.depth,
            heads=config.heads,
            gauge_dim=gauge_dim,
            enable_observer=enable_observer,
        )

    def state_bytes(self) -> int:
        return self.core.state_bytes()

    def forward(self, x: torch.Tensor, reference: bool = False):
        y, _ = self.core(x, mode="lab_ref" if reference else "triton")
        return y, ()


def build_cgm_lm(family: str, inner: int, heads: int = CGM_HEADS) -> SeqClassifierLM:
    cfg = Config(WIDTH, LAYERS, inner, heads)
    if family == "CGM-SO4":
        adapter = CGMBackboneAdapter(cfg, gauge_dim=4, enable_observer=True)
    elif family == "CGM-SO4+SWA":
        adapter = CGMPlusSWAAdapter(cfg, swa_period=4, window=SWA_WINDOW, gauge_dim=4)
    else:
        raise ValueError(family)
    return SeqClassifierLM(adapter, VOCAB, VOCAB)


def safe_attn(model: nn.Module):
    if isinstance(getattr(model, "backbone", None), CGMPlusSWAAdapter):
        return sdpa_kernel([
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ])
    return nullcontext()


def model_state_bytes(model: SeqClassifierLM, context: int) -> int:
    bb = model.backbone
    if isinstance(bb, CGMPlusSWAAdapter):
        return bb.state_bytes(context)
    return bb.state_bytes()


def plan_2500k(families: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    configs = {}
    for fam in families:
        inner, count = choose_inner(lambda inn: build_cgm_lm(fam, inn, CGM_HEADS), TARGET_PARAMS)
        frac = (count - TARGET_PARAMS) / TARGET_PARAMS
        assert abs(frac) <= 0.005, f"{fam}: {count} vs {TARGET_PARAMS}"
        configs[fam] = {
            "family": fam,
            "target": TARGET_PARAMS,
            "width": WIDTH,
            "layers": LAYERS,
            "heads": CGM_HEADS,
            "inner": inner,
            "parameters": count,
            "target_error_fraction": frac,
        }
    return configs


def estimate_train_flops_per_step(family: str, cfg: dict[str, Any], batch: int = BATCH, T: int = TRAIN_CTX) -> int:
    with torch.device("meta"):
        model = build_cgm_lm(family, cfg["inner"], cfg["heads"])
    linear_macs = 0
    for m in model.modules():
        if isinstance(m, nn.Linear):
            linear_macs += batch * T * m.in_features * m.out_features

    W, L, H = cfg["width"], cfg["layers"], cfg["heads"]
    # Per CGM layer: pullback SO(4)^4 + KDA(16x16) + chunk observer (1/8 rate)
    cgm_macs_per_tok = H * (3 * 16 * 16 + 4 * 48) + (H * (3 * 256 + 24 * 16) // 8)
    extra_macs = 0
    if family == "CGM-SO4":
        extra_macs += L * batch * T * cgm_macs_per_tok
    elif family == "CGM-SO4+SWA":
        n_swa = sum(1 for i in range(L) if i % 4 == 3)
        n_cgm = L - n_swa
        w = min(SWA_WINDOW, T)
        swa_pairs = w * (T - w) + w * (w + 1) // 2
        extra_macs += n_swa * batch * (2 * swa_pairs * W)
        extra_macs += n_cgm * batch * T * cgm_macs_per_tok
    return int(6 * (linear_macs + extra_macs))


def run_step(model, opt, x, y, lr):
    opt.zero_grad(set_to_none=True)
    set_lr(opt, lr)
    with autocast():
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.detach()


@torch.inference_mode()
def evaluate_enwik8(model: SeqClassifierLM, data: torch.Tensor, split: str, context: int, length: int | None = None, return_per_window: bool = False) -> dict[str, Any]:
    model.eval()
    start, end = SPLITS[split]
    size = end - start if length is None else length
    batch = max(1, 8192 // context)
    windows = math.ceil(size / context)
    targets = data[start : start + size].long()
    inputs = F.pad(targets[:-1], (1, 0))
    padding = windows * context - size
    inputs = F.pad(inputs, (0, padding)).view(windows, context)
    targets = F.pad(targets, (0, padding), value=-100).view(windows, context)
    win_nll, win_cnt = [], []
    with safe_attn(model), autocast():
        for x_b, y_b in zip(inputs.split(batch), targets.split(batch), strict=True):
            lf = F.cross_entropy(model(x_b).flatten(0, 1), y_b.flatten(), reduction="none", ignore_index=-100).view_as(y_b)
            win_nll.extend(lf.sum(dim=1, dtype=torch.float64).cpu().tolist())
            win_cnt.extend((y_b != -100).sum(dim=1).cpu().tolist())
    bpb = sum(win_nll) / size / math.log(2.0)
    row: dict[str, Any] = {"bpb": bpb, "bytes": size, "windows": windows, "state_bytes": model_state_bytes(model, context)}
    if return_per_window:
        row["win_nll"] = win_nll
        row["win_cnt"] = win_cnt
    return row


def measure_guard(cfg: dict[str, Any], data: torch.Tensor, starts: torch.Tensor, offsets: torch.Tensor) -> dict[str, Any]:
    torch.manual_seed(0)
    model = build_cgm_lm(cfg["family"], cfg["inner"], cfg["heads"]).cuda()
    opt = make_adamw(model.parameters(), lr=1.5e-3, weight_decay=0.01)
    timings = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(13):
        x, y = train_batch(data, starts[i], offsets)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with safe_attn(model):
            loss = run_step(model, opt, x, y, 1.5e-3 * lr_factor(i, FULL_STEPS, WARMUP))
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        assert math.isfinite(loss.item()), f"Nonfinite guard loss in {cfg['family']}"
        if i >= 3:
            timings.append(ms)
    mean_ms = sum(timings) / len(timings)
    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    flops_step = estimate_train_flops_per_step(cfg["family"], cfg)
    del model, opt
    torch.cuda.empty_cache()
    return {
        "family": cfg["family"],
        "parameters": cfg["parameters"],
        "ms_per_step": mean_ms,
        "peak_mib": peak_mib,
        "flops_per_step": flops_step,
        "est_sweep_min": 3 * SWEEP_STEPS * mean_ms / 1000.0 / 60.0,
        "est_full_3seed_min": (FULL_STEPS - SWEEP_STEPS + 2 * FULL_STEPS) * mean_ms / 1000.0 / 60.0,
    }


def train_one_run(
    cfg: dict[str, Any],
    seed: int,
    lr: float,
    steps: int,
    data: torch.Tensor,
    starts: torch.Tensor,
    offsets: torch.Tensor,
    flops_per_step: int,
    eval_full_test: bool = False,
    schedule_total_steps: int | None = None,
    resume_state: dict[str, Any] | None = None,
    return_checkpoint: bool = False,
):
    sched_steps = schedule_total_steps or steps
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    model = build_cgm_lm(cfg["family"], cfg["inner"], cfg["heads"]).cuda()
    opt = make_adamw(model.parameters(), lr=lr, weight_decay=0.01)
    if resume_state is not None:
        model.load_state_dict({k: v.cuda() for k, v in resume_state["model_state"].items()})
        opt.load_state_dict(resume_state["opt_state"])
        start_step = resume_state["step"] + 1
        best_bpb = resume_state["best_bpb"]
        best_step = resume_state["best_step"]
        best_state = resume_state["best_state"]
        curve = list(resume_state["curve"])
        train_wall = resume_state["train_wall"]
    else:
        start_step = 1
        best_bpb, best_step, best_state = math.inf, 0, None
        curve = []
        train_wall = 0.0

    for step in range(start_step, steps + 1):
        model.train()
        x, y = train_batch(data, starts[step - 1], offsets)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with safe_attn(model):
            loss = run_step(model, opt, x, y, lr * lr_factor(step - 1, sched_steps, WARMUP))
        torch.cuda.synchronize()
        train_wall += time.perf_counter() - t0
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"{cfg['family']} s{seed} lr={lr} step={step} nonfinite")
        if step % EVAL_EVERY == 0 or step == steps:
            vrow = evaluate_enwik8(model, data, "valid", TRAIN_CTX, length=VALID_PREFIX)
            curve.append({
                "step": step,
                "tokens": step * BATCH * TRAIN_CTX,
                "cum_flops": step * flops_per_step,
                "cum_wall_seconds": train_wall,
                "valid_bpb": vrow["bpb"],
            })
            if vrow["bpb"] < best_bpb:
                best_bpb, best_step = vrow["bpb"], step
                if eval_full_test or return_checkpoint:
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [{cfg['family']:<14} | s{seed} | lr={lr:.0e} | {step:>4}/{steps}] valid_bpb={vrow['bpb']:.5f} ({train_wall:.1f}s)", flush=True)

    out: dict[str, Any] = {
        "family": cfg["family"],
        "seed": seed,
        "lr": lr,
        "steps": steps,
        "best_valid_step": best_step,
        "best_valid_bpb": best_bpb,
        "train_wall_seconds": train_wall,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "curve": curve,
    }
    if eval_full_test and best_state is not None:
        model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
        full_valid = evaluate_enwik8(model, data, "valid", TRAIN_CTX, length=None)
        test = {}
        for ctx in EVAL_CTXS:
            trow = evaluate_enwik8(model, data, "test", ctx, length=None if ctx == TRAIN_CTX else VALID_PREFIX, return_per_window=(ctx == TRAIN_CTX))
            test[str(ctx)] = trow
        out["full_5m_valid_bpb"] = full_valid["bpb"]
        out["test"] = test
    ckpt_bundle = None
    if return_checkpoint:
        ckpt_bundle = {
            "step": steps,
            "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "opt_state": opt.state_dict(),
            "best_bpb": best_bpb,
            "best_step": best_step,
            "best_state": best_state,
            "curve": curve,
            "train_wall": train_wall,
        }
    del model, opt, best_state
    torch.cuda.empty_cache()
    return (out, ckpt_bundle) if return_checkpoint else out


def seed_paired_bootstrap(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 2026) -> dict[str, Any]:
    S = min(len(a), len(b))
    d = np.array(a[:S], dtype=np.float64) - np.array(b[:S], dtype=np.float64)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard-only", action="store_true")
    parser.add_argument("--corpus-path", type=str, default=None)
    args = parser.parse_args()

    t_wall0 = time.monotonic()
    rt = setup_n1x()
    cnt_b, sha_b = protected_snapshot()

    exp4_path = RESEARCH / "runs" / "neurofield_audit" / "exp4_enwik8_fair_scaling_results.json"
    exp4 = json.loads(exp4_path.read_text(encoding="utf-8"))

    configs = plan_2500k(FAMILIES)
    raw, corpus_info = load_corpus(Path(args.corpus_path) if args.corpus_path else None)
    data = torch.frombuffer(raw, dtype=torch.uint8).cuda()
    offsets = torch.arange(TRAIN_CTX, device="cuda")

    rng0 = torch.Generator(device="cpu").manual_seed(0)
    starts_s0 = torch.randint(SPLITS["train"][0], SPLITS["train"][1] - TRAIN_CTX, (FULL_STEPS, BATCH), generator=rng0).cuda()

    report: dict[str, Any] = {
        "experiment": "cgm_v1_enwik8_2500k",
        "status": "running",
        "runtime": rt,
        "baseline_gpu_note": "Saved exp4 baselines ran on RTX 5070 Ti (Windows); CGM ran on RTX Spark N1X (WSL2). Compare bpb under identical TF32=off data stream; do NOT cross-compare ms/step across GPUs.",
        "protected_before": {"count": cnt_b, "sha256": sha_b},
        "configs": configs,
        "corpus": corpus_info,
        "guard": {},
        "lr_sweep": {},
        "best_lrs": {},
        "full_runs": {},
        "aligned_curves": {},
        "test_summary": {},
        "saved_exp4_test_summary": exp4["test_summary"],
        "within_cgm_hierarchical_bootstrap": {},
        "vs_saved_exp4_seed_bootstrap": {},
    }

    tot_est_min = 0.0
    for fam in FAMILIES:
        g = measure_guard(configs[fam], data, starts_s0, offsets)
        report["guard"][fam] = g
        tot_est_min += g["est_sweep_min"] + g["est_full_3seed_min"]
        print(
            f"[CGM Guard] {fam:<14} | {g['ms_per_step']:.1f} ms/step | {g['flops_per_step']/1e9:.2f} GFLOPs/step | "
            f"peak={g['peak_mib']:.1f} MiB | est_sweep+3seed={g['est_sweep_min']+g['est_full_3seed_min']:.1f} min",
            flush=True,
        )
    report["guard_total_est_minutes"] = tot_est_min

    if args.guard_only:
        cnt_a, sha_a = protected_snapshot()
        assert cnt_b == cnt_a and sha_b == sha_a
        report["protected_after"] = {"count": cnt_a, "sha256": sha_a}
        report["protected_unchanged"] = True
        report["status"] = "guard_only_completed"
        report["total_wall_seconds"] = round(time.monotonic() - t_wall0, 3)
        atomic_write_json(OUT, report)
        return

    # Stage 1: 3-LR sweep (seed=0, 1000 steps)
    s0_bundles: dict[str, dict[str, Any]] = {}
    for fam in FAMILIES:
        cfg = configs[fam]
        flops = report["guard"][fam]["flops_per_step"]
        report["lr_sweep"][fam] = []
        best_bundle, best_bpb = None, math.inf
        for lr in LR_GRID:
            res, bundle = train_one_run(
                cfg, seed=0, lr=lr, steps=SWEEP_STEPS, data=data, starts=starts_s0[:SWEEP_STEPS],
                offsets=offsets, flops_per_step=flops, eval_full_test=False,
                schedule_total_steps=FULL_STEPS, return_checkpoint=True,
            )
            report["lr_sweep"][fam].append(res)
            b_end = res["curve"][-1]["valid_bpb"]
            if b_end < best_bpb:
                best_bpb = b_end
                best_bundle = bundle
        best_rec = min(report["lr_sweep"][fam], key=lambda r: r["curve"][-1]["valid_bpb"])
        report["best_lrs"][fam] = best_rec["lr"]
        s0_bundles[fam] = best_bundle
        atomic_write_json(OUT, report)
        print(f"[CGM Sweep] {fam:<14} best_lr={best_rec['lr']:.0e} valid_bpb={best_rec['curve'][-1]['valid_bpb']:.5f}", flush=True)

    # Stage 2: 3 seeds x 3000 steps
    seed_starts = {0: starts_s0}
    for s in (1, 2):
        rng = torch.Generator(device="cpu").manual_seed(s)
        seed_starts[s] = torch.randint(SPLITS["train"][0], SPLITS["train"][1] - TRAIN_CTX, (FULL_STEPS, BATCH), generator=rng).cuda()

    raw_runs: dict[tuple[str, int], dict[str, Any]] = {}
    for fam in FAMILIES:
        cfg = configs[fam]
        flops = report["guard"][fam]["flops_per_step"]
        lr = report["best_lrs"][fam]
        report["full_runs"][fam] = []
        for s in SEEDS:
            res = train_one_run(
                cfg, seed=s, lr=lr, steps=FULL_STEPS, data=data, starts=seed_starts[s],
                offsets=offsets, flops_per_step=flops, eval_full_test=True,
                schedule_total_steps=FULL_STEPS,
                resume_state=s0_bundles.pop(fam) if s == 0 else None,
            )
            raw_runs[(fam, s)] = res
            compact = {k: v for k, v in res.items() if k != "test"}
            compact["test"] = {ctx: {kk: vv for kk, vv in row.items() if kk not in ("win_nll", "win_cnt")} for ctx, row in res["test"].items()}
            report["full_runs"][fam].append(compact)
        atomic_write_json(OUT, report)

    step_grid = [float(x) for x in range(EVAL_EVERY, FULL_STEPS + 1, EVAL_EVERY)]
    for fam in FAMILIES:
        curves = [raw_runs[(fam, s)]["curve"] for s in SEEDS]
        report["aligned_curves"][fam] = {
            "by_step": interpolate_curve(curves, "step", step_grid),
        }
        tsum = {}
        for ctx in EVAL_CTXS:
            vals = [raw_runs[(fam, s)]["test"][str(ctx)]["bpb"] for s in SEEDS]
            tsum[str(ctx)] = {
                "per_seed": vals,
                "mean": mean(vals),
                "std": stdev(vals),
                "state_bytes": raw_runs[(fam, 0)]["test"][str(ctx)]["state_bytes"],
            }
        fvals = [raw_runs[(fam, s)]["full_5m_valid_bpb"] for s in SEEDS]
        tsum["full_5m_valid"] = {"per_seed": fvals, "mean": mean(fvals), "std": stdev(fvals)}
        report["test_summary"][fam] = tsum

    # Within-CGM hierarchical paired bootstrap (CGM-SO4+SWA vs CGM-SO4)
    nll_swa = [np.array(raw_runs[("CGM-SO4+SWA", s)]["test"][str(TRAIN_CTX)]["win_nll"], dtype=np.float64) for s in SEEDS]
    cnt_swa = [np.array(raw_runs[("CGM-SO4+SWA", s)]["test"][str(TRAIN_CTX)]["win_cnt"], dtype=np.float64) for s in SEEDS]
    nll_so4 = [np.array(raw_runs[("CGM-SO4", s)]["test"][str(TRAIN_CTX)]["win_nll"], dtype=np.float64) for s in SEEDS]
    cnt_so4 = [np.array(raw_runs[("CGM-SO4", s)]["test"][str(TRAIN_CTX)]["win_cnt"], dtype=np.float64) for s in SEEDS]
    report["within_cgm_hierarchical_bootstrap"]["CGM-SO4+SWA_vs_CGM-SO4"] = hierarchical_paired_bootstrap_bpb_ci(
        nll_swa, cnt_swa, nll_so4, cnt_so4
    )

    # Seed-level comparisons vs saved exp4 baselines (T=512 and T=4096)
    for fam in FAMILIES:
        report["vs_saved_exp4_seed_bootstrap"][fam] = {}
        for base_fam, base_row in exp4["test_summary"].items():
            report["vs_saved_exp4_seed_bootstrap"][fam][base_fam] = {
                str(ctx): seed_paired_bootstrap(report["test_summary"][fam][str(ctx)]["per_seed"], base_row[str(ctx)]["per_seed"])
                for ctx in (512, 4096)
            }

    cnt_a, sha_a = protected_snapshot()
    assert cnt_b == cnt_a and sha_b == sha_a
    report["protected_after"] = {"count": cnt_a, "sha256": sha_a}
    report["protected_unchanged"] = True
    report["status"] = "completed"
    report["total_wall_seconds"] = round(time.monotonic() - t_wall0, 3)
    atomic_write_json(OUT, report)
    print("CGM ENWIK8 COMPLETED:", OUT, f"wall={report['total_wall_seconds']}s")


if __name__ == "__main__":
    main()
