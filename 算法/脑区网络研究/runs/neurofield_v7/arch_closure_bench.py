"""Final Architecture Closure Benchmark on Blackwell N1X (sm_121).

Head-to-head matched-budget comparison of:
  1. v7.20_ba2         : canonical b_a=2, use_surprise_gate=False, w0_bypass=0.0
  2. v7.30_ba4         : native b_a=4 Triton, use_surprise_gate=False, w0_bypass=0.0
  3. v7.30_ba4_surp_w0 : native b_a=4 Triton, use_surprise_gate=True,  w0_bypass=0.25 (continuous/LM)
                         or w0_bypass=0.0 (pure algorithmic memory sanity check)
"""

from __future__ import annotations

from itertools import islice
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
RESEARCH_ROOT = HERE.parents[1]
PUBLIC_DIR = RESEARCH_ROOT / "runs" / "axiomnet_public_suite_v1"
if str(RESEARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(RESEARCH_ROOT))
if str(PUBLIC_DIR) not in sys.path:
    sys.path.append(str(PUBLIC_DIR))

from runs.neurofield_v7 import orthobench_suite as obs  # noqa: E402
from runs.neurofield_v7.backbone import NeuroFieldV7Backbone  # noqa: E402
from runs.neurofield_v7.cel_core import CELLayer  # noqa: E402
from runs.neurofield_v7 import realworld_bench as rwb  # noqa: E402
from sequence_data import WikiData, generator as seq_gen  # noqa: E402

OUT_PATH = HERE / "arch_closure_results.json"

# Matched-budget geometries within +/-0.2% of official task budgets
GEOM_BA2 = dict(obs.GEOMETRY)
GEOM_BA4 = {
    obs.PARITY: (48, 126, 4, 1, 3, 2, 4, 1),
    obs.A4: (48, 133, 4, 1, 3, 2, 4, 1),
    obs.MQAR: (64, 193, 4, 1, 4, 2, 4, 1),
    obs.VISION: (64, 204, 4, 1, 4, 2, 4, 1),
    obs.ETT: (64, 72, 4, 1, 4, 2, 4, 1),
    obs.LUNAR: (48, 64, 2, 1, 3, 2, 4, 1),
}

CONFIGS = [
    ("v7.20_ba2", dict(b_a=2, use_surprise_gate=False, w0_bypass=0.0, geom=GEOM_BA2)),
    ("v7.30_ba4", dict(b_a=4, use_surprise_gate=False, w0_bypass=0.0, geom=GEOM_BA4)),
    ("v7.30_ba4_surp_w0", dict(b_a=4, use_surprise_gate=True, w0_bypass=0.25, geom=GEOM_BA4)),
]


def _flush_json(data: dict) -> None:
    OUT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Overload Multiplexing (J=8 physical slots tracking N=8,16,24,32 entities)
#    Using native CUDA Triton kernels (both b_a=2 and b_a=4)!
# ---------------------------------------------------------------------------
class OverloadCELNet(nn.Module):
    def __init__(self, b_a: int, use_surprise_gate: bool, vocab_keys: int = 64, n_vals: int = 8, width: int = 64, *, n_heads: int = 1):
        super().__init__()
        self.key_emb = nn.Embedding(vocab_keys, width)
        self.val_emb = nn.Embedding(n_vals + 1, width)
        self.pre_mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.cel = CELLayer(
            d_model=width,
            n_heads=n_heads,
            j_slots=8,
            a_lanes=2,
            b_a=b_a,
            m_a=4,
            k_props=1,
            tau=0.25,
            c_a=4.0,
            mode="S",
            route="K",
            eta_init_bias=-1.5,
            multi_scale_decay=True,
            sinkhorn_iters=6,
            slot_compete_write=True,
            use_surprise_gate=use_surprise_gate,
        )
        self.head = nn.Linear(width, n_vals)

    def forward(self, keys: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
        x = self.key_emb(keys) + self.val_emb(vals)
        x = x + self.pre_mlp(x)
        out, _, _ = self.cel(x, use_triton=True, return_aux=False, compute_aux_stats=False)
        return self.head(out[:, -1])


def make_overload_batch(B: int, n_ent: int, vocab_keys: int = 64, n_vals: int = 8, device: str = "cuda"):
    keys = torch.empty((B, n_ent + 1), dtype=torch.long, device=device)
    vals = torch.empty((B, n_ent + 1), dtype=torch.long, device=device)
    targs = torch.empty((B,), dtype=torch.long, device=device)
    for b in range(B):
        perm = torch.randperm(vocab_keys, device=device)[:n_ent]
        v = torch.randint(0, n_vals, (n_ent,), device=device)
        keys[b, :n_ent] = perm
        vals[b, :n_ent] = v
        pick = int(torch.randint(0, n_ent, (1,), device=device).item())
        keys[b, n_ent] = perm[pick]
        vals[b, n_ent] = n_vals
        targs[b] = v[pick]
    return keys, vals, targs


def bench_overload(device: str = "cuda") -> dict:
    print("\n=== [1/4] J=8 Overload Multiplexing (Native Triton) ===", flush=True)
    out = {}
    for label, cfg in CONFIGS:
        rows = {}
        ms_list = []
        for n_ent in (8, 16, 24, 32):
            torch.manual_seed(100 + n_ent)
            torch.cuda.manual_seed_all(100 + n_ent)
            net = OverloadCELNet(b_a=cfg["b_a"], use_surprise_gate=cfg["use_surprise_gate"]).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
            # Warmup 5 steps before timing
            for _ in range(5):
                k, v, y = make_overload_batch(48, n_ent, device=device)
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(net(k, v), y).backward()
                opt.step()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(350):
                k, v, y = make_overload_batch(48, n_ent, device=device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(k, v), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            torch.cuda.synchronize()
            ms_list.append((time.perf_counter() - t0) * 1000.0 / 350.0)

            net.eval()
            accs = []
            with torch.no_grad():
                for _ in range(16):
                    k, v, y = make_overload_batch(64, n_ent, device=device)
                    accs.append(float((net(k, v).argmax(dim=-1) == y).float().mean().item()))
            rows[f"N{n_ent}"] = round(float(np.mean(accs)), 4)
        rows["mean_triton_step_ms"] = round(float(np.mean(ms_list)), 3)
        rows["params"] = sum(p.numel() for p in net.parameters())
        out[label] = rows
        print(f"  {label:<20} | {rows}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 2. Continuous Tasks: ETTm1-H96 (s0) & Patch-CIFAR-10 (s0)
# ---------------------------------------------------------------------------
def _make_task_model(task: str, cfg: dict):
    w, inner, layers, heads, ha, a_lanes, m_a, k_props = cfg["geom"][task]
    core = NeuroFieldV7Backbone(
        width=w,
        inner=inner,
        layers=layers,
        heads=heads,
        assoc_heads=ha,
        d_h=16,
        a_lanes=a_lanes,
        b_a=cfg["b_a"],
        m_a=m_a,
        k_props=k_props,
        route="K",
        mode="S",
        tau=0.25,
        c_a=4.0,
        tau_route=0.75,
        tau_gate=1.0,
        sinkhorn_iters=6,
        eta_init_bias=-1.5,
        use_surprise_gate=cfg["use_surprise_gate"],
    )
    if task == obs.LUNAR:
        return obs.LanderPolicy(core)
    if task == obs.VISION:
        with patch.multiple(obs.vision, V5=obs.FAMILY, Backbone=lambda *_: core):
            model = obs.vision.Classifier(obs.FAMILY, w, inner)
    else:
        model = obs.v2.recipe.v3.public.make_model(obs.v2.recipe.v3.TASKS[task], "AxiomNet", w)
    model.backbone = obs.v1.SequenceAdapter(core)
    if cfg.get("local_w0"):
        core.set_local_w0_loss(True)
    return model


def bench_ettm1(dev: torch.device, configs=CONFIGS) -> dict:
    print("\n=== [2a/4] ETTm1-H96 (s0, Official Schedule + slow_prior_only) ===", flush=True)
    data = obs.train.open_data(obs.ETT, dev)
    sched = obs.train.schedule(obs.ETT, "full")
    lr = 0.0001
    res = {}
    for label, cfg in configs:
        obs.train.set_seed(0)
        torch.cuda.reset_peak_memory_stats()
        model = _make_task_model(obs.ETT, cfg).to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        state_b = model.backbone.core.state_bytes_per_layer()
        no_decay = [p for p in model.parameters() if p.ndim <= 1]
        decay = [p for p in model.parameters() if p.ndim > 1]
        opt = torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0.0}], lr=lr, weight_decay=0.01, fused=True)
        best_val = None
        best_state = None
        best_epoch = -1
        t0 = time.perf_counter()
        aux_w = cfg["w0_bypass"]
        history = []

        for epoch in range(sched.epochs):
            if sched.patience and epoch - best_epoch >= sched.patience:
                break
            model.train()
            rng = obs.train.generator(epoch)
            progress = (epoch - sched.warmup) / max(1, sched.epochs - sched.warmup - 1)
            factor = ((epoch + 1) / sched.warmup if epoch < sched.warmup else 0.05 + 0.95 * (1.0 + np.cos(np.pi * progress)) / 2.0)
            for group in opt.param_groups:
                group["lr"] = lr * float(factor)
            for xb, yb, _sel in data.batches("train", sched.batch, rng, steps=sched.steps):
                opt.zero_grad(set_to_none=True)
                with obs.v1.mixed_precision():
                    x_n, stats = model.revin.normalize(xb)
                    enc = model.input(x_n)
                    h_full, _ = model.backbone(enc)
                    pred = model.revin.denormalize(model.temporal(model.channel(model.norm(h_full)).transpose(1, 2)).transpose(1, 2), stats)
                    loss = F.mse_loss(pred.float(), yb)
                    if cfg.get("local_w0"):
                        loss = loss + cfg["local_w0"] * model.backbone.core.collect_local_w0_loss()
                    if aux_w > 0.0:
                        h_prior, _, _ = model.backbone.core(enc, slow_prior_only=True)
                        pred_p = model.revin.denormalize(model.temporal(model.channel(model.norm(h_prior)).transpose(1, 2)).transpose(1, 2), stats)
                        loss = loss + aux_w * F.mse_loss(pred_p.float(), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            val = obs.train.evaluate(model, data, obs.ETT, "valid", sched.batch)["mse"]
            if cfg.get("local_w0"):
                if not math.isfinite(val):
                    raise FloatingPointError(f"{label} ETTm1 validation MSE at epoch {epoch + 1}: {val}")
                history.append(dict(epoch=epoch + 1, valid_mse=val))
                print(f"  {label} | ETTm1 ep {epoch + 1}/{sched.epochs} | valid={val:.5f}", flush=True)
            if best_val is None or val < best_val:
                best_val = val
                best_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        torch.cuda.synchronize()
        elapsed = round(time.perf_counter() - t0, 2)
        peak_mib = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        detail = obs.train.final_metrics(model, data, obs.ETT, sched.batch)
        with torch.no_grad():
            xb_p, _, _ = next(iter(data.batches("test", 32, obs.train.generator(999))))
            xn_p, _ = model.revin.normalize(xb_p)
            enc_p = model.input(xn_p)
            _, _, tr = model.backbone.core(enc_p, model.backbone.core.initial(xb_p.shape[0], dev), None, trace=True)
        row = {
            "params": n_params,
            "state_bytes_per_layer": state_b,
            "clean_mse": round(float(detail["clean"]["mse"]), 5),
            "sensor_stress_mse": round(float(detail["sensor_stress"]["mse"]), 5),
            "score": round(float(obs.score_task(obs.ETT, {k: float(v["mse"]) for k, v in detail.items()})), 2),
            "mean_write_gate_g": round(float(tr.g_mean.mean().item()), 5),
            "mean_u_fallback": round(float(tr.u_mean.mean().item()), 5),
            "peak_mib": peak_mib,
            "elapsed_seconds": elapsed,
        }
        if cfg.get("local_w0"):
            row.update(history=history, selected_epoch=best_epoch, valid_best_mse=best_val)
        res[label] = row
        print(f"  {label:<20} | {row}", flush=True)
    return res


def bench_cifar(dev: torch.device, configs=CONFIGS) -> dict:
    print("\n=== [2b/4] Patch-CIFAR-10 (s0, Unified Loop + slow_prior_only) ===", flush=True)
    data = obs.v1.vision_data()
    vis = obs.vision
    res = {}
    for label, cfg in configs:
        obs.train.set_seed(0)
        torch.cuda.reset_peak_memory_stats()
        model = _make_task_model(obs.VISION, cfg).to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        state_b = model.backbone.core.state_bytes_per_layer()
        no_decay = [p for p in model.parameters() if p.ndim <= 1]
        decay = [p for p in model.parameters() if p.ndim > 1]
        opt = torch.optim.AdamW(
            [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=vis.LR,
            weight_decay=vis.DECAY,
            fused=True,
        )
        aux_w = cfg["w0_bypass"]
        t0 = time.perf_counter()
        history = []

        for epoch in range(vis.EPOCHS):
            model.train()
            lr_now = vis.LR * (1.0 + math.cos(math.pi * epoch / vis.EPOCHS)) / 2.0
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            losses = torch.zeros((), device=dev) if cfg.get("local_w0") else None
            for xb, yb in data.batches(0, epoch):
                opt.zero_grad(set_to_none=True)
                with obs.v1.mixed_precision():
                    enc = model.embed(xb)
                    h_full, _ = model.backbone(enc)
                    logits = model.head(h_full[:, -vis.TAIL :].mean(dim=1))
                    loss = F.cross_entropy(logits.float(), yb)
                    if cfg.get("local_w0"):
                        loss = loss + cfg["local_w0"] * model.backbone.core.collect_local_w0_loss()
                    if aux_w > 0.0:
                        h_prior, _, _ = model.backbone.core(enc, slow_prior_only=True)
                        logits_p = model.head(h_prior[:, -vis.TAIL :].mean(dim=1))
                        loss = loss + aux_w * F.cross_entropy(logits_p.float(), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if losses is not None:
                    losses += loss.detach()
            if losses is not None:
                value = losses.item()
                if not math.isfinite(value):
                    raise FloatingPointError(f"{label} Patch-CIFAR-10 training loss at epoch {epoch + 1}")
                history.append(dict(epoch=epoch + 1, sum_training_loss=value))
                print(f"  {label} | Patch-CIFAR-10 ep {epoch + 1}/{vis.EPOCHS}", flush=True)

        torch.cuda.synchronize()
        elapsed = round(time.perf_counter() - t0, 2)
        peak_mib = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)
        model.eval()
        hits = 0
        with torch.inference_mode(), obs.v1.mixed_precision():
            for xb, yb in zip(data.test.split(vis.BATCH), data.test_y.split(vis.BATCH), strict=True):
                hits += int((model(xb).argmax(-1) == yb).sum().item())
        top1 = hits / len(data.test_y)
        sc = obs.score_task(obs.VISION, {"top1": top1})
        row = {
            "params": n_params,
            "state_bytes_per_layer": state_b,
            "top1": round(top1, 4),
            "score": round(sc, 2),
            "peak_mib": peak_mib,
            "elapsed_seconds": elapsed,
        }
        if cfg.get("local_w0"):
            row["history"] = history
        res[label] = row
        print(f"  {label:<20} | {row}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 3. WikiText-2 Real Language Modeling (s0, ~300k matched params)
# ---------------------------------------------------------------------------
def _choose_wt2_inner(b_a: int, use_surprise_gate: bool) -> tuple[int, int]:
    spec = rwb.TASK_SPECS["WikiText-2"]
    best = None
    with torch.device("meta"):
        for inner in range(16, 420):
            core = NeuroFieldV7Backbone(
                width=rwb.WIDTH, inner=inner, layers=rwb.LAYERS, heads=1, assoc_heads=4,
                d_h=16, a_lanes=2, b_a=b_a, m_a=4, k_props=1,
                route="K", mode="S", tau=0.25, c_a=4.0, tau_route=0.75, tau_gate=1.0,
                sinkhorn_iters=6, eta_init_bias=-1.5, use_surprise_gate=use_surprise_gate,
            )
            mod = rwb.SeqClassifierLM(rwb.StreamAdapter(core), spec["vocab"], spec["outputs"])
            np_ = sum(p.numel() for p in mod.parameters())
            err = abs(np_ - rwb.TARGET_PARAMS)
            if best is None or err < best[0]:
                best = (err, inner, np_)
    return best[1], best[2]


def bench_wikitext2() -> dict:
    print("\n=== [3/4] WikiText-2 Real LM (s0, 12 ep x 250 steps, ~300k params) ===", flush=True)
    spec = rwb.TASK_SPECS["WikiText-2"]
    data = WikiData("cuda")
    res = {}
    for label, cfg in CONFIGS:
        inner, n_params = _choose_wt2_inner(cfg["b_a"], cfg["use_surprise_gate"])
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.cuda.reset_peak_memory_stats()

        core = NeuroFieldV7Backbone(
            width=rwb.WIDTH, inner=inner, layers=rwb.LAYERS, heads=1, assoc_heads=4,
            d_h=16, a_lanes=2, b_a=cfg["b_a"], m_a=4, k_props=1,
            route="K", mode="S", tau=0.25, c_a=4.0, tau_route=0.75, tau_gate=1.0,
            sinkhorn_iters=6, eta_init_bias=-1.5, use_surprise_gate=cfg["use_surprise_gate"],
        )
        state_b = core.state_bytes_per_layer() * rwb.LAYERS
        model = rwb.SeqClassifierLM(rwb.StreamAdapter(core), spec["vocab"], spec["outputs"]).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.01)

        best_bpb = float("inf")
        best_state = None
        aux_w = cfg["w0_bypass"]
        t0 = time.perf_counter()
        total_steps = 0

        for epoch in range(spec["epochs"]):
            model.train()
            if epoch < spec["warmup"]:
                factor = (epoch + 1) / spec["warmup"]
            else:
                progress = (epoch - spec["warmup"]) / max(1, spec["epochs"] - spec["warmup"] - 1)
                factor = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
            for pg in opt.param_groups:
                pg["lr"] = spec["lr"] * factor
            rng = seq_gen(epoch)
            batch_iter = data.batches("train", spec["batch"], rng, steps=spec["steps"])
            if spec["steps"] is not None:
                batch_iter = islice(batch_iter, spec["steps"])
            for x, y, select in batch_iter:
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    emb = model.input(x)
                    h, _ = model.backbone(emb)
                    if select is not None:
                        h = h[select]
                    logits = model.output(model.norm(h)).float()
                    loss = F.cross_entropy(logits.flatten(0, -2), y.flatten(), ignore_index=-100)
                    if aux_w > 0.0:
                        hp, _, _ = model.backbone.core(emb, slow_prior_only=True)
                        if select is not None:
                            hp = hp[select]
                        lp = model.output(model.norm(hp)).float()
                        loss = loss + aux_w * F.cross_entropy(lp.flatten(0, -2), y.flatten(), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total_steps += 1
            val = rwb.evaluate(model, data, "WikiText-2", "valid", spec["batch"])["bpb"]
            if val < best_bpb or best_state is None:
                best_bpb = val
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
        test_bpb = rwb.evaluate(model, data, "WikiText-2", "test", spec["batch"])["bpb"]
        row = {
            "params": n_params,
            "inner": inner,
            "total_state_bytes": state_b,
            "valid_best_bpb": round(best_bpb, 4),
            "test_bpb": round(test_bpb, 4),
            "ms_per_step": round(elapsed * 1000.0 / max(1, total_steps), 2),
            "peak_mib": round(peak_mib, 1),
            "elapsed_seconds": round(elapsed, 2),
        }
        res[label] = row
        print(f"  {label:<20} | {row}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 4. Algorithmic Memory Sanity Check (A4 s0, MQAR-256 s0, Parity s0..s2)
# ---------------------------------------------------------------------------
def bench_algorithmic(report: dict) -> dict:
    print("\n=== [4/4] Algorithmic Sanity Check (A4 s0, MQAR s0, Parity s0..s2) ===", flush=True)
    out = report.setdefault("part4_algorithmic", {})
    host, stamp = obs.runtime(), obs.source_stamp()
    orig_geom = dict(obs.GEOMETRY)
    orig_cache = obs.CACHE
    orig_task_model = obs.task_model

    for label, cfg in CONFIGS:
        if label in out and all(k in out[label] for k in ("A4_s0", "MQAR_s0", "Parity_mean")):
            print(f"  {label:<20} | CACHED {out[label]}", flush=True)
            continue
        tmp_cache = Path(f"/tmp/nfv7_closure_{label}")
        shutil.rmtree(tmp_cache, ignore_errors=True)
        obs.CACHE = tmp_cache
        obs.GEOMETRY.clear()
        obs.GEOMETRY.update(cfg["geom"])
        obs.task_model = lambda task, w, inner, l, h, ha, a, m, k, _cfg=cfg: _make_task_model(task, _cfg)
        obs.geometry.cache_clear()

        row = {}
        try:
            r_a4 = obs.trial(obs.A4, 0, host, stamp)
            row["A4_s0"] = round(obs.score_task(obs.A4, r_a4["test"]), 2)
            r_mq = obs.trial(obs.MQAR, 0, host, stamp)
            row["MQAR_s0"] = round(obs.score_task(obs.MQAR, r_mq["test"]), 2)
            p_scores = []
            for ps in (0, 1, 2):
                rp = obs.trial(obs.PARITY, ps, host, stamp)
                p_scores.append(round(obs.score_task(obs.PARITY, rp["test"]), 2))
            row["Parity_s012"] = p_scores
            row["Parity_mean"] = round(sum(p_scores) / 3.0, 2)
        finally:
            obs.CACHE = orig_cache
            obs.GEOMETRY.clear()
            obs.GEOMETRY.update(orig_geom)
            obs.task_model = orig_task_model
            obs.geometry.cache_clear()
        out[label] = row
        _flush_json(report)
        print(f"  {label:<20} | {row}", flush=True)
    return out


def main() -> None:
    torch.set_float32_matmul_precision("highest")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    dev = torch.device("cuda")
    t0 = time.perf_counter()

    if OUT_PATH.exists():
        report = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        report["device"] = torch.cuda.get_device_name(0)
    else:
        report = {
            "device": torch.cuda.get_device_name(0),
            "configs": {k: {"b_a": v["b_a"], "use_surprise_gate": v["use_surprise_gate"], "w0_bypass": v["w0_bypass"]} for k, v in CONFIGS},
        }
    if "part1_overload_triton" not in report:
        report["part1_overload_triton"] = bench_overload("cuda")
        _flush_json(report)

    if "part2_ettm1_s0" not in report:
        report["part2_ettm1_s0"] = bench_ettm1(dev)
        _flush_json(report)

    if "part2_cifar_s0" not in report:
        report["part2_cifar_s0"] = bench_cifar(dev)
        _flush_json(report)

    if "part3_wikitext2_s0" not in report:
        report["part3_wikitext2_s0"] = bench_wikitext2()
        _flush_json(report)

    bench_algorithmic(report)
    report["total_elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    _flush_json(report)
    print("\nWROTE:", OUT_PATH, flush=True)


if __name__ == "__main__":
    main()
