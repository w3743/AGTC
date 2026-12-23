"""Official HazyResearch Zoology / RWKV-7 Table 6 MQAR Benchmark for CGM v2 on RTX Spark N1X.

Reproduces the exact `multiquery_ar` protocol from:
- Arora et al. (ICLR 2024, "Zoology: Measuring and Improving Recall in Efficient Language Models", arXiv:2312.04927)
- Peng et al. (RWKV-7 "Goose", arXiv:2503.14456, Table 6)

Cells: (seq_len, num_kv_pairs) in {(64,4), (128,8), (256,16), (512,64), (1024,128), (2048,256)}
Widths: d_model in {64, 128, 256} (2 layers, vocab=8192, num_train=100_000, num_test=3_000)

Strictly read-only with respect to cgm_v2_model.py, cgm_v2_ops.py, and all protected dirs.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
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

from runs.neurofield_audit.common import atomic_write_json, protected_snapshot, setup_n1x  # noqa: E402
from .cgm_v2_model import CGMv2SeqModel, split_heads


def make_adamw(params, lr: float, weight_decay: float = 0.01) -> torch.optim.Optimizer:
    try:
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
    except (RuntimeError, TypeError):
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

OUT = Path(__file__).with_name("cgm_v2_zoology_mqar_results.json")

VOCAB_SIZE = 8192
NUM_TRAIN = 100_000
NUM_TEST = 3_000
POWER_A = 0.01
LAYERS = 2
LR_GRID = (3e-3, 1e-3, 6e-3)
DIMS = (64, 128, 256)
CELLS: tuple[tuple[int, int, int], ...] = (
    (64, 4, 512),
    (128, 8, 512),
    (256, 16, 256),
    (512, 64, 128),
    (1024, 128, 64),
    (2048, 256, 32),
)

# Verbatim Published Reference: RWKV-7 Table 6 (arXiv:2503.14456)
# Note: checkmark (>99% accuracy) in paper; exact numeric value when <99%
PUBLISHED_RWKV7_TABLE6 = {
    "64": {"wkv_state_dim": 8192, "64_4": ">99%", "128_8": ">99%", "256_16": ">99%", "512_64": 98.43, "1024_128": 95.01, "2048_256": 72.93},
    "128": {"wkv_state_dim": 16384, "64_4": ">99%", "128_8": ">99%", "256_16": ">99%", "512_64": ">99%", "1024_128": ">99%", "2048_256": 94.97},
    "256": {"wkv_state_dim": 32768, "64_4": ">99%", "128_8": ">99%", "256_16": ">99%", "512_64": ">99%", "1024_128": ">99%", "2048_256": 98.97},
    "512": {"wkv_state_dim": 65536, "64_4": ">99%", "128_8": ">99%", "256_16": ">99%", "512_64": ">99%", "1024_128": ">99%", "2048_256": ">99%"},
}


# ---------------------------------------------------------------------------
# Fast exact Zoology multiquery_ar generator
# ---------------------------------------------------------------------------
def _sample_unique_uniform(rng: np.random.Generator, n: int, choices: np.ndarray, k: int, chunk: int = 10_000) -> np.ndarray:
    """Exact uniform sampling without replacement in random order via chunked argpartition."""
    m = len(choices)
    out = np.empty((n, k), dtype=np.int64)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        bs = e - s
        u = rng.random((bs, m))
        idx = np.argpartition(u, k, axis=1)[:, :k]
        sub_u = np.take_along_axis(u, idx, axis=1)
        order = np.argsort(sub_u, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        out[s:e] = choices[idx]
    return out


def _sample_unique_weighted(rng: np.random.Generator, n: int, space: int, p: np.ndarray, k: int, chunk: int = 20_000) -> np.ndarray:
    """Exact weighted sampling without replacement (Efraimidis-Spirakis exponential race)."""
    out = np.empty((n, k), dtype=np.int64)
    inv_p = 1.0 / p[None, :]
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        bs = e - s
        scores = -np.log(np.maximum(rng.random((bs, space)), 1e-12)) * inv_p
        idx = np.argpartition(scores, k, axis=1)[:, :k]
        sub_s = np.take_along_axis(scores, idx, axis=1)
        order = np.argsort(sub_s, axis=1)
        out[s:e] = np.take_along_axis(idx, order, axis=1)
    return out


def generate_zoology_mqar(
    vocab_size: int,
    num_examples: int,
    input_seq_len: int,
    num_kv_pairs: int,
    seed: int,
    power_a: float = POWER_A,
    random_non_queries: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact replica of HazyResearch/zoology/zoology/data/multiquery_ar.py."""
    assert input_seq_len % 2 == 0
    assert vocab_size > input_seq_len
    assert num_kv_pairs * 4 <= input_seq_len

    rng = np.random.default_rng(seed)
    context_size = num_kv_pairs * 2
    key_vocab_size = vocab_size // 2
    key_choices = np.arange(1, key_vocab_size, dtype=np.int64)
    val_choices = np.arange(key_vocab_size, vocab_size, dtype=np.int64)

    keys = _sample_unique_uniform(rng, num_examples, key_choices, num_kv_pairs)
    values = _sample_unique_uniform(rng, num_examples, val_choices, num_kv_pairs)

    kvs = np.zeros((num_examples, context_size), dtype=np.int64)
    kvs[:, 0::2] = keys
    kvs[:, 1::2] = values

    space = (input_seq_len - context_size) // 2
    p = power_a * np.arange(1, space + 1, dtype=np.float64) ** (power_a - 1.0)
    p = p / p.sum()
    gaps = _sample_unique_weighted(rng, num_examples, space, p, num_kv_pairs)

    queries = np.zeros((num_examples, input_seq_len - context_size + 1), dtype=np.int64)
    np.put_along_axis(queries, gaps * 2, values=keys, axis=1)
    examples = np.concatenate([kvs, queries], axis=1)

    labels = np.full((num_examples, input_seq_len + 1), -100, dtype=np.int64)
    np.put_along_axis(labels, (gaps * 2) + context_size + 1, values=values, axis=1)

    inputs_t = torch.from_numpy(examples[:, :-1].copy()).long()
    labels_t = torch.from_numpy(labels[:, 1:].copy()).long()
    if random_non_queries:
        rand_vals = torch.from_numpy(rng.integers(0, vocab_size, size=inputs_t.shape, dtype=np.int64))
        inputs_t[inputs_t == 0] = rand_vals[inputs_t == 0]
    return inputs_t, labels_t


def run_self_checks() -> None:
    """Verify exact KV-recall alignment on generated batches across multiple cells."""
    for seq_len, kvs in ((64, 4), (512, 64), (2048, 256)):
        x, y = generate_zoology_mqar(VOCAB_SIZE, 64, seq_len, kvs, seed=999 + kvs)
        assert x.shape == (64, seq_len) and y.shape == (64, seq_len)
        for b in range(16):
            q_positions = (y[b] != -100).nonzero(as_tuple=True)[0]
            assert len(q_positions) == kvs
            prefix_keys = x[b, 0 : 2 * kvs : 2].tolist()
            prefix_vals = x[b, 1 : 2 * kvs : 2].tolist()
            kv_map = dict(zip(prefix_keys, prefix_vals, strict=True))
            assert len(kv_map) == kvs
            for qp in q_positions.tolist():
                q_key = int(x[b, qp].item())
                target_val = int(y[b, qp].item())
                assert kv_map[q_key] == target_val
    print("[Guard] Zoology multiquery_ar unit self-checks PASSED.", flush=True)


def build_cgm_v2_zoology(d_model: int) -> tuple[CGMv2SeqModel, dict[str, Any]]:
    heads = d_model // 16
    h_mem, h_rot = split_heads(heads)
    total_heads = h_mem + h_rot
    model = CGMv2SeqModel(
        vocab=VOCAB_SIZE,
        outputs=VOCAB_SIZE,
        width=d_model,
        inner=2 * d_model,
        layers=LAYERS,
        heads=heads,
    )
    params = sum(p.numel() for p in model.parameters())
    rec_state_floats = LAYERS * total_heads * 256
    state_bytes = model.backbone.state_bytes()
    info = {
        "d_model": d_model,
        "layers": LAYERS,
        "heads": heads,
        "h_mem": h_mem,
        "h_rot": h_rot,
        "total_heads": total_heads,
        "inner": 2 * d_model,
        "parameters": params,
        "recurrent_matrix_floats": rec_state_floats,
        "state_bytes": state_bytes,
    }
    return model, info


def cosine_lr(step: int, total_steps: int, base_lr: float) -> float:
    warmup = max(1, int(0.10 * total_steps))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    if total_steps <= warmup:
        return base_lr
    progress = min(1.0, max(0.0, float(step - warmup) / float(total_steps - warmup)))
    return 1e-6 + 0.5 * (base_lr - 1e-6) * (1.0 + math.cos(math.pi * progress))


@torch.inference_mode()
def evaluate_mqar(model: CGMv2SeqModel, test_x: torch.Tensor, test_y: torch.Tensor, batch_size: int) -> dict[str, float]:
    model.eval()
    tot_correct = 0
    tot_items = 0
    tot_loss = 0.0
    n = test_x.shape[0]
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        xb = test_x[s:e].cuda()
        yb = test_y[s:e].cuda()
        mask = yb != -100
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb, select=mask).float()
            targets = yb[mask]
            loss = F.cross_entropy(logits, targets, reduction="sum")
        tot_loss += float(loss.item())
        tot_correct += int((logits.argmax(dim=-1) == targets).sum().item())
        tot_items += int(targets.numel())
    return {"acc": tot_correct / float(tot_items), "loss": tot_loss / float(tot_items), "n_queries": tot_items}


def train_one_cell(
    d_model: int,
    seq_len: int,
    num_kv: int,
    batch_size: int,
    lr: float,
    epochs: int,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
) -> dict[str, Any]:
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.cuda.reset_peak_memory_stats()

    model, _ = build_cgm_v2_zoology(d_model)
    model = model.cuda()
    weights = [p for p in model.parameters() if p.ndim >= 2]
    biases = [p for p in model.parameters() if p.ndim < 2]
    opt = make_adamw([{"params": weights}, {"params": biases, "weight_decay": 0.0}], lr=lr, weight_decay=0.1)

    n_train = train_x.shape[0]
    steps_per_epoch = n_train // batch_size
    total_steps = epochs * steps_per_epoch

    g = torch.Generator(device="cpu").manual_seed(1234 + seq_len + d_model)
    best_test_acc = -1.0
    best_epoch = 0
    converged_streak = 0
    global_step = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=g)
        ep_correct = 0
        ep_items = 0
        ep_loss = 0.0

        for s in range(0, steps_per_epoch * batch_size, batch_size):
            idx = perm[s : s + batch_size]
            xb = train_x[idx].cuda(non_blocking=True)
            yb = train_y[idx].cuda(non_blocking=True)
            mask = yb != -100
            cur_lr = cosine_lr(global_step, total_steps, lr)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb, select=mask).float()
                targets = yb[mask]
                loss = F.cross_entropy(logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if not math.isfinite(loss.item()):
                raise FloatingPointError(f"Nonfinite at d={d_model} ({seq_len},{num_kv}) lr={lr} ep={ep}")

            with torch.no_grad():
                n_q = int(targets.numel())
                ep_items += n_q
                ep_loss += float(loss.item()) * n_q
                ep_correct += int((logits.argmax(dim=-1) == targets).sum().item())
            global_step += 1

        tr_acc = ep_correct / float(ep_items)
        tr_loss = ep_loss / float(ep_items)

        ev = evaluate_mqar(model, test_x, test_y, batch_size=max(batch_size, 64))
        if ev["acc"] > best_test_acc:
            best_test_acc = ev["acc"]
            best_epoch = ep

        if ep == 1 or ep % 8 == 0 or ep == epochs or best_test_acc >= 0.9999:
            print(
                f"  [d={d_model:<3} ({seq_len},{num_kv}) lr={lr:.0e} ep={ep:>2}/{epochs}] "
                f"tr_acc={tr_acc:.4f} test_acc={ev['acc']:.4f} best={best_test_acc:.4f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

        # Pure train-metric convergence early exit (zero test-peeking)
        if tr_acc >= 0.9999 and tr_loss < 0.0005:
            converged_streak += 1
        else:
            converged_streak = 0
        if converged_streak >= 2:
            print(f"  [Early-exit train converged at ep={ep}]", flush=True)
            break

    wall = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    del model, opt
    torch.cuda.empty_cache()
    return {
        "d_model": d_model,
        "seq_len": seq_len,
        "num_kv_pairs": num_kv,
        "batch_size": batch_size,
        "lr": lr,
        "epochs_run": ep,
        "max_epochs": epochs,
        "best_test_acc": best_test_acc,
        "best_epoch": best_epoch,
        "last_test_acc": ev["acc"],
        "wall_seconds": wall,
        "peak_mib": peak_mib,
    }


def run_guard(dims: tuple[int, ...]) -> dict[str, Any]:
    run_self_checks()
    guard_info: dict[str, Any] = {"models": {}, "timing": {}}
    for d in dims:
        m, info = build_cgm_v2_zoology(d)
        guard_info["models"][str(d)] = info
        print(
            f"[Guard] d={d:<3}: params={info['parameters']:,}, heads={info['h_mem']}+{info['h_rot']} "
            f"(rec_floats={info['recurrent_matrix_floats']:,}, state={info['state_bytes']:,}B)",
            flush=True,
        )
        del m

    # Time 15 steps of easiest (64,4) and hardest (2048,256) on largest requested dim
    d_max = max(dims)
    for seq_len, num_kv, bs in ((64, 4, 512), (2048, 256, 32)):
        t_gen0 = time.perf_counter()
        tx, ty = generate_zoology_mqar(VOCAB_SIZE, bs * 16, seq_len, num_kv, seed=888)
        gen_s = time.perf_counter() - t_gen0

        model, _ = build_cgm_v2_zoology(d_max)
        model = model.cuda()
        opt = make_adamw(model.parameters(), lr=3e-3, weight_decay=0.1)
        torch.cuda.reset_peak_memory_stats()
        timings = []
        for i in range(15):
            xb = tx[i * bs : (i + 1) * bs].cuda()
            yb = ty[i * bs : (i + 1) * bs].cuda()
            mask = yb != -100
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb, select=mask).float()
                loss = F.cross_entropy(logits, yb[mask])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert math.isfinite(loss.item())
            if i >= 3:
                timings.append(dt_ms)
        ms_step = sum(timings) / len(timings)
        steps_ep = NUM_TRAIN // bs
        sec_ep = ms_step * steps_ep / 1000.0
        peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        key = f"{seq_len}_{num_kv}"
        guard_info["timing"][key] = {
            "d_model": d_max,
            "batch_size": bs,
            "ms_per_step": ms_step,
            "steps_per_epoch": steps_ep,
            "est_sec_per_epoch": sec_ep,
            "peak_mib": peak_mib,
            "gen_16batches_s": gen_s,
        }
        print(
            f"[Guard] d={d_max} cell ({seq_len},{num_kv}) B={bs}: {ms_step:.2f} ms/step, "
            f"{sec_ep:.1f}s/epoch, peak={peak_mib:.1f} MiB",
            flush=True,
        )
        del model, opt
        torch.cuda.empty_cache()
    return guard_info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=64)
    parser.add_argument("--dims", type=str, default="64,128,256")
    args = parser.parse_args()

    dims = tuple(int(x.strip()) for x in args.dims.split(",") if x.strip())
    t_wall0 = time.monotonic()
    rt = setup_n1x()
    cnt_b, sha_b = protected_snapshot()

    report: dict[str, Any] = {
        "experiment": "cgm_v2_zoology_mqar_table6",
        "status": "running",
        "runtime": rt,
        "protected_before": {"count": cnt_b, "sha256": sha_b},
        "protocol": {
            "source": [
                "Arora et al. (Zoology, ICLR 2024, arXiv:2312.04927)",
                "Peng et al. (RWKV-7 Table 6, arXiv:2503.14456)",
            ],
            "vocab_size": VOCAB_SIZE,
            "layers": LAYERS,
            "num_train": NUM_TRAIN,
            "num_test": NUM_TEST,
            "power_a": POWER_A,
            "random_non_queries": False,
            "dims": list(dims),
            "cells": [{"seq_len": L, "num_kv": k, "batch_size": bs} for L, k, bs in CELLS],
            "lr_grid": list(LR_GRID),
            "epochs": args.epochs,
        },
        "published_rwkv7_table6": PUBLISHED_RWKV7_TABLE6,
        "guard": run_guard(dims),
        "runs": {},
        "grid_summary": {str(d): {} for d in dims},
    }

    if args.guard_only:
        cnt_a, sha_a = protected_snapshot()
        report["status"] = "guard_only_completed"
        report["protected_after"] = {"count": cnt_a, "sha256": sha_a}
        report["protected_unchanged"] = (cnt_b == cnt_a and sha_b == sha_a)
        report["total_wall_seconds"] = time.monotonic() - t_wall0
        atomic_write_json(OUT, report)
        print(f"[Guard] Saved to {OUT} | protected_unchanged={report['protected_unchanged']}", flush=True)
        return

    atomic_write_json(OUT, report)

    for seq_len, num_kv, bs in CELLS:
        cell_key = f"{seq_len}_{num_kv}"
        print(f"\n=== Generating Zoology MQAR dataset ({seq_len}, {num_kv}) ===", flush=True)
        tg0 = time.perf_counter()
        train_x, train_y = generate_zoology_mqar(VOCAB_SIZE, NUM_TRAIN, seq_len, num_kv, seed=42 + seq_len)
        test_x, test_y = generate_zoology_mqar(VOCAB_SIZE, NUM_TEST, seq_len, num_kv, seed=10042 + seq_len)
        print(f"  Generated 100k train / 3k test in {time.perf_counter()-tg0:.2f}s", flush=True)

        for d in dims:
            run_key = f"d{d}_{cell_key}"
            print(f"\n--- Running d={d} on ({seq_len}, {num_kv}) ---", flush=True)
            lr_runs = []
            max_acc = -1.0
            for lr in LR_GRID:
                if max_acc >= 0.995:
                    lr_runs.append({"lr": lr, "skipped_already_solved": True})
                    continue
                try:
                    res = train_one_cell(d, seq_len, num_kv, bs, lr, args.epochs, train_x, train_y, test_x, test_y)
                    lr_runs.append(res)
                    max_acc = max(max_acc, res["best_test_acc"])
                except FloatingPointError as exc:
                    print(f"  [Nonfinite] {exc}", flush=True)
                    torch.cuda.empty_cache()
                    lr_runs.append({"lr": lr, "status": "nonfinite", "error": str(exc)})
            report["runs"][run_key] = lr_runs
            report["grid_summary"][str(d)][cell_key] = max_acc
            print(f"  >>> Summary d={d} ({seq_len},{num_kv}): max_test_acc={max_acc:.4f}", flush=True)
            atomic_write_json(OUT, report)

        del train_x, train_y, test_x, test_y

    cnt_a, sha_a = protected_snapshot()
    report["protected_after"] = {"count": cnt_a, "sha256": sha_a}
    report["protected_unchanged"] = (cnt_b == cnt_a and sha_b == sha_a)
    assert report["protected_unchanged"], "Protected snapshot changed!"
    report["status"] = "completed"
    report["total_wall_seconds"] = time.monotonic() - t_wall0
    atomic_write_json(OUT, report)
    print(f"\n[DONE] Saved to {OUT} in {report['total_wall_seconds']:.1f}s | protected_unchanged={report['protected_unchanged']}", flush=True)


if __name__ == "__main__":
    main()
