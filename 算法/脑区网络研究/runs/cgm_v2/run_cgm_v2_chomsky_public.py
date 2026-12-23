"""Official Chomsky Hierarchy Formal Language Benchmark for CGM v2 on RTX 5070 Ti.

Matches the exact task definitions, training lengths (L in [3, 40]), test lengths
(8,192 sequences uniformly sampled in [40, 256]), and Scaled Accuracy metric from:
- Delétang et al. (ICLR 2023)
- Grazzi et al. (ICLR 2025, arXiv:2411.12537, Tables 3 & 5)
- Siems et al. (DeltaProduct, NeurIPS 2025, arXiv:2502.10297, Table 2 & App. C.2)

Evaluates CGM-v2 directly without modifying cgm_v2_model.py, cgm_v2_ops.py, or
any protected directory. Never runs locally; execute remotely on RTX 5070 Ti.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import math
from pathlib import Path
from statistics import mean, median, stdev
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

from runs.neurofield_audit.common import atomic_write_json, protected_snapshot, setup_gpu  # noqa: E402
from runs.neurofield_audit.exp3_supplement import make_adamw  # noqa: E402
from .cgm_v2_model import CGMv2SeqModel, split_heads

OUT = Path(__file__).with_name("cgm_v2_chomsky_public_results.json")

# ---------------------------------------------------------------------------
# Verbatim Published SOTA Constants
# Source: DeltaProduct (arXiv:2502.10297 Table 2) & Grazzi et al. (arXiv:2411.12537 Tables 3 & 5)
# Metric: Best of 3 runs (Scaled Accuracy: 1.0 = perfect, 0.0 = random guessing)
# Grazzi median +/- MAD provided in parentheses where published.
# ---------------------------------------------------------------------------
PUBLISHED_CHOMSKY_BASELINES: list[dict[str, Any]] = [
    {"model": "Transformer", "source": "Grazzi ICLR25 / DeltaProduct", "parity_best": 0.022, "mod_wo_best": 0.031, "mod_w_best": 0.067, "avg_best": 0.040, "grazzi_median_mad": {"parity": "0.003 ± 0.013", "mod_wo": "0.018 ± 0.009", "mod_w": "0.064 ± 0.003"}},
    {"model": "mLSTM", "source": "Grazzi ICLR25 / DeltaProduct", "parity_best": 0.087, "mod_wo_best": 0.040, "mod_w_best": 0.114, "avg_best": 0.080, "grazzi_median_mad": {"parity": "0.018 ± 0.035", "mod_wo": "0.027 ± 0.013", "mod_w": "0.114 ± 0.000"}},
    {"model": "sLSTM", "source": "Grazzi ICLR25 / DeltaProduct", "parity_best": 1.000, "mod_wo_best": 0.787, "mod_w_best": 0.178, "avg_best": 0.655, "grazzi_median_mad": {"parity": "1.000 ± 0.000", "mod_wo": "0.124 ± 0.000", "mod_w": "0.163 ± 0.015"}},
    {"model": "Mamba [0,1]", "source": "Grazzi ICLR25 / DeltaProduct", "parity_best": 0.000, "mod_wo_best": 0.095, "mod_w_best": 0.123, "avg_best": 0.073, "grazzi_median_mad": {"parity": "0.000 ± 0.000", "mod_wo": "0.066 ± 0.029", "mod_w": "0.116 ± 0.007"}},
    {"model": "Mamba [-1,1]", "source": "Grazzi ICLR25 / DeltaProduct", "parity_best": 1.000, "mod_wo_best": 0.241, "mod_w_best": 0.116, "avg_best": 0.452, "grazzi_median_mad": {"parity": "1.000 ± 0.000", "mod_wo": "0.214 ± 0.027", "mod_w": "0.098 ± 0.009"}},
    {"model": "DeltaNet [0,1]", "source": "DeltaProduct Table 2 (Grazzi Table 3)", "parity_best": 0.233, "mod_wo_best": 0.302, "mod_w_best": 0.253, "avg_best": 0.263, "grazzi_best": {"parity": 0.017, "mod_wo": 0.314, "mod_w": 0.194}, "grazzi_median_mad": {"parity": "0.010 ± 0.005", "mod_wo": "0.214 ± 0.056", "mod_w": "0.162 ± 0.018"}},
    {"model": "DeltaProduct_2 [0,1]", "source": "DeltaProduct Table 2", "parity_best": 0.264, "mod_wo_best": 0.402, "mod_w_best": 0.249, "avg_best": 0.305},
    {"model": "DeltaProduct_3 [0,1]", "source": "DeltaProduct Table 2", "parity_best": 0.285, "mod_wo_best": 0.402, "mod_w_best": 0.288, "avg_best": 0.325},
    {"model": "DeltaProduct_4 [0,1]", "source": "DeltaProduct Table 2", "parity_best": 0.295, "mod_wo_best": 0.369, "mod_w_best": 0.288, "avg_best": 0.317},
    {"model": "DeltaNet [-1,1]", "source": "DeltaProduct Table 2 (Grazzi Table 3)", "parity_best": 0.982, "mod_wo_best": 0.915, "mod_w_best": 0.281, "avg_best": 0.726, "grazzi_best": {"parity": 1.000, "mod_wo": 0.971, "mod_w": 0.260}, "grazzi_median_mad": {"parity": "0.999 ± 0.006", "mod_wo": "0.826 ± 0.146", "mod_w": "0.227 ± 0.011"}},
    {"model": "DeltaProduct_2 [-1,1]", "source": "DeltaProduct Table 2", "parity_best": 0.896, "mod_wo_best": 0.887, "mod_w_best": 0.329, "avg_best": 0.704},
    {"model": "DeltaProduct_3 [-1,1]", "source": "DeltaProduct Table 2", "parity_best": 0.932, "mod_wo_best": 0.736, "mod_w_best": 0.330, "avg_best": 0.666},
    {"model": "DeltaProduct_4 [-1,1]", "source": "DeltaProduct Table 2", "parity_best": 0.982, "mod_wo_best": 0.893, "mod_w_best": 0.342, "avg_best": 0.739},
]

TASK_CFG = {
    "parity": {
        "vocab": 3,   # 0, 1, 2=[PAD]
        "outputs": 2,
        "acc_rand": 0.5,
        "grad_clip": 1.0,
        "train_range": (3, 40),
        "test_range": (40, 256),
    },
    "mod_arith_no_brackets": {
        "vocab": 10,  # 0..4, 5='+', 6='-', 7='*', 8='=', 9=[PAD]
        "outputs": 5,
        "acc_rand": 0.2,
        "grad_clip": 1.0,
        "train_range": (3, 39),   # odd expr lengths -> total with '=' is 4..40
        "test_range": (41, 255),  # odd expr lengths -> total with '=' is 42..256
    },
    "mod_arith_brackets": {
        "vocab": 12,  # 0..4, 5='+', 6='-', 7='*', 8='(', 9=')', 10='=', 11=[PAD]
        "outputs": 5,
        "acc_rand": 0.2,
        "grad_clip": 1.0,
        "train_range": (3, 39),   # expr length + '=' -> total 4..40
        "test_range": (40, 255),  # expr length + '=' -> total 41..256
    },
}

ALL_TASKS = ("parity", "mod_arith_no_brackets", "mod_arith_brackets")
WIDTH = 128
INNER = 256
LAYERS = 3
HEADS = 8
BATCH_SIZE = 1024
LR_GRID = (5e-4, 1.5e-3, 3.0e-3)
SWEEP_STEPS = 1000
N_TEST = 8192
N_VAL = 2048
EVAL_BATCH = 256
MODULUS = 5


# ---------------------------------------------------------------------------
# Fast exact task generators & unit tests
# ---------------------------------------------------------------------------
def _eval_no_brackets_row(tokens: np.ndarray, expr_len: int, mod: int = MODULUS) -> int:
    """Evaluate alternating [d0, op1, d1, op2, ..., d_k] mod `mod` with `*` before `+/-`."""
    acc = 0
    pending_sign = 1
    term = int(tokens[0])
    for j in range(1, expr_len, 2):
        op = int(tokens[j])      # 5='+', 6='-', 7='*'
        val = int(tokens[j + 1])
        if op == 7:
            term = (term * val) % mod
        else:
            acc = (acc + pending_sign * term) % mod
            pending_sign = 1 if op == 5 else -1
            term = val
    acc = (acc + pending_sign * term) % mod
    return int(acc % mod)


def _eval_no_brackets_batch(tokens: np.ndarray, lengths: np.ndarray, max_len: int, mod: int = MODULUS) -> np.ndarray:
    """Vectorized exact precedence evaluator for odd expression lengths `lengths`."""
    B = tokens.shape[0]
    acc = np.zeros(B, dtype=np.int64)
    sign = np.ones(B, dtype=np.int64)
    term = tokens[:, 0].astype(np.int64)
    for j in range(1, max_len, 2):
        active = j < lengths
        if not np.any(active):
            break
        op = tokens[active, j]
        val = tokens[active, j + 1].astype(np.int64)
        is_mul = op == 7
        is_add = op == 5
        t_act = term[active]
        a_act = acc[active]
        s_act = sign[active]
        term[active] = np.where(is_mul, (t_act * val) % mod, val)
        acc[active] = np.where(is_mul, a_act, (a_act + s_act * t_act) % mod)
        sign[active] = np.where(is_mul, s_act, np.where(is_add, 1, -1))
    return (acc + sign * term) % mod


def _gen_bracket_expr_ints(rng: np.random.Generator, length: int, mod: int = MODULUS) -> tuple[list[int], int]:
    """DeepMind exact recursive grammar returning integer token IDs (no string overhead).
    Vocab: 0..4 digits, 5='+', 6='-', 7='*', 8='(', 9=')', 10='=', 11=[PAD].
    """
    if length == 1:
        d = int(rng.integers(0, mod))
        return [d], d
    if length == 2:
        d = int(rng.integers(0, mod))
        return [6, d], (-d) % mod
    if length == 3:
        d = int(rng.integers(0, mod))
        return [8, d, 9], d % mod
    if length == 4:
        d = int(rng.integers(0, mod))
        return [8, 6, d, 9], (-d) % mod
    left_len = int(rng.integers(1, length - 3))
    right_len = length - (left_len + 3)
    l_seq, l_val = _gen_bracket_expr_ints(rng, left_len, mod)
    r_seq, r_val = _gen_bracket_expr_ints(rng, right_len, mod)
    op = int(rng.integers(0, 3))
    if op == 0:
        return [8] + l_seq + [5] + r_seq + [9], (l_val + r_val) % mod
    if op == 1:
        return [8] + l_seq + [6] + r_seq + [9], (l_val - r_val) % mod
    return [8] + l_seq + [7] + r_seq + [9], (l_val * r_val) % mod


def _tokenize_expr(expr: str, with_brackets: bool) -> list[int]:
    cmap = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "+": 5, "-": 6, "*": 7}
    if with_brackets:
        cmap.update({"(": 8, ")": 9, "=": 10})
    else:
        cmap["="] = 8
    return [cmap[ch] for ch in expr]


def _eval_tokenized_with_brackets(seq: list[int], mod: int = MODULUS) -> int:
    # Convert token list back to python arithmetic expression for unit test verification only
    rmap = {0: "0", 1: "1", 2: "2", 3: "3", 4: "4", 5: "+", 6: "-", 7: "*", 8: "(", 9: ")"}
    s = "".join(rmap[t] for t in seq)
    return eval(s, {"__builtins__": {}}, {}) % mod


def run_task_self_checks() -> None:
    # 1. Parity checks
    assert sum([1, 0, 1, 0, 1, 0, 0]) % 2 == 1
    assert sum([0, 1, 1, 1, 1]) % 2 == 0

    # 2. Mod arith without brackets (Grazzi E.1.2 & DeltaProduct C.2 exact examples)
    ex1 = _tokenize_expr("2-3-3*2", with_brackets=False)
    r1 = _eval_no_brackets_batch(np.array([ex1], dtype=np.int64), np.array([len(ex1)]), len(ex1))[0]
    assert r1 == 3, f"Expected 3 for 2-3-3*2, got {r1}"
    ex2 = _tokenize_expr("2+1-2*2-3", with_brackets=False)
    r2 = _eval_no_brackets_batch(np.array([ex2], dtype=np.int64), np.array([len(ex2)]), len(ex2))[0]
    assert r2 == 1, f"Expected 1 for 2+1-2*2-3, got {r2}"

    # 3. Mod arith with brackets (Grazzi E.1.2 & DeltaProduct C.2 exact examples)
    b1 = _eval_tokenized_with_brackets(_tokenize_expr("((((3+3)+-1)+-2)-((3-(-3))+((1)+4)))", True))
    assert b1 == 2, f"Expected 2, got {b1}"
    b2 = _eval_tokenized_with_brackets(_tokenize_expr("((1-(-2))+((4)+3))", True))
    assert b2 == 0, f"Expected 0, got {b2}"

    # 4. Verify recursive generator matches exact string evaluator on 64 random lengths
    rng = np.random.default_rng(12345)
    for L in (3, 4, 7, 15, 29, 39, 128, 255):
        seq, val = _gen_bracket_expr_ints(rng, L)
        assert len(seq) == L, f"Expected len {L}, got {len(seq)}"
        ref = _eval_tokenized_with_brackets(seq)
        assert val == ref, f"Bracket generator mismatch: {val} vs {ref}"


def sample_batch_np(
    task: str,
    rng: np.random.Generator,
    batch_size: int,
    min_len: int,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (x[B, T], eval_pos[B], targets[B]) for `parity` or `mod_arith_no_brackets`."""
    if task == "parity":
        pad_id = 2
        T = max_len
        lengths = rng.integers(min_len, max_len + 1, size=batch_size, dtype=np.int64)
        bits = rng.integers(0, 2, size=(batch_size, T), dtype=np.int64)
        pos = np.arange(T)[None, :]
        mask = pos < lengths[:, None]
        x = np.where(mask, bits, pad_id)
        y = (bits * mask).sum(axis=1) % 2
        eval_pos = lengths - 1
        return x, eval_pos, y

    if task == "mod_arith_no_brackets":
        eq_id, pad_id = 8, 9
        T = max_len + 1
        # Sample odd lengths in [min_len, max_len]
        num_choices = (max_len - min_len) // 2 + 1
        lengths = min_len + 2 * rng.integers(0, num_choices, size=batch_size, dtype=np.int64)
        x = np.full((batch_size, T), pad_id, dtype=np.int64)
        digits = rng.integers(0, MODULUS, size=(batch_size, max_len), dtype=np.int64)
        ops = rng.integers(5, 8, size=(batch_size, max_len), dtype=np.int64)
        raw = np.empty((batch_size, max_len), dtype=np.int64)
        raw[:, 0::2] = digits[:, 0::2]
        raw[:, 1::2] = ops[:, 1::2]
        pos = np.arange(max_len)[None, :]
        mask = pos < lengths[:, None]
        x[:, :max_len] = np.where(mask, raw, pad_id)
        x[np.arange(batch_size), lengths] = eq_id
        y = _eval_no_brackets_batch(raw, lengths, max_len, MODULUS)
        eval_pos = lengths  # '=' position
        return x, eval_pos, y

    raise ValueError(f"Use pool/batch builder for {task}")


def build_brackets_dataset(
    rng: np.random.Generator,
    n_samples: int,
    min_len: int,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pre-generate `n_samples` bracket modular-arithmetic sequences as padded uint8/int64 arrays."""
    eq_id, pad_id = 10, 11
    T = max_len + 1
    x = np.full((n_samples, T), pad_id, dtype=np.uint8)
    eval_pos = np.empty(n_samples, dtype=np.int64)
    y = np.empty(n_samples, dtype=np.int64)
    lengths = rng.integers(min_len, max_len + 1, size=n_samples, dtype=np.int64)
    for i in range(n_samples):
        L = int(lengths[i])
        seq, val = _gen_bracket_expr_ints(rng, L, MODULUS)
        x[i, :L] = seq
        x[i, L] = eq_id
        eval_pos[i] = L
        y[i] = val
    return x, eval_pos, y


class BatchSource:
    """Fast GPU/CPU batch feeder: direct NumPy for parity/no_brackets, rolling pool for brackets."""

    def __init__(self, task: str, seed: int, pool_size: int = 200_000) -> None:
        self.task = task
        self.rng = np.random.default_rng(seed)
        self.min_len, self.max_len = TASK_CFG[task]["train_range"]
        self.pool_size = pool_size
        self._pool_x: torch.Tensor | None = None
        self._pool_pos: torch.Tensor | None = None
        self._pool_y: torch.Tensor | None = None
        self._cursor = 0
        if task == "mod_arith_brackets":
            self._refill_pool()

    def _refill_pool(self) -> None:
        x_np, pos_np, y_np = build_brackets_dataset(self.rng, self.pool_size, self.min_len, self.max_len)
        perm = self.rng.permutation(self.pool_size)
        self._pool_x = torch.from_numpy(x_np[perm]).long().pin_memory()
        self._pool_pos = torch.from_numpy(pos_np[perm]).long().pin_memory()
        self._pool_y = torch.from_numpy(y_np[perm]).long().pin_memory()
        self._cursor = 0

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.task == "mod_arith_brackets":
            assert self._pool_x is not None
            if self._cursor + batch_size > self.pool_size:
                self._refill_pool()
            s, e = self._cursor, self._cursor + batch_size
            self._cursor = e
            return (
                self._pool_x[s:e].cuda(non_blocking=True),
                self._pool_pos[s:e].cuda(non_blocking=True),
                self._pool_y[s:e].cuda(non_blocking=True),
            )
        x_np, pos_np, y_np = sample_batch_np(self.task, self.rng, batch_size, self.min_len, self.max_len)
        return (
            torch.from_numpy(x_np).long().cuda(),
            torch.from_numpy(pos_np).long().cuda(),
            torch.from_numpy(y_np).long().cuda(),
        )


def build_fixed_eval_set(task: str, n_samples: int, split_range: tuple[int, int], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    min_l, max_l = split_range
    if task == "mod_arith_brackets":
        x_np, pos_np, y_np = build_brackets_dataset(rng, n_samples, min_l, max_l)
    else:
        x_np, pos_np, y_np = sample_batch_np(task, rng, n_samples, min_l, max_l)
    return {
        "x": torch.from_numpy(x_np).long(),
        "pos": torch.from_numpy(pos_np).long(),
        "y": torch.from_numpy(y_np).long(),
        "lengths": pos_np.copy(),
    }


def cosine_lr(step: int, total_steps: int, base_lr: float, min_lr: float = 1e-6) -> float:
    warmup = max(1, int(0.10 * total_steps))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    if total_steps <= warmup:
        return base_lr
    progress = float(step - warmup) / float(total_steps - warmup)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_model(task: str) -> CGMv2SeqModel:
    cfg = TASK_CFG[task]
    return CGMv2SeqModel(
        vocab=cfg["vocab"],
        outputs=cfg["outputs"],
        width=WIDTH,
        inner=INNER,
        layers=LAYERS,
        heads=HEADS,
    )


def scale_accuracy(raw_acc: float, acc_rand: float) -> tuple[float, float]:
    raw_scaled = (raw_acc - acc_rand) / (1.0 - acc_rand)
    return max(0.0, raw_scaled), raw_scaled


@torch.inference_mode()
def evaluate_dataset(model: CGMv2SeqModel, ds: dict[str, Any], acc_rand: float, compute_buckets: bool = False) -> dict[str, Any]:
    model.eval()
    x_all, pos_all, y_all = ds["x"], ds["pos"], ds["y"]
    n = x_all.shape[0]
    preds_list = []
    tot_loss = 0.0
    for s in range(0, n, EVAL_BATCH):
        e = min(n, s + EVAL_BATCH)
        xb = x_all[s:e].cuda()
        pb = pos_all[s:e].cuda()
        yb = y_all[s:e].cuda()
        bidx = torch.arange(xb.shape[0], device=xb.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb, select=(bidx, pb)).float()
            loss = F.cross_entropy(logits, yb, reduction="sum")
        tot_loss += float(loss.item())
        preds_list.append(logits.argmax(dim=-1).cpu())
    preds = torch.cat(preds_list, dim=0)
    correct = (preds == y_all).numpy()
    raw_acc = float(correct.mean())
    scaled_clip, scaled_raw = scale_accuracy(raw_acc, acc_rand)
    out: dict[str, Any] = {
        "n": int(n),
        "raw_acc": raw_acc,
        "scaled_acc": scaled_clip,
        "scaled_acc_unclipped": scaled_raw,
        "loss": tot_loss / float(n),
    }
    if compute_buckets:
        lens = ds["lengths"]
        buckets = {}
        for lo, hi in ((40, 64), (65, 128), (129, 192), (193, 256)):
            m = (lens >= lo) & (lens <= hi)
            if np.any(m):
                b_raw = float(correct[m].mean())
                b_sc, _ = scale_accuracy(b_raw, acc_rand)
                buckets[f"{lo}_{hi}"] = {"n": int(m.sum()), "raw_acc": b_raw, "scaled_acc": b_sc}
        out["length_buckets"] = buckets
    return out


def train_one_run(
    task: str,
    seed: int,
    lr: float,
    steps: int,
    val_ds: dict[str, Any],
    test_ds: dict[str, Any] | None,
    log_every: int = 2000,
) -> dict[str, Any]:
    cfg = TASK_CFG[task]
    acc_rand = cfg["acc_rand"]
    grad_clip = cfg["grad_clip"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()

    model = build_model(task).cuda()
    opt = make_adamw(model.parameters(), lr=lr, weight_decay=0.1)
    feeder = BatchSource(task, seed=50000 + seed * 100 + ALL_TASKS.index(task))

    curve = []
    mid_ood_diagnostic = None
    mid_step = steps // 2 if (test_ds is not None and steps >= 1000) else -1
    t0 = time.perf_counter()
    for step in range(steps):
        model.train()
        cur_lr = cosine_lr(step, steps, lr, min_lr=1e-6)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        xb, pb, yb = feeder.next_batch(BATCH_SIZE)
        bidx = torch.arange(xb.shape[0], device=xb.device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb, select=(bidx, pb)).float()
            loss = F.cross_entropy(logits, yb)
        loss.backward()
        if grad_clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()

        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"{task} s{seed} lr={lr} step={step+1} nonfinite loss={loss.item()}")

        if (step + 1) == mid_step:
            mid_ood = evaluate_dataset(model, test_ds, acc_rand, compute_buckets=False)
            mid_ood_diagnostic = {
                "step": step + 1,
                "scaled_acc": mid_ood["scaled_acc"],
                "raw_acc": mid_ood["raw_acc"],
                "loss": mid_ood["loss"],
            }
            print(f"  [diag {task:<20} | s{seed} | {step+1}/{steps}] mid_ood_scaled={mid_ood['scaled_acc']:.4f}", flush=True)

        if (step + 1) % log_every == 0 or (step + 1) == steps:
            vrow = evaluate_dataset(model, val_ds, acc_rand, compute_buckets=False)
            elapsed = time.perf_counter() - t0
            curve.append({"step": step + 1, "train_loss": float(loss.item()), "val_raw_acc": vrow["raw_acc"], "val_scaled_acc": vrow["scaled_acc"], "val_loss": vrow["loss"], "elapsed_s": elapsed})
            print(f"  [{task:<22} | s{seed} | lr={lr:.0e} | {step+1:>6}/{steps}] loss={loss.item():.4f} id_val_scaled={vrow['scaled_acc']:.4f} ({elapsed:.1f}s)", flush=True)

    train_wall = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    id_val_final = evaluate_dataset(model, val_ds, acc_rand, compute_buckets=False)
    out: dict[str, Any] = {
        "task": task,
        "seed": seed,
        "lr": lr,
        "steps": steps,
        "train_wall_seconds": train_wall,
        "ms_per_step": train_wall * 1000.0 / float(steps),
        "peak_mib": peak_mib,
        "id_val_final": id_val_final,
        "curve": curve,
    }
    if mid_ood_diagnostic is not None:
        out["mid_ood_diagnostic"] = mid_ood_diagnostic
    if test_ds is not None:
        ood_test = evaluate_dataset(model, test_ds, acc_rand, compute_buckets=True)
        out["ood_test"] = ood_test
        print(
            f"  --> [{task:<22} | s{seed}] OOD L=40..256 scaled={ood_test['scaled_acc']:.4f} "
            f"(raw={ood_test['raw_acc']:.4f}, ID={id_val_final['scaled_acc']:.4f})",
            flush=True,
        )

    del model, opt, feeder
    torch.cuda.empty_cache()
    return out


def run_guard(tasks: tuple[str, ...]) -> dict[str, Any]:
    print("[Guard] Running generator unit self-checks...", flush=True)
    run_task_self_checks()
    print("[Guard] All task generator unit self-checks PASSED.", flush=True)

    guard_rows: dict[str, Any] = {}
    for task in tasks:
        torch.manual_seed(0)
        torch.cuda.reset_peak_memory_stats()
        model = build_model(task).cuda()
        params = sum(p.numel() for p in model.parameters())
        opt = make_adamw(model.parameters(), lr=1.5e-3, weight_decay=0.1)
        t_feed0 = time.perf_counter()
        feeder = BatchSource(task, seed=777, pool_size=60_000)
        feed_init_s = time.perf_counter() - t_feed0

        timings = []
        for i in range(55):
            xb, pb, yb = feeder.next_batch(BATCH_SIZE)
            bidx = torch.arange(xb.shape[0], device=xb.device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb, select=(bidx, pb)).float()
                loss = F.cross_entropy(logits, yb)
            loss.backward()
            if TASK_CFG[task]["grad_clip"] is not None:
                nn.utils.clip_grad_norm_(model.parameters(), TASK_CFG[task]["grad_clip"])
            opt.step()
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert math.isfinite(loss.item()), f"Nonfinite guard loss in {task}"
            if i >= 5:
                timings.append(dt_ms)

        mean_ms = sum(timings) / len(timings)
        peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        t_eval0 = time.perf_counter()
        _ = build_fixed_eval_set(task, N_TEST, TASK_CFG[task]["test_range"], seed=202501)
        eval_gen_s = time.perf_counter() - t_eval0

        guard_rows[task] = {
            "parameters": params,
            "ms_per_step_b1024_t40": mean_ms,
            "peak_mib": peak_mib,
            "feed_init_seconds": feed_init_s,
            "test_set_8192_gen_seconds": eval_gen_s,
            "est_20k_3seed_min": (3 * 20_000 * mean_ms) / 60_000.0,
            "est_40k_3seed_min": (3 * 40_000 * mean_ms) / 60_000.0,
            "est_100k_3seed_min": (3 * 100_000 * mean_ms) / 60_000.0,
        }
        print(
            f"[Guard] {task:<22}: params={params:,}, {mean_ms:.2f} ms/step, peak={peak_mib:.1f} MiB, "
            f"test_gen={eval_gen_s:.2f}s | est 3-seed: 20k={guard_rows[task]['est_20k_3seed_min']:.1f}m, "
            f"40k={guard_rows[task]['est_40k_3seed_min']:.1f}m, 100k={guard_rows[task]['est_100k_3seed_min']:.1f}m",
            flush=True,
        )
        del model, opt, feeder
        torch.cuda.empty_cache()
    return guard_rows


def summarize_seeds(runs: list[dict[str, Any]]) -> dict[str, Any]:
    scaled = [r["ood_test"]["scaled_acc"] for r in runs]
    raw = [r["ood_test"]["raw_acc"] for r in runs]
    id_scaled = [r["id_val_final"]["scaled_acc"] for r in runs]
    med = float(median(scaled))
    mad = float(median([abs(v - med) for v in scaled]))
    return {
        "n_seeds": len(runs),
        "best_scaled_acc": float(max(scaled)),
        "median_scaled_acc": med,
        "mad_scaled_acc": mad,
        "mean_scaled_acc": float(mean(scaled)),
        "std_scaled_acc": float(stdev(scaled)) if len(scaled) > 1 else 0.0,
        "per_seed_scaled_acc": scaled,
        "per_seed_raw_acc": raw,
        "mean_id_scaled_acc": float(mean(id_scaled)),
        "per_seed_id_scaled_acc": id_scaled,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard-only", action="store_true")
    parser.add_argument("--parity-steps", type=int, default=5_000)
    parser.add_argument("--mod-steps", type=int, default=10_000)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--tasks", type=str, default=",".join(ALL_TASKS))
    args = parser.parse_args()

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    for t in tasks:
        if t not in TASK_CFG:
            raise ValueError(f"Unknown task: {t}")

    t_wall0 = time.monotonic()
    rt = setup_gpu("5070")
    cnt_b, sha_b = protected_snapshot()
    h_mem, h_rot = split_heads(HEADS)

    report: dict[str, Any] = {
        "experiment": "cgm_v2_chomsky_public_sota",
        "status": "running",
        "runtime": rt,
        "protected_before": {"count": cnt_b, "sha256": sha_b},
        "protocol": {
            "source_papers": [
                "Grazzi et al. (ICLR 2025, arXiv:2411.12537, Tables 3 & 5, App. E.1)",
                "Siems et al. (DeltaProduct, NeurIPS 2025, arXiv:2502.10297, Table 2, App. C.2)",
                "Deletang et al. (ICLR 2023)",
            ],
            "model_geometry": {"width": WIDTH, "inner": INNER, "layers": LAYERS, "heads": HEADS, "h_mem": h_mem, "h_rot": h_rot},
            "batch_size": BATCH_SIZE,
            "train_len_range": [3, 40],
            "test_len_range": [40, 256],
            "n_test_samples": N_TEST,
            "parity_steps": args.parity_steps,
            "mod_arith_steps": args.mod_steps,
            "seeds": list(seeds),
            "lr_grid": list(LR_GRID),
            "sweep_steps": SWEEP_STEPS,
        },
        "published_baselines": PUBLISHED_CHOMSKY_BASELINES,
        "guard": run_guard(tasks),
        "lr_sweep": {},
        "best_lrs": {},
        "runs": {},
        "summary": {},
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

    for task_idx, task in enumerate(tasks):
        cfg = TASK_CFG[task]
        steps = args.parity_steps if task == "parity" else args.mod_steps
        print(f"\n=== Task [{task}] (steps={steps}, seeds={seeds}) ===", flush=True)

        val_ds = build_fixed_eval_set(task, N_VAL, cfg["train_range"], seed=10100 + task_idx)
        test_ds = build_fixed_eval_set(task, N_TEST, cfg["test_range"], seed=202501 + task_idx)

        sweep_rows = []
        for lr in LR_GRID:
            try:
                s_out = train_one_run(task, seed=0, lr=lr, steps=SWEEP_STEPS, val_ds=val_ds, test_ds=None, log_every=500)
                s_out["status"] = "ok"
            except FloatingPointError as exc:
                print(f"  [SWEEP {task:<22} | lr={lr:.0e}] nonfinite: {exc}", flush=True)
                torch.cuda.empty_cache()
                s_out = {"task": task, "seed": 0, "lr": lr, "steps": SWEEP_STEPS, "status": "nonfinite", "error": str(exc)}
            sweep_rows.append(s_out)
        report["lr_sweep"][task] = sweep_rows
        finite_rows = [r for r in sweep_rows if r.get("status") == "ok"]
        assert finite_rows, f"All LRs diverged on {task}"
        best_row = max(finite_rows, key=lambda r: (round(r["id_val_final"]["raw_acc"], 6), -r["id_val_final"]["loss"]))
        best_lr = float(best_row["lr"])
        report["best_lrs"][task] = best_lr
        print(f"  [Selected LR for {task}]: lr={best_lr} (val_scaled={best_row['id_val_final']['scaled_acc']:.4f})", flush=True)

        task_runs = []
        for s in seeds:
            r = train_one_run(task, seed=s, lr=best_lr, steps=steps, val_ds=val_ds, test_ds=test_ds, log_every=max(1000, steps // 5))
            task_runs.append(r)
        report["runs"][task] = task_runs
        report["summary"][task] = summarize_seeds(task_runs)
        atomic_write_json(OUT, report)

    cnt_a, sha_a = protected_snapshot()
    report["protected_after"] = {"count": cnt_a, "sha256": sha_a}
    report["protected_unchanged"] = (cnt_b == cnt_a and sha_b == sha_a)
    assert report["protected_unchanged"], "Protected snapshot changed!"
    report["status"] = "completed"
    report["total_wall_seconds"] = time.monotonic() - t_wall0

    if all(t in report["summary"] for t in ALL_TASKS):
        report["cgm_v2_leaderboard_row"] = {
            "model": "CGM-v2 (ours, RTX 5070 Ti)",
            "parity_best": report["summary"]["parity"]["best_scaled_acc"],
            "mod_wo_best": report["summary"]["mod_arith_no_brackets"]["best_scaled_acc"],
            "mod_w_best": report["summary"]["mod_arith_brackets"]["best_scaled_acc"],
            "avg_best": float(mean([
                report["summary"]["parity"]["best_scaled_acc"],
                report["summary"]["mod_arith_no_brackets"]["best_scaled_acc"],
                report["summary"]["mod_arith_brackets"]["best_scaled_acc"],
            ])),
            "median_mad": {
                t: f"{report['summary'][t]['median_scaled_acc']:.3f} ± {report['summary'][t]['mad_scaled_acc']:.3f}"
                for t in ALL_TASKS
            },
        }
    atomic_write_json(OUT, report)
    print(f"\n[DONE] Saved to {OUT} in {report['total_wall_seconds']:.1f}s | protected_unchanged={report['protected_unchanged']}", flush=True)


if __name__ == "__main__":
    main()
