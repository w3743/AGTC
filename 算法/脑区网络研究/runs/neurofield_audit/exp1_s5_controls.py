"""Experiment 1: S5 positive control (exact S5 -> SO(5)), 3D weight-decay bug fix, and DeltaProduct(n_h=4).

Strictly read-only with respect to all protected directories.
Runs on local N1X GPU in FP32/BF16 with TF32 disabled.
"""

from __future__ import annotations

from itertools import permutations
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl

from .common import atomic_write_json, protected_snapshot, setup_n1x
from sequence_data import SyntheticData, generator, s5, s5_table  # noqa: E402

OUT = Path(__file__).with_name("exp1_s5_controls_results.json")
LENGTHS = (32, 64, 128, 256)
BATCH = 128
BASE_LR = 2e-3


# ------------------------------------------------------------------------------
# Self-contained 5x5 orthogonal scan kernel (state_t = U_t @ state_{t-1})
# ------------------------------------------------------------------------------


@triton.jit
def _m5(a, b, i):
    row, col = i // 5 * 5, i % 5
    v = tl.gather(a, row, 0) * tl.gather(b, col, 0)
    for k in tl.static_range(1, 5):
        v += tl.gather(a, row + k, 0) * tl.gather(b, col + 5 * k, 0)
    return v


@triton.jit(do_not_specialize=["T"])
def _scan5(U, R, Y, DY, DU, T, H: tl.constexpr, BACKWARD: tl.constexpr):
    b, h = tl.program_id(0) // H, tl.program_id(0) % H
    i = tl.arange(0, 32)
    j = i % 25
    transposed = j % 5 * 5 + j // 5
    eye = (j == transposed).to(tl.float32)
    if BACKWARD:
        state = tl.full((32,), 0.0, tl.float32)
        for k in range(T):
            t = T - 1 - k
            at = ((b * T + t) * H + h) * 25
            cut = tl.load(R + b * T + t) != 0
            prev = tl.load(Y + at - H * 25 + transposed, t > 0, 0)
            prev = tl.where(cut | (t == 0), eye, prev)
            state += tl.load(DY + at + j)
            tl.store(DU + at + i, _m5(state, prev, j), i < 25)
            u = tl.load(U + at + transposed)
            state = tl.where(cut, 0.0, _m5(u, state, j))
    else:
        state = eye
        for t in range(T):
            at = ((b * T + t) * H + h) * 25
            cut = tl.load(R + b * T + t) != 0
            state = _m5(tl.load(U + at + j), tl.where(cut, eye, state), j)
            tl.store(Y + at + i, state, i < 25)


class Scan5(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u: torch.Tensor, reset: torch.Tensor) -> torch.Tensor:
        u, reset = u.contiguous(), reset.contiguous()
        b, t, h = u.shape[:3]
        y = torch.empty_like(u)
        _scan5[(b * h,)](u, reset, y, y, y, t, h, False, num_warps=1, enable_fp_fusion=False)
        ctx.save_for_backward(u, reset, y)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        u, reset, y = ctx.saved_tensors
        b, t, h = u.shape[:3]
        du = torch.empty_like(u)
        _scan5[(b * h,)](u, reset, y, dy.contiguous(), du, t, h, True, num_warps=1, enable_fp_fusion=False)
        return du, None


def verify_scan5_fp64() -> dict[str, float]:
    torch.manual_seed(12345)
    u = torch.randn(3, 17, 4, 5, 5, device="cuda", dtype=torch.float64)
    q, _ = torch.linalg.qr(u)
    u32 = q.float().detach().requires_grad_(True)
    u64 = q.detach().requires_grad_(True)
    reset = torch.zeros(3, 17, device="cuda", dtype=torch.float32)
    reset[0, 5] = 1.0
    reset[1, 0] = 1.0

    # PyTorch FP64 step-by-step reference
    eye = torch.eye(5, device="cuda", dtype=torch.float64)
    st = eye.expand(3, 4, 5, 5).clone()
    ys = []
    for t in range(17):
        cut = (reset[:, t] != 0).view(3, 1, 1, 1)
        st = torch.matmul(u64[:, t], torch.where(cut, eye, st))
        ys.append(st)
    y_ref = torch.stack(ys, dim=1)
    y_tri = Scan5.apply(u32, reset)
    fwd_err = (y_tri.double() - y_ref).abs().max().item()

    up = torch.randn_like(y_ref)
    g_ref = torch.autograd.grad((y_ref * up).sum(), u64)[0]
    g_tri = torch.autograd.grad((y_tri * up.float()).sum(), u32)[0]
    grad_err = (g_tri.double() - g_ref).abs().max().item()
    assert fwd_err < 1e-5 and grad_err < 1e-5, (fwd_err, grad_err)
    return {"scan5_fwd_max_abs_vs_fp64": fwd_err, "scan5_grad_max_abs_vs_fp64": grad_err}


# ------------------------------------------------------------------------------
# Exact S5 -> SO(5) faithful representation for Positive Control A
# ------------------------------------------------------------------------------


def _perm_parity(perm: tuple[int, ...]) -> int:
    inv = 0
    for i in range(len(perm)):
        for j in range(i + 1, len(perm)):
            if perm[i] > perm[j]:
                inv += 1
    return -1 if (inv % 2) else 1


def build_exact_s5_so5_table(heads: int = 4, seed: int = 2026) -> tuple[torch.Tensor, dict[str, float]]:
    """Construct exact homomorphism U: S5 -> SO(5)^heads matching sequence_data.s5_table().

    In sequence_data.py: table[a, b] = a o b (where (a o b)[i] = a[b[i]]).
    For P_sigma e_j = e_{sigma(j)}, we have P_a P_b = P_{a o b}, so P_b^T P_a^T = P_{a o b}^T.
    Using Scan5 (state_t = U_t @ state_{t-1}), U(sigma) = block_diag(Q^T P_sigma^T Q, sgn(sigma))
    satisfies U(b) @ U(a) = U(table[a, b]) in SO(5).
    """
    group = list(permutations(range(5)))
    # Helmert orthonormal basis Q (5 x 4) spanning {v in R^5 : sum(v) = 0}
    Q = torch.zeros(5, 4, dtype=torch.float64)
    for k in range(4):
        Q[: k + 1, k] = 1.0
        Q[k + 1, k] = -(k + 1)
        Q[:, k] /= Q[:, k].norm()
    assert (Q.t() @ Q - torch.eye(4, dtype=torch.float64)).abs().max().item() < 1e-12
    assert Q.sum(dim=0).abs().max().item() < 1e-12

    base = torch.zeros(120, 5, 5, dtype=torch.float64)
    for idx, perm in enumerate(group):
        P = torch.zeros(5, 5, dtype=torch.float64)
        for j, i in enumerate(perm):
            P[i, j] = 1.0
        rho_std_T = Q.t() @ P.t() @ Q
        U = torch.zeros(5, 5, dtype=torch.float64)
        U[:4, :4] = rho_std_T
        U[4, 4] = float(_perm_parity(perm))
        base[idx] = U

    rng = torch.Generator(device="cpu").manual_seed(seed)
    tables = []
    for h in range(heads):
        if h == 0:
            R = torch.eye(5, dtype=torch.float64)
        else:
            M = torch.randn(5, 5, generator=rng, dtype=torch.float64)
            R, _ = torch.linalg.qr(M)
            if torch.linalg.det(R) < 0:
                R[:, -1] *= -1.0
        tables.append(R @ base @ R.t())
    U_table = torch.stack(tables, dim=1)  # [120, H, 5, 5]

    # Exhaustive 120 x 120 homomorphism assertion
    tbl = s5_table()  # [120, 120]
    eye5 = torch.eye(5, dtype=torch.float64)
    ortho_err = (U_table @ U_table.mT - eye5).abs().max().item()
    det_err = (torch.linalg.det(U_table) - 1.0).abs().max().item()
    expected = U_table[tbl]  # [120, 120, H, 5, 5], where [a, b] = U(a o b)
    composed = torch.einsum("bhij,ahjk->abhik", U_table, U_table)  # U[b] @ U[a]
    homo_err = (composed - expected).abs().max().item()

    assert ortho_err < 1e-5, f"ortho_err={ortho_err}"
    assert det_err < 1e-5, f"det_err={det_err}"
    assert homo_err < 1e-5, f"homo_err={homo_err}"

    return U_table.float(), {
        "max_ortho_err": ortho_err,
        "max_det_err": det_err,
        "max_120x120_homomorphism_err": homo_err,
    }


# ------------------------------------------------------------------------------
# Models
# ------------------------------------------------------------------------------


def skew_from_vec(vec: torch.Tensor) -> torch.Tensor:
    out = vec.new_zeros((*vec.shape[:-1], 5, 5))
    idx = torch.triu_indices(5, 5, offset=1, device=vec.device)
    out[..., idx[0], idx[1]] = vec
    out[..., idx[1], idx[0]] = -vec
    return out


class SwiGLULayer(nn.Module):
    def __init__(self, in_dim: int, hidden: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(in_dim, eps=1e-6)
        self.up = nn.Linear(in_dim, 2 * hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.up(self.norm(x)).chunk(2, -1)
        return F.silu(gate) * value


class FrozenExactSO5Model(nn.Module):
    """Positive Control A: frozen exact S5 -> SO(5)^4 representation + trainable 2-layer SwiGLU readout."""

    def __init__(self, U_table: torch.Tensor, hidden: int = 256, readout_layers: int = 2) -> None:
        super().__init__()
        self.register_buffer("U_table", U_table)
        heads = U_table.shape[1]
        self.width = 25 * heads
        self.readout_layers = readout_layers
        self.layer1 = SwiGLULayer(self.width, hidden)
        self.layer2 = SwiGLULayer(hidden, hidden) if readout_layers == 2 else None
        self.down = nn.Linear(hidden, 120)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            U = self.U_table[tokens]
            reset = tokens.new_zeros(tokens.shape, dtype=torch.float32)
            q = Scan5.apply(U, reset).flatten(-3)
        h = self.layer1(q)
        if self.layer2 is not None:
            h = self.layer2(h)
        return self.down(h).float()


class ScalableDirectSO5(nn.Module):
    def __init__(self, heads: int = 16, hidden: int = 384, readout_layers: int = 2) -> None:
        super().__init__()
        self.heads = heads
        self.width = 25 * heads
        self.readout_layers = readout_layers
        self.A = nn.Parameter(torch.empty(120, heads, 10, dtype=torch.float32))
        with torch.no_grad():
            self.A.normal_(mean=0.0, std=0.5)
        self.layer1 = SwiGLULayer(self.width, hidden)
        self.layer2 = SwiGLULayer(hidden, hidden) if readout_layers == 2 else None
        self.down = nn.Linear(hidden, 120)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            U_table = torch.linalg.matrix_exp(skew_from_vec(self.A.float()))
            U = U_table[tokens]
            reset = tokens.new_zeros(tokens.shape, dtype=torch.float32)
            q = Scan5.apply(U, reset).flatten(-3)
        h = self.layer1(q)
        if self.layer2 is not None:
            h = self.layer2(h)
        return self.down(h).float()


class DeltaProductS5(nn.Module):
    """Positive Control B: DeltaProduct(n_h=4, H=8, d=8, beta in (0,2), M_0=I) + SwiGLU readout."""

    def __init__(self, heads: int = 8, d: int = 8, n_h: int = 4, hidden: int = 384) -> None:
        super().__init__()
        self.heads = heads
        self.d = d
        self.n_h = n_h
        # Per token per head: 1 alpha logit + n_h * (d key + d val + 1 beta logit)
        self.per_head = 1 + n_h * (2 * d + 1)
        self.table = nn.Embedding(120, heads * self.per_head)
        with torch.no_grad():
            self.table.weight.normal_(std=0.25)
            w = self.table.weight.view(120, heads, self.per_head)
            w[..., 0] = 4.0  # alpha ~ 0.982 at init
            for r in range(n_h):
                off = 1 + r * (2 * d + 1)
                w[..., off + d : off + 2 * d].mul_(0.05)  # small initial v
                w[..., off + 2 * d] = 1.0  # beta ~ 1.46
        self.width = heads * d * d
        self.layer1 = SwiGLULayer(self.width, hidden)
        self.layer2 = SwiGLULayer(hidden, hidden)
        self.down = nn.Linear(hidden, 120)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, T = tokens.shape
        H, d, n_h = self.heads, self.d, self.n_h
        with torch.autocast("cuda", enabled=False):
            raw = self.table(tokens).float().view(B, T, H, self.per_head)
            alpha = torch.sigmoid(raw[..., 0])  # [B, T, H]
            sub = raw[..., 1:].view(B, T, H, n_h, 2 * d + 1)
            k = F.normalize(sub[..., :d], dim=-1, eps=1e-6)
            v = sub[..., d : 2 * d]
            beta = 2.0 * torch.sigmoid(sub[..., 2 * d])  # [B, T, H, n_h] in (0, 2)

            eye = torch.eye(d, device=tokens.device, dtype=torch.float32)
            # Combine n_h Householder updates per step into affine map M_t = A_t M_{t-1} + B_t
            M = eye.expand(B, H, d, d).clone()
            outs = []
            for t in range(T):
                M = alpha[:, t, :, None, None] * M
                for r in range(n_h):
                    kr = k[:, t, :, r]  # [B, H, d]
                    vr = v[:, t, :, r]
                    br = beta[:, t, :, r]  # [B, H]
                    # M <- M - beta * k (k^T M) + beta * v k^T
                    proj = torch.einsum("bhk,bhkj->bhj", kr, M)
                    M = M + br[..., None, None] * (
                        vr.unsqueeze(-1) * kr.unsqueeze(-2) - kr.unsqueeze(-1) * proj.unsqueeze(-2)
                    )
                outs.append(M)
            q = torch.stack(outs, dim=1).flatten(-3)  # [B, T, H*d*d]
        h = self.layer2(self.layer1(q))
        return self.down(h).float()


# ------------------------------------------------------------------------------
# Training & Evaluation helpers (matching pilot_s5_scale_grok.py metrics)
# ------------------------------------------------------------------------------


def lr_for_step(step: int, total_steps: int) -> float:
    if step < 100:
        return BASE_LR * (step + 1) / 100.0
    progress = max(0.0, (step / total_steps - 0.75) * 4.0)
    return BASE_LR * (0.05 + 0.475 * (1.0 + math.cos(math.pi * min(1.0, progress))))


@torch.inference_mode()
def s5_eval(model: nn.Module, cohort: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> dict[str, Any]:
    model.eval()
    out = {}
    for n, (x, y) in cohort.items():
        counts = []
        for xx, yy in zip(x.split(128), y.split(128)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xx)
            hits = (logits.argmax(-1) == yy).sum(0)
            loss = F.cross_entropy(logits.flatten(0, 1), yy.flatten(), reduction="sum")
            counts.append(torch.cat((hits.float(), loss.view(1))))
        totals = torch.stack(counts).sum(0).tolist()
        at_tick = [int(k) for k in totals[:-1]]
        samples = x.shape[0]
        out[str(n)] = {
            "prefix_accuracy": sum(at_tick) / (samples * n),
            "composed_prefix_accuracy": sum(at_tick[1:]) / (samples * (n - 1)),
            "final_accuracy": at_tick[-1] / samples,
            "accuracy_t0_to_t5": [k / samples for k in at_tick[:6]],
            "loss": totals[-1] / (samples * n),
            "sequences": samples,
        }
    model.train()
    return out


def make_fixed_optimizer(model: nn.Module, wd: float) -> tuple[torch.optim.Optimizer, dict[str, Any]]:
    """Explicitly apply weight_decay to >=2D params (including 3D group table A!) and 0 to <=1D norms/biases."""
    decay_params, decay_names = [], []
    no_decay_params, no_decay_names = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay_params.append(p)
            decay_names.append(name)
        else:
            no_decay_params.append(p)
            no_decay_names.append(name)
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": wd},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=BASE_LR,
        fused=True,
    )
    return opt, {"decay_params": decay_names, "no_decay_params": no_decay_names, "wd": wd}


def run_arm(
    name: str,
    model: nn.Module,
    wd: float,
    train_length: int,
    steps: int,
    eval_every: int,
    data: SyntheticData,
    valid_cohort: dict[int, tuple[torch.Tensor, torch.Tensor]],
    test_cohort: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, Any]:
    t_arm = time.monotonic()
    opt, opt_audit = make_fixed_optimizer(model, wd)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Exp1] Starting {name} | total_params={total_params:,} trainable={trainable_params:,} "
        f"L_train={train_length} steps={steps} wd={wd} decay_names={opt_audit['decay_params']}",
        flush=True,
    )

    row: dict[str, Any] = {
        "name": name,
        "train_length": train_length,
        "steps": steps,
        "batch": BATCH,
        "wd": wd,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "optimizer_audit": opt_audit,
        "loss_curve": [],
        "valid32_checkpoints": [],
    }

    chunk = 100
    train_seconds = 0.0
    for start_idx in range(0, steps, chunk):
        end_idx = min(steps, start_idx + chunk)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        total_loss = torch.zeros((), device="cuda")
        for s in range(start_idx, end_idx):
            lr = lr_for_step(s, steps)
            for g in opt.param_groups:
                g["lr"] = lr
            x, y, _ = s5(BATCH, train_length, generator(7000 + s), data.device, data.table)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, -2), y.flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
            opt.step()
            total_loss += loss.detach()
        torch.cuda.synchronize()
        train_seconds += time.monotonic() - t0
        avg_loss = total_loss.item() / (end_idx - start_idx)
        if not math.isfinite(avg_loss):
            raise FloatingPointError(f"{name} step {end_idx} non-finite loss: {avg_loss}")
        row["loss_curve"].append({"step": end_idx, "cross_entropy": avg_loss, "lr": lr_for_step(end_idx - 1, steps)})
        if end_idx % eval_every == 0 or end_idx == steps:
            v32 = s5_eval(model, valid_cohort)["32"]
            row["valid32_checkpoints"].append({"step": end_idx, **v32})
            t05 = " ".join(f"{v:.1%}" for v in v32["accuracy_t0_to_t5"])
            print(
                f"  [{name} @{end_idx:>5}] loss={avg_loss:.4f} valid32 prefix={v32['prefix_accuracy']:.2%} "
                f"final={v32['final_accuracy']:.2%} t0..5=[{t05}]",
                flush=True,
            )

    row["train_seconds"] = train_seconds
    row["ms_per_step"] = 1000.0 * train_seconds / steps
    row["test"] = s5_eval(model, test_cohort)
    row["wall_seconds"] = time.monotonic() - t_arm
    t32 = row["test"]["32"]
    t05_test = " ".join(f"{v:.1%}" for v in t32["accuracy_t0_to_t5"])
    print(
        f"[Exp1] Finished {name} ({row['wall_seconds']:.1f}s) | L32 prefix={t32['prefix_accuracy']:.2%} "
        f"final={t32['final_accuracy']:.2%} t0..5=[{t05_test}] | "
        f"L256 prefix={row['test']['256']['prefix_accuracy']:.2%} final={row['test']['256']['final_accuracy']:.2%}",
        flush=True,
    )
    del model, opt
    torch.cuda.empty_cache()
    return row


def main() -> None:
    started = time.monotonic()
    runtime = setup_n1x()
    before_count, before_hash = protected_snapshot()

    report: dict[str, Any] = {
        "experiment": "exp1_s5_controls",
        "status": "running",
        "runtime": runtime,
        "protected_before": {"count": before_count, "sha256": before_hash},
        "arms": {},
    }

    try:
        report["scan5_fp64_check"] = verify_scan5_fp64()
        U_exact, homo_stats = build_exact_s5_so5_table(heads=4, seed=2026)
        report["exact_so5_homomorphism_check"] = homo_stats
        print(f"[Exp1] Preflight PASS: {report['scan5_fp64_check']} | {homo_stats}", flush=True)

        data = SyntheticData("S5", "cuda")
        valid_cohort = {32: s5(1024, 32, generator(32231), data.device, data.table)[:2]}
        test_cohort = {n: s5(2048, n, generator(43981), data.device, data.table)[:2] for n in LENGTHS}

        # Positive Control A: Frozen exact S5 -> SO(5)^4 + trainable 2-layer SwiGLU readout
        torch.manual_seed(0)
        m_pos = FrozenExactSO5Model(U_exact.cuda(), hidden=256, readout_layers=2).cuda()
        report["arms"]["pos_ctrl_exact_so5"] = run_arm(
            "pos_ctrl_exact_so5", m_pos, wd=0.01, train_length=4, steps=1000, eval_every=500,
            data=data, valid_cohort=valid_cohort, test_cohort=test_cohort,
        )
        atomic_write_json(OUT, report)

        # Bug-fixed DirectSO5 Grokking arm 1: L=4, 12,000 steps, wd=0.10 (including 3D self.A!)
        torch.manual_seed(0)
        m_so5_l4 = ScalableDirectSO5(heads=16, hidden=384, readout_layers=2).cuda()
        report["arms"]["so5_h16_wd01_fixed"] = run_arm(
            "so5_h16_wd01_fixed", m_so5_l4, wd=0.10, train_length=4, steps=12000, eval_every=1000,
            data=data, valid_cohort=valid_cohort, test_cohort=test_cohort,
        )
        atomic_write_json(OUT, report)

        # Bug-fixed DirectSO5 Grokking arm 2: L=8, 8,000 steps, wd=0.05 (including 3D self.A!)
        torch.manual_seed(0)
        m_so5_l8 = ScalableDirectSO5(heads=16, hidden=384, readout_layers=2).cuda()
        report["arms"]["so5_h16_wd005_l8_fixed"] = run_arm(
            "so5_h16_wd005_l8_fixed", m_so5_l8, wd=0.05, train_length=8, steps=8000, eval_every=1000,
            data=data, valid_cohort=valid_cohort, test_cohort=test_cohort,
        )
        atomic_write_json(OUT, report)

        # Positive Control B: DeltaProduct(n_h=4, H=8, d=8, beta in (0,2), M_0=I) at L=8, 6,000 steps
        torch.manual_seed(0)
        m_dp = DeltaProductS5(heads=8, d=8, n_h=4, hidden=384).cuda()
        report["arms"]["deltaproduct_nh4_s5"] = run_arm(
            "deltaproduct_nh4_s5", m_dp, wd=0.01, train_length=8, steps=6000, eval_every=1000,
            data=data, valid_cohort=valid_cohort, test_cohort=test_cohort,
        )

        report["status"] = "completed"
    except BaseException as err:
        report["status"] = "failed"
        report["error"] = f"{type(err).__name__}: {err}"
        raise
    finally:
        after_count, after_hash = protected_snapshot()
        report["protected_after"] = {"count": after_count, "sha256": after_hash}
        report["protected_unchanged"] = (before_count == after_count) and (before_hash == after_hash)
        report["total_wall_seconds"] = round(time.monotonic() - started, 3)
        atomic_write_json(OUT, report)
        print(
            f"[Exp1] DONE status={report['status']} wall={report['total_wall_seconds']}s "
            f"protected_unchanged={report['protected_unchanged']}",
            flush=True,
        )
        if not report["protected_unchanged"]:
            raise RuntimeError("Protected files changed!")


if __name__ == "__main__":
    main()
