"""Experiment 1b: SO(3)/Spin(3) quaternion kernel on A5 + DeltaProduct(n_h=4) 20k-step retry.

Strictly read-only with respect to all protected directories.
"""

from __future__ import annotations

from collections import deque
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
from sequence_data import generator  # noqa: E402

OUT = Path(__file__).with_name("exp1b_a5_and_dp20k_results.json")
LENGTHS = (32, 64, 128, 256)
BATCH = 128
BASE_LR = 2e-3


# ------------------------------------------------------------------------------
# A5 group table (order 60, even permutations of 5) & exact SU(2)/SO(3) control
# ------------------------------------------------------------------------------


def _perm_parity(perm: tuple[int, ...]) -> int:
    inv = 0
    for i in range(len(perm)):
        for j in range(i + 1, len(perm)):
            if perm[i] > perm[j]:
                inv += 1
    return -1 if (inv % 2) else 1


def a5_table_and_perms() -> tuple[torch.Tensor, list[tuple[int, ...]], dict[tuple[int, ...], int]]:
    elems = [p for p in permutations(range(5)) if _perm_parity(p) == 1]
    assert len(elems) == 60
    ids = {p: i for i, p in enumerate(elems)}
    table = torch.tensor([[ids[tuple(a[j] for j in b)] for b in elems] for a in elems], dtype=torch.long)
    return table, elems, ids


def a5_sample(count: int, length: int, rng: torch.Generator, device: str | torch.device, table: torch.Tensor):
    x = torch.randint(60, (count, length), device=device, generator=rng)
    res = x[:, 0]
    prefix = [res]
    for sym in x[:, 1:].unbind(1):
        res = table[res, sym]
        prefix.append(res)
    return x, torch.stack(prefix, 1)


def q_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of unit quaternions (..., 4) in (w, x, y, z)."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def q_conj(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack((w, -x, -y, -z), dim=-1)


def quat_to_so3(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack((1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)), dim=-1)
    row1 = torch.stack((2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)), dim=-1)
    row2 = torch.stack((2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def build_exact_a5_su2_table(heads: int = 4, seed: int = 2026) -> tuple[torch.Tensor, dict[str, float]]:
    """Construct exact projective representation A5 -> SO(3) lifted to SU(2) unit quaternions.

    Generators of A5:
      a = (1, 0, 2, 4, 3)  [order 2: (0 1)(3 4)]
      b = (0, 2, 3, 1, 4)  [order 3: (1 2 3)]
      c = a o b = (1, 2, 4, 3, 0) [order 5: (0 1 2 4 3)]
    In Scan4 (q_t = q_step * q_{t-1}), we need q(b) * q(a) == +- q(a o b).
    """
    table, elems, ids = a5_table_and_perms()
    a_perm = (1, 0, 2, 4, 3)
    b_perm = (0, 2, 3, 1, 4)
    a_id, b_id = ids[a_perm], ids[b_perm]

    phi = (1.0 + math.sqrt(5.0)) / 2.0
    cos_t = -phi / math.sqrt(3.0)
    sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
    qa = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    qb = torch.tensor([0.5, 0.5 * math.sqrt(3.0) * sin_t, 0.0, 0.5 * math.sqrt(3.0) * cos_t], dtype=torch.float64)
    qa = qa / qa.norm()
    qb = qb / qb.norm()

    # BFS over A5 to assign one representative unit quaternion per element
    assigned: dict[int, torch.Tensor] = {ids[(0, 1, 2, 3, 4)]: torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)}
    queue = deque([ids[(0, 1, 2, 3, 4)]])
    while queue:
        cur = queue.popleft()
        q_cur = assigned[cur]
        for g_id, q_g in ((a_id, qa), (b_id, qb)):
            nxt = int(table[cur, g_id].item())
            # cur o g -> q_g * q_cur
            q_nxt = q_mul(q_g, q_cur)
            q_nxt = q_nxt / q_nxt.norm()
            if nxt not in assigned:
                assigned[nxt] = q_nxt
                queue.append(nxt)
    assert len(assigned) == 60, f"Only reached {len(assigned)} elements"

    base_q = torch.stack([assigned[i] for i in range(60)], dim=0)  # [60, 4]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    tables = []
    for h in range(heads):
        if h == 0:
            r = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        else:
            r = torch.randn(4, generator=rng, dtype=torch.float64)
            r = r / r.norm()
        tables.append(q_mul(q_mul(r.unsqueeze(0), base_q), q_conj(r).unsqueeze(0)))
    Q_table = torch.stack(tables, dim=1)  # [60, H, 4]

    # Exhaustive 60 x 60 homomorphism assertion in SO(3) (and SU(2) up to sign)
    R_table = quat_to_so3(Q_table)  # [60, H, 3, 3]
    R_expected = R_table[table]  # [60, 60, H, 3, 3]
    R_composed = torch.einsum("bhij,ahjk->abhik", R_table, R_table)
    so3_err = (R_composed - R_expected).abs().max().item()

    q_expected = Q_table[table]
    q_composed = q_mul(Q_table.unsqueeze(0), Q_table.unsqueeze(1))  # [a, b] = q[b]*q[a] (swap below!)
    q_composed = q_mul(Q_table.unsqueeze(0).expand(60, 60, heads, 4), Q_table.unsqueeze(1).expand(60, 60, heads, 4))
    # q_composed[a, b] = q[a] * q[b]; we want q[b] * q[a]
    q_ba = q_mul(Q_table.unsqueeze(0).expand(60, 60, heads, 4).transpose(0, 1), Q_table.unsqueeze(1).expand(60, 60, heads, 4).transpose(0, 1)).transpose(0, 1)
    # Simpler explicit einsum-free check:
    qa_exp = Q_table[:, None, :, :]
    qb_exp = Q_table[None, :, :, :]
    q_ba = q_mul(qb_exp, qa_exp)
    su2_proj_err = torch.minimum((q_ba - q_expected).abs().max(dim=-1).values, (q_ba + q_expected).abs().max(dim=-1).values).max().item()

    assert so3_err < 1e-10, f"SO(3) hom err={so3_err}"
    assert su2_proj_err < 1e-10, f"SU(2) proj err={su2_proj_err}"
    return Q_table.float(), {"so3_60x60_homomorphism_err": so3_err, "su2_proj_err": su2_proj_err}


# ------------------------------------------------------------------------------
# Triton Unit Quaternion Scan (Spin(3) left Hamilton product q_t = dq_t * q_{t-1})
# ------------------------------------------------------------------------------


@triton.jit(do_not_specialize=["T"])
def _qscan_kernel(DQ, R, Y, DY, DDQ, T, H: tl.constexpr, BACKWARD: tl.constexpr):
    pid = tl.program_id(0)
    b, h = pid // H, pid % H
    if BACKWARD:
        gw, gx, gy, gz = 0.0, 0.0, 0.0, 0.0
        for k in range(T):
            t = T - 1 - k
            off = ((b * T + t) * H + h) * 4
            cut = tl.load(R + b * T + t) != 0
            gw += tl.load(DY + off + 0)
            gx += tl.load(DY + off + 1)
            gy += tl.load(DY + off + 2)
            gz += tl.load(DY + off + 3)

            if cut | (t == 0):
                pw, px, py, pz = 1.0, 0.0, 0.0, 0.0
            else:
                poff = off - H * 4
                pw = tl.load(Y + poff + 0)
                px = tl.load(Y + poff + 1)
                py = tl.load(Y + poff + 2)
                pz = tl.load(Y + poff + 3)

            # L(dq) * p = y -> grad_dq = g * conj(p), grad_p = conj(dq) * g
            dgw = gw * pw + gx * px + gy * py + gz * pz
            dgx = -gw * px + gx * pw - gy * pz + gz * py
            dgy = -gw * py + gx * pz + gy * pw - gz * px
            dgz = -gw * pz - gx * py + gy * px + gz * pw
            tl.store(DDQ + off + 0, dgw)
            tl.store(DDQ + off + 1, dgx)
            tl.store(DDQ + off + 2, dgy)
            tl.store(DDQ + off + 3, dgz)

            if cut:
                gw, gx, gy, gz = 0.0, 0.0, 0.0, 0.0
            else:
                uw = tl.load(DQ + off + 0)
                ux = tl.load(DQ + off + 1)
                uy = tl.load(DQ + off + 2)
                uz = tl.load(DQ + off + 3)
                # conj(u) * g
                ngw = uw * gw + ux * gx + uy * gy + uz * gz
                ngx = uw * gx - ux * gw - uy * gz + uz * gy
                ngy = uw * gy + ux * gz - uy * gw - uz * gx
                ngz = uw * gz - ux * gy + uy * gx - uz * gw
                gw, gx, gy, gz = ngw, ngx, ngy, ngz
    else:
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
        for t in range(T):
            off = ((b * T + t) * H + h) * 4
            cut = tl.load(R + b * T + t) != 0
            if cut:
                qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
            uw = tl.load(DQ + off + 0)
            ux = tl.load(DQ + off + 1)
            uy = tl.load(DQ + off + 2)
            uz = tl.load(DQ + off + 3)
            nw = uw * qw - ux * qx - uy * qy - uz * qz
            nx = uw * qx + ux * qw + uy * qz - uz * qy
            ny = uw * qy - ux * qz + uy * qw + uz * qx
            nz = uw * qz + ux * qy - uy * qx + uz * qw
            qw, qx, qy, qz = nw, nx, ny, nz
            tl.store(Y + off + 0, qw)
            tl.store(Y + off + 1, qx)
            tl.store(Y + off + 2, qy)
            tl.store(Y + off + 3, qz)


class QuatScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dq: torch.Tensor, reset: torch.Tensor) -> torch.Tensor:
        dq, reset = dq.contiguous(), reset.contiguous()
        b, t, h, _ = dq.shape
        y = torch.empty_like(dq)
        _qscan_kernel[(b * h,)](dq, reset, y, y, y, t, h, False, num_warps=1, enable_fp_fusion=False)
        ctx.save_for_backward(dq, reset, y)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        dq, reset, y = ctx.saved_tensors
        b, t, h, _ = dq.shape
        ddq = torch.empty_like(dq)
        _qscan_kernel[(b * h,)](dq, reset, y, dy.contiguous(), ddq, t, h, True, num_warps=1, enable_fp_fusion=False)
        return ddq, None


def verify_qscan_fp64() -> dict[str, float]:
    torch.manual_seed(777)
    dq64 = torch.randn(3, 19, 4, 4, device="cuda", dtype=torch.float64)
    dq64 = dq64 / dq64.norm(dim=-1, keepdim=True)
    dq32 = dq64.float().detach().requires_grad_(True)
    dq64 = dq64.detach().requires_grad_(True)
    reset = torch.zeros(3, 19, device="cuda", dtype=torch.float32)
    reset[0, 6] = 1.0
    reset[2, 0] = 1.0

    q = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda", dtype=torch.float64).expand(3, 4, 4).clone()
    ys = []
    for t in range(19):
        cut = (reset[:, t] != 0).view(3, 1, 1)
        q = q_mul(dq64[:, t], torch.where(cut, torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda", dtype=torch.float64), q))
        ys.append(q)
    y_ref = torch.stack(ys, dim=1)
    y_tri = QuatScan.apply(dq32, reset)
    fwd_err = (y_tri.double() - y_ref).abs().max().item()
    up = torch.randn_like(y_ref)
    g_ref = torch.autograd.grad((y_ref * up).sum(), dq64)[0]
    g_tri = torch.autograd.grad((y_tri * up.float()).sum(), dq32)[0]
    grad_err = (g_tri.double() - g_ref).abs().max().item()
    assert fwd_err < 1e-5 and grad_err < 1e-5, (fwd_err, grad_err)
    return {"qscan_fwd_max_abs_vs_fp64": fwd_err, "qscan_grad_max_abs_vs_fp64": grad_err}


# ------------------------------------------------------------------------------
# Fast 8x8 Affine Matrix Scan in Triton for DeltaProduct(n_h=4, d=8)
# ------------------------------------------------------------------------------


@triton.jit
def _m8(a, b, i):
    row, col = i // 8 * 8, i % 8
    v = tl.gather(a, row, 0) * tl.gather(b, col, 0)
    for k in tl.static_range(1, 8):
        v += tl.gather(a, row + k, 0) * tl.gather(b, col + 8 * k, 0)
    return v


@triton.jit(do_not_specialize=["T"])
def _affine_scan8(A, B, M0, Y, DY, DA, DB, DM0, T, H: tl.constexpr, BACKWARD: tl.constexpr):
    pid = tl.program_id(0)
    b, h = pid // H, pid % H
    i = tl.arange(0, 64)
    it = i % 8 * 8 + i // 8
    if BACKWARD:
        ds = tl.full((64,), 0.0, tl.float32)
        for k in range(T):
            t = T - 1 - k
            off = ((b * T + t) * H + h) * 64
            ds += tl.load(DY + off + i)
            if t == 0:
                prev_t = tl.load(M0 + pid * 64 + it)
            else:
                prev_t = tl.load(Y + off - H * 64 + it)
            tl.store(DA + off + i, _m8(ds, prev_t, i))
            tl.store(DB + off + i, ds)
            at_T = tl.load(A + off + it)
            ds = _m8(at_T, ds, i)
        tl.store(DM0 + pid * 64 + i, ds)
    else:
        st = tl.load(M0 + pid * 64 + i)
        for t in range(T):
            off = ((b * T + t) * H + h) * 64
            a_t = tl.load(A + off + i)
            b_t = tl.load(B + off + i)
            st = _m8(a_t, st, i) + b_t
            tl.store(Y + off + i, st)


class AffineScan8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A: torch.Tensor, B_mat: torch.Tensor, M0: torch.Tensor) -> torch.Tensor:
        A, B_mat, M0 = A.contiguous(), B_mat.contiguous(), M0.contiguous()
        b, t, h = A.shape[:3]
        y = torch.empty_like(A)
        _affine_scan8[(b * h,)](A, B_mat, M0, y, y, y, y, y, t, h, False, num_warps=2, enable_fp_fusion=False)
        ctx.save_for_backward(A, B_mat, M0, y)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        A, B_mat, M0, y = ctx.saved_tensors
        b, t, h = A.shape[:3]
        da, db, dm0 = torch.empty_like(A), torch.empty_like(B_mat), torch.empty_like(M0)
        _affine_scan8[(b * h,)](A, B_mat, M0, y, dy.contiguous(), da, db, dm0, t, h, True, num_warps=2, enable_fp_fusion=False)
        return da, db, dm0


def verify_deltaproduct_scan8_fp64() -> dict[str, float]:
    torch.manual_seed(999)
    B, T, H, d, n_h = 2, 13, 4, 8, 4
    alpha = torch.sigmoid(torch.randn(B, T, H, device="cuda", dtype=torch.float64) + 2.0)
    k = F.normalize(torch.randn(B, T, H, n_h, d, device="cuda", dtype=torch.float64), dim=-1)
    v = torch.randn(B, T, H, n_h, d, device="cuda", dtype=torch.float64) * 0.2
    beta = 2.0 * torch.sigmoid(torch.randn(B, T, H, n_h, device="cuda", dtype=torch.float64))
    M0_64 = torch.eye(d, device="cuda", dtype=torch.float64).expand(B, H, d, d).clone().requires_grad_(True)

    # Naive step-by-step FP64 reference
    al64, k64, v64, be64 = (t.detach().requires_grad_(True) for t in (alpha, k, v, beta))
    st = M0_64
    ys = []
    for t in range(T):
        st = al64[:, t, :, None, None] * st
        for r in range(n_h):
            kr, vr, br = k64[:, t, :, r], v64[:, t, :, r], be64[:, t, :, r]
            proj = torch.einsum("bhk,bhkj->bhj", kr, st)
            st = st + br[..., None, None] * (vr.unsqueeze(-1) * kr.unsqueeze(-2) - kr.unsqueeze(-1) * proj.unsqueeze(-2))
        ys.append(st)
    y_ref = torch.stack(ys, dim=1)

    # Parallel per-step (A_t, B_t) + Triton AffineScan8
    al32, k32, v32, be32, M0_32 = (t.float().detach().requires_grad_(True) for t in (alpha, k, v, beta, M0_64))
    eye = torch.eye(d, device="cuda", dtype=torch.float32)
    A = al32[..., None, None] * eye
    Bm = torch.zeros_like(A)
    for r in range(n_h):
        kr, vr, br = k32[..., r, :], v32[..., r, :], be32[..., r]
        # A <- A - br * k (k^T A)
        kA = torch.einsum("bthk,bthkj->bthj", kr, A)
        A = A - br[..., None, None] * (kr.unsqueeze(-1) * kA.unsqueeze(-2))
        kB = torch.einsum("bthk,bthkj->bthj", kr, Bm)
        Bm = Bm + br[..., None, None] * (vr.unsqueeze(-1) * kr.unsqueeze(-2) - kr.unsqueeze(-1) * kB.unsqueeze(-2))
    y_tri = AffineScan8.apply(A, Bm, M0_32)
    fwd_err = (y_tri.double() - y_ref).abs().max().item()

    up = torch.randn_like(y_ref)
    g_ref = torch.autograd.grad((y_ref * up).sum(), (al64, k64, v64, be64, M0_64))
    g_tri = torch.autograd.grad((y_tri * up.float()).sum(), (al32, k32, v32, be32, M0_32))
    grad_err = max((a.double() - b).abs().max().item() for a, b in zip(g_tri, g_ref))
    assert fwd_err < 1e-5 and grad_err < 1e-5, (fwd_err, grad_err)
    return {"scan8_fwd_max_abs_vs_fp64": fwd_err, "scan8_grad_max_abs_vs_fp64": grad_err}


# ------------------------------------------------------------------------------
# Models for A5 (SO(3)/Spin(3)) and S5 (DeltaProduct 20k)
# ------------------------------------------------------------------------------


class SwiGLULayer(nn.Module):
    def __init__(self, in_dim: int, hidden: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(in_dim, eps=1e-6)
        self.up = nn.Linear(in_dim, 2 * hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, v = self.up(self.norm(x)).chunk(2, -1)
        return F.silu(g) * v


class FrozenExactA5SO3(nn.Module):
    """Positive control: frozen exact A5 -> SU(2)/SO(3) quaternions + sign-invariant q q^T readout."""

    def __init__(self, Q_table: torch.Tensor, hidden: int = 256) -> None:
        super().__init__()
        self.register_buffer("Q_table", Q_table)  # [60, H, 4]
        self.heads = Q_table.shape[1]
        self.register_buffer("eye_quarter", 0.25 * torch.eye(4, dtype=torch.float32), persistent=False)
        in_dim = self.heads * 16
        self.layer1 = SwiGLULayer(in_dim, hidden)
        self.layer2 = SwiGLULayer(hidden, hidden)
        self.down = nn.Linear(hidden, 60)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            dq = self.Q_table[tokens]
            rst = tokens.new_zeros(tokens.shape, dtype=torch.float32)
            q = QuatScan.apply(dq, rst)
            feat = (q.unsqueeze(-1) * q.unsqueeze(-2) - self.eye_quarter).flatten(-3)
        return self.down(self.layer2(self.layer1(feat))).float()


class LearnableSpin3A5(nn.Module):
    """Learnable Spin(3) unit quaternion table -> QuatScan -> sign-invariant outer readout -> SwiGLU."""

    def __init__(self, heads: int, hidden: int = 384) -> None:
        super().__init__()
        self.heads = heads
        self.q_raw = nn.Parameter(torch.empty(60, heads, 4, dtype=torch.float32))
        with torch.no_grad():
            self.q_raw.normal_(mean=0.0, std=0.5)
            self.q_raw[..., 0].add_(1.0)
        self.register_buffer("eye_quarter", 0.25 * torch.eye(4, dtype=torch.float32), persistent=False)
        self.layer1 = SwiGLULayer(heads * 16, hidden)
        self.layer2 = SwiGLULayer(hidden, hidden)
        self.down = nn.Linear(hidden, 60)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            q_tab = F.normalize(self.q_raw.float(), dim=-1, eps=1e-6)
            dq = q_tab[tokens]
            rst = tokens.new_zeros(tokens.shape, dtype=torch.float32)
            q = QuatScan.apply(dq, rst)
            feat = (q.unsqueeze(-1) * q.unsqueeze(-2) - self.eye_quarter).flatten(-3)
        return self.down(self.layer2(self.layer1(feat))).float()


class FastDeltaProductS5M0I(nn.Module):
    """M_0 = I DeltaProduct(n_h=4, H=8, d=8, beta in (0,2)) accelerated by Triton AffineScan8."""

    def __init__(self, heads: int = 8, d: int = 8, n_h: int = 4, hidden: int = 384) -> None:
        super().__init__()
        self.heads, self.d, self.n_h = heads, d, n_h
        self.per_head = 1 + n_h * (2 * d + 1)
        self.table = nn.Embedding(120, heads * self.per_head)
        with torch.no_grad():
            self.table.weight.normal_(std=0.25)
            w = self.table.weight.view(120, heads, self.per_head)
            w[..., 0] = 4.0
            for r in range(n_h):
                off = 1 + r * (2 * d + 1)
                w[..., off + d : off + 2 * d].mul_(0.05)
                w[..., off + 2 * d] = 1.0
        self.register_buffer("eye", torch.eye(d, dtype=torch.float32), persistent=False)
        self.layer1 = SwiGLULayer(heads * d * d, hidden)
        self.layer2 = SwiGLULayer(hidden, hidden)
        self.down = nn.Linear(hidden, 120)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, T = tokens.shape
        H, d, n_h = self.heads, self.d, self.n_h
        with torch.autocast("cuda", enabled=False):
            raw = self.table(tokens).float().view(B, T, H, self.per_head)
            alpha = torch.sigmoid(raw[..., 0])
            sub = raw[..., 1:].view(B, T, H, n_h, 2 * d + 1)
            k = F.normalize(sub[..., :d], dim=-1, eps=1e-6)
            v = sub[..., d : 2 * d]
            beta = 2.0 * torch.sigmoid(sub[..., 2 * d])
            A = alpha[..., None, None] * self.eye
            Bm = torch.zeros_like(A)
            for r in range(n_h):
                kr, vr, br = k[..., r, :], v[..., r, :], beta[..., r]
                kA = torch.einsum("bthk,bthkj->bthj", kr, A)
                A = A - br[..., None, None] * (kr.unsqueeze(-1) * kA.unsqueeze(-2))
                kB = torch.einsum("bthk,bthkj->bthj", kr, Bm)
                Bm = Bm + br[..., None, None] * (vr.unsqueeze(-1) * kr.unsqueeze(-2) - kr.unsqueeze(-1) * kB.unsqueeze(-2))
            M0 = self.eye.expand(B, H, d, d).contiguous()
            M = AffineScan8.apply(A, Bm, M0).flatten(-3)
        return self.down(self.layer2(self.layer1(M))).float()


class FastDeltaProductBlock(nn.Module):
    """Standard residual DeltaProduct(n_h=4, H=8, d=8, beta in (0,2)) block (o_t = M_t q_t, M_0=0)."""

    def __init__(self, width: int, inner: int, heads: int = 8, d: int = 8, n_h: int = 4) -> None:
        super().__init__()
        self.width, self.heads, self.d, self.n_h = width, heads, d, n_h
        assert width == heads * d
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.per_head = 1 + d + n_h * (2 * d + 1)  # alpha, q, n_h*(k, v, beta)
        self.proj = nn.Linear(width, heads * self.per_head, bias=True)
        with torch.no_grad():
            self.proj.bias.zero_()
            b = self.proj.bias.view(heads, self.per_head)
            b[:, 0] = 4.0  # alpha ~ 0.982
            for r in range(n_h):
                off = 1 + d + r * (2 * d + 1)
                b[:, off + 2 * d] = 1.0  # beta ~ 1.46
        self.read_norm = nn.RMSNorm(d, eps=1e-6)
        self.gate = nn.Linear(width, width, bias=True)
        with torch.no_grad():
            self.gate.bias.fill_(1.0)
        self.out = nn.Linear(width, width, bias=False)
        self.ff_norm = nn.RMSNorm(width, eps=1e-6)
        self.w_up = nn.Linear(width, 2 * inner, bias=False)
        self.w_down = nn.Linear(inner, width, bias=False)
        self.register_buffer("eye", torch.eye(d, dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, d, n_h = self.heads, self.d, self.n_h
        h = self.norm(x)
        raw = self.proj(h).float().view(B, T, H, self.per_head)
        with torch.autocast("cuda", enabled=False):
            alpha = torch.sigmoid(raw[..., 0])
            q = F.normalize(raw[..., 1 : 1 + d], dim=-1, eps=1e-6)
            sub = raw[..., 1 + d :].view(B, T, H, n_h, 2 * d + 1)
            k = F.normalize(sub[..., :d], dim=-1, eps=1e-6)
            v = sub[..., d : 2 * d]
            beta = 2.0 * torch.sigmoid(sub[..., 2 * d])
            A = alpha[..., None, None] * self.eye
            Bm = torch.zeros_like(A)
            for r in range(n_h):
                kr, vr, br = k[..., r, :], v[..., r, :], beta[..., r]
                kA = torch.einsum("bthk,bthkj->bthj", kr, A)
                A = A - br[..., None, None] * (kr.unsqueeze(-1) * kA.unsqueeze(-2))
                kB = torch.einsum("bthk,bthkj->bthj", kr, Bm)
                Bm = Bm + br[..., None, None] * (vr.unsqueeze(-1) * kr.unsqueeze(-2) - kr.unsqueeze(-1) * kB.unsqueeze(-2))
            M0 = torch.zeros((B, H, d, d), device=x.device, dtype=torch.float32)
            M = AffineScan8.apply(A, Bm, M0)
            read = torch.einsum("bthij,bthj->bthi", M, q)
        read_n = self.read_norm(read.to(x.dtype)).flatten(-2)
        x = x + self.out(read_n * F.silu(self.gate(h)))
        g, val = self.w_up(self.ff_norm(x)).chunk(2, -1)
        return x + self.w_down(F.silu(g) * val)


class TwoLayerDeltaProductS5(nn.Module):
    def __init__(self, width: int = 64, inner: int = 256, layers: int = 2, heads: int = 8, d: int = 8, n_h: int = 4) -> None:
        super().__init__()
        self.input = nn.Embedding(120, width)
        self.blocks = nn.ModuleList(FastDeltaProductBlock(width, inner, heads, d, n_h) for _ in range(layers))
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.head = nn.Linear(width, 120)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.input(tokens)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x)).float()


# ------------------------------------------------------------------------------
# Training & eval
# ------------------------------------------------------------------------------


def lr_for_step(step: int, total_steps: int) -> float:
    if step < 100:
        return BASE_LR * (step + 1) / 100.0
    progress = max(0.0, (step / total_steps - 0.75) * 4.0)
    return BASE_LR * (0.05 + 0.475 * (1.0 + math.cos(math.pi * min(1.0, progress))))


@torch.inference_mode()
def group_eval(model: nn.Module, cohort: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> dict[str, Any]:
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


def make_opt(model: nn.Module, wd: float) -> torch.optim.Optimizer:
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}], lr=BASE_LR, fused=True)


def run_group_arm(
    name: str,
    group_name: str,
    table: torch.Tensor,
    model: nn.Module,
    wd: float,
    train_length: int,
    steps: int,
    eval_every: int,
    valid_cohort: dict[int, tuple[torch.Tensor, torch.Tensor]],
    test_cohort: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, Any]:
    from sequence_data import s5 as s5_sample

    t_arm = time.monotonic()
    opt = make_opt(model, wd)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Exp1b] Starting {name} ({group_name}) | params={total_params:,} trainable={trainable_params:,} L={train_length} steps={steps} wd={wd}", flush=True)

    row: dict[str, Any] = {
        "name": name,
        "group": group_name,
        "train_length": train_length,
        "steps": steps,
        "batch": BATCH,
        "wd": wd,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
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
            rng = generator(17000 + s)
            if group_name == "A5":
                x, y = a5_sample(BATCH, train_length, rng, "cuda", table)
            else:
                x, y, _ = s5_sample(BATCH, train_length, rng, "cuda", table)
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
            raise FloatingPointError(f"{name} nonfinite loss={avg_loss}")
        row["loss_curve"].append({"step": end_idx, "cross_entropy": avg_loss})
        if end_idx % eval_every == 0 or end_idx == steps:
            v32 = group_eval(model, valid_cohort)["32"]
            row["valid32_checkpoints"].append({"step": end_idx, **v32})
            t05 = " ".join(f"{v:.1%}" for v in v32["accuracy_t0_to_t5"])
            print(f"  [{name} @{end_idx:>5}] loss={avg_loss:.4f} valid32 prefix={v32['prefix_accuracy']:.2%} final={v32['final_accuracy']:.2%} t0..5=[{t05}]", flush=True)

    row["train_seconds"] = train_seconds
    row["ms_per_step"] = 1000.0 * train_seconds / steps
    row["test"] = group_eval(model, test_cohort)
    row["wall_seconds"] = time.monotonic() - t_arm
    t32 = row["test"]["32"]
    t05_test = " ".join(f"{v:.1%}" for v in t32["accuracy_t0_to_t5"])
    print(f"[Exp1b] Finished {name} ({row['wall_seconds']:.1f}s) | L32 prefix={t32['prefix_accuracy']:.2%} final={t32['final_accuracy']:.2%} t0..5=[{t05_test}] | L256 final={row['test']['256']['final_accuracy']:.2%}", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return row


def main() -> None:
    from sequence_data import s5 as s5_sample, s5_table

    started = time.monotonic()
    runtime = setup_n1x()
    before_count, before_hash = protected_snapshot()

    report: dict[str, Any] = {
        "experiment": "exp1b_a5_and_dp20k",
        "status": "running",
        "runtime": runtime,
        "protected_before": {"count": before_count, "sha256": before_hash},
        "arms": {},
    }
    try:
        report["qscan_fp64_check"] = verify_qscan_fp64()
        report["scan8_fp64_check"] = verify_deltaproduct_scan8_fp64()
        Q_a5, a5_stats = build_exact_a5_su2_table(heads=4, seed=2026)
        report["a5_exact_su2_homomorphism_check"] = a5_stats
        print(f"[Exp1b] Preflight PASS: {report['qscan_fp64_check']} | {report['scan8_fp64_check']} | {a5_stats}", flush=True)

        a5_tbl, _, _ = a5_table_and_perms()
        a5_tbl = a5_tbl.cuda()
        a5_valid = {32: a5_sample(1024, 32, generator(32231), "cuda", a5_tbl)}
        a5_test = {n: a5_sample(2048, n, generator(43981), "cuda", a5_tbl) for n in LENGTHS}

        # 1. A5 Positive Control
        torch.manual_seed(0)
        report["arms"]["pos_ctrl_a5_so3"] = run_group_arm(
            "pos_ctrl_a5_so3", "A5", a5_tbl, FrozenExactA5SO3(Q_a5.cuda(), hidden=256).cuda(),
            wd=0.01, train_length=4, steps=1000, eval_every=500, valid_cohort=a5_valid, test_cohort=a5_test,
        )
        assert report["arms"]["pos_ctrl_a5_so3"]["test"]["32"]["final_accuracy"] > 0.99, "A5 pos control failed!"
        atomic_write_json(OUT, report)

        # 2. Learnable Spin(3) on A5 (H=4 and H=16)
        torch.manual_seed(0)
        report["arms"]["spin3_a5_h4_l8"] = run_group_arm(
            "spin3_a5_h4_l8", "A5", a5_tbl, LearnableSpin3A5(heads=4, hidden=384).cuda(),
            wd=0.05, train_length=8, steps=8000, eval_every=1000, valid_cohort=a5_valid, test_cohort=a5_test,
        )
        atomic_write_json(OUT, report)

        torch.manual_seed(0)
        report["arms"]["spin3_a5_h16_l8"] = run_group_arm(
            "spin3_a5_h16_l8", "A5", a5_tbl, LearnableSpin3A5(heads=16, hidden=384).cuda(),
            wd=0.05, train_length=8, steps=12000, eval_every=1000, valid_cohort=a5_valid, test_cohort=a5_test,
        )
        atomic_write_json(OUT, report)

        # 3. DeltaProduct(n_h=4) 20k-step retry on S5
        s5_tbl = s5_table().cuda()
        s5_valid = {32: s5_sample(1024, 32, generator(32231), "cuda", s5_tbl)[:2]}
        s5_test = {n: s5_sample(2048, n, generator(43981), "cuda", s5_tbl)[:2] for n in LENGTHS}

        torch.manual_seed(0)
        report["arms"]["deltaproduct_nh4_m0I_20k"] = run_group_arm(
            "deltaproduct_nh4_m0I_20k", "S5", s5_tbl, FastDeltaProductS5M0I(heads=8, d=8, n_h=4, hidden=384).cuda(),
            wd=0.05, train_length=8, steps=20000, eval_every=2000, valid_cohort=s5_valid, test_cohort=s5_test,
        )
        atomic_write_json(OUT, report)

        torch.manual_seed(0)
        report["arms"]["deltaproduct_nh4_2layer_20k"] = run_group_arm(
            "deltaproduct_nh4_2layer_20k", "S5", s5_tbl, TwoLayerDeltaProductS5(width=64, inner=256, layers=2, heads=8, d=8, n_h=4).cuda(),
            wd=0.01, train_length=8, steps=20000, eval_every=2000, valid_cohort=s5_valid, test_cohort=s5_test,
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
        print(f"[Exp1b] DONE status={report['status']} wall={report['total_wall_seconds']}s protected_unchanged={report['protected_unchanged']}", flush=True)
        if not report["protected_unchanged"]:
            raise RuntimeError("Protected files changed!")


if __name__ == "__main__":
    main()
