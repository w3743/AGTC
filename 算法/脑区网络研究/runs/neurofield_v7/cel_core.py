"""NeuroField v7: Co-Moving Evidence Lattice (CEL) core module (v7.0-RC15).

Implements:
- §1.1 Double-safe L2 normalization (eps=1e-6) and radial L2 clipping (v_max=8.0)
- §1.2 C-infinity probabilistic-OR budget allocation and Mode H local soft VJP
- §1.3 Route-B (5-stage Beneš) & Route-G (120-class S_5) routing, Mode H
  Co-Moving Blelloch scalar affine scan & backward VJP, Mode S Blelloch matrix
  affine scan, prior-centered SPD ridge readout + tilde_gamma, and serial FP64
  Schrödinger reference (`cel_forward_reference_fp64`) for Gate 1 equivalence.
"""

from __future__ import annotations

import itertools
import math
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS_NORM = 1e-6
V_MAX_CLIP = 8.0
W_MAX_PRIOR = 4.0
TAU_MIN = 1e-2
TAU_SW = 1.0
EPS_GATE = 1e-8
Q_MIN_VALID = 1e-3

# 5-stage Beneš butterfly swap pairs on J=8 slots
BENES_STAGE_PAIRS: tuple[tuple[tuple[int, int], ...], ...] = (
    ((0, 4), (1, 5), (2, 6), (3, 7)),
    ((0, 2), (1, 3), (4, 6), (5, 7)),
    ((0, 1), (2, 3), (4, 5), (6, 7)),
    ((0, 2), (1, 3), (4, 6), (5, 7)),
    ((0, 4), (1, 5), (2, 6), (3, 7)),
)

# Lexicographic 120 S_5 permutations acting on slots {0..4}, fixing {5..7}
S5_PERMS: tuple[tuple[int, ...], ...] = tuple(itertools.permutations(range(5)))


def build_s5_perm_tables() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (pi [120, 8], pi_inv [120, 8], matrices [120, 8, 8]) CPU tensors.

    Pushforward convention: pi_c(i) = p[i] for i in {0..4}, pi_c(i) = i for {5..7}.
    (Pi_c)_{j, i} = 1 iff pi_c(i) == j <=> pi_inv_c(j) == i.
    """
    pi = torch.zeros((120, 8), dtype=torch.long)
    pi_inv = torch.zeros((120, 8), dtype=torch.long)
    mats = torch.zeros((120, 8, 8), dtype=torch.float32)
    for c, perm in enumerate(S5_PERMS):
        full = list(perm) + [5, 6, 7]
        inv = [0] * 8
        for i, j in enumerate(full):
            inv[j] = i
            mats[c, j, i] = 1.0
        pi[c] = torch.tensor(full, dtype=torch.long)
        pi_inv[c] = torch.tensor(inv, dtype=torch.long)
    return pi, pi_inv, mats


_S5_PI_CPU, _S5_PI_INV_CPU, _S5_MATS_CPU = build_s5_perm_tables()
_S5_PI_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
_S5_MATS_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_s5_pi_inv(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    pair = _S5_PI_CACHE.get(device)
    if pair is None:
        pair = (_S5_PI_CPU.to(device), _S5_PI_INV_CPU.to(device))
        _S5_PI_CACHE[device] = pair
    return pair


def _get_s5_mats(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    mats = _S5_MATS_CACHE.get(key)
    if mats is None:
        mats = _S5_MATS_CPU.to(device=device, dtype=dtype)
        _S5_MATS_CACHE[key] = mats
    return mats


def safe_l2_norm(x: torch.Tensor, eps: float = EPS_NORM) -> torch.Tensor:
    """Double-safe L2 normalization handling zero, 1e-30 underflow, and 1e30 overflow."""
    s = x.abs().amax(dim=-1, keepdim=True)
    is_zero = s == 0
    d = s.clamp(min=eps)
    u = x / d
    e = eps / d
    denom = torch.sqrt((u * u).sum(dim=-1, keepdim=True) + e * e)
    res = u / denom
    return torch.where(is_zero, torch.zeros_like(x), res)


def radial_l2_clip(v: torch.Tensor, v_max: float = V_MAX_CLIP) -> torch.Tensor:
    """Smooth radial L2 clip preserving direction and bounding ||v_tilde||_2 <= v_max."""
    s_v = v.abs().amax(dim=-1, keepdim=True)
    is_zero = s_v == 0
    d_v = s_v.clamp(min=v_max)
    u_v = v / d_v
    e_v = v_max / d_v
    denom = torch.sqrt((u_v * u_v).sum(dim=-1, keepdim=True) + e_v * e_v)
    res = (v_max / denom) * u_v
    return torch.where(is_zero, torch.zeros_like(v), res)


def benes_hard_pi_inv(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute hard permutation indices (pi [..., 8], pi_inv [..., 8]) for Route-B.

    z shape: [..., 5, 4]. Switch sw_{s,r} = (z_{s,r} > 0).
    Applying stages B1..B5 left-to-right to [0..7] yields pi_inv[j] = i such that P[j, i] = 1.
    """
    prefix = z.shape[:-2]
    dev = z.device
    base = torch.arange(8, dtype=torch.long, device=dev)
    pi_inv = base.view(*([1] * len(prefix)), 8).expand(*prefix, 8).clone()
    for s, pairs in enumerate(BENES_STAGE_PAIRS):
        sw = z[..., s, :] > 0  # [..., 4]
        next_inv = pi_inv.clone()
        for r, (a, b) in enumerate(pairs):
            cond = sw[..., r]
            va = pi_inv[..., a]
            vb = pi_inv[..., b]
            next_inv[..., a] = torch.where(cond, vb, va)
            next_inv[..., b] = torch.where(cond, va, vb)
        pi_inv = next_inv
    pi = torch.empty_like(pi_inv)
    pi.scatter_(-1, pi_inv, base.view(*([1] * len(prefix)), 8).expand_as(pi_inv))
    return pi, pi_inv


def benes_soft_matrix(z: torch.Tensor, tau_sw: float = TAU_SW) -> torch.Tensor:
    """Compute differentiable doubly-stochastic Beneš product P_soft = B5...B1 [..., 8, 8]."""
    prefix = z.shape[:-2]
    dev, dt = z.device, z.dtype
    mat = torch.eye(8, dtype=dt, device=dev).view(*([1] * len(prefix)), 8, 8).expand(*prefix, 8, 8).clone()
    w_all = torch.sigmoid(z / tau_sw)
    for s, pairs in enumerate(BENES_STAGE_PAIRS):
        next_mat = mat.clone()
        for r, (a, b) in enumerate(pairs):
            w = w_all[..., s, r : r + 1]  # [..., 1]
            ra = mat[..., a, :]
            rb = mat[..., b, :]
            next_mat[..., a, :] = (1.0 - w) * ra + w * rb
            next_mat[..., b, :] = w * ra + (1.0 - w) * rb
        mat = next_mat
    return mat


def route_g_hard_pi_inv(z_cat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute hard permutation indices (pi [..., 8], pi_inv [..., 8]) for Route-G."""
    c_star = z_cat.argmax(dim=-1)  # lowest-index tie break by PyTorch spec
    pi_tbl, inv_tbl = _get_s5_pi_inv(z_cat.device)
    return pi_tbl[c_star], inv_tbl[c_star]


def route_g_soft_matrix(z_cat: torch.Tensor, tau_route: float | torch.Tensor = 1.0) -> torch.Tensor:
    """Compute differentiable convex mixture P_soft = sum_c softmax(z_cat / tau_route)_c Pi_c [..., 8, 8]."""
    probs = torch.softmax(z_cat / tau_route, dim=-1)  # [..., 120]
    mats = _get_s5_mats(z_cat.device, z_cat.dtype)  # [120, 8, 8]
    return torch.einsum("...c,cji->...ji", probs, mats)


def sinkhorn_soft_matrix(
    z_mat: torch.Tensor,
    tau_route: float | torch.Tensor = 1.0,
    n_iters: int = 8,
) -> torch.Tensor:
    """Compute differentiable log-domain Sinkhorn matrix P_soft [..., J, J] with strict row-sum = 1."""
    if z_mat.is_cuda and z_mat.dtype in (torch.float32, torch.bfloat16) and z_mat.shape[-2:] == (8, 8):
        from .triton_cel import triton_sinkhorn_8x8

        return triton_sinkhorn_8x8(z_mat, tau_route, n_iters=n_iters)
    log_p = z_mat / tau_route
    for _ in range(n_iters):
        log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
        log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
    return torch.exp(log_p)


def sinkhorn_hard_pi_inv(z_mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact max-weight permutation (pi, pi_inv) from raw logits z_mat [..., J, J].

    Pushforward convention: P[j, i] = 1 iff pi_inv[j] == i, maximizing sum_j z_mat[j, pi_inv[j]].
    """
    from scipy.optimize import linear_sum_assignment
    import numpy as np

    prefix = z_mat.shape[:-2]
    J = z_mat.shape[-1]
    cost_np = z_mat.detach().to(torch.float64).cpu().numpy().reshape(-1, J, J)
    pi_np = np.empty((cost_np.shape[0], J), dtype=np.int64)
    pi_inv_np = np.empty((cost_np.shape[0], J), dtype=np.int64)
    for k in range(cost_np.shape[0]):
        row_ind, col_ind = linear_sum_assignment(-cost_np[k])
        pi_inv_np[k, row_ind] = col_ind
        pi_np[k, col_ind] = row_ind
    pi_t = torch.from_numpy(pi_np).to(device=z_mat.device, dtype=torch.long).view(*prefix, J)
    pi_inv_t = torch.from_numpy(pi_inv_np).to(device=z_mat.device, dtype=torch.long).view(*prefix, J)
    return pi_t, pi_inv_t


def perm_to_matrix(pi_inv: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Build exact 0/1 matrix P[..., j, i] = I[pi_inv[..., j] == i]."""
    p = torch.zeros((*pi_inv.shape, 8), dtype=dtype, device=pi_inv.device)
    p.scatter_(-1, pi_inv.unsqueeze(-1), 1.0)
    return p


class _WriteGateLocalVJP(torch.autograd.Function):
    """§1.2 Hard write mask (standard or online top-1) + exact tilde_lam/rho grad + local soft VJP for eta."""

    @staticmethod
    def forward(
        ctx: Any,
        eta: torch.Tensor,
        tilde_lam: torch.Tensor,
        rho: torch.Tensor,
        c_a: float,
        online_single_target: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # eta: [..., J, A, K], tilde_lam: [..., J, A], rho: [..., J, A]
        K = eta.shape[-1]
        dt = eta.dtype
        if online_single_target:
            j_dim, a_dim = eta.shape[-3], eta.shape[-2]
            prefix = eta.shape[:-3]
            eta0_flat = eta[..., 0].reshape(*prefix, j_dim * a_dim)
            max_val, idx0 = eta0_flat.max(dim=-1, keepdim=True)  # lexicographic (j, a) tie break
            has_write = (torch.isfinite(max_val) & (max_val > 0)).to(dt)
            g0 = torch.zeros_like(eta0_flat).scatter_(-1, idx0, has_write).reshape(*prefix, j_dim, a_dim)
            if K == 1:
                g = g0.unsqueeze(-1)
            elif K == 2:
                g1 = (eta[..., 1] > 0).to(dt) * (1.0 - g0)
                g = torch.stack([g0, g1], dim=-1)
            else:
                raise ValueError(f"Unsupported K={K}")
        else:
            g = (eta > 0).to(dt)

        s_hit = 1.0 - torch.prod(1.0 - g, dim=-1)
        lam = 1.0 - s_hit * (1.0 - tilde_lam)
        W_tot = rho * c_a * (1.0 - lam)
        g_sum = g.sum(dim=-1, keepdim=True)
        denom_h = g_sum + (g_sum == 0).to(dt)
        omega = W_tot.unsqueeze(-1) * (g / denom_h)

        ctx.save_for_backward(eta, tilde_lam, rho, g, s_hit, lam, denom_h)
        ctx.c_a = float(c_a)
        ctx.mark_non_differentiable(g, s_hit)
        return lam, omega, s_hit, g

    @staticmethod
    def backward(
        ctx: Any,
        grad_lam: torch.Tensor | None,
        grad_omega: torch.Tensor | None,
        _grad_shit: torch.Tensor | None,
        _grad_g: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        eta, tilde_lam, rho, g, s_hit, lam, denom_h = ctx.saved_tensors
        c_a = ctx.c_a
        g_lam = torch.zeros_like(lam) if grad_lam is None else grad_lam
        g_omega = torch.zeros_like(g) if grad_omega is None else grad_omega

        g_frac = g / denom_h
        g_w_tot = (g_omega * g_frac).sum(dim=-1)
        grad_tilde_lam = g_lam * s_hit - g_w_tot * (rho * c_a * s_hit)
        grad_rho = g_w_tot * (c_a * (1.0 - lam))

        with torch.no_grad():
            g_soft = torch.sigmoid(eta)
            if g_soft.shape[-1] == 1:
                ds_dg = torch.ones_like(g_soft)
            else:
                ds_dg = torch.stack([1.0 - g_soft[..., 1], 1.0 - g_soft[..., 0]], dim=-1)
            s_hit_soft = 1.0 - torch.prod(1.0 - g_soft, dim=-1)
            one_m_tlam = 1.0 - tilde_lam
            w_tot_soft = rho * c_a * s_hit_soft * one_m_tlam
            S_g = g_soft.sum(dim=-1, keepdim=True) + EPS_GATE
            f_p = g_soft / S_g
            w_dot = (g_omega * f_p).sum(dim=-1, keepdim=True)
            dL_dshit = -g_lam * one_m_tlam + w_dot.squeeze(-1) * (rho * c_a * one_m_tlam)
            dL_dg = dL_dshit.unsqueeze(-1) * ds_dg + w_tot_soft.unsqueeze(-1) * (g_omega - w_dot) / S_g
            grad_eta = dL_dg * g_soft * (1.0 - g_soft)

        return grad_eta, grad_tilde_lam, grad_rho, None, None


def blelloch_scalar_affine_scan(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log T) depth, O(T) work pure-functional Blelloch inclusive prefix scan.

    Operator: (a_2, b_2) o (a_1, b_1) = (a_2 * a_1, a_2 * b_1 + b_2).
    a, b have time on dim=1 with arbitrary trailing dims; a and b are broadcast-compatible
    except we require exact same shape [B, T, ...] for clean tree recursion.
    """
    T = a.shape[1]
    if T <= 1:
        return a, b
    t_pad = 1 << (T - 1).bit_length()
    if t_pad > T:
        pad_len = t_pad - T
        ones_pad = torch.ones((a.shape[0], pad_len, *a.shape[2:]), dtype=a.dtype, device=a.device)
        zeros_pad = torch.zeros((b.shape[0], pad_len, *b.shape[2:]), dtype=b.dtype, device=b.device)
        a_in = torch.cat([a, ones_pad], dim=1)
        b_in = torch.cat([b, zeros_pad], dim=1)
    else:
        a_in, b_in = a, b

    def _rec(a_x: torch.Tensor, b_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = a_x.shape[1]
        if n == 1:
            return a_x, b_x
        ae, ao = a_x[:, 0::2], a_x[:, 1::2]
        be, bo = b_x[:, 0::2], b_x[:, 1::2]
        a_red = ao * ae
        b_red = ao * be + bo
        sa_o, sb_o = _rec(a_red, b_red)
        out_ae = torch.cat([ae[:, :1], ae[:, 1:] * sa_o[:, :-1]], dim=1)
        out_be = torch.cat([be[:, :1], ae[:, 1:] * sb_o[:, :-1] + be[:, 1:]], dim=1)
        out_a = torch.stack([out_ae, sa_o], dim=2).reshape_as(a_x)
        out_b = torch.stack([out_be, sb_o], dim=2).reshape_as(b_x)
        return out_a, out_b

    oa, ob = _rec(a_in, b_in)
    return oa[:, :T], ob[:, :T]


def blelloch_matrix_affine_scan(m: torch.Tensor, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log T) depth, O(T) work Blelloch inclusive matrix affine scan.

    Operator: (M_2, e_2) o (M_1, e_1) = (M_2 @ M_1, e_2 + M_2 @ e_1).
    m: [B, T, H, A, J, J], e: [B, T, H, A, J, S].
    """
    T = m.shape[1]
    if T <= 1:
        return m, e
    t_pad = 1 << (T - 1).bit_length()
    if t_pad > T:
        pad_len = t_pad - T
        eye_pad = (
            torch.eye(m.shape[-1], dtype=m.dtype, device=m.device)
            .view(1, 1, 1, 1, m.shape[-1], m.shape[-1])
            .expand(m.shape[0], pad_len, *m.shape[2:])
        )
        zeros_pad = torch.zeros((e.shape[0], pad_len, *e.shape[2:]), dtype=e.dtype, device=e.device)
        m_in = torch.cat([m, eye_pad], dim=1)
        e_in = torch.cat([e, zeros_pad], dim=1)
    else:
        m_in, e_in = m, e

    def _rec(m_x: torch.Tensor, e_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = m_x.shape[1]
        if n == 1:
            return m_x, e_x
        me, mo = m_x[:, 0::2], m_x[:, 1::2]
        ee, eo = e_x[:, 0::2], e_x[:, 1::2]
        m_red = torch.matmul(mo, me)
        e_red = eo + torch.matmul(mo, ee)
        sm_o, se_o = _rec(m_red, e_red)
        out_me = torch.cat([me[:, :1], torch.matmul(me[:, 1:], sm_o[:, :-1])], dim=1)
        out_ee = torch.cat([ee[:, :1], ee[:, 1:] + torch.matmul(me[:, 1:], se_o[:, :-1])], dim=1)
        out_m = torch.stack([out_me, sm_o], dim=2).reshape_as(m_x)
        out_e = torch.stack([out_ee, se_o], dim=2).reshape_as(e_x)
        return out_m, out_e

    om, oe = _rec(m_in, e_in)
    return om[:, :T], oe[:, :T]


def _compose_permutations(pi: torch.Tensor, pi_inv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compose G_t = pi_t o G_{t-1} across t=0..T-1 via O(log T) Hillis-Steele doubling.

    pi, pi_inv: [B, T, H, J]. Returns (g [B, T, H, J], g_inv [B, T, H, J], g_prev_inv [B, T, H, J]).
    """
    B, T, H, J = pi.shape
    g_cur = pi
    ginv_cur = pi_inv
    stride = 1
    while stride < T:
        g_next = torch.gather(g_cur[:, stride:], -1, g_cur[:, :-stride])
        ginv_next = torch.gather(ginv_cur[:, :-stride], -1, ginv_cur[:, stride:])
        g_cur = torch.cat([g_cur[:, :stride], g_next], dim=1)
        ginv_cur = torch.cat([ginv_cur[:, :stride], ginv_next], dim=1)
        stride <<= 1

    base0 = torch.arange(J, dtype=torch.long, device=pi.device).view(1, 1, 1, J).expand(B, 1, H, J)
    g_prev_inv = base0 if T == 1 else torch.cat([base0, ginv_cur[:, :-1]], dim=1)
    return g_cur, ginv_cur, g_prev_inv


def _route_soft_grad(
    T_target: torch.Tensor,
    z_route: torch.Tensor,
    route: str,
    tau_route: float | torch.Tensor = 1.0,
    sinkhorn_iters: int = 8,
) -> torch.Tensor:
    """Closed-form / exact local surrogate gradient d/dz <T_target, P_soft(z)> for Route-B, Route-G, and Route-K."""
    if route == "K":
        with torch.enable_grad():
            z_d = z_route.detach().requires_grad_(True)
            P_soft = sinkhorn_soft_matrix(z_d, tau_route=tau_route, n_iters=sinkhorn_iters)
            (grad_z,) = torch.autograd.grad((T_target.detach() * P_soft).sum(), z_d)
            return grad_z

    if route == "G":
        probs = torch.softmax(z_route / tau_route, dim=-1)
        mats = _get_s5_mats(z_route.device, z_route.dtype)
        u = torch.einsum("...ji,cji->...c", T_target, mats)
        return (probs * (u - (probs * u).sum(dim=-1, keepdim=True))) / tau_route

    if route == "B":
        prefix = z_route.shape[:-2]
        dt, dev = z_route.dtype, z_route.device
        w_all = torch.sigmoid(z_route / TAU_SW)  # [..., 5, 4]
        mats: list[torch.Tensor] = [
            torch.eye(8, dtype=dt, device=dev).view(*([1] * len(prefix)), 8, 8).expand(*prefix, 8, 8).clone()
        ]
        for s, pairs in enumerate(BENES_STAGE_PAIRS):
            cur = mats[-1]
            nxt = cur.clone()
            for r, (a, b) in enumerate(pairs):
                w = w_all[..., s, r : r + 1]
                ra, rb = cur[..., a, :], cur[..., b, :]
                nxt[..., a, :] = (1.0 - w) * ra + w * rb
                nxt[..., b, :] = w * ra + (1.0 - w) * rb
            mats.append(nxt)

        G = T_target
        grad_z = torch.empty_like(z_route)
        for s in range(len(BENES_STAGE_PAIRS) - 1, -1, -1):
            M_in = mats[s]
            G_prev = G.clone()
            for r, (a, b) in enumerate(BENES_STAGE_PAIRS[s]):
                w_scalar = w_all[..., s, r]
                w = w_scalar.unsqueeze(-1)
                ga, gb = G[..., a, :], G[..., b, :]
                ma, mb = M_in[..., a, :], M_in[..., b, :]
                dL_dw = ((ga - gb) * (mb - ma)).sum(dim=-1)
                grad_z[..., s, r] = dL_dw * w_scalar * (1.0 - w_scalar) / TAU_SW
                G_prev[..., a, :] = (1.0 - w) * ga + w * gb
                G_prev[..., b, :] = w * ga + (1.0 - w) * gb
            G = G_prev
        return grad_z

    raise ValueError(f"Unsupported route={route} in _route_soft_grad")


def _compute_route_soft(
    z_route: torch.Tensor,
    route: str,
    tau_route: float | torch.Tensor = 1.0,
    sinkhorn_iters: int = 8,
) -> torch.Tensor:
    if route == "B":
        return benes_soft_matrix(z_route, tau_sw=TAU_SW)
    if route == "G":
        return route_g_soft_matrix(z_route, tau_route=tau_route)
    if route == "K":
        return sinkhorn_soft_matrix(z_route, tau_route=tau_route, n_iters=sinkhorn_iters)
    raise ValueError(f"Unsupported route={route} in soft VJP")


def _compute_route_hard(z_route: torch.Tensor | None, route: str, shape_prefix: tuple[int, ...], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if route == "none":
        base = torch.arange(8, dtype=torch.long, device=device).view(*([1] * len(shape_prefix)), 8).expand(*shape_prefix, 8)
        return base, base
    assert z_route is not None
    if route == "B":
        return benes_hard_pi_inv(z_route)
    if route == "G":
        return route_g_hard_pi_inv(z_route)
    if route == "K":
        return sinkhorn_hard_pi_inv(z_route)
    raise ValueError(f"Unsupported route={route}")


class _CoMovingScanFn(torch.autograd.Function):
    """Exact Mode H Co-Moving Blelloch Scan Forward & Backward + local VJP on z_route."""

    @staticmethod
    def forward(
        ctx: Any,
        lam: torch.Tensor,
        dZ: torch.Tensor,
        Z_init: torch.Tensor,
        reset: torch.Tensor,
        z_route: torch.Tensor | None,
        pi: torch.Tensor,
        pi_inv: torch.Tensor,
        route: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # lam: [B, T, H, J, A], dZ: [B, T, H, J, A, S], Z_init: [B, H, J, A, S], reset: [B, T]
        B, T, H, J, A, S = dZ.shape
        dt = dZ.dtype
        m_mask = (1.0 - reset.to(dt)).view(B, T, 1, 1, 1)  # [B, T, 1, 1, 1]

        g, g_inv, g_inv_prev = _compose_permutations(pi, pi_inv)  # [B, T, H, J]

        # Pull back lam and dZ to physical co-moving slots i -> j = g[t, i]
        g_lam_idx = g.unsqueeze(-1).expand(B, T, H, J, A)
        lam_phys = torch.gather(lam, 3, g_lam_idx)
        a_phys = m_mask * lam_phys  # [B, T, H, J, A]

        g_dz_idx = g_lam_idx.unsqueeze(-1).expand(B, T, H, J, A, S)
        b_phys = torch.gather(dZ, 3, g_dz_idx)  # [B, T, H, J, A, S]

        a_exp = a_phys.unsqueeze(-1).expand_as(b_phys)
        A_pref, B_pref = blelloch_scalar_affine_scan(a_exp, b_phys)
        Z_phys = A_pref * Z_init.unsqueeze(1) + B_pref  # [B, T, H, J, A, S]

        Z_phys_prev = torch.cat([Z_init.unsqueeze(1), Z_phys[:, :-1]], dim=1)
        Z_prime_phys = a_exp * Z_phys_prev  # exact pre-write decayed state (no dZ subtraction!)

        ginv_exp = g_inv.unsqueeze(-1).unsqueeze(-1).expand(B, T, H, J, A, S)
        Z_prime = torch.gather(Z_prime_phys, 3, ginv_exp)  # [B, T, H, J, A, S]
        Z_last = torch.gather(Z_phys[:, -1], 2, g_inv[:, -1].unsqueeze(-1).unsqueeze(-1).expand(B, H, J, A, S))

        ctx.route = route
        has_route = z_route is not None
        ctx.has_route = has_route
        if has_route:
            ctx.save_for_backward(lam, Z_init, reset, z_route, g, g_inv, g_inv_prev, a_phys, Z_phys_prev)
        else:
            empty = lam.new_empty(0)
            ctx.save_for_backward(lam, Z_init, reset, empty, g, g_inv, g_inv_prev, a_phys, Z_phys_prev)
        return Z_prime, Z_last

    @staticmethod
    def backward(
        ctx: Any,
        grad_Z_prime: torch.Tensor | None,
        grad_Z_last: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, torch.Tensor | None, None, None, None]:
        lam, Z_init, reset, z_route, g, g_inv, g_inv_prev, a_phys, Z_phys_prev = ctx.saved_tensors
        B, T, H, J, A, S = Z_phys_prev.shape
        dt = Z_phys_prev.dtype
        m_mask = (1.0 - reset.to(dt)).view(B, T, 1, 1, 1)

        U_prime = torch.zeros_like(Z_phys_prev) if grad_Z_prime is None else grad_Z_prime
        U_last = torch.zeros_like(Z_init) if grad_Z_last is None else grad_Z_last

        # Pull upstream gradients to physical coordinates
        g_exp = g.unsqueeze(-1).unsqueeze(-1).expand(B, T, H, J, A, S)
        U_prime_phys = torch.gather(U_prime, 3, g_exp)
        Y_last_phys = torch.gather(U_last, 2, g[:, -1].unsqueeze(-1).unsqueeze(-1).expand(B, H, J, A, S))

        if T == 1:
            G_Z_phys = Y_last_phys.unsqueeze(1)
        else:
            # Reverse Blelloch scan for Y_t = G_Z_phys[t] (t = T-2 .. 0) starting from Y_{T-1}
            # In reversed time r = 0..T-2 corresponding to t = T-2..0:
            # Y_t = a_phys[t+1] * Y_{t+1} + a_phys[t+1] * U_prime_phys[t+1]
            a_next_rev = torch.flip(a_phys[:, 1:].unsqueeze(-1).expand(B, T - 1, H, J, A, S), dims=[1])
            u_next_rev = torch.flip(U_prime_phys[:, 1:], dims=[1])
            b_rev = a_next_rev * u_next_rev
            A_rev_pref, B_rev_pref = blelloch_scalar_affine_scan(a_next_rev, b_rev)
            Y_rev = A_rev_pref * Y_last_phys.unsqueeze(1) + B_rev_pref
            Y_earlier = torch.flip(Y_rev, dims=[1])
            G_Z_phys = torch.cat([Y_earlier, Y_last_phys.unsqueeze(1)], dim=1)

        # Total gradient on Z'_phys[t] = G_Z_phys[t] + U_prime_phys[t]
        G_Zprime_phys = G_Z_phys + U_prime_phys
        # Total gradient on Z_init = a_phys[0] * G_Zprime_phys[0]
        grad_Z_init = a_phys[:, 0].unsqueeze(-1) * G_Zprime_phys[:, 0]

        # Push gradients back to logical slots via g_inv
        ginv_exp = g_inv.unsqueeze(-1).unsqueeze(-1).expand(B, T, H, J, A, S)
        grad_dZ = torch.gather(G_Z_phys, 3, ginv_exp)
        G_Zprime_log = torch.gather(G_Zprime_phys, 3, ginv_exp)

        # Compute Z_prev_eff[t] and Z_bar[t] in logical coordinates (zero dZ subtraction)
        ginv_prev_exp = g_inv_prev.unsqueeze(-1).unsqueeze(-1).expand(B, T, H, J, A, S)
        Z_prev_eff_log = m_mask.unsqueeze(-1) * torch.gather(Z_phys_prev, 3, ginv_prev_exp)
        Z_bar_log = m_mask.unsqueeze(-1) * torch.gather(Z_phys_prev, 3, ginv_exp)

        grad_lam = (G_Zprime_log * Z_bar_log).sum(dim=-1)

        grad_z_route = None
        if ctx.has_route and ctx.needs_input_grad[4]:
            G_trans_log = lam.unsqueeze(-1) * G_Zprime_log  # [B, T, H, J, A, S]
            T_target = torch.einsum("bthjas,bthkas->bthjk", G_trans_log, Z_prev_eff_log)
            with torch.no_grad():
                grad_z_route = _route_soft_grad(T_target, z_route, ctx.route)

        return grad_lam, grad_dZ, grad_Z_init, None, grad_z_route, None, None, None


def _pack_state_ce(C: torch.Tensor, E: torch.Tensor, b_a: int, m_a: int) -> torch.Tensor:
    return torch.cat([C.flatten(-2), E.flatten(-2)], dim=-1)


def _unpack_state_ce(Z: torch.Tensor, b_a: int, m_a: int) -> tuple[torch.Tensor, torch.Tensor]:
    prefix = Z.shape[:-1]
    c_flat = Z[..., : b_a * b_a]
    e_flat = Z[..., b_a * b_a :]
    return c_flat.reshape(*prefix, b_a, b_a), e_flat.reshape(*prefix, m_a, b_a)


def spd_ridge_solve(
    C_prime: torch.Tensor,
    E_prime: torch.Tensor,
    q_hat: torch.Tensor,
    q_norm: torch.Tensor,
    W0: torch.Tensor,
    tau: float,
    c_a: float,
    track_faults: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    """§1.3 Pre-write SPD ridge readout with non-finite fallback.

    C_prime: [..., J, A, b_a, b_a]
    E_prime: [..., J, A, m_a, b_a]
    q_hat:   [..., K, A, b_a]
    q_norm:  [..., K, A]  (pre-norm ||q||_2)
    W0:      [H, A, m_a, b_a]
    Returns:
      y_hat:       [..., K, J, A, m_a]
      gamma:       [..., K, J, A]
      tilde_gamma: [..., K, J, A]
      u_bar_per_j: [..., K, J, A]
      faults:      dict of non-finite fallback counts
    """
    b_a = C_prime.shape[-1]
    # Expand to [..., K, J, A, ...]
    Cp = C_prime.unsqueeze(-5)
    Ep = E_prime.unsqueeze(-5)
    qh = q_hat.unsqueeze(-3)  # [..., K, 1, A, b_a]

    # Expand W0 to match trailing [H, 1, 1, A, m_a, b_a] or [..., K, J, A, m_a, b_a]
    eye = torch.eye(b_a, dtype=C_prime.dtype, device=C_prime.device)
    M = Cp + tau * eye

    if b_a == 2:
        m00 = M[..., 0, 0]
        m01 = M[..., 0, 1]
        m10 = M[..., 1, 0]
        m11 = M[..., 1, 1]
        det = m00 * m11 - m01 * m10
        q0 = qh[..., 0]
        q1 = qh[..., 1]
        a0 = (m11 * q0 - m01 * q1) / det
        a1 = (-m10 * q0 + m00 * q1) / det
        alpha = torch.stack([a0, a1], dim=-1)
    elif b_a == 4:
        m00 = M[..., 0, 0]
        m10 = 0.5 * (M[..., 1, 0] + M[..., 0, 1])
        m11 = M[..., 1, 1]
        m20 = 0.5 * (M[..., 2, 0] + M[..., 0, 2])
        m21 = 0.5 * (M[..., 2, 1] + M[..., 1, 2])
        m22 = M[..., 2, 2]
        m30 = 0.5 * (M[..., 3, 0] + M[..., 0, 3])
        m31 = 0.5 * (M[..., 3, 1] + M[..., 1, 3])
        m32 = 0.5 * (M[..., 3, 2] + M[..., 2, 3])
        m33 = M[..., 3, 3]

        inv_l00 = torch.clamp(m00, min=1e-12).rsqrt()
        l10 = m10 * inv_l00
        l20 = m20 * inv_l00
        l30 = m30 * inv_l00
        inv_l11 = torch.clamp(m11 - l10 * l10, min=1e-12).rsqrt()
        l21 = (m21 - l20 * l10) * inv_l11
        l31 = (m31 - l30 * l10) * inv_l11
        inv_l22 = torch.clamp(m22 - l20 * l20 - l21 * l21, min=1e-12).rsqrt()
        l32 = (m32 - l30 * l20 - l31 * l21) * inv_l22
        inv_l33 = torch.clamp(m33 - l30 * l30 - l31 * l31 - l32 * l32, min=1e-12).rsqrt()

        q0, q1, q2, q3 = qh[..., 0], qh[..., 1], qh[..., 2], qh[..., 3]
        y0 = q0 * inv_l00
        y1 = (q1 - l10 * y0) * inv_l11
        y2 = (q2 - l20 * y0 - l21 * y1) * inv_l22
        y3 = (q3 - l30 * y0 - l31 * y1 - l32 * y2) * inv_l33

        a3 = y3 * inv_l33
        a2 = (y2 - l32 * a3) * inv_l22
        a1 = (y1 - l21 * a2 - l31 * a3) * inv_l11
        a0 = (y0 - l10 * a1 - l20 * a2 - l30 * a3) * inv_l00
        alpha = torch.stack([a0, a1, a2, a3], dim=-1)
    elif b_a == 1:
        alpha = qh / M.squeeze(-1)
    else:
        target_shape = torch.broadcast_shapes(Cp.shape[:-1], qh.shape)
        alpha = torch.linalg.solve(M.expand(*target_shape, b_a), qh.expand(*target_shape).unsqueeze(-1)).squeeze(-1)

    # Prior term W0 @ q_hat: W0 is [H, A, m_a, b_a], q_hat is [B, T, H, K, A, b_a] or [B, H, K, A, b_a]
    if q_hat.ndim == 5:
        y_prior = torch.einsum("hamn,bhkan->bhkam", W0, q_hat).unsqueeze(-3)
    elif q_hat.ndim == 6:
        y_prior = torch.einsum("hamn,bthkan->bthkam", W0, q_hat).unsqueeze(-3)
    else:
        y_prior = torch.einsum("...amn,...an->...am", W0, q_hat).unsqueeze(-3)

    q_sq = (qh * qh).sum(dim=-1)  # [..., K, 1, A]
    q_dot_alpha = (qh * alpha).sum(dim=-1)  # [..., K, J, A]
    gamma = q_sq - tau * q_dot_alpha
    y_hat = y_prior + torch.matmul(Ep, alpha.unsqueeze(-1)).squeeze(-1)

    q_finite = torch.isfinite(q_hat).all(dim=-1, keepdim=True).unsqueeze(-3)  # [..., K, 1, A, 1]
    alpha_finite = torch.isfinite(alpha).all(dim=-1) & torch.isfinite(y_hat).all(dim=-1)
    solve_ok = q_finite.squeeze(-1) & alpha_finite

    faults = (
        {
            "q_nonfinite": int((~q_finite).sum().item()),
            "solve_nonfinite": int((q_finite.squeeze(-1) & (~alpha_finite)).sum().item()),
        }
        if track_faults
        else {"q_nonfinite": 0, "solve_nonfinite": 0}
    )

    y_hat = torch.where(q_finite, torch.where(solve_ok.unsqueeze(-1), y_hat, y_prior), torch.zeros_like(y_hat))
    gamma = torch.where(solve_ok, gamma, torch.zeros_like(gamma))
    u_bar_per_j = torch.where(q_finite.squeeze(-1), q_sq - gamma, torch.zeros_like(gamma))

    # Safe tilde_gamma in [0, c_a / (tau + c_a)] valid when ||q||_2 >= Q_MIN_VALID
    q_sq_safe = torch.where(q_sq > 0, q_sq, torch.ones_like(q_sq))
    tilde_gamma = torch.where(q_sq > 0, gamma / q_sq_safe, torch.zeros_like(gamma))
    tilde_gamma = torch.where(solve_ok, tilde_gamma, torch.zeros_like(tilde_gamma))
    q_valid = (q_norm >= Q_MIN_VALID).unsqueeze(-2) & q_finite.squeeze(-1)
    tilde_gamma = torch.where(q_valid, tilde_gamma.clamp(0.0, c_a / (tau + c_a)), torch.zeros_like(tilde_gamma))
    return y_hat, gamma, tilde_gamma, u_bar_per_j, faults


def _polarize_route_logits(z: torch.Tensor) -> torch.Tensor:
    """Bounded odd cubic polarization sharpens near-permutation Sinkhorn routing."""
    z_c = z.clamp(-12.0, 12.0)
    return 24.0 * torch.tanh((z_c + 0.5 * z_c * z_c * z_c) / 24.0)


def _compute_route_k_soft(
    z_route: torch.Tensor,
    r_gate: torch.Tensor | None,
    tau_route: float | torch.Tensor,
    sinkhorn_iters: int,
    polarize_route: bool,
    route_residual_gate: bool,
) -> torch.Tensor:
    """Compute Route-K Sinkhorn Birkhoff matrix with optional polarization & identity skip gate."""
    z_eff = _polarize_route_logits(z_route) if polarize_route else z_route
    p_sink = sinkhorn_soft_matrix(z_eff, tau_route=tau_route, n_iters=sinkhorn_iters)
    if route_residual_gate and r_gate is not None:
        alpha = torch.sigmoid(r_gate).unsqueeze(-1).unsqueeze(-1)
        eye_j = torch.eye(p_sink.shape[-1], dtype=p_sink.dtype, device=p_sink.device)
        return (1.0 - alpha) * eye_j + alpha * p_sink
    return p_sink


def _stack_basis_matrices(
    device: torch.device, dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rows name destinations, columns name sources, and slot 7 holds the popped state."""
    eye = torch.eye(8, device=device, dtype=dtype)
    zero = torch.zeros_like(eye[:1])
    hold = torch.cat((eye[:7], zero))
    push = torch.cat((zero, eye[:6], zero))
    pop = torch.cat((eye[1:7], zero, eye[:1]))
    return hold, push, pop


def _compute_route_stack_soft(z_stack: torch.Tensor, tau_route: float | torch.Tensor) -> torch.Tensor:
    hold, push, pop = _stack_basis_matrices(z_stack.device, z_stack.dtype)
    p_hold, p_push, p_pop = torch.softmax(z_stack / tau_route, dim=-1)[..., None, None].unbind(dim=-3)
    return p_hold * hold + p_push * push + p_pop * pop


def _compute_route_mixed_soft(
    z_route: torch.Tensor,
    n_stack: int,
    route: str,
    r_gate: torch.Tensor | None,
    tau_route: float | torch.Tensor,
    sinkhorn_iters: int,
    polarize_route: bool,
    route_residual_gate: bool,
) -> torch.Tensor:
    if route == "S":
        return _compute_route_stack_soft(z_route, tau_route)
    if route == "KS":
        stack = _compute_route_stack_soft(z_route[..., :n_stack, :3], tau_route)
        if n_stack == z_route.shape[-2]:
            return stack
        sink = _compute_route_k_soft(
            z_route[..., n_stack:, :].unflatten(-1, (8, 8)), None, tau_route,
            sinkhorn_iters, polarize_route, False,
        )
        return torch.cat((stack, sink), dim=-3)
    if route == "K":
        return _compute_route_k_soft(
            z_route, r_gate, tau_route, sinkhorn_iters, polarize_route, route_residual_gate,
        )
    return _compute_route_soft(z_route, route, tau_route=tau_route, sinkhorn_iters=sinkhorn_iters)


def _soft_write_gate_probs(
    eta: torch.Tensor,
    tau_gate: float | torch.Tensor,
    slot_compete_write: bool,
) -> torch.Tensor:
    """Compute soft write gate probabilities, optionally competing across J slots."""
    z = eta / tau_gate
    if not slot_compete_write:
        return torch.sigmoid(z)
    # eta shape: [..., J, A, K]; dim=-3 competes across slots with 0-logit "no-write" option
    lse_j = torch.logsumexp(z, dim=-3, keepdim=True)
    log_denom = torch.logaddexp(torch.zeros_like(lse_j), lse_j)
    return torch.exp(z - log_denom)


class CELLayer(nn.Module):
    """NeuroField v7 Co-Moving Evidence Lattice (CEL) layer (v7.0-RC15 / v7.2)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        j_slots: int = 8,
        a_lanes: int = 4,
        b_a: int = 2,
        m_a: int = 6,
        k_props: int = 2,
        tau: float = 0.25,
        c_a: float = 4.0,
        mode: str = "H",
        route: str = "B",
        online_single_target: bool = False,
        eta_init_bias: float = -2.0,
        multi_scale_decay: bool = False,
        sinkhorn_iters: int = 16,
        init_tau_route: float = 1.0,
        init_tau_gate: float = 1.0,
        slot_compete_write: bool = False,
        use_state_anchor: bool = False,
        learnable_tau: bool = False,
        route_diag_bias: float | tuple[float, float] | None = None,
        asymmetric_read_bias: bool = False,
        decay_range: tuple[float, float] | None = None,
        polarize_route: bool = False,
        route_residual_gate: bool = False,
        route_gate_bias: tuple[float, float] = (1.0, -2.5),
        anchor_head0_only: bool = False,
        anchor_eta_bias: float | None = None,
        use_surprise_gate: bool = False,
        surprise_init: float = 0.25,
        surprise_mode: str = "relative",
    ) -> None:
        super().__init__()
        if j_slots != 8:
            raise ValueError("RC15 locks J=8")
        if tau < TAU_MIN:
            raise ValueError(f"tau={tau} < tau_min={TAU_MIN}")
        if mode not in ("H", "S"):
            raise ValueError(f"Unknown mode={mode}")
        if route not in ("B", "G", "K", "S", "KS", "none"):
            raise ValueError(f"Unknown route={route}")
        if k_props not in (1, 2):
            raise ValueError(f"Unsupported k_props={k_props}")

        self.d_model = d_model
        self.H = n_heads
        self.J = j_slots
        self.A = a_lanes
        self.b_a = b_a
        self.m_a = m_a
        self.K = k_props
        self.tau = float(tau)
        self.c_a = float(c_a)
        self.mode = mode
        self.route = route
        self.n_stack = self.H if route == "S" else max(1, self.H // 2) if route == "KS" else 0
        self.hard_transport = mode == "H" and self.n_stack == 0
        self.online_single_target = online_single_target
        self.eta_init_bias = float(eta_init_bias)
        self.multi_scale_decay = bool(multi_scale_decay)
        self.soft_write_gate: bool = (mode == "S")
        self.sinkhorn_iters: int = int(sinkhorn_iters)
        self.slot_compete_write: bool = bool(slot_compete_write)
        self.use_state_anchor: bool = bool(use_state_anchor)
        self.learnable_tau: bool = bool(learnable_tau)
        self.route_diag_bias = route_diag_bias
        self.asymmetric_read_bias: bool = bool(asymmetric_read_bias)
        self.decay_range = decay_range
        self.polarize_route: bool = bool(polarize_route)
        self.route_residual_gate: bool = bool(route_residual_gate) and (route == "K")
        self.route_gate_bias = (float(route_gate_bias[0]), float(route_gate_bias[1]))
        self.anchor_head0_only: bool = bool(anchor_head0_only)
        self.anchor_eta_bias = anchor_eta_bias
        self.use_surprise_gate: bool = bool(use_surprise_gate)
        if surprise_mode not in ("relative", "absolute"):
            raise ValueError(f"Unknown surprise_mode={surprise_mode}")
        self.surprise_mode = surprise_mode
        if self.use_surprise_gate and surprise_mode == "relative":
            self.surprise_gain = nn.Parameter(torch.zeros((self.H, self.A), dtype=torch.float32))
        elif self.use_surprise_gate:
            init_sp = math.log(math.expm1(max(1e-4, float(surprise_init))))
            self.surprise_gain_raw = nn.Parameter(torch.full((self.H, self.A), init_sp, dtype=torch.float32))

        if self.learnable_tau:
            self.log_tau_route = nn.Parameter(torch.tensor(math.log(float(init_tau_route)), dtype=torch.float32))
            self.log_tau_gate = nn.Parameter(torch.tensor(math.log(float(init_tau_gate)), dtype=torch.float32))
        else:
            self.register_buffer("tau_route", torch.tensor(float(init_tau_route), dtype=torch.float32))
            self.register_buffer("tau_gate", torch.tensor(float(init_tau_gate), dtype=torch.float32))

        c_anchor = torch.zeros(self.H, self.J, self.A, self.b_a, self.b_a, dtype=torch.float32)
        e_anchor = torch.zeros(self.H, self.J, self.A, self.m_a, self.b_a, dtype=torch.float32)
        if self.use_state_anchor:
            head_indices = [0] if self.anchor_head0_only else list(range(self.H))
            start_a = 1 if self.A >= 2 else 0
            eye_b = torch.eye(self.b_a, dtype=torch.float32)
            for h_idx in head_indices:
                for a in range(start_a, self.A):
                    c_anchor[h_idx, :, a] = 0.25 * eye_b
                    for j in range(self.J):
                        e_anchor[h_idx, j, a, j % self.m_a, (j // self.m_a) % self.b_a] = 0.5
        self.register_buffer("C_anchor", c_anchor)
        self.register_buffer("E_anchor", e_anchor)

        self.route_dim = {"B": 20, "G": 120, "K": 64, "S": 3, "KS": 64, "none": 0}[route]
        self.route_dim += int(self.route_residual_gate)
        self.per_prop_dim = self.A * self.b_a + self.A * self.m_a + self.A * self.b_a + self.J * self.A + self.J
        self.p_head_in = self.route_dim + 2 * self.J * self.A + self.K * self.per_prop_dim
        self.p_in = self.H * self.p_head_in
        self.m_head = self.K * self.A * (self.m_a + 1)

        self.W_in = nn.Linear(d_model, self.p_in)
        self.W0 = nn.Parameter(torch.zeros(self.H, self.A, self.m_a, self.b_a))
        self.W_O = nn.Linear(self.H * self.m_head, d_model, bias=False)
        self.reset_parameters()

    def _get_tau_route(self) -> torch.Tensor:
        if self.learnable_tau:
            return self.log_tau_route.exp().clamp(0.05, 4.0)
        return self.tau_route

    def _get_tau_gate(self) -> torch.Tensor:
        if self.learnable_tau:
            return self.log_tau_gate.exp().clamp(0.05, 4.0)
        return self.tau_gate

    def reset_parameters(self) -> None:
        nn.init.normal_(self.W_in.weight, std=1.0 / math.sqrt(self.d_model))
        with torch.no_grad():
            bias = torch.zeros(self.H, self.p_head_in)
            off = self.route_dim
            if self.route == "B":
                bias[:, :20] = -4.0
            elif self.route == "G":
                bias[:, 0] = 2.0
            elif self.route in ("K", "KS"):
                if self.route_diag_bias is None:
                    diag_vals = torch.full((self.H,), 2.0)
                elif isinstance(self.route_diag_bias, (tuple, list)):
                    diag_vals = (
                        torch.tensor([float(self.route_diag_bias[0])])
                        if self.H == 1
                        else torch.linspace(float(self.route_diag_bias[0]), float(self.route_diag_bias[1]), self.H)
                    )
                else:
                    diag_vals = torch.full((self.H,), float(self.route_diag_bias))
                eye_j = torch.eye(self.J).view(1, self.J, self.J) * diag_vals.view(self.H, 1, 1)
                bias[:, :64] = eye_j.reshape(self.H, 64)
                if self.route_residual_gate:
                    bias[0, 64] = self.route_gate_bias[0]
                    if self.H > 1:
                        bias[1:, 64] = self.route_gate_bias[1]
            if self.n_stack:
                bias[:self.n_stack, :off] = 0.0
                bias[:self.n_stack, :3] = bias.new_tensor([1.5, -0.5, -0.5])
            if self.multi_scale_decay:
                if self.decay_range is not None:
                    lam_h = (
                        torch.tensor([0.5 * (float(self.decay_range[0]) + float(self.decay_range[1]))])
                        if self.H == 1
                        else torch.linspace(float(self.decay_range[0]), float(self.decay_range[1]), self.H)
                    )
                else:
                    half_lives = (
                        torch.tensor([32.0])
                        if self.H == 1
                        else torch.logspace(math.log10(2.0), math.log10(256.0), self.H)
                    )
                    lam_h = torch.exp(-math.log(2.0) / half_lives)
                ell_h = torch.logit(lam_h.clamp(1e-4, 1.0 - 1e-4))
                bias[:, off : off + self.J * self.A] = ell_h.unsqueeze(-1)
            off += 2 * self.J * self.A  # u_write stays 0.0
            read_prof = torch.tensor([1.5, 0.8, 0.2, -0.2, -0.4, -0.5, -0.6, -0.8], dtype=bias.dtype)
            for p in range(self.K):
                p_off = off + p * self.per_prop_dim + self.A * (2 * self.b_a + self.m_a)
                bias[:, p_off : p_off + self.J * self.A] = self.eta_init_bias
                if self.anchor_eta_bias is not None and self.use_state_anchor:
                    eta_view = bias[:, p_off : p_off + self.J * self.A].view(self.H, self.J, self.A)
                    head_indices = [0] if self.anchor_head0_only else list(range(self.H))
                    start_a = 1 if self.A >= 2 else 0
                    for h_idx in head_indices:
                        eta_view[h_idx, :, start_a:] = float(self.anchor_eta_bias)
                if self.asymmetric_read_bias and self.J == 8:
                    s_off = p_off + self.J * self.A
                    for h in range(self.H):
                        bias[h, s_off : s_off + self.J] = torch.roll(read_prof, shifts=(2 * h + p) % self.J)
                if self.n_stack:
                    eta_view = bias[:self.n_stack, p_off : p_off + self.J * self.A].view(self.n_stack, self.J, self.A)
                    eta_view[:, 0] = 0.0
                    eta_view[:, 1:] = -3.5
                    s_off = p_off + self.J * self.A
                    bias[:self.n_stack, s_off : s_off + self.J] = bias.new_tensor(
                        [1.5, -0.5, -0.8, -1.0, -1.2, -1.4, -1.6, 1.0]
                    )
            self.W_in.bias.copy_(bias.reshape(-1))

            if self.use_surprise_gate and self.surprise_mode == "relative":
                self.surprise_gain.zero_()
            nn.init.normal_(self.W0, std=0.2)
            norms = torch.linalg.norm(self.W0.reshape(self.H, self.A, -1), dim=-1, keepdim=True).unsqueeze(-1)
            scale = torch.clamp(W_MAX_PRIOR / norms.clamp(min=1e-12), max=1.0)
            self.W0.mul_(scale)

            nn.init.normal_(self.W_O.weight, std=1.0 / math.sqrt(self.H * self.m_head))

    def _clamp_w0(self) -> torch.Tensor:
        norms = torch.linalg.norm(self.W0.reshape(self.H, self.A, -1), dim=-1, keepdim=True).unsqueeze(-1)
        scale = torch.clamp(W_MAX_PRIOR / norms.clamp(min=1e-12), max=1.0)
        return self.W0 * scale

    def _route_probabilities(
        self, z_route: torch.Tensor, r_gate: torch.Tensor | None, tau_route: torch.Tensor,
    ) -> torch.Tensor:
        return _compute_route_mixed_soft(
            z_route, self.n_stack, self.route, r_gate, tau_route,
            self.sinkhorn_iters, self.polarize_route, self.route_residual_gate,
        )

    def _eta_with_surprise(
        self, eta: torch.Tensor, dv_err: torch.Tensor, v_tilde_det: torch.Tensor | None,
    ) -> torch.Tensor:
        if not self.use_surprise_gate:
            return eta
        err_sq = dv_err.detach().square().mean(dim=-1)
        if self.surprise_mode == "relative":
            v_sq = v_tilde_det.square().mean(dim=-1).clamp(min=1e-4)
            surprise = torch.log1p(err_sq / v_sq) - math.log(2.0)
            gain = self.surprise_gain
        else:
            surprise = torch.log1p(err_sq)
            gain = F.softplus(self.surprise_gain_raw)
        return eta + gain.to(eta).view(self.H, 1, self.A, 1) * surprise.transpose(-2, -1).unsqueeze(-3)

    def _unpack_route_logits(self, Uh: torch.Tensor) -> torch.Tensor | None:
        if self.route == "K":
            return Uh[..., :64].unflatten(-1, (self.J, self.J))
        if self.route in ("S", "KS"):
            return Uh[..., :self.route_dim]
        return None

    def _split_inputs(self, U: torch.Tensor, compute_gate_probs: bool = True) -> dict[str, torch.Tensor | None]:
        B, T, _ = U.shape
        Uh = U.view(B, T, self.H, self.p_head_in)
        off = self.route_dim
        z_route = self._unpack_route_logits(Uh)
        r_gate = Uh[..., 64] if self.route_residual_gate else None
        if self.route == "B":
            z_route = Uh[..., :20].view(B, T, self.H, 5, 4)
        elif self.route == "G":
            z_route = Uh[..., :120]
        ell = Uh[..., off : off + self.J * self.A].view(B, T, self.H, self.J, self.A)
        off += self.J * self.A
        u_w = Uh[..., off : off + self.J * self.A].view(B, T, self.H, self.J, self.A)
        off += self.J * self.A

        k_list, v_list, q_list, eta_list, s_list = [], [], [], [], []
        for _p in range(self.K):
            k_list.append(Uh[..., off : off + self.A * self.b_a].view(B, T, self.H, self.A, self.b_a))
            off += self.A * self.b_a
            v_list.append(Uh[..., off : off + self.A * self.m_a].view(B, T, self.H, self.A, self.m_a))
            off += self.A * self.m_a
            q_list.append(Uh[..., off : off + self.A * self.b_a].view(B, T, self.H, self.A, self.b_a))
            off += self.A * self.b_a
            eta_list.append(Uh[..., off : off + self.J * self.A].view(B, T, self.H, self.J, self.A))
            off += self.J * self.A
            s_list.append(Uh[..., off : off + self.J].view(B, T, self.H, self.J))
            off += self.J

        out: dict[str, torch.Tensor | None] = {
            "z_route": z_route,
            "r_gate": r_gate,
            "ell": ell,
            "u_w": u_w,
            "k": k_list[0].unsqueeze(-3) if self.K == 1 else torch.stack(k_list, dim=-3),        # [B, T, H, K, A, b_a]
            "v": v_list[0].unsqueeze(-3) if self.K == 1 else torch.stack(v_list, dim=-3),        # [B, T, H, K, A, m_a]
            "q": q_list[0].unsqueeze(-3) if self.K == 1 else torch.stack(q_list, dim=-3),        # [B, T, H, K, A, b_a]
            "eta": eta_list[0].unsqueeze(-1) if self.K == 1 else torch.stack(eta_list, dim=-1),  # [B, T, H, J, A, K]
            "s_read": s_list[0].unsqueeze(-2) if self.K == 1 else torch.stack(s_list, dim=-2),   # [B, T, H, K, J]
        }
        if compute_gate_probs:
            out["tilde_lam"] = torch.sigmoid(ell)
            out["rho"] = torch.sigmoid(u_w)
        return out

    def forward(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
        reset_mask: torch.Tensor | None = None,
        chunk_size: int | None = None,
        return_aux: bool = False,
        override_r: torch.Tensor | None = None,
        track_faults: bool = False,
        use_triton: bool = True,
        return_p_soft: bool = False,
        compute_aux_stats: bool = True,
        slow_prior_only: bool = False,
        compute_local_w0_loss: bool = False,
        head_write_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], dict[str, Any]]:
        """Run CEL forward pass.

        x: [B, T, D]
        state: optional (C_0 [B, H, J, A, b_a, b_a], E_0 [B, H, J, A, m_a, b_a])
        reset_mask: optional bool/0-1 [B, T]
        head_write_scale: optional [B, T, H] in [0, 1] that scales evidence
            injection and write-induced decay, leaving reads and transport intact.
        """
        dt = x.dtype
        can_triton_prep = (
            use_triton and x.is_cuda and dt in (torch.float32, torch.bfloat16)
            and self.b_a <= 32 and self.m_a <= 32
        )
        use_fused_gate = can_triton_prep and self.soft_write_gate and self.K == 1 and self.J == 8 and (not return_aux)
        use_fused_prep_w0 = (
            can_triton_prep
            and (not track_faults)
            and self.K == 1
            and self.J == 8
            and self.b_a in (2, 4)
            and self.m_a <= 8
            and (not self.soft_write_gate or self.mode == "S")
            and (not return_aux)
            and (override_r is None)
            and (self.route in ("K", "S", "KS", "none"))
            and (not self.route_residual_gate)
        )
        mixed = (
            can_triton_prep and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        work_dtype = torch.float32 if dt == torch.bfloat16 else dt
        if mixed and use_fused_prep_w0:
            U = self.W_in(x)
        else:
            with torch.autocast(x.device.type, enabled=False):
                U = self.W_in(x.to(work_dtype))

        with torch.autocast(x.device.type, enabled=False):
            o_flat, last, aux = self._evidence(
                U, work_dtype, torch.bfloat16 if mixed else work_dtype,
                state, reset_mask, chunk_size, return_aux, override_r, track_faults,
                use_triton, can_triton_prep, use_fused_gate, use_fused_prep_w0,
                return_p_soft, compute_aux_stats, slow_prior_only, compute_local_w0_loss, head_write_scale,
            )
        with nullcontext() if mixed else torch.autocast(x.device.type, enabled=False):
            return self.W_O(o_flat), last, aux

    def _evidence(
        self,
        U: torch.Tensor,
        dt: torch.dtype,
        projection_dtype: torch.dtype,
        state: tuple[torch.Tensor, torch.Tensor] | None,
        reset_mask: torch.Tensor | None,
        chunk_size: int | None,
        return_aux: bool,
        override_r: torch.Tensor | None,
        track_faults: bool,
        use_triton: bool,
        can_triton_prep: bool,
        use_fused_gate: bool,
        use_fused_prep_w0: bool,
        return_p_soft: bool,
        compute_aux_stats: bool,
        slow_prior_only: bool,
        compute_local_w0_loss: bool,
        head_write_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], dict[str, Any]]:
        B, T, _ = U.shape
        dev = U.device
        if head_write_scale is not None and head_write_scale.shape != (B, T, self.H):
            raise ValueError(f"Expected head_write_scale shape {(B, T, self.H)}")
        if state is None:
            if self.use_state_anchor:
                C_cur = self.C_anchor.to(dtype=dt, device=dev).unsqueeze(0).expand(B, -1, -1, -1, -1, -1).clone()
                E_cur = self.E_anchor.to(dtype=dt, device=dev).unsqueeze(0).expand(B, -1, -1, -1, -1, -1).clone()
            else:
                C_cur = torch.zeros((B, self.H, self.J, self.A, self.b_a, self.b_a), dtype=dt, device=dev)
                E_cur = torch.zeros((B, self.H, self.J, self.A, self.m_a, self.b_a), dtype=dt, device=dev)
        else:
            C_cur, E_cur = (t.to(dt) for t in state)
        if reset_mask is None:
            reset_mask = torch.zeros((B, T), dtype=dt, device=dev)
        else:
            reset_mask = reset_mask.to(dt)

        tau_route_eff = self._get_tau_route().to(dtype=dt, device=dev)
        tau_gate_eff = self._get_tau_gate().to(dtype=dt, device=dev)

        W0_eff = self._clamp_w0()
        y_prior_pre = None

        if use_fused_prep_w0:
            from .triton_cel import triton_cel_post_w0, triton_cel_prep_w0, triton_cel_write_gate_soft

            Uh = U.view(B, T, self.H, self.p_head_in)
            off = self.route_dim
            z_route = self._unpack_route_logits(Uh)
            if z_route is not None and (self.route != "K" or self.polarize_route):
                z_route = z_route.to(dt)
            r_gate = None
            ell = Uh[..., off : off + 8 * self.A].view(B, T, self.H, 8, self.A)
            u_w = Uh[..., off + 8 * self.A : off + 16 * self.A].view(B, T, self.H, 8, self.A)
            prop_off = off + 16 * self.A
            eta_off = prop_off + self.A * (2 * self.b_a + self.m_a)
            eta = Uh[..., eta_off : eta_off + 8 * self.A].view(B, T, self.H, 8, self.A, 1)
            inp = {
                "z_route": z_route,
                "r_gate": r_gate,
                "ell": ell,
                "u_w": u_w,
                "eta": eta,
            }
            if not use_fused_gate:
                inp["tilde_lam"] = torch.sigmoid(ell.to(dt))
                inp["rho"] = torch.sigmoid(u_w.to(dt))
            k_hat, dv_err, q_hat, y_prior_pre, r_read = triton_cel_prep_w0(
                U, W0_eff, prop_off, self.H, self.A, self.b_a, self.m_a
            )
        else:
            inp = self._split_inputs(U, compute_gate_probs=not use_fused_gate)
            if can_triton_prep:
                from .triton_cel import triton_cel_write_gate_soft, triton_radial_l2_clip, triton_safe_l2_norm

                k_hat = triton_safe_l2_norm(inp["k"])
                v_tilde = triton_radial_l2_clip(inp["v"])
                q_hat = triton_safe_l2_norm(inp["q"])
            else:
                k_hat = safe_l2_norm(inp["k"])
                v_tilde = radial_l2_clip(inp["v"])
                q_hat = safe_l2_norm(inp["q"])
            r_read = torch.softmax(inp["s_read"], dim=-1) if override_r is None else override_r

        if y_prior_pre is None:
            w0_t = W0_eff.transpose(-1, -2).view(1, 1, self.H, 1, self.A, self.b_a, self.m_a)
            W0_k = torch.matmul(k_hat.unsqueeze(-2), w0_t).squeeze(-2)
            dv_err = v_tilde - W0_k
        else:
            w0_t = None

        v_tilde_det = None
        local_aux: dict[str, torch.Tensor] = {}
        if compute_local_w0_loss or (self.use_surprise_gate and self.surprise_mode == "relative" and not slow_prior_only):
            if y_prior_pre is None:
                v_tilde_det = v_tilde.detach()
            else:
                with torch.no_grad():
                    v_tilde_det = dv_err + torch.einsum("hamn,bthkan->bthkam", W0_eff, k_hat)
            if compute_local_w0_loss:
                prediction = torch.einsum("hamn,bthkan->bthkam", W0_eff, k_hat.detach())
                local_aux["local_w0_loss"] = (v_tilde_det - prediction).square().mean()

        if slow_prior_only:
            if y_prior_pre is not None:
                y_prior = y_prior_pre
            else:
                q_fin = torch.isfinite(q_hat).all(dim=-1, keepdim=True)
                y_prior = torch.where(q_fin, torch.matmul(q_hat.unsqueeze(-2), w0_t).squeeze(-2), torch.zeros_like(dv_err))
            q_fin_s = torch.isfinite(q_hat).all(dim=-1)
            u_slot_p = torch.where(q_fin_s, q_hat.square().sum(dim=-1), torch.zeros_like(q_hat[..., 0]))
            u_bar_p = u_slot_p.to(dtype=y_prior.dtype)
            if y_prior_pre is not None and can_triton_prep:
                from .triton_cel import triton_cel_post_w0

                o_flat = triton_cel_post_w0(y_prior, torch.zeros_like(y_prior), u_bar_p, dtype=projection_dtype)
            else:
                o_flat = torch.cat([y_prior, u_bar_p.unsqueeze(-1)], dim=-1).reshape(B, T, self.H * self.m_head)
            return o_flat, (C_cur, E_cur), {
                **local_aux,
                "write_reject_count": 0,
                "q_nonfinite": 0,
                "solve_nonfinite": 0,
                "s_hit_soft_mean": None,
            }

        eta = inp["eta"]
        if self.use_surprise_gate or not use_fused_gate:
            eta = eta.to(dt)
        eta_eff = self._eta_with_surprise(eta, dv_err, v_tilde_det)

        if not self.soft_write_gate:
            lam, omega, s_hit, g_mask = _WriteGateLocalVJP.apply(
                eta_eff, inp["tilde_lam"], inp["rho"], self.c_a, self.online_single_target
            )
        elif use_fused_gate:
            lam, omega = triton_cel_write_gate_soft(
                eta_eff, inp["ell"], inp["u_w"], tau_gate_eff, self.c_a, self.slot_compete_write
            )
            g_mask = s_hit = None
        else:
            g_mask = _soft_write_gate_probs(eta_eff, tau_gate_eff, self.slot_compete_write)
            if self.K == 1:
                s_hit = g_mask[..., 0]
            elif self.K == 2:
                s_hit = g_mask[..., 0] + g_mask[..., 1] - g_mask[..., 0] * g_mask[..., 1]
            else:
                s_hit = 1.0 - torch.prod(1.0 - g_mask, dim=-1)
            lam = 1.0 - s_hit * (1.0 - inp["tilde_lam"])
            W_tot = inp["rho"] * self.c_a * (1.0 - lam)
            omega = W_tot.unsqueeze(-1) * (g_mask / (g_mask.sum(dim=-1, keepdim=True) + EPS_GATE))

        if head_write_scale is not None:
            scale = head_write_scale.to(dtype=lam.dtype, device=dev)[..., None, None]
            lam = lam + (1.0 - scale) * (1.0 - lam)
            omega = omega * scale.unsqueeze(-1)

        if compute_aux_stats or return_aux:
            g_reg = torch.sigmoid(eta_eff.to(dt))
            if self.K == 1:
                s_hit_soft = g_reg[..., 0]
            elif self.K == 2:
                s_hit_soft = g_reg[..., 0] + g_reg[..., 1] - g_reg[..., 0] * g_reg[..., 1]
            else:
                s_hit_soft = 1.0 - torch.prod(1.0 - g_reg, dim=-1)
            s_hit_soft_mean = s_hit_soft.mean()
        else:
            s_hit_soft_mean = None

        # Fast path: Fused register-resident Triton kernel for Mode H (CUDA FP32)
        if (
            use_triton
            and self.hard_transport
            and not self.soft_write_gate
            and self.b_a == 2
            and self.m_a <= 8
            and U.is_cuda
            and dt == torch.float32
            and (not return_aux)
            and (not track_faults)
        ):
            from .triton_cel import triton_cel_mode_h_forward

            c_step = T if (chunk_size is None or chunk_size >= T) else chunk_size
            y_res_chunks = []
            u_bar_chunks = []
            z_route_all = inp["z_route"]
            for t0 in range(0, T, c_step):
                t1 = min(T, t0 + c_step)
                zr_c = None if z_route_all is None else z_route_all[:, t0:t1]
                pi_c, pi_inv_c = _compute_route_hard(zr_c, self.route, (B, t1 - t0, self.H), dev)
                yr_c, ub_c, C_cur, E_cur = triton_cel_mode_h_forward(
                    lam[:, t0:t1],
                    omega[:, t0:t1],
                    k_hat[:, t0:t1],
                    dv_err[:, t0:t1],
                    q_hat[:, t0:t1],
                    r_read[:, t0:t1],
                    C_cur,
                    E_cur,
                    reset_mask[:, t0:t1],
                    zr_c,
                    pi_c,
                    pi_inv_c,
                    self.route,
                    self.tau,
                )
                y_res_chunks.append(yr_c)
                u_bar_chunks.append(ub_c)

            y_res = torch.cat(y_res_chunks, dim=1)
            u_bar = torch.cat(u_bar_chunks, dim=1)
            if y_prior_pre is not None:
                o_flat = triton_cel_post_w0(y_prior_pre, y_res, u_bar, dtype=projection_dtype)
            else:
                q_fin = torch.isfinite(q_hat).all(dim=-1, keepdim=True)
                y_prior = torch.where(q_fin, torch.matmul(q_hat.unsqueeze(-2), w0_t).squeeze(-2), torch.zeros_like(dv_err))
                y_read = y_prior + y_res
                o_flat = torch.cat([y_read, u_bar.unsqueeze(-1)], dim=-1).reshape(B, T, self.H * self.m_head)
            return o_flat, (C_cur, E_cur), {
                **local_aux,
                "write_reject_count": 0,
                "q_nonfinite": 0,
                "solve_nonfinite": 0,
                "s_hit_soft_mean": s_hit_soft_mean,
            }

        # Fast path: Fused register-resident Triton kernel for Mode S (CUDA FP32)
        if (
            use_triton
            and not self.hard_transport
            and self.b_a in (2, 4)
            and self.m_a <= 8
            and self.J == 8
            and U.is_cuda
            and dt == torch.float32
            and (not return_aux)
            and (not track_faults)
        ):
            from .triton_cel import triton_cel_mode_s_forward

            c_step = T if (chunk_size is None or chunk_size >= T) else chunk_size
            z_route_all = inp["z_route"]
            r_gate_all = inp["r_gate"]

            if c_step == T:
                if self.route == "none":
                    P_soft_all = (
                        torch.eye(self.J, dtype=dt, device=dev)
                        .view(1, 1, 1, self.J, self.J)
                        .expand(B, T, self.H, self.J, self.J)
                    )
                else:
                    P_soft_all = self._route_probabilities(z_route_all, r_gate_all, tau_route_eff)
                y_res, u_bar, C_cur, E_cur = triton_cel_mode_s_forward(
                    P_soft_all,
                    lam,
                    omega,
                    k_hat,
                    dv_err,
                    q_hat,
                    r_read,
                    C_cur,
                    E_cur,
                    reset_mask,
                    self.tau,
                    C_anchor=self.C_anchor if self.use_state_anchor else None,
                    E_anchor=self.E_anchor if self.use_state_anchor else None,
                )
                route_ent_acc = (P_soft_all * (1.0 - P_soft_all)).mean() if (compute_aux_stats and self.route != "none") else None
                p_soft_ret = P_soft_all if return_p_soft else None
            else:
                y_res_chunks = []
                u_bar_chunks = []
                p_soft_chunks = []
                route_ent_acc = torch.zeros((), dtype=dt, device=dev) if compute_aux_stats else None
                for t0 in range(0, T, c_step):
                    t1 = min(T, t0 + c_step)
                    t_len = t1 - t0
                    if self.route == "none":
                        P_soft_c = (
                            torch.eye(self.J, dtype=dt, device=dev)
                            .view(1, 1, 1, self.J, self.J)
                            .expand(B, t_len, self.H, self.J, self.J)
                        )
                    else:
                        zr_c = None if z_route_all is None else z_route_all[:, t0:t1]
                        rg_c = None if r_gate_all is None else r_gate_all[:, t0:t1]
                        P_soft_c = self._route_probabilities(zr_c, rg_c, tau_route_eff)
                        if compute_aux_stats:
                            route_ent_acc = route_ent_acc + (P_soft_c * (1.0 - P_soft_c)).mean() * (float(t_len) / float(T))
                    if return_p_soft:
                        p_soft_chunks.append(P_soft_c)
                    yr_c, ub_c, C_cur, E_cur = triton_cel_mode_s_forward(
                        P_soft_c,
                        lam[:, t0:t1],
                        omega[:, t0:t1],
                        k_hat[:, t0:t1],
                        dv_err[:, t0:t1],
                        q_hat[:, t0:t1],
                        r_read[:, t0:t1],
                        C_cur,
                        E_cur,
                        reset_mask[:, t0:t1],
                        self.tau,
                        C_anchor=self.C_anchor if self.use_state_anchor else None,
                        E_anchor=self.E_anchor if self.use_state_anchor else None,
                    )
                    y_res_chunks.append(yr_c)
                    u_bar_chunks.append(ub_c)

                y_res = y_res_chunks[0] if len(y_res_chunks) == 1 else torch.cat(y_res_chunks, dim=1)
                u_bar = u_bar_chunks[0] if len(u_bar_chunks) == 1 else torch.cat(u_bar_chunks, dim=1)
                p_soft_ret = (p_soft_chunks[0] if len(p_soft_chunks) == 1 else torch.cat(p_soft_chunks, dim=1)) if return_p_soft else None

            if y_prior_pre is not None:
                o_flat = triton_cel_post_w0(y_prior_pre, y_res, u_bar, dtype=projection_dtype)
            else:
                q_fin = torch.isfinite(q_hat).all(dim=-1, keepdim=True)
                y_prior = torch.where(q_fin, torch.matmul(q_hat.unsqueeze(-2), w0_t).squeeze(-2), torch.zeros_like(dv_err))
                y_read = y_prior + y_res
                o_flat = torch.cat([y_read, u_bar.unsqueeze(-1)], dim=-1).reshape(B, T, self.H * self.m_head)
            aux_fast: dict[str, Any] = {
                **local_aux,
                "write_reject_count": 0,
                "q_nonfinite": 0,
                "solve_nonfinite": 0,
            }
            if s_hit_soft_mean is not None:
                aux_fast["s_hit_soft_mean"] = s_hit_soft_mean
            if route_ent_acc is not None and self.route != "none":
                aux_fast["route_ent_mean"] = route_ent_acc
            if p_soft_ret is not None:
                aux_fast["P_soft"] = p_soft_ret
            return o_flat, (C_cur, E_cur), aux_fast

        q_norm = torch.linalg.norm(inp["q"], dim=-1)

        # §1.2 Prior-centered increments (PyTorch Blelloch fallback / aux / Mode S / FP64)
        # k_hat: [B, T, H, K, A, b_a], omega: [B, T, H, J, A, K] -> permute to [B, T, H, K, J, A]
        om_p = omega.permute(0, 1, 2, 5, 3, 4)
        kkT = k_hat.unsqueeze(-1) * k_hat.unsqueeze(-2)  # [B, T, H, K, A, b_a, b_a]
        vkT = dv_err.unsqueeze(-1) * k_hat.unsqueeze(-2)  # [B, T, H, K, A, m_a, b_a]

        dC = torch.einsum("bthkja,bthkaef->bthjaef", om_p, kkT)
        dE = torch.einsum("bthkja,bthkame->bthjame", om_p, vkT)

        # Reject non-finite writes (§1.3 fallback)
        write_ok = torch.isfinite(dC).flatten(-2).all(dim=-1) & torch.isfinite(dE).flatten(-2).all(dim=-1)
        write_reject_count = int((~write_ok).sum().item()) if track_faults else 0
        dC = torch.where(write_ok.unsqueeze(-1).unsqueeze(-1), dC, torch.zeros_like(dC))
        dE = torch.where(write_ok.unsqueeze(-1).unsqueeze(-1), dE, torch.zeros_like(dE))

        dZ_all = _pack_state_ce(dC, dE, self.b_a, self.m_a)
        Z_cur = _pack_state_ce(C_cur, E_cur, self.b_a, self.m_a)

        c_step = T if (chunk_size is None or chunk_size >= T) else chunk_size
        Z_prime_chunks = []
        p_soft_chunks = []
        z_route_all = inp["z_route"]
        r_gate_all = inp["r_gate"]
        route_ent_acc = torch.zeros((), dtype=dt, device=dev)

        for t0 in range(0, T, c_step):
            t1 = min(T, t0 + c_step)
            lam_c = lam[:, t0:t1]
            dZ_c = dZ_all[:, t0:t1]
            rst_c = reset_mask[:, t0:t1]
            zr_c = None if z_route_all is None else z_route_all[:, t0:t1]
            rg_c = None if r_gate_all is None else r_gate_all[:, t0:t1]

            if self.hard_transport:
                pi_c, pi_inv_c = _compute_route_hard(zr_c, self.route, (B, t1 - t0, self.H), dev)
                Z_prime_c, Z_cur = _CoMovingScanFn.apply(
                    lam_c, dZ_c, Z_cur, rst_c, zr_c, pi_c, pi_inv_c, self.route
                )
            else:
                if self.route == "none":
                    P_soft_c = (
                        torch.eye(self.J, dtype=dt, device=dev)
                        .view(1, 1, 1, self.J, self.J)
                        .expand(B, t1 - t0, self.H, self.J, self.J)
                    )
                else:
                    P_soft_c = self._route_probabilities(zr_c, rg_c, tau_route_eff)
                    route_ent_acc = route_ent_acc + (P_soft_c * (1.0 - P_soft_c)).mean() * (float(t1 - t0) / float(T))
                if return_p_soft:
                    p_soft_chunks.append(P_soft_c)
                if (
                    use_triton
                    and (not self.use_state_anchor)
                    and U.is_cuda
                    and dt == torch.float32
                    and self.J == 8
                    and (self.b_a * self.b_a + self.m_a * self.b_a) == 16
                ):
                    from .triton_cel import triton_cel_mode_s_scan

                    Z_prime_c, Z_cur = triton_cel_mode_s_scan(P_soft_c, lam_c, dZ_c, Z_cur, rst_c)
                else:
                    rst_bool = (rst_c > 0.5).view(B, t1 - t0, 1, 1, 1)
                    # shape: [B, T_c, H, A, J, J]
                    e_c = dZ_c.permute(0, 1, 2, 4, 3, 5)  # [B, T_c, H, A, J, S]
                    Z_init_a = Z_cur.permute(0, 1, 3, 2, 4)  # [B, H, A, J, S]
                    # Compute prefix scan safely across reset boundaries without 0 * NaN propagation (skip sync in CUDA Graph capture)
                    if self.use_state_anchor or ((not U.is_cuda or not torch.cuda.is_current_stream_capturing()) and rst_bool.any()):
                        lam_raw_a = lam_c.permute(0, 1, 2, 4, 3).unsqueeze(-1)  # [B, T_c, H, A, J, 1]
                        M_raw = lam_raw_a * P_soft_c.unsqueeze(3)
                        if self.use_state_anchor:
                            z_anc_a = (
                                _pack_state_ce(self.C_anchor.to(dt), self.E_anchor.to(dt), self.b_a, self.m_a)
                                .permute(0, 2, 1, 3)
                                .unsqueeze(0)
                            )
                        else:
                            z_anc_a = torch.zeros_like(Z_init_a[:1])
                        z_a = Z_init_a
                        zp_list = []
                        for t_i in range(t1 - t0):
                            rst_ti = rst_bool[:, t_i, 0, 0, 0].view(B, 1, 1, 1, 1)
                            z_in = torch.where(rst_ti, z_anc_a.expand_as(z_a), z_a)
                            zp_ti = torch.matmul(M_raw[:, t_i], z_in)
                            zp_list.append(zp_ti)
                            z_a = zp_ti + e_c[:, t_i]
                        Z_prime_a = torch.stack(zp_list, dim=1)
                        Z_prime_c = Z_prime_a.permute(0, 1, 2, 4, 3, 5)
                        Z_cur = z_a.permute(0, 1, 3, 2, 4)
                    else:
                        lam_eff = torch.where(rst_bool, torch.zeros_like(lam_c), lam_c).permute(0, 1, 2, 4, 3).unsqueeze(-1)
                        M_c = lam_eff * P_soft_c.unsqueeze(3)
                        M_pref, e_pref = blelloch_matrix_affine_scan(M_c, e_c)
                        Z_phys_a = torch.matmul(M_pref, Z_init_a.unsqueeze(1)) + e_pref
                        Z_prev_a = torch.cat([Z_init_a.unsqueeze(1), Z_phys_a[:, :-1]], dim=1)
                        Z_prime_a = torch.matmul(M_c, Z_prev_a)
                        Z_prime_c = Z_prime_a.permute(0, 1, 2, 4, 3, 5)
                        Z_cur = Z_phys_a[:, -1].permute(0, 1, 3, 2, 4)

            Z_prime_chunks.append(Z_prime_c)

        Z_prime = torch.cat(Z_prime_chunks, dim=1)
        C_prime, E_prime = _unpack_state_ce(Z_prime, self.b_a, self.m_a)
        C_last, E_last = _unpack_state_ce(Z_cur, self.b_a, self.m_a)

        y_hat, gamma, tilde_gamma, u_bar_per_j, faults = spd_ridge_solve(
            C_prime, E_prime, q_hat, q_norm, W0_eff, self.tau, self.c_a, track_faults=track_faults
        )
        # r_read: [B, T, H, K, J]
        y_read = (r_read.unsqueeze(-1).unsqueeze(-1) * y_hat).sum(dim=-3)      # [B, T, H, K, A, m_a]
        u_bar = (r_read.unsqueeze(-1) * u_bar_per_j).sum(dim=-2)              # [B, T, H, K, A]
        o_pa = torch.cat([y_read, u_bar.unsqueeze(-1)], dim=-1)               # [B, T, H, K, A, m_a + 1]
        o_head = o_pa.reshape(B, T, self.H, self.m_head)
        o_flat = o_head.reshape(B, T, self.H * self.m_head)

        aux: dict[str, Any] = {
            **local_aux,
            "write_reject_count": write_reject_count,
            "q_nonfinite": faults["q_nonfinite"],
            "solve_nonfinite": faults["solve_nonfinite"],
            "s_hit_soft_mean": s_hit_soft_mean,
        }
        if not self.hard_transport and self.route != "none":
            aux["route_ent_mean"] = route_ent_acc
        if return_p_soft and p_soft_chunks:
            aux["P_soft"] = p_soft_chunks[0] if len(p_soft_chunks) == 1 else torch.cat(p_soft_chunks, dim=1)
        if return_aux:
            aux.update(
                {
                    "k": inp["k"],
                    "k_hat": k_hat,
                    "v_tilde": v_tilde,
                    "q": inp["q"],
                    "q_hat": q_hat,
                    "q_norm": q_norm,
                    "r_read": r_read,
                    "tilde_gamma": tilde_gamma,
                    "gamma": gamma,
                    "C_prime": C_prime,
                    "E_prime": E_prime,
                    "g_mask": g_mask,
                    "lam": lam,
                    "omega": omega,
                    "z_route": inp["z_route"],
                    "r_gate": inp["r_gate"],
                }
            )
        return o_flat, (C_last, E_last), aux


class _HardTransportStepFn(torch.autograd.Function):
    """Exact serial step-by-step Schrödinger-frame transport for FP64 oracle reference."""

    @staticmethod
    def forward(ctx: Any, Z_prev_eff: torch.Tensor, z_route: torch.Tensor | None, pi_inv: torch.Tensor, route: str) -> torch.Tensor:
        # Z_prev_eff: [B, H, J, A, S], pi_inv: [B, H, J]
        idx = pi_inv.unsqueeze(-1).unsqueeze(-1).expand_as(Z_prev_eff)
        Z_bar = torch.gather(Z_prev_eff, 2, idx)
        has_route = z_route is not None
        ctx.has_route = has_route
        ctx.route = route
        if has_route:
            ctx.save_for_backward(Z_prev_eff, z_route, pi_inv)
        else:
            ctx.save_for_backward(Z_prev_eff, Z_prev_eff.new_empty(0), pi_inv)
        return Z_bar

    @staticmethod
    def backward(ctx: Any, grad_Z_bar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, None, None]:
        Z_prev_eff, z_route, pi_inv = ctx.saved_tensors
        # State grad: (P_hard)^T @ grad_Z_bar
        grad_Z_prev = torch.zeros_like(Z_prev_eff)
        idx = pi_inv.unsqueeze(-1).unsqueeze(-1).expand_as(grad_Z_bar)
        grad_Z_prev.scatter_(2, idx, grad_Z_bar)
        grad_z_route = None
        if ctx.has_route and ctx.needs_input_grad[1]:
            T_target = torch.einsum("bhjas,bhkas->bhjk", grad_Z_bar.detach(), Z_prev_eff.detach())
            with torch.enable_grad():
                z_d = z_route.detach().requires_grad_(True)
                P_soft = _compute_route_soft(z_d, ctx.route)
                surr = (T_target * P_soft).sum()
                (grad_z_route,) = torch.autograd.grad(surr, z_d)
        return grad_Z_prev, grad_z_route, None, None


def cel_forward_reference_fp64(
    layer: CELLayer,
    x: torch.Tensor,
    state: tuple[torch.Tensor, torch.Tensor] | None = None,
    reset_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Serial step-by-step FP64 Schrödinger reference strictly implementing §1.1–§1.3."""
    B, T, _ = x.shape
    dev = x.device
    dt = torch.float64
    x = x.to(dt)
    C_anc_b = layer.C_anchor.to(dtype=dt, device=dev).unsqueeze(0).expand(B, -1, -1, -1, -1, -1)
    E_anc_b = layer.E_anchor.to(dtype=dt, device=dev).unsqueeze(0).expand(B, -1, -1, -1, -1, -1)
    if state is None:
        C_cur = C_anc_b.clone() if layer.use_state_anchor else torch.zeros_like(C_anc_b)
        E_cur = E_anc_b.clone() if layer.use_state_anchor else torch.zeros_like(E_anc_b)
    else:
        C_cur, E_cur = state[0].to(dt), state[1].to(dt)
    if reset_mask is None:
        reset_mask = torch.zeros((B, T), dtype=dt, device=dev)
    else:
        reset_mask = reset_mask.to(dt)

    tau_route_eff = layer._get_tau_route().to(dtype=dt, device=dev)
    tau_gate_eff = layer._get_tau_gate().to(dtype=dt, device=dev)
    W0_eff = layer._clamp_w0().to(dt)
    U = F.linear(x, layer.W_in.weight.to(dt), layer.W_in.bias.to(dt))
    inp = layer._split_inputs(U)

    outs = []
    for t in range(T):
        # Stage 0: Reset
        rst_t = (reset_mask[:, t] > 0.5).view(B, 1, 1, 1, 1, 1)
        if layer.use_state_anchor:
            C_eff = torch.where(rst_t, C_anc_b, C_cur)
            E_eff = torch.where(rst_t, E_anc_b, E_cur)
        else:
            C_eff = torch.where(rst_t, torch.zeros_like(C_cur), C_cur)
            E_eff = torch.where(rst_t, torch.zeros_like(E_cur), E_cur)
        Z_eff = _pack_state_ce(C_eff, E_eff, layer.b_a, layer.m_a)

        # Normalize / clip / gates at step t
        k_hat = safe_l2_norm(inp["k"][:, t])
        v_tilde = radial_l2_clip(inp["v"][:, t])
        q_norm = torch.linalg.norm(inp["q"][:, t], dim=-1)
        q_hat = safe_l2_norm(inp["q"][:, t])
        r_read = torch.softmax(inp["s_read"][:, t], dim=-1)
        W0_k = torch.einsum("hamn,bhkan->bhkam", W0_eff, k_hat)
        dv_err_t = v_tilde - W0_k

        eta_t = layer._eta_with_surprise(inp["eta"][:, t], dv_err_t, v_tilde.detach())

        if not layer.soft_write_gate:
            lam, omega, _sh, _gm = _WriteGateLocalVJP.apply(
                eta_t, inp["tilde_lam"][:, t], inp["rho"][:, t], layer.c_a, layer.online_single_target
            )
        else:
            g_t = _soft_write_gate_probs(eta_t, tau_gate_eff, layer.slot_compete_write)
            if layer.K == 1:
                s_hit_t = g_t[..., 0]
            elif layer.K == 2:
                s_hit_t = g_t[..., 0] + g_t[..., 1] - g_t[..., 0] * g_t[..., 1]
            else:
                s_hit_t = 1.0 - torch.prod(1.0 - g_t, dim=-1)
            lam = 1.0 - s_hit_t * (1.0 - inp["tilde_lam"][:, t])
            W_tot_t = inp["rho"][:, t] * layer.c_a * (1.0 - lam)
            omega = W_tot_t.unsqueeze(-1) * (g_t / (g_t.sum(dim=-1, keepdim=True) + EPS_GATE))

        # Stage 1: Transport
        zr_t = None if inp["z_route"] is None else inp["z_route"][:, t]
        rg_t = None if inp["r_gate"] is None else inp["r_gate"][:, t]
        if layer.hard_transport:
            _pi_t, pi_inv_t = _compute_route_hard(zr_t, layer.route, (B, layer.H), dev)
            Z_bar = _HardTransportStepFn.apply(Z_eff, zr_t, pi_inv_t, layer.route)
        else:
            if layer.route == "none":
                P_soft_t = torch.eye(layer.J, dtype=dt, device=dev).view(1, 1, layer.J, layer.J).expand(B, layer.H, layer.J, layer.J)
            else:
                P_soft_t = layer._route_probabilities(zr_t, rg_t, tau_route_eff)
            Z_bar = torch.einsum("bhji,bhias->bhjas", P_soft_t, Z_eff)

        C_bar, E_bar = _unpack_state_ce(Z_bar, layer.b_a, layer.m_a)

        # Stage 2: Decay (pre-write readout state)
        C_prime = lam.unsqueeze(-1).unsqueeze(-1) * C_bar
        E_prime = lam.unsqueeze(-1).unsqueeze(-1) * E_bar

        # Stage 3: Pre-write readout
        y_hat, _gamma, _tg, u_bar_per_j, _faults = spd_ridge_solve(
            C_prime, E_prime, q_hat, q_norm, W0_eff, layer.tau, layer.c_a
        )
        y_read = (r_read.unsqueeze(-1).unsqueeze(-1) * y_hat).sum(dim=-3)
        u_bar = (r_read.unsqueeze(-1) * u_bar_per_j).sum(dim=-2)
        o_pa = torch.cat([y_read, u_bar.unsqueeze(-1)], dim=-1)
        out_t = F.linear(o_pa.reshape(B, layer.H * layer.m_head), layer.W_O.weight.to(dt))
        outs.append(out_t)

        # Stage 4: Normal write
        om_p = omega.permute(0, 1, 4, 2, 3)  # [B, H, K, J, A]
        kkT = k_hat.unsqueeze(-1) * k_hat.unsqueeze(-2)
        vkT = dv_err_t.unsqueeze(-1) * k_hat.unsqueeze(-2)
        dC_t = torch.einsum("bhkja,bhkaef->bhjaef", om_p, kkT)
        dE_t = torch.einsum("bhkja,bhkame->bhjame", om_p, vkT)
        write_ok = torch.isfinite(dC_t).flatten(-2).all(dim=-1) & torch.isfinite(dE_t).flatten(-2).all(dim=-1)
        dC_t = torch.where(write_ok.unsqueeze(-1).unsqueeze(-1), dC_t, torch.zeros_like(dC_t))
        dE_t = torch.where(write_ok.unsqueeze(-1).unsqueeze(-1), dE_t, torch.zeros_like(dE_t))
        C_cur = C_prime + dC_t
        E_cur = E_prime + dE_t

    return torch.stack(outs, dim=1), (C_cur, E_cur)
