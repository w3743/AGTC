"""Frontier Academic Litmus Suite I: TEM-Gauge-Continual (Exact Triton Pullback + Micro-Chunk CGCM).

Evaluates 5 parameter-matched architectures (~98K-106K params, d_model=64, 2 layers, 4 heads):
  1. GDN-NegEig       : Flat Euclidean Gated DeltaNet (ICLR 2025 baseline)
  2. Titans-Surprise  : Euclidean GDN + causal surprise momentum S_t (Google 2025)
  3. JEPA-TTT-SGD     : GDN-NegEig + online rolling-window test-time gradient descent (JEPA-TTT 2026)
  4. Gauge-Delta      : Co-moving SO(4)^4 Lie-group pullback transport on 2/4 heads (CGM)
  5. CGCM-Full        : Canonical Cortical Column Bank (K=4 parameter-shared columns) with
                        Dual-Timescale Gauge Continuum Memory (M_fast + M_slow) + Unsupervised
                        Causal Micro-Chunk Adaptive-Resonance Competitive Routing (zero oracle IDs)

Zero oracle world/regime IDs or shift timestamps are provided to any model.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, List

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

if sys.platform == "win32" and "fcntl" not in sys.modules:
    import types
    sys.modules["fcntl"] = types.ModuleType("fcntl")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from runs.cgm_v2.cgm_v2_ops import (
    CHUNK_SIZE,
    _chunk_slices,
    block_diag_from_4x4,
    pullback_so4,
    quat_pair_to_mat4,
    triton_cgm_v2_scan,
)
from runs.neurofield_audit.common import atomic_write_json, protected_snapshot, setup_gpu


# ---------------------------------------------------------------------------
# Environment: SE(2)_4 Discrete Spatial Relational Worlds & Gauge Kinematics
# ---------------------------------------------------------------------------
GRID_N = 5
N_CELLS = GRID_N * GRID_N  # 25
VOCAB_SIZE = 32            # chance = 3.125%
N_ACTIONS = 4              # 0=FWD, 1=LEFT, 2=RIGHT, 3=STAY

_DX = np.array([0, 1, 0, -1], dtype=np.int64)
_DY = np.array([1, 0, -1, 0], dtype=np.int64)
_ACT_PROBS = np.array([0.55, 0.20, 0.20, 0.05], dtype=np.float64)


@dataclass
class EpisodeBatch:
    obs: torch.Tensor
    act: torch.Tensor
    target: torch.Tensor
    valid_mask: torch.Tensor
    revisit_mask: torch.Tensor
    novel_heading_mask: torch.Tensor
    unseen_in_return_mask: torch.Tensor


def _sample_worlds_np(B: int, rng: np.random.Generator) -> np.ndarray:
    noise = rng.random((B, VOCAB_SIZE))
    return np.argsort(noise, axis=-1)[:, :N_CELLS].astype(np.int64)


def _step_kinematics_np(
    x: np.ndarray, y: np.ndarray, th: np.ndarray, act: np.ndarray, kin_id: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_fwd = act == 0
    is_left = (act == 1).astype(np.int64)
    is_right = (act == 2).astype(np.int64)

    if kin_id == 0:
        move_th = th
        dth = is_left - is_right
    elif kin_id == 1:
        move_th = th
        dth = is_right - is_left
    elif kin_id == 2:
        move_th = (th + 1) & 3
        dth = is_left - is_right
    elif kin_id == 3:
        move_th = (th + 2) & 3
        dth = is_right - is_left
    else:
        raise ValueError(f"Unknown kin_id: {kin_id}")

    nx = np.where(is_fwd, (x + _DX[move_th]) % GRID_N, x)
    ny = np.where(is_fwd, (y + _DY[move_th]) % GRID_N, y)
    nth = (th + dth) & 3
    return nx, ny, nth


def generate_segments(
    segments: list[tuple[np.ndarray, int, int, int]],
    rng: np.random.Generator,
    device: torch.device,
) -> EpisodeBatch:
    B = segments[0][0].shape[0]
    T_total = sum(s[3] for s in segments)

    obs = np.empty((B, T_total), dtype=np.int64)
    act = np.empty((B, T_total), dtype=np.int64)
    target = np.empty((B, T_total), dtype=np.int64)
    valid_mask = np.ones((B, T_total), dtype=bool)
    revisit_mask = np.zeros((B, T_total), dtype=bool)
    novel_heading_mask = np.zeros((B, T_total), dtype=bool)
    unseen_in_return_mask = np.zeros((B, T_total), dtype=bool)

    unique_uids = sorted({s[1] for s in segments})
    visited_cell = {uid: np.zeros((B, N_CELLS), dtype=bool) for uid in unique_uids}
    visited_pose = {uid: np.zeros((B, N_CELLS, 4), dtype=bool) for uid in unique_uids}
    visited_in_cur_seg = np.zeros((B, N_CELLS), dtype=bool)

    b_idx = np.arange(B, dtype=np.int64)
    t_cursor = 0
    prev_uid: int | None = None
    x = np.zeros(B, dtype=np.int64)
    y = np.zeros(B, dtype=np.int64)
    th = np.zeros(B, dtype=np.int64)

    for seg_i, (worlds, uid, kin_id, seg_len) in enumerate(segments):
        if prev_uid is None or uid != prev_uid:
            x = rng.integers(0, GRID_N, size=B, dtype=np.int64)
            y = rng.integers(0, GRID_N, size=B, dtype=np.int64)
            th = rng.integers(0, 4, size=B, dtype=np.int64)
            visited_in_cur_seg.fill(False)
            cur_c = x * GRID_N + y
            visited_cell[uid][b_idx, cur_c] = True
            visited_pose[uid][b_idx, cur_c, th] = True
            visited_in_cur_seg[b_idx, cur_c] = True
        prev_uid = uid

        seg_acts = rng.choice(N_ACTIONS, size=(B, seg_len), p=_ACT_PROBS)

        for local_t in range(seg_len):
            t = t_cursor + local_t
            cur_c = x * GRID_N + y
            a_t = seg_acts[:, local_t]
            nx, ny, nth = _step_kinematics_np(x, y, th, a_t, kin_id)
            next_c = nx * GRID_N + ny

            obs[:, t] = worlds[b_idx, cur_c]
            act[:, t] = a_t
            target[:, t] = worlds[b_idx, next_c]

            is_rev = visited_cell[uid][b_idx, next_c]
            seen_pose = visited_pose[uid][b_idx, next_c, nth]
            revisit_mask[:, t] = is_rev
            novel_heading_mask[:, t] = is_rev & (~seen_pose)
            unseen_in_return_mask[:, t] = is_rev & (~visited_in_cur_seg[b_idx, next_c])

            visited_cell[uid][b_idx, next_c] = True
            visited_pose[uid][b_idx, next_c, nth] = True
            visited_in_cur_seg[b_idx, next_c] = True
            x, y, th = nx, ny, nth

        if seg_i + 1 < len(segments) and segments[seg_i + 1][1] != uid:
            valid_mask[:, t_cursor + seg_len - 1] = False
        t_cursor += seg_len

    return EpisodeBatch(
        obs=torch.from_numpy(obs).to(device),
        act=torch.from_numpy(act).to(device),
        target=torch.from_numpy(target).to(device),
        valid_mask=torch.from_numpy(valid_mask).to(device),
        revisit_mask=torch.from_numpy(revisit_mask).to(device),
        novel_heading_mask=torch.from_numpy(novel_heading_mask).to(device),
        unseen_in_return_mask=torch.from_numpy(unseen_in_return_mask).to(device),
    )


def sample_train_batch(B: int, rng: np.random.Generator, device: torch.device) -> EpisodeBatch:
    wa = _sample_worlds_np(B, rng)
    wb = _sample_worlds_np(B, rng)
    ka = int(rng.integers(0, 4))
    kb = (ka + int(rng.integers(1, 4))) % 4
    return generate_segments([(wa, 0, ka, 48), (wb, 1, kb, 48), (wa, 0, ka, 32)], rng, device)


# ---------------------------------------------------------------------------
# TorchScript Inner Scan for Titans-Surprise (non-linear residual feedback)
# ---------------------------------------------------------------------------
@torch.jit.script
def _scan_titans(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    eta_scale: torch.Tensor,
    eta_bias: torch.Tensor,
    gamma: torch.Tensor,
    mu: torch.Tensor,
) -> torch.Tensor:
    B, T, H, d = q.shape
    M = torch.zeros((B, H, d, d), device=q.device, dtype=q.dtype)
    S = torch.zeros((B, H, d, d), device=q.device, dtype=q.dtype)
    mu_vec = mu.squeeze(-1)
    ys = torch.jit.annotate(List[torch.Tensor], [])
    for t in range(T):
        qt = q[:, t]
        kt = k[:, t]
        vt = v[:, t]
        at = alpha[:, t]
        bt = beta[:, t]
        pred_v = torch.matmul(M, kt.unsqueeze(-1)).squeeze(-1)
        err_v = vt - pred_v
        err_norm = torch.sqrt((err_v * err_v).sum(dim=-1) + 1e-12)
        eta = torch.sigmoid(eta_scale * err_norm + eta_bias)
        S = gamma * S + (eta * bt).unsqueeze(-1).unsqueeze(-1) * torch.matmul(err_v.unsqueeze(-1), kt.unsqueeze(-2))
        write_v = (1.0 - mu_vec) * bt.unsqueeze(-1) * vt - (at * bt).unsqueeze(-1) * pred_v
        M = at.unsqueeze(-1).unsqueeze(-1) * M + torch.matmul(write_v.unsqueeze(-1), kt.unsqueeze(-2)) + mu * S
        ys.append(torch.matmul(M, qt.unsqueeze(-1)).squeeze(-1))
    return torch.stack(ys, dim=1)


# ---------------------------------------------------------------------------
# Building Blocks
# ---------------------------------------------------------------------------
def safe_l2(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps * eps)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class FastCausalConv1d(nn.Module):
    """Sequence-parallel & stateful causal kernel=4 depthwise conv (identity-pass init)."""

    def __init__(self, dim: int, k: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.k = k
        self.weight = nn.Parameter(torch.zeros(dim, 1, k))
        self.bias = nn.Parameter(torch.zeros(dim))
        with torch.no_grad():
            self.weight[:, 0, -1] = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        xt_pad = F.pad(xt, (self.k - 1, 0))
        y = F.conv1d(xt_pad, self.weight, self.bias, groups=self.dim)
        return y.transpose(1, 2)

    def forward_with_buf(self, x: torch.Tensor, buf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [N, C, dim], buf: [N, k-1, dim] -> y: [N, C, dim], new_buf: [N, k-1, dim]."""
        hist = torch.cat([buf, x], dim=1)  # [N, (k-1)+C, dim]
        y = F.conv1d(hist.transpose(1, 2), self.weight, self.bias, groups=self.dim).transpose(1, 2)
        new_buf = hist[:, -(self.k - 1):, :]
        return y, new_buf


class SwiGLU(nn.Module):
    def __init__(self, width: int, inner: int = 128) -> None:
        super().__init__()
        self.w1 = nn.Linear(width, inner, bias=False)
        self.w2 = nn.Linear(width, inner, bias=False)
        self.w3 = nn.Linear(inner, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class SeqParallelDeltaLayer(nn.Module):
    """Unified GDN-NegEig / Titans / Gauge-Delta / Dual-Timescale Triton Chunk Layer."""

    def __init__(
        self,
        width: int = 64,
        heads: int = 4,
        inner: int = 128,
        *,
        use_gauge: bool = False,
        h_rot: int = 2,
        use_titans: bool = False,
        use_slow: bool = False,
    ) -> None:
        super().__init__()
        assert width == heads * 16
        self.width = width
        self.heads = heads
        self.d_h = 16
        self.use_gauge = use_gauge
        self.h_rot = h_rot if use_gauge else 0
        self.h_mem = heads - self.h_rot
        self.use_titans = use_titans
        self.use_slow = use_slow

        self.norm1 = RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.conv = FastCausalConv1d(3 * width, k=4)
        self.gates = nn.Linear(width, 2 * heads, bias=True)
        alpha_rates = torch.arange(heads, 0, -1, dtype=torch.float32)
        self.alpha_log = nn.Parameter(alpha_rates.log())
        self.out_gate = nn.Linear(width, width)
        self.out_norm = RMSNorm(self.d_h)
        self.out_proj = nn.Linear(width, width, bias=False)

        with torch.no_grad():
            self.gates.bias[heads:].fill_(-0.5)

        if self.h_rot > 0:
            self.frame_in = nn.Linear(width, self.h_rot * 32, bias=True)
            nn.init.zeros_(self.frame_in.weight)
            nn.init.zeros_(self.frame_in.bias)

        if self.use_titans:
            self.eta_scale = nn.Parameter(torch.full((heads,), 1.0))
            self.eta_bias = nn.Parameter(torch.full((heads,), -0.5))
            self.gamma_raw = nn.Parameter(torch.full((heads,), 0.8))
            self.mu_raw = nn.Parameter(torch.full((heads,), -1.0))

        if self.use_slow:
            self.alpha_slow_raw = nn.Parameter(torch.full((heads,), 5.5))    # sigmoid ~ 0.996
            self.beta_slow_scale = nn.Parameter(torch.full((heads,), -1.1))  # sigmoid ~ 0.25
            self.mix_slow = nn.Parameter(torch.full((heads,), 0.0))          # sigmoid ~ 0.50

        self.norm2 = RMSNorm(width)
        self.ffn = SwiGLU(width, inner=inner)

    def _compute_lr_steps(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = h.shape
        fr = self.frame_in(h).view(B, T, self.h_rot, 4, 2, 4)
        eye_q = torch.tensor([1.0, 0.0, 0.0, 0.0], device=h.device, dtype=h.dtype)
        lr_norm = safe_l2(fr + eye_q)
        return lr_norm.unbind(-2)

    def _triton_scan_raw(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        l_step: torch.Tensor | None,
        r_step: torch.Tensor | None,
        M_init: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = q.shape
        if M_init is None:
            M_init = torch.zeros((B, H, self.d_h, self.d_h), device=q.device, dtype=torch.float32)
        alpha_vec = alpha.float().unsqueeze(-1).expand(-1, -1, -1, self.d_h)
        with torch.autocast(q.device.type, enabled=False):
            if self.h_rot > 0:
                assert l_step is not None and r_step is not None
                k_rot_tilde, q_rot_tilde, Q_end_T_rot = pullback_so4(
                    k[:, :, self.h_mem:].float(),
                    q[:, :, self.h_mem:].float(),
                    l_step.float(),
                    r_step.float(),
                    None,
                    s0=0,
                )
                if self.h_mem > 0:
                    k_scan = torch.cat((k[:, :, :self.h_mem].float(), k_rot_tilde), dim=2)
                    q_scan = torch.cat((q[:, :, :self.h_mem].float(), q_rot_tilde), dim=2)
                else:
                    k_scan, q_scan = k_rot_tilde, q_rot_tilde
                y_f, M_new_f = triton_cgm_v2_scan(
                    k_scan, q_scan, v.float(), alpha_vec, beta.float(), Q_end_T_rot, None, M_init.float(), s0=0, h_mem=self.h_mem
                )
            else:
                n_chunks = len(_chunk_slices(T, 0, CHUNK_SIZE))
                Q_end_T_rot = q.new_empty((B, n_chunks, 0, 4, 4, 4), dtype=torch.float32)
                y_f, M_new_f = triton_cgm_v2_scan(
                    k.float(), q.float(), v.float(), alpha_vec, beta.float(), Q_end_T_rot, None, M_init.float(), s0=0, h_mem=H
                )
        return y_f.to(q.dtype), M_new_f.to(q.dtype)

    def triton_dual_chunk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        l_step: torch.Tensor | None,
        r_step: torch.Tensor | None,
        M_f_in: torch.Tensor,
        M_s_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Fast & Slow Gauge-Delta over micro-chunk [N, C, H, 16] sharing one SO(4)^4 pullback."""
        N, C, H, _ = q.shape
        with torch.autocast(q.device.type, enabled=False):
            if self.h_rot > 0:
                assert l_step is not None and r_step is not None
                k_rot_tilde, q_rot_tilde, Q_end_T_rot = pullback_so4(
                    k[:, :, self.h_mem:].float(),
                    q[:, :, self.h_mem:].float(),
                    l_step.float(),
                    r_step.float(),
                    None,
                    s0=0,
                )
                k_scan = torch.cat((k[:, :, :self.h_mem].float(), k_rot_tilde), dim=2) if self.h_mem > 0 else k_rot_tilde
                q_scan = torch.cat((q[:, :, :self.h_mem].float(), q_rot_tilde), dim=2) if self.h_mem > 0 else q_rot_tilde
            else:
                k_scan, q_scan = k.float(), q.float()
                n_chunks = len(_chunk_slices(C, 0, CHUNK_SIZE))
                Q_end_T_rot = q.new_empty((N, n_chunks, 0, 4, 4, 4), dtype=torch.float32)

            v_f = v.float()
            beta_f = beta.float()
            alpha_f_vec = alpha.float().unsqueeze(-1).expand(-1, -1, -1, self.d_h)
            y_fast, M_f_out = triton_cgm_v2_scan(
                k_scan, q_scan, v_f, alpha_f_vec, beta_f, Q_end_T_rot, None, M_f_in.float(), s0=0, h_mem=self.h_mem
            )

            a_slow = torch.sigmoid(self.alpha_slow_raw.float()).view(1, 1, H, 1).expand(N, C, H, self.d_h)
            b_slow = beta_f * torch.sigmoid(self.beta_slow_scale.float()).view(1, 1, H)
            y_slow, M_s_out = triton_cgm_v2_scan(
                k_scan, q_scan, v_f, a_slow, b_slow, Q_end_T_rot, None, M_s_in.float(), s0=0, h_mem=self.h_mem
            )

            mix = torch.sigmoid(self.mix_slow.float()).view(1, 1, H, 1)
            y_comb = (y_fast + mix * y_slow).to(q.dtype)
        return y_comb, M_f_out.to(q.dtype), M_s_out.to(q.dtype)

    def precompute_seq(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        B, T, _ = x.shape
        h = self.norm1(x)
        qkv_raw = self.conv(self.qkv(h))
        q, k, v = qkv_raw.split(self.width, dim=-1)
        q = safe_l2(F.silu(q).view(B, T, self.heads, self.d_h))
        k = safe_l2(F.silu(k).view(B, T, self.heads, self.d_h))
        v = v.view(B, T, self.heads, self.d_h)
        a_raw, b_raw = self.gates(h).split(self.heads, dim=-1)
        alpha = torch.exp(-self.alpha_log.exp() * F.softplus(a_raw))
        beta = 2.0 * torch.sigmoid(b_raw)
        out_gate_act = F.silu(self.out_gate(h)).view(B, T, self.heads, self.d_h)
        if self.h_rot > 0:
            l_step, r_step = self._compute_lr_steps(h)
        else:
            l_step = r_step = None
        return q, k, v, alpha, beta, l_step, r_step, out_gate_act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q, k, v, alpha, beta, l_step, r_step, out_gate_act = self.precompute_seq(x)
        if self.use_titans:
            gamma = torch.sigmoid(self.gamma_raw).view(1, self.heads, 1, 1)
            mu = torch.sigmoid(self.mu_raw).view(1, self.heads, 1, 1)
            y_h = _scan_titans(q, k, v, alpha, beta, self.eta_scale, self.eta_bias, gamma, mu)
        else:
            y_h, _ = self._triton_scan_raw(q, k, v, alpha, beta, l_step, r_step, None)
        y = (self.out_norm(y_h) * out_gate_act).reshape(B, T, self.width)
        x = x + self.out_proj(y)
        x = x + self.ffn(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# 5 Parameter-Matched Models
# ---------------------------------------------------------------------------
class BaseRecurrentWorldModel(nn.Module):
    def __init__(
        self,
        width: int = 64,
        heads: int = 4,
        inner: int = 128,
        *,
        use_gauge: bool = False,
        use_titans: bool = False,
    ) -> None:
        super().__init__()
        self.obs_emb = nn.Embedding(VOCAB_SIZE, width)
        self.act_emb = nn.Embedding(N_ACTIONS, width)
        self.layer0 = SeqParallelDeltaLayer(width, heads, inner, use_gauge=use_gauge, h_rot=2, use_titans=use_titans)
        self.layer1 = SeqParallelDeltaLayer(width, heads, inner, use_gauge=use_gauge, h_rot=2, use_titans=use_titans)
        self.out_norm = RMSNorm(width)
        self.head = nn.Linear(width, VOCAB_SIZE, bias=False)

    def forward(self, obs: torch.Tensor, act: torch.Tensor, target: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
        x = self.obs_emb(obs) + self.act_emb(act)
        x = self.layer0(x)
        x = self.layer1(x)
        return self.head(self.out_norm(x)), {}


class CGCMWorldModel(nn.Module):
    """Canonical Cortical Column Bank (K=4, Hard WTA + Adaptive-Resonance Hysteresis)."""

    def __init__(
        self,
        width: int = 64,
        heads: int = 4,
        inner: int = 128,
        n_cols: int = 4,
        rho_step: float = 0.65,
        theta_novel: float = 3.05,
        delta_switch: float = 0.45,
        grace_u: float = 0.85,
    ) -> None:
        super().__init__()
        self.width = width
        self.heads = heads
        self.d_h = 16
        self.n_cols = n_cols
        self.rho_step = rho_step
        self.theta_novel = theta_novel
        self.delta_switch = delta_switch
        self.grace_u = grace_u

        self.obs_emb = nn.Embedding(VOCAB_SIZE, width)
        self.act_emb = nn.Embedding(N_ACTIONS, width)
        self.layer0 = SeqParallelDeltaLayer(width, heads, inner, use_gauge=True, h_rot=2, use_titans=False, use_slow=True)
        self.layer1 = SeqParallelDeltaLayer(width, heads, inner, use_gauge=True, h_rot=2, use_titans=False, use_slow=True)
        self.out_norm = RMSNorm(width)
        self.head = nn.Linear(width, VOCAB_SIZE, bias=False)

    def forward(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        chunk_size: int = 8,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        B, T = obs.shape
        K = self.n_cols
        H, d = self.heads, self.d_h
        D = self.width
        dev = obs.device

        x_seq = self.obs_emb(obs) + self.act_emb(act)
        dtype = x_seq.dtype
        q0_all, k0_all, v0_all, a0_all, b0_all, l0_all, r0_all, g0_all = self.layer0.precompute_seq(x_seq)

        M0_f = torch.zeros((B, K, H, d, d), device=dev, dtype=dtype)
        M0_s = torch.zeros((B, K, H, d, d), device=dev, dtype=dtype)
        M1_f = torch.zeros((B, K, H, d, d), device=dev, dtype=dtype)
        M1_s = torch.zeros((B, K, H, d, d), device=dev, dtype=dtype)
        conv1_buf = torch.zeros((B, K, 3, 3 * D), device=dev, dtype=dtype)

        cur_col = torch.zeros(B, device=dev, dtype=torch.long)
        used_mask = torch.zeros((B, K), device=dev, dtype=torch.bool)
        used_mask[:, 0] = True
        E_state = torch.full((B, K), self.theta_novel, device=dev, dtype=dtype)
        U_state = torch.zeros((B, K), device=dev, dtype=dtype)
        U_state[:, 0] = 0.05

        log_probs_ens_chunks: list[torch.Tensor] = []
        aux_loss_chunks: list[torch.Tensor] = []
        w_step_hist: list[torch.Tensor] = []

        def _expK(t: torch.Tensor) -> torch.Tensor:
            return t.unsqueeze(1).expand(B, K, *t.shape[1:]).reshape(B * K, *t.shape[1:])

        for c0 in range(0, T, chunk_size):
            c1 = min(T, c0 + chunk_size)
            c_len = c1 - c0

            # 1) Non-destructive Layer 0 chunk probe across all K columns
            y0_c, M0_f_c, M0_s_c = self.layer0.triton_dual_chunk(
                _expK(q0_all[:, c0:c1]),
                _expK(k0_all[:, c0:c1]),
                _expK(v0_all[:, c0:c1]),
                _expK(a0_all[:, c0:c1]),
                _expK(b0_all[:, c0:c1]),
                _expK(l0_all[:, c0:c1]) if l0_all is not None else None,
                _expK(r0_all[:, c0:c1]) if r0_all is not None else None,
                M0_f.reshape(B * K, H, d, d),
                M0_s.reshape(B * K, H, d, d),
            )
            y0_c = (self.layer0.out_norm(y0_c) * _expK(g0_all[:, c0:c1])).reshape(B * K, c_len, D)
            x0_c = _expK(x_seq[:, c0:c1])
            h0_mid = x0_c + self.layer0.out_proj(y0_c)
            h0_c = h0_mid + self.layer0.ffn(self.layer0.norm2(h0_mid))

            # 2) Non-destructive Layer 1 chunk probe across all K columns
            l1 = self.layer1
            h1_in = l1.norm1(h0_c)
            qkv1, conv1_buf_c = l1.conv.forward_with_buf(l1.qkv(h1_in), conv1_buf.reshape(B * K, 3, 3 * D))
            q1, k1, v1 = qkv1.split(D, dim=-1)
            q1 = safe_l2(F.silu(q1).view(B * K, c_len, H, d))
            k1 = safe_l2(F.silu(k1).view(B * K, c_len, H, d))
            v1 = v1.view(B * K, c_len, H, d)
            a1_raw, b1_raw = l1.gates(h1_in).split(H, dim=-1)
            a1 = torch.exp(-l1.alpha_log.exp() * F.softplus(a1_raw))
            b1 = 2.0 * torch.sigmoid(b1_raw)
            g1 = F.silu(l1.out_gate(h1_in)).view(B * K, c_len, H, d)
            l1_step, r1_step = l1._compute_lr_steps(h1_in) if l1.h_rot > 0 else (None, None)

            y1_c, M1_f_c, M1_s_c = l1.triton_dual_chunk(
                q1, k1, v1, a1, b1, l1_step, r1_step,
                M1_f.reshape(B * K, H, d, d),
                M1_s.reshape(B * K, H, d, d),
            )
            y1_c = (l1.out_norm(y1_c) * g1).reshape(B * K, c_len, D)
            h1_mid = h0_c + l1.out_proj(y1_c)
            h1_c = h1_mid + l1.ffn(l1.norm2(h1_mid))
            col_logits = self.head(self.out_norm(h1_c)).view(B, K, c_len, VOCAB_SIZE)

            # 3) Strictly causal prediction using incumbent cur_col
            log_p_cols = F.log_softmax(col_logits, dim=-1)
            w_cur = F.one_hot(cur_col, K).to(dtype)
            ens_log_prob = (log_p_cols * w_cur.view(B, K, 1, 1)).sum(dim=1)
            log_probs_ens_chunks.append(ens_log_prob)
            w_step_hist.append(w_cur.unsqueeze(1).expand(B, c_len, K))

            # 4) Post-observation Adaptive-Resonance Hysteresis routing (no oracle IDs)
            tgt_c = target[:, c0:c1].view(B, 1, c_len, 1).expand(B, K, c_len, 1)
            ce_step = -torch.gather(log_p_cols, -1, tgt_c).squeeze(-1)  # [B, K, c_len]
            vm_c = valid_mask[:, c0:c1].to(dtype)
            v_sum = vm_c.sum(dim=-1, keepdim=True)  # [B, 1]
            ce_chunk = (ce_step * vm_c.unsqueeze(1)).sum(dim=-1) / v_sum.clamp_min(1.0)
            has_valid = v_sum.squeeze(-1) > 0.5

            with torch.no_grad():
                ce_clamped = ce_chunk.detach().clamp(0.0, 4.0)
                rho_c = self.rho_step ** float(c_len)
                E_upd = rho_c * E_state + (1.0 - rho_c) * ce_clamped
                E_state = torch.where(has_valid.unsqueeze(-1) & used_mask, E_upd, E_state)

                used_scores = torch.where(used_mask, E_state, torch.full_like(E_state, 1e4))
                best_used_err, best_used_col = used_scores.min(dim=-1)
                cur_err = E_state.gather(1, cur_col.unsqueeze(1)).squeeze(1)
                cur_u = U_state.gather(1, cur_col.unsqueeze(1)).squeeze(1)

                used_inst_scores = torch.where(used_mask, ce_clamped, torch.full_like(ce_clamped, 1e4))
                best_inst_err, best_inst_col = used_inst_scores.min(dim=-1)
                cur_inst_err = ce_clamped.gather(1, cur_col.unsqueeze(1)).squeeze(1)

                unused = ~used_mask
                has_unused = unused.any(dim=-1)
                first_unused_col = unused.to(torch.int64).argmax(dim=-1)

                ema_recall = (
                    has_valid
                    & (best_used_col != cur_col)
                    & (best_used_err < cur_err - self.delta_switch)
                    & (best_used_err < self.theta_novel)
                )
                inst_recall = (
                    has_valid
                    & (best_inst_col != cur_col)
                    & (best_inst_err < cur_inst_err - self.delta_switch)
                    & (best_inst_err < 2.50)
                )
                recall_hit = ema_recall | inst_recall
                recalled_col = torch.where(inst_recall, best_inst_col, best_used_col)

                recruit_hit = (
                    has_valid
                    & (~recall_hit)
                    & (cur_err > self.theta_novel)
                    & (cur_u >= self.grace_u)
                    & has_unused
                )
                new_col = torch.where(
                    recall_hit, recalled_col, torch.where(recruit_hit, first_unused_col, cur_col)
                )

                rec_mask = F.one_hot(new_col, K).bool() & recruit_hit.unsqueeze(-1)
                used_mask = used_mask | rec_mask
                E_state = torch.where(rec_mask, ce_clamped, E_state)
                inst_snap_mask = F.one_hot(new_col, K).bool() & inst_recall.unsqueeze(-1)
                E_state = torch.where(inst_snap_mask, ce_clamped, E_state)

                w_hard = F.one_hot(new_col, K).to(dtype)
                U_state = (U_state + 0.025 * float(c_len) * w_hard).clamp_max(2.0)

            aux_chunk = (w_hard.unsqueeze(-1) * ce_step).sum(dim=1)
            aux_loss_chunks.append(aux_chunk)

            # 5) Hard Winner-Take-All Zero-Drift State Commit (dormant columns stay 100% frozen)
            wh_mat = w_hard.view(B, K, 1, 1, 1)
            wh_buf = w_hard.view(B, K, 1, 1)
            M0_f = (1.0 - wh_mat) * M0_f + wh_mat * M0_f_c.view(B, K, H, d, d)
            M0_s = (1.0 - wh_mat) * M0_s + wh_mat * M0_s_c.view(B, K, H, d, d)
            M1_f = (1.0 - wh_mat) * M1_f + wh_mat * M1_f_c.view(B, K, H, d, d)
            M1_s = (1.0 - wh_mat) * M1_s + wh_mat * M1_s_c.view(B, K, H, d, d)
            conv1_buf = (1.0 - wh_buf) * conv1_buf + wh_buf * conv1_buf_c.view(B, K, 3, 3 * D)
            cur_col = new_col

        return torch.cat(log_probs_ens_chunks, dim=1), {
            "aux_col_loss": torch.cat(aux_loss_chunks, dim=1),
            "w_seq": torch.cat(w_step_hist, dim=1),
        }


# ---------------------------------------------------------------------------
# JEPA-TTT-SGD Evaluation Baseline
# ---------------------------------------------------------------------------
def eval_jepa_ttt_sgd(
    pretrained_gdn: BaseRecurrentWorldModel,
    batch: EpisodeBatch,
    lr_ttt: float = 5e-3,
    window: int = 16,
    stride: int = 4,
) -> tuple[torch.Tensor, float]:
    B, T = batch.obs.shape
    dev = batch.obs.device
    base_model = copy.deepcopy(pretrained_gdn).to(dev)
    for p in base_model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        x_in = base_model.obs_emb(batch.obs) + base_model.act_emb(batch.act)
        h0_seq = base_model.layer0(x_in)
        l1 = base_model.layer1
        q, k, v, alpha, beta, l_step, r_step, out_gate_act = l1.precompute_seq(h0_seq)
        y_h, _ = l1._triton_scan_raw(q, k, v, alpha, beta, l_step, r_step, None)
        y_seq = (l1.out_norm(y_h) * out_gate_act).reshape(B, T, l1.width).detach()
        h0_seq = h0_seq.detach()

    D = l1.width
    l1_out_w = l1.out_proj.weight.detach().t().unsqueeze(0).expand(B, D, D).clone().requires_grad_(True)
    head_w = base_model.head.weight.detach().t().unsqueeze(0).expand(B, D, VOCAB_SIZE).clone().requires_grad_(True)
    opt = torch.optim.Adam([l1_out_w, head_w], lr=lr_ttt)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    preds = []
    for t in range(T):
        with torch.no_grad():
            h_mid = h0_seq[:, t, :] + torch.bmm(y_seq[:, t:t+1, :], l1_out_w).squeeze(1)
            h1_t = h_mid + l1.ffn(l1.norm2(h_mid))
            logits_t = torch.bmm(base_model.out_norm(h1_t).unsqueeze(1), head_w).squeeze(1)
            preds.append(logits_t.argmax(dim=-1))

        if (t + 1) % stride == 0:
            s = max(0, t + 1 - window)
            opt.zero_grad(set_to_none=True)
            h_mid_w = h0_seq[:, s:t+1, :] + torch.bmm(y_seq[:, s:t+1, :], l1_out_w)
            h1_w = h_mid_w + l1.ffn(l1.norm2(h_mid_w))
            logits_w = torch.bmm(base_model.out_norm(h1_w), head_w)
            ce_w = F.cross_entropy(
                logits_w.reshape(-1, VOCAB_SIZE),
                batch.target[:, s:t+1].reshape(-1),
                reduction="none",
            ).view(B, -1)
            m_w = batch.valid_mask[:, s:t+1].to(y_seq.dtype)
            loss_sum = (ce_w * m_w).sum() / float(B)
            loss_sum.backward()
            torch.nn.utils.clip_grad_norm_([l1_out_w, head_w], 1.0)
            opt.step()

    if dev.type == "cuda":
        torch.cuda.synchronize()
    ms_step = (time.perf_counter() - t0) * 1000.0 / T
    return torch.stack(preds, dim=1), ms_step


# ---------------------------------------------------------------------------
# OOD Evaluation & Main
# ---------------------------------------------------------------------------
def _masked_acc(preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    cnt = int(mask.sum().item())
    if cnt == 0:
        return 0.0
    return float(((preds == target) & mask).sum().item()) / float(cnt)


def evaluate_model_suite(
    name: str,
    model: nn.Module,
    probes: dict[str, EpisodeBatch],
    device: torch.device,
    *,
    is_ttt: bool = False,
    ttt_lr: float = 5e-3,
) -> dict[str, Any]:
    res: dict[str, Any] = {}

    def _run_probe(b: EpisodeBatch) -> tuple[torch.Tensor, float, dict[str, Any]]:
        if is_ttt:
            preds, ms_step = eval_jepa_ttt_sgd(model, b, lr_ttt=ttt_lr, window=16, stride=4)
            return preds, ms_step, {}
        model.eval()
        with torch.no_grad():
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if isinstance(model, CGCMWorldModel):
                out, info = model(b.obs, b.act, b.target, b.valid_mask, chunk_size=4)
            else:
                out, info = model(b.obs, b.act, b.target)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms_step = (time.perf_counter() - t0) * 1000.0 / b.obs.shape[1]
            return out.argmax(dim=-1), ms_step, info

    b1 = probes["probe1"]
    p1, ms1, _ = _run_probe(b1)
    res["probe1"] = {
        "revisit_acc": _masked_acc(p1, b1.target, b1.valid_mask & b1.revisit_mask),
        "novel_heading_revisit_acc": _masked_acc(p1, b1.target, b1.valid_mask & b1.novel_heading_mask),
        "first_visit_acc": _masked_acc(p1, b1.target, b1.valid_mask & (~b1.revisit_mask)),
        "ms_per_step_B32": ms1,
    }

    b2 = probes["probe2"]
    p2, ms2, _ = _run_probe(b2)
    t2 = torch.arange(b2.obs.shape[1], device=device).unsqueeze(0)
    res["probe2"] = {
        "pre_shift_revisit": _masked_acc(p2, b2.target, b2.valid_mask & b2.revisit_mask & (t2 < 80)),
        "post_shift_early_80_110": _masked_acc(p2, b2.target, b2.valid_mask & b2.revisit_mask & (t2 >= 80) & (t2 < 110)),
        "post_shift_late_110_160": _masked_acc(p2, b2.target, b2.valid_mask & b2.revisit_mask & (t2 >= 110)),
        "ms_per_step_B32": ms2,
    }

    b3 = probes["probe3"]
    p3, ms3, info3 = _run_probe(b3)
    t3 = torch.arange(b3.obs.shape[1], device=device).unsqueeze(0)
    w1_init = _masked_acc(p3, b3.target, b3.valid_mask & b3.revisit_mask & (t3 < 80))
    w2_rev = _masked_acc(p3, b3.target, b3.valid_mask & b3.revisit_mask & (t3 >= 80) & (t3 < 160))
    w3_rev = _masked_acc(p3, b3.target, b3.valid_mask & b3.revisit_mask & (t3 >= 160) & (t3 < 240))
    w1_ret_f20 = _masked_acc(p3, b3.target, b3.valid_mask & b3.revisit_mask & (t3 >= 240) & (t3 < 260))
    w1_ret_f20_unseen = _masked_acc(
        p3, b3.target, b3.valid_mask & b3.unseen_in_return_mask & (t3 >= 240) & (t3 < 260)
    )
    w1_ret_full = _masked_acc(p3, b3.target, b3.valid_mask & b3.revisit_mask & (t3 >= 240))
    probe3_dict: dict[str, Any] = {
        "W1_init_revisit": w1_init,
        "W2_revisit": w2_rev,
        "W3_revisit": w3_rev,
        "W1_return_first20": w1_ret_f20,
        "W1_return_first20_unseen": w1_ret_f20_unseen,
        "W1_return_full": w1_ret_full,
        "BWT_first20": w1_ret_f20 - w1_init,
        "ms_per_step_B32": ms3,
    }

    if "w_seq" in info3:
        w_seq = info3["w_seq"]
        col_usage = {}
        for pname, s0, s1 in [("W1_init", 0, 80), ("W2", 80, 160), ("W3", 160, 240), ("W1_ret", 240, 320)]:
            mean_w = w_seq[:, s0:s1, :].mean(dim=(0, 1))
            dom_share = w_seq[:, s0:s1, :].argmax(dim=-1)
            hist = [(dom_share == c).float().mean().item() for c in range(w_seq.shape[-1])]
            col_usage[pname] = {
                "mean_resp": [round(float(v), 4) for v in mean_w.tolist()],
                "dom_frac": [round(float(v), 4) for v in hist],
            }
        entropy = -(w_seq * torch.log(w_seq.clamp_min(1e-8))).sum(dim=-1).mean().item()
        probe3_dict["phase_col_usage"] = col_usage
        probe3_dict["mean_routing_entropy"] = float(entropy)

    res["probe3"] = probe3_dict
    return res


def build_eval_probes(B_eval: int, seed: int, device: torch.device) -> dict[str, EpisodeBatch]:
    rng = np.random.default_rng(seed)
    w1_p1 = _sample_worlds_np(B_eval, rng)
    probe1 = generate_segments([(w1_p1, 0, 0, 120)], rng, device)

    w1_p2 = _sample_worlds_np(B_eval, rng)
    probe2 = generate_segments([(w1_p2, 0, 0, 80), (w1_p2, 0, 1, 80)], rng, device)

    w1_p3 = _sample_worlds_np(B_eval, rng)
    w2_p3 = _sample_worlds_np(B_eval, rng)
    w3_p3 = _sample_worlds_np(B_eval, rng)
    probe3 = generate_segments(
        [(w1_p3, 0, 0, 80), (w2_p3, 1, 1, 80), (w3_p3, 2, 2, 80), (w1_p3, 0, 0, 80)],
        rng,
        device,
    )
    return {"probe1": probe1, "probe2": probe2, "probe3": probe3}


def train_model(
    name: str,
    model: nn.Module,
    device: torch.device,
    *,
    steps: int = 600,
    batch_size: int = 64,
    lr: float = 3e-3,
    seed: int = 0,
) -> tuple[float, float]:
    model.to(device)
    model.train()
    rng = np.random.default_rng(seed + 101)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    t_start = time.perf_counter()
    t_step10 = t_start
    last_loss = 0.0
    for step in range(1, steps + 1):
        batch = sample_train_batch(batch_size, rng, device)
        opt.zero_grad(set_to_none=True)

        if isinstance(model, CGCMWorldModel):
            log_probs, info = model(batch.obs, batch.act, batch.target, batch.valid_mask, chunk_size=8)
            nll = F.nll_loss(
                log_probs.reshape(-1, VOCAB_SIZE),
                batch.target.reshape(-1),
                reduction="none",
            ).view_as(batch.target)
            mask = batch.valid_mask.to(nll.dtype)
            weight = mask * torch.where(
                batch.unseen_in_return_mask, 2.5, torch.where(batch.revisit_mask, 1.5, 0.5)
            )
            main_loss = (nll * weight).sum() / weight.sum().clamp_min(1.0)
            aux_loss = (info["aux_col_loss"] * weight).sum() / weight.sum().clamp_min(1.0)
            loss = main_loss + 0.25 * aux_loss
        else:
            logits, _ = model(batch.obs, batch.act, batch.target)
            ce = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                batch.target.reshape(-1),
                reduction="none",
            ).view_as(batch.target)
            mask = batch.valid_mask.to(ce.dtype)
            weight = mask * torch.where(
                batch.unseen_in_return_mask, 2.5, torch.where(batch.revisit_mask, 1.5, 0.5)
            )
            loss = (ce * weight).sum() / weight.sum().clamp_min(1.0)

        if not torch.isfinite(loss):
            raise RuntimeError(f"[{name}] Non-finite loss at step {step}: {loss.item()}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

        if step == 10:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_step10 = time.perf_counter()
        elif step == 100:
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            dt_steady = now - t_step10
            proj_s = dt_steady * ((steps - 10) / 90.0) + (t_step10 - t_start)
            print(f"  [{name:<16s} | step  100/{steps}] loss={last_loss:.4f} elapsed={now-t_start:.1f}s (proj={proj_s:.1f}s)", flush=True)
            if proj_s > 280.0:
                raise RuntimeError(f"[{name}] Projected wall time {proj_s:.1f}s exceeds 280s budget")
        elif step in (300, steps):
            if device.type == "cuda":
                torch.cuda.synchronize()
            print(f"  [{name:<16s} | step {step:4d}/{steps}] loss={last_loss:.4f} elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    return last_loss, time.perf_counter() - t_start


def smoke_test_cgcm_triton(device: torch.device) -> None:
    m = CGCMWorldModel(64, 4, 128, n_cols=4).to(device)
    obs = torch.randint(0, VOCAB_SIZE, (2, 16), device=device)
    act = torch.randint(0, N_ACTIONS, (2, 16), device=device)
    tgt = torch.randint(0, VOCAB_SIZE, (2, 16), device=device)
    vm = torch.ones((2, 16), device=device, dtype=torch.bool)
    for cs in (4, 8):
        lp, info = m(obs, act, tgt, vm, chunk_size=cs)
        assert lp.shape == (2, 16, VOCAB_SIZE) and torch.isfinite(lp).all()
        (lp.mean() + info["aux_col_loss"].mean()).backward()
        m.zero_grad(set_to_none=True)
    print("[Smoke] Triton dual-timescale micro-chunk (chunk=4, 8) PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-cgcm", action="store_true", help="Train/eval only CGCM-Full and update existing JSON.")
    args = parser.parse_args()

    runtime_info = setup_gpu()
    device = torch.device("cuda")
    torch.manual_seed(0)
    prot_before = protected_snapshot()

    smoke_test_cgcm_triton(device)

    B_eval = 32
    probes = build_eval_probes(B_eval=B_eval, seed=9999, device=device)
    dev_probes = build_eval_probes(B_eval=8, seed=7777, device=device)

    all_specs = [
        ("GDN-NegEig", lambda: BaseRecurrentWorldModel(64, 4, 128, use_gauge=False, use_titans=False)),
        ("Titans-Surprise", lambda: BaseRecurrentWorldModel(64, 4, 128, use_gauge=False, use_titans=True)),
        ("Gauge-Delta", lambda: BaseRecurrentWorldModel(64, 4, 128, use_gauge=True, use_titans=False)),
        ("CGCM-Full", lambda: CGCMWorldModel(64, 4, 128, n_cols=4, rho_step=0.65, theta_novel=3.05, delta_switch=0.45, grace_u=0.85)),
    ]

    out_path = os.path.join(_THIS_DIR, "exp1_tem_gauge_continual_results.json")
    expected_cfg = {
        "d_model": 64,
        "n_layers": 2,
        "n_heads": 4,
        "d_head": 16,
        "vocab_size": VOCAB_SIZE,
        "chance_acc": 1.0 / VOCAB_SIZE,
        "train_steps": 600,
        "batch_size": 64,
        "lr": 3e-3,
        "eval_B": B_eval,
        "train_schedule": "W_a(48)->W_b(48)->W_a(32)",
    }

    if args.only_cgcm and os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        assert results.get("config") == expected_cfg, "Existing JSON config mismatch!"
        specs = [s for s in all_specs if s[0] == "CGCM-Full"]
        print("=== Academic Litmus Suite I (--only-cgcm Hard-WTA Update) ===", flush=True)
    else:
        specs = all_specs
        results = {
            "experiment": "cgcm_academic_litmus_1_tem_gauge_continual",
            "status": "running",
            "runtime": runtime_info,
            "protected_before": prot_before,
            "config": expected_cfg,
            "models": {},
        }
        print(f"=== Academic Litmus Suite I (Triton Micro-Chunk CGCM): TEM-Gauge-Continual on {runtime_info['gpu_name']} ===", flush=True)

    trained_models: dict[str, nn.Module] = {}
    total_t0 = time.perf_counter()

    for name, ctor in specs:
        torch.manual_seed(0)
        model = ctor()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n>>> Training {name} (params={n_params:,})", flush=True)
        final_loss, train_wall = train_model(name, model, device, steps=600, batch_size=64, lr=3e-3, seed=0)
        trained_models[name] = model
        eval_res = evaluate_model_suite(name, model, probes, device, is_ttt=False)
        results["models"][name] = {
            "params": n_params,
            "final_train_loss": final_loss,
            "train_wall_s": train_wall,
            **eval_res,
        }
        p1, p2, p3 = eval_res["probe1"], eval_res["probe2"], eval_res["probe3"]
        print(
            f"  [EVAL {name:<15s}] P1_rev={p1['revisit_acc']:.4f} P1_novHead={p1['novel_heading_revisit_acc']:.4f} | "
            f"P2_early={p2['post_shift_early_80_110']:.4f} P2_late={p2['post_shift_late_110_160']:.4f} | "
            f"P3_W1={p3['W1_init_revisit']:.4f} P3_ret20={p3['W1_return_first20']:.4f} P3_unseen20={p3['W1_return_first20_unseen']:.4f} BWT20={p3['BWT_first20']:+.4f}",
            flush=True,
        )
        if "phase_col_usage" in p3:
            print(f"  [CGCM Routing] {json.dumps(p3['phase_col_usage'])}", flush=True)

    if not (args.only_cgcm and "JEPA-TTT-SGD" in results["models"]):
        print("\n>>> Tuning & Evaluating JEPA-TTT-SGD (on pretrained GDN-NegEig)", flush=True)
        gdn_model = trained_models["GDN-NegEig"]
        best_lr, best_dev_score = 5e-3, -1.0
        for cand_lr in (5e-3, 1e-2, 2e-2):
            dev_out = evaluate_model_suite("JEPA-TTT-dev", gdn_model, dev_probes, device, is_ttt=True, ttt_lr=cand_lr)
            sc = dev_out["probe2"]["post_shift_late_110_160"] + dev_out["probe3"]["W1_return_first20"]
            print(f"  [TTT Dev lr={cand_lr:.0e}] P2_late={dev_out['probe2']['post_shift_late_110_160']:.4f} P3_ret20={dev_out['probe3']['W1_return_first20']:.4f}", flush=True)
            if sc > best_dev_score:
                best_dev_score = sc
                best_lr = cand_lr

        ttt_res = evaluate_model_suite("JEPA-TTT-SGD", gdn_model, probes, device, is_ttt=True, ttt_lr=best_lr)
        results["models"]["JEPA-TTT-SGD"] = {
            "params": results["models"]["GDN-NegEig"]["params"],
            "ttt_lr": best_lr,
            "ttt_window": 16,
            "ttt_stride": 4,
            "train_wall_s": results["models"]["GDN-NegEig"]["train_wall_s"],
            **ttt_res,
        }
        p1, p2, p3 = ttt_res["probe1"], ttt_res["probe2"], ttt_res["probe3"]
        print(
            f"  [EVAL JEPA-TTT-SGD   ] P1_rev={p1['revisit_acc']:.4f} P1_novHead={p1['novel_heading_revisit_acc']:.4f} | "
            f"P2_early={p2['post_shift_early_80_110']:.4f} P2_late={p2['post_shift_late_110_160']:.4f} | "
            f"P3_W1={p3['W1_init_revisit']:.4f} P3_ret20={p3['W1_return_first20']:.4f} P3_unseen20={p3['W1_return_first20_unseen']:.4f} BWT20={p3['BWT_first20']:+.4f}",
            flush=True,
        )

    prot_after = protected_snapshot()
    results["protected_after"] = prot_after
    results["protected_unchanged"] = (list(prot_before) == list(prot_after))
    results["status"] = "completed"
    results["total_wall_seconds"] = time.perf_counter() - total_t0

    atomic_write_json(out_path, results)
    print(
        f"\n[DONE] Academic Litmus Suite I completed in {results['total_wall_seconds']:.1f}s | "
        f"protected_unchanged={results['protected_unchanged']} -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
