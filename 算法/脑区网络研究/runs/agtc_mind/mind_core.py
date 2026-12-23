"""AGTC-MIND core: Co-Moving SO(4)^4 Gauge-Delta + Titans Surprise Momentum + JEPA + Three-Factor Slow Adapter + System-0 CBF Shield.

Designed cleanly with zero external library bloat so:
1. It trains offline on local N1X GPU (/opt/agtc-brain-cuda/bin/python) or CPU;
2. Every tensor operation maps 1-to-1 to the pure C++20 + ARMv8.2-A NEON runtime
   in `native_agtc_mind/agtc_mind_core.cpp` (differential error < 1e-5).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OBS_DIM = 12
ACT_DIM = 2
WIDTH = 64
HEADS = 4       # 3 mem + 1 smooth SO(4)^4 rot (each 16x16 = 1 KB)
D_HEAD = 16
INNER = 128
LAYERS = 2
JEPA_HID = 64

# obs layout (12 floats):
# [0] dx_goal_body (m, clipped/scaled)
# [1] dy_goal_body (m, clipped/scaled)
# [2] cos(yaw_err)
# [3] sin(yaw_err)
# [4] v_actual (m/s)
# [5] omega_actual (rad/s)
# [6] v_ref (m/s)
# [7] omega_ref (rad/s)
# [8] tilt_pitch (rad)
# [9] tilt_roll (rad)
# [10] obs_dist (m, clamped [0, 5])
# [11] obs_angle_body (rad, [-pi, pi])


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight


def safe_l2_vec(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    n = torch.sqrt(torch.clamp(x.square().sum(dim=-1, keepdim=True), min=eps * eps))
    return x / n


def quat_pair_to_mat4(l: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """4x4 orthogonal matrix Q corresponding to v -> l * v * conj(r)."""
    lw, lx, ly, lz = l.unbind(-1)
    rw, rx, ry, rz = r.unbind(-1)
    L = torch.stack(
        (
            torch.stack((lw, -lx, -ly, -lz), dim=-1),
            torch.stack((lx, lw, -lz, ly), dim=-1),
            torch.stack((ly, lz, lw, -lx), dim=-1),
            torch.stack((lz, -ly, lx, lw), dim=-1),
        ),
        dim=-2,
    )
    R_conj = torch.stack(
        (
            torch.stack((rw, rx, ry, rz), dim=-1),
            torch.stack((-rx, rw, -rz, ry), dim=-1),
            torch.stack((-ry, rz, rw, -rx), dim=-1),
            torch.stack((-rz, -ry, rx, rw), dim=-1),
        ),
        dim=-2,
    )
    return torch.matmul(L, R_conj)


def inverse_softplus(x: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.expm1(x.clamp_min(1e-6)))


@dataclass
class LayerStreamState:
    M: torch.Tensor          # [B, H, 16, 16]
    S: torch.Tensor          # [B, H, 16, 16]
    conv_tail: torch.Tensor  # [B, 3, 3*W]


class TitansGaugeDeltaStep(nn.Module):
    """Streaming single-step (and sequence) CGM-v3.2 + Titans surprise-momentum layer."""

    def __init__(self, width: int = WIDTH, inner: int = INNER, heads: int = HEADS) -> None:
        super().__init__()
        assert width == heads * D_HEAD
        self.width = width
        self.inner = inner
        self.heads = heads
        self.h_rot = max(1, heads // 8)
        self.h_mem = max(0, heads - self.h_rot)

        self.norm_w = nn.Parameter(torch.ones(width))
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.conv_w = nn.Parameter(torch.randn(3 * width, 4) * 0.05)
        self.conv_b = nn.Parameter(torch.zeros(3 * width))

        self.gates = nn.Linear(width, 2 * heads, bias=True)
        alpha_rates = torch.arange(heads, 0, -1, dtype=torch.float32)
        self.alpha_log = nn.Parameter(alpha_rates.log())

        # Titans surprise momentum parameters per head
        self.gamma_logit = nn.Parameter(torch.full((heads,), 0.85))
        self.eta_bias = nn.Parameter(torch.full((heads,), -1.5))
        self.eta_scale = nn.Parameter(torch.full((heads,), 3.0))
        self.mu_logit = nn.Parameter(torch.full((heads,), -1.5))

        self.frame_proj = nn.Linear(width, self.h_rot * 32, bias=True)
        self.read_norm_w = nn.Parameter(torch.ones(D_HEAD))
        self.out_gate = nn.Linear(width, width, bias=True)
        self.output = nn.Linear(width, width, bias=False)

        self.ff_norm_w = nn.Parameter(torch.ones(width))
        self.ff_w13 = nn.Linear(width, 2 * inner, bias=False)
        self.ff_w2 = nn.Linear(inner, width, bias=False)

        self._init_params(alpha_rates)

    def _init_params(self, alpha_rates: torch.Tensor) -> None:
        with torch.no_grad():
            self.conv_w[:, :3].zero_()
            self.conv_w[:, 3].fill_(1.0)
            half_lives = torch.logspace(math.log10(16.0), math.log10(512.0), self.heads)
            alpha_steps = (math.log(2.0) / half_lives) / alpha_rates
            self.gates.weight[: self.heads].mul_(0.1)
            self.gates.bias[: self.heads].copy_(inverse_softplus(alpha_steps))
            self.gates.bias[self.heads :].fill_(-1.0)
            self.out_gate.bias.fill_(1.0)
            self.output.weight.mul_(0.30)
            self.frame_proj.weight.mul_(0.05)
            fb = self.frame_proj.bias.view(self.h_rot, 4, 2, 4)
            fb.zero_()
            fb[..., 0].fill_(2.0)

    def init_state(self, batch: int, device: torch.device | str) -> LayerStreamState:
        M = torch.zeros((batch, self.heads, D_HEAD, D_HEAD), dtype=torch.float32, device=device)
        if self.h_rot > 0:
            eye = torch.eye(D_HEAD, dtype=torch.float32, device=device)
            M[:, self.h_mem :] = eye
        S = torch.zeros_like(M)
        conv_tail = torch.zeros((batch, 3, 3 * self.width), dtype=torch.float32, device=device)
        return LayerStreamState(M=M, S=S, conv_tail=conv_tail)

    def step(
        self,
        x_t: torch.Tensor,        # [B, W]
        state: LayerStreamState,
        surprise_t: torch.Tensor, # [B, 1] or scalar
        use_momentum: bool = True,
    ) -> tuple[torch.Tensor, LayerStreamState]:
        B, W = x_t.shape
        H, H_m, H_r = self.heads, self.h_mem, self.h_rot

        h = rms_norm(x_t, self.norm_w)
        qkv_t = self.qkv(h)  # [B, 3W]

        # Exact 4-tap causal conv matching ring buffer [t-3, t-2, t-1, t]
        win = torch.cat((state.conv_tail, qkv_t.unsqueeze(1)), dim=1)  # [B, 4, 3W]
        new_tail = win[:, 1:, :]
        conv_out = (win * self.conv_w.t().unsqueeze(0)).sum(dim=1) + self.conv_b  # [B, 3W]

        q_raw, k_raw, v = conv_out.view(B, 3, H, D_HEAD).unbind(1)
        q_hat = safe_l2_vec(F.silu(q_raw))
        k_hat = safe_l2_vec(F.silu(k_raw))

        a_raw, b_raw = self.gates(h).chunk(2, dim=-1)
        alpha = (-self.alpha_log.exp() * F.softplus(a_raw)).exp()  # [B, H]
        beta = 2.0 * torch.sigmoid(b_raw)                           # [B, H]

        # Rotate h_rot state matrices: M_rot = M_{t-1} @ Q_t^T
        M_prev = state.M
        if H_r > 0:
            lr = safe_l2_vec(self.frame_proj(h).view(B, H_r, 4, 2, 4))
            l_s, r_s = lr.unbind(-2)
            Q_blks = quat_pair_to_mat4(l_s, r_s)  # [B, H_r, 4, 4, 4]
            M_rot_chunks = M_prev[:, H_m:].view(B, H_r, D_HEAD, 4, 4)
            # M_rot_tail[b, h, d, r, k] = sum_j M[b, h, d, r, j] * Q[b, h, r, k, j] = (M @ Q^T)
            M_rot_tail = torch.einsum("bhrkj,bhdrj->bhdrk", Q_blks, M_rot_chunks).reshape(B, H_r, D_HEAD, D_HEAD)
            M_rot = torch.cat((M_prev[:, :H_m], M_rot_tail), dim=1) if H_m > 0 else M_rot_tail
        else:
            M_rot = M_prev

        proj_k = torch.einsum("bhij,bhj->bhi", M_rot, k_hat)  # [B, H, 16]
        M_erased = M_rot - beta.unsqueeze(-1).unsqueeze(-1) * torch.einsum("bhi,bhj->bhij", proj_k, k_hat)
        vk = beta.unsqueeze(-1).unsqueeze(-1) * torch.einsum("bhi,bhj->bhij", v, k_hat)

        if use_momentum:
            gamma = torch.sigmoid(self.gamma_logit).view(1, H, 1, 1)
            mu = torch.sigmoid(self.mu_logit).view(1, H, 1, 1)
            eta = torch.sigmoid(self.eta_bias.unsqueeze(0) + self.eta_scale.unsqueeze(0) * surprise_t).view(B, H, 1, 1)
            err = v - proj_k
            S_new = gamma * state.S + eta * beta.unsqueeze(-1).unsqueeze(-1) * torch.einsum("bhi,bhj->bhij", err, k_hat)
            M_new = alpha.unsqueeze(-1).unsqueeze(-1) * M_erased + (1.0 - mu) * vk + mu * S_new
        else:
            S_new = state.S
            M_new = alpha.unsqueeze(-1).unsqueeze(-1) * M_erased + vk

        y_raw = torch.einsum("bhij,bhj->bhi", M_new, q_hat)
        read_n = rms_norm(y_raw, self.read_norm_w).reshape(B, W)
        x1 = x_t + self.output(read_n * F.silu(self.out_gate(h)))

        h_ff = rms_norm(x1, self.ff_norm_w)
        ug, uv = self.ff_w13(h_ff).chunk(2, dim=-1)
        x2 = x1 + self.ff_w2(F.silu(ug) * uv)
        return x2, LayerStreamState(M=M_new, S=S_new, conv_tail=new_tail)


class CBFShield:
    """System-0 deterministic hard safety filter (never modified by online learning)."""

    V_MIN = -0.6
    V_MAX = 1.2
    W_MAX = 1.8
    R_SAFE = 0.55
    D_BRAKE = 1.25
    K_CBF = 1.4

    @classmethod
    def filter(cls, obs: np.ndarray, u_cand: np.ndarray) -> tuple[np.ndarray, bool]:
        """obs: [12], u_cand: [2] -> (u_safe [2], intervened)."""
        v = float(np.clip(u_cand[0], cls.V_MIN, cls.V_MAX))
        w = float(np.clip(u_cand[1], -cls.W_MAX, cls.W_MAX))
        intervened = (abs(v - float(u_cand[0])) > 1e-6) or (abs(w - float(u_cand[1])) > 1e-6)

        d_obs = float(obs[10])
        ang = float(obs[11])
        # If obstacle is in front cone (|ang| < pi/2) and within braking distance
        if d_obs < cls.D_BRAKE and math.cos(ang) > 0.0:
            max_v_cbf = max(0.0, cls.K_CBF * (d_obs - cls.R_SAFE) / max(0.25, math.cos(ang)))
            if v > max_v_cbf:
                v = max_v_cbf
                intervened = True
            # Repulsive turn away from obstacle when very close
            if d_obs < 0.80:
                away_dir = -1.0 if ang >= 0.0 else 1.0
                if abs(w) < 0.8 or (w * away_dir < 0.0):
                    w = away_dir * 1.1
                    intervened = True

        return np.array([v, w], dtype=np.float32), intervened


@dataclass
class AgentOnlineState:
    layer_states: list[LayerStreamState]
    W_adapt: torch.Tensor      # [ACT_DIM, WIDTH]
    elig: torch.Tensor         # [ACT_DIM, WIDTH]
    z_hat_next: torch.Tensor   # [B, WIDTH] latent prediction from previous step
    last_surprise: torch.Tensor  # [B, 1]


class AGTCOnlineAgent(nn.Module):
    """Complete AGTC-MIND embodied architecture (PyTorch reference + export to C++20)."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(OBS_DIM, WIDTH, bias=True)
        self.blocks = nn.ModuleList([TitansGaugeDeltaStep(WIDTH, INNER, HEADS) for _ in range(LAYERS)])
        self.final_norm_w = nn.Parameter(torch.ones(WIDTH))
        self.policy_head = nn.Linear(WIDTH, ACT_DIM, bias=True)

        # Latent JEPA dynamics predictor: [feat (W), action (2)] -> z_hat_{t+1} (W)
        self.jepa_fc1 = nn.Linear(WIDTH + ACT_DIM, JEPA_HID, bias=True)
        self.jepa_fc2 = nn.Linear(JEPA_HID, WIDTH, bias=True)

    def encode_latent(self, obs: torch.Tensor) -> torch.Tensor:
        return safe_l2_vec(self.encoder(obs))

    def init_online_state(self, batch: int, device: torch.device | str) -> AgentOnlineState:
        return AgentOnlineState(
            layer_states=[b.init_state(batch, device) for b in self.blocks],
            W_adapt=torch.zeros((ACT_DIM, WIDTH), dtype=torch.float32, device=device),
            elig=torch.zeros((ACT_DIM, WIDTH), dtype=torch.float32, device=device),
            z_hat_next=torch.zeros((batch, WIDTH), dtype=torch.float32, device=device),
            last_surprise=torch.zeros((batch, 1), dtype=torch.float32, device=device),
        )

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,     # [B, T, OBS_DIM]
        use_momentum: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Offline BPTT training pass: returns (u_cand [B, T, 2], z_pred [B, T, W], z_tgt [B, T, W])."""
        B, T, _ = obs_seq.shape
        state = self.init_online_state(B, obs_seq.device)
        z_seq = self.encode_latent(obs_seq)  # [B, T, W]

        u_list, zhat_list = [], []
        z_hat_prev = torch.zeros((B, WIDTH), dtype=torch.float32, device=obs_seq.device)
        for t in range(T):
            z_t = z_seq[:, t]
            if t == 0:
                surp_t = torch.zeros((B, 1), dtype=torch.float32, device=obs_seq.device)
            else:
                surp_t = torch.sqrt((z_t.detach() - z_hat_prev.detach()).square().mean(dim=-1, keepdim=True) + 1e-8).clamp_max(5.0)
            x = z_t
            new_lstates = []
            for idx, blk in enumerate(self.blocks):
                x, st = blk.step(x, state.layer_states[idx], surp_t, use_momentum=use_momentum)
                new_lstates.append(st)
            state.layer_states = new_lstates
            feat = rms_norm(x, self.final_norm_w)
            raw_act = self.policy_head(feat)
            u_cand = torch.stack((1.2 * torch.tanh(raw_act[:, 0]), 2.0 * torch.tanh(raw_act[:, 1])), dim=-1)
            z_hat_next = safe_l2_vec(self.jepa_fc2(F.silu(self.jepa_fc1(torch.cat((feat, u_cand), dim=-1)))))
            z_hat_prev = z_hat_next
            u_list.append(u_cand)
            zhat_list.append(z_hat_next)

        return torch.stack(u_list, dim=1), torch.stack(zhat_list, dim=1), z_seq

    @torch.no_grad()
    def step_deploy(
        self,
        obs_np: np.ndarray,
        state: AgentOnlineState,
        mode: str = "online",   # "frozen" | "fast_only" | "online"
        has_prev_pred: bool = False,
        prev_u_exec: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Single-step B=1 inference matching exact C++20/NEON execution."""
        obs_t = torch.from_numpy(obs_np).float().unsqueeze(0).to(state.W_adapt.device)
        z_t = self.encode_latent(obs_t)  # [1, W]

        if has_prev_pred:
            surp_t = torch.sqrt((z_t - state.z_hat_next).square().mean(dim=-1, keepdim=True) + 1e-8).clamp_max(5.0)
        else:
            surp_t = torch.zeros((1, 1), dtype=torch.float32, device=z_t.device)

        # Three-factor slow adapter update (when mode == "online" and t > 0)
        if mode == "online" and has_prev_pred:
            v_err = float(obs_np[6] - obs_np[4])   # v_ref - v_actual
            w_err = float(obs_np[7] - obs_np[5])   # omega_ref - omega_actual
            m_mod = min(1.0, float(surp_t.item()) / 0.15)
            err_vec = torch.tensor([v_err, w_err], dtype=torch.float32, device=z_t.device).clamp(-1.5, 1.5)
            # Update slow adapter with eligibility trace + anchor L2 decay + trust-region norm clip
            delta_W = 0.055 * (0.25 + 0.75 * m_mod) * torch.outer(err_vec, state.elig[0]) - 0.008 * state.W_adapt
            state.W_adapt = state.W_adapt + torch.clamp(delta_W, -0.02, 0.02)
            wnorm = float(state.W_adapt.norm().item())
            if wnorm > 0.45:
                state.W_adapt = state.W_adapt * (0.45 / wnorm)

        x = z_t
        new_lstates = []
        use_mom = (mode == "online")
        for idx, blk in enumerate(self.blocks):
            if mode == "frozen":
                st_in = blk.init_state(1, x.device)
            else:
                st_in = state.layer_states[idx]
            x, st_out = blk.step(x, st_in, surp_t, use_momentum=use_mom)
            new_lstates.append(st_out)
        if mode != "frozen":
            state.layer_states = new_lstates

        feat = rms_norm(x, self.final_norm_w)  # [1, W]
        if mode == "online":
            state.elig = (0.75 * state.elig + 0.25 * feat.expand(ACT_DIM, WIDTH)).detach()

        adapt_bias = torch.matmul(feat, state.W_adapt.t()) if mode == "online" else 0.0
        raw_act = self.policy_head(feat) + adapt_bias
        u_cand_t = torch.stack((1.2 * torch.tanh(raw_act[:, 0]), 2.0 * torch.tanh(raw_act[:, 1])), dim=-1)
        u_cand_np = u_cand_t[0].cpu().numpy().astype(np.float32)
        u_exec_np, cbf_hit = CBFShield.filter(obs_np, u_cand_np)

        u_exec_t = torch.from_numpy(u_exec_np).unsqueeze(0).to(feat.device)
        state.z_hat_next = safe_l2_vec(self.jepa_fc2(F.silu(self.jepa_fc1(torch.cat((feat, u_exec_t), dim=-1)))))
        state.last_surprise = surp_t

        return {
            "u_cand": u_cand_np,
            "u_exec": u_exec_np,
            "cbf_intervened": cbf_hit,
            "surprise": float(surp_t.item()),
            "z_hat_next": state.z_hat_next[0].cpu().numpy(),
        }

    def export_c_parity_bundle(self, path: str | Path, obs_trace: np.ndarray) -> None:
        """Export exact FP32 weights + step-by-step online trace for C++20/NEON parity verification."""
        self.eval()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)

        # Gather ordered FP32 weight arrays (row-major float32)
        tensors: list[torch.Tensor] = [
            self.encoder.weight, self.encoder.bias,
        ]
        for blk in self.blocks:
            tensors.extend([
                blk.norm_w, blk.qkv.weight, blk.conv_w, blk.conv_b,
                blk.gates.weight, blk.gates.bias, blk.alpha_log,
                blk.gamma_logit, blk.eta_bias, blk.eta_scale, blk.mu_logit,
                blk.frame_proj.weight, blk.frame_proj.bias,
                blk.read_norm_w, blk.out_gate.weight, blk.out_gate.bias,
                blk.output.weight,
                blk.ff_norm_w, blk.ff_w13.weight, blk.ff_w2.weight,
            ])
        tensors.extend([
            self.final_norm_w, self.policy_head.weight, self.policy_head.bias,
            self.jepa_fc1.weight, self.jepa_fc1.bias,
            self.jepa_fc2.weight, self.jepa_fc2.bias,
        ])

        state = self.init_online_state(1, next(self.parameters()).device)
        T = int(obs_trace.shape[0])
        u_cands, u_execs, cbf_flags, surprises = [], [], [], []
        for t in range(T):
            out = self.step_deploy(obs_trace[t], state, mode="online", has_prev_pred=(t > 0))
            u_cands.append(out["u_cand"])
            u_execs.append(out["u_exec"])
            cbf_flags.append(1.0 if out["cbf_intervened"] else 0.0)
            surprises.append(out["surprise"])

        with p.open("wb") as f:
            # Header: magic "AGTC", version=1, dims (OBS_DIM, ACT_DIM, WIDTH, HEADS, INNER, LAYERS, JEPA_HID, T)
            f.write(b"AGTC")
            f.write(struct.pack("<IIIIIIII", 1, OBS_DIM, ACT_DIM, WIDTH, HEADS, INNER, LAYERS, JEPA_HID))
            f.write(struct.pack("<I", T))
            for arr in tensors:
                np_arr = arr.detach().cpu().to(torch.float32).contiguous().numpy()
                f.write(np_arr.tobytes(order="C"))
            f.write(obs_trace.astype(np.float32, copy=False).tobytes(order="C"))
            f.write(np.asarray(u_cands, dtype=np.float32).tobytes(order="C"))
            f.write(np.asarray(u_execs, dtype=np.float32).tobytes(order="C"))
            f.write(np.asarray(cbf_flags, dtype=np.float32).tobytes(order="C"))
            f.write(np.asarray(surprises, dtype=np.float32).tobytes(order="C"))
            for idx in range(LAYERS):
                f.write(state.layer_states[idx].M[0].detach().cpu().numpy().astype(np.float32).tobytes(order="C"))
                f.write(state.layer_states[idx].S[0].detach().cpu().numpy().astype(np.float32).tobytes(order="C"))
            f.write(state.W_adapt.detach().cpu().numpy().astype(np.float32).tobytes(order="C"))
