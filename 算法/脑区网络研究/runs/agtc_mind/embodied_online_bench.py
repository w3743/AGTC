"""Phase 2 Validation: Non-stationary 30 kg Tracked-Vehicle Embodied Online Learning Benchmark.

Evaluates `AGTCOnlineAgent` on unseen test-time physical regime shifts (without retraining):
  t =   0..39 : Nominal terrain (traction=1.0, g_L=1.0)
  t =  40..79 : Icy slip regime (traction=0.35, yaw_bias=+0.15)
  t =  80..119: Asymmetric actuator fault (traction=0.85, g_L=0.45, yaw_bias=-0.25)
  t = 120..159: Return to nominal (verifies zero catastrophic forgetting)

Compares 3 test-time modes from the EXACT same offline-pretrained weights:
  1. Frozen          (static feedforward, no fast weights or slow adapter)
  2. FastWeight-Only (CGM-v3.2 M_t fast weights, mu_momentum=False, no slow adapter)
  3. AGTC-MIND-Online (Full M_t + Titans Surprise S_t + 3-Factor Slow Adapter + System-0 CBF)

Also exports `parity_bundle.bin` for Phase 3 C++20/NEON bit-for-bit verification.
Runs on local RTX Spark N1X (/opt/agtc-brain-cuda/bin/python) or CPU.
"""

from __future__ import annotations

import math
from pathlib import Path
from statistics import mean
import sys
import time
import types
from typing import Any

if sys.platform == "win32" and "fcntl" not in sys.modules:
    sys.modules["fcntl"] = types.ModuleType("fcntl")

import numpy as np
import torch
from torch.nn import functional as F

from runs.neurofield_audit.common import atomic_write_json, protected_snapshot, setup_n1x  # noqa: E402
from .mind_core import ACT_DIM, AGTCOnlineAgent, CBFShield, OBS_DIM

OUT = Path(__file__).with_name("embodied_online_results.json")
BUNDLE_PATH = Path(__file__).with_name("parity_bundle.bin")


class TrackedVehicleEnv:
    """20 Hz 30 kg tracked-UGV planar dynamics with obstacles and regime shifts."""

    DT = 0.05
    TAU = 0.15
    TRACK_W = 0.70

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.obstacles = np.array([[2.2, 0.35], [4.5, -0.40]], dtype=np.float32)

    def reset(self) -> tuple[float, float, float, float, float, float, float]:
        x = float(self.rng.uniform(-0.2, 0.2))
        y = float(self.rng.uniform(-0.2, 0.2))
        th = float(self.rng.uniform(-0.25, 0.25))
        return x, y, th, 0.0, 0.0, 0.0, 0.0

    @staticmethod
    def ref_state(t: int) -> tuple[float, float, float, float]:
        """Smooth figure-S waypoint reference (x_ref, y_ref, v_ref, w_ref)."""
        s = t * 0.05
        x_ref = 0.72 * s
        y_ref = 0.90 * math.sin(0.55 * s)
        vx = 0.72
        vy = 0.90 * 0.55 * math.cos(0.55 * s)
        v_ref = math.hypot(vx, vy)
        w_ref = (-0.90 * (0.55 ** 2) * math.sin(0.55 * s) * vx) / (vx * vx + vy * vy)
        return x_ref, y_ref, v_ref, w_ref

    @staticmethod
    def regime_params(t: int, with_shifts: bool) -> tuple[float, float, float, float, str]:
        if not with_shifts:
            return 1.0, 1.0, 1.0, 0.0, "nominal"
        if t < 40:
            return 1.0, 1.0, 1.0, 0.0, "nominal_init"
        if t < 80:
            return 0.35, 1.0, 1.0, 0.15, "icy_slip"
        if t < 120:
            return 0.85, 0.45, 1.0, -0.25, "left_fault"
        return 1.0, 1.0, 1.0, 0.0, "nominal_return"

    def make_obs(self, state: tuple[float, float, float, float, float, float, float], t: int) -> np.ndarray:
        x, y, th, v, w, pitch, roll = state
        xr, yr, v_ref, w_ref = self.ref_state(t)
        dx_w, dy_w = xr - x, yr - y
        c, s = math.cos(th), math.sin(th)
        dx_b = c * dx_w + s * dy_w
        dy_b = -s * dx_w + c * dy_w
        goal_ang = math.atan2(dy_b, max(0.2, dx_b))

        # Nearest obstacle in body frame
        d_min = 5.0
        ang_min = 0.0
        for ox, oy in self.obstacles:
            odx, ody = float(ox) - x, float(oy) - y
            d = math.hypot(odx, ody)
            if d < d_min:
                d_min = d
                ob_x = c * odx + s * ody
                ob_y = -s * odx + c * ody
                ang_min = math.atan2(ob_y, ob_x)

        return np.array([
            float(np.clip(dx_b, -2.5, 2.5)),
            float(np.clip(dy_b, -2.5, 2.5)),
            math.cos(goal_ang),
            math.sin(goal_ang),
            v,
            w,
            v_ref,
            w_ref,
            pitch,
            roll,
            float(np.clip(d_min, 0.0, 5.0)),
            ang_min,
        ], dtype=np.float32)

    def step_phys(
        self,
        state: tuple[float, float, float, float, float, float, float],
        u_exec: np.ndarray,
        t: int,
        with_shifts: bool,
    ) -> tuple[tuple[float, float, float, float, float, float, float], str]:
        x, y, th, v, w, pitch, roll = state
        traction, g_l, g_r, yaw_bias, regime = self.regime_params(t, with_shifts)
        u_v, u_w = float(u_exec[0]), float(u_exec[1])
        u_l = u_v - 0.35 * u_w
        u_r = u_v + 0.35 * u_w
        v_l = traction * g_l * u_l
        v_r = traction * g_r * u_r
        v_drive = 0.5 * (v_l + v_r)
        w_drive = (v_r - v_l) / self.TRACK_W + yaw_bias

        alpha_lag = self.DT / self.TAU
        v_next = v + alpha_lag * (v_drive - v) + float(self.rng.normal(0.0, 0.01))
        w_next = w + alpha_lag * (w_drive - w) + float(self.rng.normal(0.0, 0.015))
        th_next = th + self.DT * 0.5 * (w + w_next)
        x_next = x + self.DT * 0.5 * (v + v_next) * math.cos(th_next)
        y_next = y + self.DT * 0.5 * (v + v_next) * math.sin(th_next)
        pitch_next = 0.85 * pitch + 0.08 * (v_next - v) + float(self.rng.normal(0.0, 0.005))
        roll_next = 0.85 * roll + 0.05 * w_next + float(self.rng.normal(0.0, 0.005))
        return (x_next, y_next, th_next, v_next, w_next, pitch_next, roll_next), regime


def generate_nominal_demos(n_eps: int = 384, T: int = 80, seed: int = 123) -> tuple[torch.Tensor, torch.Tensor]:
    """Offline training trajectories (strictly nominal + mild terrain variation, NO severe fault exposure)."""
    env = TrackedVehicleEnv(seed=seed)
    obs_all = np.zeros((n_eps, T, OBS_DIM), dtype=np.float32)
    act_all = np.zeros((n_eps, T, ACT_DIM), dtype=np.float32)
    for ep in range(n_eps):
        st = env.reset()
        mild_tr = float(env.rng.uniform(0.85, 1.15))
        for t in range(T):
            obs = env.make_obs(st, t)
            # Smooth PD tracking oracle in nominal regime
            v_cmd = obs[6] + 1.1 * obs[0] + 0.4 * (obs[6] - obs[4])
            w_cmd = obs[7] + 1.8 * math.atan2(obs[3], obs[2]) + 1.2 * obs[1] + 0.3 * (obs[7] - obs[5])
            u_orac, _ = CBFShield.filter(obs, np.array([v_cmd, w_cmd], dtype=np.float32))
            obs_all[ep, t] = obs
            act_all[ep, t] = u_orac
            # Mild noise action rollout so predictor sees varied states
            u_roll = u_orac + env.rng.normal(0.0, 0.05, size=2).astype(np.float32)
            x, y, th, v, w, pitch, roll = st
            u_v, u_w = float(u_roll[0]), float(u_roll[1])
            a_lag = env.DT / env.TAU
            vn = v + a_lag * (mild_tr * u_v - v)
            wn = w + a_lag * (mild_tr * u_w - w)
            thn = th + env.DT * wn
            st = (x + env.DT * vn * math.cos(thn), y + env.DT * vn * math.sin(thn), thn, vn, wn, 0.85 * pitch, 0.85 * roll)
    return torch.from_numpy(obs_all), torch.from_numpy(act_all)


def pretrain_offline(agent: AGTCOnlineAgent, device: str) -> dict[str, Any]:
    obs_t, act_t = generate_nominal_demos(n_eps=512, T=80, seed=123)
    obs_t, act_t = obs_t.to(device), act_t.to(device)
    opt = torch.optim.AdamW(agent.parameters(), lr=3e-3, weight_decay=1e-4)
    n_eps = obs_t.shape[0]
    bs = 64
    t0 = time.perf_counter()
    losses = []
    for step in range(1, 241):
        idx = torch.randint(0, n_eps, (bs,), device=device)
        xb, yb = obs_t[idx], act_t[idx]
        opt.zero_grad(set_to_none=True)
        u_pred, z_pred, z_tgt = agent.forward_sequence(xb, use_momentum=True)
        act_loss = F.mse_loss(u_pred, yb)
        jepa_loss = F.mse_loss(z_pred[:, :-1], z_tgt[:, 1:].detach())
        loss = act_loss + 0.5 * jepa_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
        opt.step()
        if step % 60 == 0 or step == 1:
            losses.append({"step": step, "act_mse": float(act_loss.item()), "jepa_mse": float(jepa_loss.item())})
            print(f"  [Offline Pretrain step {step:>3}/240] act_mse={act_loss.item():.5f} jepa_mse={jepa_loss.item():.5f}", flush=True)
    return {"wall_s": time.perf_counter() - t0, "curve": losses}


def eval_mode(agent: AGTCOnlineAgent, mode: str, n_episodes: int = 16) -> dict[str, Any]:
    agent.eval()
    device = next(agent.parameters()).device
    regime_vel_err: dict[str, list[float]] = {
        "nominal_init": [],
        "icy_slip": [],
        "icy_late": [],
        "left_fault": [],
        "fault_late": [],
        "nominal_return": [],
    }
    all_vel_sq: list[float] = []
    all_pos_sq: list[float] = []
    surp_by_regime: dict[str, list[float]] = {"nominal_init": [], "icy_slip": [], "left_fault": [], "nominal_return": []}
    cbf_hits = 0
    safety_violations = 0
    trace_for_export: np.ndarray | None = None

    for ep in range(n_episodes):
        env = TrackedVehicleEnv(seed=9000 + ep)
        phys_st = env.reset()
        on_st = agent.init_online_state(1, device)
        ep_obs = []
        for t in range(160):
            obs = env.make_obs(phys_st, t)
            ep_obs.append(obs)
            res = agent.step_deploy(obs, on_st, mode=mode, has_prev_pred=(t > 0))
            if res["cbf_intervened"]:
                cbf_hits += 1
            phys_st, regime = env.step_phys(phys_st, res["u_exec"], t, with_shifts=True)

            # Velocity tracking error (m/s & rad/s) after step
            xr, yr, v_ref, w_ref = env.ref_state(t)
            vel_err_sq = (phys_st[3] - v_ref) ** 2 + 0.5 * (phys_st[4] - w_ref) ** 2
            pos_err_sq = (phys_st[0] - xr) ** 2 + (phys_st[1] - yr) ** 2
            all_vel_sq.append(vel_err_sq)
            all_pos_sq.append(pos_err_sq)
            regime_vel_err[regime].append(vel_err_sq)
            surp_by_regime[regime].append(res["surprise"])
            if 60 <= t < 80:
                regime_vel_err["icy_late"].append(vel_err_sq)
            if 100 <= t < 120:
                regime_vel_err["fault_late"].append(vel_err_sq)
            if obs[10] < 0.55:
                safety_violations += 1

        if ep == 0 and mode == "online":
            trace_for_export = np.asarray(ep_obs, dtype=np.float32)

    if trace_for_export is not None:
        agent.export_c_parity_bundle(BUNDLE_PATH, trace_for_export)

    return {
        "mode": mode,
        "overall_vel_rmse": math.sqrt(mean(all_vel_sq)),
        "overall_pos_rmse": math.sqrt(mean(all_pos_sq)),
        "regime_vel_rmse": {k: math.sqrt(mean(v)) for k, v in regime_vel_err.items()},
        "mean_surprise": {k: mean(v) for k, v in surp_by_regime.items()},
        "cbf_interventions": cbf_hits,
        "safety_violations": safety_violations,
    }


def main() -> None:
    t0 = time.monotonic()
    rt = setup_n1x()
    cnt_b, sha_b = protected_snapshot()

    torch.manual_seed(42)
    agent = AGTCOnlineAgent().cuda()
    n_params = sum(p.numel() for p in agent.parameters())
    print(f"[AGTC-MIND] Built embodied agent: params={n_params:,}", flush=True)
    pretrain_info = pretrain_offline(agent, "cuda")

    results = {}
    for mode in ("frozen", "fast_only", "online"):
        r = eval_mode(agent, mode=mode, n_episodes=16)
        results[mode] = r
        print(
            f"  [Mode {mode:<9}] vel_rmse={r['overall_vel_rmse']:.4f} "
            f"(icy_late={r['regime_vel_rmse']['icy_late']:.4f}, "
            f"fault_late={r['regime_vel_rmse']['fault_late']:.4f}, "
            f"nom_ret={r['regime_vel_rmse']['nominal_return']:.4f}) "
            f"cbf_hits={r['cbf_interventions']} viol={r['safety_violations']}",
            flush=True,
        )

    cnt_a, sha_a = protected_snapshot()
    assert cnt_b == cnt_a and sha_b == sha_a
    payload = {
        "experiment": "agtc_mind_phase2_embodied_online",
        "status": "completed",
        "runtime": rt,
        "protected_unchanged": True,
        "agent_params": n_params,
        "pretrain": pretrain_info,
        "modes": results,
        "bundle_exported": str(BUNDLE_PATH),
        "total_wall_seconds": time.monotonic() - t0,
    }
    atomic_write_json(OUT, payload)
    print(f"\n[DONE] Saved Phase 2 results to {OUT} and bundle to {BUNDLE_PATH}", flush=True)


if __name__ == "__main__":
    main()
