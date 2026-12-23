"""Asymmetric Safe RL (PPO / PPO-Lagrangian / FA-SafeRL-CBF) trainer for AGTC."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch import nn

from .env import (
    ACTOR_OBS_DIM,
    CRITIC_OBS_DIM,
    GOAL_DIM,
    HISTORY_LEN,
    PATCH_DIM,
    PROPRIO_DIM,
    AntiRolloverRoverEnv,
    EnvConfig,
    SubprocVecEnv,
    mirror_actor_obs_np,
    nominal_action_from_obs,
)
from .eval_suite import NumpyActorPolicy
from .terrains import TERRAIN_FAMILIES

PROPRIO_HIST_DIM = HISTORY_LEN * PROPRIO_DIM  # 60
STATE_DIM = PROPRIO_HIST_DIM + GOAL_DIM  # 65
RESIDUAL_SCALE = 0.40
RUNS_ROOT = Path(__file__).resolve().parents[1] / "runs" / "rollover_sota_v1"

METHOD_SPECS = {
    "asym_ppo": {"use_cbf": False, "use_lagrangian": False, "use_patch": True, "cost_limit": 0.040},
    "asym_ppo_lag": {"use_cbf": False, "use_lagrangian": True, "use_patch": True, "cost_limit": 0.040},
    "fa_saferl_cbf": {"use_cbf": True, "use_lagrangian": True, "use_patch": True, "cost_limit": 0.040},
    "fa_saferl_cbf_nopatch": {"use_cbf": True, "use_lagrangian": True, "use_patch": False, "cost_limit": 0.040},
}


class RunningMeanStd:
    def __init__(self, shape: Tuple[int, ...], eps: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + (delta**2) * self.count * batch_count / tot
        self.mean = new_mean
        self.var = M2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-6), -10.0, 10.0).astype(np.float32)


def _ortho_init(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)


def mirror_actor_obs_torch(obs: torch.Tensor) -> torch.Tensor:
    """Exact left-right reflection of normalized (B, 146) actor observation tensor."""
    m = obs.clone()
    for f in range(HISTORY_LEN):
        o = f * PROPRIO_DIM
        m[:, o + 0] = -m[:, o + 0]
        m[:, o + 2] = -m[:, o + 2]
        m[:, o + 4] = -m[:, o + 4]
        m[:, o + 6] = -m[:, o + 6]
        m[:, o + 11] = -m[:, o + 11]
        vl = m[:, o + 8].clone()
        m[:, o + 8] = m[:, o + 9]
        m[:, o + 9] = vl
    m[:, 62] = -m[:, 62]
    m[:, 64] = -m[:, 64]
    patch = torch.flip(m[:, 65:].view(-1, 9, 9), dims=(-1,))
    m[:, 65:] = patch.reshape(-1, 81)
    return m


class AsymmetricActorCritic(nn.Module):
    """Tri-branch actor (proprio + dedicated goal + 9x9 elevation patch) + privileged dual critic."""

    def __init__(self, use_patch: bool = True):
        super().__init__()
        self.use_patch = use_patch

        self.patch_enc = nn.Sequential(
            nn.Linear(PATCH_DIM, 48),
            nn.LayerNorm(48),
            nn.Tanh(),
            nn.Linear(48, 32),
            nn.Tanh(),
        )
        self.state_enc = nn.Sequential(
            nn.Linear(PROPRIO_HIST_DIM, 48),
            nn.LayerNorm(48),
            nn.Tanh(),
            nn.Linear(48, 32),
            nn.Tanh(),
        )
        self.goal_enc = nn.Sequential(
            nn.Linear(GOAL_DIM, 32),
            nn.LayerNorm(32),
            nn.Tanh(),
        )
        self.actor_head = nn.Sequential(
            nn.Linear(96, 192),
            nn.Tanh(),
            nn.Linear(192, 128),
            nn.Tanh(),
            nn.Linear(128, 2),
        )
        self.log_std = nn.Parameter(torch.full((2,), -1.10))

        self.critic_r = nn.Sequential(
            nn.Linear(CRITIC_OBS_DIM, 256),
            nn.LayerNorm(256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )
        self.critic_c = nn.Sequential(
            nn.Linear(CRITIC_OBS_DIM, 256),
            nn.LayerNorm(256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                _ortho_init(m, math.sqrt(2.0))
        _ortho_init(self.actor_head[-1], 0.05)
        _ortho_init(self.critic_r[-1], 1.0)
        _ortho_init(self.critic_c[-1], 1.0)

    def _raw_latent(self, actor_obs: torch.Tensor) -> torch.Tensor:
        proprio = actor_obs[:, :PROPRIO_HIST_DIM]
        goal = actor_obs[:, PROPRIO_HIST_DIM:STATE_DIM]
        patch = actor_obs[:, STATE_DIM:]
        if not self.use_patch:
            patch = torch.zeros_like(patch)
        h = torch.cat(
            [self.state_enc(proprio), self.goal_enc(goal), self.patch_enc(patch)],
            dim=-1,
        )
        return torch.clamp(self.actor_head(h), -3.0, 3.0)

    def actor_latent_mean(self, actor_obs: torch.Tensor) -> torch.Tensor:
        u_a = self._raw_latent(actor_obs)
        u_b = self._raw_latent(mirror_actor_obs_torch(actor_obs))
        u0 = 0.5 * (u_a[:, 0] + u_b[:, 0])
        u1 = 0.5 * (u_a[:, 1] - u_b[:, 1])
        return torch.stack([u0, u1], dim=-1)

    @staticmethod
    def _latent_to_action(u: torch.Tensor, a_nom_t: torch.Tensor) -> torch.Tensor:
        scale_v = 0.85 + 0.30 * torch.tanh(u[:, 0] + 0.35)
        delta_w = RESIDUAL_SCALE * torch.tanh(u[:, 1])
        a0 = torch.clamp(a_nom_t[:, 0] * scale_v, -1.0, 1.0)
        a1 = torch.clamp(a_nom_t[:, 1] + delta_w, -1.0, 1.0)
        return torch.stack([a0, a1], dim=-1)

    def forward_act(self, actor_obs: torch.Tensor, critic_obs: torch.Tensor, a_nom_t: torch.Tensor):
        u_mean = self.actor_latent_mean(actor_obs)
        std = torch.exp(torch.clamp(self.log_std, -2.4, -0.5))
        dist = torch.distributions.Normal(u_mean, std)
        u_raw = dist.sample()
        logp = dist.log_prob(u_raw).sum(dim=-1)
        act = self._latent_to_action(torch.clamp(u_raw, -3.5, 3.5), a_nom_t)
        vr = self.critic_r(critic_obs).squeeze(-1)
        vc = self.critic_c(critic_obs).squeeze(-1)
        return act, u_raw, logp, vr, vc

    def evaluate(self, actor_obs: torch.Tensor, critic_obs: torch.Tensor, u_raw: torch.Tensor):
        u_mean = self.actor_latent_mean(actor_obs)
        std = torch.exp(torch.clamp(self.log_std, -2.4, -0.5))
        dist = torch.distributions.Normal(u_mean, std)
        logp = dist.log_prob(u_raw).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        vr = self.critic_r(critic_obs).squeeze(-1)
        vc = self.critic_c(critic_obs).squeeze(-1)
        return logp, ent, vr, vc, u_mean


def export_numpy_actor(
    model: AsymmetricActorCritic,
    actor_rms: RunningMeanStd,
    out_npz: Path,
) -> None:
    """Export lightweight NumPy inference weights (used by Gazebo zero-shot eval & C++ parity)."""
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez(
        out_npz,
        use_patch=np.array([1 if model.use_patch else 0], dtype=np.int32),
        governor_mode=np.array([2], dtype=np.int32),
        residual_scale=np.array([RESIDUAL_SCALE], dtype=np.float32),
        rms_mean=actor_rms.mean.astype(np.float32),
        rms_std=np.sqrt(actor_rms.var + 1e-6).astype(np.float32),
        **sd,
    )


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: np.ndarray,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    T, N = rewards.shape
    adv = np.zeros((T, N), dtype=np.float32)
    last_gae = np.zeros(N, dtype=np.float32)
    for t in reversed(range(T)):
        next_val = last_value if t == T - 1 else values[t + 1]
        non_term = 1.0 - dones[t].astype(np.float32)
        delta = rewards[t] + gamma * next_val * non_term - values[t]
        last_gae = delta + gamma * lam * non_term * last_gae
        adv[t] = last_gae
    ret = adv + values
    return adv, ret


def evaluate_val_suite(
    model: AsymmetricActorCritic,
    actor_rms: RunningMeanStd,
    val_env: AntiRolloverRoverEnv,
    tmp_npz: Path,
    val_base_seed: int = 60000,
    episodes: int = 48,
) -> Dict[str, float]:
    """Deterministic validation via NumpyActorPolicy for bit-for-bit parity with eval_suite."""
    export_numpy_actor(model, actor_rms, tmp_npz)
    pol = NumpyActorPolicy(tmp_npz)
    val_env.rng = np.random.default_rng(val_base_seed + 999)
    flips, succs, min_fas, intvs = [], [], [], []
    for i in range(episodes):
        fam = TERRAIN_FAMILIES[i % len(TERRAIN_FAMILIES)]
        rep = i // len(TERRAIN_FAMILIES)
        diff = 0.65 + 0.35 * (rep / max(1, (episodes // len(TERRAIN_FAMILIES)) - 1))
        ao, _, info = val_env.reset(family=fam, difficulty=diff, seed=val_base_seed + i)
        done = False
        min_fa = float(info["theta_fa_deg"])
        n_intv = 0
        steps = 0
        while not done:
            act = pol.act(ao)
            ao, _, _, done, info = val_env.step(act)
            steps += 1
            min_fa = min(min_fa, float(info["theta_fa_deg"]))
            n_intv += int(info["intervened"])
        flips.append(float(info["flipped"]))
        succs.append(float(info["arrived"]))
        min_fas.append(min_fa)
        intvs.append(float(n_intv / max(1, steps)))
    val_arr = float(np.mean(succs))
    val_flip = float(np.mean(flips))
    val_fa = float(np.mean(min_fas))
    val_intv = float(np.mean(intvs))
    score = val_arr - 2.5 * val_flip + 0.008 * val_fa - 0.10 * val_intv
    return {
        "val_arrived": val_arr,
        "val_flip": val_flip,
        "val_min_fa": val_fa,
        "val_intv": val_intv,
        "val_score": float(score),
    }


def train_one(
    method: str,
    seed: int,
    iters: int = 95,
    num_envs: int = 18,
    horizon: int = 128,
    lr: float = 3.5e-4,
    out_root: Path = RUNS_ROOT,
) -> Dict[str, Any]:
    if method not in METHOD_SPECS:
        raise ValueError(f"Unknown method: {method}")
    spec = METHOD_SPECS[method]
    run_dir = out_root / method / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env_cfg = EnvConfig(
        randomize=True,
        ood_extreme=False,
        use_cbf=spec["use_cbf"],
        cbf_penalty=0.04,
    )
    vec = SubprocVecEnv(num_envs=num_envs, cfg=env_cfg, base_seed=10000 * (seed + 1))
    val_env = AntiRolloverRoverEnv(
        EnvConfig(randomize=True, ood_extreme=False, use_cbf=spec["use_cbf"], cbf_penalty=0.04),
        seed=60999,
    )

    model = AsymmetricActorCritic(use_patch=spec["use_patch"]).to(device)
    actor_params = (
        list(model.patch_enc.parameters())
        + list(model.state_enc.parameters())
        + list(model.goal_enc.parameters())
        + list(model.actor_head.parameters())
        + [model.log_std]
    )
    critic_params = list(model.critic_r.parameters()) + list(model.critic_c.parameters())
    actor_opt = torch.optim.Adam(actor_params, lr=lr, eps=1e-5)
    critic_opt = torch.optim.Adam(critic_params, lr=3.0e-4, eps=1e-5)
    actor_rms = RunningMeanStd((ACTOR_OBS_DIM,))
    critic_rms = RunningMeanStd((CRITIC_OBS_DIM,))

    ao, co = vec.reset()
    actor_rms.update(np.concatenate([ao, mirror_actor_obs_np(ao)], axis=0))
    critic_rms.update(co)
    vec.set_curriculum(0.35, 0.75, 12.0, 16.5)

    lam_dual = 0.15 if spec["use_lagrangian"] else 0.0
    cost_limit = float(spec["cost_limit"])
    dual_lr = 0.20

    val_iters = {30, 55, 75, iters - 1}
    val_tmp_npz = run_dir / "_val_tmp.npz"

    v0 = evaluate_val_suite(model, actor_rms, val_env, val_tmp_npz)
    print(
        f"  [VAL s{seed} it=  0] arr={100*v0['val_arrived']:5.1f}% "
        f"flip={100*v0['val_flip']:4.1f}% minFA={v0['val_min_fa']:4.1f} "
        f"intv={100*v0['val_intv']:4.1f}% score={v0['val_score']:+.3f}",
        flush=True,
    )

    log_path = run_dir / "train_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    t_start = time.perf_counter()
    best_score = -1e9
    total_steps = 0
    recent_ep_rews: List[float] = []
    recent_ep_flips: List[float] = []
    recent_ep_succs: List[float] = []
    recent_ep_fas: List[float] = []
    recent_ep_intv: List[float] = []

    try:
        for it in range(iters):
            # Smooth progressive curriculum: moderate -> full 17.5m + steep slopes
            frac = min(1.0, it / max(1.0, 0.40 * iters))
            d_min = 0.35 + 0.20 * frac
            d_max = 0.75 + 0.25 * frac
            s_min = 12.0 + 3.0 * frac
            s_max = 16.5 + 1.0 * frac
            vec.set_curriculum(d_min, d_max, s_min, s_max)

            buf_ao = np.zeros((horizon, num_envs, ACTOR_OBS_DIM), dtype=np.float32)
            buf_co = np.zeros((horizon, num_envs, CRITIC_OBS_DIM), dtype=np.float32)
            buf_raw = np.zeros((horizon, num_envs, 2), dtype=np.float32)
            buf_logp = np.zeros((horizon, num_envs), dtype=np.float32)
            buf_vr = np.zeros((horizon, num_envs), dtype=np.float32)
            buf_vc = np.zeros((horizon, num_envs), dtype=np.float32)
            buf_rew = np.zeros((horizon, num_envs), dtype=np.float32)
            buf_cost = np.zeros((horizon, num_envs), dtype=np.float32)
            buf_done = np.zeros((horizon, num_envs), dtype=np.bool_)

            ep_rews, ep_flips, ep_succs, ep_costs, ep_fas, ep_intv = [], [], [], [], [], []
            cur_ep_rew = np.zeros(num_envs, dtype=np.float64)
            cur_ep_cost = np.zeros(num_envs, dtype=np.float64)
            cur_ep_len = np.zeros(num_envs, dtype=np.int32)
            cur_ep_fa = np.full(num_envs, 90.0, dtype=np.float64)
            cur_ep_intv = np.zeros(num_envs, dtype=np.int32)

            for t in range(horizon):
                a_nom = nominal_action_from_obs(ao)
                ao_n = actor_rms.normalize(ao)
                co_n = critic_rms.normalize(co)
                buf_ao[t] = ao_n
                buf_co[t] = co_n

                with torch.no_grad():
                    ao_t = torch.from_numpy(ao_n).to(device)
                    co_t = torch.from_numpy(co_n).to(device)
                    a_nom_t = torch.from_numpy(a_nom).to(device)
                    act, raw, logp, vr, vc = model.forward_act(ao_t, co_t, a_nom_t)

                act_np = act.cpu().numpy()
                buf_raw[t] = raw.cpu().numpy()
                buf_logp[t] = logp.cpu().numpy()
                buf_vr[t] = vr.cpu().numpy()
                buf_vc[t] = vc.cpu().numpy()

                ao_next, co_next, rews, dones, infos = vec.step(act_np)
                if it < 10:
                    actor_rms.update(np.concatenate([ao_next, mirror_actor_obs_np(ao_next)], axis=0))
                    critic_rms.update(co_next)

                costs = np.array([inf["cost"] for inf in infos], dtype=np.float32)
                buf_rew[t] = rews
                buf_cost[t] = costs
                buf_done[t] = dones

                cur_ep_rew += rews
                cur_ep_cost += costs
                cur_ep_len += 1
                for e, inf in enumerate(infos):
                    cur_ep_fa[e] = min(cur_ep_fa[e], inf["theta_fa_deg"])
                    cur_ep_intv[e] += int(inf["intervened"])
                    if dones[e]:
                        ep_rews.append(float(cur_ep_rew[e]))
                        ep_costs.append(float(cur_ep_cost[e] / max(1, cur_ep_len[e])))
                        ep_flips.append(float(inf["flipped"]))
                        ep_succs.append(float(inf["arrived"]))
                        ep_fas.append(float(cur_ep_fa[e]))
                        ep_intv.append(float(cur_ep_intv[e] / max(1, cur_ep_len[e])))
                        cur_ep_rew[e] = 0.0
                        cur_ep_cost[e] = 0.0
                        cur_ep_len[e] = 0
                        cur_ep_fa[e] = 90.0
                        cur_ep_intv[e] = 0

                ao, co = ao_next, co_next
                total_steps += num_envs

            with torch.no_grad():
                last_co_t = torch.from_numpy(critic_rms.normalize(co)).to(device)
                last_vr = model.critic_r(last_co_t).squeeze(-1).cpu().numpy()
                last_vc = model.critic_c(last_co_t).squeeze(-1).cpu().numpy()

            adv_r, ret_r = compute_gae(buf_rew, buf_vr, buf_done, last_vr, gamma=0.995, lam=0.95)
            adv_c, ret_c = compute_gae(buf_cost, buf_vc, buf_done, last_vc, gamma=0.99, lam=0.95)

            # Flatten batch
            b_ao = torch.from_numpy(buf_ao.reshape(-1, ACTOR_OBS_DIM)).to(device)
            b_co = torch.from_numpy(buf_co.reshape(-1, CRITIC_OBS_DIM)).to(device)
            b_raw = torch.from_numpy(buf_raw.reshape(-1, 2)).to(device)
            b_logp = torch.from_numpy(buf_logp.reshape(-1)).to(device)
            b_adv_r = torch.from_numpy(adv_r.reshape(-1)).to(device)
            b_adv_c = torch.from_numpy(adv_c.reshape(-1)).to(device)
            b_ret_r = torch.from_numpy(ret_r.reshape(-1)).to(device)
            b_ret_c = torch.from_numpy(ret_c.reshape(-1)).to(device)

            b_adv_r_norm = (b_adv_r - b_adv_r.mean()) / (b_adv_r.std() + 1e-8)
            if spec["use_lagrangian"]:
                c_scale = max(0.15, float(b_adv_c.std().item()))
                b_adv_c_n = (b_adv_c - b_adv_c.mean()) / c_scale
                b_adv = b_adv_r_norm - lam_dual * torch.clamp(b_adv_c_n, -3.0, 3.0)
                b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
            else:
                b_adv = b_adv_r_norm

            frac_lr = max(0.20, 1.0 - it / max(1, iters))
            actor_opt.param_groups[0]["lr"] = lr * frac_lr

            batch_size = horizon * num_envs
            mb_size = 512
            idxs = np.arange(batch_size)
            for _ in range(4):
                np.random.shuffle(idxs)
                kl_exceeded = False
                for start in range(0, batch_size, mb_size):
                    mb = idxs[start : start + mb_size]
                    new_logp, ent, vr_pred, vc_pred, u_mean = model.evaluate(b_ao[mb], b_co[mb], b_raw[mb])
                    vr_loss = 0.5 * ((vr_pred - b_ret_r[mb]) ** 2).mean()
                    vc_loss = 0.5 * ((vc_pred - b_ret_c[mb]) ** 2).mean()
                    critic_loss = 0.5 * vr_loss + 0.5 * vc_loss

                    critic_opt.zero_grad()
                    critic_loss.backward()
                    nn.utils.clip_grad_norm_(critic_params, 1.0)
                    critic_opt.step()

                    if it >= 5:
                        approx_kl = float((b_logp[mb] - new_logp).mean().item())
                        if approx_kl > 0.035:
                            kl_exceeded = True
                            break
                        ratio = torch.exp(new_logp - b_logp[mb])
                        surr1 = ratio * b_adv[mb]
                        surr2 = torch.clamp(ratio, 0.80, 1.20) * b_adv[mb]
                        pi_loss = -torch.min(surr1, surr2).mean()
                        actor_loss = pi_loss - 0.001 * ent.mean() + 0.001 * (u_mean ** 2).mean()
                        actor_opt.zero_grad()
                        actor_loss.backward()
                        nn.utils.clip_grad_norm_(actor_params, 0.5)
                        actor_opt.step()
                if kl_exceeded:
                    break

            mean_step_cost = float(np.mean(buf_cost))
            if spec["use_lagrangian"] and it >= 15:
                lam_dual = float(np.clip(lam_dual + dual_lr * (mean_step_cost - cost_limit), 0.0, 0.50))

            if ep_rews:
                recent_ep_rews.extend(ep_rews)
                recent_ep_flips.extend(ep_flips)
                recent_ep_succs.extend(ep_succs)
                recent_ep_fas.extend(ep_fas)
                recent_ep_intv.extend(ep_intv)
                recent_ep_rews = recent_ep_rews[-48:]
                recent_ep_flips = recent_ep_flips[-48:]
                recent_ep_succs = recent_ep_succs[-48:]
                recent_ep_fas = recent_ep_fas[-48:]
                recent_ep_intv = recent_ep_intv[-48:]

            mean_rew = float(np.mean(recent_ep_rews)) if recent_ep_rews else 0.0
            flip_rate = float(np.mean(recent_ep_flips)) if recent_ep_flips else 0.0
            succ_rate = float(np.mean(recent_ep_succs)) if recent_ep_succs else 0.0
            min_fa = float(np.mean(recent_ep_fas)) if recent_ep_fas else 0.0
            intv_rate = float(np.mean(recent_ep_intv)) if recent_ep_intv else 0.0

            rec = {
                "iter": it,
                "steps": total_steps,
                "d_max": round(d_max, 3),
                "ep_rew": round(mean_rew, 3),
                "flip_rate": round(flip_rate, 4),
                "succ_rate": round(succ_rate, 4),
                "mean_cost": round(mean_step_cost, 4),
                "min_fa_deg": round(min_fa, 2),
                "intv_rate": round(intv_rate, 4),
                "lambda": round(lam_dual, 4),
                "wall_s": round(time.perf_counter() - t_start, 2),
            }

            if it in val_iters:
                val_metrics = evaluate_val_suite(model, actor_rms, val_env, val_tmp_npz)
                rec.update({k: round(v, 4) for k, v in val_metrics.items()})
                print(
                    f"  [VAL s{seed} it={it:3d}] arr={100*val_metrics['val_arrived']:5.1f}% "
                    f"flip={100*val_metrics['val_flip']:4.1f}% minFA={val_metrics['val_min_fa']:4.1f} "
                    f"intv={100*val_metrics['val_intv']:4.1f}% score={val_metrics['val_score']:+.3f}",
                    flush=True,
                )
                if val_metrics["val_score"] > best_score:
                    best_score = val_metrics["val_score"]
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "actor_rms_mean": actor_rms.mean,
                            "actor_rms_var": actor_rms.var,
                            "method": method,
                            "seed": seed,
                            "iter": it,
                            "val_score": best_score,
                        },
                        run_dir / "best.pt",
                    )
                    export_numpy_actor(model, actor_rms, run_dir / "best_actor.npz")

            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            if it % 20 == 0 or it == iters - 1:
                print(
                    f"[{method} s{seed}] it={it:3d}/{iters} steps={total_steps:6d} "
                    f"rew={mean_rew:6.2f} succ={100*succ_rate:5.1f}% flip={100*flip_rate:4.1f}% "
                    f"minFA={min_fa:4.1f} intv={100*intv_rate:4.1f}% lam={lam_dual:.2f} t={rec['wall_s']:.1f}s",
                    flush=True,
                )

        # Save final checkpoint
        torch.save(
            {
                "model": model.state_dict(),
                "actor_rms_mean": actor_rms.mean,
                "actor_rms_var": actor_rms.var,
                "method": method,
                "seed": seed,
                "iter": iters - 1,
            },
            run_dir / "final.pt",
        )
        export_numpy_actor(model, actor_rms, run_dir / "final_actor.npz")
    finally:
        if val_tmp_npz.exists():
            val_tmp_npz.unlink()
        vec.close()

    return {
        "method": method,
        "seed": seed,
        "total_steps": total_steps,
        "wall_seconds": round(time.perf_counter() - t_start, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=list(METHOD_SPECS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--iters", type=int, default=95)
    parser.add_argument("--num-envs", type=int, default=18)
    parser.add_argument("--horizon", type=int, default=128)
    args = parser.parse_args()

    results = []
    for method in args.methods:
        for seed in args.seeds:
            res = train_one(
                method=method,
                seed=seed,
                iters=args.iters,
                num_envs=args.num_envs,
                horizon=args.horizon,
            )
            results.append(res)
    summary_path = RUNS_ROOT / "train_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
