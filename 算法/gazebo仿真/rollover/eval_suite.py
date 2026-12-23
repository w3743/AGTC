"""Paired held-out (120 ep) and OOD extreme stress (60 ep) evaluation suite."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from .env import (
    AntiRolloverRoverEnv,
    EnvConfig,
    mirror_actor_obs_np,
    nominal_action_from_obs,
    pure_pursuit_action,
    tilt_rule_action,
)
from .terrains import TERRAIN_FAMILIES

RUNS_ROOT = Path(__file__).resolve().parents[1] / "runs" / "rollover_sota_v1"
PROPRIO_HIST_DIM = 60
STATE_DIM = 65


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    m = np.mean(x, axis=-1, keepdims=True)
    v = np.var(x, axis=-1, keepdims=True)
    return ((x - m) / np.sqrt(v + eps)) * w + b


class NumpyActorPolicy:
    """Zero-PyTorch pure-NumPy inference matching AsymmetricActorCritic.actor_mean."""

    def __init__(self, npz_path: Path):
        data = np.load(npz_path)
        self.w = {k: data[k] for k in data.files}
        self.use_patch = bool(int(self.w["use_patch"][0]))
        self.rms_mean = self.w["rms_mean"]
        self.rms_std = self.w["rms_std"]

    def _forward_raw(self, obs_n: np.ndarray) -> np.ndarray:
        proprio = obs_n[:PROPRIO_HIST_DIM]
        goal = obs_n[PROPRIO_HIST_DIM:STATE_DIM]
        patch = obs_n[STATE_DIM:] if self.use_patch else np.zeros(81, dtype=np.float32)

        s = proprio @ self.w["state_enc.0.weight"].T + self.w["state_enc.0.bias"]
        s = np.tanh(_layer_norm(s, self.w["state_enc.1.weight"], self.w["state_enc.1.bias"]))
        s = np.tanh(s @ self.w["state_enc.3.weight"].T + self.w["state_enc.3.bias"])

        g = goal @ self.w["goal_enc.0.weight"].T + self.w["goal_enc.0.bias"]
        g = np.tanh(_layer_norm(g, self.w["goal_enc.1.weight"], self.w["goal_enc.1.bias"]))

        p = patch @ self.w["patch_enc.0.weight"].T + self.w["patch_enc.0.bias"]
        p = np.tanh(_layer_norm(p, self.w["patch_enc.1.weight"], self.w["patch_enc.1.bias"]))
        p = np.tanh(p @ self.w["patch_enc.3.weight"].T + self.w["patch_enc.3.bias"])

        h = np.concatenate([s, g, p], axis=-1)
        h = np.tanh(h @ self.w["actor_head.0.weight"].T + self.w["actor_head.0.bias"])
        h = np.tanh(h @ self.w["actor_head.2.weight"].T + self.w["actor_head.2.bias"])
        return h @ self.w["actor_head.4.weight"].T + self.w["actor_head.4.bias"]

    def act(self, actor_obs: np.ndarray) -> np.ndarray:
        obs_n = np.clip((actor_obs - self.rms_mean) / self.rms_std, -10.0, 10.0)
        if "governor_mode" in self.w and int(self.w["governor_mode"][0]) == 2:
            u_a = np.clip(self._forward_raw(obs_n), -3.0, 3.0)
            u_b = np.clip(self._forward_raw(mirror_actor_obs_np(obs_n)), -3.0, 3.0)
            u0 = 0.5 * (float(u_a[0]) + float(u_b[0]))
            u1 = 0.5 * (float(u_a[1]) - float(u_b[1]))
            a_nom = nominal_action_from_obs(actor_obs)
            scale_v = 0.85 + 0.30 * float(np.tanh(u0 + 0.35))
            delta_w = float(self.w["residual_scale"][0]) * float(np.tanh(u1))
            return np.clip(np.array([a_nom[0] * scale_v, a_nom[1] + delta_w], dtype=np.float32), -1.0, 1.0)
        out = self._forward_raw(obs_n)
        if "governor_mode" in self.w and int(self.w["governor_mode"][0]) == 1:
            u = np.clip(out, -3.0, 3.0)
            a_nom = nominal_action_from_obs(actor_obs)
            scale_v = 0.78 + 0.32 * float(np.tanh(u[0]))
            delta_w = float(self.w["residual_scale"][0]) * float(np.tanh(u[1]))
            return np.clip(np.array([a_nom[0] * scale_v, a_nom[1] + delta_w], dtype=np.float32), -1.0, 1.0)
        if "residual_scale" in self.w:
            a_nom = nominal_action_from_obs(actor_obs)
            delta = float(self.w["residual_scale"][0]) * np.tanh(out)
            return np.clip(a_nom + delta, -1.0, 1.0).astype(np.float32)
        return np.clip(out, -1.0, 1.0).astype(np.float32)


def run_episode_suite(
    policy_fn: Callable[[np.ndarray, Dict[str, Any]], np.ndarray],
    use_cbf: bool,
    episodes: int,
    base_seed: int,
    ood_extreme: bool,
) -> List[Dict[str, Any]]:
    env = AntiRolloverRoverEnv(
        EnvConfig(randomize=(not ood_extreme), ood_extreme=ood_extreme, use_cbf=use_cbf),
        seed=base_seed + 999,
    )
    records: List[Dict[str, Any]] = []
    for i in range(episodes):
        fam = TERRAIN_FAMILIES[i % len(TERRAIN_FAMILIES)]
        rep = i // len(TERRAIN_FAMILIES)
        total_reps = max(1, (episodes // len(TERRAIN_FAMILIES)) - 1)
        diff = 0.65 + 0.35 * (rep / total_reps) if not ood_extreme else (0.85 + 0.15 * (rep / total_reps))
        ep_seed = base_seed + i

        ao, _, info = env.reset(family=fam, difficulty=diff, seed=ep_seed)
        done = False
        min_fa = info["theta_fa_deg"]
        max_roll = abs(math.degrees(info["roll"]))
        max_pitch = abs(math.degrees(info["pitch"]))
        speeds: List[float] = []
        costs: List[float] = []
        intvs = 0
        steps = 0

        while not done:
            act = policy_fn(ao, info)
            ao, _, _, done, info = env.step(act)
            steps += 1
            min_fa = min(min_fa, float(info["theta_fa_deg"]))
            max_roll = max(max_roll, abs(math.degrees(info["roll"])))
            max_pitch = max(max_pitch, abs(math.degrees(info["pitch"])))
            speeds.append(float(info["v_world_speed"]))
            costs.append(float(info["cost"]))
            intvs += int(info["intervened"])

        records.append(
            {
                "ep": i,
                "seed": ep_seed,
                "family": fam,
                "difficulty": round(diff, 3),
                "flipped": int(info["flipped"]),
                "arrived": int(info["arrived"]),
                "safe_success": int(info["arrived"] and not info["flipped"]),
                "min_fa_deg": float(min_fa),
                "max_roll_deg": float(max_roll),
                "max_pitch_deg": float(max_pitch),
                "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
                "mean_cost": float(np.mean(costs)) if costs else 0.0,
                "intv_rate": float(intvs / max(1, steps)),
                "steps": steps,
                "end_dist": float(info["dist"]),
            }
        )
    return records


def summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    flips = np.array([r["flipped"] for r in records], dtype=np.float64)
    succs = np.array([r["arrived"] for r in records], dtype=np.float64)
    min_fas = np.array([r["min_fa_deg"] for r in records], dtype=np.float64)
    max_rs = np.array([r["max_roll_deg"] for r in records], dtype=np.float64)
    spds = np.array([r["mean_speed"] for r in records], dtype=np.float64)
    intvs = np.array([r["intv_rate"] for r in records], dtype=np.float64)

    by_family: Dict[str, Dict[str, float]] = {}
    for fam in TERRAIN_FAMILIES:
        sub = [r for r in records if r["family"] == fam]
        if sub:
            by_family[fam] = {
                "flip_rate": float(np.mean([r["flipped"] for r in sub])),
                "succ_rate": float(np.mean([r["arrived"] for r in sub])),
                "min_fa_mean": float(np.mean([r["min_fa_deg"] for r in sub])),
                "mean_speed": float(np.mean([r["mean_speed"] for r in sub])),
            }

    return {
        "episodes": len(records),
        "flip_rate": float(np.mean(flips)),
        "succ_rate": float(np.mean(succs)),
        "min_fa_mean": float(np.mean(min_fas)),
        "min_fa_p5": float(np.percentile(min_fas, 5)),
        "max_roll_mean": float(np.mean(max_rs)),
        "mean_speed": float(np.mean(spds)),
        "intv_rate": float(np.mean(intvs)),
        "by_family": by_family,
    }


def paired_bootstrap_ci(
    a_vals: np.ndarray, b_vals: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diff = a_vals - b_vals
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(np.mean(diff)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--heldout-eps", type=int, default=120)
    parser.add_argument("--ood-eps", type=int, default=60)
    args = parser.parse_args()

    out: Dict[str, Any] = {"heldout": {}, "ood": {}, "paired_ci": {}}

    # 1. Deterministic / heuristic baselines
    baselines = [
        ("PurePursuit", False, lambda _ao, info: pure_pursuit_action(info, speed=2.0)),
        ("TiltRule", False, lambda _ao, info: tilt_rule_action(info)),
        ("PurePursuit+FA-CBF", True, lambda _ao, info: pure_pursuit_action(info, speed=2.0)),
    ]
    for name, use_cbf, fn in baselines:
        h_rec = run_episode_suite(fn, use_cbf, args.heldout_eps, 80000, ood_extreme=False)
        o_rec = run_episode_suite(fn, use_cbf, args.ood_eps, 90000, ood_extreme=True)
        out["heldout"][name] = {"per_seed": [summarize_records(h_rec)], "records_s0": h_rec}
        out["ood"][name] = {"per_seed": [summarize_records(o_rec)], "records_s0": o_rec}
        print(
            f"[HeldOut] {name:22s}: flip={100*out['heldout'][name]['per_seed'][0]['flip_rate']:5.1f}% "
            f"succ={100*out['heldout'][name]['per_seed'][0]['succ_rate']:5.1f}% "
            f"minFA={out['heldout'][name]['per_seed'][0]['min_fa_mean']:5.1f} "
            f"v={out['heldout'][name]['per_seed'][0]['mean_speed']:4.2f}"
        )

    # 2. Learned RL methods (all available seeds)
    rl_specs = [
        ("asym_ppo", False),
        ("asym_ppo_lag", False),
        ("fa_saferl_cbf", True),
        ("fa_saferl_cbf_nopatch", True),
    ]
    for method, use_cbf in rl_specs:
        mdir = args.runs_root / method
        seed_dirs = sorted(mdir.glob("seed_*")) if mdir.exists() else []
        if not seed_dirs:
            continue
        h_seeds, o_seeds = [], []
        h_first, o_first = [], []
        for sdir in seed_dirs:
            npz = sdir / "best_actor.npz"
            if not npz.exists():
                npz = sdir / "final_actor.npz"
            pol = NumpyActorPolicy(npz)
            h_rec = run_episode_suite(lambda ao, _inf, p=pol: p.act(ao), use_cbf, args.heldout_eps, 80000, False)
            o_rec = run_episode_suite(lambda ao, _inf, p=pol: p.act(ao), use_cbf, args.ood_eps, 90000, True)
            h_seeds.append(summarize_records(h_rec))
            o_seeds.append(summarize_records(o_rec))
            if not h_first:
                h_first = h_rec
                o_first = o_rec

        def _agg(items: List[Dict[str, Any]]) -> Dict[str, Any]:
            keys = ("flip_rate", "succ_rate", "min_fa_mean", "min_fa_p5", "max_roll_mean", "mean_speed", "intv_rate")
            res: Dict[str, Any] = {}
            for k in keys:
                vals = [x[k] for x in items]
                res[f"{k}_mean"] = float(np.mean(vals))
                res[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            return res

        out["heldout"][method] = {"per_seed": h_seeds, "agg": _agg(h_seeds), "records_s0": h_first}
        out["ood"][method] = {"per_seed": o_seeds, "agg": _agg(o_seeds), "records_s0": o_first}
        agg_h = out["heldout"][method]["agg"]
        agg_o = out["ood"][method]["agg"]
        print(
            f"[HeldOut] {method:22s} ({len(seed_dirs)}s): flip={100*agg_h['flip_rate_mean']:5.1f}±{100*agg_h['flip_rate_std']:4.1f}% "
            f"succ={100*agg_h['succ_rate_mean']:5.1f}±{100*agg_h['succ_rate_std']:4.1f}% "
            f"minFA={agg_h['min_fa_mean_mean']:5.1f} v={agg_h['mean_speed_mean']:4.2f}"
        )
        print(
            f"[OOD    ] {method:22s} ({len(seed_dirs)}s): flip={100*agg_o['flip_rate_mean']:5.1f}±{100*agg_o['flip_rate_std']:4.1f}% "
            f"succ={100*agg_o['succ_rate_mean']:5.1f}±{100*agg_o['succ_rate_std']:4.1f}% "
            f"minFA={agg_o['min_fa_mean_mean']:5.1f} v={agg_o['mean_speed_mean']:4.2f}"
        )

    # 3. Paired bootstrap 95% CI on seed-0 paired episodes
    if "fa_saferl_cbf" in out["heldout"] and "asym_ppo" in out["heldout"]:
        for split in ("heldout", "ood"):
            fa_r = out[split]["fa_saferl_cbf"]["records_s0"]
            ap_r = out[split]["asym_ppo"]["records_s0"]
            pp_r = out[split]["PurePursuit"]["records_s0"]
            out["paired_ci"][split] = {
                "fa_vs_asym_ppo_flip": paired_bootstrap_ci(
                    np.array([r["flipped"] for r in fa_r]), np.array([r["flipped"] for r in ap_r])
                ),
                "fa_vs_asym_ppo_succ": paired_bootstrap_ci(
                    np.array([r["arrived"] for r in fa_r]), np.array([r["arrived"] for r in ap_r])
                ),
                "fa_vs_pure_pursuit_flip": paired_bootstrap_ci(
                    np.array([r["flipped"] for r in fa_r]), np.array([r["flipped"] for r in pp_r])
                ),
                "fa_vs_pure_pursuit_succ": paired_bootstrap_ci(
                    np.array([r["arrived"] for r in fa_r]), np.array([r["arrived"] for r in pp_r])
                ),
                "fa_vs_pp_cbf_flip": paired_bootstrap_ci(
                    np.array([r["flipped"] for r in fa_r]),
                    np.array([r["flipped"] for r in out[split]["PurePursuit+FA-CBF"]["records_s0"]]),
                ),
                "fa_vs_pp_cbf_succ": paired_bootstrap_ci(
                    np.array([r["arrived"] for r in fa_r]),
                    np.array([r["arrived"] for r in out[split]["PurePursuit+FA-CBF"]["records_s0"]]),
                ),
            }

    out_path = args.runs_root / "eval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
