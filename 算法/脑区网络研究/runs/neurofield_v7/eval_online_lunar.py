"""Phase 2 Step 3a: LunarLander-v3 frozen v7.20 vs Stage-4b OnlineModeHCELHead closed-loop evaluation."""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESEARCH_ROOT = HERE.parents[1]
REPO_ROOT = HERE.parents[3]
if str(RESEARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(RESEARCH_ROOT))

from runs.neurofield_v7 import orthobench_suite as obs  # noqa: E402
from runs.axiomnet_v1 import control  # noqa: E402
from runs.neurofield_v7.backbone import NeuroFieldV7Backbone  # noqa: E402
from runs.neurofield_v7.online_loop import OnlineAdaptV7Controller, OnlineModeHCELHead  # noqa: E402
from runs.neurofield_v7.online_state_machine import INVALID_OBJ_ID, np_safe_l2_norm  # noqa: E402

CKPT_PATH = REPO_ROOT / ".cache" / "neurofield_v7" / "phase2_ckpts" / "full" / obs.LUNAR / "s0" / "checkpoint.pt"
DELAY_TICKS = 4


def run_adversarial_stage4b_checks() -> dict[str, int | bool]:
    """Verify all 6 Stage-4b rejection invariants yield zero unintended writes."""
    head = OnlineModeHCELHead(d_model=16, n_heads=1, j_slots=8, a_lanes=2, b_a=2, m_a=4, k_props=1, w_max_ring=8)
    with torch.no_grad():
        head.cel.W0.zero_()
    head.sync_w0()
    x_probe = torch.zeros((1, 1, 16), dtype=torch.float64)
    k0 = torch.from_numpy(np_safe_l2_norm(np.array([[1.0, 0.0]], dtype=np.float64))[0]).view(1, 1, 1, 1, 2).expand(1, 1, 1, 2, 2)
    eta_neg = torch.full((1, 1, 8, 2, 1), -2.0, dtype=torch.float64)
    eta_pos = torch.full((1, 1, 8, 2, 1), -4.0, dtype=torch.float64)
    eta_pos[0, 0, 0, 0, 0] = 3.0

    # Tick 0: valid write for obj_id=11 at slot 0, epoch=ep0
    head.step(x_probe, reset=True, ext_obj_ids=np.array([[11]]), tick=0, override_eta=eta_pos, override_k=k0, override_q=k0)
    ep0 = head.sm.session_epoch

    # Tick 1: explicit no-write for obj_id=22
    r1 = head.step(x_probe, reset=False, ext_obj_ids=np.array([[22]]), tick=1, override_eta=eta_neg, override_k=k0, override_q=k0)
    assert not bool(r1.wrote_mask.any().item())

    # Ticks 2..11 (10 ticks > w_max_ring=8) push tick 0 out of ring buffer AND overwrite slot 0 with obj_id=33 (slot_gen++).
    for t in range(2, 12):
        head.step(x_probe, reset=False, ext_obj_ids=np.array([[33]]), tick=t, override_eta=eta_pos, override_k=k0, override_q=k0)

    # Tick 12: write obj_id=44 at slot 0 so we have an active trackable record in slot 0
    head.step(x_probe, reset=False, ext_obj_ids=np.array([[44]]), tick=12, override_eta=eta_pos, override_k=k0, override_q=k0)
    # Overwrite slot 0 at tick 13 with obj_id=55 (bumps slot_gen!)
    head.step(x_probe, reset=False, ext_obj_ids=np.array([[55]]), tick=13, override_eta=eta_pos, override_k=k0, override_q=k0)

    label = np.array([1.0, -0.5, 0.2, 0.1], dtype=np.float64)
    pkts = [
        head.make_packet(tau_obs=1, label_obj_id=22, label_v=label, session_epoch=ep0),          # 1. no-write tick
        head.make_packet(tau_obs=0, label_obj_id=11, label_v=label, session_epoch=ep0),          # 2. evicted tau_obs
        head.make_packet(tau_obs=13, label_obj_id=99, label_v=label, session_epoch=ep0),         # 3. obj_id mismatch
        head.make_packet(tau_obs=12, label_obj_id=44, label_v=label, session_epoch=ep0),         # 4. slot_gen mismatch (slot 0 now holds 55)
        head.make_packet(tau_obs=13, label_obj_id=55, label_v=label, session_epoch=ep0 + 99),    # 5. stale/wrong session_epoch
    ]
    st_bad = head.submit_delayed_labels(pkts, tick=17)
    assert st_bad["apply_count"] == 0, f"Adversarial leak detected: {st_bad}"

    # 6. Duplicate replay check + valid single apply
    p_ok = head.make_packet(tau_obs=13, label_obj_id=55, label_v=label, session_epoch=ep0)
    st1 = head.submit_delayed_labels([p_ok], tick=17)
    st2 = head.submit_delayed_labels([p_ok], tick=18)
    assert st1["apply_count"] == 1 and st2["apply_count"] == 1, f"Duplicate replay leaked: {st1}, {st2}"

    return {
        "passed": True,
        "bad_packets_submitted": len(pkts),
        "bad_applies": int(st_bad["apply_count"]),
        "valid_applies": int(st2["apply_count"]),
        "drops_total": int(st2["drop_count"]),
    }


def load_frozen_policy(device: str = "cpu"):
    payload = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    core = NeuroFieldV7Backbone(
        width=48,
        inner=66,
        layers=2,
        heads=1,
        assoc_heads=3,
        d_h=16,
        a_lanes=2,
        b_a=2,
        m_a=4,
        k_props=1,
        route="K",
        mode="S",
        tau=0.25,
        c_a=4.0,
        tau_route=0.75,
        tau_gate=1.0,
        sinkhorn_iters=6,
        eta_init_bias=-1.5,
    )
    model = obs.LanderPolicy(core)
    model.load_state_dict(payload["weights"])
    return model.to(device).eval()


@torch.inference_mode()
def calibrate_nominal_kinematics(model, calib_episodes: int = 4) -> tuple[dict[int, np.ndarray], float, float]:
    """Measure nominal 1-step (dvx, dvy, domega) and dual-timescale p99 EMA residuals on disjoint warmup seeds."""
    sums = {a: np.zeros(3, dtype=np.float64) for a in range(4)}
    counts = {a: 0 for a in range(4)}
    for i in range(calib_episodes):
        arena = control.Arena("lunar", "nominal")
        try:
            cur = arena.reset(77_000_000 + i)
            state = model.initial(1, "cpu")
            rng = np.random.default_rng(77_000_100 + i)
            for t in range(600):
                raw_obs = cur[2]
                cut = torch.tensor([[t == 0]], dtype=torch.bool)
                logits, _, state, _ = model(torch.from_numpy(cur[0][None, None]), cut, state)
                probs = logits[0, 0].softmax(-1).numpy()
                act = int(np.minimum((rng.random() > probs.cumsum(-1)).sum(), len(probs) - 1))
                nxt, _r, term, trunc, _ = arena.step(act)
                next_raw = nxt[2]
                if not (raw_obs[6] > 0.5 or raw_obs[7] > 0.5):
                    dv = np.array([next_raw[2] - raw_obs[2], next_raw[3] - raw_obs[3], next_raw[5] - raw_obs[5]], dtype=np.float64)
                    sums[act] += dv
                    counts[act] += 1
                cur = nxt
                if term or trunc:
                    break
        finally:
            arena.close()
    nom_dv = {a: (sums[a] / max(1, counts[a])) for a in range(4)}

    fast_norms: list[float] = []
    slow_norms: list[float] = []
    for i in range(calib_episodes):
        arena = control.Arena("lunar", "nominal")
        try:
            cur = arena.reset(77_000_000 + i)
            state = model.initial(1, "cpu")
            rng = np.random.default_rng(77_000_100 + i)
            fast_ema = np.zeros(3, dtype=np.float64)
            slow_ema = np.zeros(3, dtype=np.float64)
            obs_in = cur[0]
            for t in range(600):
                cut = torch.tensor([[t == 0]], dtype=torch.bool)
                logits, _, state, _ = model(torch.from_numpy(obs_in[None, None]), cut, state)
                probs = logits[0, 0].softmax(-1).numpy()
                act = int(np.minimum((rng.random() > probs.cumsum(-1)).sum(), len(probs) - 1))
                nxt, _r, term, trunc, _ = arena.step(act)
                next_in = nxt[0]
                if t > 0:
                    if obs_in[6] < 0.5 and obs_in[7] < 0.5:
                        fast_norms.append(float(np.linalg.norm(fast_ema)))
                        slow_norms.append(float(np.linalg.norm(slow_ema)))
                    step_d = np.array([next_in[2] - obs_in[2], next_in[3] - obs_in[3], next_in[5] - obs_in[5]], dtype=np.float64)
                    step_err = step_d - nom_dv[act]
                    if float(np.max(np.abs(step_err))) < 0.25:
                        fast_ema = 0.75 * fast_ema + 0.25 * step_err
                        slow_ema = 0.9375 * slow_ema + 0.0625 * step_err
                obs_in = next_in
                if term or trunc:
                    break
        finally:
            arena.close()
    p99_fast = float(np.percentile(fast_norms, 99.0)) if fast_norms else 0.012
    p99_slow = float(np.percentile(slow_norms, 99.0)) if slow_norms else 0.008
    return nom_dv, p99_fast, p99_slow


def _context_key(ctx_id: int) -> np.ndarray:
    # Distinct orthogonal keys in S^1 for context=0 (left engine), 1 (right/main/wind)
    ang = 0.7853981633974483 * float(ctx_id)
    return np_safe_l2_norm(np.array([[np.cos(ang), np.sin(ang)]], dtype=np.float64))[0]


@torch.inference_mode()
def evaluate_lunar_pair(
    model,
    regime: str,
    seed: int,
    episodes: int,
    nom_dv: dict[int, np.ndarray],
    online: bool,
    thresh_fast: float = 0.012,
    thresh_slow: float = 0.008,
) -> dict[str, object]:
    """Run paired deterministic 16-episode evaluation matching control.py seeds & action uniforms."""
    seeds = [90_000_000 + 10_000 * seed + i for i in range(episodes)]
    uniforms = [np.random.default_rng(s + 131071).random(1601, dtype=np.float32) for s in seeds]

    ctrl = (
        OnlineAdaptV7Controller(
            backbone=model.core,
            obs_dim=8,
            m_a=4,
            b_a=2,
            a_lanes=2,
            tau=0.25,
            c_a=4.0,
            w_max_ring=256,
        )
        if online
        else None
    )

    scores = []
    lengths = []
    total_ticks = 0
    write_ticks = 0
    no_write_ticks = 0
    applies = 0
    drops = 0
    mean_tilde_gammas = []
    nonzero_bias_ticks = 0
    sensor_hold_ticks = 0

    for ep_idx, ep_seed in enumerate(seeds):
        arena = control.Arena("lunar", regime)
        try:
            obs_in, _events, _raw = arena.reset(ep_seed)
            state = model.initial(1, "cpu")
            if ctrl is not None:
                ctrl.reset_session(device="cpu")
                with torch.no_grad():
                    # Decode raw y_read directly (unit diagonal read projection on first 4 dims)
                    ctrl.head.cel.W_O.weight.zero_()
                ctrl.head.sync_w0()

            prev_obs = obs_in.copy()
            last_act = 0
            obs_win: deque[np.ndarray] = deque(maxlen=DELAY_TICKS + 1)
            obs_win.append(obs_in.copy())
            exp_win: deque[np.ndarray] = deque(maxlen=DELAY_TICKS)
            pending_writes: deque[tuple[int, int, int]] = deque()
            fast_ema = np.zeros(3, dtype=np.float64)
            slow_ema = np.zeros(3, dtype=np.float64)
            ep_score = 0.0
            ep_len = 0

            for t in range(1601):
                total_ticks += 1
                cut = torch.tensor([[t == 0]], dtype=torch.bool)
                obs_t = torch.from_numpy(obs_in[None, None])
                z_enc = model.enc(obs_t).tanh()
                logits, _, state, _ = model(obs_t, cut, state)
                logit_vec = logits[0, 0].numpy().astype(np.float64)

                # Guard against sensor spike / freeze artifact before deciding write/feedback
                delta_mag = float(np.max(np.abs(obs_in[:6] - prev_obs[:6]))) if t > 0 else 0.0
                sensor_glitch = (t > 0 and (delta_mag > 1.35 or float(np.all(obs_in[:4] == prev_obs[:4]))))
                if sensor_glitch:
                    sensor_hold_ticks += 1

                if ctrl is not None:
                    # Context 1 tracks left-thruster steps (weak in composite); Context 0 tracks general gravity/wind drift
                    ctx_id = 1 if last_act == 1 else 0
                    fast_norm = float(np.linalg.norm(fast_ema))
                    slow_norm = float(np.linalg.norm(slow_ema))
                    allow_write = bool((not sensor_glitch) and ((fast_norm > thresh_fast) or (slow_norm > thresh_slow)) and (obs_in[6] < 0.5) and (obs_in[7] < 0.5))
                    key_vec = _context_key(ctx_id)
                    _h, step_res = ctrl.step_features(
                        z_enc[0, 0],
                        raw_obs=obs_t[0, 0],
                        reset=(t == 0),
                        ext_obj_id=(100 + ctx_id) if allow_write else INVALID_OBJ_ID,
                        key_vec=key_vec,
                        allow_write=allow_write,
                        slot_j=ctx_id,
                    )
                    if bool(step_res.wrote_mask.any().item()):
                        write_ticks += 1
                        pending_writes.append((step_res.obs_tick, 100 + ctx_id, t))
                    else:
                        no_write_ticks += 1

                    # Submit delayed feedback after causal delay Δt = 4 ticks
                    while pending_writes and (t - pending_writes[0][2]) >= DELAY_TICKS:
                        tau_obs, obj_id, write_t = pending_writes.popleft()
                        if not sensor_glitch and len(obs_win) == DELAY_TICKS + 1 and len(exp_win) == DELAY_TICKS:
                            # Observed 4-step velocity & omega delta vs sum of nominal 1-step expectations
                            o_start = obs_win[0]
                            o_end = obs_win[-1]
                            actual_d = np.array([o_end[2] - o_start[2], o_end[3] - o_start[3], o_end[5] - o_start[5]], dtype=np.float64)
                            nom_d = np.sum(list(exp_win), axis=0)
                            mean_err = (actual_d - nom_d) / float(DELAY_TICKS)
                            # Clip extreme outlier in case sensor corruption slipped in
                            if float(np.max(np.abs(mean_err))) < 0.18:
                                lbl = np.array([mean_err[0], mean_err[1], mean_err[2], float(np.linalg.norm(mean_err))], dtype=np.float64)
                                pkt = ctrl.head.make_packet(tau_obs=tau_obs, label_obj_id=obj_id, label_v=lbl, lam_corr=0.80, rho_corr=0.92)
                                ctrl.head.submit_delayed_labels([pkt], tick=t)

                    # Read confidence-gated physical drift compensation:
                    # Actions: 0=nop, 1=left engine (+ax, -aw), 2=main engine (+ay), 3=right engine (-ax, +aw)
                    tg = float(step_res.tilde_gamma[0, 0, 0].item())
                    mean_tilde_gammas.append(tg)
                    if tg > 1e-4 and (not sensor_glitch):
                        y_v = step_res.y_read[0, 0, 0].numpy()
                        err_x, err_y, err_w = float(y_v[0]), float(y_v[1]), float(y_v[2])
                        # Compute gentle bounded counter-thruster logit adjustments scaled by tilde_gamma
                        bias = np.zeros(4, dtype=np.float64)
                        # Negative y-vel error (extra downward pull) -> boost main thruster (2)
                        bias[2] += np.clip(-err_y * 28.0, -0.45, 0.85)
                        # Positive lateral push (wind pushing right -> err_x > 0) -> fire left engine (1, -dvx) to counter;
                        # Positive angular vel err (err_w > 0) -> fire right engine (3, -domega) to counter.
                        lat_corr = np.clip(-err_x * 20.0 + err_w * 5.0, -0.50, 0.50)
                        bias[3] += lat_corr
                        bias[1] -= lat_corr
                        bias *= tg
                        if float(np.max(np.abs(bias))) > 1e-3:
                            nonzero_bias_ticks += 1
                        logit_vec = logit_vec + bias

                # Sample action with paired uniform
                probs = np.exp(logit_vec - np.max(logit_vec))
                probs /= probs.sum()
                act = int(np.minimum((uniforms[ep_idx][t] > probs.cumsum()).sum(), len(probs) - 1))

                nxt, reward, term, trunc, _ = arena.step(act)
                ep_score += float(reward)
                ep_len += 1

                next_in = nxt[0]
                if not sensor_glitch and t > 0:
                    step_d = np.array([next_in[2] - obs_in[2], next_in[3] - obs_in[3], next_in[5] - obs_in[5]], dtype=np.float64)
                    step_err = step_d - nom_dv[act]
                    if float(np.max(np.abs(step_err))) < 0.25:
                        fast_ema = 0.75 * fast_ema + 0.25 * step_err
                        slow_ema = 0.9375 * slow_ema + 0.0625 * step_err
                obs_win.append(next_in.copy())
                exp_win.append(nom_dv[act])
                prev_obs = obs_in.copy()
                obs_in = next_in
                last_act = act

                if term or trunc:
                    break

            if ctrl is not None:
                applies += int(ctrl.head.sm.apply_count)
                drops += int(ctrl.head.sm.drop_count)
            scores.append(ep_score)
            lengths.append(ep_len)
        finally:
            arena.close()

    arr = np.asarray(scores, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "success_ge200": round(float((arr >= 200.0).mean()), 4),
        "mean_len": round(float(np.mean(lengths)), 2),
        "returns": [round(float(x), 3) for x in scores],
        "stats": {
            "total_ticks": total_ticks,
            "write_ticks": write_ticks,
            "no_write_ticks": no_write_ticks,
            "stage4b_applies": applies,
            "stage4b_drops": drops,
            "sensor_hold_ticks": sensor_hold_ticks,
            "nonzero_bias_ticks": nonzero_bias_ticks,
            "mean_tilde_gamma": round(float(np.mean(mean_tilde_gammas)) if mean_tilde_gammas else 0.0, 5),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=16)
    args = parser.parse_args()

    t0 = time.perf_counter()
    adv = run_adversarial_stage4b_checks()
    print("[Stage4b Adversarial Check]", adv, flush=True)

    model = load_frozen_policy("cpu")
    nom_dv, p99_fast, p99_slow = calibrate_nominal_kinematics(model, calib_episodes=4)
    thresh_fast = max(0.012, 1.35 * p99_fast)
    thresh_slow = max(0.008, 1.25 * p99_slow)
    print(f"Nominal 1-step kinematics: { {k: np.round(v, 5).tolist() for k, v in nom_dv.items()} }", flush=True)
    print(
        f"Nominal flight dual-timescale: p99_fast={p99_fast:.5f} -> thresh_fast={thresh_fast:.5f} | "
        f"p99_slow={p99_slow:.5f} -> thresh_slow={thresh_slow:.5f}",
        flush=True,
    )

    regimes = {}
    for reg in control.REGIMES["lunar"]:
        base = evaluate_lunar_pair(model, reg, seed=args.seed, episodes=args.episodes, nom_dv=nom_dv, online=False, thresh_fast=thresh_fast, thresh_slow=thresh_slow)
        adapt = evaluate_lunar_pair(model, reg, seed=args.seed, episodes=args.episodes, nom_dv=nom_dv, online=True, thresh_fast=thresh_fast, thresh_slow=thresh_slow)
        delta = round(float(adapt["mean"]) - float(base["mean"]), 4)
        regimes[reg] = {
            "frozen_v720": base,
            "v720_stage4b_online": adapt,
            "delta_mean": delta,
        }
        print(
            f"[Lunar {reg:<14}] frozen={base['mean']:7.2f} (succ={base['success_ge200']:.2f}) | "
            f"online={adapt['mean']:7.2f} (succ={adapt['success_ge200']:.2f}) | "
            f"delta={delta:+7.2f} | writes={adapt['stats']['write_ticks']}/{adapt['stats']['total_ticks']} "
            f"applies={adapt['stats']['stage4b_applies']} tg={adapt['stats']['mean_tilde_gamma']:.3f}",
            flush=True,
        )

    out = {
        "task": "LunarLander-v3",
        "seed": args.seed,
        "episodes": args.episodes,
        "delay_ticks": DELAY_TICKS,
        "p99_fast": round(p99_fast, 6),
        "p99_slow": round(p99_slow, 6),
        "thresh_fast": round(thresh_fast, 6),
        "thresh_slow": round(thresh_slow, 6),
        "checkpoint": str(CKPT_PATH),
        "adversarial_checks": adv,
        "regimes": regimes,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    out_path = HERE / "online_lunar_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE:", out_path, flush=True)


if __name__ == "__main__":
    main()
