"""Zero-shot Sim-to-Sim evaluation inside Gazebo Jetty Docker (gz.transport + NumPy)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Dict, List, Tuple

import numpy as np

# Runs inside ghcr.io/openrobotics/gazebo:jetty-full where gz.transport & gz.msgs are installed.
try:
    import gz.transport as gzt
    from gz.msgs.imu_pb2 import IMU
    from gz.msgs.odometry_pb2 import Odometry
    from gz.msgs.twist_pb2 import Twist
except ImportError:
    gzt = None

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
from rollover.env import (  # noqa: E402
    ACTOR_OBS_DIM,
    GOAL_DIM,
    HISTORY_LEN,
    PROPRIO_DIM,
    action_to_cmd,
    cmd_to_action,
    pure_pursuit_action,
    tilt_rule_action,
)
from rollover.eval_suite import NumpyActorPolicy  # noqa: E402
from rollover.stability import DynamicRolloverCBF, compute_force_angle_margin  # noqa: E402

WHEEL_RADIUS_M = 0.045
TRACK_SEPARATION_M = 0.41


def quat_to_euler(qw: float, qx: float, qy: float, qz: float) -> Tuple[float, float, float, np.ndarray]:
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    R = np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw, R


def _gauntlet_height(wx: float, wy: float) -> float:
    """Analytical surface height for smooth double-ramp agtc_rollover_gauntlet.sdf."""
    z = 0.0
    # Zone 1 smooth double-ramp moguls
    if -0.05 <= wy <= 0.55:
        if 2.50 <= wx <= 3.50:
            z = max(z, 0.05 + (wx - 3.00) * math.tan(0.18))
        if 3.46 <= wx <= 4.46:
            z = max(z, 0.05 - (wx - 3.96) * math.tan(0.18))
        if 5.70 <= wx <= 6.70:
            z = max(z, 0.05 + (wx - 6.20) * math.tan(0.22))
        if 6.66 <= wx <= 7.66:
            z = max(z, 0.05 - (wx - 7.16) * math.tan(0.22))
    if -0.55 <= wy <= 0.05:
        if 4.10 <= wx <= 5.10:
            z = max(z, 0.05 + (wx - 4.60) * math.tan(0.20))
        if 5.06 <= wx <= 6.06:
            z = max(z, 0.05 - (wx - 5.56) * math.tan(0.20))
    # Zone 2 steep crest (~21.8 deg)
    if abs(wy) <= 1.6:
        if 7.9 <= wx <= 11.1:
            z = max(z, 0.50 + (wx - 9.5) * math.tan(0.38))
        if 10.85 <= wx <= 12.15:
            z = max(z, 1.085)
        if 11.9 <= wx <= 15.1:
            z = max(z, 0.50 - (wx - 13.5) * math.tan(0.38))
    # Zone 3 lateral cross-slope (~21.8 deg)
    if 15.4 <= wx <= 17.8 and abs(wy) <= 2.1:
        z = max(z, 0.24 + (wx - 16.6) * math.tan(0.22) + wy * math.tan(0.18))
    if 17.6 <= wx <= 22.4 and abs(wy) <= 2.2:
        z = max(z, 0.50 + wy * math.tan(0.38))
    if 22.2 <= wx <= 24.6 and abs(wy) <= 2.1:
        z = max(z, 0.24 - (wx - 23.4) * math.tan(0.22) + wy * math.tan(0.18))
    # Zone 4 smooth boulder bumps & compound ridge
    if 0.0 <= wy <= 0.56:
        if 24.85 <= wx <= 25.75:
            z = max(z, 0.05 + (wx - 25.3) * math.tan(0.19))
        if 25.70 <= wx <= 26.60:
            z = max(z, 0.05 - (wx - 26.15) * math.tan(0.19))
    if -0.56 <= wy <= 0.0:
        if 26.25 <= wx <= 27.15:
            z = max(z, 0.05 + (wx - 26.7) * math.tan(0.19))
        if 27.10 <= wx <= 28.00:
            z = max(z, 0.05 - (wx - 27.55) * math.tan(0.19))
    if abs(wy) <= 1.4:
        if 27.7 <= wx <= 29.5:
            z = max(z, 0.11 + (wx - 28.6) * math.tan(0.18) + wy * math.tan(0.24))
        if 29.4 <= wx <= 31.2:
            z = max(z, 0.11 - (wx - 30.3) * math.tan(0.18) + wy * math.tan(0.24))
    return float(z)


def sample_world_patch(
    world_name: str,
    x: float,
    y: float,
    yaw: float,
    rubicon_hfield: np.ndarray | None,
) -> np.ndarray:
    lx = np.linspace(-1.0, 2.2, 9)
    ly = np.linspace(1.2, -1.2, 9)
    LX, LY = np.meshgrid(lx, ly, indexing="ij")
    c_y, s_y = math.cos(yaw), math.sin(yaw)
    WX = x + c_y * LX - s_y * LY
    WY = y + s_y * LX + c_y * LY

    if world_name == "agtc_rubicon" and rubicon_hfield is not None:
        H, W = rubicon_hfield.shape

        def _q(px: float, py: float) -> float:
            u = float(np.clip((px + 18.75) / 37.5 * (W - 1), 0.0, W - 1.0001))
            v = float(np.clip((18.75 - py) / 37.5 * (H - 1), 0.0, H - 1.0001))
            ix, iy = int(u), int(v)
            tx, ty = u - ix, v - iy
            return float(
                (1 - ty) * ((1 - tx) * rubicon_hfield[iy, ix] + tx * rubicon_hfield[iy, ix + 1])
                + ty * ((1 - tx) * rubicon_hfield[iy + 1, ix] + tx * rubicon_hfield[iy + 1, ix + 1])
            )

        z0 = _q(x, y)
        patch = np.array([[_q(float(WX[r, c]), float(WY[r, c])) - z0 for c in range(9)] for r in range(9)], dtype=np.float32)
        return patch
    else:
        z0 = _gauntlet_height(x, y)
        patch = np.array(
            [[_gauntlet_height(float(WX[r, c]), float(WY[r, c])) - z0 for c in range(9)] for r in range(9)],
            dtype=np.float32,
        )
        return patch


def run_single_gazebo_episode(
    world_sdf: Path,
    world_key: str,
    waypoints: List[Tuple[float, float]],
    method_name: str,
    actor_npz: Path | None,
    use_cbf: bool,
    rubicon_hfield_path: Path | None,
    max_sim_s: float = 30.0,
    max_wall_s: float = 120.0,
) -> Dict[str, Any]:
    assert gzt is not None, "Must run inside Gazebo Jetty container with gz.transport"
    rubicon_hf = np.load(rubicon_hfield_path) if (rubicon_hfield_path and rubicon_hfield_path.exists()) else None

    # Strip gz-sim-sensors-system in headless eval copy for real-time physics throughput;
    # GUI world SDF retains stereo cameras.
    headless_sdf = Path(f"/tmp/agtc_headless_{world_key}.sdf")
    sdf_text = world_sdf.read_text(encoding="utf-8")
    sdf_text = re.sub(r"<plugin[^>]*gz-sim-sensors-system[^>]*>.*?</plugin>", "", sdf_text, flags=re.S)
    headless_sdf.write_text(sdf_text, encoding="utf-8")

    proc = subprocess.Popen(
        ["gz", "sim", "-v", "1", "-s", "-r", str(headless_sdf)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    policy = NumpyActorPolicy(actor_npz) if actor_npz is not None else None
    cbf = DynamicRolloverCBF()

    node = gzt.Node()
    state: Dict[str, Any] = {
        "odom_ready": False,
        "imu_ready": False,
        "sim_t": 0.0,
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "qw": 1.0,
        "qx": 0.0,
        "qy": 0.0,
        "qz": 0.0,
        "vx": 0.0,
        "vy": 0.0,
        "vz": 0.0,
        "wx": 0.0,
        "wy": 0.0,
        "wz": 0.0,
        "ax": 0.0,
        "ay": 0.0,
        "az": 9.81,
    }

    def on_odom(msg: Odometry) -> None:
        p = msg.pose.position
        q = msg.pose.orientation
        tw = msg.twist
        state["sim_t"] = float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nsec)
        state["x"], state["y"], state["z"] = p.x, p.y, p.z
        state["qw"], state["qx"], state["qy"], state["qz"] = q.w, q.x, q.y, q.z
        state["vx"], state["vy"], state["vz"] = tw.linear.x, tw.linear.y, tw.linear.z
        state["odom_ready"] = True

    def on_imu(msg: IMU) -> None:
        av = msg.angular_velocity
        la = msg.linear_acceleration
        state["wx"], state["wy"], state["wz"] = av.x, av.y, av.z
        state["ax"], state["ay"], state["az"] = la.x, la.y, la.z
        state["imu_ready"] = True

    node.subscribe(Odometry, "/agtc/odometry", on_odom)
    node.subscribe(IMU, "/agtc/imu", on_imu)
    pub = node.advertise("/cmd_vel", Twist)

    t0 = time.monotonic()
    while not (state["odom_ready"] and state["imu_ready"]):
        if time.monotonic() - t0 > 20.0:
            proc.terminate()
            proc.wait(timeout=5)
            return {"method": method_name, "world": world_key, "error": "timeout waiting for sensors"}
        time.sleep(0.05)

    # Settle phase (>=0.6s sim-time) to let chassis settle on terrain before recording metrics
    sim_t0 = state["sim_t"]
    tw_zero = Twist()
    t_settle = time.monotonic()
    while state["sim_t"] - sim_t0 < 0.6:
        if time.monotonic() - t_settle > 30.0:
            break
        pub.publish(tw_zero)
        time.sleep(0.02)

    history = np.zeros((HISTORY_LEN, PROPRIO_DIM), dtype=np.float32)
    prev_cmd = (0.0, 0.0)
    prev_pos = np.array([state["x"], state["y"], state["z"]], dtype=np.float64)
    prev_v_body = np.zeros(3, dtype=np.float64)
    acc_ema = np.zeros(3, dtype=np.float64)

    wp_idx = 0
    flipped = False
    min_fa = 90.0
    max_roll = 0.0
    max_pitch = 0.0
    intvs = 0
    steps = 0
    speeds: List[float] = []

    sim_t_start = state["sim_t"]
    prev_sim_t = sim_t_start
    last_ctrl_sim_t = sim_t_start
    t_loop_start = time.monotonic()
    try:
        while (
            (state["sim_t"] - sim_t_start < max_sim_s)
            and (time.monotonic() - t_loop_start < max_wall_s)
            and wp_idx < len(waypoints)
        ):
            if steps > 0:
                while (state["sim_t"] - last_ctrl_sim_t < 0.045) and (time.monotonic() - t_loop_start < max_wall_s):
                    time.sleep(0.005)

            now_sim_t = state["sim_t"]
            dt_sim = max(1e-3, now_sim_t - prev_sim_t) if steps > 0 else 0.05
            last_ctrl_sim_t = now_sim_t
            prev_sim_t = now_sim_t

            x, y, z = state["x"], state["y"], state["z"]
            pos = np.array([x, y, z], dtype=np.float64)
            roll, pitch, yaw, R = quat_to_euler(state["qw"], state["qx"], state["qy"], state["qz"])
            if steps == 0:
                v_world = np.zeros(3, dtype=np.float64)
            else:
                v_world = np.clip((pos - prev_pos) / dt_sim, -6.0, 6.0)
            prev_pos = pos.copy()
            v_body = R.T @ v_world
            if steps > 0:
                raw_acc = np.clip((v_body - prev_v_body) / dt_sim, -10.0, 10.0)
                acc_ema = 0.25 * raw_acc + 0.75 * acc_ema
            prev_v_body = v_body.copy()

            fa = compute_force_angle_margin(roll, pitch, float(acc_ema[0]), float(acc_ema[1]), float(acc_ema[2]))
            min_fa = min(min_fa, fa.theta_fa_deg)
            max_roll = max(max_roll, abs(math.degrees(roll)))
            max_pitch = max(max_pitch, abs(math.degrees(pitch)))
            speeds.append(float(math.hypot(v_world[0], v_world[1])))

            if abs(roll) > math.radians(48.0) or abs(pitch) > math.radians(52.0) or R[2, 2] < 0.60:
                flipped = True
                break

            gx, gy = waypoints[wp_idx]
            dist = math.hypot(gx - x, gy - y)
            if dist < 0.90:
                wp_idx += 1
                if wp_idx >= len(waypoints):
                    break
                gx, gy = waypoints[wp_idx]
                dist = math.hypot(gx - x, gy - y)

            c_y, s_y = math.cos(yaw), math.sin(yaw)
            dx_b = c_y * (gx - x) + s_y * (gy - y)
            dy_b = -s_y * (gx - x) + c_y * (gy - y)
            ang_err = math.atan2(dy_b, dx_b)

            v_curr = float(v_body[0])
            wx, wy, wz = state["wx"], state["wy"], state["wz"]
            v_l = v_curr - 0.5 * TRACK_SEPARATION_M * wz
            v_r = v_curr + 0.5 * TRACK_SEPARATION_M * wz

            proprio = np.array(
                [
                    roll / 0.8,
                    pitch / 0.8,
                    wx / 3.0,
                    wy / 3.0,
                    wz / 3.0,
                    state["ax"] / 9.81,
                    state["ay"] / 9.81,
                    state["az"] / 9.81,
                    v_l / 3.0,
                    v_r / 3.0,
                    prev_cmd[0] / 2.6,
                    prev_cmd[1] / 2.6,
                ],
                dtype=np.float32,
            )
            if steps == 0:
                history[:] = proprio
            else:
                history[:-1] = history[1:]
                history[-1] = proprio

            patch = sample_world_patch(world_key, x, y, yaw, rubicon_hf)
            goal_feat = np.array(
                [
                    min(1.5, dist / 15.0),
                    math.cos(ang_err),
                    math.sin(ang_err),
                    np.clip(dx_b / 10.0, -1.5, 1.5),
                    np.clip(dy_b / 10.0, -1.5, 1.5),
                ],
                dtype=np.float32,
            )
            actor_obs = np.concatenate([history.ravel(), goal_feat, patch.ravel()]).astype(np.float32)

            info_dict = {
                "ang_err": ang_err,
                "dist": dist,
                "roll_obs": roll,
                "pitch_obs": pitch,
            }
            if policy is not None:
                raw_act = policy.act(actor_obs)
            elif method_name == "TiltRule":
                raw_act = tilt_rule_action(info_dict)
            else:
                raw_act = pure_pursuit_action(info_dict, speed=2.0)

            v_des, w_des = action_to_cmd(raw_act)
            if use_cbf:
                v_cmd, w_cmd, intv = cbf.filter(v_des, w_des, roll, pitch, wx, wy, wz, v_curr, patch)
            else:
                v_cmd, w_cmd, intv = v_des, w_des, False

            intvs += int(intv)
            prev_cmd = (v_cmd, w_cmd)
            tw = Twist()
            tw.linear.x = float(v_cmd)
            tw.angular.z = float(w_cmd)
            pub.publish(tw)

            steps += 1

        # Stop rover cleanly
        tw_stop = Twist()
        pub.publish(tw_stop)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    return {
        "method": method_name,
        "world": world_key,
        "waypoints_reached": wp_idx,
        "waypoints_total": len(waypoints),
        "completed_all": wp_idx >= len(waypoints) and not flipped,
        "flipped": flipped,
        "min_fa_deg": round(float(min_fa), 2),
        "max_roll_deg": round(float(max_roll), 2),
        "max_pitch_deg": round(float(max_pitch), 2),
        "mean_speed": round(float(np.mean(speeds)) if speeds else 0.0, 3),
        "intv_rate": round(float(intvs / max(1, steps)), 4),
        "steps": steps,
        "sim_time_s": round(float(state["sim_t"] - sim_t_start), 2),
        "end_xyz": [round(state["x"], 2), round(state["y"], 2), round(state["z"], 2)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs" / "rollover_sota_v1")
    parser.add_argument(
        "--rubicon-hfield",
        type=Path,
        default=ROOT / "runs" / "rollover_sota_v1" / "rubicon_hfield.npy",
    )
    args = parser.parse_args()

    gauntlet_wps = [
        (3.5, 0.2),
        (6.7, 0.0),
        (11.5, 0.0),
        (15.5, 0.0),
        (20.0, 0.0),
        (24.0, 0.0),
        (26.5, 0.0),
        (29.8, 0.0),
    ]
    rubicon_wps = [
        (7.5, 2.5),
        (8.0, 5.5),
        (8.0, 8.5),
        (8.0, 11.5),
    ]

    methods = [
        ("PurePursuit", None, False),
        ("TiltRule", None, False),
        ("PurePursuit+FA-CBF", None, True),
        ("asym_ppo", args.runs_root / "asym_ppo" / "seed_0" / "best_actor.npz", False),
        ("asym_ppo_lag", args.runs_root / "asym_ppo_lag" / "seed_0" / "best_actor.npz", False),
        ("fa_saferl_cbf", args.runs_root / "fa_saferl_cbf" / "seed_0" / "best_actor.npz", True),
        ("fa_saferl_cbf_nopatch", args.runs_root / "fa_saferl_cbf_nopatch" / "seed_0" / "best_actor.npz", True),
    ]

    results = []
    for world_key, world_sdf, wps, sim_s, wall_s in [
        ("agtc_rollover_gauntlet", ROOT / "worlds" / "agtc_rollover_gauntlet.sdf", gauntlet_wps, 30.0, 120.0),
        ("agtc_rubicon", ROOT / "worlds" / "agtc_rubicon.sdf", rubicon_wps, 20.0, 120.0),
    ]:
        for name, npz, use_cbf in methods:
            if npz is not None and not npz.exists():
                alt = npz.with_name("final_actor.npz")
                npz = alt if alt.exists() else None
                if npz is None:
                    continue
            res = run_single_gazebo_episode(
                world_sdf,
                world_key,
                wps,
                name,
                npz,
                use_cbf,
                args.rubicon_hfield,
                max_sim_s=sim_s,
                max_wall_s=wall_s,
            )
            print(json.dumps(res), flush=True)
            results.append(res)

    out_path = args.runs_root / "gazebo_sim2sim_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
