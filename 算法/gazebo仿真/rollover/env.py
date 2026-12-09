"""Vectorized MuJoCo complex-terrain anti-rollover environment and heuristic baselines."""

from __future__ import annotations

from dataclasses import dataclass
import math
import multiprocessing as mp
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

try:
    import mujoco
except ImportError:
    mujoco = None
import numpy as np

from .stability import CBFConfig, DynamicRolloverCBF, compute_force_angle_margin
from .terrains import (
    HFIELD_MAX_Z,
    TERRAIN_FAMILIES,
    TERRAIN_HALF_SPAN_M,
    TerrainSpec,
    generate_terrain,
    sample_height_and_patch,
)

MODEL_XML = str(Path(__file__).resolve().parents[1] / "models" / "agtc_rover_mujoco.xml")
WHEEL_RADIUS_M = 0.045
TRACK_SEPARATION_M = 0.41
HISTORY_LEN = 5
PROPRIO_DIM = 12
GOAL_DIM = 5
PATCH_DIM = 81
ACTOR_OBS_DIM = HISTORY_LEN * PROPRIO_DIM + GOAL_DIM + PATCH_DIM  # 146
PRIV_DIM = 11
CRITIC_OBS_DIM = ACTOR_OBS_DIM + PRIV_DIM  # 157


def _quat_to_euler_and_rot(q: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
    """Convert MuJoCo (w, x, y, z) quaternion to (roll, pitch, yaw, R_wb)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    # Rotation matrix body->world
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )
    sinp = max(-1.0, min(1.0, -R[2, 0]))
    pitch = math.asin(sinp)
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw, R


def action_to_cmd(action: np.ndarray) -> Tuple[float, float]:
    a0 = float(np.clip(action[0], -1.0, 1.0))
    a1 = float(np.clip(action[1], -1.0, 1.0))
    v_des = 2.6 * a0 if a0 >= 0.0 else 1.2 * a0
    w_des = 2.6 * a1
    return v_des, w_des


def cmd_to_action(v_cmd: float, w_cmd: float) -> Tuple[float, float]:
    a0 = v_cmd / 2.6 if v_cmd >= 0.0 else v_cmd / 1.2
    a1 = w_cmd / 2.6
    return float(np.clip(a0, -1.0, 1.0)), float(np.clip(a1, -1.0, 1.0))


@dataclass
class EnvConfig:
    dt: float = 0.002
    substeps: int = 25  # 20 Hz control
    max_steps: int = 640  # 32 s
    randomize: bool = True
    ood_extreme: bool = False
    use_cbf: bool = False
    cbf_penalty: float = 0.04
    cbf_theta_min_deg: float = 15.0


class AntiRolloverRoverEnv:
    """Single-instance MuJoCo complex-terrain anti-rollover environment."""

    def __init__(self, cfg: EnvConfig | None = None, seed: int = 0):
        if mujoco is None:
            raise RuntimeError("mujoco package is required for AntiRolloverRoverEnv")
        self.cfg = cfg or EnvConfig()
        self.rng = np.random.default_rng(seed)
        self.model = mujoco.MjModel.from_xml_path(MODEL_XML)
        self.model.opt.timestep = self.cfg.dt
        self.data = mujoco.MjData(self.model)

        self._base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self._terrain_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "terrain_geom")
        self._orig_base_mass = float(self.model.body_mass[self._base_body_id])
        self._orig_base_inertia = self.model.body_inertia[self._base_body_id].copy()
        self._orig_base_ipos = self.model.body_ipos[self._base_body_id].copy()
        self._orig_kv = self.model.actuator_gainprm[:16, 0].copy()
        self._orig_force = self.model.actuator_forcerange[:16].copy()

        self._left_wheel_qvel_idx = [
            self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in (
                *(f"left_wheel_{i}_wheel_joint" for i in range(7)),
                "left_front_guide_wheel_joint",
            )
        ]
        self._right_wheel_qvel_idx = [
            self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in (
                *(f"right_wheel_{i}_wheel_joint" for i in range(7)),
                "right_front_guide_wheel_joint",
            )
        ]
        self._left_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in (*(f"left_wheel_{i}_geom" for i in range(7)), "left_front_guide_geom")
        }
        self._right_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in (*(f"right_wheel_{i}_geom" for i in range(7)), "right_front_guide_geom")
        }

        self.cbf = DynamicRolloverCBF(CBFConfig(theta_min_deg=self.cfg.cbf_theta_min_deg))

        self.terrain: TerrainSpec | None = None
        self.goal_span = 16.5
        self.step_count = 0
        self.difficulty = 0.5
        self.mass_scale = 1.0
        self.cog_offset = (0.0, 0.0, 0.0)
        self.friction = 0.85
        self.action_delay = 0
        self.delayed_cmd = (0.0, 0.0)
        self.prev_cmd = (0.0, 0.0)
        self.prev_raw_action = np.zeros(2, dtype=np.float32)
        self.prev_dist = 0.0
        self.history = np.zeros((HISTORY_LEN, PROPRIO_DIM), dtype=np.float32)
        self._last_patch = np.zeros((9, 9), dtype=np.float32)
        self._last_vel_body = np.zeros(3, dtype=np.float64)
        self._last_acc_body = np.zeros(3, dtype=np.float64)
        self._last_info: Dict[str, Any] = {}

    def reset(
        self,
        family: str | None = None,
        difficulty: float | None = None,
        seed: int | None = None,
        goal_span: float | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        deterministic_seed = seed is not None
        if seed is None:
            seed = int(self.rng.integers(0, 49000))
        else:
            self.rng = np.random.default_rng(int(seed) * 1009 + 17)
        if family is None:
            family = str(TERRAIN_FAMILIES[int(self.rng.integers(0, len(TERRAIN_FAMILIES)))])
        if difficulty is None:
            difficulty = float(self.rng.uniform(0.25, 1.0)) if self.cfg.randomize else 0.75
        span = self.goal_span if goal_span is None else float(goal_span)

        self.difficulty = float(difficulty)
        self.terrain = generate_terrain(
            family, difficulty, seed, ood_extreme=self.cfg.ood_extreme, goal_span=span
        )
        self.model.hfield_data[:] = (self.terrain.hfield_m / HFIELD_MAX_Z).ravel()

        # Domain randomization
        if self.cfg.ood_extreme:
            self.mass_scale = 1.50  # 45 kg unseen payload
            self.cog_offset = (0.0, 0.0, 0.09)  # +9 cm higher CoG!
            self.friction = min(self.terrain.friction, 0.38 if family != "split_mu_slip" else 0.20)
            torque_scale = 0.82
            self.action_delay = 1
        elif self.cfg.randomize:
            self.mass_scale = float(self.rng.uniform(0.75, 1.38))
            self.cog_offset = (
                float(self.rng.uniform(-0.05, 0.05)),
                float(self.rng.uniform(-0.035, 0.035)),
                float(self.rng.uniform(-0.01, 0.07)),
            )
            self.friction = float(np.clip(self.terrain.friction * self.rng.uniform(0.85, 1.15), 0.22, 1.15))
            torque_scale = float(self.rng.uniform(0.78, 1.22))
            self.action_delay = int(self.rng.integers(0, 2))
        else:
            self.mass_scale = 1.0
            self.cog_offset = (0.0, 0.0, 0.0)
            self.friction = self.terrain.friction
            torque_scale = 1.0
            self.action_delay = 0

        self.model.body_mass[self._base_body_id] = self._orig_base_mass * self.mass_scale
        self.model.body_inertia[self._base_body_id] = self._orig_base_inertia * self.mass_scale
        self.model.body_ipos[self._base_body_id] = self._orig_base_ipos + np.array(self.cog_offset, dtype=np.float64)
        self.model.geom_friction[self._terrain_geom_id, 0] = self.friction
        self.model.actuator_gainprm[:16, 0] = self._orig_kv * torque_scale
        self.model.actuator_forcerange[:16] = self._orig_force * torque_scale

        mujoco.mj_resetData(self.model, self.data)
        sx, sy = self.terrain.start_xy
        z0, _ = sample_height_and_patch(self.terrain.hfield_m, sx, sy, self.terrain.start_yaw)
        self.data.qpos[0] = sx
        self.data.qpos[1] = sy
        self.data.qpos[2] = z0 + 0.165
        self.data.qpos[3] = math.cos(0.5 * self.terrain.start_yaw)
        self.data.qpos[4] = 0.0
        self.data.qpos[5] = 0.0
        self.data.qpos[6] = math.sin(0.5 * self.terrain.start_yaw)
        mujoco.mj_forward(self.model, self.data)

        # Let rover settle smoothly for 10 substeps
        self.data.ctrl[:] = 0.0
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        self.step_count = 0
        self.delayed_cmd = (0.0, 0.0)
        self.prev_cmd = (0.0, 0.0)
        self.prev_raw_action = np.zeros(2, dtype=np.float32)
        self.history[:] = 0.0
        self._last_vel_body = np.zeros(3, dtype=np.float64)
        self._last_acc_body = np.zeros(3, dtype=np.float64)

        gx, gy = self.terrain.goal_xy
        self.prev_dist = math.hypot(gx - float(self.data.qpos[0]), gy - float(self.data.qpos[1]))

        actor_obs, critic_obs, info = self._build_obs(update_history=True)
        # Fill history buffer with initial frame so t=0 has no artificial zeros jump
        self.history[:] = self.history[-1]
        actor_obs, critic_obs, info = self._build_obs(update_history=False)
        self._last_info = info
        return actor_obs, critic_obs, info

    def _build_obs(self, update_history: bool = True) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        assert self.terrain is not None
        x, y, z = float(self.data.qpos[0]), float(self.data.qpos[1]), float(self.data.qpos[2])
        roll, pitch, yaw, R = _quat_to_euler_and_rot(self.data.qpos[3:7])

        # World velocity -> body frame
        v_world = self.data.qvel[0:3].copy()
        v_body = R.T @ v_world
        # Body angular velocity directly from qvel[3:6] in MuJoCo freejoint!
        # Wait: in MuJoCo freejoint, qvel[3:6] is angular velocity in BODY frame!
        wx, wy, wz = float(self.data.qvel[3]), float(self.data.qvel[4]), float(self.data.qvel[5])

        # Smooth body linear acceleration (0.25 EMA filters single-substep contact impulse spikes)
        dt_ctrl = self.cfg.dt * self.cfg.substeps
        if self.step_count > 0:
            raw_acc = np.clip((v_body - self._last_vel_body) / dt_ctrl, -10.0, 10.0)
            acc_body = 0.25 * raw_acc + 0.75 * self._last_acc_body
        else:
            acc_body = np.zeros(3, dtype=np.float64)
        self._last_vel_body = v_body.copy()
        self._last_acc_body = acc_body.copy()

        # Wheel velocities -> linear track speed
        v_left = float(np.mean(self.data.qvel[self._left_wheel_qvel_idx])) * WHEEL_RADIUS_M
        v_right = float(np.mean(self.data.qvel[self._right_wheel_qvel_idx])) * WHEEL_RADIUS_M
        v_curr = 0.5 * (v_left + v_right)

        # Contact counts per track side
        lc = 0
        rc = 0
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            g1, g2 = con.geom1, con.geom2
            if g1 in self._left_geom_ids or g2 in self._left_geom_ids:
                lc += 1
            if g1 in self._right_geom_ids or g2 in self._right_geom_ids:
                rc += 1
        left_contact = min(1.0, lc / 5.0)
        right_contact = min(1.0, rc / 5.0)

        # Force-Angle stability margin using true body acceleration
        fa = compute_force_angle_margin(
            roll,
            pitch,
            float(acc_body[0]),
            float(acc_body[1]),
            float(acc_body[2]),
            cog_offset=self.cog_offset,
        )

        # Elevation patch (onboard stereo depth proxy)
        patch_noise = 0.022 if self.cfg.ood_extreme else (0.012 if self.cfg.randomize else 0.0)
        z_ground, patch = sample_height_and_patch(
            self.terrain.hfield_m, x, y, yaw, patch_noise_std=patch_noise, rng=self.rng
        )
        self._last_patch = patch

        # Sensor noise for onboard proprioception
        if self.cfg.randomize or self.cfg.ood_extreme:
            n_ang = 0.012 if not self.cfg.ood_extreme else 0.020
            n_rate = 0.02 if not self.cfg.ood_extreme else 0.035
            roll_obs = roll + float(self.rng.normal(0.0, n_ang))
            pitch_obs = pitch + float(self.rng.normal(0.0, n_ang))
            wx_obs = wx + float(self.rng.normal(0.0, n_rate))
            wy_obs = wy + float(self.rng.normal(0.0, n_rate))
            wz_obs = wz + float(self.rng.normal(0.0, n_rate))
        else:
            roll_obs, pitch_obs, wx_obs, wy_obs, wz_obs = roll, pitch, wx, wy, wz

        # Accelerometer specific force in body frame = acc_body - g_body
        gx = 9.81 * math.sin(pitch_obs) * math.cos(roll_obs)
        gy = -9.81 * math.sin(roll_obs)
        gz = -9.81 * math.cos(pitch_obs) * math.cos(roll_obs)
        spec_ax = float(acc_body[0] - gx) / 9.81
        spec_ay = float(acc_body[1] - gy) / 9.81
        spec_az = float(acc_body[2] - gz) / 9.81

        proprio = np.array(
            [
                roll_obs / 0.8,
                pitch_obs / 0.8,
                wx_obs / 3.0,
                wy_obs / 3.0,
                wz_obs / 3.0,
                spec_ax,
                spec_ay,
                spec_az,
                v_left / 3.0,
                v_right / 3.0,
                self.prev_cmd[0] / 2.6,
                self.prev_cmd[1] / 2.6,
            ],
            dtype=np.float32,
        )
        if update_history:
            self.history[:-1] = self.history[1:]
            self.history[-1] = proprio

        gx_w, gy_w = self.terrain.goal_xy
        dx_w, dy_w = gx_w - x, gy_w - y
        dist = math.hypot(dx_w, dy_w)
        c_y, s_y = math.cos(yaw), math.sin(yaw)
        dx_b = c_y * dx_w + s_y * dy_w
        dy_b = -s_y * dx_w + c_y * dy_w
        ang_err = math.atan2(dy_b, dx_b)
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

        actor_obs = np.concatenate([self.history.ravel(), goal_feat, patch.ravel()]).astype(np.float32)
        priv = np.array(
            [
                self.friction,
                self.mass_scale - 1.0,
                self.cog_offset[0] * 10.0,
                self.cog_offset[1] * 10.0,
                self.cog_offset[2] * 10.0,
                float(v_body[0]) / 3.0,
                float(v_body[1]) / 3.0,
                fa.theta_fa_lat_deg / 60.0,
                fa.theta_fa_lon_deg / 60.0,
                left_contact,
                right_contact,
            ],
            dtype=np.float32,
        )
        critic_obs = np.concatenate([actor_obs, priv]).astype(np.float32)

        info = {
            "x": x,
            "y": y,
            "z": z,
            "z_ground": z_ground,
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "wx": wx,
            "wy": wy,
            "wz": wz,
            "v_curr": v_curr,
            "v_world_speed": float(math.hypot(float(v_world[0]), float(v_world[1]))),
            "dist": dist,
            "ang_err": ang_err,
            "theta_fa_deg": fa.theta_fa_deg,
            "theta_fa_lat_deg": fa.theta_fa_lat_deg,
            "theta_fa_lon_deg": fa.theta_fa_lon_deg,
            "ltr": fa.ltr,
            "R_zz": float(R[2, 2]),
            "left_contact": left_contact,
            "right_contact": right_contact,
            "patch": patch,
            "roll_obs": roll_obs,
            "pitch_obs": pitch_obs,
            "wx_obs": wx_obs,
            "wy_obs": wy_obs,
            "wz_obs": wz_obs,
        }
        return actor_obs, critic_obs, info

    def step(self, raw_action: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, bool, Dict[str, Any]]:
        assert self.terrain is not None
        self.step_count += 1
        raw_act = np.asarray(raw_action, dtype=np.float32)
        v_des, w_des = action_to_cmd(raw_act)

        intervened = False
        if self.cfg.use_cbf:
            inf = self._last_info
            v_cmd, w_cmd, intervened = self.cbf.filter(
                v_des,
                w_des,
                inf["roll_obs"],
                inf["pitch_obs"],
                inf["wx_obs"],
                inf["wy_obs"],
                inf["wz_obs"],
                inf["v_curr"],
                inf["patch"],
            )
        else:
            v_cmd, w_cmd = v_des, w_des

        # Optional 1-step command delay
        exec_v, exec_w = (self.delayed_cmd if self.action_delay > 0 else (v_cmd, w_cmd))
        self.delayed_cmd = (v_cmd, w_cmd)

        v_l = exec_v - 0.5 * TRACK_SEPARATION_M * exec_w
        v_r = exec_v + 0.5 * TRACK_SEPARATION_M * exec_w
        self.data.ctrl[0:8] = v_l / WHEEL_RADIUS_M
        self.data.ctrl[8:16] = v_r / WHEEL_RADIUS_M
        self.data.ctrl[16] = 0.0
        self.data.ctrl[17] = 0.0

        for _ in range(self.cfg.substeps):
            mujoco.mj_step(self.model, self.data)

        self.prev_cmd = (v_cmd, w_cmd)
        actor_obs, critic_obs, info = self._build_obs(update_history=True)

        flipped = (
            abs(info["roll"]) > math.radians(48.0)
            or abs(info["pitch"]) > math.radians(52.0)
            or info["R_zz"] < 0.60
            or (info["z"] < info["z_ground"] + 0.04)
            or not np.all(np.isfinite(self.data.qpos))
        )
        out_of_bounds = abs(info["x"]) > (TERRAIN_HALF_SPAN_M - 0.8) or abs(info["y"]) > (TERRAIN_HALF_SPAN_M - 0.8)
        arrived = (
            (not flipped)
            and (info["dist"] < 0.85)
            and (abs(info["roll"]) < math.radians(38.0))
            and (abs(info["pitch"]) < math.radians(38.0))
        )
        timeout = self.step_count >= self.cfg.max_steps
        done = bool(flipped or arrived or out_of_bounds or timeout)

        # Safety cost in [0, 1]
        if flipped:
            cost = 1.0
        else:
            fa_pen = max(0.0, (16.0 - info["theta_fa_deg"]) / 16.0)
            tilt_deg = max(abs(math.degrees(info["roll"])), abs(math.degrees(info["pitch"])))
            tilt_pen = max(0.0, (tilt_deg - 28.0) / 18.0)
            liftoff_pen = (
                0.25
                if ((info["left_contact"] < 0.1 or info["right_contact"] < 0.1) and abs(math.degrees(info["roll"])) > 16.0)
                else 0.0
            )
            cost = float(min(1.0, fa_pen + 0.6 * tilt_pen + liftoff_pen))

        # Reward
        progress = self.prev_dist - info["dist"]
        self.prev_dist = info["dist"]
        act_diff = float(np.sum((raw_act - self.prev_raw_action) ** 2))
        self.prev_raw_action = raw_act.copy()

        cbf_pen = 0.0
        if self.cfg.use_cbf and intervened:
            a_safe = np.array(cmd_to_action(v_cmd, w_cmd), dtype=np.float32)
            cbf_pen = self.cfg.cbf_penalty * float(np.sum((a_safe - raw_act) ** 2))

        tilt_deg = max(abs(math.degrees(info["roll"])), abs(math.degrees(info["pitch"])))
        safe_factor = float(np.clip((info["theta_fa_deg"] - 8.0) / 14.0, 0.0, 1.0))
        fa_margin_pen = 0.30 * max(0.0, (18.0 - info["theta_fa_deg"]) / 18.0)
        tilt_speed_pen = 0.10 * max(0.0, (tilt_deg - 18.0) / 20.0) * max(0.0, info["v_world_speed"] - 0.75)

        reward = (
            2.0 * progress * (0.40 + 0.60 * safe_factor)
            - 0.012
            - 0.010 * act_diff
            - fa_margin_pen
            - tilt_speed_pen
            - cbf_pen
        )
        if arrived:
            reward += 45.0
        if flipped:
            reward -= 100.0
        elif out_of_bounds:
            reward -= 20.0

        info["cost"] = cost
        info["flipped"] = flipped
        info["arrived"] = arrived
        info["out_of_bounds"] = out_of_bounds
        info["timeout"] = timeout and not (flipped or arrived or out_of_bounds)
        info["intervened"] = intervened
        info["v_cmd"] = v_cmd
        info["w_cmd"] = w_cmd
        info["family"] = self.terrain.family
        info["difficulty"] = self.terrain.difficulty

        self._last_info = info
        return actor_obs, critic_obs, float(reward), done, info


def nominal_action_from_obs(actor_obs_raw: np.ndarray) -> np.ndarray:
    """Compute nominal geometric tracking action directly from raw actor_obs (1D or 2D)."""
    arr = np.asarray(actor_obs_raw, dtype=np.float32)
    dist = arr[..., 60] * 15.0
    ang = np.arctan2(arr[..., 62], arr[..., 61])
    v = np.minimum(2.00, np.maximum(0.5, 1.4 * dist)) * np.maximum(0.25, np.cos(0.6 * ang))
    w = np.clip(2.2 * ang, -2.4, 2.4)
    return np.stack([np.clip(v / 2.6, -1.0, 1.0), np.clip(w / 2.6, -1.0, 1.0)], axis=-1).astype(np.float32)


def mirror_actor_obs_np(obs: np.ndarray) -> np.ndarray:
    """Exact left-right reflection of raw or normalized 146-D actor observation (1D or 2D)."""
    m = np.array(obs, dtype=np.float32, copy=True)
    for f in range(HISTORY_LEN):
        o = f * PROPRIO_DIM
        m[..., o + 0] = -m[..., o + 0]
        m[..., o + 2] = -m[..., o + 2]
        m[..., o + 4] = -m[..., o + 4]
        m[..., o + 6] = -m[..., o + 6]
        m[..., o + 11] = -m[..., o + 11]
        vl = m[..., o + 8].copy()
        m[..., o + 8] = m[..., o + 9]
        m[..., o + 9] = vl
    m[..., 62] = -m[..., 62]
    m[..., 64] = -m[..., 64]
    patch = m[..., 65:].reshape(*m.shape[:-1], 9, 9)
    m[..., 65:] = patch[..., ::-1].reshape(*m.shape[:-1], 81)
    return m


def pure_pursuit_action(info: Dict[str, Any], speed: float = 2.0) -> np.ndarray:
    ang = float(info["ang_err"])
    dist = float(info["dist"])
    v = min(speed, max(0.5, 1.4 * dist)) * max(0.25, math.cos(0.6 * ang))
    w = float(np.clip(2.4 * ang, -2.5, 2.5))
    return np.array(cmd_to_action(v, w), dtype=np.float32)


def tilt_rule_action(info: Dict[str, Any]) -> np.ndarray:
    """Classical heuristic baseline: slow down on tilt + gentle downslope steering."""
    ang = float(info["ang_err"])
    roll = float(info["roll_obs"])
    pitch = float(info["pitch_obs"])
    tilt = math.hypot(roll, pitch)
    v_scale = max(0.30, 1.0 - 1.3 * max(0.0, tilt - 0.12))
    v = 1.9 * v_scale * max(0.25, math.cos(0.6 * ang))
    w = float(np.clip(2.2 * ang, -2.4, 2.4))
    if abs(roll) > math.radians(24.0):
        # Heuristic downslope steer blend
        w = (-1.8 if roll > 0 else 1.8) * 0.7 + 0.3 * w
        v = min(v, 1.1)
    return np.array(cmd_to_action(v, w), dtype=np.float32)


def _worker_loop(conn, cfg_dict: Dict[str, Any], worker_seed: int) -> None:
    cfg = EnvConfig(**cfg_dict)
    env = AntiRolloverRoverEnv(cfg, seed=worker_seed)
    diff_range = (0.25, 1.0)
    span_range = (16.5, 16.5)
    while True:
        cmd, payload = conn.recv()
        if cmd == "reset":
            fam, diff, ep_seed = payload
            if diff is None and cfg.randomize:
                diff = float(env.rng.uniform(diff_range[0], diff_range[1]))
            sp = float(env.rng.uniform(span_range[0], span_range[1]))
            ao, co, info = env.reset(family=fam, difficulty=diff, seed=ep_seed, goal_span=sp)
            conn.send((ao, co, {k: v for k, v in info.items() if k != "patch"}))
        elif cmd == "step":
            ao, co, rew, done, info = env.step(payload)
            if done:
                term_info = {k: v for k, v in info.items() if k != "patch"}
                next_diff = float(env.rng.uniform(diff_range[0], diff_range[1])) if cfg.randomize else None
                sp = float(env.rng.uniform(span_range[0], span_range[1]))
                ao_next, co_next, reset_info = env.reset(difficulty=next_diff, goal_span=sp)
                term_info["reset_info"] = {k: v for k, v in reset_info.items() if k != "patch"}
                conn.send((ao_next, co_next, rew, True, term_info))
            else:
                conn.send((ao, co, rew, False, {k: v for k, v in info.items() if k != "patch"}))
        elif cmd == "set_curriculum":
            d0, d1, s0, s1 = payload
            diff_range = (float(d0), float(d1))
            span_range = (float(s0), float(s1))
            conn.send(True)
        elif cmd == "close":
            conn.close()
            break


class SubprocVecEnv:
    """Fast multiprocessing MuJoCo rollout pool."""

    def __init__(self, num_envs: int, cfg: EnvConfig, base_seed: int = 1000):
        self.num_envs = num_envs
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        cfg_dict = {
            "dt": cfg.dt,
            "substeps": cfg.substeps,
            "max_steps": cfg.max_steps,
            "randomize": cfg.randomize,
            "ood_extreme": cfg.ood_extreme,
            "use_cbf": cfg.use_cbf,
            "cbf_penalty": cfg.cbf_penalty,
            "cbf_theta_min_deg": cfg.cbf_theta_min_deg,
        }
        for i in range(num_envs):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(target=_worker_loop, args=(child_conn, cfg_dict, base_seed + i * 131), daemon=True)
            p.start()
            child_conn.close()
            self.conns.append(parent_conn)
            self.procs.append(p)

    def reset(self, difficulty: float | None = None) -> Tuple[np.ndarray, np.ndarray]:
        for i, conn in enumerate(self.conns):
            conn.send(("reset", (None, difficulty, None)))
        aos, cos = [], []
        for conn in self.conns:
            ao, co, _ = conn.recv()
            aos.append(ao)
            cos.append(co)
        return np.stack(aos, axis=0), np.stack(cos, axis=0)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        for conn, act in zip(self.conns, actions):
            conn.send(("step", act))
        aos, cos, rews, dones, infos = [], [], [], [], []
        for conn in self.conns:
            ao, co, r, d, info = conn.recv()
            aos.append(ao)
            cos.append(co)
            rews.append(r)
            dones.append(d)
            infos.append(info)
        return (
            np.stack(aos, axis=0),
            np.stack(cos, axis=0),
            np.array(rews, dtype=np.float32),
            np.array(dones, dtype=np.bool_),
            infos,
        )

    def set_curriculum(self, d_min: float, d_max: float, s_min: float, s_max: float) -> None:
        for conn in self.conns:
            conn.send(("set_curriculum", (d_min, d_max, s_min, s_max)))
        for conn in self.conns:
            conn.recv()

    def close(self) -> None:
        for conn in self.conns:
            try:
                conn.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
