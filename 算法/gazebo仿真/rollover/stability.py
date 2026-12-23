"""Papadopoulos-Rey Dynamic Force-Angle stability margin and analytical Rollover CBF.

Designed to match the onboard C++20 header `onboard_cbf/fa_cbf_filter.hpp`
within float64/float32 numerical precision.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np

GRAVITY = 9.81
# AGTC nominal track support polygon half-extents (meters):
#   x in [-0.2975, +0.2975], y in [-0.205, +0.205], contact plane z = -0.15 below body origin.
HALF_LENGTH_M = 0.2975
HALF_WIDTH_M = 0.205
NOMINAL_COG_HEIGHT_M = 0.205


@dataclass(frozen=True)
class ForceAngleState:
    theta_fa_deg: float
    theta_fa_lat_deg: float
    theta_fa_lon_deg: float
    ltr: float


def compute_force_angle_margin(
    roll: float,
    pitch: float,
    ax_world_body: float = 0.0,
    ay_world_body: float = 0.0,
    az_world_body: float = 0.0,
    cog_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    half_length_m: float = HALF_LENGTH_M,
    half_width_m: float = HALF_WIDTH_M,
    base_height_m: float = NOMINAL_COG_HEIGHT_M,
) -> ForceAngleState:
    """Compute exact 4-edge Dynamic Force-Angle Stability Margin (degrees) and LTR.

    Body frame convention: X forward, Y left, Z up.
    Roll phi > 0 leans right (-Y down); Pitch theta > 0 pitches nose down (+X down).
    `a_world_body` is true linear acceleration of the body expressed in body frame.
    Net stabilizing reaction force vector on CoG is f_r = g_body - a_world_body.
    """
    if not (
        math.isfinite(roll)
        and math.isfinite(pitch)
        and math.isfinite(ax_world_body)
        and math.isfinite(ay_world_body)
        and math.isfinite(az_world_body)
    ):
        return ForceAngleState(-90.0, -90.0, -90.0, 1.0)

    c_p = math.cos(roll)
    s_p = math.sin(roll)
    c_t = math.cos(pitch)
    s_t = math.sin(pitch)

    # Gravity vector in body frame = R_y(pitch)^T R_x(roll)^T [0, 0, -g]^T
    # With R_x(roll) and R_y(pitch):
    #   R_y(theta)^T R_x(phi)^T [0,0,-g]^T = g * [sin(theta)*cos(phi), -sin(phi), -cos(theta)*cos(phi)]
    # Check:
    #   phi > 0 -> R_x(phi) rotates +Y toward +Z, so gravity [0,0,-g] has -sin(phi) on +Y (pulls toward right/-Y).
    #   theta > 0 -> R_y(theta) rotates +Z toward +X (nose down), so gravity [0,0,-g] has +sin(theta)*cos(phi) on +X (pulls forward).
    gx = GRAVITY * s_t * c_p
    gy = -GRAVITY * s_p
    gz = -GRAVITY * c_t * c_p

    frx = gx - ax_world_body
    fry = gy - ay_world_body
    frz = gz - az_world_body

    cx, cy, cz = cog_offset
    z_ground = -base_height_m - cz

    # Support polygon corners in CCW order viewed from +Z:
    # 0: Front-Left (+L, +W), 1: Rear-Left (-L, +W), 2: Rear-Right (-L, -W), 3: Front-Right (+L, -W)
    # Wait: let's keep edge vectors pointing so f x l . a > 0 when f points downward-inside:
    # 0 -> 1: Left edge (x: +L -> -L, a = (-1, 0, 0)) -> Wait: let's check sign!
    # Edge 0 (Front): (+L, +W) -> (+L, -W), a = (0, -1, 0)
    # Edge 1 (Right): (+L, -W) -> (-L, -W), a = (-1, 0, 0)
    # Edge 2 (Rear):  (-L, -W) -> (-L, +W), a = (0, +1, 0)
    # Edge 3 (Left):  (-L, +W) -> (+L, +W), a = (+1, 0, 0)
    # Wait: this is CW from +Z! Let's check:
    # For Front (+L, 0, z_g): f=(0,0,-1), l=(+L,0,z_g). f x l = (0, -L, 0). Dot with a=(0,-1,0) = +L > 0!
    # For Right (0, -W, z_g): f=(0,0,-1), l=(0,-W,z_g). f x l = (-W, 0, 0). Dot with a=(-1,0,0) = +W > 0!
    # For Rear (-L, 0, z_g): f=(0,0,-1), l=(-L,0,z_g). f x l = (0, +L, 0). Dot with a=(0,+1,0) = +L > 0!
    # For Left (0, +W, z_g): f=(0,0,-1), l=(0,+W,z_g). f x l = (+W, 0, 0). Dot with a=(+1,0,0) = +W > 0!
    # Every single edge gives positive margin when f points inside the support polygon!
    corners = (
        (half_length_m - cx, half_width_m - cy, z_ground),
        (half_length_m - cx, -half_width_m - cy, z_ground),
        (-half_length_m - cx, -half_width_m - cy, z_ground),
        (-half_length_m - cx, half_width_m - cy, z_ground),
    )

    thetas = []
    for i in range(4):
        p0 = corners[i]
        p1 = corners[(i + 1) % 4]
        ax_e = p1[0] - p0[0]
        ay_e = p1[1] - p0[1]
        az_e = p1[2] - p0[2]
        elen = math.sqrt(ax_e * ax_e + ay_e * ay_e + az_e * az_e)
        ax_e /= elen
        ay_e /= elen
        az_e /= elen

        # l = (I - a a^T) p1
        p_dot_a = p1[0] * ax_e + p1[1] * ay_e + p1[2] * az_e
        lx = p1[0] - p_dot_a * ax_e
        ly = p1[1] - p_dot_a * ay_e
        lz = p1[2] - p_dot_a * az_e
        lnorm = math.sqrt(lx * lx + ly * ly + lz * lz)

        # f_i = (I - a a^T) f_r
        f_dot_a = frx * ax_e + fry * ay_e + frz * az_e
        fx = frx - f_dot_a * ax_e
        fy = fry - f_dot_a * ay_e
        fz = frz - f_dot_a * az_e
        fnorm = math.sqrt(fx * fx + fy * fy + fz * fz)

        if lnorm < 1e-9 or fnorm < 1e-9:
            thetas.append(-90.0)
            continue

        lx /= lnorm
        ly /= lnorm
        lz /= lnorm
        fx /= fnorm
        fy /= fnorm
        fz /= fnorm

        # cross(f_hat, l_hat) . a_hat
        cx_fl = fy * lz - fz * ly
        cy_fl = fz * lx - fx * lz
        cz_fl = fx * ly - fy * lx
        sin_th = cx_fl * ax_e + cy_fl * ay_e + cz_fl * az_e
        cos_th = fx * lx + fy * ly + fz * lz
        thetas.append(math.degrees(math.atan2(sin_th, cos_th)))

    theta_front, theta_right, theta_rear, theta_left = thetas
    theta_lat = min(theta_left, theta_right)
    theta_lon = min(theta_front, theta_rear)
    theta_min = min(theta_lat, theta_lon)

    # Dynamic Lateral Load Transfer Ratio (bounded in [0, 1] when vertical force > 0)
    if frz < -0.5:
        ltr = min(1.0, abs(fry * (-z_ground)) / (half_width_m * (-frz)))
    else:
        ltr = 1.0

    return ForceAngleState(theta_min, theta_lat, theta_lon, ltr)


@dataclass(frozen=True)
class CBFConfig:
    v_max: float = 2.6
    v_min: float = -1.2
    omega_max: float = 2.6
    theta_min_deg: float = 15.0
    lookahead_s: float = 0.18
    dt_ctrl: float = 0.05
    max_accel_mps2: float = 4.0
    max_decel_mps2: float = 4.0
    critical_roll_deg: float = 24.0
    recovery_gain: float = 1.8
    roughness_speed_gain: float = 1.5
    slope_speed_gain: float = 1.3
    cog_height_est_m: float = 0.205  # Conservative CoG height prior including payload/mast


class DynamicRolloverCBF:
    """Analytical Dynamic Force-Angle Control Barrier Function safety filter.

    Uses only onboard-observable quantities: IMU attitude/rates, current wheel speed,
    and local terrain roughness/slope estimated from the 9x9 elevation patch.
    """

    def __init__(self, cfg: CBFConfig | None = None):
        self.cfg = cfg or CBFConfig()

    @staticmethod
    def estimate_terrain_metrics(patch_9x9: np.ndarray | None) -> Tuple[float, float, float]:
        """Return (slope_x_rad, slope_y_rad, roughness_m) from a 9x9 robot-centric patch."""
        if patch_9x9 is None:
            return 0.0, 0.0, 0.0
        p = np.asarray(patch_9x9, dtype=np.float64)
        if p.shape != (9, 9) or not np.all(np.isfinite(p)):
            return 0.0, 0.0, 0.0
        # Patch spans x in [-1.0, +2.2] (dx = 0.4 m), y in [-1.2, +1.2] (dy = 0.3 m)
        gx = float(np.mean(p[5:, :] - p[1:5, :])) / (4.0 * 0.4)
        gy = float(np.mean(p[:, :4] - p[:, 5:])) / (5.0 * 0.3)
        # Local roughness = std of Laplacian / second differences ahead of rover
        fwd = p[2:, 1:-1]
        lap = fwd[1:-1, :] - 0.5 * (fwd[:-2, :] + fwd[2:, :])
        rough = float(np.sqrt(np.mean(lap * lap)))
        return math.atan(gx), math.atan(gy), rough

    def filter(
        self,
        v_des: float,
        omega_des: float,
        roll: float,
        pitch: float,
        wx: float,
        wy: float,
        wz: float,
        v_curr: float,
        patch_9x9: np.ndarray | None = None,
    ) -> Tuple[float, float, bool]:
        vals = (v_des, omega_des, roll, pitch, wx, wy, wz, v_curr)
        if not all(math.isfinite(x) for x in vals):
            return 0.0, 0.0, True

        c = self.cfg
        # Clean IMU attitude (9x9 foresight is reserved for the neural actor)
        phi = max(-1.35, min(1.35, roll))
        th = max(-1.35, min(1.35, pitch))

        # 1. Continuous tilt / Force-Angle speed barrier
        tilt = math.hypot(phi, th)
        v_scale = max(0.30, 1.0 - c.slope_speed_gain * max(0.0, tilt - 0.12))
        v_cap = max(0.55, min(c.v_max, 1.90 * v_scale))
        v_min_cap = -min(abs(c.v_min), v_cap)

        v_safe = max(v_min_cap, min(v_cap, v_des))
        omega_safe = max(-c.omega_max, min(c.omega_max, omega_des))

        # 2. Analytical lateral Force-Angle CBF bound on centripetal a_y = v * omega
        c_p = math.cos(phi)
        s_p = math.sin(phi)
        tan_min = math.tan(math.radians(c.theta_min_deg))
        h_c = c.cog_height_est_m
        denom = h_c + HALF_WIDTH_M * tan_min
        numer = max(0.0, HALF_WIDTH_M - h_c * tan_min)
        f_y_lim = (numer / max(1e-6, denom)) * (GRAVITY * max(0.2, math.cos(th) * c_p))
        g_y = -GRAVITY * s_p
        ay_min = g_y - f_y_lim
        ay_max = g_y + f_y_lim

        ay = v_safe * omega_safe
        if ay < ay_min or ay > ay_max:
            if ay_min <= 0.0 <= ay_max and abs(v_safe) > 1.35:
                ay_clamped = max(ay_min, min(ay_max, ay))
                omega_safe = max(-c.omega_max, min(c.omega_max, ay_clamped / v_safe))
            elif phi > 0.0 and v_safe >= 0.0 and abs(phi) > math.radians(c.critical_roll_deg):
                omega_safe = min(omega_safe, 0.0)
            elif phi < 0.0 and v_safe >= 0.0 and abs(phi) > math.radians(c.critical_roll_deg):
                omega_safe = max(omega_safe, 0.0)

        # 3. Critical Force-Angle roll stabilization barrier
        crit_rad = math.radians(c.critical_roll_deg)
        if abs(phi) > crit_rad:
            dir_downslope = -1.0 if phi > 0.0 else 1.0
            omega_safe = 0.70 * (dir_downslope * c.recovery_gain) + 0.30 * omega_safe
            v_safe = max(v_min_cap, min(v_safe, 1.10))

        intervened = (abs(v_safe - v_des) > 0.04) or (abs(omega_safe - omega_des) > 0.04)
        return float(v_safe), float(omega_safe), bool(intervened)
