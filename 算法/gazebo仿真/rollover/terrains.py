"""Procedural complex off-road terrain families for anti-rollover training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np

TERRAIN_HALF_SPAN_M = 12.0
HFIELD_N = 129
HFIELD_MAX_Z = 10.0
HFIELD_BASE_Z = 0.25

TERRAIN_FAMILIES = (
    "cross_slope",
    "steep_crest",
    "asymmetric_moguls",
    "boulder_steps",
    "diagonal_ridge",
    "split_mu_slip",
)


@dataclass(frozen=True)
class TerrainSpec:
    family: str
    difficulty: float
    seed: int
    start_xy: Tuple[float, float]
    start_yaw: float
    goal_xy: Tuple[float, float]
    friction: float
    hfield_m: np.ndarray  # [129, 129] physical height in meters (row=y, col=x)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _multi_octave_noise(
    X: np.ndarray, Y: np.ndarray, rng: np.random.Generator, scale: float, amp: float
) -> np.ndarray:
    z = np.zeros_like(X)
    for k in range(4):
        freq = (2.0**k) / scale
        ang = rng.uniform(0.0, 2.0 * math.pi, size=3)
        ph = rng.uniform(0.0, 2.0 * math.pi, size=3)
        octave = np.zeros_like(X)
        for a, p in zip(ang, ph):
            octave += np.sin(2.0 * math.pi * freq * (X * math.cos(a) + Y * math.sin(a)) + p)
        z += (amp / (2.0**k * 3.0)) * octave
    return z


def generate_terrain(
    family: str,
    difficulty: float,
    seed: int,
    ood_extreme: bool = False,
    goal_span: float = 16.5,
) -> TerrainSpec:
    """Generate a 24x24 m (129x129) complex terrain heightfield with safe start/goal pads."""
    if family not in TERRAIN_FAMILIES:
        raise ValueError(f"Unknown terrain family: {family}")

    rng = np.random.default_rng(int(seed))
    coords = np.linspace(-TERRAIN_HALF_SPAN_M, TERRAIN_HALF_SPAN_M, HFIELD_N)
    X, Y = np.meshgrid(coords, coords)  # X along cols, Y along rows

    d = float(np.clip(difficulty, 0.0, 1.25 if ood_extreme else 1.0))

    # Start on west side, Goal at distance `goal_span` (default full 16.5 m traverse; shorter during early curriculum)
    sx = -8.5 + float(rng.uniform(-0.8, 0.8))
    sy = float(rng.uniform(-3.0, 3.0))
    span = float(np.clip(goal_span, 4.5, 17.5))
    gx = float(np.clip(sx + span + rng.uniform(-0.6, 0.8), -3.5, 9.5))
    gy = float(np.clip(sy + rng.uniform(-4.0, 4.0) * min(1.0, span / 14.0), -6.5, 6.5))
    start_yaw = math.atan2(gy - sy, gx - sx) + float(rng.uniform(-0.35, 0.35))

    Z = np.zeros_like(X)
    friction = float(rng.uniform(0.55, 1.05))

    if family == "cross_slope":
        # Lateral side-hill between 16 deg and 31 deg (34 deg in OOD)
        slope_deg = 16.0 + (15.0 if not ood_extreme else 18.0) * d
        sign = 1.0 if rng.random() < 0.5 else -1.0
        slope_tan = math.tan(math.radians(slope_deg)) * sign
        ramp = _smoothstep(-7.5, -2.5, X) * (1.0 - _smoothstep(6.5, 10.5, X))
        # Keep hillside centered over y in [-7, +7] so height stays well within 10 m
        y_eff = np.clip(Y, -7.0, 7.0)
        Z += slope_tan * y_eff * ramp
        Z += 0.16 * d * np.sin(0.8 * X) * np.exp(-0.08 * Y * Y) * ramp
        Z += _multi_octave_noise(X, Y, rng, scale=3.5, amp=0.16 * d)
        Z -= float(np.min(Z))

    elif family == "steep_crest":
        # Steep climb up to 31 deg (60% grade; 35 deg in OOD) followed by ridge crest & drop
        grade = 0.25 + (0.35 if not ood_extreme else 0.43) * d
        crest_x = float(rng.uniform(-1.0, 2.0))
        width = 2.5 - 0.6 * d
        ridge = np.exp(-((X - crest_x) / width) ** 2) * (grade * width * 1.08)
        Z += ridge
        Z += _multi_octave_noise(X, Y, rng, scale=3.5, amp=0.18 * d)
        Z += 0.18 * d * np.sin(0.50 * Y) * np.exp(-((X - crest_x) / 3.2) ** 2)
        Z -= float(np.min(Z))

    elif family == "asymmetric_moguls":
        # Staggered left/right potholes and mounds designed to excite roll resonance
        freq_x = 0.45 + 0.20 * d
        freq_y = 0.55 + 0.20 * d
        amp = 0.10 + (0.14 if not ood_extreme else 0.18) * d
        phase = float(rng.uniform(0, 2 * math.pi))
        Z += amp * np.sin(2.0 * math.pi * freq_x * X * 0.45 + phase) * np.cos(2.0 * math.pi * freq_y * Y * 0.45)
        Z += _multi_octave_noise(X, Y, rng, scale=3.2, amp=0.12 * d)
        Z -= float(np.min(Z))

    elif family == "boulder_steps":
        # Undulating base + scattered passable rocks / step ledges
        Z += _multi_octave_noise(X, Y, rng, scale=5.0, amp=0.35 * d)
        n_rocks = int(16 + 22 * d)
        for _ in range(n_rocks):
            rx = float(rng.uniform(-6.5, 7.5))
            ry = float(rng.uniform(-7.0, 7.0))
            if math.hypot(rx - sx, ry - sy) < 1.8 or math.hypot(rx - gx, ry - gy) < 1.5:
                continue
            rad_x = float(rng.uniform(0.38, 0.80))
            rad_y = float(rng.uniform(0.38, 0.80))
            h = float(rng.uniform(0.11, 0.18 + 0.08 * d))
            ang = float(rng.uniform(0, math.pi))
            dx = X - rx
            dy = Y - ry
            u = dx * math.cos(ang) + dy * math.sin(ang)
            v = -dx * math.sin(ang) + dy * math.cos(ang)
            r2 = (u / rad_x) ** 2 + (v / rad_y) ** 2
            Z += h * np.clip(1.0 - r2, 0.0, 1.0) ** 0.75
        Z -= float(np.min(Z))

    elif family == "diagonal_ridge":
        # Compound roll + pitch ridges crossed diagonally (~26-32 deg peak slope)
        ang = math.radians(float(rng.choice([-1, 1])) * rng.uniform(28.0, 52.0))
        U = X * math.cos(ang) + Y * math.sin(ang)
        V = -X * math.sin(ang) + Y * math.cos(ang)
        amp = 0.45 + (0.75 if not ood_extreme else 0.95) * d
        Z += amp * (0.5 + 0.5 * np.cos(0.45 * U)) * np.exp(-0.012 * V * V)
        Z += 0.18 * d * np.sin(0.90 * V)
        Z += _multi_octave_noise(X, Y, rng, scale=3.6, amp=0.15 * d)
        Z -= float(np.min(Z))

    elif family == "split_mu_slip":
        # Steep undulating slope with low / split friction
        friction = float(rng.uniform(0.32, 0.52) if not ood_extreme else rng.uniform(0.22, 0.32))
        slope_deg = 10.0 + (11.0 if not ood_extreme else 14.0) * d
        sign = 1.0 if rng.random() < 0.5 else -1.0
        y_eff = np.clip(Y, -7.0, 7.0)
        Z += math.tan(math.radians(slope_deg)) * sign * y_eff * _smoothstep(-7.5, -2.5, X)
        Z += 0.28 * d * np.sin(0.55 * X) * np.cos(0.45 * Y)
        Z += _multi_octave_noise(X, Y, rng, scale=3.5, amp=0.18 * d)
        Z -= float(np.min(Z))

    # Flatten a smooth 1.4 m radius landing pad around start_xy so spawn is clean
    dist_start = np.hypot(X - sx, Y - sy)
    pad_w = _smoothstep(1.1, 2.5, dist_start)
    z_start = float(Z[np.argmin(np.abs(coords - sy)), np.argmin(np.abs(coords - sx))])
    Z = z_start * (1.0 - pad_w) + Z * pad_w
    Z = np.clip(Z - float(np.min(Z)), 0.0, HFIELD_MAX_Z - 0.05)

    return TerrainSpec(
        family=family,
        difficulty=d,
        seed=seed,
        start_xy=(sx, sy),
        start_yaw=start_yaw,
        goal_xy=(gx, gy),
        friction=friction,
        hfield_m=Z.astype(np.float64),
    )


def sample_height_and_patch(
    hfield_m: np.ndarray,
    x: float,
    y: float,
    yaw: float,
    patch_noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> Tuple[float, np.ndarray]:
    """Bilinearly sample terrain height at (x, y) and a robot-centric 9x9 elevation patch.

    Patch grid:
      local x in [-1.0, +2.2] m (9 rows, step 0.4 m)
      local y in [-1.2, +1.2] m (9 cols, step 0.3 m)
    Returned heights are relative to terrain height directly under (x, y).
    """
    step = (2.0 * TERRAIN_HALF_SPAN_M) / (HFIELD_N - 1)

    def _interp(wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        fx = np.clip((wx + TERRAIN_HALF_SPAN_M) / step, 0.0, HFIELD_N - 1.0001)
        fy = np.clip((wy + TERRAIN_HALF_SPAN_M) / step, 0.0, HFIELD_N - 1.0001)
        ix = fx.astype(np.int32)
        iy = fy.astype(np.int32)
        tx = fx - ix
        ty = fy - iy
        z00 = hfield_m[iy, ix]
        z10 = hfield_m[iy, ix + 1]
        z01 = hfield_m[iy + 1, ix]
        z11 = hfield_m[iy + 1, ix + 1]
        return (1 - ty) * ((1 - tx) * z00 + tx * z10) + ty * ((1 - tx) * z01 + tx * z11)

    z0 = float(_interp(np.array([x]), np.array([y]))[0])

    lx = np.linspace(-1.0, 2.2, 9)
    ly = np.linspace(1.2, -1.2, 9)  # col 0 = left (+Y), col 8 = right (-Y)
    LX, LY = np.meshgrid(lx, ly, indexing="ij")
    c_y = math.cos(yaw)
    s_y = math.sin(yaw)
    wx = x + c_y * LX - s_y * LY
    wy = y + s_y * LX + c_y * LY
    patch = _interp(wx, wy) - z0
    if patch_noise_std > 0.0 and rng is not None:
        patch = patch + rng.normal(0.0, patch_noise_std, size=patch.shape)
    return z0, patch.astype(np.float32)
