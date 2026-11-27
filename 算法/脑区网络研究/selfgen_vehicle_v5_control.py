"""Common raw-sensor differential-drive servo and geometric action decoder."""

from functools import lru_cache
from typing import NamedTuple

import torch

import selfgen_vehicle_v5_env as env


class Servo(NamedTuple):
    x: torch.Tensor
    y: torch.Tensor
    dock_x: torch.Tensor
    dock_y: torch.Tensor
    dock_range: torch.Tensor
    center: torch.Tensor
    row: torch.Tensor
    exit_mark: torch.Tensor
    low: torch.Tensor
    full: torch.Tensor
    left_gain: torch.Tensor
    goal: torch.Tensor
    goal_ready: torch.Tensor


@lru_cache
@torch.inference_mode(False)
def constants(device, dtype):
    def make(values):
        return torch.tensor(values, device=device, dtype=dtype)
    return (make(env.RAYS_DEG), torch.deg2rad(make(env.CAMERA_DEG)),
            torch.tensor((1, 10, 0, 11), device=device),
            make((1.55, 2.89, 1.55, 2.89)), make((-.72, -.72, .72, .72)))


def reset(obs):
    z = obs[:, 0] * 0
    no = z.bool()
    return Servo(z, z, z + 2., z, z + 10., z, no, z - 1., obs[:, 46] < .5,
                 no, z + .95, z[:, None].expand(-1, 4), no)


def update(obs, previous):
    left, right, _, yaw_rate, co, sn, soc, charging, dx, dy = obs[:, 40:].unbind(-1)
    heading = torch.atan2(sn, co)
    yaw_mid = heading - env.DT * .5 * yaw_rate
    gain_observation = ((.955 * right - env.TRACK_GAUGE * yaw_rate) /
                        left.clamp_min(.24)).clamp(.39, 1.08)
    gain = torch.where(left > .45, torch.lerp(previous.left_gain, gain_observation, .74),
                       previous.left_gain)
    # The healthy-side encoder and gyro estimate slip-corrected forward motion.
    delta = dx * .955 + env.DT * .5 * (gain - .955) * left
    x = previous.x + delta * yaw_mid.cos() - dy * yaw_mid.sin()
    y = previous.y + delta * yaw_mid.sin() + dy * yaw_mid.cos()
    ray_deg, camera_angles, side_indices, _, _ = constants(obs.device, obs.dtype)
    angles = torch.deg2rad(ray_deg) + heading[:, None]
    distance = obs[:, 24:40] * env.RANGE
    px, py = distance * angles.cos(), distance * angles.sin()
    # Bulkhead hits agree in the longitudinal coordinate. Exclude them from
    # the parallel-wall fit. After entering, use the closest expected side.
    front = (ray_deg.abs() <= 56) & (px > .12) & (distance < 4.98)
    same = ((px[:, :, None] - px[:, None, :]).abs() < .035) & front[:, None, :]
    bulk = (same.sum(-1) >= 2) & front & ~previous.row[:, None]
    rays = (distance < 4.98) & ~bulk & (py.abs() >= .075)
    center_guess = y[:, None] + py - py.sign() * env.ROW_HALF
    near = (ray_deg.abs() >= 36) & (ray_deg.abs() <= 100) & (distance < .87)
    cross = (ray_deg.abs() >= 78) & (ray_deg.abs() <= 100) & (distance < .80)
    corridor = ((cross & (py > 0)).any(-1) & (cross & (py < 0)).any(-1)) | previous.row
    in_front = (ray_deg.abs() <= 56) & (px > .22) & (distance < 4.8)
    approach = rays & in_front & ((center_guess - y[:, None]).abs() < .85)
    candidates = torch.where(corridor[:, None], rays & near, approach)
    delta_center = (center_guess - previous.center[:, None]).abs()
    cost = delta_center + (distance * torch.where(corridor[:, None], .06, .02))
    best = cost.masked_fill(~candidates, 100.).argmin(-1)
    measured_center = center_guess.gather(1, best[:, None]).squeeze(-1)
    center = torch.where(candidates.any(-1),
                         torch.lerp(previous.center, measured_center, .62), previous.center)
    missing_sides = ~((distance.index_select(1, side_indices) < .90).any(-1))
    exit_mark = torch.where(corridor & missing_sides & (previous.exit_mark < 0),
                            x, previous.exit_mark)

    panels = obs[:, :24].unflatten(-1, (6, 4))
    red, green, blue, range_unit = panels.unbind(-1)
    cyan = (red < .24) & (green > .82) & (blue > .83)
    purple = (red > .40) & (red < .52) & (blue > .87)
    found = cyan | purple
    r = (range_unit * env.RANGE).masked_fill(~found, 10.)
    dock_range, index = r.min(-1)
    angle = camera_angles[index] + heading
    measured_x, measured_y = x + dock_range * angle.cos(), y + dock_range * angle.sin()
    # Freeze the near estimate when the pad leaves the forward field of view.
    new_dock = (dock_range < previous.dock_range) & (dock_range > .18)
    return Servo(x, y, torch.where(new_dock, measured_x, previous.dock_x),
                 torch.where(new_dock, measured_y, previous.dock_y),
                 torch.minimum(previous.dock_range, dock_range), center, corridor, exit_mark,
                 previous.low, previous.full | (soc >= env.CHARGE_DONE), gain,
                 previous.goal, previous.goal_ready), heading, charging > .5


def action(obs, previous, logits, residual):
    p, heading, charging = update(obs, previous)
    dock = p.low & ~p.full
    post = (p.exit_mark >= 0) & (p.x - p.exit_mark > .56)
    choice = logits.softmax(-1)
    hard = torch.zeros_like(choice).scatter(1, logits.argmax(-1, keepdim=True), 1.)
    choice = hard + (choice - choice.detach())
    goal = torch.where(p.goal_ready[:, None], p.goal, choice)
    p = p._replace(goal=goal, goal_ready=p.goal_ready | post)
    # Fixed, symmetric parking layout relative to the observed row exit.
    # This decoder never observes which bay is requested.
    *_, offsets_x, offsets_y = constants(obs.device, obs.dtype)
    gx = p.exit_mark + goal @ offsets_x
    gy = p.center + goal @ offsets_y
    tx = torch.where(dock, p.dock_x, torch.where(post, gx, p.x + .87))
    ty = torch.where(dock, p.dock_y, torch.where(post, gy, p.center))
    pad_distance = ((tx - p.x).square() + (ty - p.y).square() + 1e-8).sqrt()
    stop = (dock & charging) | ((dock | post) & (pad_distance < .082))
    limit = torch.where(dock | post, .79, torch.where(p.left_gain < .52, .63, .91))
    v, omega, _ = env.brake_to_waypoint(p.x, p.y, heading, tx, ty, limit, stop)
    # A bounded learned residual provides local speed and differential action.
    motor = env.tracks(v + .035 * residual[:, 0] * ~stop,
                       omega + .085 * residual[:, 1] * ~stop)
    traction = torch.stack((p.left_gain, torch.full_like(p.left_gain, .955)), -1)
    return (motor / traction).clamp(-1.65, 1.65), p
