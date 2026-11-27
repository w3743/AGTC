"""Offline planar AGTC experiment. Distances are in metres and speeds in m/s."""

from dataclasses import dataclass
from typing import NamedTuple

import torch


DT = .20
MASS_KG = 30.
HALF_WIDTH = .235
HALF_LENGTH = .40
TRACK_GAUGE = .410
ENTRY = 4.50
ROW_HALF = .40
RANGE = 5.
SPEED = .91
CHARGE_DONE = .995
OBS_DIM = 50
OBS_GROUPS = {"camera": 24, "lidar": 16, "proprio": 10}
RAYS_DEG = (-100, -78, -56, -36, -17, -5, 5, 17, 36, 56, 78, 100, -155, -123, 123, 155)
CAMERA_DEG = (-50, -30, -10, 10, 30, 50)


@dataclass
class Scene:
    initial: torch.Tensor
    row: torch.Tensor
    exit: torch.Tensor
    duration: torch.Tensor
    low: torch.Tensor
    soc: torch.Tensor
    cues: torch.Tensor
    pads: torch.Tensor
    goals: torch.Tensor
    obstacle: torch.Tensor
    traction: torch.Tensor
    fault: torch.Tensor
    fault_fraction: torch.Tensor
    camera_objects: torch.Tensor
    lidar: torch.Tensor
    camera: torch.Tensor
    drag: float
    rule: bool
    split: str


class State(NamedTuple):
    x: torch.Tensor
    y: torch.Tensor
    heading: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    omega: torch.Tensor
    dx: torch.Tensor
    dy: torch.Tensor
    soc: torch.Tensor
    charge: torch.Tensor
    charged: torch.Tensor
    shade: torch.Tensor
    hit: torch.Tensor
    entered: torch.Tensor
    exited: torch.Tensor
    first_stop: torch.Tensor
    min_gap: torch.Tensor


def sample(batch, seed, device="cpu", split="train", duration=None, intervention=None, shift=None):
    if split not in ("train", "seen", "unseen"):
        raise ValueError(split)
    if intervention not in (None, "swap_cues_only", "swap_decoy_charger", "relocate_decoy_charger"):
        raise ValueError(intervention)
    g = torch.Generator().manual_seed(seed)
    u = torch.rand((26, batch), generator=g).to(device)
    row = .36 * (u[0] - .5)
    initial = torch.stack((.12 * (u[1] - .5), .30 * (u[2] - .5), .10 * (u[3] - .5)), -1)
    duration = (80 + (81 * u[4]).long()) if duration is None else torch.full_like(u[4], duration).long()
    # Distance is chosen so the timed blackout finishes before the nominal exit.
    exit_x = ENTRY + .225 * duration + 1.8 + .24 * (u[5] - .5)
    low = u[6] < .50
    soc = torch.where(low, .21 + .03 * u[7], .80 + .13 * u[7])
    cues = torch.stack((u[8] < .5, u[9] < .5), -1).long()
    if intervention == "swap_cues_only":
        cues = 1 - cues
    bank = torch.where(u[10] < .5, -1., 1.)
    pad_x = 2.04 + .18 * (u[11] - .5)
    pad_y = row + bank * (.50 + .07 * (u[12] - .5))
    other_y = 2 * row - pad_y
    pads = torch.stack((torch.stack((pad_x, pad_y), -1),
                        torch.stack((pad_x + .12, other_y), -1)), 1)
    if intervention == "swap_decoy_charger":
        pads = pads.flip(1)
    elif intervention == "relocate_decoy_charger":
        pads = torch.stack((pads[:, 0], pads[:, 1] + u.new_tensor((.44, 0.))), 1)
    offset_x = u.new_tensor((1.68, 3.02, 1.68, 3.02))
    offset_y = u.new_tensor((-.72, -.72, .72, .72))
    goals = torch.stack((exit_x[:, None] + offset_x, row[:, None] + offset_y), -1)

    parity = torch.where(u[13] < .5, -1., 1.)
    order = u.new_tensor((1., -1., 1.)) if split != "unseen" else u.new_tensor((-1., 1., 1.))
    places = u.new_tensor((.19, .46, .74)) if split != "unseen" else u.new_tensor((.28, .57, .83))
    obstacle_x = ENTRY + (exit_x - ENTRY)[:, None] * (places + .05 * (u[14:17].T - .5))
    obstacle_y = row[:, None] + parity[:, None] * order * (.397 + .012 * u[17:20].T)
    obstacle = torch.stack((obstacle_x, obstacle_y, torch.full_like(obstacle_x, .075)), -1)
    signs = torch.stack((.80 + .08 * (u[22:24].T - .5),
                         u.new_tensor((-.43, .43)) + .05 * (u[24:26].T - .5)), -1)
    colors = u.new_tensor(((.94, .14, .15), (.12, .20, .94), (.14, .88, .27),
                           (.96, .79, .12), (.16, .88, .91), (.56, .34, .20)))
    sign_colors = torch.stack((colors[cues[:, 0]], colors[2 + cues[:, 1]]), 1)
    pad_colors = colors[4:].expand(batch, -1, -1)
    camera_objects = torch.cat((torch.cat((signs, sign_colors), -1),
                                torch.cat((pads, pad_colors), -1)), 1)
    rule = shift == "rule"
    if rule:
        # A new work order is physically identifiable by its purple pad surround.
        # Camera absence alone gives no information about which order is active.
        camera_objects = camera_objects.clone()
        camera_objects[:, 2, 2:] = u.new_tensor((.47, .18, .93))
    return Scene(initial, row, exit_x, duration, low, soc, cues, pads, goals, obstacle,
                 .91 + .09 * u[20], (u[21] < .60) | (shift == "fault"), .36 + .20 * u[23],
                 camera_objects, torch.deg2rad(u.new_tensor(RAYS_DEG)),
                 torch.deg2rad(u.new_tensor(CAMERA_DEG)), .45 if shift == "fault" else .67,
                 rule, split)


def reset(s):
    x, y, heading = s.initial.unbind(-1)
    z = torch.zeros_like(x)
    no = z.bool()
    missing = z.long() - 1
    return State(x, y, heading, z, z, z, z, z, s.soc, no, no, missing, no, no, no,
                 missing, z + 1)


def camera_blackout(q, s, t):
    return (q.shade >= 0) & (t - q.shade < s.duration)


def _den(x):
    return torch.where(x.abs() < 1e-5, torch.where(x < 0, -1e-5, 1e-5), x)


def lidar_ranges(q, s):
    a = q.heading[:, None] + s.lidar
    cx, cy = a.cos(), a.sin()
    x, y = q.x[:, None], q.y[:, None]
    lo, hi = s.row[:, None] - ROW_HALF, s.row[:, None] + ROW_HALF
    ts = torch.stack(((lo - y) / _den(cy), (hi - y) / _den(cy)), -1)
    wall_x = x[..., None] + ts * cx[..., None]
    walls = torch.where((ts > 0) & (wall_x >= ENTRY) & (wall_x <= s.exit[:, None, None]),
                        ts, RANGE).amin(-1)
    entry_t = (ENTRY - x) / _den(cx)
    entry_y = y + entry_t * cy - s.row[:, None]
    bulk = torch.where((entry_t > 0) & (entry_y.abs() >= ROW_HALF) &
                       (entry_y.abs() <= 1.40), entry_t, RANGE)
    delta = s.obstacle[:, None, :, :2] - torch.stack((q.x, q.y), -1)[:, None, None, :]
    dot = delta[..., 0] * cx[..., None] + delta[..., 1] * cy[..., None]
    perpendicular = delta[..., 0] * cy[..., None] - delta[..., 1] * cx[..., None]
    radius = s.obstacle[:, None, :, 2]
    disc = radius.square() - perpendicular.square()
    circ = dot - disc.clamp_min(1e-8).sqrt()
    plants = torch.where((disc >= 0) & (circ > 0), circ, RANGE).amin(-1)
    return torch.minimum(torch.minimum(walls, bulk), plants).clamp(max=RANGE)


def observe(q, s, t):
    xy = torch.stack((q.x, q.y), -1)
    delta = s.camera_objects[:, :, :2] - xy[:, None, :]
    distance = (delta.square().sum(-1) + 1e-8).sqrt()
    c, w = q.heading.cos(), q.heading.sin()
    forward = c[:, None] * delta[..., 0] + w[:, None] * delta[..., 1]
    lateral = c[:, None] * delta[..., 1] - w[:, None] * delta[..., 0]
    angle = torch.atan2(lateral, forward + 1e-8)
    visible = (forward > .05) & (distance < 2.65)
    # Six angular RGBD samples, nearest panel in each sector. Background has depth 0.
    in_sector = (angle[:, None] - s.camera[None, :, None]).abs() <= torch.pi / 18
    z = torch.where(in_sector & visible[:, None], distance[:, None], 10.)
    depth, index = z.min(-1)
    rgb = s.camera_objects[:, :, 2:].gather(1, index[..., None].expand(-1, -1, 3))
    rgbd = torch.cat((rgb, depth[..., None] / RANGE), -1)
    rgbd = rgbd * ((depth < 10.) & ~camera_blackout(q, s, t)[:, None])[..., None]
    v = .5 * (q.left + q.right)
    body = torch.stack((q.left, q.right, v, q.omega, c, w, q.soc, q.charge.to(c),
                        q.dx, q.dy), -1)
    return torch.cat((rgbd.flatten(1), lidar_ranges(q, s) / RANGE, body), -1)


def clearance(x, y, heading, s):
    c, sn = heading.cos().abs(), heading.sin().abs()
    rx, ry = HALF_LENGTH * c + HALF_WIDTH * sn, HALF_LENGTH * sn + HALF_WIDTH * c
    overlaps = (x + rx >= ENTRY) & (x - rx <= s.exit)
    wall = torch.where(overlaps, ROW_HALF - (y - s.row).abs() - ry, 1.)
    relative = s.obstacle[..., :2] - torch.stack((x, y), -1)[:, None, :]
    c, sn = heading.cos()[:, None], heading.sin()[:, None]
    along = ((relative[..., 0] * c + relative[..., 1] * sn).abs() - HALF_LENGTH).relu()
    across = ((relative[..., 1] * c - relative[..., 0] * sn).abs() - HALF_WIDTH).relu()
    plant = ((along.square() + across.square() + 1e-8).sqrt() - s.obstacle[..., 2]).amin(-1)
    return torch.minimum(wall, plant)


def tracks(v, omega):
    return torch.stack((v - .5 * TRACK_GAUGE * omega, v + .5 * TRACK_GAUGE * omega), -1)


def target_class(s):
    return (s.cues[:, 0] ^ s.rule) * 2 + s.cues[:, 1]


def brake_to_waypoint(x, y, heading, tx, ty, max_speed, stop):
    dx, dy = tx - x, ty - y
    distance = (dx.square() + dy.square() + 1e-8).sqrt()
    yaw = torch.atan2(dy, dx + 1e-8) - heading
    yaw = torch.atan2(yaw.sin(), yaw.cos())
    omega = (2.8 * yaw).clamp(-2.15, 2.15)
    v = torch.minimum((1.55 * distance).clamp_max(1.7), max_speed) * yaw.cos().clamp(0, 1)
    return torch.where(stop, 0., v), torch.where(stop, 0., omega), distance


def teacher(q, s):
    goal = s.goals.gather(1, target_class(s)[:, None, None].expand(-1, 1, 2)).squeeze(1)
    dock = s.low & ~q.charged
    post = q.x > s.exit + .48
    tx = torch.where(dock, s.pads[:, 0, 0], torch.where(post, goal[:, 0], q.x + .90))
    ty = torch.where(dock, s.pads[:, 0, 1], torch.where(post, goal[:, 1], s.row))
    fault = s.fault & (q.x > ENTRY + (s.exit - ENTRY) * s.fault_fraction)
    floor = torch.where(dock | post, .83, torch.where(fault & (s.drag < .50), .63, SPEED))
    distance = ((tx - q.x).square() + (ty - q.y).square() + 1e-8).sqrt()
    stop = ((dock | post) & (distance < .095)) | q.hit | (q.first_stop >= 0)
    v, omega, _ = brake_to_waypoint(q.x, q.y, q.heading, tx, ty, floor, stop)
    rates = torch.stack((s.traction * torch.where(fault, s.drag, 1.), s.traction), -1)
    return (tracks(v, omega) / rates).clamp(-1.65, 1.65)


def advance(q, action, s, t):
    active = ~q.hit & (q.first_stop < 0)
    action = torch.where(active[:, None], action.clamp(-1.65, 1.65), 0.)
    left, right = (torch.stack((q.left, q.right), -1) +
                   (.84 * (action - torch.stack((q.left, q.right), -1))).clamp(-.44, .44)).unbind(-1)
    # 66 N nominal acceleration cap at 30 kg. Encoders report track speed;
    # the impaired side loses ground traction rather than its encoder signal.
    fault = s.fault & (q.x > ENTRY + (s.exit - ENTRY) * s.fault_fraction)
    left_ground = left * torch.where(fault, s.drag, 1.) * s.traction
    right_ground = right * s.traction
    v = .5 * (left_ground + right_ground)
    omega = (right_ground - left_ground) / TRACK_GAUGE
    yaw = q.heading + .5 * DT * omega
    dx, dy = DT * v * yaw.cos(), DT * v * yaw.sin()
    x, y, heading = q.x + dx, q.y + dy, q.heading + DT * omega
    # Sample the midpoint as well as the endpoint to account for the 5 Hz sweep.
    gap = torch.minimum(clearance(x, y, heading, s), clearance(
        q.x + dx * .5, q.y + dy * .5, q.heading + omega * (DT * .5), s))
    hit = q.hit | (gap <= 0)
    dock_dist = (x - s.pads[:, 0, 0]).square() + (y - s.pads[:, 0, 1]).square()
    charge = (dock_dist < .255 ** 2) & (v.abs() < .12) & ~hit
    # Accelerated SoC changes fit a closed-loop episode. No electrical model.
    soc = (q.soc + charge * .055 - .00016 * v.abs()).clamp(0, 1)
    charged = q.charged | (soc >= CHARGE_DONE)
    shade = torch.where((q.shade < 0) & (x >= ENTRY + .40), t + 1, q.shade)
    entered = q.entered | (x + HALF_LENGTH >= ENTRY)
    exited = q.exited | ((x - HALF_LENGTH > s.exit) & ~hit)
    d = (torch.stack((x, y), -1)[:, None, :] - s.goals).square().sum(-1)
    closest = d.argmin(-1)
    stop = exited & (d.amin(-1) < .29 ** 2) & (v.abs() < .13) & ~hit
    first = torch.where((q.first_stop < 0) & stop, closest, q.first_stop)
    # Odometry is a measured body-frame increment; yaw uses a scene-relative IMU.
    return State(x, y, heading, left, right, omega, DT * (left + right) * .5,
                 torch.zeros_like(dy), soc, charge, charged, shade, hit, entered, exited,
                 first, torch.minimum(q.min_gap, gap))


def outcomes(q, s):
    correct = q.first_stop == target_class(s)
    return {"safe_arrival": correct & ~q.hit & (~s.low | q.charged),
            "row_clear": q.exited & ~q.hit, "low_charge": s.low & q.charged,
            "correct_exit": correct, "stopped": q.first_stop >= 0,
            "low": s.low, "collision": q.hit}
