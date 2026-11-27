"""Offline, vectorized tracked-vehicle task simulator for the SelfGen study.

Geometry is measured in metres and time in seconds. Charge is intentionally accelerated
to fit the research episode. This model does not represent the electrical charging circuit.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


OBS_GROUPS = {"camera": 24, "lidar": 8, "proprio": 10}
OBS_DIM = sum(OBS_GROUPS.values())
ACTION_DIM = 2
MASS_KG = 30.0
DT = 0.15
TRACK_GAUGE_M = 0.45
HALF_WIDTH_M = 0.235
HALF_LENGTH_M = 0.32
MAX_SPEED = 15.0 / 3.6
NOMINAL_TRACTION_FORCE_N = 66.0
MAX_ACCEL = NOMINAL_TRACTION_FORCE_N / MASS_KG
CHARGE_DONE = 0.79


@dataclass
class Scenario:
    steps: int
    initial_x: Tensor
    initial_y: Tensor
    initial_heading: Tensor
    row_y: Tensor
    half_row_width: Tensor
    mu: Tensor
    row_grip: Tensor
    initial_soc: Tensor
    low_battery: Tensor
    has_fault: Tensor
    fault_step: Tensor
    rule_step: Tensor
    fault_strength: float | Tensor
    rule_switch: bool
    blackout_start: Tensor
    blackout_end: Tensor
    cue_swap: Tensor
    query: Tensor
    charger: Tensor
    decoy: Tensor
    targets: Tensor
    signs: Tensor
    obstacles: Tensor
    layout: Tensor
    camera_colors: Tensor
    camera_centers: Tensor
    lidar_angles: Tensor
    wall_sides: Tensor
    swap_cues_only: bool = False
    swap_decoy_charger: bool = False


@dataclass
class State:
    x: Tensor
    y: Tensor
    heading: Tensor
    left: Tensor
    right: Tensor
    v: Tensor
    omega: Tensor
    acceleration: Tensor
    soc: Tensor
    contact: Tensor
    dock: Tensor
    charged: Tensor
    depart: Tensor
    depart_step: Tensor
    charge_step: Tensor
    visited: Tensor
    success: Tensor
    arrival_step: Tensor
    collisions: Tensor


def sample_scenario(
    batch: int,
    steps: int,
    split: str = "train",
    device: str | torch.device = "cpu",
    seed: int = 0,
    *,
    fault_strength: float | Tensor = 0.67,
    rule_switch: bool = False,
    swap_cues_only: bool = False,
    swap_decoy_charger: bool = False,
) -> Scenario:
    if batch <= 0 or steps < 130:
        raise ValueError("Expected a positive batch and at least 130 steps")
    if split not in {"train", "seen", "unseen"}:
        raise ValueError(f"Unknown split: {split}")

    generator = torch.Generator(device=device).manual_seed(seed)
    rand = torch.rand((23, batch), generator=generator, device=device)
    row_y = 0.36 * (rand[0] - 0.5)
    cue_swap = rand[1] < 0.5
    query = rand[2] < 0.5
    low = rand[3] < 0.49
    mu = 0.45 + 0.55 * rand[4]
    start = 19 + (14 * rand[5]).long()
    duration = 60 + (51 * rand[6]).long()
    charger_side = torch.where(rand[7] < 0.5, -1.0, 1.0)
    target_span = 0.74 + rand[8] * 0.23
    target_x = 11.5 + 1.2 * rand[9]
    has_fault = rand[10] < 0.55
    variant = rand[11] >= 0.5

    # Orthogonally randomize cue/charger assignments. Train excludes the two
    # combinations of obstacle traversal order and longitudinal offsets below.
    layout = variant.long() + (2 if split == "unseen" else 0)
    offsets = torch.where(layout == 0, 0.0, torch.where(layout == 1, 0.45, -0.6))
    first_bank = torch.where((layout % 2) == 0, 1.0, -1.0)
    if split == "unseen":
        first_bank = -first_bank
    obstacle_x = torch.stack((5.6 + offsets, 7.9 - offsets), dim=-1)
    bank = torch.stack((first_bank, -first_bank), -1)
    lateral = 0.34 + 0.065 * rand[20:22].T
    obstacle_y = row_y[:, None] + bank * lateral
    radius = torch.full_like(obstacle_x, 0.12)
    obstacles = torch.stack((obstacle_x, obstacle_y, radius), dim=-1)

    charger_x = 2.8 + 0.37 * rand[12]
    charger_center = row_y + charger_side * (0.45 + 0.12 * rand[13])
    charger = torch.stack((charger_x, charger_center), -1)
    decoy = torch.stack((charger_x + 0.23, 2 * row_y - charger_center), -1)
    targets_x = torch.stack((target_x, target_x + 0.4 * (rand[14] - 0.5)), -1)
    targets_y = row_y[:, None] + torch.stack((-target_span, target_span), -1)
    targets = torch.stack((targets_x, targets_y), -1)
    signs_x = torch.full_like(targets_x, 2.00)
    signs_y = row_y[:, None] + torch.stack((-target_span, target_span), -1)
    signs = torch.stack((signs_x, signs_y), -1)

    return Scenario(
        steps=steps,
        initial_x=0.26 * (rand[15] - 0.5),
        initial_y=row_y + 0.22 * (rand[16] - 0.5),
        initial_heading=0.13 * (rand[17] - 0.5),
        row_y=row_y,
        half_row_width=0.40 + 0.04 * rand[18],
        mu=mu,
        row_grip=0.45 + 0.55 * rand[22],
        initial_soc=torch.where(low, 0.16 + 0.04 * rand[19], 0.73 + 0.16 * rand[19]),
        low_battery=low,
        has_fault=has_fault,
        fault_step=47 + (12 * rand[18]).long(),
        rule_step=torch.full((batch,), steps // 2, device=device, dtype=torch.long),
        fault_strength=fault_strength,
        rule_switch=rule_switch,
        blackout_start=start,
        blackout_end=start + duration,
        cue_swap=cue_swap,
        query=query,
        charger=charger,
        decoy=decoy,
        targets=targets,
        signs=signs,
        obstacles=obstacles,
        layout=layout,
        camera_colors=rand.new_tensor((
            (0.97, 0.13, 0.10), (0.08, 0.22, 0.99), (0.12, 0.92, 0.24),
            (0.98, 0.74, 0.12), (0.69, 0.69, 0.69),
        )),
        camera_centers=rand.new_tensor((-0.83, -0.50, -0.17, 0.17, 0.50, 0.83)),
        lidar_angles=torch.arange(8, device=device, dtype=rand.dtype) * (torch.pi / 4),
        wall_sides=rand.new_tensor((-1, 1)),
        swap_cues_only=swap_cues_only,
        swap_decoy_charger=swap_decoy_charger,
    )


def reset(scenario: Scenario) -> State:
    zero = torch.zeros_like(scenario.initial_x)
    false = zero.bool()
    missing = torch.full_like(scenario.fault_step, -1)
    return State(
        x=scenario.initial_x, y=scenario.initial_y, heading=scenario.initial_heading,
        left=zero, right=zero, v=zero, omega=zero, acceleration=zero,
        soc=scenario.initial_soc, contact=false, dock=false, charged=false,
        depart=false, depart_step=missing, charge_step=missing, visited=false,
        success=false, arrival_step=missing, collisions=torch.zeros_like(missing),
    )


def camera_blackout(scenario: Scenario, t: int | Tensor) -> Tensor:
    return (t >= scenario.blackout_start) & (t < scenario.blackout_end)


def selected_target(scenario: Scenario, t: int | Tensor) -> Tensor:
    side = scenario.query ^ scenario.cue_swap
    if scenario.rule_switch:
        side = side ^ (t >= scenario.rule_step)
    return scenario.targets.gather(1, side.long()[:, None, None].expand(-1, 1, 2)).squeeze(1)


def effective_left_drag(scenario: Scenario, t: int | Tensor) -> Tensor:
    after_fault = scenario.has_fault & (t >= scenario.fault_step)
    return torch.where(after_fault, scenario.fault_strength, 1.0)


def ground_grip(state: State, scenario: Scenario) -> Tensor:
    blend = ((state.x - 5.7) / 0.8).clamp(0, 1)
    return torch.lerp(scenario.mu, scenario.row_grip, blend)


def _wrap(angle: Tensor) -> Tensor:
    return torch.atan2(angle.sin(), angle.cos())


def _camera(state: State, scenario: Scenario, t: int | Tensor) -> Tensor:
    # Six spatial RGBD samples. The physical signs and pads use colored panels.
    # The second brief visual command is rendered at the optical center.
    flip = scenario.cue_swap ^ scenario.swap_cues_only
    red, blue, green, yellow, white = scenario.camera_colors.unbind()
    left_sign = torch.where(flip[:, None], blue, red)
    right_sign = torch.where(flip[:, None], red, blue)
    command = torch.where(scenario.query[:, None], blue, red)
    if scenario.rule_switch:
        command = torch.where(
            (t >= scenario.rule_step)[:, None],
            torch.where(scenario.query[:, None], red, blue),
            command,
        )
    charger_color, decoy_color = (yellow, green) if scenario.swap_decoy_charger else (green, yellow)
    points = torch.cat(
        (scenario.signs, scenario.charger[:, None], scenario.decoy[:, None], scenario.targets), dim=1,
    )
    delta = points - torch.stack((state.x, state.y), -1)[:, None]
    heading = state.heading[:, None]
    local_x = delta[..., 0] * heading.cos() + delta[..., 1] * heading.sin()
    local_y = -delta[..., 0] * heading.sin() + delta[..., 1] * heading.cos()
    angular = torch.atan2(local_y, local_x.clamp(min=0.03))
    dist = delta.square().sum(-1).clamp_min(1e-6).sqrt()
    centers = scenario.camera_centers
    projection = torch.exp(-0.5 * ((angular[..., None] - centers) / 0.145).square())
    exposure = ((local_x > 0.10) & (dist < 5.5)).float() * (1 + 0.20 * dist.square()).reciprocal()
    # The route signs are passed before shutdown and cannot be seen thereafter.
    signs_visible = (t < scenario.blackout_start).float()
    sign_mask = torch.cat((signs_visible[:, None].expand(-1, 2), torch.ones_like(dist[:, 2:])), -1)
    weight = projection * (exposure * sign_mask)[..., None]
    colors = torch.stack(
        (left_sign, right_sign, charger_color.expand_as(left_sign), decoy_color.expand_as(left_sign),
         white.expand_as(left_sign), white.expand_as(left_sign)),
        dim=1,
    )
    rgb = (weight[..., None] * colors[:, :, None]).sum(1)
    depth = (weight / (1 + 0.4 * dist[..., None])).sum(1)
    command_window = torch.ones_like(scenario.query) & (t >= 9) & (t < 15)
    if scenario.rule_switch:
        visible_switch = torch.maximum(scenario.blackout_end, scenario.rule_step)
        command_window = command_window | (
            (t >= visible_switch) & (t < visible_switch + 8)
        )
    command_paint = command[:, None, :] * torch.exp(-19 * centers.square())[None, :, None]
    rgb = torch.where(command_window[:, None, None], 0.22 * rgb + command_paint, rgb)
    camera = torch.cat((rgb.clamp(max=1), depth.clamp(max=1)[..., None]), -1).flatten(1)
    return torch.where(camera_blackout(scenario, t)[:, None], 0.0, camera)


def _lidar(state: State, scenario: Scenario) -> Tensor:
    angles = state.heading[:, None] + scenario.lidar_angles
    cos, sin = angles.cos(), angles.sin()
    ray_limit = torch.full_like(cos, 2.5)
    obstacles = scenario.obstacles
    ox = obstacles[:, :, 0, None] - state.x[:, None, None]
    oy = obstacles[:, :, 1, None] - state.y[:, None, None]
    longitudinal = ox * cos[:, None] + oy * sin[:, None]
    perpendicular = -ox * sin[:, None] + oy * cos[:, None]
    disc = obstacles[:, :, 2, None].square() - perpendicular.square()
    hit = longitudinal - disc.clamp_min(1e-8).sqrt()
    obstacle_range = torch.where((disc > 0) & (hit > 0), hit, 2.5).amin(dim=1)

    safe_sin = torch.where(sin.abs() < 1e-5, 1e-5, sin)
    # The walls are finite row segments. Intersect only rays that hit the segment.
    walls = scenario.row_y[:, None, None] + scenario.half_row_width[:, None, None] * (
        scenario.wall_sides[None, :, None]
    )
    wall_hit = (walls - state.y[:, None, None]) / safe_sin[:, None]
    wall_x = state.x[:, None, None] + wall_hit * cos[:, None]
    wall_range = torch.where((wall_hit > 0) & (wall_x > 4.5) & (wall_x < 10.0), wall_hit, 2.5).amin(1)
    return torch.minimum(ray_limit, torch.minimum(obstacle_range, wall_range)) / 2.5


def observe(state: State, scenario: Scenario, t: int | Tensor) -> Tensor:
    battery_voltage = 0.78 + 0.21 * state.soc - 0.025 * state.v.abs()
    battery_current = torch.where(state.contact, 1.0, -0.1 - 0.065 * state.v.abs())
    proprio = torch.stack(
        (state.left / MAX_SPEED, state.right / MAX_SPEED, state.omega / 4.0,
         state.acceleration / MAX_ACCEL, state.heading.sin(), state.heading.cos(),
         state.soc, battery_voltage, battery_current, state.contact.float()), -1,
    )
    return torch.cat((_camera(state, scenario, t), _lidar(state, scenario), proprio), -1)


def step(state: State, action: Tensor, scenario: Scenario, t: int | Tensor) -> State:
    bounded = action.clamp(-1, 1) * MAX_SPEED
    # Force-limited track inertia. 30 kg and MAX_ACCEL give a 66 N net
    # translational limit in this reduced model, before grip losses.
    desired_change = (bounded - torch.stack((state.left, state.right), -1)) * 0.52
    delta = desired_change.clamp(-MAX_ACCEL * DT, MAX_ACCEL * DT)
    left, right = state.left + delta[:, 0], state.right + delta[:, 1]
    grip = ground_grip(state, scenario)
    ground_left = left * grip * effective_left_drag(scenario, t)
    ground_right = right * grip
    v = (ground_left + ground_right) * 0.5
    omega = ((ground_right - ground_left) / TRACK_GAUGE_M).clamp(-4.0, 4.0)
    heading = state.heading + DT * omega
    heading_midpoint = state.heading + 0.5 * DT * omega
    x = state.x + DT * v * heading_midpoint.cos()
    y = state.y + DT * v * heading_midpoint.sin()

    swept_half_width = HALF_WIDTH_M * heading.cos().abs() + HALF_LENGTH_M * heading.sin().abs()
    in_row = (x > 4.5) & (x < 10.0)
    collide_wall = in_row & ((y - scenario.row_y).abs() + swept_half_width > scenario.half_row_width)
    ox = scenario.obstacles[..., 0] - x[:, None]
    oy = scenario.obstacles[..., 1] - y[:, None]
    obstacle_along = ox * heading[:, None].cos() + oy * heading[:, None].sin()
    obstacle_across = -ox * heading[:, None].sin() + oy * heading[:, None].cos()
    obstacle_gap = (
        (obstacle_along.abs() - HALF_LENGTH_M).clamp_min(0).square()
        + (obstacle_across.abs() - HALF_WIDTH_M).clamp_min(0).square()
    )
    collide_obstacle = (obstacle_gap < scenario.obstacles[..., 2].square()).any(dim=1)
    outside = (x < -1.2) | (x > 15.0) | (y.abs() > 2.5)
    collision = collide_wall | collide_obstacle | outside

    position = torch.stack((x, y), -1)
    to_dock = (position - scenario.charger).square().sum(-1)
    contact = (to_dock < 0.24**2) & (v.abs() < 0.19) & (omega.abs() < 0.70)
    drain = 0.00033 + 0.00024 * v.abs() + 0.000075 * omega.abs()
    soc = (state.soc - drain + 0.049 * contact.float()).clamp(0, 1)
    charged = state.charged | (contact & (soc >= CHARGE_DONE))
    first_charge = charged & ~state.charged
    departed = state.depart | (charged & (to_dock > 0.55**2))
    first_depart = departed & ~state.depart
    charge_step = torch.where(first_charge, t + 1, state.charge_step)
    depart_step = torch.where(first_depart, t + 1, state.depart_step)

    to_target = (position - selected_target(scenario, t)).square().sum(-1)
    arrived = (to_target < 0.43**2) & (v.abs() < 0.42)
    visit = state.visited | arrived
    success = state.success | (arrived & (~scenario.low_battery | departed))
    if scenario.rule_switch:
        # Reopen the task at mode change and clear the first mission's arrival.
        switch = t == scenario.rule_step
        visit = torch.where(switch, arrived, visit)
        success = torch.where(switch, arrived & (~scenario.low_battery | departed), success)
        arrival_step = torch.where(switch, -1, state.arrival_step)
    else:
        arrival_step = state.arrival_step
    arrival_step = torch.where(success & (arrival_step < 0), t + 1, arrival_step)
    return State(
        x=x, y=y, heading=heading, left=left, right=right, v=v, omega=omega,
        acceleration=(v - state.v) / DT, soc=soc, contact=contact, dock=state.dock | contact,
        charged=charged, depart=departed, depart_step=depart_step, charge_step=charge_step,
        visited=visit, success=success, arrival_step=arrival_step,
        collisions=state.collisions + collision.long(),
    )


def teacher_action(state: State, scenario: Scenario, t: int | Tensor) -> Tensor:
    """Privileged rate controller for shared training trajectories."""
    goal = selected_target(scenario, t)
    need_dock = scenario.low_battery & ~state.charged
    # Back onto the central corridor before its mouth and stay centered until
    # the vehicle's full footprint has exited.
    obstacles = scenario.obstacles
    opposing_bank = (scenario.row_y[:, None] - obstacles[..., 1]).sign()
    offset = (0.073 * opposing_bank * (
        -0.5 * ((state.x[:, None] + 0.75 - obstacles[..., 0]) / 0.76).square()
    ).exp()).sum(1)
    row_target_y = scenario.row_y + offset
    pre_row_end = state.x < 10.31
    route_x = torch.where(pre_row_end, state.x + 1.10, goal[:, 0])
    route_y = torch.where(pre_row_end, row_target_y, goal[:, 1])
    alignment_error = (state.y - row_target_y).abs()
    still_aligning = state.charged & (state.x < 4.2) & (
        (alignment_error > 0.065) | (state.heading.abs() > 0.18)
    )
    route_x = torch.where(still_aligning, state.x + 0.37, route_x)
    if scenario.rule_switch:
        reverse_needed = (t >= scenario.rule_step) & (state.x > 10.31) & (state.x > goal[:, 0] - 0.70)
        route_x = torch.where(reverse_needed, goal[:, 0], route_x)
        route_y = torch.where(reverse_needed, goal[:, 1], route_y)
    aim_x = torch.where(need_dock, scenario.charger[:, 0], route_x)
    aim_y = torch.where(need_dock, scenario.charger[:, 1], route_y)
    dx, dy = aim_x - state.x, aim_y - state.y
    dist = (dx.square() + dy.square()).clamp_min(1e-8).sqrt()
    desired_angle = torch.atan2(dy, dx + 1e-6)
    angle_error = _wrap(desired_angle - state.heading)
    reverse = angle_error.abs() > 1.95
    angle_error = torch.where(reverse, _wrap(angle_error + torch.pi), angle_error)
    sign = torch.where(reverse, -1.0, 1.0)
    speed = (2.2 * dist).clamp(max=1.37)
    speed = torch.where(still_aligning, speed.clamp(max=0.52), speed)
    speed = torch.where((state.x > 4.05) & (state.x < 10.0), speed.clamp(max=1.23), speed)
    speed = speed * angle_error.cos().clamp_min(0).square() * sign
    omega = (3.2 * angle_error - 0.45 * state.omega).clamp(-2.1, 2.1)
    near_aim = dist < torch.where(need_dock, 0.15, 0.24)
    stopped = near_aim | (need_dock & state.contact)
    finished = state.success
    if scenario.rule_switch:
        finished = finished & (t != scenario.rule_step)
    active = ~(stopped | finished)
    speed = speed * active.float()
    omega = omega * active.float()
    # Compute track-reachable ground speeds, preserving the requested
    # differential first so acceleration limits cannot silently reverse yaw.
    grip = ground_grip(state, scenario)
    gain = torch.stack((grip * effective_left_drag(scenario, t), grip), -1)
    tracks = torch.stack((state.left, state.right), -1)
    travel = MAX_ACCEL * DT
    lo = (tracks + ((-MAX_SPEED - tracks) * 0.52).clamp_min(-travel)) * gain
    hi = (tracks + ((MAX_SPEED - tracks) * 0.52).clamp_max(travel)) * gain
    track_diff = torch.maximum(
        lo[:, 1] - hi[:, 0], torch.minimum(TRACK_GAUGE_M * omega, hi[:, 1] - lo[:, 0])
    )
    left_ground = torch.maximum(
        torch.maximum(lo[:, 0], lo[:, 1] - track_diff),
        torch.minimum(speed - 0.5 * track_diff, torch.minimum(hi[:, 0], hi[:, 1] - track_diff)),
    )
    ground_targets = torch.stack((left_ground, left_ground + track_diff), -1)
    actuator_targets = tracks + (ground_targets / gain - tracks) / 0.52
    return actuator_targets.div(MAX_SPEED).clamp(-1, 1)


def rollout_metrics(state: State, scenario: Scenario) -> dict[str, Tensor]:
    reached = state.success
    blackout = (
        reached
        & (state.arrival_step > scenario.blackout_start)
        & (state.arrival_step <= scenario.blackout_end)
    )
    return {
        "arrived": reached,
        "visited": state.visited,
        "normal_battery": ~scenario.low_battery,
        "normal_arrived": reached & ~scenario.low_battery,
        "blackout_arrived": blackout,
        "faulted": scenario.has_fault,
        "fault_arrived": reached & scenario.has_fault,
        "post_fault_arrived": reached & scenario.has_fault & (state.arrival_step > scenario.fault_step),
        "low_battery": scenario.low_battery,
        "docked": state.dock,
        "charged": state.charged,
        "departed": state.depart,
        "resumed_arrived": reached & scenario.low_battery & state.depart,
        "collision_free": state.collisions == 0,
        "collision_steps": state.collisions,
        "charge_step": state.charge_step,
        "depart_step": state.depart_step,
        "departure_delay": torch.where(state.depart, state.depart_step - state.charge_step, -1),
        "arrival_step": state.arrival_step,
    }
