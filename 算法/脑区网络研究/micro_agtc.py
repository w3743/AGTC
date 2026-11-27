"""Batched, differentiable Micro-AGTC research simulator."""

import math
from typing import NamedTuple

import torch
from torch import Tensor


MODALITY_DIMS = {"gimbal_cam": 32, "lidar": 8, "proprio": 6, "context": 4}


ALL_PERMUTATIONS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2))
TRAIN_PERMUTATIONS = ((0, 1, 2), (1, 2, 0), (0, 2, 1), (2, 1, 0))
UNSEEN_PERMUTATIONS = ((2, 0, 1), (1, 0, 2))
ASYMMETRIC_ANGLES = (0.0, 1.85, 4.30)
TRAIN_OBSTACLE_INDICES = tuple(r * 6 + c for r in range(6) for c in range(6) if (r + c) % 2 == 0)
UNSEEN_OBSTACLE_INDICES = tuple(r * 6 + c for r in range(6) for c in range(6) if (r + c) % 2 == 1)
LAYOUT_SPLITS = ("legacy", "all", "train", "unseen")


def _validate_split(split):
    if split not in LAYOUT_SPLITS:
        raise ValueError(f"unknown layout_split {split!r}, expected one of {LAYOUT_SPLITS}")


def flatten_observation(obs: dict[str, Tensor]) -> Tensor:
    return torch.cat([obs[name] for name in MODALITY_DIMS], dim=-1)


def split_observation(obs: Tensor) -> dict[str, Tensor]:
    return dict(zip(MODALITY_DIMS, obs.split(tuple(MODALITY_DIMS.values()), dim=-1)))


def next_observation_target(obs: dict[str, Tensor]) -> Tensor:
    context = obs["context"]
    return torch.cat((obs["lidar"], obs["proprio"], context[:, :1], context[:, 3:4]), dim=-1)


def wrap_pi(angle: Tensor) -> Tensor:
    return (angle + math.pi).remainder(2 * math.pi) - math.pi


def distance(delta: Tensor) -> Tensor:
    return delta.square().sum(dim=-1).clamp_min(1e-12).sqrt()


class WorldState(NamedTuple):
    position: Tensor
    theta: Tensor
    tracks: Tensor
    psi: Tensor
    battery: Tensor
    omega: Tensor
    time: int


class Scene(NamedTuple):
    objects: Tensor  # A, B, charger
    obstacles: Tensor
    radii: Tensor
    mu: Tensor
    left_drag: Tensor
    rule: Tensor
    occ_start: Tensor
    occ_end: Tensor


def swap_decoy_charger_objects(scene: Scene) -> Tensor:
    rows = torch.arange(scene.rule.numel(), device=scene.rule.device)
    decoy = 1 - scene.rule
    objects = scene.objects.clone()
    objects[rows, decoy] = scene.objects[:, 2]
    objects[:, 2] = scene.objects[rows, decoy]
    return objects


class Transition(NamedTuple):
    goal_distance: Tensor
    collision_loss: Tensor
    collided: Tensor
    charged: Tensor
    occluded: Tensor
    goal_signal: Tensor
    battery: Tensor
    charger_distance: Tensor
    action_reg: Tensor


class MicroAGTC:
    T_train = 96
    T_eval = 160
    dt = 0.1
    v_max = 2.0
    tau_track = 0.25
    W_track = 0.85
    r_rover = 0.25

    def __init__(self, device="cpu", dtype=torch.float32, layout_split="legacy", *, navigation_only=False):
        _validate_split(layout_split)
        self.layout_split = layout_split
        self.device = torch.device(device)
        self.dtype = dtype
        self.navigation_only = navigation_only
        self.camera_rays = torch.linspace(-0.38, 0.38, 8, device=device, dtype=dtype)
        self.lidar_rays = torch.arange(8, device=device, dtype=dtype) * (math.pi / 4)
        axis = torch.linspace(-4, 4, 6, device=device, dtype=dtype)
        self.obstacle_grid = torch.cartesian_prod(axis, axis)
        self.object_angles = torch.arange(3, device=device, dtype=dtype) * (2 * math.pi / 3)

        self.slot_angles = torch.tensor(ASYMMETRIC_ANGLES, device=device, dtype=dtype)
        self.permutations = {
            name: torch.tensor(table, device=device, dtype=torch.long)
            for name, table in (("all", ALL_PERMUTATIONS), ("train", TRAIN_PERMUTATIONS),
                                ("unseen", UNSEEN_PERMUTATIONS))
        }
        self.candidate_grids = {
            "all": self.obstacle_grid,
            "train": self.obstacle_grid[list(TRAIN_OBSTACLE_INDICES)],
            "unseen": self.obstacle_grid[list(UNSEEN_OBSTACLE_INDICES)],
        }

    def reset(
        self, batch_size: int, *, generator=None, evaluation=False,
        low_battery=False, left_drag=1.0, curriculum: float = 1.0, layout_split: str | None = None,
    ) -> tuple[Scene, WorldState]:
        def rand(*shape):
            return torch.rand(shape, generator=generator, device=self.device, dtype=self.dtype)

        split = self.layout_split if layout_split is None else layout_split
        _validate_split(split)
        batch = batch_size
        position = 0.9 * rand(batch, 2) - 0.45
        # Three separated angular sectors guarantee object spacing without rejection.
        if split == "legacy":
            angles = 2 * math.pi * rand(batch, 1) + self.object_angles + 0.4 * rand(batch, 3) - 0.2
            grid = self.obstacle_grid
        else:
            perms = self.permutations[split]
            perm_idx = torch.randint(len(perms), (batch,), generator=generator, device=self.device)
            slot_angles = self.slot_angles[perms[perm_idx]]
            angles = 2 * math.pi * rand(batch, 1) + slot_angles + 0.36 * rand(batch, 3) - 0.18
            grid = self.candidate_grids[split]
        ranges = 2 + 1.75 * rand(batch, 3, 1)
        objects = position[:, None] + ranges * torch.stack((angles.cos(), angles.sin()), dim=-1)

        # Randomize grid cells and sample six valid centers without replacement.
        candidates = grid + 0.24 * rand(batch, len(grid), 2) - 0.12
        protected = torch.cat((position[:, None], objects), dim=1)
        clearance = distance(candidates[:, :, None] - protected[:, None]).amin(dim=-1)
        clear = clearance >= 1.1
        scores = rand(batch, len(grid)).masked_fill(~clear, -1)
        if split != "legacy":
            # An excluded grid center lies within 1.22 on each axis. A 2.44-wide
            # interval spans at most two grid coordinates (spacing 1.6), hence
            # each protected point excludes <=2 checkerboard cells or <=4 full-grid
            # cells. Four protected points leave >=10 or >=20 clear candidates.
            scores = torch.where(clear.sum(dim=-1, keepdim=True) >= 6, scores, clearance)
        chosen = scores.topk(6, dim=-1).indices
        obstacles = candidates.gather(1, chosen.unsqueeze(-1).expand(-1, -1, 2))
        radii = 0.35 + 0.25 * rand(batch, 6)
        mu = 0.45 + 0.55 * rand(batch)
        rule = torch.randint(2, (batch,), generator=generator, device=self.device)
        start_range, length_range = ((22, 35), (40, 57)) if evaluation else ((18, 29), (34, 47))
        start = torch.randint(*start_range, (batch,), generator=generator, device=self.device)
        length = torch.randint(*length_range, (batch,), generator=generator, device=self.device)
        drag = torch.as_tensor(left_drag, device=self.device, dtype=self.dtype).expand(batch)
        level = rand(batch)
        battery = 0.18 + 0.10 * level
        if not low_battery:
            battery = torch.where(rand(batch) < 0.30, battery, 0.68 + 0.27 * level)
        if self.navigation_only:
            battery = torch.ones_like(battery)
            length = torch.zeros_like(length)
        curriculum = 1.0 if evaluation else min(max(curriculum, 0.0), 1.0)
        yaw_sample = rand(batch)
        theta = 2 * math.pi * yaw_sample - math.pi
        if curriculum < 1.0:
            ep_curr = curriculum + (1.0 - curriculum) * rand(batch)
            object_idx = torch.where(battery < 0.45, 2, rule)
            bearing = angles.gather(1, object_idx[:, None]).squeeze(1)
            half_span = 0.25 + (math.pi - 0.25) * ep_curr
            theta = wrap_pi(bearing + half_span * (2 * yaw_sample - 1))
            length = length * (rand(batch) < ep_curr)
        zeros = torch.zeros_like(battery)
        state = WorldState(position, theta,
                           torch.zeros_like(position), zeros, battery, zeros, 0)
        return Scene(objects, obstacles, radii, mu, drag, rule, start, start + length), state

    @staticmethod
    def _occluded(scene: Scene, time: int) -> Tensor:
        return (scene.occ_start <= time) & (time < scene.occ_end)

    @staticmethod
    def _polar(points: Tensor, position: Tensor) -> tuple[Tensor, Tensor]:
        delta = points - position[:, None]
        dx, dy = delta.unbind(dim=-1)
        # atan2 gradients are undefined at the exact object center.
        near_origin = delta.square().sum(dim=-1) < 1e-12
        bearing = torch.atan2(dy.masked_fill(near_origin, 0), dx.masked_fill(near_origin, 1))
        return distance(delta), bearing

    @staticmethod
    def _proximity(dist: Tensor, radius: float) -> Tensor:
        return torch.sigmoid((radius - dist) / 0.35) * (1 - dist / radius).clamp(0, 1)

    def observe(self, scene: Scene, state: WorldState, *, flat=False):
        obstacle_dist, obstacle_angle = self._polar(scene.obstacles, state.position)
        object_dist, object_angle = self._polar(scene.objects, state.position)
        obstacle_surface = (obstacle_dist - scene.radii).clamp_min(0)
        center = (state.theta + state.psi)[:, None]
        center_delta = wrap_pi(torch.cat((obstacle_angle, object_angle), dim=-1) - center)
        ray_delta = wrap_pi(center_delta[:, None] - self.camera_rays[None, :, None])
        window = torch.sigmoid((0.40 - center_delta.abs()) / 0.06)
        cam_dist = torch.cat((obstacle_surface, object_dist), dim=-1)
        ray_values = (-0.5 * (ray_delta / 0.18).square()).exp()
        ray_values = ray_values * (window * self._proximity(cam_dist, 6.0))[:, None]
        obstacle_signal = ray_values[:, :, :6].amax(dim=-1, keepdim=True)
        targets = ray_values[:, :, 6:8] * (~self._occluded(scene, state.time))[:, None, None]
        camera = torch.cat((obstacle_signal, targets, ray_values[:, :, 8:9]), dim=-1)

        lidar_angle = state.theta[:, None] + self.lidar_rays
        lidar_delta = wrap_pi(obstacle_angle[:, None] - lidar_angle[:, :, None]).abs()
        # Circles with larger angular extent are visible to more rays.
        half_width = (scene.radii / obstacle_dist).clamp(max=0.999).asin()
        lidar_excess = (lidar_delta - half_width[:, None]).clamp_min(0)
        lidar_obstacles = (-0.5 * (lidar_excess / 0.22).square()).exp()
        lidar_obstacles = (lidar_obstacles * self._proximity(obstacle_surface, 2.2)[:, None]).amax(dim=-1)
        directions = torch.stack((lidar_angle.cos(), lidar_angle.sin()), dim=-1)
        wall_offset = (5 - directions.sign() * state.position[:, None]).clamp_min(0)
        wall_distance = (wall_offset / directions.abs().clamp_min(1e-6)).amin(dim=-1)
        lidar = torch.maximum(lidar_obstacles, self._proximity(wall_distance, 2.2))

        proprio = torch.cat((state.tracks / self.v_max, torch.stack(
            (state.psi.cos(), state.psi.sin(), state.omega / 4, scene.mu), dim=-1)), dim=-1)
        context = torch.stack((state.battery, scene.rule == 0, scene.rule == 1,
                               targets.amax(dim=(1, 2)).clamp(0, 1)), dim=-1)
        obs = {"gimbal_cam": camera.flatten(1), "lidar": lidar, "proprio": proprio, "context": context}
        return flatten_observation(obs) if flat else obs

    def step(self, scene: Scene, state: WorldState, action: Tensor, active_compute_frac):
        action = action.clamp(-1, 1)
        drive = action[:, :2]
        tracks = state.tracks + (self.dt / self.tau_track) * (drive * self.v_max - state.tracks)
        left, right = (tracks * scene.mu[:, None]).unbind(dim=-1)
        left = left * scene.left_drag
        drive_scale = torch.sigmoid((state.battery - 0.04) / 0.025)
        speed = 0.5 * (left + right) * drive_scale
        omega = (right - left) * (drive_scale / self.W_track)
        heading = torch.stack((state.theta.cos(), state.theta.sin()), dim=-1)
        position = state.position + speed[:, None] * heading * self.dt
        theta = wrap_pi(state.theta + omega * self.dt)
        psi = wrap_pi(state.psi + action[:, 2] * (3.5 * self.dt))
        drain = self.dt * (0.018 + 0.004 * drive.abs().mean(dim=-1) + 0.004 * active_compute_frac)
        charger_dist = distance(position - scene.objects[:, 2])
        charge = self.dt * 0.60 * torch.sigmoid((0.85 - charger_dist) / 0.20)
        battery = (state.battery + charge - drain).clamp(0, 1)
        if self.navigation_only:
            battery = state.battery
        next_state = WorldState(position, theta, tracks, psi, battery, omega, state.time + 1)
        obs = self.observe(scene, next_state)
        return next_state, obs, self.measure(scene, next_state, obs, action,
                                             (charger_dist < 0.75) & (battery > state.battery), charger_dist)

    def measure(self, scene: Scene, state: WorldState, obs: dict[str, Tensor],
                action: Tensor, charged: Tensor, charger_dist: Tensor | None = None) -> Transition:
        if charger_dist is None:
            charger_dist = distance(state.position - scene.objects[:, 2])
        goal = scene.objects.gather(1, scene.rule[:, None, None].expand(-1, 1, 2)).squeeze(1)
        separation = distance(state.position[:, None] - scene.obstacles) - scene.radii - self.r_rover
        collision = (0.05 - separation).relu().square().sum(dim=-1)
        collision = collision + (state.position.abs() - 4.7).relu().square().sum(dim=-1)
        collided = (separation < 0).any(dim=-1) | (state.position.abs() > 5).any(dim=-1)
        signals = obs["gimbal_cam"].reshape(-1, 8, 4)[:, :, 1:3].amax(dim=1)
        goal_signal = signals.gather(1, scene.rule[:, None]).squeeze(1)
        return Transition(distance(state.position - goal), collision, collided, charged,
                          self._occluded(scene, state.time), goal_signal, state.battery,
                          charger_dist,
                          1e-3 * action.square().mean(dim=-1) + 0.02 * (action[:, 0] - action[:, 1]).square())


def stack_transitions(transitions: list[Transition]) -> Transition:
    return Transition(*(torch.stack(field) for field in zip(*transitions)))


def drive_losses(trace: Transition, world_loss: Tensor) -> dict[str, Tensor]:
    dist = trace.goal_distance
    low_bat_urgency = ((0.42 - trace.battery).relu() / 0.22).clamp(max=1.0).detach()
    goal_gate = 1.0 - 0.85 * low_bat_urgency
    weights = torch.linspace(1, 2, dist.shape[0], device=dist.device, dtype=dist.dtype)[:, None]
    goal_term = (dist / 5.0 - (-0.5 * (dist / 0.55).square()).exp()) * goal_gate
    goal = (goal_term * weights).sum(dim=0).mean() / weights.sum()
    charger_dist = trace.charger_distance
    charger_term = charger_dist / 5.0 - (-0.5 * (charger_dist / 0.70).square()).exp()
    battery_loss = ((0.16 - trace.battery).relu().square() * 3.0
                    + 2.0 * low_bat_urgency * charger_term).mean()
    return {"goal_loss": goal, "collision_loss": trace.collision_loss.mean(),
            "battery_loss": battery_loss, "action_reg": trace.action_reg.mean(),
            "world_loss": world_loss}


def evaluation_metrics(trace: Transition, initial_battery: Tensor) -> dict[str, Tensor]:
    reached = (trace.goal_distance[-10:] < 0.55).any(dim=0)
    occluded = trace.occluded.any(dim=0)
    low_battery = initial_battery < 0.45
    safe = ~trace.collided.any(dim=0)
    survived = (trace.battery > 0.05).all(dim=0) & (initial_battery > 0.05)
    charged = trace.charged.any(dim=0)

    def fraction(success: Tensor, eligible: Tensor) -> Tensor:
        return (success & eligible).sum() / eligible.sum().clamp_min(1)

    metrics = {
        "reached_goal": reached.float().mean(),
        "occluded_reach_rate": fraction(reached, occluded),
        "avoided_collision": safe.float().mean(),
        "survived_battery": survived.float().mean(),
        "low_bat_charge_rate": fraction(charged, low_battery),
        "target_scanned_ratio": (trace.goal_signal > 0.25).any(dim=0).float().mean(),
    }
    for prefix, eligible in (("normal", ~low_battery), ("low_battery", low_battery)):
        metrics[f"{prefix}_episodes"] = eligible.sum()
        metrics[f"{prefix}_reached_goal"] = fraction(reached, eligible)
        metrics[f"{prefix}_avoided_collision"] = fraction(safe, eligible)
        metrics[f"{prefix}_survived_battery"] = fraction(survived, eligible)
        metrics[f"{prefix}_charge_rate"] = fraction(charged, eligible)
    return metrics
