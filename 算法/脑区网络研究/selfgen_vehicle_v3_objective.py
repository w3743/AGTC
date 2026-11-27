"""Complete differentiable tracked-vehicle trajectories with teacher guidance."""

from dataclasses import dataclass, fields

import torch
from torch.nn import functional as F
from torch.utils._pytree import tree_flatten, tree_unflatten

import selfgen_vehicle_env as env
import selfgen_vehicle_study as base
from selfgen_vehicle_model import StableMamba
from selfgen_vehicle_v3_model import RoutedFreeTopo, probe_logits, routing_loss


STATE_FIELDS = tuple(field.name for field in fields(env.State))
SHARED_SCENE = {"camera_colors", "camera_centers", "lidar_angles", "wall_sides"}


def copy_scene(target, source):
    for field in fields(target):
        a, b = getattr(target, field.name), getattr(source, field.name)
        if torch.is_tensor(a):
            a.copy_(b)
        elif a != b:
            raise ValueError(f"Captured scenario field changed: {field.name}")


def paired_training_scene(batch, device, seed, jitter, shift=None, steps=160):
    if batch % 2:
        raise ValueError("Training needs an even batch for paired cues")
    first = base.one_scenario(batch // 2, steps, "train", device, seed, shift=shift)
    rng = torch.Generator(device=device).manual_seed(seed + 61)
    obstacles = first.obstacles.clone()
    obstacles[..., 0].add_(jitter * (2 * torch.rand(
        obstacles.shape[:-1], generator=rng, device=device) - 1))
    first = base.modify(first, obstacles=obstacles)
    scene = base.to_batch(first, 2)
    return base.modify(scene, query=torch.cat((first.query, ~first.query)))


def clearance(state, scene):
    cos, sin = state.heading.cos(), state.heading.sin()
    width = env.HALF_WIDTH_M * cos.abs() + env.HALF_LENGTH_M * sin.abs()
    in_row = (state.x > 4.5) & (state.x < 10.0)
    wall = scene.half_row_width - (state.y - scene.row_y).abs() - width
    ox = scene.obstacles[..., 0] - state.x[:, None]
    oy = scene.obstacles[..., 1] - state.y[:, None]
    along = ox * cos[:, None] + oy * sin[:, None]
    across = -ox * sin[:, None] + oy * cos[:, None]
    box_dist = ((along.abs() - env.HALF_LENGTH_M).clamp_min(0).square()
                + (across.abs() - env.HALF_WIDTH_M).clamp_min(0).square() + 1e-8).sqrt()
    obstacle = (box_dist - scene.obstacles[..., 2]).amin(-1)
    wall_in_row = torch.where(in_row, wall, torch.inf)
    return torch.minimum(wall_in_row, obstacle), wall, in_row


def smooth(error):
    return F.smooth_l1_loss(error, torch.zeros_like(error), beta=1.0, reduction="none")


def bounded_physics_gradient(gradient):
    # Preserve every path across the trajectory and bound extreme lidar/physics Jacobians.
    return gradient.clamp(-0.20, 0.20)


def guide_terms(old, learner, guide, scene, tick, margin, dock_guide=0.0):
    gap, _, in_row = clearance(learner, scene)
    safety = ((margin - gap).clamp_min(0) / 0.10).square().clamp(max=36)
    center = (learner.y - scene.row_y) / 0.13
    yaw = torch.sin(learner.heading) / 0.30
    safety = safety + in_row * (0.07 * center.square() + 0.06 * yaw.square()
                                + 0.06 * (learner.omega - old.omega).square())
    goal = env.selected_target(scene, tick)
    near_goal = guide.x > 10.4
    dock_phase = scene.low_battery & ~guide.charged
    dock_p = guide.contact & dock_phase
    goal_p = guide.success
    guide_row = (guide.x > 4.0) & (guide.x < 10.35)
    position = (
        0.22 * smooth((learner.x - guide.x) / 0.55)
        + (0.28 + 0.35 * guide_row + 0.52 * near_goal) * smooth((learner.y - guide.y) / 0.20)
        + 0.10 * smooth(torch.sin(learner.heading - guide.heading) / 0.26)
        + 0.17 * smooth((learner.v - guide.v) / 0.37)
    )
    goal_dist = smooth((learner.x - goal[:, 0]) / 0.38) + smooth((learner.y - goal[:, 1]) / 0.29)
    dock_dist = (smooth((learner.x - scene.charger[:, 0]) / 0.25)
                 + smooth((learner.y - scene.charger[:, 1]) / 0.19))
    stop_speed = smooth(learner.v / 0.25) + 0.18 * smooth(learner.omega / 0.45)
    navigation = position + 0.30 * goal_p * (goal_dist + stop_speed) + 0.45 * dock_p * (dock_dist + stop_speed)
    if dock_guide:
        delta = torch.stack((learner.x, learner.y), -1) - scene.charger
        distance = (delta.square().sum(-1) + 1e-8).sqrt()
        ready_to_stop = ((0.33 - distance) / 0.065).sigmoid()
        needs_charge = scene.low_battery & ~old.charged & (guide.x > 1.5)
        navigation = navigation + dock_guide * needs_charge * (dock_dist + ready_to_stop * stop_speed)
    return safety.mean(), navigation.mean()


def memory_terms(model, probe, memory, scene, state, tick):
    target_side = scene.query ^ scene.cue_swap
    switch_visible = scene.blackout_end
    if scene.rule_switch:
        target_side = target_side ^ (tick >= scene.rule_step)
        switch_visible = torch.maximum(scene.rule_step, scene.blackout_end)
    side_available = (tick >= 9) & (~((tick >= scene.rule_step) & (tick < switch_visible + 2))
                                    if scene.rule_switch else True)
    target = torch.stack((target_side, scene.low_battery & ~state.charged,
                          scene.low_battery & state.charged & ~state.depart,
                          scene.cue_swap), dim=-1).float()
    return memory_supervision(model, probe, memory, target, side_available, tick)


def memory_supervision(model, probe, memory, target, available, tick):
    logits = probe_logits(model, probe, memory)
    losses = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(0)
    stage = 0.38 * losses[1] + 0.24 * losses[2]
    score = available.to(losses.dtype) * losses[0] + stage + 0.40 * losses[3]
    correct = ((logits[:, 0] > 0) == target[:, 0].bool()).float().mean()
    return score, correct


def pack(state, guide, recurrent):
    return tuple(getattr(state, key) for key in STATE_FIELDS) + tuple(
        getattr(guide, key) for key in STATE_FIELDS) + (recurrent,)


def unpack(carry):
    length = len(STATE_FIELDS)
    return env.State(*carry[:length]), env.State(*carry[length:-1]), carry[-1]


def step_function(model):
    if isinstance(model, RoutedFreeTopo):
        slow = model._slow_weights(None)
        return lambda observations, state: model._step(observations, state, slow, None)
    if isinstance(model, StableMamba):
        poles = [block.coefficients() for block in model.blocks]
        return lambda observations, state: model._step(observations, state, poles)
    return model.step


def imitation_loss(action, expert, weights, cfg):
    diff = action - expert
    return (weights * (smooth(diff.mean(-1) / cfg.speed_scale)
                       + 1.35 * smooth((diff[:, 1] - diff[:, 0]) / cfg.turn_scale))).mean()


def routing_terms(model, output, cfg, sample):
    if isinstance(model, RoutedFreeTopo):
        return (routing_loss(output["route_probabilities"], cfg.mi_cond, cfg.mi_marg),
                output["route"].detach().mean(0))
    return sample.new_zeros(()), sample.new_zeros(1)


def guided_control(action, expert, mix, learner, scene, cohort, throttle_share):
    """Occasionally isolate charging, row steering or the exit turn during training."""
    if not throttle_share:
        return torch.lerp(action, expert, mix[:, None])
    with torch.no_grad():
        charger_phase = scene.low_battery & ~learner.depart & (learner.x < 4.38)
        corridor_phase = (learner.x >= 3.75) & (learner.x < 10.28) & ~charger_phase
        choice_phase = learner.x >= 10.25
        practicing = ((cohort == 1) & charger_phase) | ((cohort == 2) & corridor_phase) | ((cohort == 3) & choice_phase)
        guided = (cohort > 0) & (mix > 0)
        handoff = torch.where(practicing, 0.12 * mix, 0.94)
        yaw_mix = torch.where(guided, handoff, mix)
        help_throttle = guided & practicing & (cohort >= 2)
        speed_mix = torch.where(help_throttle, throttle_share + (1 - throttle_share) * yaw_mix, yaw_mix)
    speed = torch.lerp(action.mean(-1), expert.mean(-1), speed_mix)
    yaw = torch.lerp((action[:, 1] - action[:, 0]) * 0.5, (expert[:, 1] - expert[:, 0]) * 0.5, yaw_mix)
    blended = torch.stack((speed - yaw, speed + yaw), dim=-1).clamp(-1, 1)
    return torch.where(guided[:, None], blended, torch.lerp(action, expert, mix[:, None]))


class Objective:
    def __init__(self, model, probe, protocol, shift=None):
        self.model, self.probe, self.protocol = model, probe, protocol
        self.shift = shift

    def initial(self, scene):
        state = env.reset(scene)
        return pack(state, state, self.model.initial_state(len(state.x)))

    def __call__(self, carry, scene, tick, length, mix, physics):
        learner, guide, memory = unpack(carry)
        model, cfg = self.model, self.protocol
        model_step = step_function(model)
        totals = torch.zeros(8, device=learner.x.device)
        usage = torch.zeros(getattr(model, "M", 1), device=learner.x.device)
        cohort = (torch.arange(len(learner.x), device=learner.x.device) % (len(learner.x) // 2)) % 4
        for i in range(length):
            t = tick + i
            observations = env.observe(learner, scene, t)
            if cfg.sensor_grad != 1.0:
                detached = observations.detach()
                observations = detached + cfg.sensor_grad * (observations - detached)
            output, memory = model_step(observations, memory)
            action = output["action"]
            with torch.no_grad():
                guide = env.step(guide, env.teacher_action(guide, scene, t), scene, t)
                expert = env.teacher_action(learner, scene, t)
                gap, _, in_row = clearance(learner, scene)
                near_wall = in_row * ((0.10 - gap) / 0.10).clamp(0, 2)
                dock_phase = scene.low_battery & ~learner.charged & (learner.x > 1.9)
                turning = (learner.x > 9.9) & ~learner.success
                weights = 1 + 1.8 * near_wall + 1.1 * dock_phase + 1.7 * turning
                if cfg.dock_guide:
                    weights = weights + cfg.dock_guide * (scene.low_battery & ~learner.charged & (learner.x < 4.4))
                if cfg.branch_boost:
                    choosing = (learner.x > 10.27) & (learner.x < 10.93) & ~learner.success
                    weights = weights + cfg.branch_boost * choosing
                if self.shift is not None:
                    change = scene.rule_step if self.shift == "rule" else scene.fault_step
                    weights = weights * (t >= change)
            imitation = imitation_loss(action, expert, weights, cfg)
            control = guided_control(action, expert, mix[i], learner, scene, cohort, cfg.phase_guidance)
            next_learner = env.step(learner, control, scene, t)
            if torch.is_grad_enabled():
                for key in STATE_FIELDS:
                    value = getattr(next_learner, key)
                    if value.requires_grad:
                        value.register_hook(bounded_physics_gradient)
            safety, navigation = guide_terms(learner, next_learner, guide, scene, t, cfg.margin, cfg.dock_guide)
            if cfg.local_tracking:
                # Predict the next realized turn under both controls, including track inertia
                # and grip. Supervise the policy action even on teacher-assisted transitions.
                with torch.no_grad():
                    expected = env.step(learner, expert, scene, t)
                proposed = env.step(learner, action, scene, t)
                tracking = (smooth((proposed.omega - expected.omega) / 0.23)
                            + 0.50 * smooth((proposed.v - expected.v) / 0.28))
                imitation = imitation + cfg.local_tracking * (tracking * (0.3 + 0.7 * in_row)).mean()
            auxiliary, correct = memory_terms(model, self.probe, memory, scene, next_learner, t)
            with torch.no_grad():
                observation_target = env.observe(next_learner, scene, t + 1)
            prediction = F.smooth_l1_loss(output["pred_obs"], observation_target, beta=0.1)
            route_loss, hard_usage = routing_terms(model, output, cfg, learner.x)
            usage = usage + hard_usage
            objective = (imitation + cfg.auxiliary * auxiliary + 0.10 * prediction
                         + physics * (cfg.safety * safety + cfg.navigation * navigation) + route_loss)
            totals = totals + torch.stack((objective, imitation.detach(), safety.detach(), navigation.detach(),
                                           auxiliary.detach(), prediction.detach(), route_loss.detach(), correct.detach()))
            learner = next_learner
        return pack(learner, guide, memory), totals / length, usage / length


@dataclass
class ExpertBatch:
    initial_x: torch.Tensor
    observations: torch.Tensor
    action: torch.Tensor
    weights: torch.Tensor
    labels: torch.Tensor


class ExpertObjective:
    """Full recurrent credit assignment on shared teacher trajectories before online training."""

    def __init__(self, model, probe, protocol):
        self.model, self.probe, self.protocol = model, probe, protocol

    def initial(self, batch):
        dummy = torch.zeros_like(batch.initial_x, dtype=torch.bool)
        return (*([dummy] * (2 * len(STATE_FIELDS))), self.model.initial_state(len(dummy)))

    def __call__(self, carry, batch, tick, length, mix, physics):
        memory = carry[-1]
        model, cfg = self.model, self.protocol
        step = step_function(model)
        indices = tick + torch.arange(length, device=tick.device)
        obs = batch.observations.index_select(0, torch.cat((indices, indices[-1:] + 1)))
        actions = batch.action.index_select(0, indices)
        weights = batch.weights.index_select(0, indices)
        labels = batch.labels.index_select(0, indices)
        stats = obs.new_zeros(8)
        usage = obs.new_zeros(getattr(model, "M", 1))
        zero = obs.new_zeros(())
        for i in range(length):
            time = tick + i
            output, memory = step(obs[i], memory)
            imitation = imitation_loss(output["action"], actions[i], weights[i], cfg)
            side_weight = (time >= 9).float() * (1 + 0.5 * ((time < 32) | (time > 82)))
            auxiliary, correct = memory_supervision(model, self.probe, memory, labels[i], side_weight, time)
            prediction = F.smooth_l1_loss(output["pred_obs"], obs[i + 1], beta=0.1)
            route_loss, hard_usage = routing_terms(model, output, cfg, obs)
            usage = usage + hard_usage
            loss = imitation + cfg.auxiliary * auxiliary + 0.1 * prediction + route_loss
            stats = stats + torch.stack((loss, imitation.detach(), zero, zero, auxiliary.detach(),
                                         prediction.detach(), route_loss.detach(), correct))
        return (*carry[:-1], memory), stats / length, usage / length


def capture(operation):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        operation()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = operation()
    return graph, output


class FullBPTT:
    """Checkpointed full reverse pass. Segment vJPs exchange the complete carry adjoint."""

    def __init__(self, objective, scene, horizon, chunk=10, use_graph=True):
        if horizon % chunk:
            raise ValueError("The checkpoint interval must divide the horizon")
        self.objective, self.horizon, self.chunk = objective, horizon, chunk
        self.initial = objective.initial(scene)
        self.scene = base.move_scenario(scene, lambda value: value.clone() if torch.is_tensor(value) else value)
        carry, self.spec = tree_flatten(self.initial)
        self.free = len(STATE_FIELDS)
        self.diff = tuple(i for i, v in enumerate(carry) if v.is_floating_point()
                          and not self.free <= i < 2 * self.free)
        self.buffers = tuple(v.clone().detach() for v in carry)
        self.inputs = tuple(v.requires_grad_(True) if i in self.diff else v
                            for i, v in enumerate(self.buffers))
        self.device = carry[0].device
        self.tick = torch.zeros((), dtype=torch.long, device=self.device)
        self.mix = torch.zeros(chunk, len(scene.initial_x), device=self.device)
        self.physics = torch.zeros((), device=self.device)
        self.weights = tuple(p for m in (objective.model, objective.probe) for p in m.parameters())
        self.gradients = tuple(torch.zeros_like(p) for p in self.weights)
        self.adjoint = tuple(torch.zeros_like(carry[i]) for i in self.diff)
        self.history = [tuple(torch.empty_like(v) for v in carry) for _ in range(horizon // chunk)]
        self.use_graph = use_graph and self.device.type == "cuda"
        self.fwd_graph = self.bwd_graph = None

    @torch.no_grad()
    def forward_segment(self):
        carry, losses, usage = self.objective(tree_unflatten(self.buffers, self.spec),
                                             self.scene, self.tick, self.chunk, self.mix, self.physics)
        return tuple(tree_flatten(carry)[0]), losses, usage

    @torch.enable_grad()
    def backward_segment(self):
        carry, losses, _ = self.objective(tree_unflatten(self.inputs, self.spec),
                                          self.scene, self.tick, self.chunk, self.mix, self.physics)
        flat, _ = tree_flatten(carry)
        output_indices = [i for i, k in enumerate(self.diff) if flat[k].requires_grad]
        derivatives = torch.autograd.grad(
            (losses[0], *(flat[self.diff[i]] for i in output_indices)),
            (*(self.inputs[i] for i in self.diff), *self.weights),
            grad_outputs=(self.physics.new_full((), self.chunk / self.horizon),
                          *(self.adjoint[i] for i in output_indices)),
            allow_unused=True,
        )
        with torch.no_grad():
            for previous, gradient in zip(self.adjoint, derivatives[:len(self.diff)], strict=True):
                if gradient is None:
                    previous.zero_()
                else:
                    previous.copy_(gradient)
            for full, gradient in zip(self.gradients, derivatives[len(self.diff):], strict=True):
                if gradient is not None:
                    full.add_(gradient)

    @torch.no_grad()
    def __call__(self, scene, mix, physics):
        copy_scene(self.scene, scene)
        self.physics.fill_(physics)
        torch._foreach_zero_(self.gradients)
        torch._foreach_zero_(self.adjoint)
        torch._foreach_copy_(self.history[0], tree_flatten(self.objective.initial(scene))[0])
        mean = torch.zeros(8, device=self.device)
        uses = torch.zeros(getattr(self.objective.model, "M", 1), device=self.device)

        def load(index):
            torch._foreach_copy_(self.buffers, self.history[index])
            self.tick.fill_(index * self.chunk)
            self.mix.copy_(mix[index * self.chunk:(index + 1) * self.chunk])

        for index in range(len(self.history)):
            load(index)
            if self.use_graph:
                if self.fwd_graph is None:
                    self.fwd_graph, self.fwd_output = capture(self.forward_segment)
                self.fwd_graph.replay()
                carry, losses, usage = self.fwd_output
            else:
                carry, losses, usage = self.forward_segment()
            if index + 1 < len(self.history):
                torch._foreach_copy_(self.history[index + 1], carry)
            mean.add_(losses)
            uses.add_(usage)
        if self.use_graph and self.bwd_graph is None:
            # Capture warm-up executes once and mutates the accumulation buffers.
            # Preserve zero terminal adjoints for the first real reverse pass.
            self.bwd_graph, _ = capture(self.backward_segment)
            torch._foreach_zero_(self.gradients)
            torch._foreach_zero_(self.adjoint)
        for index in reversed(range(len(self.history))):
            load(index)
            if self.use_graph:
                self.bwd_graph.replay()
            else:
                self.backward_segment()
        for param, gradient in zip(self.weights, self.gradients, strict=True):
            param.grad = gradient
        return mean / len(self.history), uses / len(self.history)
