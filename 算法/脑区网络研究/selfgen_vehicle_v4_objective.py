"""Shared 160-step DAgger and differentiable closed-loop training objective."""

import torch
from torch.nn import functional as F

import selfgen_vehicle_env as env
from selfgen_vehicle_v3_model import probe_logits
from selfgen_vehicle_v3_objective import (
    STATE_FIELDS, FullBPTT, clearance, guided_control, imitation_loss, pack, routing_terms, smooth,
    step_function, unpack,
)


def blend_schedule(cfg, update, batch_seed, device):
    progress = (update - 1) / max(1, cfg.updates - 1)
    rng = torch.Generator(device=device).manual_seed(batch_seed + 1001)
    ranks = torch.randperm(cfg.batch // 2, device=device, generator=rng)
    n_mixed = round((cfg.batch // 2) * cfg.assisted)
    mixed = ranks < n_mixed
    alpha = cfg.mix_end + (0.97 - cfg.mix_end) * (1 - progress) ** 2
    anchor = ranks < round(n_mixed * cfg.anchor_fraction)
    raw_mix = torch.where(anchor, 1.0, alpha * mixed)
    return raw_mix.repeat(2).expand(cfg.horizon, -1)


def teacher_weight(cfg, progress):
    return cfg.teacher_floor + (1 - cfg.teacher_floor) * (1 - progress) ** 2


def approach_weight(state, scene):
    ready = ~scene.low_battery | state.charged
    return ready * ((state.x - 3.30) / 0.55).clamp(0, 1) * ((4.68 - state.x) / 0.20).clamp(0, 1)


def priorities(learner, scene, cfg):
    gap, _, in_row = clearance(learner, scene)
    near = in_row * ((0.12 - gap) / 0.10).clamp(0, 3)
    needs_dock = scene.low_battery & ~learner.charged & (learner.x > 1.25)
    departing = scene.low_battery & learner.charged & (learner.x < 4.35)
    choosing = (learner.x > 10.12) & ~learner.success
    return (1 + cfg.near_boost * near + cfg.dock_boost * (needs_dock | departing)
            + cfg.entry_boost * approach_weight(learner, scene)
            + cfg.branch_boost * choosing), in_row


def safety_navigation(old, learner, guide, scene, t, cfg, live):
    gap, _, row = clearance(learner, scene)
    risk = ((cfg.margin - gap).relu() / 0.12).square()
    error = (learner.y - scene.row_y) / 0.18
    heading = learner.heading.sin() / 0.35
    risk = risk + row * (cfg.center * error.square() + 0.07 * heading.square()
                         + 0.018 * (learner.omega - old.omega).square())
    if cfg.entry_safety:
        lead = (4.60 - learner.x).clamp(0.08, 0.65)
        projected_y = learner.y + lead * learner.heading.sin()
        approach = ((projected_y - scene.row_y) / 0.10).square() + 0.16 * heading.square()
        risk = risk + cfg.entry_safety * approach_weight(learner, scene) * approach
    goal = env.selected_target(scene, t)
    final = torch.sigmoid((t - 123) / 12) * (guide.x > 10.25)
    approaching = (guide.x > 10.25) & (old.x > 9.7)
    needs_dock = scene.low_battery & ~old.charged
    dock_near = ((learner.x - scene.charger[:, 0]).square()
                 + (learner.y - scene.charger[:, 1]).square() + 1e-8).sqrt()
    dock_slow = torch.sigmoid((0.28 - dock_near) / 0.045)
    at_goal = guide.success
    guide_row = (guide.x > 3.6) & (guide.x < 10.24)
    position = (0.10 * smooth((learner.x - guide.x) / 0.70)
                + (0.09 + 0.18 * guide_row) * smooth((learner.y - guide.y) / 0.20)
                + 0.10 * smooth((learner.v - guide.v) / 0.40))
    goal_error = smooth((learner.x - goal[:, 0]) / 0.55) + smooth((learner.y - goal[:, 1]) / 0.35)
    dock = (smooth((learner.x - scene.charger[:, 0]) / 0.33)
            + smooth((learner.y - scene.charger[:, 1]) / 0.23))
    brake = smooth(learner.v / 0.23) + 0.22 * smooth(learner.omega / 0.55)
    navigation = (position + (0.35 * final + 0.32 * approaching) * goal_error
                  + 0.20 * at_goal * brake
                  + cfg.dock_loss * needs_dock * (guide.x > 1.55) * (dock + dock_slow * brake))
    return (risk * live).mean(), (navigation * live).mean()


def memory_loss(model, probe, memory, scene, state, t, cfg, live):
    side = scene.query ^ scene.cue_swap
    known = t >= 12
    if scene.rule_switch:
        side = side ^ (t >= scene.rule_step)
        visible = torch.maximum(scene.rule_step, scene.blackout_end)
        known = known & ((t < scene.rule_step) | (t >= visible + 3))
    target = torch.stack((side, scene.low_battery & ~state.charged,
                          scene.low_battery & state.charged & ~state.depart,
                          scene.cue_swap), -1)
    logits = probe_logits(model, probe, memory)
    error = F.binary_cross_entropy_with_logits(logits[:, :4], target.float(), reduction="none")
    side_weight = known * (1 + cfg.late_boost * (t >= 65) + cfg.cue_boost * (t < 31))
    loss = ((error[:, 0] * side_weight + 0.42 * error[:, 1] + 0.32 * error[:, 2]
             + 0.22 * error[:, 3]) * live).mean()
    if cfg.pose_aux:
        ready = ~scene.low_battery | state.charged
        wants_charge = scene.low_battery & ~state.charged
        dock_x, dock_y = scene.charger.unbind(-1)
        target_pose = torch.stack((state.x / 4, (state.y - scene.row_y) / 0.40,
                                   (dock_x - state.x) / 2, (dock_y - state.y) / 0.50), -1)
        mask = torch.stack((torch.ones_like(ready), ready & (state.x < 10.1),
                            wants_charge, wants_charge), -1)
        loss = loss + cfg.pose_aux * (smooth(logits[:, 4:] - target_pose.detach()) * mask * live[:, None]).mean()
    return loss, ((logits[:, 0] > 0) == side).float().mean()


def paired_turn(action, expert, learner, live):
    half = len(action) // 2
    difference = (action - expert).diff(dim=-1).squeeze(-1)
    x = learner.x.detach()
    on_branch = (x > 10.26) & (x < 11.18) & ~learner.success & live
    simultaneous = on_branch[:half] & on_branch[half:]
    error = smooth((difference[:half] - difference[half:]) / 0.21)
    return (error * simultaneous).sum() / simultaneous.sum().clamp_min(4)


def realized_motion(learner, action, scene, t):
    tracks = torch.stack((learner.left, learner.right), -1)
    desired_change = (action.clamp(-1, 1) * env.MAX_SPEED - tracks) * 0.52
    tracks = tracks + desired_change.clamp(-env.MAX_ACCEL * env.DT, env.MAX_ACCEL * env.DT)
    left, right = tracks.unbind(-1)
    grip = env.ground_grip(learner, scene)
    left = left * grip * env.effective_left_drag(scene, t)
    right = right * grip
    return (left + right) * 0.5, ((right - left) / env.TRACK_GAUGE_M).clamp(-4, 4)


class Objective:
    def __init__(self, model, probe, protocol, shift=None):
        self.model, self.probe, self.protocol = model, probe, protocol
        self.shift = shift
        if protocol.compile_physics:
            options = {"triton.cudagraphs": False}
            self.guide_advance = torch.compile(env.step, fullgraph=True, dynamic=False, options=options)
            self.teacher = torch.compile(env.teacher_action, fullgraph=True, dynamic=False, options=options)
        else:
            self.guide_advance, self.teacher = env.step, env.teacher_action

    def initial(self, scene):
        state = env.reset(scene)
        return pack(state, state, self.model.initial_state(len(state.x)))

    def __call__(self, carry, scene, tick, length, mix, progress):
        learner, guide, memory = unpack(carry)
        model, cfg = self.model, self.protocol
        totals = learner.x.new_zeros(8)
        usage = learner.x.new_zeros(getattr(model, "M", 1))
        policy = step_function(model)
        cohort = (torch.arange(len(learner.x), device=learner.x.device) % (len(learner.x) // 2)) % 4
        imitation_weight = teacher_weight(cfg, progress)
        physical_weight = cfg.physics_initial + (1 - cfg.physics_initial) * progress
        obs = env.observe(learner, scene, tick)
        for i in range(length):
            t = tick + i
            if self.shift:
                live = t >= (scene.rule_step if self.shift == "rule" else scene.fault_step)
            else:
                live = torch.ones_like(learner.success)
            obs = obs.detach() + cfg.sensor_grad * (obs - obs.detach())
            output, memory = policy(obs, memory)
            action = output["action"]
            with torch.no_grad():
                expert = self.teacher(learner, scene, t)
                guide = self.guide_advance(guide, self.teacher(guide, scene, t), scene, t)
                weight, in_row = priorities(learner, scene, cfg)
            imitation = imitation_loss(action, expert, weight * live, cfg)
            if cfg.paired_turn:
                imitation = imitation + cfg.paired_turn * paired_turn(action, expert, learner, live)
            if cfg.local_tracking:
                with torch.no_grad():
                    target_v, target_yaw = realized_motion(learner, expert, scene, t)
                actual_v, actual_yaw = realized_motion(learner, action, scene, t)
                tracking = (smooth((actual_yaw - target_yaw) / 0.25)
                            + 0.55 * smooth((actual_v - target_v) / 0.30))
                imitation = imitation + cfg.local_tracking * (tracking * (0.35 + in_row) * live).mean()
            active_cohort = torch.where(mix[i] == 1, 0, cohort)
            control = guided_control(action, expert, mix[i], learner, scene, active_cohort, cfg.phase_assist)
            next_learner = env.step(learner, control, scene, t)
            if torch.is_grad_enabled():
                for key in STATE_FIELDS:
                    value = getattr(next_learner, key)
                    if value.requires_grad:
                        value.register_hook(self.limit_physics)
            safety, navigation = safety_navigation(learner, next_learner, guide, scene, t, cfg, live)
            memory_term, correct = memory_loss(model, self.probe, memory, scene, next_learner, t, cfg, live)
            future_obs = env.observe(next_learner, scene, t + 1)
            prediction = (F.smooth_l1_loss(output["pred_obs"], future_obs.detach(), beta=0.1, reduction="none")
                          .mean(-1).mul(live).mean())
            routing, active = routing_terms(model, output, cfg, obs)
            usage = usage + active
            loss = (imitation_weight * imitation + cfg.auxiliary * memory_term
                    + cfg.prediction * prediction + routing * live.float().mean()
                    + physical_weight * (cfg.safety * safety + cfg.navigation * navigation))
            totals = totals + torch.stack((loss, imitation.detach(), safety.detach(), navigation.detach(),
                                           memory_term.detach(), prediction.detach(), routing.detach(),
                                           correct.detach()))
            learner = next_learner
            obs = future_obs
        return pack(learner, guide, memory), totals / length, usage / length

    def limit_physics(self, gradient):
        return self.protocol.physics_carry * gradient.clamp(-0.10, 0.10)
