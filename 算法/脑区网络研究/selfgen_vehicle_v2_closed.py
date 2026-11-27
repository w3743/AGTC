"""Differentiable short closed-loop segments initialized from DAgger states."""

import argparse
import copy
import math
from dataclasses import fields
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils._pytree import tree_map

import selfgen_vehicle_env as env
import selfgen_vehicle_study as v1


SHARED_SCENE = {"camera_colors", "camera_centers", "lidar_angles", "wall_sides"}


def gather(trace, tick, size, rng):
    observations = trace["observations"]
    rows = torch.randint(len(observations), (size,), device=observations.device, generator=rng)
    original = trace["scene"]
    scenario = v1.modify(original, **{
        f.name: x[rows]
        for f in fields(original)
        if f.name not in SHARED_SCENE and torch.is_tensor(x := getattr(original, f.name)) and x.ndim
    })
    state = env.State(*(tensor[tick, rows] for tensor in trace["history"]))
    return observations[rows, :tick], state, scenario


def huber(error):
    return F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.3, reduction="none")


def pose_cost(learner, guide, scene):
    in_row = (guide.x > 4.4) & (guide.x < 10.15)
    theta = learner.heading
    half_width = env.HALF_WIDTH_M * theta.cos().abs() + env.HALF_LENGTH_M * theta.sin().abs()
    wall = in_row * ((learner.y - scene.row_y).abs() + half_width + 0.012 - scene.half_row_width).clamp_min(0)
    diff_x = scene.obstacles[..., 0] - learner.x[:, None]
    diff_y = scene.obstacles[..., 1] - learner.y[:, None]
    along = diff_x * theta[:, None].cos() + diff_y * theta[:, None].sin()
    across = -diff_x * theta[:, None].sin() + diff_y * theta[:, None].cos()
    distance = (
        (along.abs() - env.HALF_LENGTH_M).clamp_min(0).square()
        + (across.abs() - env.HALF_WIDTH_M).clamp_min(0).square() + 1e-6
    ).sqrt()
    obstacle = (scene.obstacles[..., 2] + 0.012 - distance).clamp_min(0).amax(-1)
    heading_error = torch.sin(theta - guide.heading)
    return (
        0.18 * huber((learner.x - guide.x) / 0.30)
        + (0.25 + 0.40 * in_row) * huber((learner.y - guide.y) / 0.12)
        + 0.08 * huber(heading_error / 0.20)
        + 0.15 * huber((learner.v - guide.v) / 0.30)
        + 0.40 * huber(wall / 0.08) + 0.40 * huber(obstacle / 0.08)
    )


def closed_objective(model, start, memory, scene, first_tick, horizon):
    learner = guide = start
    total = start.x.new_zeros(())
    usable = torch.where((start.x > -0.6) & (start.x < 14.1) & (start.y.abs() < 1.8), 1.0, 0.12)
    denominator = usable.sum().clamp_min(1)
    for step in range(horizon):
        tick = first_tick + step
        obs = env.observe(learner, scene, tick)
        out, memory = model.step(obs, memory)
        ctrl = out["action"]
        with torch.no_grad():
            teacher = env.teacher_action(learner, scene, tick)
            guide = env.step(guide, env.teacher_action(guide, scene, tick), scene, tick)
        learner = env.step(learner, ctrl, scene, tick)
        direct = huber((ctrl - teacher) / 0.10).mean(-1)
        total = total + ((0.12 * direct + pose_cost(learner, guide, scene)) * usable).sum() / denominator
    return total / horizon


def clone_tensor(value):
    return value.clone() if torch.is_tensor(value) else value


def copy_struct(target, source):
    for f in fields(target):
        before, after = getattr(target, f.name), getattr(source, f.name)
        if torch.is_tensor(before):
            before.copy_(after)
        elif before != after:
            raise ValueError(f"Captured non-tensor field changed: {f.name}")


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


class ClosedLoop:
    def __init__(self, model, horizon, use_graph):
        self.model = model
        self.horizon = horizon
        self.use_graph = use_graph
        self.closed_graph = None
        self.prefix_graph = None

    @torch.no_grad()
    def prefix(self, obs):
        model = self.model
        initial = model.initial_state(obs.shape[0])
        if obs.shape[1] == 0:
            return initial
        if not self.use_graph:
            return model(obs, initial)[1]
        if self.prefix_graph is None:
            self.prefix_x = obs[:, :8].clone()
            self.prefix_memory = tree_map(torch.clone, initial)
            self.prefix_graph, self.prefix_out = capture(
                lambda: model(self.prefix_x, self.prefix_memory)[1],
            )
        v1.static_copy(self.prefix_memory, initial)
        for tick in range(0, obs.shape[1], 8):
            self.prefix_x.copy_(obs[:, tick:tick + 8])
            self.prefix_graph.replay()
            v1.static_copy(self.prefix_memory, self.prefix_out)
        return self.prefix_memory

    def backward(self, obs, start, scene, tick):
        memory = self.prefix(obs)
        position = start.x.new_tensor(tick, dtype=torch.long)
        model = self.model

        def eager(state, initial, scenario, first):
            model.zero_grad(set_to_none=True)
            loss = closed_objective(model, state, initial, scenario, first, self.horizon)
            loss.backward()
            return loss.detach()

        if not self.use_graph:
            return eager(start, memory, scene, position)
        if self.closed_graph is None:
            self.scene = v1.move_scenario(scene, clone_tensor)
            self.start = v1.move_scenario(start, torch.clone)
            self.position = position.clone()
            self.memory = tree_map(torch.clone, memory)
            self.closed_graph, self.closed_loss = capture(
                lambda: eager(self.start, self.memory, self.scene, self.position)
            )
            self.grads = {param: param.grad for param in model.parameters()}
        copy_struct(self.scene, scene)
        copy_struct(self.start, start)
        v1.static_copy(self.memory, memory)
        self.position.copy_(position)
        for parameter, gradient in self.grads.items():
            parameter.grad = gradient
        self.closed_graph.replay()
        return self.closed_loss


class CueRehearsal:
    """Full teacher prefixes with counterbalanced cue assignments."""

    def __init__(self, model, graph, coefficient, factorized=False):
        self.model, self.use_graph, self.coefficient = model, graph, coefficient
        self.factorized = factorized
        self.graph = None

    def backward(self, observations, actions, concepts):
        def eager(x, y, target):
            self.model.zero_grad(set_to_none=True)
            output, _ = self.model(x[:, :-1])
            latent = output["embedding"]

            def classify(logit, column):
                return F.binary_cross_entropy_with_logits(logit, target[:, column, None].expand_as(logit))

            decision = classify(latent[:, 12:, 0], 0)
            cloning, _, _ = v1.controls_loss(output, x, y)
            if self.factorized:
                decision += 0.40 * classify(latent[:, :8, 1], 1)
                decision += 0.40 * classify(latent[:, 9:15, 2], 2)
                decision += 0.12 * (classify(latent[:, 16:, 1], 1) + classify(latent[:, 16:, 2], 2))
                first, second = y.chunk(2)
                different = (first - second).abs().amax(-1) > 0.025
                divergence = different.cumsum(-1)
                early_choice = ((divergence >= 1) & (divergence <= 6)).repeat(2, 1)
                control = F.smooth_l1_loss(output["action"], y, beta=0.10, reduction="none").mean(-1)
                cloning += 0.65 * (control * early_choice).sum() / early_choice.sum().clamp_min(1)
            (cloning + self.coefficient * decision).backward()
            return decision.detach()

        if not self.use_graph:
            return eager(observations, actions, concepts)
        if self.graph is None:
            self.inputs = observations.clone(), actions.clone(), concepts.clone()
            self.graph, self.result = capture(lambda: eager(*self.inputs))
            self.grads = {param: param.grad for param in self.model.parameters()}
        for buffer, value in zip(self.inputs, (observations, actions, concepts), strict=True):
            buffer.copy_(value)
        for parameter, gradient in self.grads.items():
            parameter.grad = gradient
        self.graph.replay()
        return self.result


def refine(model, name, seed, device, rounds, updates, lr, base_hash, output, ema_decay=0.0, jitter=0.0,
           horizon=16, cue=0.0, factorized=False, cue_every=10):
    from selfgen_vehicle_v2_study import (
        DEVELOPMENT_SEED, collect, evaluate, save,
    )

    graph = str(device).startswith("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0, fused=graph)
    runner = ClosedLoop(model, horizon, graph)
    batch, collection = 36, 384
    scene = v1.one_scenario(collection * 3, 160, "train", device, seed + 117)
    scene = jitter_obstacles(scene, seed + 119, jitter)
    anchor = {}
    expert = collect(None, scene, 160, seed=seed + 13, mode="teacher", near_weight=0, graph=graph, trace=anchor)[0]
    if cue:
        flipped = v1.modify(scene, cue_swap=~scene.cue_swap)
        other_expert = collect(None, flipped, 160, seed=seed + 13, mode="teacher", near_weight=0, graph=graph)[0]
        def targets(current):
            return torch.stack((current.query ^ current.cue_swap, current.cue_swap, current.query), -1).float()

        concepts, flipped_concepts = targets(scene), targets(flipped)
        cue_runner = CueRehearsal(model, graph, cue, factorized)
    dev = v1.one_scenario(384, 256, "unseen", device, DEVELOPMENT_SEED)
    rng = torch.Generator(device=device).manual_seed(seed + 78)
    phases_rng = torch.Generator().manual_seed(seed + 77)
    mean_model = copy.deepcopy(model).eval() if ema_decay else None
    if mean_model is not None:
        mean_model.requires_grad_(False)
        mean_parameters, parameters = list(mean_model.parameters()), list(model.parameters())
    configur = {"seed": 0, "model": name, "source_checkpoint_sha256": base_hash,
                 "horizon": horizon, "batch": batch, "lr": lr, "ema_decay": ema_decay,
                 "train_obstacle_jitter_m": jitter, "cue_rehearsal_weight": cue, "cue_every": cue_every,
                 "factorized_cue": factorized, "mode": "exploratory continuation"}
    curve = []
    best = -1
    optimizer_steps = 0
    for episode in range(rounds):
        model.eval()
        traces = [anchor]
        for index, mode in enumerate(("mixed", "policy")):
            round_seed = seed + 59 * episode + 7 * index
            scene = v1.one_scenario(collection, 160, "train", device, round_seed)
            scene = jitter_obstacles(scene, round_seed + 2, jitter)
            trace = {}
            collect(model, scene, 160, seed=round_seed + 3, mode=mode, near_weight=0, graph=graph, trace=trace)
            traces.append(trace)
        slots = (160 - horizon) // 8 + 1
        phases = torch.randperm(slots * math.ceil(updates / slots), generator=phases_rng).tolist()[:updates]
        model.train()
        loss_sum = torch.zeros((), device=device)
        cue_sum = torch.zeros_like(loss_sum)
        cue_steps = 0
        for position, phase in enumerate(phases):
            tick = 8 * (phase % slots)
            trace = traces[(0, 0, 1, 2)[(position + episode) % 4]]
            prefix, state, scene = gather(trace, tick, batch, rng)
            loss = runner.backward(prefix, state, scene, tick)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            if cue and position % cue_every == 0:
                rows = torch.randint(len(concepts), (8,), generator=rng, device=device)
                cue_x = torch.cat((expert[0][rows, :145], other_expert[0][rows, :145]))
                cue_y = torch.cat((expert[1][rows, :144], other_expert[1][rows, :144]))
                cue_label = torch.cat((concepts[rows], flipped_concepts[rows]))
                cue_sum += cue_runner.backward(cue_x, cue_y, cue_label)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                cue_steps += 1
            if mean_model is not None:
                with torch.no_grad():
                    torch._foreach_lerp_(mean_parameters, parameters, 1 - ema_decay)
            loss_sum += loss.detach()
        mean_loss = float(loss_sum / updates)
        if not math.isfinite(mean_loss):
            raise FloatingPointError(f"Nonfinite closed-loop loss: {mean_loss}")
        _, live_metrics, _ = evaluate(model, dev, 256)
        saved_model = mean_model if mean_model is not None else model
        metrics = evaluate(mean_model, dev, 256)[1] if mean_model is not None else live_metrics
        curve.append({"round": episode + 1, "development_unseen_256": metrics,
                      "live_development_unseen_256": live_metrics, "closed_loss": mean_loss,
                      "cue_loss": float(cue_sum / cue_steps) if cue_steps else None})
        optimizer_steps += updates + cue_steps
        curve[-1]["optimizer_steps"] = optimizer_steps
        configur["complete"] = episode + 1 == rounds
        save(output, saved_model, configur, optimizer_steps, curve)
        if metrics["safe_arrival"]["rate"] > best:
            best = metrics["safe_arrival"]["rate"]
            save(output.with_stem(output.stem + "_best"), saved_model, configur, optimizer_steps, curve)
        print(f"closed-loop round {episode + 1}/{rounds}: {metrics['safe_arrival']}, "
              f"clear={metrics['no_collision']['rate']:.3f}, arrival={metrics['arrival']['rate']:.3f}, "
              f"loss={mean_loss:.4f}", flush=True)


def jitter_obstacles(scene, seed, size):
    if size == 0:
        return scene
    generator = torch.Generator(device=scene.obstacles.device).manual_seed(seed)
    obstacles = scene.obstacles.clone()
    offsets = 2 * torch.rand(obstacles.shape[:-1], device=obstacles.device, generator=generator) - 1
    obstacles[..., 0].add_(size * offsets)
    return v1.modify(scene, obstacles=obstacles)


def main():
    from selfgen_vehicle_v2_study import RUN, digest, load_model, read

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--label", default="closed1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.00012)
    parser.add_argument("--ema", type=float, default=0.0)
    parser.add_argument("--jitter", type=float, default=0.0)
    parser.add_argument("--horizon", type=int, choices=(16, 24, 32), default=16)
    parser.add_argument("--cue", type=float, default=0.0)
    parser.add_argument("--factorized-cue", action="store_true")
    parser.add_argument("--cue-every", type=int, default=10)
    args = parser.parse_args()
    if args.cue_every < 1:
        parser.error("--cue-every must be positive")
    torch.set_num_threads(2)
    cfg = read(args.source.with_suffix(".json"))["config"]
    if cfg["seed"] != 0:
        raise ValueError("This exploratory continuation uses seed 0 pilot checkpoints")
    model = load_model(args.source, args.device)
    name = cfg["model"]
    refine(model, name, 705_691, args.device, args.rounds, args.updates, args.lr, digest(args.source),
           RUN / f"{args.label}_{name}_s0.pt", args.ema, args.jitter, args.horizon, args.cue,
           args.factorized_cue, args.cue_every)


if __name__ == "__main__":
    main()
