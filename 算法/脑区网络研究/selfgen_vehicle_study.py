"""Paired SelfGen-FreeTopo vehicle training, closed-loop evaluation and interventions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import time
from collections import defaultdict
from dataclasses import fields, is_dataclass, replace
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils._pytree import tree_map

import selfgen_vehicle_env as env
from selfgen_vehicle_model import build_model


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "selfgen_vehicle_v1"
MODELS = ("selfgen_freetopo", "static_freetopo", "mamba_stable", "causal_transformer")
TRAIN, EVAL, LONG = 160, 256, 384
METRICS = {
    "arrival": ("reached", None),
    "normal_arrival": ("reached", "normal"),
    "occlusion_arrival": ("reached", "occluded"),
    "during_occlusion_arrival": ("reached_during_occlusion", "occluded"),
    "fault_arrival": ("post_fault_arrived", "faulted"),
    "fault_episode_arrival": ("reached", "faulted"),
    "low_docked": ("docked", "low"),
    "low_charge": ("charged", "low"),
    "charged_departure": ("departed", "low_charged"),
    "charged_resume": ("resumed", "low_charged"),
    "low_resume": ("resumed", "low"),
    "no_collision": ("safe", None),
    "safe_arrival": ("safe_reached", None),
}
SKILLS = ("no_collision", "during_occlusion_arrival", "low_charge", "fault_arrival")
USE_EVAL_GRAPH = True
EVAL_GRAPH_ERRORS = set()


def json_write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tag(name, seed):
    return f"selfgen_vehicle_{name}_s{seed}"


def make_model(name):
    capacity = {"modules": 32, "width": 96} if name in MODELS[:2] else {}
    return build_model(name, sum(env.OBS_GROUPS.values()), group_sizes=env.OBS_GROUPS, action_dim=2, **capacity)


def modify(obj, **changes):
    return replace(obj, **changes) if is_dataclass(obj) else obj._replace(**changes)


def move_scenario(scene, fn):
    if is_dataclass(scene):
        return modify(scene, **{field.name: fn(getattr(scene, field.name)) for field in fields(scene)})
    return type(scene)(*(fn(value) for value in scene))


def to_batch(scene, repeats):
    unbatched = {"camera_colors", "camera_centers", "lidar_angles", "wall_sides"}

    def repeat(value):
        if not torch.is_tensor(value) or value.ndim == 0:
            return value
        return value.repeat((repeats,) + (1,) * (value.ndim - 1))

    return modify(scene, **{
        field.name: repeat(getattr(scene, field.name))
        for field in fields(scene) if field.name not in unbatched
    })


def one_scenario(batch, length, split, device, seed, shift=None):
    scenario = env.sample_scenario(batch, length, split=split, device=device, seed=seed)
    if shift == "fault":
        scenario = modify(scenario, fault_strength=0.34, has_fault=torch.ones_like(scenario.has_fault))
    if shift == "rule":
        scenario = modify(scenario, rule_switch=True, rule_step=torch.maximum(scenario.rule_step, scenario.blackout_end))
    return scenario


@torch.no_grad()
def teacher_batch(scene, steps, seed, noise_amount):
    state = env.reset(scene)
    first = env.observe(state, scene, 0)
    device = first.device
    generator = torch.Generator(device=device).manual_seed(seed)
    batch = first.shape[0]
    noise = torch.randn(steps, batch, 2, device=device, generator=generator)
    strength = torch.rand(batch, 1, device=device, generator=generator) * noise_amount
    disturbance = torch.zeros_like(noise[0])
    observations, actions = [], []
    for t in range(steps):
        x = env.observe(state, scene, t)
        action = env.teacher_action(state, scene, t)
        disturbance = 0.78 * disturbance + 0.48 * noise[t]
        observations.append(x)
        actions.append(action)
        state = env.step(state, (action + strength * disturbance).clamp(-1, 1), scene, t)
    observations.append(env.observe(state, scene, steps))
    return torch.stack(observations, dim=1), torch.stack(actions, dim=1), raw_metrics(state, scene)


@torch.inference_mode()
def recovery_batch(model, scene, steps, seed):
    """Collect common state corrections from a frozen pilot's visited states."""
    state = move_scenario(env.reset(scene), lambda value: value.clone())
    device, batch = state.x.device, state.x.shape[0]
    memory = model.initial_state(batch)
    generator = torch.Generator(device=device).manual_seed(seed)
    # Stateful blocks create coherent drifts while preserving expert data in
    # the initial sign/command acquisition period.
    pilot_mix = (torch.rand((steps // 8 + 1, batch), device=device, generator=generator) * 0.79 + 0.12)
    pilot_mix = pilot_mix.repeat_interleave(8, dim=0)[:steps].contiguous()
    pilot_mix[:15] = 0
    obs = state.x.new_empty((steps + 1, batch, env.OBS_DIM))
    action = state.x.new_empty((steps, batch, 2))
    t = state.x.new_zeros((), dtype=torch.long)

    def calculate():
        x = env.observe(state, scene, t)
        target = env.teacher_action(state, scene, t)
        output, next_memory = model.step(x, memory)
        index = t.view(1)
        mixture = pilot_mix.index_select(0, index).squeeze(0).unsqueeze(-1)
        control = target.lerp(output["action"], mixture)
        next_state = env.step(state, control, scene, t)
        return x, target, index, next_state, next_memory

    def iteration():
        x, target, index, next_state, next_memory = calculate()
        obs.index_copy_(0, index, x.unsqueeze(0))
        action.index_copy_(0, index, target.unsqueeze(0))
        for field in fields(state):
            getattr(state, field.name).copy_(getattr(next_state, field.name))
        static_copy(memory, next_memory)
        t.add_(1)

    if state.x.is_cuda:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            calculate()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            iteration()
        for _ in range(steps):
            graph.replay()
    else:
        for _ in range(steps):
            iteration()
    obs[-1].copy_(env.observe(state, scene, steps))
    return obs.transpose(0, 1), action.transpose(0, 1), raw_metrics(state, scene)


def build_recovery(args):
    path = RUN / f"selfgen_vehicle_recovery_s{args.seed}.pt"
    if path.exists() and not args.force:
        raise FileExistsError(f"{path} exists")
    pilots = (
        load_model("mamba_stable", 0, args.suffix, args.device),
        load_model("causal_transformer", 0, args.suffix, args.device),
    )
    source_ckpts = [RUN / f"{tag(name, 0)}{args.suffix}.pt" for name in MODELS[2:]]
    x_list, y_list = [], []
    events = defaultdict(list)
    start = time.perf_counter()
    for begin in range(0, args.episodes, args.data_batch):
        size = min(args.data_batch, args.episodes - begin)
        seed = 1_413_007 + 100_003 * args.seed + begin
        pilot = pilots[(begin // args.data_batch) % len(pilots)]
        scene = one_scenario(size, TRAIN, "train", args.device, seed)
        x, y, raw = recovery_batch(pilot, scene, TRAIN, seed + 19)
        x_list.append(x.cpu().to(torch.float16))
        y_list.append(y.cpu().to(torch.float16))
        for key, value in raw.items():
            events[key].append(value.cpu())
    temporary = path.with_suffix(".pt.tmp")
    torch.save({
        "obs": torch.cat(x_list), "action": torch.cat(y_list), "seed": args.seed, "length": TRAIN,
    }, temporary)
    temporary.replace(path)
    result = {
        "episodes": args.episodes, "steps": TRAIN, "seconds": time.perf_counter() - start,
        "sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest(),
        "pilots": {source.name: hashlib.file_digest(source.open("rb"), "sha256").hexdigest()
                   for source in source_ckpts},
        "mixed_rollout": summarize({k: torch.cat(v) for k, v in events.items()}),
    }
    json_write(path.with_suffix(".json"), result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def build_data(args):
    RUN.mkdir(parents=True, exist_ok=True)
    path = RUN / f"selfgen_vehicle_data_s{args.seed}.pt"
    if path.exists() and not args.force:
        raise FileExistsError(f"{path} exists. Pass --force to regenerate the paired corpus.")
    x_list, action_list = [], []
    oracle = defaultdict(list)
    start = time.perf_counter()
    # The less perturbed half preserves clean trajectories. The rest provide
    # common correction examples without sampling any policy's rollouts.
    for begin in range(0, args.episodes, args.data_batch):
        size = min(args.data_batch, args.episodes - begin)
        seed = 30_000 + 100_003 * args.seed + begin
        scene = one_scenario(size, TRAIN, "train", args.device, seed)
        scale = (0.0, 0.09, 0.22, 0.34)[(begin // args.data_batch) % 4]
        x, action, raw = teacher_batch(scene, TRAIN, seed + 19, scale)
        x_list.append(x.cpu().to(torch.float16))
        action_list.append(action.cpu().to(torch.float16))
        for metric, values in raw.items():
            oracle[metric].append(values.cpu())
    obs, act = torch.cat(x_list), torch.cat(action_list)
    temporary = path.with_suffix(".pt.tmp")
    torch.save({"obs": obs, "action": act, "seed": args.seed, "length": TRAIN}, temporary)
    temporary.replace(path)
    result = {
        "episodes": args.episodes,
        "steps": TRAIN,
        "seconds": time.perf_counter() - start,
        "sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest(),
        "teacher": summarize({k: torch.cat(v) for k, v in oracle.items()}),
    }
    json_write(path.with_suffix(".json"), result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def controls_loss(result, x, y, weights=None):
    # SmoothL1 retains signal on rare high-turn corrections.
    error = result["action"] - y
    movement = 1 + 0.6 * y.abs().amax(dim=-1)
    match = F.smooth_l1_loss(result["action"], y, beta=0.12, reduction="none")
    turn_error = 0.5 * (error[..., 1] - error[..., 0])
    if weights is None:
        turn = F.smooth_l1_loss(turn_error, torch.zeros_like(turn_error), beta=0.08)
        prediction = (match.mean(dim=-1) * movement).mean() + 0.65 * turn
        world = F.smooth_l1_loss(result["pred_obs"], x[:, 1:], beta=0.2)
    else:
        count = weights.sum().clamp_min(1)
        turn = F.smooth_l1_loss(turn_error, torch.zeros_like(turn_error), beta=0.08, reduction="none")
        prediction = ((match.mean(dim=-1) * movement + 0.65 * turn) * weights).sum() / count
        raw_world = F.smooth_l1_loss(result["pred_obs"], x[:, 1:], beta=0.2, reduction="none")
        world = (raw_world.mean(dim=-1) * weights).sum() / count
    regularizer = 0.0
    if "group_route" in result:
        gate = result["group_route"]
        entropy = -(gate * gate.clamp_min(1e-8).log()).sum(dim=-1)
        route = result["route"].detach()
        if weights is not None:
            route = route * weights[..., None]
        regularizer = 0.002 * (entropy * route).sum() / route.sum().clamp_min(1)
    return prediction + 0.20 * world + regularizer, prediction.detach(), world.detach()


def detached(state):
    return tree_map(lambda v: v.detach() if torch.is_tensor(v) else v, state)


def static_copy(dst, src):
    def copy_value(a, b):
        if torch.is_tensor(a) and a.data_ptr() != b.data_ptr():
            a.copy_(b)
        elif not torch.is_tensor(a) and a != b:
            raise ValueError(f"State value {a!r} changes across chunks to {b!r}")
        return a

    tree_map(copy_value, dst, src)


class TrainChunk:
    def __init__(self, model, x, y, state, graph, weights=None):
        self.model = model
        self.graph = None
        self.graph_error = None
        if graph and x.is_cuda:
            self.x, self.y = x.clone(), y.clone()
            self.weights = weights.clone() if weights is not None else None
            self.state = tree_map(lambda v: v.clone() if torch.is_tensor(v) else v, state)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            try:
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self.eager(self.x, self.y, self.state, self.weights)
                torch.cuda.current_stream().wait_stream(stream)
                model.zero_grad(set_to_none=True)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.result = self.eager(self.x, self.y, self.state, self.weights)
            except (RuntimeError, ValueError) as exc:
                self.graph = None
                self.graph_error = str(exc)
                model.zero_grad(set_to_none=True)
                print(f"CUDA Graph unavailable, using eager: {exc}", flush=True)

    def eager(self, x, y, state, weights=None):
        self.model.zero_grad(set_to_none=True)
        output, state = self.model(x[:, :-1], state)
        loss, imitation, world = controls_loss(output, x, y, weights)
        loss.backward()
        return detached(state), imitation, world

    def __call__(self, x, y, state, weights=None):
        if self.graph is None:
            return self.eager(x, y, state, weights)
        with torch.no_grad():
            self.x.copy_(x)
            self.y.copy_(y)
            static_copy(self.state, state)
            if self.weights is not None:
                self.weights.copy_(weights)
        self.graph.replay()
        return self.result


def observation_order(size, batch, updates, seed):
    generator = torch.Generator().manual_seed(777_013 + seed)
    # Identical order per seed, including curriculum within each minibatch.
    return torch.randint(size, (updates, batch), generator=generator)


def recovery_order(size, recovery_size, batch, updates, seed):
    generator = torch.Generator().manual_seed(2_430_011 + seed)
    native = torch.randint(size, (updates, batch - batch // 2), generator=generator)
    correction = size + torch.randint(recovery_size, (updates, batch // 2), generator=generator)
    return torch.cat((native, correction), dim=1)


def load_data(path, device):
    corpus = torch.load(path, map_location="cpu", weights_only=True)
    return corpus["obs"].to(device), corpus["action"].to(device)


def checkpoint_save(path, model, optimizer, records, update, config):
    temporary = path.with_suffix(".pt.tmp")
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "records": records,
        "update": update, "config": config,
    }, temporary)
    temporary.replace(path)


def run_train(args):
    if TRAIN % args.chunk:
        raise ValueError(f"--chunk must divide {TRAIN}")
    RUN.mkdir(parents=True, exist_ok=True)
    name = tag(args.model, args.seed) + args.suffix
    path = RUN / f"{name}.pt"
    if path.exists() and not (args.resume or args.force):
        raise FileExistsError(f"{path} exists")
    torch.manual_seed(9301 + args.seed)
    model = make_model(args.model).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.005, foreach=True)
    obs, action = load_data(RUN / f"selfgen_vehicle_data_s{args.seed}.pt", args.device)
    recovery_hash = None
    if args.recovery:
        recovery_path = RUN / f"selfgen_vehicle_recovery_s{args.seed}.pt"
        recovery_obs, recovery_action = load_data(recovery_path, args.device)
        rows = recovery_order(obs.shape[0], recovery_obs.shape[0], args.batch, args.updates, args.seed)
        obs = torch.cat((obs, recovery_obs))
        action = torch.cat((action, recovery_action))
        del recovery_obs, recovery_action
        recovery_hash = json_read(recovery_path.with_suffix(".json"))["sha256"]
    else:
        rows = observation_order(obs.shape[0], args.batch, args.updates, args.seed)
    config = {
        "model": args.model, "seed": args.seed, "batch": args.batch, "updates": args.updates,
        "chunk": args.chunk, "lr": args.lr, "rewire_every": args.rewire_every,
        "rewire_fraction": args.rewire_fraction, "graph_requested": args.graph,
        "sample_sha256": hashlib.sha256(rows.numpy().tobytes()).hexdigest(),
        "corpus_sha256": json_read(RUN / f"selfgen_vehicle_data_s{args.seed}.json")["sha256"],
        "recovery_sha256": recovery_hash,
        "torch": str(torch.__version__), "device": args.device,
        "parameters": sum(p.numel() for p in model.parameters()),
        "modules": getattr(model, "M", None), "width": getattr(model, "width", None),
        "sparse_recurrent_vjp": ("rms_eps_0.36_gain_0.5_route_0.25_carry_l2_0.05_feedback_0.1"
                                 if args.model in MODELS[:2] else None),
    }
    rows = rows.to(args.device)
    first_update, records = 0, []
    initial_structure = snapshot(model)
    if args.resume:
        saved = torch.load(path, map_location=args.device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        first_update, records = saved["update"], saved["records"]
        initial_structure = saved["config"]["initial_structure"]
        for key in (
            "model", "seed", "batch", "chunk", "corpus_sha256", "recovery_sha256",
            "lr", "rewire_every", "rewire_fraction",
        ):
            if saved["config"].get(key) != config[key]:
                raise ValueError(f"Resume setting changed: {key}")
    config["initial_structure"] = initial_structure
    model.train()
    timer = time.perf_counter()
    runner = None
    stat = torch.zeros(2, device=args.device)
    stat_updates = 0
    for update in range(first_update, args.updates):
        # Loading and minibatch sampling execute outside the captured graphs.
        x = obs[rows[update]].float()
        y = action[rows[update]].float()
        state = model.initial_state(args.batch)
        progress = update / max(args.updates - 1, 1)
        warmup = min((update + 1) / 12.0, 1.0)
        optimizer.param_groups[0]["lr"] = args.lr * warmup * (0.2 + 0.8 * (1 + math.cos(math.pi * progress)) / 2)
        grad_norm = None
        rewire = None
        for begin in range(0, TRAIN, args.chunk):
            end = begin + args.chunk
            block_x, block_y = x[:, begin:end + 1], y[:, begin:end]
            if runner is None:
                started = time.perf_counter()
                runner = TrainChunk(model, block_x, block_y, state, args.graph)
                config["graph_setup_seconds"] = time.perf_counter() - started
                config["graph_active"] = runner.graph is not None
                config["graph_error"] = runner.graph_error
            state, imitation, world = runner(block_x, block_y, state)
            stat += torch.stack((imitation, world))
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if (args.model == "selfgen_freetopo" and args.rewire_every > 0
                    and (update + 1) % args.rewire_every == 0 and end == TRAIN):
                rewire = model.rewire(optimizer, fraction=args.rewire_fraction)
        stat_updates += 1
        if update == first_update or (update + 1) % args.log_every == 0 or update + 1 == args.updates:
            mean = (stat / (stat_updates * (TRAIN // args.chunk))).tolist()
            records.append({
                "update": update + 1, "imitation": mean[0], "world": mean[1],
                "grad_norm": grad_norm.item(), "seconds": time.perf_counter() - timer, "rewire": rewire,
            })
            if not all(math.isfinite(value) for value in (*mean, records[-1]["grad_norm"])):
                raise FloatingPointError(f"Nonfinite training at update {update + 1}: {records[-1]}")
            stat.zero_()
            stat_updates = 0
            print(name, json.dumps(records[-1]), flush=True)
        if (update + 1) % args.save_every == 0 or update + 1 == args.updates:
            config["final_structure"] = snapshot(model)
            checkpoint_save(path, model, optimizer, records, update + 1, config)
            json_write(path.with_suffix(".json"), {"config": config, "curve": records})


def snapshot(model):
    if not hasattr(model, "structure_summary"):
        return None
    return model.structure_summary()


def raw_metrics(state, scene):
    raw = env.rollout_metrics(state, scene)
    raw.update({
        "safe": raw["collision_free"],
        "reached": raw["arrived"],
        "normal": raw["normal_battery"],
        "occluded": scene.blackout_end > scene.blackout_start,
        "reached_during_occlusion": raw["blackout_arrived"],
        "low": raw["low_battery"],
        "resumed": raw["resumed_arrived"],
    })
    raw["safe_reached"] = raw["safe"] & raw["reached"]
    raw["low_charged"] = raw["low"] & raw["charged"]
    return raw


def summarize(raw):
    result = {}
    for label, (event_key, group_key) in METRICS.items():
        event = raw[event_key].bool()
        group = torch.ones_like(event) if group_key is None else raw[group_key].bool()
        hits = (event & group).sum().item()
        n = group.sum().item()
        result[label] = {"count": hits, "n": n, "rate": hits / n if n else None}
    departed = raw["departed"].bool() & raw["low_charged"].bool()
    delays = raw["departure_delay"][departed].float()
    result["departure_steps"] = {"n": delays.numel(), "median": delays.quantile(0.5).item() if delays.numel() else None}
    return result


def paired_delta(a, b):
    result = {}
    for label, (event_key, group_key) in METRICS.items():
        group = torch.ones_like(a[event_key], dtype=torch.bool) if group_key is None else a[group_key].bool()
        # For post-charge conditionals, use the common eligible subset.
        if group_key == "low_charged":
            group = group & b[group_key].bool()
        before, after = a[event_key].bool()[group], b[event_key].bool()[group]
        gains, losses = ((~before) & after).sum().item(), (before & (~after)).sum().item()
        n = group.sum().item()
        discordant = gains + losses
        probability = 2 * sum(math.comb(discordant, i) for i in range(min(gains, losses) + 1)) / (2 ** discordant)
        result[label] = {
            "gain": gains, "loss": losses, "n": n, "delta": (gains - losses) / n if n else None,
            "p_exact": min(1.0, probability) if n else None,
        }
    return result


def paired_events(raw):
    event_names = {key for event, group in METRICS.values() for key in (event, group) if key}
    result = {
        key: "".join("1" if value else "0" for value in raw[key].tolist())
        for key in sorted(event_names)
    }
    result["departure_delay"] = raw["departure_delay"].tolist()
    result["arrival_step"] = raw["arrival_step"].tolist()
    return result


def routing_sample(output, enabled):
    if not enabled or "group_route" not in output:
        return {}
    active = output["route"].float()
    return {
        "route": active.mean(dim=0),
        "group_route": (output["group_route"].float() * active[..., None]).mean(dim=0),
        "readout": output["readout"].float().mean(dim=0),
    }


def route_summary(sums, steps):
    stats = {key: (value / steps).tolist() for key, value in sums.items()}
    if "group_route" in sums:
        denominator = sums["route"]
        affinity = sums["group_route"] / denominator[:, None].clamp_min(1e-12)
        stats["group_route"] = [
            row if used else None for row, used in zip(affinity.tolist(), denominator.gt(0).tolist())
        ]
    return stats


def capture_rollout(model, scenario, initial_state, memory, kwargs, record_route, steps):
    state = move_scenario(initial_state, lambda value: value.clone())
    t = state.x.new_zeros((), dtype=torch.long)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def calculate():
        if model is None:
            action = env.teacher_action(state, scenario, t)
            next_memory, route = None, {}
        else:
            output, next_memory = model.step(env.observe(state, scenario, t), memory, **kwargs)
            action = output["action"]
            route = routing_sample(output, record_route)
        return env.step(state, action, scenario, t), next_memory, route

    with torch.cuda.stream(stream):
        _, _, example = calculate()
    torch.cuda.current_stream().wait_stream(stream)
    route_sums = {key: torch.zeros_like(value) for key, value in example.items()}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        next_state, next_memory, route = calculate()
        for field in fields(state):
            target, source = getattr(state, field.name), getattr(next_state, field.name)
            target.copy_(source)
        if memory is not None:
            static_copy(memory, next_memory)
        for key, value in route.items():
            route_sums[key].add_(value)
        t.add_(1)
    for _ in range(steps):
        graph.replay()
    return state, route_summary(route_sums, steps)


@torch.inference_mode()
def rollout(model, scenario, steps, *, intervention=None, freeze_mask=None, wiring=None, record_route=False):
    if intervention == "relocate_decoy_charger":
        scenario = modify(scenario, charger=scenario.decoy, decoy=scenario.charger)
    elif intervention is not None:
        scenario = modify(scenario, **{intervention: True})
    state = env.reset(scenario)
    memory = model.initial_state(state.x.shape[0]) if model is not None else None
    kwargs = {}
    if freeze_mask is not None:
        kwargs["freeze_mask"] = freeze_mask
    if wiring is not None:
        kwargs["wiring"] = wiring
    if USE_EVAL_GRAPH and state.x.is_cuda:
        try:
            state_end, route = capture_rollout(model, scenario, state, memory, kwargs, record_route, steps)
            return raw_metrics(state_end, scenario), route
        except (RuntimeError, ValueError, IndexError, TypeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            if error not in EVAL_GRAPH_ERRORS:
                EVAL_GRAPH_ERRORS.add(error)
                print(f"CUDA Graph unavailable for rollout, using eager: {error}", flush=True)
    route_sums = defaultdict(float)
    for t in range(steps):
        if model is None:
            action = env.teacher_action(state, scenario, t)
        else:
            x = env.observe(state, scenario, t)
            output, memory = model.step(x, memory, **kwargs)
            action = output["action"]
            for key, value in routing_sample(output, record_route).items():
                route_sums[key] = route_sums[key] + value
        state = env.step(state, action, scenario, t)
    return raw_metrics(state, scenario), route_summary(route_sums, steps)


def scenario_key(split, seed):
    return (63029 if split == "seen" else 89611) + seed * 24509


def load_model(name, seed, suffix, device):
    path = RUN / f"{tag(name, seed)}{suffix}.pt"
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = make_model(name).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def adaptation(model, args, shift):
    steps = EVAL
    seed = scenario_key("unseen", args.seed) + 82_007
    old = one_scenario(args.eval_batch, steps, "unseen", args.device, seed)
    new = one_scenario(args.eval_batch, steps, "unseen", args.device, seed, shift)
    old_before, _ = rollout(model, old, steps)
    new_before, _ = rollout(model, new, steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.online_lr, foreach=True)
    runner = None
    adaptation_losses = []
    control_times = torch.arange(steps, device=args.device)
    for update in range(args.online_updates):
        train_seed = seed + 17_003 + 449 * update
        train = one_scenario(args.online_batch, steps, "train", args.device, train_seed, shift)
        model.eval()
        x, y, _ = recovery_batch(model, train, steps, train_seed + 1)
        x, y = x.clone(), y.clone()
        switch = train.fault_step if shift == "fault" else train.rule_step
        weights = control_times >= switch[:, None]
        model.train()
        state = model.initial_state(args.online_batch)
        for begin in range(0, steps, args.online_chunk):
            end = begin + args.online_chunk
            block_x, block_y = x[:, begin:end + 1], y[:, begin:end]
            block_weights = weights[:, begin:end]
            if not block_weights.any():
                with torch.no_grad():
                    _, state = model(block_x[:, :-1], state)
                continue
            if runner is None:
                runner = TrainChunk(model, block_x, block_y, state, args.graph, block_weights)
            state, imitation, _ = runner(block_x, block_y, state, block_weights)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            adaptation_losses.append(imitation.item())
    graph_active = runner is not None and runner.graph is not None
    del runner
    model.eval()
    old_after, _ = rollout(model, old, steps)
    new_after, _ = rollout(model, new, steps)
    oracle, _ = rollout(None, new, steps)
    a, b, c, d, o = map(summarize, (old_before, old_after, new_before, new_after, oracle))
    kept = {}
    for metric in ("no_collision", "low_charge", "charged_departure", "charged_resume", "safe_arrival"):
        event, group = METRICS[metric]
        eligible = old_before[event].bool().clone()
        if group is not None:
            eligible &= old_before[group].bool()
        n = eligible.sum().item()
        count = (eligible & old_after[event].bool()).sum().item()
        kept[metric] = {"count": count, "n": n, "rate": count / n if n else None}
    gap = o["safe_arrival"]["rate"] - c["safe_arrival"]["rate"]
    recovery = (d["safe_arrival"]["rate"] - c["safe_arrival"]["rate"]) / gap if gap > 0 else None
    return {
        "old_before": a, "old_after": b, "new_before": c, "new_after": d, "new_oracle": o,
        "old_delta": paired_delta(old_before, old_after), "new_delta": paired_delta(new_before, new_after),
        "retention": kept, "safe_arrival_recovery": recovery, "capture": graph_active,
        "online_imitation": adaptation_losses, "episode_batches": args.online_updates,
        "episodes_per_batch": args.online_batch, "updates": len(adaptation_losses),
    }


def confirm_dissociations(model, lesions, args):
    discovery = {
        row["module"]: {skill: row["paired"][skill]["delta"] for skill in SKILLS}
        for row in lesions
    }
    pairs = []
    for i, first in enumerate(SKILLS):
        for second in SKILLS[i + 1:]:
            candidates = []
            for a, effect_a in discovery.items():
                for b, effect_b in discovery.items():
                    af, ase, bf, bs = (effect_a[first], effect_a[second], effect_b[first], effect_b[second])
                    if a == b or None in (af, ase, bf, bs):
                        continue
                    # Require both skill-specific losses and both crossover contrasts.
                    candidates.append((min(-af, -bs, bf - af, ase - bs), a, b))
            if candidates:
                score, a, b = max(candidates)
                if score >= 0.025:
                    pairs.append((first, second, a, b, score))
    if not pairs:
        return []
    scene = one_scenario(args.lesion_batch, EVAL, "unseen", args.device, scenario_key("unseen", args.seed) + 77_771)
    baseline, _ = rollout(model, scene, EVAL)
    modules = sorted({module for _, _, a, b, _ in pairs for module in (a, b)})
    ablated = {}
    for module in modules:
        mask = F.one_hot(torch.tensor(module, device=args.device), model.M).bool()
        ablated[module], _ = rollout(model, scene, EVAL, freeze_mask=mask)
    results = []
    threshold = 0.05 / (4 * len(pairs))
    for first, second, a, b, score in pairs:
        a_intact = paired_delta(baseline, ablated[a])
        b_intact = paired_delta(baseline, ablated[b])
        crossover = paired_delta(ablated[a], ablated[b])
        statistics = (a_intact[first], b_intact[second], crossover[first], crossover[second])
        directions = (-1, -1, 1, -1)
        above_effect = all(stat["delta"] is not None and direction * stat["delta"] >= 0.025
                           for stat, direction in zip(statistics, directions))
        passes = above_effect and all(stat["p_exact"] <= threshold for stat in statistics)
        results.append({
            "skills": [first, second], "modules": [a, b], "discovery_min_crossover": score,
            "confirm_a_vs_intact": a_intact, "confirm_b_vs_intact": b_intact, "confirm_a_vs_b": crossover,
            "effect_threshold_pp": 2.5, "p_threshold": threshold,
            "crossed_effects_replicated": above_effect, "confirmed": passes,
        })
    return results


def run_audit(args):
    name = tag(args.model, args.seed) + args.suffix
    path = RUN / f"{name}_audit{args.audit_suffix}.json"
    start = time.perf_counter()
    result = json_read(path) if args.resume and path.exists() else {"model": args.model, "seed": args.seed}
    model = load_model(args.model, args.seed, args.suffix, args.device)
    if "tasks" not in result:
        tasks = {}
        extension = {}
        for split in ("seen", "unseen"):
            for steps in (EVAL, LONG):
                size = args.eval_batch
                scene = one_scenario(size, steps, split, args.device, scenario_key(split, args.seed))
                raw, route = rollout(model, scene, steps, record_route=True)
                tasks[f"{split}_{steps}"] = {"metrics": summarize(raw), "route": route, "events": paired_events(raw)}
                if steps == EVAL:
                    standard = raw
                    audit = {}
                    for intervention in ("swap_cues_only", "swap_decoy_charger", "relocate_decoy_charger"):
                        modified, _ = rollout(model, scene, steps, intervention=intervention)
                        audit[intervention] = {"metrics": summarize(modified), "paired": paired_delta(raw, modified)}
                    tasks[f"{split}_{steps}"]["interventions"] = audit
                else:
                    if (standard["reached"] & ~raw["reached"]).any() or (raw["safe"] & ~standard["safe"]).any():
                        raise RuntimeError("Paired 384-step rollout disagrees with sticky 256-step events")
                    extension[split] = paired_delta(standard, raw)
                print(name, split, steps, tasks[f"{split}_{steps}"]["metrics"], flush=True)
        result["tasks"] = tasks
        result["extension_256_to_384"] = extension
        json_write(path, result)
    if args.lesions and hasattr(model, "shuffled_wiring") and "structure" not in result:
        size = args.lesion_batch
        scene = one_scenario(size, EVAL, "unseen", args.device, scenario_key("unseen", args.seed) + 1337)
        baseline, _ = rollout(model, scene, EVAL)
        shuffles = {}
        for scope in ("white", "hidden", "joint"):
            shuffle = []
            for offset in range(args.shuffle_repeats):
                shuffle_seed = 58_139 + 31 * args.seed + offset
                wiring = model.shuffled(shuffle_seed, scope=scope)
                modified, _ = rollout(model, scene, EVAL, wiring=wiring)
                shuffle.append({
                    "seed": shuffle_seed, "scope": scope,
                    "metrics": summarize(modified), "paired": paired_delta(baseline, modified),
                })
            shuffles[scope] = shuffle
        modules = int(model.M)
        lesions = []
        for start_module in range(0, modules, args.lesions_per_batch):
            count = min(args.lesions_per_batch, modules - start_module)
            scene_batch = to_batch(scene, count)
            mask = F.one_hot(torch.arange(start_module, start_module + count, device=args.device), modules)
            mask = mask.repeat_interleave(size, dim=0).bool()
            modified, _ = rollout(model, scene_batch, EVAL, freeze_mask=mask)
            for i in range(count):
                single = {key: value[i * size:(i + 1) * size] for key, value in modified.items()}
                lesions.append({
                    "module": start_module + i, "metrics": summarize(single),
                    "paired": paired_delta(baseline, single),
                })
        result["structure"] = {
            "baseline": summarize(baseline), "shuffled": shuffles["white"],
            "shuffled_hidden": shuffles["hidden"], "shuffled_joint": shuffles["joint"], "lesions": lesions,
            "static": snapshot(model), "dissociations": confirm_dissociations(model, lesions, args),
        }
        print(name, "structure interventions complete", flush=True)
        json_write(path, result)
    if args.adapt:
        online = result.setdefault("online", {})
        for shift in ("fault", "rule"):
            if shift not in online:
                model = load_model(args.model, args.seed, args.suffix, args.device)
                online[shift] = adaptation(model, args, shift)
                print(name, shift, online[shift]["new_delta"], flush=True)
                json_write(path, result)
    result["last_audit_seconds"] = time.perf_counter() - start
    json_write(path, result)


def run_oracle(args):
    result = {}
    for split in ("seen", "unseen"):
        for steps in (TRAIN, EVAL, LONG):
            scene = one_scenario(args.eval_batch, steps, split, args.device, scenario_key(split, args.seed))
            raw, _ = rollout(None, scene, steps)
            result[f"{split}_{steps}"] = summarize(raw)
    shift_seed = scenario_key("unseen", args.seed) + 82_007
    for shift in ("fault", "rule"):
        scene = one_scenario(args.eval_batch, EVAL, "unseen", args.device, shift_seed, shift)
        raw, _ = rollout(None, scene, EVAL)
        result[f"unseen_{shift}_{EVAL}"] = summarize(raw)
    json_write(RUN / f"selfgen_vehicle_oracle_s{args.seed}.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def run_profile(args):
    if not args.device.startswith("cuda"):
        raise ValueError("Training capture profiling requires CUDA")
    obs, action = load_data(RUN / f"selfgen_vehicle_data_s{args.seed}.pt", args.device)
    x, y = obs[:args.batch, :args.chunk + 1].float(), action[:args.batch, :args.chunk].float()
    result = {}
    for mode in (False, True):
        model = load_model(args.model, args.seed, args.suffix, args.device).train()
        state = model.initial_state(args.batch)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        runner = TrainChunk(model, x, y, state, mode)
        torch.cuda.synchronize()
        setup = time.perf_counter() - begin
        for _ in range(2):
            runner(x, y, state)
        torch.cuda.synchronize()
        elapsed = []
        for _ in range(args.profile_repeats):
            begin = time.perf_counter()
            _, imitation, world = runner(x, y, state)
            torch.cuda.synchronize()
            elapsed.append(1000 * (time.perf_counter() - begin))
        result["graph" if mode else "eager"] = {
            "setup_seconds": setup, "median_ms": statistics.median(elapsed), "all_ms": elapsed,
            "imitation": imitation.item(), "world": world.item(),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
            "graph_active": runner.graph is not None, "error": runner.graph_error,
        }
        del runner, state, model
    result["speedup"] = (result["eager"]["median_ms"] / result["graph"]["median_ms"]
                         if result["graph"]["graph_active"] else None)
    result.update({
        "model": args.model, "seed": args.seed, "batch": args.batch, "chunk": args.chunk,
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "platform": platform.platform(),
    })
    path = RUN / f"{tag(args.model, args.seed)}{args.suffix}_profile.json"
    json_write(path, result)
    print(json.dumps(result), flush=True)


def main():
    global USE_EVAL_GRAPH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("data", "collect", "train", "audit", "oracle", "profile"))
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--episodes", type=int, default=8192)
    parser.add_argument("--data-batch", type=int, default=512)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--chunk", type=int, default=160)
    parser.add_argument("--lr", type=float, default=0.0014)
    parser.add_argument("--rewire-every", type=int, default=8)
    parser.add_argument("--rewire-fraction", type=float, default=0.04)
    parser.add_argument("--log-every", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=32)
    parser.add_argument("--eval-batch", type=int, default=192)
    parser.add_argument("--lesion-batch", type=int, default=192)
    parser.add_argument("--lesions-per-batch", type=int, default=4)
    parser.add_argument("--shuffle-repeats", type=int, default=3)
    parser.add_argument("--online-batch", type=int, default=24)
    parser.add_argument("--online-updates", type=int, default=8)
    parser.add_argument("--online-chunk", type=int, default=128)
    parser.add_argument("--online-lr", type=float, default=0.00035)
    parser.add_argument("--profile-repeats", type=int, default=8)
    parser.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lesions", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--adapt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--audit-suffix", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if EVAL % args.online_chunk != 0:
        parser.error("--online-chunk must divide 256")
    USE_EVAL_GRAPH = args.eval_graph
    torch.set_num_threads(int(os.environ.get("SELFGEN_VEHICLE_THREADS", "2")))
    if args.device.startswith("cuda"):
        # Use equal arithmetic settings across policy families.
        torch.set_float32_matmul_precision("high")
    {
        "data": build_data, "collect": build_recovery, "train": run_train, "audit": run_audit,
        "oracle": run_oracle, "profile": run_profile,
    }[args.command](args)


if __name__ == "__main__":
    main()
