"""Paired multi-round online DAgger in the original tracked-vehicle simulator."""

import argparse
import hashlib
import math
import os
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
from torch.nn import functional as F

import selfgen_vehicle_env as env
import selfgen_vehicle_study as v1
from selfgen_vehicle_v2_model import MODELS, DevGrow, make_model
from selfgen_vehicle_v2_objective import NavigationChunk, navigation_labels


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "selfgen_vehicle_v2"
STEPS = 160
GATE = 0.50
GATE_SEED = 1_391_573
GATE_CONFIRM_SEED = 1_832_437
DEVELOPMENT_SEED = 1_694_971


@dataclass(frozen=True)
class Protocol:
    rounds: int = 9
    windows: int = 96
    batch: int = 40
    collection: int = 384
    chunk: int = 20
    lr: float = 0.00065
    near_weight: float = 3.0
    expert_share: float = 0.25
    current_share: float = 0.50
    graph: bool = True
    warmup_windows: int = 0
    navigation: float = 0.0
    dynamics: float = 0.0
    aggregate: bool = False

    def validate(self):
        if not (6 <= self.rounds <= 10 and STEPS % self.chunk == 0 and self.batch >= 8):
            raise ValueError("Use 6–10 DAgger rounds, chunks dividing 160, and at least 8 episodes per batch")
        if not (0 < self.expert_share < 1 and 0 < self.current_share < 1 - self.expert_share):
            raise ValueError("The replay mix must leave room for current, anchor and mixed samples")


def read(path):
    return v1.json_read(path)


def write(path, value):
    v1.json_write(path, value)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint(name, seed, label):
    return RUN / f"{label}_{name}_s{seed}.pt"


def load_model(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    config = saved["config"]
    model = make_model(config["model"], config["seed"]).to(device)
    model.load_state_dict(saved["model"])
    if isinstance(model, DevGrow):
        model.dynamic = False
    return model.eval()


def step_weights(state, scene, t, near_weight):
    """Training labels may use geometry, while the policy sees only raw sensors."""
    footprint = env.HALF_WIDTH_M * state.heading.cos().abs() + env.HALF_LENGTH_M * state.heading.sin().abs()
    clearance = scene.half_row_width - (state.y - scene.row_y).abs() - footprint
    in_row = (state.x > 4.1) & (state.x < 10.2)
    wall = in_row * ((0.18 - clearance) / 0.18).clamp(0, 1)
    moving = (state.x < 11.9) | ~state.success
    far_out = (state.x < -0.6) | (state.x > 14.5) | (state.y.abs() > 2.0)
    dock = scene.low_battery & ~state.depart & (state.x > 2) & (state.x < 4)
    return (0.45 + 0.55 * moving + near_weight * wall + 1.25 * dock) * torch.where(far_out, 0.35, 1)


@torch.no_grad()
def collect(model, scene, steps, *, seed, mode, near_weight, graph, navigation=False, trace=None):
    """Run the policy online and relabel exactly the states that it visits."""
    state = v1.move_scenario(env.reset(scene), lambda x: x.clone())
    device, batch = state.x.device, state.x.shape[0]
    memory = model.initial_state(batch) if model is not None else None
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(steps, batch, 2, device=device, generator=generator)
    strength = 0.065 * torch.rand(batch, 1, device=device, generator=generator)
    takeover = torch.rand((math.ceil(steps / 8), batch), device=device, generator=generator) < 0.50
    takeover = takeover.repeat_interleave(8, dim=0)[:steps]
    drift = torch.zeros_like(noise[0])
    obs = state.x.new_empty((steps + 1, batch, env.OBS_DIM))
    actions = state.x.new_empty((steps, batch, 2))
    weights = state.x.new_empty((steps, batch))
    labels = state.x.new_empty((steps, batch, 14)) if navigation else None
    state_values = tuple(getattr(state, field.name) for field in fields(state))
    history = tuple(value.new_empty((steps, batch)) for value in state_values) if trace is not None else ()
    t = state.x.new_zeros((), dtype=torch.long)

    def calculate():
        index = t.view(1)
        x = env.observe(state, scene, t)
        expert = env.teacher_action(state, scene, t)
        next_memory, next_drift = None, None
        if mode == "teacher":
            next_drift = 0.82 * drift + 0.57 * noise.index_select(0, index).squeeze(0)
            control = (expert + strength * next_drift).clamp(-1, 1)
        else:
            output, next_memory = model.step(x, memory)
            control = output["action"]
            if mode == "mixed":
                use_teacher = takeover.index_select(0, index).squeeze(0)
                control = torch.where(use_teacher[:, None], expert, control)
        return index, x, expert, step_weights(state, scene, t, near_weight), env.step(state, control, scene, t), next_memory, next_drift

    def iteration():
        index, x, expert, w, next_state, next_memory, next_drift = calculate()
        obs.index_copy_(0, index, x.unsqueeze(0))
        actions.index_copy_(0, index, expert.unsqueeze(0))
        weights.index_copy_(0, index, w.unsqueeze(0))
        if labels is not None:
            labels.index_copy_(0, index, navigation_labels(state, scene, t).unsqueeze(0))
        for values, current in zip(history, state_values):
            values.index_copy_(0, index, current.unsqueeze(0))
        for field in fields(state):
            getattr(state, field.name).copy_(getattr(next_state, field.name))
        if next_memory is not None:
            v1.static_copy(memory, next_memory)
        if next_drift is not None:
            drift.copy_(next_drift)
        t.add_(1)

    captured = graph and state.x.is_cuda
    if captured:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            calculate()
        torch.cuda.current_stream().wait_stream(stream)
        captured_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured_graph):
            iteration()
        for _ in range(steps):
            captured_graph.replay()
    else:
        for _ in range(steps):
            iteration()
    obs[-1].copy_(env.observe(state, scene, steps))
    entries = (obs, actions, weights) if labels is None else (obs, actions, weights, labels)
    pool = tuple(value.transpose(0, 1).contiguous() for value in entries)
    if trace is not None:
        trace.update(scene=scene, history=history, observations=pool[0], final=state)
    raw = v1.raw_metrics(state, scene)
    return pool, v1.summarize(raw), captured


def sample(pool, count, generator):
    rows = torch.randint(len(pool[0]), (count,), device=pool[0].device, generator=generator)
    return tuple(value[rows] for value in pool)


def draw_batch(anchor, current, mixed, protocol, generator):
    if current is None:
        return sample(anchor, protocol.batch, generator)
    n_anchor = round(protocol.expert_share * protocol.batch)
    n_current = round(protocol.current_share * protocol.batch)
    n_mixed = protocol.batch - n_anchor - n_current
    return tuple(map(torch.cat, zip(
        sample(anchor, n_anchor, generator), sample(current, n_current, generator),
        sample(mixed, n_mixed, generator), strict=True,
    )))


def merge_pools(pools):
    return tuple(map(torch.cat, zip(*pools, strict=True)))


def diagnostics(raw):
    return {
        name: {"n": int(group.sum()), "rate": float(raw["safe_reached"][group].float().mean()) if group.any() else None}
        for name, group in {"normal": raw["normal"], "low": raw["low"], "fault": raw["faulted"]}.items()
    }


def evaluate(model, scene, steps, **kwargs):
    model.eval()
    raw, route = v1.rollout(model, scene, steps, **kwargs)
    result = v1.summarize(raw)
    result["subgroups"] = diagnostics(raw)
    return raw, result, route


def save(path, model, config, update, curve):
    temporary = path.with_suffix(".pt.tmp")
    torch.save({"model": model.state_dict(), "config": config, "update": update}, temporary)
    temporary.replace(path)
    write(path.with_suffix(".json"), {"config": config, "curve": curve, "checkpoint_sha256": digest(path)})


def train(name, seed, label, protocol, device, *, force=False):
    protocol.validate()
    path = checkpoint(name, seed, label)
    if path.exists() and path.with_suffix(".json").exists() and not force:
        existing = read(path.with_suffix(".json"))
        if Protocol(**existing["config"]["protocol"]) != protocol:
            raise ValueError(f"Protocol mismatch at {path}; select a new run label")
        if existing["config"]["complete"] and digest(path) == existing["checkpoint_sha256"]:
            return existing
    model = make_model(name, seed).to(device)
    graph = protocol.graph and str(device).startswith("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=protocol.lr, weight_decay=0.001, fused=graph)
    generator = torch.Generator(device=device).manual_seed(27_073 + seed)
    collection_seed = 405_832 + seed * 100_003
    events = 7
    warmup_windows = protocol.warmup_windows or protocol.windows
    total_windows = warmup_windows + protocol.rounds * protocol.windows
    use_navigation = bool(protocol.navigation or protocol.dynamics)
    milestones = {round(i * (total_windows // 2) / events): i for i in range(1, events + 1)}
    config = {
        "model": name, "seed": seed, "protocol": asdict(protocol), "complete": False,
        "torch": str(torch.__version__), "device": str(device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "milestones": list(milestones) if isinstance(model, DevGrow) else [],
        "collection_seed": collection_seed,
        "initial_structure": model.structure_summary() if isinstance(model, DevGrow) else None,
    }
    model.eval()
    scene = v1.one_scenario((6 if use_navigation else 3) * protocol.collection, STEPS, "train", device, collection_seed)
    anchor, warmup_stats, captured = collect(
        None, scene, STEPS, seed=collection_seed + 1, mode="teacher", near_weight=protocol.near_weight, graph=graph,
        navigation=use_navigation,
    )
    config["teacher_warmup"] = {"summary": warmup_stats, "cuda_graph": captured}
    curve, mixed_history, on_policy_history = [], [], []
    train_runner = None
    dev_scene = v1.one_scenario(384, 256, "unseen", device, DEVELOPMENT_SEED + seed * 100_003)
    window = 0
    started = time.perf_counter()
    for round_id in range(protocol.rounds + 1):
        model.eval()
        current = mixed = None
        collections = {}
        if round_id:
            for index, mode in enumerate(("policy", "mixed")):
                round_seed = collection_seed + 619 * round_id + 17 * index
                scene = v1.one_scenario(protocol.collection, STEPS, "train", device, round_seed)
                pool, stats, captured = collect(
                    model, scene, STEPS, seed=round_seed + 1, mode=mode,
                    near_weight=protocol.near_weight, graph=graph,
                    navigation=use_navigation,
                )
                history = on_policy_history if mode == "policy" else mixed_history
                history.append(pool)
                history[:] = history[-3:]
                collections[mode] = {"summary": stats, "cuda_graph": captured, "seed": round_seed}
            current = on_policy_history[-1]
            mixed = merge_pools(mixed_history + on_policy_history[:-1])
        model.train()
        losses = torch.zeros(4 if use_navigation else 3, device=device)
        growth = []
        n_windows = protocol.windows if round_id else warmup_windows
        for _ in range(n_windows):
            x, y, w, *auxiliary = draw_batch(anchor, current, mixed, protocol, generator)
            state = model.initial_state(protocol.batch)
            window += 1
            progress = (window - 1) / total_windows
            warmup = min(window / 12, 1)
            optimizer.param_groups[0]["lr"] = protocol.lr * warmup * (0.34 + 0.66 * (1 + math.cos(math.pi * progress)) / 2)
            if isinstance(model, DevGrow):
                model.growing = window <= total_windows // 2
            accumulated = {}
            weight_sum = w.sum() if protocol.aggregate else None
            for begin in range(0, STEPS, protocol.chunk):
                end = begin + protocol.chunk
                inputs = x[:, begin:end + 1], y[:, begin:end], w[:, begin:end]
                if use_navigation:
                    inputs = *inputs, auxiliary[0][:, begin:end]
                if train_runner is None:
                    if use_navigation:
                        train_runner = NavigationChunk(model, inputs, state, graph, protocol.navigation, protocol.dynamics)
                    else:
                        train_runner = v1.TrainChunk(model, inputs[0], inputs[1], state, graph, inputs[2])
                    config["train_graph"] = train_runner.graph is not None
                    config["train_graph_error"] = train_runner.graph_error
                if use_navigation:
                    state, imitation, world, nav = train_runner(inputs, state)
                else:
                    state, imitation, world = train_runner(inputs[0], inputs[1], state, inputs[2])
                if isinstance(model, DevGrow):
                    model.collect_gradients()
                if protocol.aggregate:
                    fraction = inputs[2].sum() / weight_sum
                    for parameter in model.parameters():
                        if parameter.grad is None:
                            continue
                        if parameter not in accumulated:
                            accumulated[parameter] = fraction * parameter.grad
                        else:
                            accumulated[parameter].add_(fraction * parameter.grad)
                    norm = imitation.new_zeros(())
                else:
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                losses += torch.stack((imitation, world, norm, nav) if use_navigation else (imitation, world, norm))
            if protocol.aggregate:
                for parameter, grad in accumulated.items():
                    parameter.grad.copy_(grad)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses[2] += norm * (STEPS // protocol.chunk)
            if window in milestones and isinstance(model, DevGrow):
                before = model.hidden_mask.clone(), model.adjacency_mask.clone()
                with torch.no_grad():
                    _, probe_state = model(x[:4, :4])
                    input_probe = x[:4, 4]
                    baseline, before_state = model(input_probe, probe_state)
                    counts = model.grow(optimizer, milestones[window], events)
                    after, after_state = model(input_probe, probe_state)
                    pairs = zip((*baseline.values(), *before_state), (*after.values(), *after_state), strict=True)
                    continuity = max((first - second).abs().max().item() for first, second in pairs)
                if continuity != 0 or (before[0] & ~model.hidden_mask).any() or (before[1] & ~model.adjacency_mask).any():
                    raise RuntimeError("Growth changed the forward pass or removed an existing edge")
                growth.append({"window": window, "counts": counts, "max_output_jump": continuity})
        scalars = (losses / (n_windows * (STEPS // protocol.chunk))).tolist()
        if not all(math.isfinite(x) for x in scalars):
            raise FloatingPointError(f"{name} s{seed} round {round_id}: {scalars}")
        _, metrics, _ = evaluate(model, dev_scene, 256)
        record = {
            "round": round_id, "window": window,
            "optimizer_steps": window * (1 if protocol.aggregate else STEPS // protocol.chunk),
            "losses": scalars, "collection": collections, "development_unseen_256": metrics,
            "growth": growth, "seconds": time.perf_counter() - started,
        }
        curve.append(record)
        config["complete"] = round_id == protocol.rounds
        save(path, model, config, window, curve)
        print(f"{label} {name} s{seed} round {round_id}/{protocol.rounds}: "
              f"safe={metrics['safe_arrival']['count']}/{metrics['safe_arrival']['n']} "
              f"arrival={metrics['arrival']['rate']:.3f} clear={metrics['no_collision']['rate']:.3f} "
              f"dock={metrics['low_docked']['rate']:.3f} charge={metrics['low_charge']['rate']:.3f} "
              f"loss={scalars[0]:.4f} elapsed={record['seconds']:.1f}s", flush=True)
    return read(path.with_suffix(".json"))


def gate(label, device):
    result = {"label": label, "seed": 0, "required_per_model_per_batch": GATE,
              "split": "unseen", "steps": 256, "episodes_per_batch": 512, "results": {},
              "scenes": [GATE_SEED, GATE_CONFIRM_SEED], "teacher": {}}
    for candidate_seed in result["scenes"]:
        scene = v1.one_scenario(512, 256, "unseen", device, candidate_seed)
        result["teacher"][str(candidate_seed)] = v1.summarize(v1.rollout(None, scene, 256)[0])
    for name in MODELS:
        path = checkpoint(name, 0, label)
        meta = read(path.with_suffix(".json"))
        if not meta["config"]["complete"] or digest(path) != meta["checkpoint_sha256"]:
            raise RuntimeError(f"Incomplete gate checkpoint: {path}")
        model = load_model(path, device)
        trials = {}
        for candidate_seed in result["scenes"]:
            scene = v1.one_scenario(512, 256, "unseen", device, candidate_seed)
            raw, metrics, _ = evaluate(model, scene, 256)
            trials[str(candidate_seed)] = {"metrics": metrics, "events": v1.paired_events(raw)}
        result["results"][name] = {"trials": trials, "checkpoint_sha256": digest(path)}
        print(f"{label} gate {name}: "
              + ", ".join(str(v["metrics"]["safe_arrival"]) for v in trials.values()), flush=True)
    protocols = [
        asdict(Protocol(**read(checkpoint(name, 0, label).with_suffix(".json"))["config"]["protocol"]))
        for name in MODELS
    ]
    if any(protocol != protocols[0] for protocol in protocols):
        raise ValueError("Gate models must share a predeclared protocol")
    result["protocol"] = protocols[0]
    result["passed"] = all(
        trial["metrics"]["safe_arrival"]["rate"] >= GATE
        for model in result["results"].values() for trial in model["trials"].values()
    )
    write(RUN / f"{label}_gate.json", result)
    return result


def require_gate(label):
    path = RUN / f"{label}_gate.json"
    if not path.exists():
        raise RuntimeError(f"Seed 0 closed-loop gate is pending for {label}")
    approved = read(path)
    if not approved.get("passed"):
        raise RuntimeError(f"Seed 0 closed-loop gate failed for {label}")
    for name in MODELS:
        mark = approved["results"][name]
        if (set(mark["trials"]) != {str(GATE_SEED), str(GATE_CONFIRM_SEED)}
                or any(row["metrics"]["safe_arrival"]["rate"] < GATE for row in mark["trials"].values())):
            raise RuntimeError(f"Gate samples did not reach the threshold for {name}")
        if digest(checkpoint(name, 0, label)) != mark["checkpoint_sha256"]:
            raise RuntimeError(f"Gate checkpoint changed: {name}")
    return Protocol(**approved["protocol"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "gate", "formal"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--label", default="pilot1")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--rounds", type=int, default=Protocol.rounds)
    parser.add_argument("--windows", type=int, default=Protocol.windows)
    parser.add_argument("--batch", type=int, default=Protocol.batch)
    parser.add_argument("--collection", type=int, default=Protocol.collection)
    parser.add_argument("--chunk", type=int, default=Protocol.chunk)
    parser.add_argument("--lr", type=float, default=Protocol.lr)
    parser.add_argument("--near-weight", type=float, default=Protocol.near_weight)
    parser.add_argument("--expert-share", type=float, default=Protocol.expert_share)
    parser.add_argument("--current-share", type=float, default=Protocol.current_share)
    parser.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup-windows", type=int, default=Protocol.warmup_windows)
    parser.add_argument("--navigation", type=float, default=Protocol.navigation)
    parser.add_argument("--dynamics", type=float, default=Protocol.dynamics)
    parser.add_argument("--aggregate", action=argparse.BooleanOptionalAction, default=Protocol.aggregate)
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if args.stage == "gate":
        return 0 if gate(args.label, args.device)["passed"] else 2
    if args.stage == "formal":
        protocol = require_gate(args.label)
        for seed in (1, 2):
            for name in MODELS:
                train(name, seed, args.label, protocol, args.device)
        for seed in (0, 1, 2):
            train("random_freetopo", seed, args.label, protocol, args.device)
        return 0
    protocol = Protocol(**{key: getattr(args, key) for key in asdict(Protocol())})
    for name in args.models:
        train(name, 0, args.label, protocol, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
