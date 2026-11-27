"""Seed-0 gate and paired three-seed full-horizon training."""

import argparse
import copy
import hashlib
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

import selfgen_vehicle_study as base
from selfgen_vehicle_v2_study import collect
from selfgen_vehicle_v3_eval import evaluate, events
from selfgen_vehicle_v3_model import MODELS, RoutedFreeTopo, make_model, make_probe
from selfgen_vehicle_v3_objective import (
    STATE_FIELDS, ExpertBatch, ExpertObjective, FullBPTT, Objective, paired_training_scene,
)


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "selfgen_vehicle_v3"
SEEDS = (0, 1, 2)
GATE_SEEDS = (2_370_013, 2_610_317)
DEVELOPMENT_SEED = 2_113_473
INTERVENTIONS = ("swap_cues_only", "swap_decoy_charger", "relocate_decoy_charger")
LOSS_NAMES = ("total", "imitation", "clearance", "navigation", "memory", "prediction", "routing", "side_accuracy")


@dataclass(frozen=True)
class Protocol:
    updates: int = 800
    batch: int = 48
    chunk: int = 10
    horizon: int = 160
    lr: float = 0.00046
    auxiliary: float = 0.38
    safety: float = 1.05
    navigation: float = 0.16
    margin: float = 0.045
    jitter: float = 0.47
    mi_cond: float = 0.014
    mi_marg: float = 0.036
    gamma: float = 0.90
    ema: float = 0.985
    warmup_ratio: float = 0.24
    mix_end: float = 0.10
    eval_every: int = 80
    graph: bool = True
    teacher_updates: int = 0
    speed_scale: float = 0.11
    turn_scale: float = 0.15
    sensor_grad: float = 1.0
    branch_boost: float = 0.0
    local_tracking: float = 0.0
    phase_guidance: float = 0.0
    dock_guide: float = 0.0

    def validate(self, trial=False):
        if self.batch < 2 or self.batch % 2 or self.horizon % self.chunk or self.updates < 2:
            raise ValueError("Use an even batch and a checkpoint interval that divides the horizon")
        if not trial and self.horizon != 160:
            raise ValueError("A gate or formal run requires 160 steps of full BPTT")
        if not 0 <= self.teacher_updates < self.updates // 2:
            raise ValueError("The teacher primer must end before the masks freeze")


def checkpoint(label, name, seed):
    return RUN / f"selfgen_vehicle_v3_{label}_{name}_s{seed}.pt"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def matches_config(left, right):
    def normalized(config):
        return {**config, "protocol": Protocol(**config["protocol"])}

    return normalized(left) == normalized(right)


def publish_metadata(path, config, model, probe, update, curve, growth, best, updates):
    info = {"config": config, "complete": update == updates, "curve": curve, "growth": growth,
            "best_dev": best if best >= 0 else None, "sha256": digest(path),
            "parameters": sum(p.numel() for p in model.parameters()),
            "training_only_parameters": sum(p.numel() for p in probe.parameters())}
    base.json_write(path.with_suffix(".json"), info)
    return info


def load(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    config = saved["config"]
    model = make_model(config["model"], config["seed"]).to(device)
    if isinstance(model, RoutedFreeTopo):
        model.gamma = config["protocol"]["gamma"]
    model.load_state_dict(saved["model"])
    probe = make_probe(model)
    probe.load_state_dict(saved["probe"])
    return model.eval(), probe.eval(), saved


def batch_seed(seed, update):
    return 1_007_891 + seed * 29_000_059 + update * 7_919


def schedule(protocol, seed, update, device):
    progress = (update - 1) / max(1, protocol.updates - 1)
    warm = protocol.warmup_ratio
    ramp = min(1, max(0, (progress - 0.05) / (0.76 - 0.05)))
    if progress < 0.05:
        pure, mix = 0.0, 1.0
    else:
        pure = min(0.84, max(0, (progress - warm) / (0.86 - warm)) * 0.84)
        mix = 1.0 - (1.0 - protocol.mix_end) * ramp
    generator = torch.Generator(device=device).manual_seed(batch_seed(seed, update) + 1001)
    strengths = torch.rand((1, protocol.batch // 2), device=device, generator=generator)
    if protocol.teacher_updates:
        online = max(0., (update - protocol.teacher_updates) / (protocol.updates - protocol.teacher_updates))
        ramp = min(1, online / 0.62)
        pure = max(0.03, min(0.73, 0.83 * online))
        mix = torch.where(strengths < pure, 0., torch.where(strengths > 0.88, 0.94, 0.94 - 0.56 * ramp))
    else:
        mix = torch.where(strengths < pure, 0., mix * (0.81 + strengths * 0.19))
    mix = mix.repeat(1, 2).expand(protocol.horizon, -1)
    physics = 0.08 + 0.92 * ramp
    lr = protocol.lr * min(1, update / 24) * (0.26 + 0.74 * (1 + math.cos(math.pi * progress)) / 2)
    return mix, physics, lr


def milestones(updates):
    count = min(7, updates // 2)
    return {round(event * (updates // 2) / count): event for event in range(1, count + 1)}


@torch.no_grad()
def grow(model, optimizer, scene, event, count):
    state = model.initial_state(4)
    obs = scene.camera_colors.new_zeros(4, model.obs_dim)
    generator = torch.Generator(device=obs.device).manual_seed(15673 + event)
    for _ in range(5):
        obs = torch.rand(obs.shape, device=obs.device, generator=generator)
        _, state = model.step(obs, state)
    before, before_state = model.step(obs, state)
    hidden, white = model.hidden_mask.clone(), model.adjacency_mask.clone()
    changes = model.grow(optimizer, event, count)
    after, after_state = model.step(obs, state)
    pairs = zip((*before.values(), *before_state), (*after.values(), *after_state), strict=True)
    jump = max((a - b).abs().amax().item() for a, b in pairs)
    if jump != 0 or (hidden & ~model.hidden_mask).any() or (white & ~model.adjacency_mask).any():
        raise RuntimeError(f"Growth changed a forward output or removed an edge: jump={jump}")
    return {"event": event, "edges": changes, "max_forward_jump": jump}


@torch.no_grad()
def ema_update(mean, live, rate, reset=False):
    source, target = tuple(live.parameters()), tuple(mean.parameters())
    if reset:
        torch._foreach_copy_(target, source)
    else:
        torch._foreach_lerp_(target, source, rate)
    for first, second in zip(mean.buffers(), live.buffers(), strict=True):
        first.copy_(second)


def expert_corpus(protocol, seed, device):
    corpus_seed = batch_seed(seed, 0)
    scene = paired_training_scene(4096, device, corpus_seed, protocol.jitter)
    trace = {}
    (observation, action, weight), _, _ = collect(
        None, scene, protocol.horizon, seed=corpus_seed + 1, mode="teacher",
        near_weight=1.8, graph=protocol.graph, trace=trace)
    history = dict(zip(STATE_FIELDS, trace["history"], strict=True))
    charged = history["charged"]
    dock = (history["x"] > 1.9) & scene.low_battery & ~charged
    turning = (history["x"] > 9.9) & ~history["success"]
    choosing = (history["x"] > 10.27) & (history["x"] < 10.93) & ~history["success"]
    sides = (scene.query ^ scene.cue_swap).expand_as(charged)
    labels = torch.stack((sides, scene.low_battery & ~charged,
                          scene.low_battery & charged & ~history["depart"],
                          scene.cue_swap.expand_as(sides)), dim=-1).float()
    weight = weight.T + 1.1 * dock + 1.7 * turning + protocol.branch_boost * choosing
    weight += protocol.dock_guide * (scene.low_battery & ~charged & (history["x"] < 4.4))
    return ExpertBatch(scene.initial_x, observation.transpose(0, 1).contiguous(),
                       action.transpose(0, 1).contiguous(), weight.contiguous(), labels)


def expert_minibatch(corpus, batch, seed):
    device = corpus.initial_x.device
    generator = torch.Generator(device=device).manual_seed(seed)
    half = len(corpus.initial_x) // 2
    rows = torch.randint(half, (batch // 2,), generator=generator, device=device)
    rows = torch.cat((rows, rows + half))
    return ExpertBatch(corpus.initial_x[rows], corpus.observations[:, rows], corpus.action[:, rows],
                       corpus.weights[:, rows], corpus.labels[:, rows])


def train(label, name, seed, protocol, device, *, trial=False, warm_start=None):
    protocol.validate(trial=trial)
    path = checkpoint(label, name, seed)
    state_path = path.with_name(path.stem + "_resume.pt")
    meta = path.with_suffix(".json")
    config = {"model": name, "seed": seed, "protocol": asdict(protocol), "label": label,
              "trial": trial, "torch": str(torch.__version__),
              "device": device, "initial_batch_seed": batch_seed(seed, 1)}
    if warm_start is not None:
        if not trial or name != "mamba_stable":
            raise ValueError("The v2 Mamba warm-start is a single-model exploratory trial")
        config["warm_start"] = {"file": str(warm_start.relative_to(ROOT)), "sha256": digest(warm_start)}
    if meta.exists():
        existing = base.json_read(meta)
        if not matches_config(config, existing["config"]):
            raise ValueError(f"Training configuration differs from {meta}")
        if existing["complete"] and path.exists() and digest(path) == existing["sha256"]:
            return existing
    model = make_model(name, seed).to(device).train()
    if warm_start is not None:
        source = torch.load(warm_start, map_location=device, weights_only=True)
        model.load_state_dict(source["model"])
    if isinstance(model, RoutedFreeTopo):
        model.gamma = protocol.gamma
    probe = make_probe(model)
    mean_model, mean_probe = copy.deepcopy(model).eval(), copy.deepcopy(probe).eval()
    params = list(model.parameters()) + list(probe.parameters())
    optimizer = torch.optim.AdamW(params, lr=protocol.lr, weight_decay=0.001, fused=device == "cuda")
    growth_steps = milestones(protocol.updates) if name == MODELS[0] else {}
    best, prior, growth, start, total_seconds = -1.0, [], [], 1, 0
    if state_path.exists():
        previous = torch.load(state_path, map_location=device, weights_only=True)
        if not matches_config(previous["config"], config):
            raise ValueError(f"Resume configuration differs from {state_path}")
        model.load_state_dict(previous["model"])
        probe.load_state_dict(previous["probe"])
        mean_model.load_state_dict(previous["mean_model"])
        mean_probe.load_state_dict(previous["mean_probe"])
        optimizer.load_state_dict(previous["optimizer"])
        if name == MODELS[0]:
            model.hidden_score.copy_(previous["hidden_score"])
            model.white_score.copy_(previous["white_score"])
        best, prior, growth = previous["best"], previous["curve"], previous["growth"]
        start = previous["update"] + 1
        total_seconds = prior[-1]["seconds"]
        if start > protocol.updates:
            return publish_metadata(path, config, model, probe, previous["update"],
                                    prior, growth, best, protocol.updates)
    runner = None
    expert_runner = None
    corpus = expert_corpus(protocol, seed, device) if start <= protocol.teacher_updates else None
    development = base.one_scenario(384, 256, "unseen", device, DEVELOPMENT_SEED + seed * 75_067)
    running = torch.zeros(len(LOSS_NAMES), device=device)
    started = time.monotonic()
    interval = 0
    for update in range(start, protocol.updates + 1):
        scene = paired_training_scene(protocol.batch, device, batch_seed(seed, update), protocol.jitter)
        mix, physical, lr = schedule(protocol, seed, update, device)
        optimizer.param_groups[0]["lr"] = lr
        if update <= protocol.teacher_updates:
            inputs = expert_minibatch(corpus, protocol.batch, batch_seed(seed, update))
            if expert_runner is None:
                expert_runner = FullBPTT(ExpertObjective(model, probe, protocol), inputs, protocol.horizon,
                                         protocol.chunk, protocol.graph)
            losses, usage = expert_runner(inputs, mix, 0.)
        else:
            if runner is None:
                expert_runner = corpus = None
                runner = FullBPTT(Objective(model, probe, protocol), scene, protocol.horizon,
                                  protocol.chunk, protocol.graph)
            losses, usage = runner(scene, mix, physical)
        if name == MODELS[0]:
            model.growing = update <= protocol.updates // 2
            model.collect_gradients()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError(f"Non-finite gradient at update {update}. Loss {losses.tolist()}")
        optimizer.step()
        if isinstance(model, RoutedFreeTopo):
            model.update_usage(usage)
        if update in growth_steps:
            growth.append({"update": update, **grow(model, optimizer, scene, growth_steps[update], len(growth_steps))})
        rate = max(1 - protocol.ema, 1 / update)
        ema_update(mean_model, model, rate, reset=update in growth_steps)
        ema_update(mean_probe, probe, rate, reset=update in growth_steps)
        running.add_(losses)
        interval += 1
        if update == start or update % protocol.eval_every == 0 or update == protocol.updates:
            metrics, _ = evaluate(mean_model, development, 256, probe=mean_probe,
                                  routing=isinstance(model, RoutedFreeTopo), graph=protocol.graph)
            candidate = metrics["safe_arrival"]["rate"]
            eligible = update >= max(protocol.updates // 2, 1)
            if (eligible and candidate > best) or not path.exists():
                if eligible:
                    best = candidate
                save(path, {"config": config, "update": update, "model": mean_model.state_dict(),
                            "probe": mean_probe.state_dict()})
            progress = {
                "update": update, "dev": metrics, "loss": dict(zip(LOSS_NAMES, (running / interval).tolist())),
                "seconds": total_seconds + time.monotonic() - started, "clipped_from": float(norm),
                "mean_teacher_action_mix": 1.0 if update <= protocol.teacher_updates else float(mix[0].mean()),
                "physics_scale": 0.0 if update <= protocol.teacher_updates else physical, "learning_rate": lr,
            }
            prior.append(progress)
            running.zero_()
            interval = 0
            resume = {"config": config, "update": update, "model": model.state_dict(), "probe": probe.state_dict(),
                      "mean_model": mean_model.state_dict(), "mean_probe": mean_probe.state_dict(),
                      "optimizer": optimizer.state_dict(), "best": best, "curve": prior, "growth": growth}
            if name == MODELS[0]:
                resume.update(hidden_score=model.hidden_score, white_score=model.white_score,
                              structure=model.structure_summary())
            save(state_path, resume)
            publish_metadata(path, config, model, probe, update, prior, growth, best, protocol.updates)
            print(f"{label} {name} s{seed} {update}/{protocol.updates} safe={candidate:.1%} "
                  f"arrival={metrics['arrival']['rate']:.1%} row_clear={metrics['row_clear']['rate']} "
                  f"correct_stop={metrics['first_stop_correct_side']['rate']} "
                  f"late_probe={metrics['probe']['late_blackout']['rate']:.1%} "
                  f"loss={progress['loss']['total']:.4f} time={progress['seconds']:.1f}s", flush=True)
    return base.json_read(meta)


def gate_file(label):
    return RUN / f"selfgen_vehicle_v3_{label}_gate.json"


def assert_checkpoint(label, name, seed, protocol):
    path = checkpoint(label, name, seed)
    meta = base.json_read(path.with_suffix(".json"))
    if (not meta["complete"] or meta["config"]["trial"] or digest(path) != meta["sha256"]
            or Protocol(**meta["config"]["protocol"]) != protocol):
        raise RuntimeError(f"Incomplete or incompatible checkpoint: {path}")
    return path, meta


def gate(label, protocol, device):
    scenes = {str(seed): base.one_scenario(512, 256, "unseen", device, seed) for seed in GATE_SEEDS}
    out = {"label": label, "protocol": asdict(protocol), "scene_seeds": GATE_SEEDS, "threshold": 0.5,
           "steps": 256, "n_per_batch": 512, "teacher": {}, "models": {}}
    for key, scene in scenes.items():
        summary, raw = evaluate(None, scene, 256)
        out["teacher"][key] = {"metrics": summary, "events": events(raw)}
    for name in MODELS:
        path, meta = assert_checkpoint(label, name, 0, protocol)
        model, probe, saved = load(path, device)
        trials = {}
        for key, scene in scenes.items():
            summary, raw = evaluate(model, scene, 256, probe=probe, routing=isinstance(model, RoutedFreeTopo))
            trials[key] = {"metrics": summary, "events": events(raw)}
        out["models"][name] = {"sha256": meta["sha256"], "checkpoint_update": saved["update"], "trials": trials}
        print(name, [row["metrics"]["safe_arrival"] for row in trials.values()], flush=True)
    out["passed"] = all(row["metrics"]["safe_arrival"]["count"] >= 256
                        for model in out["models"].values() for row in model["trials"].values())
    base.json_write(gate_file(label), out)
    return out


def require_gate(label, protocol):
    result = base.json_read(gate_file(label))
    if (not result["passed"] or Protocol(**result["protocol"]) != protocol
            or tuple(result["scene_seeds"]) != GATE_SEEDS):
        raise RuntimeError(f"Two-batch seed-0 gate has not passed for {label}")
    for name in MODELS:
        _, info = assert_checkpoint(label, name, 0, protocol)
        trials = result["models"][name]["trials"]
        if (info["sha256"] != result["models"][name]["sha256"]
                or set(trials) != {str(seed) for seed in GATE_SEEDS}
                or not all(row["metrics"]["safe_arrival"]["count"] >= 256
                           for row in trials.values())):
            raise RuntimeError(f"Gate evidence failed revalidation for {name}")


def eval_formal(label, name, seed, device, size=512):
    model, probe, saved = load(checkpoint(label, name, seed), device)
    results = {}
    for split, steps in (("seen", 256), ("unseen", 256), ("unseen", 384)):
        key = f"{split}_{steps}"
        scene_seed = 3_170_933 + (split == "unseen") * 510_661 + seed * 37_721 + steps * 41
        scene = base.one_scenario(size, steps, split, device, scene_seed)
        variants = (None, *INTERVENTIONS) if key == "unseen_256" else (None,)
        reference = None
        for variant in variants:
            metrics, raw = evaluate(model, scene, steps, probe=probe, intervention=variant,
                                    routing=isinstance(model, RoutedFreeTopo))
            result = {"scene_seed": scene_seed, "metrics": metrics, "events": events(raw)}
            if variant is not None:
                result["difference_from_reference"] = base.paired_delta(reference, raw)
            else:
                reference = raw
            results[key if variant is None else variant] = result
    base.json_write(RUN / f"selfgen_vehicle_v3_{label}_{name}_s{seed}_eval.json",
                    {"config": saved["config"], "checkpoint_update": saved["update"], "results": results})


def protocol_from_args(args):
    return Protocol(
        updates=args.updates, batch=args.batch, chunk=args.chunk, horizon=args.horizon, lr=args.lr,
        auxiliary=args.auxiliary, safety=args.safety, navigation=args.navigation, margin=args.margin,
        jitter=args.jitter, mi_cond=args.mi_cond, mi_marg=args.mi_marg, gamma=args.gamma, ema=args.ema,
        warmup_ratio=args.warmup_ratio, mix_end=args.mix_end, eval_every=args.eval_every, graph=not args.eager,
        teacher_updates=args.teacher_updates, speed_scale=args.speed_scale,
        turn_scale=args.turn_scale, sensor_grad=args.sensor_grad, branch_boost=args.branch_boost,
        local_tracking=args.local_tracking, phase_guidance=args.phase_guidance, dock_guide=args.dock_guide)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("trial", "pilot", "gate", "formal", "all"))
    parser.add_argument("--label", default="long1")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warm-start", type=lambda value: Path(value).resolve())
    parser.add_argument("--eager", action="store_true")
    for key, value in asdict(Protocol()).items():
        if key != "graph":
            parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    RUN.mkdir(parents=True, exist_ok=True)
    protocol = protocol_from_args(args)
    if args.stage in ("trial", "pilot", "all"):
        for name in args.model or MODELS:
            train(args.label, name, args.seed if args.stage == "trial" else 0,
                  protocol, args.device, trial=args.stage == "trial", warm_start=args.warm_start)
    if args.stage in ("gate", "all"):
        result = gate(args.label, protocol, args.device)
        print(f"Seed-0 gate {'passed' if result['passed'] else 'failed'}", flush=True)
        if not result["passed"]:
            raise SystemExit(2)
    if args.stage in ("formal", "all"):
        require_gate(args.label, protocol)
        for seed in SEEDS:
            for name in MODELS:
                train(args.label, name, seed, protocol, args.device)
                eval_formal(args.label, name, seed, args.device)


if __name__ == "__main__":
    main()
