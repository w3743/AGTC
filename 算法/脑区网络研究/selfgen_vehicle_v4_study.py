"""V4 pilot, independent two-batch gate and paired three-seed training."""

import argparse
import copy
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

import selfgen_vehicle_study as base
from selfgen_vehicle_v3_eval import evaluate, events
from selfgen_vehicle_v3_model import recurrent_features
from selfgen_vehicle_v3_objective import paired_training_scene
from selfgen_vehicle_v3_study import (
    LOSS_NAMES, batch_seed, digest, ema_update, grow, milestones, save,
)
from selfgen_vehicle_v4_model import MODELS, SHAPES, VehicleFreeTopo, make_model
from selfgen_vehicle_v4_objective import FullBPTT, Objective, blend_schedule, teacher_weight


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "selfgen_vehicle_v4"
SEEDS = (0, 1, 2)
DEVELOPMENT = 7_019_407
GATE_PAIRS = ((7_310_293, 7_380_611), (7_441_249, 7_517_693), (7_613_047, 7_718_749))
PILOT_MODELS = (MODELS[2], MODELS[0])
LIMITS = {"safe_arrival": 0.50, "row_clear": 0.75, "low_charge": 0.90,
          "first_stop_correct_side": 0.85}
INTERVENTIONS = ("swap_cues_only", "swap_decoy_charger", "relocate_decoy_charger")


@dataclass(frozen=True)
class Protocol:
    updates: int = 800
    batch: int = 48
    horizon: int = 160
    chunk: int = 10
    lr: float = 0.00062
    ema: float = 0.975
    eval_every: int = 100
    graph: bool = True
    teacher_floor: float = 0.54
    assisted: float = 0.25
    mix_end: float = 0.53
    speed_scale: float = 0.22
    turn_scale: float = 0.20
    near_boost: float = 2.3
    dock_boost: float = 2.6
    branch_boost: float = 4.0
    local_tracking: float = 0.55
    auxiliary: float = 0.56
    late_boost: float = 0.50
    prediction: float = 0.06
    safety: float = 0.26
    navigation: float = 0.10
    margin: float = 0.065
    center: float = 0.10
    dock_loss: float = 0.23
    sensor_grad: float = 0.35
    physics_initial: float = 0.30
    physics_carry: float = 0.78
    jitter: float = 0.70
    mi_cond: float = 0.022
    mi_marg: float = 0.039
    gamma: float = 0.9
    entry_boost: float = 0.0
    entry_safety: float = 0.0
    phase_assist: float = 0.0
    paired_turn: float = 0.0
    pose_aux: float = 0.0
    anchor_fraction: float = 0.0
    cue_boost: float = 0.0
    compile_physics: bool = False

    def validate(self):
        if self.horizon != 160 or self.chunk < 1 or self.horizon % self.chunk or self.batch % 2 or self.batch < 4:
            raise ValueError("Use a paired batch and 160-step BPTT with an even segment partition")
        if not 0 < self.teacher_floor <= 1 or not 0 <= self.assisted < 0.5:
            raise ValueError("Online supervision must stay positive with a majority of pure trajectories")
        if not 0 <= self.anchor_fraction <= 1:
            raise ValueError("Teacher anchor fraction is relative to the assisted cohort")
        if self.updates < 2 or self.eval_every < 1:
            raise ValueError("Training requires at least two updates")


def write(path, value):
    temporary = path.with_suffix(".json.tmp")
    base.json_write(temporary, value)
    temporary.replace(path)


def run_path(label, name, seed, shape):
    suffix = shape if name in MODELS[:2] else "baseline"
    return RUN / f"selfgen_vehicle_v4_{label}_{name}_{suffix}_s{seed}.pt"


def make_probe(model, cfg):
    features = recurrent_features(model, model.initial_state(1))
    return torch.nn.Linear(features.shape[-1], 8 if cfg.pose_aux else 4, device=features.device)


def same_config(left, right):
    return ({**left, "protocol": Protocol(**left["protocol"])}
            == {**right, "protocol": Protocol(**right["protocol"])})


def load(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    config = saved["config"]
    model = make_model(config["model"], config["seed"], config["shape"]).to(device)
    if isinstance(model, VehicleFreeTopo):
        model.gamma = config["protocol"]["gamma"]
    model.load_state_dict(saved["model"])
    probe = make_probe(model, Protocol(**config["protocol"]))
    probe.load_state_dict(saved["probe"])
    return model.eval(), probe.eval(), saved


def record_metrics(model, probe, scene, horizon, graph=True, intervention=None):
    summary, raw = evaluate(model, scene, horizon, probe=probe, graph=graph,
                            routing=isinstance(model, VehicleFreeTopo), intervention=intervention)
    low = raw["low_battery"]

    def counts(eligible, occurred):
        count, size = int((eligible & occurred).sum()), int(eligible.sum())
        return {"count": count, "n": size, "rate": count / size if size else None}

    summary["row_not_entered"] = counts(torch.ones_like(low), ~raw["row_entered"])
    summary["row_collision"] = counts(raw["row_entered"], raw["row_collision"])
    summary["low_not_charged"] = counts(low, ~raw["charged"])
    summary["low_charged_without_departure"] = counts(low & raw["charged"], ~raw["departed"])
    summary["low_departed_not_reached"] = counts(low & raw["departed"], ~raw["arrived"])
    summary["wrong_first_stop"] = counts(raw["any_stop"], ~raw["first_stop_target"])
    summary["no_stop_after_row"] = counts(raw["row_exited"], ~raw["any_stop"])
    return summary, raw


def train(label, name, seed, shape, cfg, device):
    cfg.validate()
    protocol_environment(cfg)
    if name not in MODELS[:2]:
        shape = "A"
    path = run_path(label, name, seed, shape)
    meta_path = path.with_suffix(".json")
    resume_path = path.with_name(f"{path.stem}_resume.pt")
    config = {"model": name, "seed": seed, "shape": shape, "protocol": asdict(cfg), "label": label,
              "torch": str(torch.__version__), "device": device}
    if meta_path.exists():
        meta = base.json_read(meta_path)
        if not same_config(meta["config"], config):
            raise ValueError(f"Use a different label for a changed recipe: {meta_path}")
        if meta["complete"] and meta["sha256"] == digest(path):
            return meta
    model = make_model(name, seed, shape).to(device).train()
    if isinstance(model, VehicleFreeTopo):
        model.gamma = cfg.gamma
    probe = make_probe(model, cfg)
    mean_model, mean_probe = copy.deepcopy(model).eval(), copy.deepcopy(probe).eval()
    parameters = [*model.parameters(), *probe.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=cfg.lr, weight_decay=0.001, fused=device == "cuda")
    growth_steps = milestones(cfg.updates) if name == MODELS[0] else {}
    curve, growth, start, elapsed = [], [], 1, 0.0
    best = -1.0
    if resume_path.exists():
        previous = torch.load(resume_path, map_location=device, weights_only=True)
        if not same_config(previous["config"], config):
            raise ValueError(f"Incompatible resume state: {resume_path}")
        for module, key in ((model, "model"), (probe, "probe"), (mean_model, "mean_model"), (mean_probe, "mean_probe")):
            module.load_state_dict(previous[key])
        optimizer.load_state_dict(previous["optimizer"])
        if growth_steps:
            model.hidden_score.copy_(previous["hidden_score"])
            model.white_score.copy_(previous["white_score"])
        curve, growth, best = previous["curve"], previous["growth"], previous["best"]
        start = previous["update"] + 1
        elapsed = curve[-1]["seconds"]
    dev_scene = base.one_scenario(384, 256, "unseen", device, DEVELOPMENT + 75_067 * seed)
    objective = Objective(model, probe, cfg)
    runner = None
    running = torch.zeros(len(LOSS_NAMES), device=device)
    started = time.monotonic()
    interval = 0
    cuda = device == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for update in range(start, cfg.updates + 1):
        scene_seed = batch_seed(seed, update)
        scene = paired_training_scene(cfg.batch, device, scene_seed, cfg.jitter, steps=cfg.horizon)
        mix = blend_schedule(cfg, update, scene_seed, device)
        progress = (update - 1) / (cfg.updates - 1)
        lr = cfg.lr * min(1, update / 32) * (0.35 + 0.65 * (1 + math.cos(math.pi * progress)) / 2)
        optimizer.param_groups[0]["lr"] = lr
        if runner is None:
            runner = FullBPTT(objective, scene, cfg.horizon, cfg.chunk, cfg.graph)
        losses, usage = runner(scene, mix, progress)
        if growth_steps:
            model.growing = update <= cfg.updates // 2
            model.collect_gradients()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if not torch.isfinite(norm).item():
            raise FloatingPointError(f"{name} update {update} losses {losses.tolist()}")
        optimizer.step()
        if isinstance(model, VehicleFreeTopo):
            model.update_usage(usage)
        if update in growth_steps:
            growth.append({"update": update, **grow(model, optimizer, scene, growth_steps[update], len(growth_steps))})
        rate = max(1 - cfg.ema, 1 / update)
        ema_update(mean_model, model, rate, reset=update in growth_steps)
        ema_update(mean_probe, probe, rate, reset=update in growth_steps)
        running.add_(losses)
        interval += 1
        if update not in (start, cfg.updates) and update % cfg.eval_every:
            continue
        metrics, _ = record_metrics(mean_model, mean_probe, dev_scene, 256, cfg.graph)
        safe = metrics["safe_arrival"]["rate"]
        eligible = update >= cfg.updates // 2
        if not path.exists() or (eligible and safe > best):
            if eligible:
                best = safe
            save(path, {"config": config, "update": update, "model": mean_model.state_dict(),
                        "probe": mean_probe.state_dict()})
        curve.append({"update": update, "dev": metrics, "seconds": elapsed + time.monotonic() - started,
                      "loss": dict(zip(LOSS_NAMES, (running / interval).tolist(), strict=True)),
                      "teacher_weight": teacher_weight(cfg, progress), "mean_mix": float(mix[0].mean()),
                      "learning_rate": lr, "preclip_grad_norm": float(norm),
                      "peak_cuda_bytes": torch.cuda.max_memory_allocated() if cuda else None})
        running.zero_()
        interval = 0
        resume = {"config": config, "update": update, "model": model.state_dict(), "probe": probe.state_dict(),
                  "mean_model": mean_model.state_dict(), "mean_probe": mean_probe.state_dict(),
                  "optimizer": optimizer.state_dict(), "curve": curve, "growth": growth, "best": best}
        if growth_steps:
            resume.update(hidden_score=model.hidden_score, white_score=model.white_score)
        save(resume_path, resume)
        publish(path, config, curve, growth, model, probe)
        scores = " ".join(f"{key}={metrics[key]['rate']}" for key in LIMITS)
        print(f"{label} {name}/{shape} s{seed} {update}/{cfg.updates} {scores} "
              f"late={metrics['probe']['late_blackout']['rate']} {curve[-1]['seconds']:.1f}s", flush=True)
    return publish(path, config, curve, growth, model, probe)


def publish(path, config, curve, growth, model, probe):
    meta = {"config": config, "complete": curve[-1]["update"] == config["protocol"]["updates"],
            "sha256": digest(path), "curve": curve, "growth": growth,
            "parameters": sum(p.numel() for p in model.parameters()),
            "probe_parameters": sum(p.numel() for p in probe.parameters())}
    write(path.with_suffix(".json"), meta)
    return meta


def passes(metrics):
    return all(metrics[key]["rate"] is not None and metrics[key]["rate"] >= value
               for key, value in LIMITS.items())


def protocol_environment(cfg):
    if cfg.compile_physics:
        cache = RUN / "selfgen_vehicle_v4_compile_cache"
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache / "inductor"))
        os.environ.setdefault("TRITON_CACHE_DIR", str(cache / "triton"))
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")


def gate_path(label):
    return RUN / f"selfgen_vehicle_v4_{label}_gate.json"


def select_shape(label):
    def skill(shape):
        path = run_path(label, MODELS[0], 0, shape)
        meta = base.json_read(path.with_suffix(".json"))
        if not meta["complete"] or meta["sha256"] != digest(path):
            raise RuntimeError(f"Shape selection needs a completed checkpoint: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        point = next(row["dev"] for row in meta["curve"] if row["update"] == checkpoint["update"])
        return (point["safe_arrival"]["rate"],
                min((point[key]["rate"] or 0.0) / limit for key, limit in LIMITS.items()), shape == "B")

    return max(SHAPES, key=skill)


def gate(label, cfg, device, round_index, *, screening=None, shape_selection=None):
    source = shape_selection or label
    shape = select_shape(source) if screening is None else "A"
    pair = GATE_PAIRS[round_index]
    result = {"label": label, "shape": shape, "protocol": asdict(cfg), "round": round_index,
              "shape_selection": source, "limits": LIMITS, "scene_seeds": pair, "n_per_batch": 512,
              "steps": 256, "models": {}}
    scenes = {scene_seed: base.one_scenario(512, 256, "unseen", device, scene_seed) for scene_seed in pair}
    if screening is None:
        result["teacher"] = {str(key): record_metrics(None, None, scene, 256, cfg.graph)[0]
                             for key, scene in scenes.items()}
    for name in PILOT_MODELS if screening is None else (screening,):
        path = run_path(label, name, 0, shape)
        meta = base.json_read(path.with_suffix(".json"))
        if not meta["complete"] or meta["sha256"] != digest(path) or Protocol(**meta["config"]["protocol"]) != cfg:
            raise ValueError(f"Invalid gate candidate {path}")
        model, probe, saved = load(path, device)
        entry = {"sha256": meta["sha256"], "checkpoint_update": saved["update"], "batches": {}}
        for scene_seed, scene in scenes.items():
            metrics, raw = record_metrics(model, probe, scene, 256, cfg.graph)
            entry["batches"][str(scene_seed)] = {"metrics": metrics, "events": events(raw), "passed": passes(metrics)}
            print(f"gate {name}/{shape} {scene_seed}: " +
                  " ".join(f"{k}={metrics[k]['count']}/{metrics[k]['n']}" for k in LIMITS), flush=True)
        result["models"][name] = entry
    result["passed"] = screening is None and all(
        p["passed"] for item in result["models"].values() for p in item["batches"].values())
    if screening is None:
        write(gate_path(label), result)
    else:
        write(RUN / f"selfgen_vehicle_v4_{label}_{screening}_screen.json", result)
    return result


def require_gate(label):
    result = base.json_read(gate_path(label))
    shape = result["shape"]
    pair = GATE_PAIRS[result["round"]]
    if (not result["passed"] or result["limits"] != LIMITS or tuple(result["scene_seeds"]) != pair
            or result["n_per_batch"] != 512 or result["steps"] != 256
            or select_shape(result["shape_selection"]) != shape):
        raise RuntimeError("Formal runs require a valid passed seed-0 two-batch gate")
    for name in PILOT_MODELS:
        path = run_path(label, name, 0, shape)
        entry = result["models"][name]
        metadata = base.json_read(path.with_suffix(".json"))
        if (entry["sha256"] != digest(path) or not metadata["complete"]
                or Protocol(**metadata["config"]["protocol"]) != Protocol(**result["protocol"])
                or set(entry["batches"]) != {str(s) for s in pair}
                or not all(passes(p["metrics"]) and p["metrics"]["safe_arrival"]["n"] == 512
                           for p in entry["batches"].values())):
            raise RuntimeError(f"Gate evidence failed revalidation for {name}")
    return result


def eval_formal(path, device, size=512):
    model, probe, saved = load(path, device)
    seed = saved["config"]["seed"]
    results = {}
    for split, steps in (("seen", 256), ("unseen", 256), ("unseen", 384)):
        key = f"{split}_{steps}"
        scene_seed = 8_170_933 + (split == "unseen") * 510_661 + seed * 37_721 + steps * 41
        scene = base.one_scenario(size, steps, split, device, scene_seed)
        variants = (None, *INTERVENTIONS) if key == "unseen_256" else (None,)
        reference = None
        for variant in variants:
            metrics, raw = record_metrics(model, probe, scene, steps, intervention=variant)
            record = {"scene_seed": scene_seed, "metrics": metrics, "events": events(raw)}
            if variant:
                record["paired_delta"] = base.paired_delta(reference, raw)
                both = reference["any_stop"] & raw["any_stop"]
                side_changes = both & (raw["first_stop_side"] != reference["first_stop_side"])
                flips = int(side_changes.sum())
                eligible = int(both.sum())
                record["first_stop_side_changes"] = {"count": flips, "n": eligible,
                                                    "rate": flips / eligible if eligible else None}
            else:
                reference = raw
            results[key if variant is None else variant] = record
    write(path.with_name(path.stem + "_eval.json"), {"config": saved["config"], "sha256": digest(path),
          "checkpoint_update": saved["update"], "results": results})


def oracle(device):
    rows = {}
    for split, seed, steps in (("unseen", DEVELOPMENT, 256), ("train", batch_seed(0, 1), 160)):
        scene = base.one_scenario(512, steps, split, device, seed)
        metrics, raw = record_metrics(None, None, scene, steps)
        rows[split] = {"seed": seed, "steps": steps, "metrics": metrics, "events": events(raw)}
        print(f"teacher {split}: " + " ".join(f"{k}={metrics[k]['rate']}" for k in LIMITS), flush=True)
    write(RUN / "selfgen_vehicle_v4_oracle.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("oracle", "pilot", "screen", "gate", "formal"))
    parser.add_argument("--label", default="joint1")
    parser.add_argument("--round", default=0, type=int, choices=range(len(GATE_PAIRS)))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--shape", choices=SHAPES, action="append")
    parser.add_argument("--shape-selection", help="Completed earlier A/B comparison used to freeze the shape")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--compile-physics", action="store_true")
    for key, value in asdict(Protocol()).items():
        if key not in ("graph", "compile_physics"):
            parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9_-]+", args.label):
        parser.error("Use an alphanumeric run label")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    RUN.mkdir(parents=True, exist_ok=True)
    cfg = Protocol(**{k: getattr(args, k) for k in asdict(Protocol()) if k != "graph"}, graph=not args.eager)
    if args.stage == "oracle":
        oracle(args.device)
    elif args.stage == "pilot":
        for name in args.model or PILOT_MODELS:
            for shape in (args.shape or SHAPES) if name in MODELS[:2] else ("A",):
                train(args.label, name, 0, shape, cfg, args.device)
    elif args.stage == "screen":
        gate(args.label, cfg, args.device, args.round, screening=MODELS[2])
    elif args.stage == "gate":
        if not gate(args.label, cfg, args.device, args.round, shape_selection=args.shape_selection)["passed"]:
            raise SystemExit(2)
    else:
        evidence = require_gate(args.label)
        cfg = Protocol(**evidence["protocol"])
        for seed in SEEDS:
            for name in MODELS:
                shape = evidence["shape"]
                train(args.label, name, seed, shape, cfg, args.device)
                eval_formal(run_path(args.label, name, seed, shape), args.device)


if __name__ == "__main__":
    main()
