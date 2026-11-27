"""The v5 DAgger, Seed 0 gate and paired closed-loop evaluation entry point."""

import argparse
from dataclasses import fields
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import torch
from torch.nn import functional as F

import selfgen_vehicle_v5_control as control
import selfgen_vehicle_v5_env as env
from selfgen_vehicle_v5_models import Columns, MODELS, make


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "selfgen_vehicle_v5"
HORIZON = 160
GATE_SEEDS = (9_775_209, 9_954_679)
LIMITS = dict(safe_arrival=.60, row_clear=.80, low_charge=.90, correct_exit=.85)
PILOTS = (MODELS[2], MODELS[0])
INTERVENTIONS = ("swap_cues_only", "swap_decoy_charger", "relocate_decoy_charger")


def save_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_path(name, seed, label):
    return RUN / f"selfgen_vehicle_v5_{label}_{name}_s{seed}.pt"


def load(path, device):
    saved = torch.load(path, weights_only=True, map_location=device)
    model = make(saved["model"], saved["seed"]).to(device)
    model.load_state_dict(saved["weights"])
    return model.eval(), saved


def copy_scene(dst, src):
    for field in fields(dst):
        target, value = getattr(dst, field.name), getattr(src, field.name)
        if isinstance(target, torch.Tensor):
            target.copy_(value)
        elif target != value:
            raise ValueError(f"static scene field {field.name} differs")


def copy_state(dst, src):
    for before, after in zip(dst, src, strict=True):
        if isinstance(before, torch.Tensor):
            before.copy_(after)
        else:
            copy_state(before, after)


def clone_state(value):
    if isinstance(value, torch.Tensor):
        return value.clone()
    leaves = [clone_state(x) for x in value]
    return type(value)(*leaves) if hasattr(value, "_fields") else tuple(leaves)


def train_scenario(batch, seed, device, shift=None):
    scene = env.sample(batch, seed, device, shift=shift)
    short = torch.arange(batch, device=device) < batch // 3
    compact = torch.where(short, 80 - scene.duration, 0)
    scene.exit += .225 * compact
    scene.duration += compact
    # Preserve each plant's fraction of the total travel when compacting.
    new = scene.exit - env.ENTRY
    old = new - .225 * compact
    scene.obstacle[..., 0] = env.ENTRY + (scene.obstacle[..., 0] - env.ENTRY) * (new / old)[:, None]
    scene.goals[..., 0] += .225 * compact[:, None]
    return scene


def objective(model, scene, *, horizon=HORIZON, deployed=None):
    q = env.reset(scene)
    obs = env.observe(q, scene, 0)
    servo = control.reset(obs)
    state = model.initial(obs)
    weights = model.prepare()
    expected = env.target_class(scene)
    true_bits = torch.stack((expected // 2, expected % 2), -1).float()
    goal_losses, aux_losses, action_losses, safety_losses, prediction_losses = [], [], [], [], []
    probabilities, routes, correct = [], [], []
    for t in range(horizon):
        # Forward uses exactly the observed value. Scale geometric Jacobians
        # at grazing intersections without detaching vehicle or model state.
        sensor = obs.detach() + .06 * (obs - obs.detach())
        pred, state = model(sensor, state, weights)
        if deployed is not None:
            pred, state = deployed(t, sensor, pred, state)
        motor, servo = control.action(sensor, servo, pred.goal, pred.residual)
        with torch.no_grad():
            expert = env.teacher(q, scene)
            relevant = ~q.hit & (q.first_stop < 0)
        learner = env.advance(q, motor, scene, t)
        action_loss = F.smooth_l1_loss(motor, expert, reduction="none", beta=.12).mean(-1)
        safety = ((.078 - env.clearance(learner.x, learner.y, learner.heading, scene)).relu() / .078).square()
        if t >= 2:
            known = relevant.to(obs.dtype) * (.20 if scene.rule and t < 8 else 1.)
            goal_losses.append((F.cross_entropy(pred.goal, expected, reduction="none") * known).mean())
            aux_losses.append((F.binary_cross_entropy_with_logits(pred.aux, true_bits,
                              reduction="none").mean(-1) * known).mean())
            correct.append(((pred.goal.argmax(-1) == expected) & relevant).float().mean())
        action_losses.append((action_loss * relevant).mean())
        safety_losses.append((safety * relevant).mean())
        next_obs = env.observe(learner, scene, t + 1)
        prediction_losses.append(F.smooth_l1_loss(pred.predict, next_obs.detach(), beta=.15))
        if isinstance(model, Columns):
            probabilities.append(pred.probability)
            routes.append(pred.route)
        q, obs = learner, next_obs
    goal, aux, action, safety, prediction, accuracy = (
        torch.stack(items).mean() for items in (goal_losses, aux_losses, action_losses,
                                               safety_losses, prediction_losses, correct))
    mi = goal.new_zeros(())
    usage = goal.new_zeros(1)
    if routes:
        probs = torch.cat(probabilities)
        avg = probs.mean(0)
        mi = -(avg * avg.clamp_min(1e-12).log()).sum() + (probs * probs.clamp_min(1e-12).log()).sum(-1).mean()
        usage = torch.cat(routes).mean(0)
    loss = goal + .35 * aux + .65 * action + .20 * safety + .08 * prediction - .02 * mi
    return torch.stack((loss, goal, aux, action, safety, prediction, accuracy, mi)), usage


class TrainGraph:
    def __init__(self, model, specimen, optimizer, horizon):
        self.model, self.scene, self.optimizer, self.horizon = model, specimen, optimizer, horizon
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            optimizer.zero_grad(set_to_none=True)
            stats, _ = objective(model, specimen, horizon=horizon)
            stats[0].backward()
        torch.cuda.current_stream().wait_stream(stream)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph):
            self.stats, self.usage = objective(model, specimen, horizon=horizon)
            self.stats[0].backward()

    def __call__(self, scene):
        copy_scene(self.scene, scene)
        self.graph.replay()
        return self.stats, self.usage


@torch.inference_mode()
def evaluate(model, scene, *, graph=True, details=False):
    q = clone_state(env.reset(scene))
    xt = env.observe(q, scene, 0)
    p, memory = clone_state(control.reset(xt)), clone_state(model.initial(xt))
    t = torch.zeros((), device=xt.device, dtype=torch.long)
    weights = model.prepare()
    route_counts = xt.new_zeros((len(xt), 4, 16))
    minimum = int(scene.duration.max())
    steps = math.ceil(minimum * 1.86) + 105
    if scene.drag < .50:
        steps = 2 * minimum + 120
    last_goal = xt.new_zeros((len(xt), 4))
    cue_samples = xt.new_zeros((len(xt), 3))
    blackout_count = torch.zeros_like(scene.duration)

    def tick():
        x = env.observe(q, scene, t)
        pred, h = model(x, memory, weights)
        motor, servo = control.action(x, p, pred.goal, pred.residual)
        nxt = env.advance(q, motor, scene, t)
        if details:
            shade = env.camera_blackout(q, scene, t)
            blackout_count.add_(shade)
            phase = torch.where(q.shade < 0, torch.where(t < 5, 0, 1), torch.where(shade, 2, 3))
            if isinstance(model, Columns):
                route_counts.scatter_add_(1, phase[:, None, None].expand(-1, 1, 16), pred.route[:, None, :])
            assignment = pred.aux > 0
            correct = assignment == torch.stack((env.target_class(scene) // 2,
                                                  env.target_class(scene) % 2), -1).bool()
            read = (q.shade >= 0) & (t - q.shade == scene.duration - 1)
            cue_samples.copy_(torch.where(read[:, None],
                              torch.cat((correct, correct.all(-1, keepdim=True)), -1), cue_samples))
            last_goal.copy_(p.goal)
        copy_state(q, nxt)
        copy_state(p, servo)
        copy_state(memory, h)
        t.add_(1)

    if graph and xt.is_cuda:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            tick()
        torch.cuda.current_stream().wait_stream(stream)
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):
            tick()
        # Capture kernels are recorded, not executed. Replace warm-up state.
        copy_state(q, env.reset(scene))
        copy_state(p, control.reset(xt))
        copy_state(memory, model.initial(xt))
        for tensor in (t, route_counts, last_goal, cue_samples, blackout_count):
            tensor.zero_()
        for _ in range(steps):
            capture.replay()
    else:
        for _ in range(steps):
            tick()
    results = env.outcomes(q, scene)
    counts = {name: int(value.sum()) for name, value in results.items()}
    counts.update(n=len(xt), elapsed_ticks=steps)
    metrics = {name: counts[name] / max(1, counts["low"] if name == "low_charge" else counts["n"])
               for name in LIMITS}
    payload = {"counts": counts, "metrics": metrics, "passed": all(metrics[m] >= v for m, v in LIMITS.items())}
    if details:
        payload.update(blackout_ticks=int(blackout_count.min()), cue_accuracy=cue_samples.mean(0).tolist(),
                       cue_correct_at_end=cue_samples.cpu().tolist(),
                       min_gap=q.min_gap.cpu().tolist(), stop_class=q.first_stop.cpu().tolist(),
                       target=env.target_class(scene).cpu().tolist(),
                       safe=results["safe_arrival"].cpu().tolist(),
                       charged=results["low_charge"].cpu().tolist(),
                       choices=last_goal.argmax(-1).cpu().tolist(),
                       route_by_phase=route_counts.cpu().tolist() if isinstance(model, Columns) else None)
        if hasattr(model, "novelty_flags"):
            payload["novelty_rate"] = model.novelty_flags(memory).float().mean(0).tolist()
    return payload


def fit(name, seed, label, device, updates, batch, lr, graph, horizon):
    output = checkpoint_path(name, seed, label)
    if output.exists():
        model, prior = load(output, device)
        if (prior["updates"], prior["batch"], prior["lr"], prior["horizon"]) != (updates, batch, lr, horizon):
            raise ValueError(f"{output.name} has different settings: use a new label")
        return output
    start = time.perf_counter()
    model = make(name, seed).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.002, fused=device == "cuda")
    rng = 3_130_971 + 400_009 * seed
    graph_fn = TrainGraph(model, train_scenario(batch, rng, device), optimizer, horizon) if graph else None
    history, growth = [], []
    events = {round((updates // 2) * i / 8): i for i in range(1, 9)}
    for step in range(1, updates + 1):
        scene = train_scenario(batch, rng + step * 293, device)
        if graph_fn:
            stats, usage = graph_fn(scene)
        else:
            optimizer.zero_grad(set_to_none=True)
            stats, usage = objective(model, scene, horizon=horizon)
            stats[0].backward()
        if isinstance(model, Columns):
            model.collect()
            if step <= updates // 2:
                model.ema.lerp_(usage.detach(), .095)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if isinstance(model, Columns) and model.develop and step in events:
            with torch.no_grad():
                x = env.observe(env.reset(scene), scene, 0)
                state = model.initial(x)
                before, _ = model(x, state, model.prepare())
                budget = model.grow(optimizer, events[step])
                after, _ = model(x, state, model.prepare())
                jump = float((before.goal - after.goal).abs().max())
                growth.append(dict(step=step, budget=budget, reset_forward_jump=jump))
        if isinstance(model, Columns) and step == updates // 2:
            model.growing = False
        if step == 1 or step % 8 == 0 or step == updates:
            row = {"update": step, "stats": stats.detach().tolist(), "norm": float(norm),
                   "seconds": time.perf_counter() - start}
            history.append(row)
            print(f"{name} s{seed} {step}/{updates} goal={row['stats'][1]:.3f} "
                  f"accuracy={row['stats'][6]:.3f} {row['seconds']:.1f}s", flush=True)
    report = dict(model=name, seed=seed, batch=batch, updates=updates, lr=lr, horizon=horizon,
                  macs=model.macs(), history=history, growth=growth, cuda_graph=bool(graph_fn),
                  hardware=torch.cuda.get_device_name() if device == "cuda" else platform.machine())
    temp = output.with_suffix(".pt.part")
    torch.save({**report, "weights": model.state_dict()}, temp)
    temp.replace(output)
    save_json(output.with_suffix(".json"), report)
    return output


def gate(label, device, graph):
    result = {}
    for name in PILOTS:
        path = checkpoint_path(name, 0, label)
        model, saved = load(path, device)
        result[name] = {"sha256": sha256(path), "cases": [
            dict(seed=seed, **evaluate(model, env.sample(512, seed, device, "unseen"), graph=graph))
            for seed in GATE_SEEDS], "updates": saved["updates"], "horizon": saved["horizon"]}
    passed = all(e["passed"] for row in result.values() for e in row["cases"])
    payload = {"passed": passed, "limits": LIMITS, "models": result}
    save_json(RUN / f"selfgen_vehicle_v5_{label}_gate.json", payload)
    print(json.dumps(payload, indent=2), flush=True)
    return passed


def require_gate(label):
    path = RUN / f"selfgen_vehicle_v5_{label}_gate.json"
    run = json.loads(path.read_text(encoding="utf-8"))
    if not run["passed"]:
        raise RuntimeError("Stage 1 gate did not pass")
    for name in PILOTS:
        evidence = run["models"][name]
        if evidence["sha256"] != sha256(checkpoint_path(name, 0, label)) or evidence["horizon"] != HORIZON:
            raise RuntimeError("Gate checkpoints are stale or the full training horizon was not used")


def formal(label, device, graph, batch=512):
    require_gate(label)
    for seed in range(3):
        for name in MODELS:
            ckpt = checkpoint_path(name, seed, label)
            path = ckpt.with_name(ckpt.stem + "_evaluation.json")
            if path.exists():
                continue
            model, saved = load(ckpt, device)
            result = dict(model=name, seed=seed, checkpoint=sha256(ckpt), cases={})
            for split, duration in (("seen", 256), ("unseen", 256), ("unseen", 384)):
                scene_seed = 12_749_863 + 1_826_871 * seed + duration * 11
                scene = env.sample(batch, scene_seed, device, split, duration=duration)
                key = f"{split}_{duration}"
                result["cases"][key] = evaluate(model, scene, graph=graph, details=True)
                print(name, seed, key, result["cases"][key]["metrics"], flush=True)
            for intervention in INTERVENTIONS:
                scene_seed = 12_749_863 + 1_826_871 * seed + 256 * 11
                scene = env.sample(batch, scene_seed, device, "unseen", duration=256, intervention=intervention)
                result["cases"][intervention] = evaluate(model, scene, graph=graph, details=True)
            save_json(path, result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("pilot", "gate", "formal", "evaluate", "all"))
    p.add_argument("--label", default="study")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--models", nargs="+", choices=MODELS)
    p.add_argument("--updates", type=int, default=96)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=.004)
    p.add_argument("--horizon", type=int, default=HORIZON)
    p.add_argument("--no-graph", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    RUN.mkdir(exist_ok=True)
    graph = args.device == "cuda" and not args.no_graph
    fit_args = (args.label, args.device, args.updates, args.batch, args.lr, graph, args.horizon)
    if args.stage in ("pilot", "all"):
        for name in args.models or PILOTS:
            fit(name, 0, *fit_args)
    if args.stage in ("gate", "all"):
        if not gate(args.label, args.device, graph):
            raise SystemExit(2)
    if args.stage in ("formal", "all"):
        require_gate(args.label)
        for seed in range(3):
            for name in MODELS:
                fit(name, seed, *fit_args)
    if args.stage in ("formal", "evaluate", "all"):
        formal(args.label, args.device, graph)


if __name__ == "__main__":
    main()
