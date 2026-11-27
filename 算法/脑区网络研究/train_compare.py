"""Train and evaluate the batched Micro-AGTC comparison on CPU or CUDA."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from baselines import CausalTransformer, DenseGRU, FixedRandomSparseCAN, MambaSSM, parameter_count
from freetopo_can import FreeTopoCAN
from micro_agtc import (LAYOUT_SPLITS, MicroAGTC, drive_losses, evaluation_metrics,
                        next_observation_target, stack_transitions, swap_decoy_charger_objects)


MODELS = {
    "freetopo": FreeTopoCAN, "dense_gru": DenseGRU, "fixed_sparse": FixedRandomSparseCAN,
    "mamba_ssm": MambaSSM, "causal_transformer": CausalTransformer,
}
LOSS_WEIGHTS = {
    "goal_loss": 1.0, "collision_loss": 5.0, "battery_loss": 2.0,
    "action_reg": 1.0, "pre_action_reg": 1.0, "world_loss": 1.0,
    "topology_loss": 0.002, "routing_loss": 0.5,
}


def resolve_device(parser, choice):
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires an available CUDA device")
    return torch.device(choice)


def rollout(env, model, batch_size, scene_rng, *, noise_rng=None, evaluation=False,
            loss_weights=None, curriculum=1.0, layout_split=None, observation_gradient_scale=1.0):
    scene, world = env.reset(batch_size, generator=scene_rng, evaluation=evaluation,
                             curriculum=curriculum, layout_split=layout_split)
    steps = env.T_eval if evaluation else env.T_train
    noise = _rollout_noise(env, batch_size, steps, noise_rng)
    return rollout_scene(env, model, scene, world, noise, evaluation=evaluation, loss_weights=loss_weights,
                         observation_gradient_scale=observation_gradient_scale)


def _rollout_noise(env, batch_size, steps, noise_rng):
    if noise_rng is None:
        return None
    return torch.randn(steps, batch_size, 3, generator=noise_rng, device=env.device, dtype=env.dtype)


def rollout_scene(env, model, scene, world, noise, *, evaluation=False, loss_weights=None,
                  observation_gradient_scale=1.0):
    initial_battery = world.battery
    batch_size = initial_battery.shape[0]
    state = model.initial_state(batch_size)
    obs = env.observe(scene, world)
    steps = env.T_eval if evaluation else env.T_train
    transitions, errors, wakes, probabilities, pre_actions = [], [], [], [], []
    if evaluation:
        transitions.append(env.measure(scene, world, obs, world.position.new_zeros(batch_size, 3),
                                       torch.zeros_like(initial_battery, dtype=torch.bool)))
    for t in range(steps):
        model_obs = obs
        if observation_gradient_scale != 1.0:
            model_obs = {}
            for name, value in obs.items():
                detached = value.detach()
                model_obs[name] = detached + observation_gradient_scale * (value - detached)
        result = model.step(model_obs, state, noise=None if noise is None else noise[t])
        pre_actions.append(model.pre_action)
        state = result.state
        compute_frac = result.awake.float().mean(dim=-1)
        world, obs, transition = env.step(scene, world, result.action, compute_frac)
        errors.append(F.mse_loss(result.world_pred, next_observation_target(obs).detach()))
        transitions.append(transition)
        wakes.append(result.hard_det)
        probabilities.append(result.wake_probs)

    trace = stack_transitions(transitions)
    losses = drive_losses(trace, torch.stack(errors).mean())
    losses["pre_action_reg"] = 2e-3 * (torch.stack(pre_actions).abs() - 2.0).relu().square().mean()
    hard_det = torch.stack(wakes)
    probs = torch.stack(probabilities)
    awake_usage = hard_det.float().mean(dim=(0, 1))
    soft_usage = probs.mean(dim=(0, 1))
    densities = {}
    if isinstance(model, FreeTopoCAN):
        densities = model.topology_densities()
    # Frozen topology has no optimization penalty. Report its densities separately.
    losses["topology_loss"] = sum(densities.values()) if type(model) is FreeTopoCAN else soft_usage.new_zeros(())
    losses["routing_loss"] = model.routing_regularizer(hard_det, probs) if type(model) is FreeTopoCAN else soft_usage.new_zeros(())
    # Earlier checkpoints supply loss weights without the pre-action term.
    weights = LOSS_WEIGHTS if loss_weights is None else {**LOSS_WEIGHTS, **loss_weights}
    total = sum(weights[name] * loss for name, loss in losses.items())
    stats = {**losses, **densities, "total_loss": total,
             "min_usage": awake_usage.min(), "max_usage": awake_usage.max(),
             "mean_awake_k": hard_det.float().sum(dim=-1).mean()}
    if evaluation:
        stats.update(evaluation_metrics(trace, initial_battery))
        stats.update({
            "ever_reached_goal": (trace.goal_distance < 0.55).any(dim=0).float().mean(),
            "any_charge_rate": trace.charged.any(dim=0).float().mean(),
            "final_battery_mean": trace.battery[-1].mean(),
            "final_goal_distance_mean": trace.goal_distance[-1].mean(),
            "closest_charger_distance_mean": trace.charger_distance.amin(dim=0).mean(),
        })
    for i, (hard_usage, prob) in enumerate(zip(awake_usage.detach(), soft_usage.detach())):
        stats[f"awake_{i}"] = hard_usage
        stats[f"prob_{i}"] = prob
    return total, stats


@torch.no_grad()
def swap_invariance_audit(env, model, episodes: int, seed: int, *,
                          layout_split: str = "train") -> dict[str, float | int | str]:
    was_training = model.training
    model.eval()
    try:
        rng = torch.Generator(device=env.device).manual_seed(seed)
        scene, initial = env.reset(episodes, generator=rng, evaluation=True, layout_split=layout_split)
        swapped = scene._replace(objects=swap_decoy_charger_objects(scene))
        high = initial.battery >= 0.45
        count = int(high.sum())
        report = dict(layout_split=layout_split, seed=seed, episodes=episodes, n_high_battery=count)
        for name, physics, visual in (("standard", scene, scene), ("swap_cues_only", scene, swapped),
                                      ("swap_decoy_charger", swapped, swapped)):
            world = initial
            state = model.initial_state(episodes)
            obs = env.observe(physics, world)
            first = env.measure(physics, world, obs, world.position.new_zeros(episodes, 3),
                                torch.zeros_like(high))
            distances, collisions = [first.goal_distance], [first.collided]
            for _ in range(env.T_eval):
                if visual is not physics:
                    obs = env.observe(visual, world)
                out = model.step(obs, state)
                state = out.state
                world, obs, transition = env.step(physics, world, out.action, out.awake.float().mean(-1))
                distances.append(transition.goal_distance)
                collisions.append(transition.collided)
            reached = (torch.stack(distances[-10:]) < 0.55).any(dim=0)
            safe = ~torch.stack(collisions).any(dim=0)
            report[f"{name}_late_rate"] = int((reached & high).sum()) / max(count, 1)
            report[f"{name}_safe_late_rate"] = int((reached & safe & high).sum()) / max(count, 1)
        report["drop_cues_only"] = report["standard_late_rate"] - report["swap_cues_only_late_rate"]
        report["drop_decoy_charger"] = report["standard_late_rate"] - report["swap_decoy_charger_late_rate"]
        return report
    finally:
        model.train(was_training)


def _host_stats(stats):
    values = torch.stack(tuple(stats.values())).detach().tolist()
    return dict(zip(stats, values))


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _train(model_name, seed, args, namespaced_output, *, graph_factory=None):
    torch.manual_seed(seed)
    model_kwargs = {}
    if model_name in ("freetopo", "fixed_sparse"):
        model_kwargs = {
            "use_input_ema": args.input_ema, "use_block_fwp": args.block_fwp,
            "use_pred_err": args.pred_err, "use_signed_graph": args.signed_graph,
            "fwp_dim": args.fwp_dim,
            "use_adaptive_k": args.adaptive_k, "k_min": args.k_min, "k_max": args.k_max,
            "k_target": args.k_target, "use_global_mod": args.global_mod,
        }
        if getattr(args, "task_query_readout", False) and model_name == "freetopo":
            model_kwargs["use_task_query_readout"] = True
            model_kwargs["task_query_mode"] = args.task_query_mode
    if model_name == "mamba_ssm" and getattr(args, "stable_mamba", False):
        model_kwargs["stable_discretization"] = True
    model = MODELS[model_name](**model_kwargs).to(args.device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            group = no_decay if name in ("ema_logits", "tau_logits", "route_threshold") else decay
            group.append(param)
    groups = [{"params": decay}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups, lr=args.lr, fused=args.device.type == "cuda")
    scheduler = _lr_scheduler(optimizer, args)
    loss_weights = {**LOSS_WEIGHTS,
                    "world_loss": args.world_weight, "battery_loss": args.battery_weight,
                    "routing_loss": args.routing_weight, "topology_loss": args.topology_weight,
                    "collision_loss": args.collision_weight,
                    "goal_loss": getattr(args, "goal_weight", LOSS_WEIGHTS["goal_loss"])}
    navigation_only = getattr(args, "navigation_only", False)
    env = MicroAGTC(device=args.device, navigation_only=navigation_only)
    scene_rng = torch.Generator(device=args.device).manual_seed(seed + 10_000)
    noise_rng = torch.Generator(device=args.device).manual_seed(seed + 20_000)
    eval_rng = torch.Generator(device=args.device).manual_seed(seed + 1_000_000)
    history = []
    intermediate_steps = set(getattr(args, "eval_at", ()))
    intermediate = {}
    ramp_steps = min(args.curriculum_frac * args.steps, max(1, args.steps - 1))
    started = perf_counter()
    gradient_clip = getattr(args, "gradient_clip", 1.0)
    observation_gradient_scale = getattr(args, "observation_gradient_scale", 1.0)
    graph = None if graph_factory is None else graph_factory(env, model, args.batch_size, loss_weights,
                                                             args.layout_split, observation_gradient_scale)
    for step in range(1, args.steps + 1):
        if graph is None:
            optimizer.zero_grad(set_to_none=True)
        curriculum = min(1.0, (step - 1) / ramp_steps) if ramp_steps else 1.0
        if graph is None:
            loss, stats = rollout(env, model, args.batch_size, scene_rng, noise_rng=noise_rng,
                                  loss_weights=loss_weights, curriculum=curriculum, layout_split=args.layout_split,
                                  observation_gradient_scale=observation_gradient_scale)
            loss.backward()
        else:
            stats = graph(scene_rng, noise_rng, curriculum)
        snapshot = step in (1, args.steps) or step % max(1, args.steps // 10) == 0
        grad_groups = {}
        if snapshot:
            for name, param in model.named_parameters():
                if param.grad is None:
                    continue
                group = name.split(".")[0]
                norm_squared = param.grad.detach().norm().square()
                grad_groups[group] = grad_groups.get(group, 0.0) + norm_squared
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, gradient_clip, error_if_nonfinite=True)
        record = _host_stats({**stats, "grad_norm": grad_norm})
        if not all(math.isfinite(value) for value in record.values()):
            raise FloatingPointError(f"{model_name} seed={seed} step={step}: nonfinite rollout statistics")
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        if step < args.steps:
            scheduler.step()
        record = {"step": step, **record, "lr": lr, "curriculum": curriculum}
        history.append(record)
        if snapshot:
            fields = " ".join(f"{name}={value:.6f}" for name, value in record.items()
                              if name != "step" and not name.startswith(("awake_", "prob_")))
            norms = torch.stack(tuple(grad_groups.values())).sqrt().tolist()
            record["gradient_groups"] = dict(zip(grad_groups, norms))
            print(f"{model_name} seed={seed} {step}/{args.steps} {fields}", flush=True)
        if step in intermediate_steps and step != args.steps:
            model.eval()
            episodes = args.eval_episodes or args.batch_size
            probe_rng = torch.Generator(device=args.device).manual_seed(eval_rng.initial_seed())
            with torch.no_grad():
                _, probe = rollout(env, model, episodes, probe_rng, evaluation=True,
                                   loss_weights=loss_weights, layout_split=args.layout_split)
            model.train()
            intermediate[str(step)] = _host_stats(probe)
            namespaced_output.mkdir(parents=True, exist_ok=True)
            _write_json(namespaced_output / "intermediate.json", intermediate)
            print(f"{model_name} seed={seed} intermediate step={step} "
                  f"reached_goal={intermediate[str(step)]['reached_goal']:.4f}", flush=True)

    if args.device.type == "cuda":
        torch.cuda.synchronize(args.device)
    training_seconds = perf_counter() - started
    if not all(p.isfinite().all() for p in model.parameters()):
        raise FloatingPointError(f"{model_name} seed={seed}: nonfinite parameters")
    model.eval()
    with torch.no_grad():
        _, eval_stats = rollout(env, model, args.eval_episodes or args.batch_size, eval_rng,
                                evaluation=True, loss_weights=loss_weights, layout_split=args.layout_split)
    evaluation = _host_stats(eval_stats)
    if not all(math.isfinite(value) for value in evaluation.values()):
        raise FloatingPointError(f"{model_name} seed={seed}: nonfinite evaluation statistics")
    keys = ("reached_goal", "avoided_collision", "occluded_reach_rate", "low_bat_charge_rate",
            "survived_battery", "target_scanned_ratio")
    fields = " ".join(f"{name}={evaluation[name]:.4f}" for name in keys)
    print(f"{model_name} seed={seed} eval {fields} training_seconds={training_seconds:.2f}", flush=True)
    meta = {
        "layout_split": args.layout_split, "model": model_name, "seed": seed, "steps": args.steps, "batch_size": args.batch_size,
        "lr": args.lr, "min_lr": args.min_lr, "eval_episodes": args.eval_episodes or args.batch_size,
        "threads": torch.get_num_threads(), "device": str(args.device),
        "torch_version": str(torch.__version__), "parameter_count": parameter_count(model),
        "trainable_parameter_count": parameter_count(model, trainable_only=True),
        "training_seconds": training_seconds, "train_horizon": env.T_train, "eval_horizon": env.T_eval,
        "train_heading_curriculum": args.curriculum_frac > 0,
        "curriculum_frac": args.curriculum_frac,
        "model_kwargs": model_kwargs, "warmup_steps": args.warmup_steps,
        "navigation_only": navigation_only, "gradient_clip": gradient_clip,
        "observation_gradient_scale": observation_gradient_scale,
        "cuda_graph": graph is not None,
        "intermediate_evaluation": intermediate,
        "scene_seed": scene_rng.initial_seed(), "noise_seed": noise_rng.initial_seed(),
        "evaluation_seed": eval_rng.initial_seed(), "loss_weights": loss_weights, "evaluation": evaluation,
    }
    if args.layout_split == "train":
        episodes = args.eval_episodes or args.batch_size
        eval_unseen_rng = torch.Generator(device=args.device).manual_seed(seed + 2_000_000)
        with torch.no_grad():
            _, unseen_stats = rollout(env, model, episodes, eval_unseen_rng, evaluation=True,
                                      loss_weights=loss_weights, layout_split="unseen")
        unseen = _host_stats(unseen_stats)
        meta["evaluation_unseen"] = unseen
        meta["evaluation_unseen_seed"] = eval_unseen_rng.initial_seed()
        print(f"{model_name} seed={seed} eval_unseen " +
              " ".join(f"{name}={unseen[name]:.4f}" for name in keys), flush=True)
        for label, split, offset in (("seen", "train", 3_000_000), ("unseen", "unseen", 4_000_000)):
            report = swap_invariance_audit(env, model, episodes, seed + offset, layout_split=split)
            meta[f"swap_invariance_{label}"] = report
            print(f"{model_name} seed={seed} swap_invariance {label} n_high={report['n_high_battery']} "
                  f"drop_cues_only={report['drop_cues_only']:.4f} "
                  f"drop_decoy_charger={report['drop_decoy_charger']:.4f}", flush=True)
    namespaced_output.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "meta": meta}, namespaced_output / "checkpoint.pt")
    _write_json(namespaced_output / "history.json", history)
    _write_json(namespaced_output / "meta.json", meta)


def _lr_scheduler(optimizer, args):
    if args.warmup_steps == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.steps - 1), eta_min=args.min_lr)

    def multiplier(update):
        if update < args.warmup_steps:
            return (update + 1) / args.warmup_steps
        progress = (update + 1 - args.warmup_steps) / (args.steps - args.warmup_steps)
        floor = args.min_lr / args.lr
        return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout-split", choices=LAYOUT_SPLITS, default="legacy")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--min-lr", type=float, help="cosine endpoint; defaults to a constant learning rate")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--input-ema", action="store_true")
    parser.add_argument("--block-fwp", action="store_true")
    parser.add_argument("--pred-err", action="store_true")
    parser.add_argument("--signed-graph", action="store_true")
    parser.add_argument("--fwp-dim", type=int, default=16)
    parser.add_argument("--adaptive-k", action="store_true")
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=8)
    parser.add_argument("--k-target", type=float, default=4.0)
    parser.add_argument("--global-mod", action="store_true")
    parser.add_argument("--task-query-readout", action="store_true",
                        help="enable learned task-conditioned microcolumn readout in FreeTopo")
    parser.add_argument("--task-query-mode", choices=("readout", "route", "binding"), default="binding")
    parser.add_argument("--navigation-only", action="store_true",
                        help="diagnostic split with fixed full battery and no temporary occlusion")
    parser.add_argument("--stable-mamba", action="store_true", help="use bounded stable Mamba discretization")
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--observation-gradient-scale", type=float, default=1.0,
                        help="attenuate only the backward path through policy observations")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--eval-episodes", type=int)
    parser.add_argument("--eval-at", type=int, nargs="*", default=(),
                        help="also evaluate these training updates on the configured layout")
    parser.add_argument("--curriculum-frac", type=float, default=0.45,
                        help="fraction of training used to ramp the minimum yaw and occlusion difficulty")
    parser.add_argument("--train-heading-curriculum", action="store_true", help=argparse.SUPPRESS)
    for term in ("world", "battery", "routing", "topology", "collision", "goal"):
        parser.add_argument(f"--{term}-weight", type=float, default=LOSS_WEIGHTS[f"{term}_loss"])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    return parser


def parse_args(parser, argv=None):
    args = parser.parse_args(argv)
    args.device = resolve_device(parser, args.device)
    if args.min_lr is None:
        args.min_lr = args.lr
    if (min(args.steps, args.batch_size, args.threads, args.fwp_dim) < 1
            or (args.adaptive_k and not 1 <= args.k_min <= args.k_target <= args.k_max <= 16)
            or not 0 <= args.warmup_steps <= args.steps
            or (args.eval_episodes is not None and args.eval_episodes < 1)
            or not all(1 <= step <= args.steps for step in args.eval_at)
            or not 0 <= args.curriculum_frac <= 1
            or not 0 < args.min_lr <= args.lr < float("inf")
            or not 0 < args.gradient_clip < float("inf")
            or not 0 <= args.observation_gradient_scale <= 1
            or not all(0 <= weight < float("inf")
                       for weight in (args.world_weight, args.battery_weight,
                                      args.routing_weight, args.topology_weight, args.collision_weight,
                                      args.goal_weight))):
        parser.error("invalid counts, learning rates, curriculum fraction, or loss weights")
    args.output = args.output.resolve()
    if not args.output.is_relative_to(Path(__file__).resolve().parent):
        parser.error("--output must be inside the brain-network research directory")
    return args


def main():
    args = parse_args(make_parser())
    torch.set_num_threads(args.threads)
    for name in args.models:
        for seed in args.seeds:
            _train(name, seed, args, args.output / f"{name}_seed{seed}")


if __name__ == "__main__":
    main()
