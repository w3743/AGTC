"""Paired gradient and task-binding diagnostics for the P0 study."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from p0_micro_agtc_study import HERE, RESEARCH
from audit_navigation_gap import load
from baselines import CausalTransformer, MambaSSM
from freetopo_can import FreeTopoCAN
from micro_agtc import MicroAGTC
from train_compare import LOSS_WEIGHTS, _host_stats, rollout


def gradient(model, env, seed, batch, stop_observation_gradient):
    model.zero_grad(set_to_none=True)
    current = model.step
    dt_range = []

    def dt_hook(_layer, _args, output):
        dt = torch.nn.functional.softplus(output.detach())
        dt_range.append(torch.stack((dt.min(), dt.max())))

    def step(obs, state, **kwargs):
        if stop_observation_gradient:
            obs = {name: value.detach() for name, value in obs.items()}
        return current(obs, state, **kwargs)

    scene_rng = torch.Generator(device=env.device).manual_seed(seed)
    noise_rng = torch.Generator(device=env.device).manual_seed(seed + 20_000)
    hooks = [block.dt_proj.register_forward_hook(dt_hook) for block in model.blocks]
    try:
        with patch.object(model, "step", step):
            loss, stats = rollout(env, model, batch, scene_rng, noise_rng=noise_rng,
                                  layout_split="train", loss_weights=LOSS_WEIGHTS)
            loss.backward()
    finally:
        for hook in hooks:
            hook.remove()
    group_norms = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            group = ".".join(name.split(".")[:3]) if name.startswith("blocks.") else name.split(".")[0]
            group_norms[group] = group_norms.get(group, 0.0) + float(param.grad.double().square().sum())
    dt = torch.stack(dt_range)
    return {
        "loss": float(loss.detach()), "goal_loss": float(stats["goal_loss"].detach()),
        "grad_norm": sum(group_norms.values()) ** 0.5,
        "largest_groups": sorted(((name, value ** 0.5) for name, value in group_norms.items()),
                                 key=lambda item: item[1], reverse=True)[:6],
        "softplus_dt_min": float(dt[:, 0].min()), "softplus_dt_max": float(dt[:, 1].max()),
        "raw_rate_min": min(float(block.A_log.detach().exp().min()) for block in model.blocks),
        "raw_rate_max": max(float(block.A_log.detach().exp().max()) for block in model.blocks),
    }


def mamba_gradients(device):
    env = MicroAGTC(device)
    results = []
    for model_seed in (0, 1, 2):
        torch.manual_seed(model_seed)
        models = {"initial": MambaSSM().to(device)}
        path = RESEARCH / "runs/micro_agtc_unseen_v1/mamba_ssm" / f"mamba_ssm_seed{model_seed}/checkpoint.pt"
        models["old_final"] = load(MambaSSM, path).to(device)
        for checkpoint, model in models.items():
            for horizon in (24, 48, 96):
                env.T_train = horizon
                for stable in (False, True):
                    model.stable_discretization = stable
                    conditions = {}
                    for cut in (False, True):
                        record = gradient(model, env, 73819 + model_seed, 64, cut)
                        conditions["obs_detached" if cut else "closed_loop"] = record
                    if abs(conditions["closed_loop"]["loss"] - conditions["obs_detached"]["loss"]) > 1e-6:
                        raise RuntimeError("observation-gradient intervention changed forward trajectories")
                    results.append(dict(seed=model_seed, checkpoint=checkpoint, horizon=horizon,
                                        stable_discretization=stable, **conditions))
        print(f"Mamba gradient diagnostic seed {model_seed} done", flush=True)
    return results


@torch.no_grad()
def binding_audit(device, entries):
    env = MicroAGTC(device, navigation_only=True)
    size, seed = 512, 9241511
    results = []
    for label, model_type, checkpoint in entries:
        model = load({"freetopo": FreeTopoCAN, "causal_transformer": CausalTransformer,
                      "mamba_ssm": MambaSSM}[model_type], checkpoint).to(device).eval()
        for split in ("train", "unseen"):
            scene, initial = env.reset(size, generator=torch.Generator(device=device).manual_seed(seed),
                                       layout_split=split, evaluation=True)
            success = []
            row = dict(model=label, layout_split=split, seed=seed, pairs=size,
                       checkpoint=str(Path(checkpoint).resolve().relative_to(HERE)))
            for rule in (0, 1):
                world = initial
                instruction = scene._replace(rule=torch.full_like(scene.rule, rule))
                state = model.initial_state(size)
                obs = env.observe(instruction, world)
                late = []
                for step in range(env.T_eval):
                    out = model.step(obs, state)
                    state = out.state
                    world, obs, _ = env.step(instruction, world, out.action, out.awake.float().mean(-1))
                    if step >= env.T_eval - 10:
                        late.append((world.position[:, None] - scene.objects[:, :2]).norm(dim=-1))
                reached = torch.stack(late).amin(dim=0) < 0.55
                success.append(reached[:, rule])
                row[f"goal_{rule}"] = float(reached[:, rule].float().mean())
                row[f"wrong_only_{rule}"] = float((reached[:, 1 - rule] & ~reached[:, rule]).float().mean())
            row["both_commands_correct"] = float((success[0] & success[1]).float().mean())
            results.append(row)
            print(label, split, row["both_commands_correct"], flush=True)
    return results


@torch.no_grad()
def query_audit(device, entries):
    env = MicroAGTC(device)
    results = []
    fields = ("reached_goal", "normal_reached_goal", "low_battery_charge_rate", "avoided_collision")
    for label, model_type, checkpoint in entries:
        if model_type != "freetopo":
            raise ValueError("query intervention requires FreeTopo TaskQuery checkpoints")
        model = load(FreeTopoCAN, checkpoint).to(device).eval()
        query = model.task_query
        if query is None or query.mode != "binding":
            raise ValueError("query intervention requires task_query_mode=binding")
        learned = {name: value.clone() for name, value in query.state_dict().items()}
        for case in ("trained", "no_readout_gain", "no_routing_bias", "swap_rule_readout", "raw_camera"):
            query.load_state_dict(learned)
            query.mode = "binding"
            if case == "no_readout_gain":
                query.read_gain.weight.zero_()
                query.read_gain.bias.zero_()
            if case == "no_routing_bias":
                query.route_bias.weight.zero_()
                query.route_bias.bias.zero_()
            if case == "swap_rule_readout":
                query.read_gain.weight[:, :2].copy_(query.read_gain.weight[:, :2].flip(1))
            if case == "raw_camera":
                query.mode = "route"
            for split in ("train", "unseen"):
                seed = 981291 + int(split == "unseen")
                generator = torch.Generator(device=device).manual_seed(seed)
                _, stats = rollout(env, model, 512, generator, evaluation=True, layout_split=split)
                values = _host_stats({key: stats[key] for key in fields})
                results.append(dict(model=label, intervention=case, layout_split=split,
                                    seed=seed, episodes=512, **values))
            print(label, case, "done", flush=True)
    return results


@torch.no_grad()
def battery_handoff(device, entries):
    env = MicroAGTC(device)
    results = []
    for label, model_type, checkpoint in entries:
        if model_type != "freetopo":
            raise ValueError("handoff audit compares the paired FreeTopo policies")
        model = load(FreeTopoCAN, checkpoint).to(device).eval()
        for split in ("train", "unseen"):
            episodes, seed = 512, 794889 + int(split == "unseen")
            generator = torch.Generator(device=device).manual_seed(seed)
            scene, world = env.reset(episodes, generator=generator, evaluation=True, layout_split=split)
            low = world.battery < 0.45
            state = model.initial_state(episodes)
            obs = env.observe(scene, world)
            charged_at = torch.full_like(scene.rule, env.T_eval + 1)
            recovered_at = charged_at.clone()
            departed_at = charged_at.clone()
            reached, collided = torch.zeros_like(low), torch.zeros_like(low)
            for time in range(1, env.T_eval + 1):
                out = model.step(obs, state)
                state = out.state
                world, obs, trace = env.step(scene, world, out.action, out.awake.float().mean(-1))
                charged_at = torch.where(trace.charged & (charged_at > time), time, charged_at)
                recovered_at = torch.where((charged_at <= time) & (world.battery >= 0.42)
                                           & (recovered_at > time), time, recovered_at)
                departed_at = torch.where((recovered_at < time) & (trace.charger_distance > 1.2)
                                          & (departed_at > time), time, departed_at)
                if time > env.T_eval - 10:
                    reached |= (trace.goal_distance < 0.55) & (charged_at <= time)
                collided |= trace.collided
            charged = low & (charged_at <= env.T_eval)
            recovered = low & (recovered_at <= env.T_eval)
            departed = low & (departed_at <= env.T_eval)
            results.append({
                "model": label, "layout_split": split, "seed": seed, "episodes": episodes,
                "low_episodes": int(low.sum()), "charged": int(charged.sum()),
                "recovered_0_42": int(recovered.sum()), "departed_beyond_1_2m_after_recovery": int(departed.sum()),
                "late_goal_after_charge": int((charged & reached).sum()),
                "late_goal_after_charge_and_collision_free": int((charged & reached & ~collided).sum()),
                "median_first_charge_step": float(charged_at[charged].float().quantile(0.5)) if charged.any() else None,
                "median_departure_step": float(departed_at[departed].float().quantile(0.5)) if departed.any() else None,
            })
            print(label, split, results[-1], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("mamba", "binding", "query", "handoff"))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--checkpoint", nargs=3, action="append", default=[],
                        metavar=("LABEL", "MODEL", "FILE"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.experiment != "mamba" and not args.checkpoint:
        parser.error("an audit requires at least one --checkpoint LABEL MODEL FILE")
    if args.experiment == "mamba":
        result = mamba_gradients(args.device)
    else:
        audit = {"binding": binding_audit, "query": query_audit, "handoff": battery_handoff}[args.experiment]
        result = audit(args.device, args.checkpoint)
    (HERE / f"diagnostic_{args.experiment}.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
