"""Record where the teacher and learned rollouts lose clearance or phase progress."""

import argparse
from dataclasses import fields
from itertools import pairwise

import torch

import selfgen_vehicle_env as env
import selfgen_vehicle_study as base
from selfgen_vehicle_v2_study import collect
from selfgen_vehicle_v3_diagnose import common_suffix
from selfgen_vehicle_v3_objective import capture, clearance
from selfgen_vehicle_v4_model import MODELS
from selfgen_vehicle_v4_study import DEVELOPMENT, RUN, digest, load, write


STATES = tuple(field.name for field in fields(env.State))
CHANNELS = ("x", "y_offset", "heading", "speed", "omega", "soc", "dock", "contact", "charged",
            "depart", "collision", "clearance", "wall_clearance", "branch", "row",
            "teacher_speed", "teacher_turn", "speed_error", "turn_error")


@torch.no_grad()
def trajectory(model, scene, steps):
    state = base.move_scenario(env.reset(scene), torch.clone)
    memory = model.initial_state(len(state.x)) if model is not None else None
    tick = torch.zeros((), device=state.x.device, dtype=torch.long)
    trace = state.x.new_zeros(steps, len(state.x), len(CHANNELS))

    def advance(write_trace):
        expert = env.teacher_action(state, scene, tick)
        if model is None:
            action, next_memory = expert, None
        else:
            output, next_memory = model.step(env.observe(state, scene, tick), memory)
            action = output["action"]
        nxt = env.step(state, action, scene, tick)
        if write_trace:
            gap, wall, row = clearance(nxt, scene)
            branch = (state.x > 10.12) & ~state.success
            diff = action - expert
            trace.index_copy_(0, tick.reshape(1), torch.stack((
                nxt.x, nxt.y - scene.row_y, nxt.heading, nxt.v, nxt.omega, nxt.soc,
                nxt.dock, nxt.contact, nxt.charged, nxt.depart, nxt.collisions > state.collisions,
                gap, wall, branch, row, expert.mean(-1), expert[:, 1] - expert[:, 0],
                diff.mean(-1), diff[:, 1] - diff[:, 0],
            ), -1).unsqueeze(0))
            for key in STATES:
                getattr(state, key).copy_(getattr(nxt, key))
            if memory is not None:
                base.static_copy(memory, next_memory)
            tick.add_(1)

    if state.x.is_cuda:
        warm, _ = capture(lambda: advance(False))
        del warm
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            advance(True)
        for _ in range(steps):
            graph.replay()
    else:
        for _ in range(steps):
            advance(True)
    return dict(zip(CHANNELS, trace.unbind(-1), strict=True))


def describe(trace, scene):
    quantiles = trace["x"].new_tensor((0.05, 0.5, 0.95))

    def quantile(values):
        values = values[torch.isfinite(values)].float()
        return values.quantile(quantiles).tolist() if values.numel() else None

    row = trace["row"].bool()
    collision = trace["collision"].bool()
    first = collision & (collision.long().cumsum(0) == 1)
    first_pos = trace["x"][first]
    low = scene.low_battery
    dock = trace["dock"][-1].bool()
    charged = trace["charged"][-1].bool()
    depart = trace["depart"][-1].bool()
    row_clearance = trace["clearance"].masked_fill(~row, torch.inf).amin(0)
    policy = {
        "nonfinite_samples": {name: int((~value.isfinite()).sum()) for name, value in trace.items()
                              if not value.isfinite().all()},
        "row_min_clearance_m_q05_q50_q95": quantile(row_clearance[torch.isfinite(row_clearance)]),
        "row_wall_gap_m_q05_q50_q95": quantile(trace["wall_clearance"][row]),
        "first_collision_x_q05_q50_q95": quantile(first_pos),
        "first_collisions_in_x_intervals": {
            f"{a:g}–{b:g}": int(((first_pos >= a) & (first_pos < b)).sum())
            for a, b in pairwise((-10, 4.5, 5.5, 6.5, 7.5, 8.5, 10, 20))
        },
        "near_wall_row_frame_share": float((trace["wall_clearance"][row] < 0.08).float().mean()) if row.any() else None,
        "low_never_contact": int((low & ~dock).sum()),
        "low_contact_without_full_charge": int((low & dock & ~charged).sum()),
        "low_contact_steps_q05_q50_q95": quantile(trace["contact"].sum(0)[low]),
        "low_charged_without_departure": int((low & charged & ~depart).sum()),
    }
    entrance = trace["x"] >= 4.35
    first_approach = entrance & (entrance.long().cumsum(0) == 1)
    hit_entry = (first & (trace["x"] >= 4.5) & (trace["x"] < 5.5)).any(0)
    approach = {}
    for name, subset in (("entry_collision", hit_entry), ("no_entry_collision", ~hit_entry)):
        frames = first_approach & subset
        approach[name] = {
            "count": int(frames.sum()),
            "absolute_lateral_m_q05_q50_q95": quantile(trace["y_offset"][frames].abs()),
            "absolute_heading_rad_q05_q50_q95": quantile(trace["heading"][frames].abs()),
            "speed_mps_q05_q50_q95": quantile(trace["speed"][frames]),
        }
    policy["approach_at_x_4_35"] = approach
    for name, mask in (("row", row), ("near_wall", row & (trace["wall_clearance"] < 0.08)),
                       ("branch", trace["branch"].bool())):
        turn = trace["turn_error"][mask]
        speed = trace["speed_error"][mask]
        finite_turn = turn[torch.isfinite(turn)]
        policy[name] = {"n_frames": turn.numel(), "absolute_turn_error_quantiles": quantile(turn.abs()),
                        "signed_turn_error_std": float(finite_turn.std(unbiased=False)) if finite_turn.numel() else None,
                        "absolute_speed_error_quantiles": quantile(speed.abs())}
    return policy


@torch.no_grad()
def expert_cue_effect(scene, seed):
    history = {}
    steps = 160
    collect(None, scene, steps, seed=seed, mode="teacher", near_weight=0,
            graph=scene.initial_x.is_cuda, trace=history)
    same_state = env.State(*(value.flatten() for value in history["history"]))
    repeated = base.to_batch(scene, steps)
    other_cue = base.modify(repeated, query=~repeated.query)
    tick = torch.arange(steps, device=scene.initial_x.device).repeat_interleave(len(scene.initial_x))
    turn = env.teacher_action(same_state, repeated, tick).diff(dim=-1).squeeze(-1)
    other_turn = env.teacher_action(same_state, other_cue, tick).diff(dim=-1).squeeze(-1)
    near_choice = (same_state.x >= 10.27) & (same_state.x < 10.91)
    correct = repeated.query ^ repeated.cue_swap
    effects = ((turn - other_turn) * (2 * correct.float() - 1))[near_choice]
    return {"choice_ticks": effects.numel(),
            "signed_mean": float(effects.mean()) if effects.numel() else None,
            "mean_absolute": float(effects.abs().mean()) if effects.numel() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append")
    parser.add_argument("--label", required=True)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--seed", type=int, default=DEVELOPMENT)
    parser.add_argument("--pair", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    scene = base.one_scenario(args.size, 256, "unseen", args.device, args.seed)
    result = {"scene_seed": args.seed, "n": args.size, "teacher": describe(trajectory(None, scene, 256), scene)}
    if args.pair:
        result["teacher"]["fixed_suffix_action_effect"] = expert_cue_effect(scene, args.seed)
    for filename in args.checkpoint or ():
        path = RUN / filename
        model, probe, saved = load(path, args.device)
        if saved["config"]["model"] not in MODELS:
            raise ValueError("Unknown policy")
        row = describe(trajectory(model, scene, 256), scene)
        row.update(update=saved["update"], sha256=digest(path))
        if args.pair:
            row["fixed_suffix"] = common_suffix(model, probe, scene, args.seed)
        result[path.stem] = row
    output = RUN / f"selfgen_vehicle_v4_{args.label}_diagnostics.json"
    write(output, result)
    print(output.name, flush=True)


if __name__ == "__main__":
    main()
