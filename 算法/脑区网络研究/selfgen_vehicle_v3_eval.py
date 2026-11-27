"""Fixed-scene offline evaluation with step-level telemetry."""

import torch

import selfgen_vehicle_env as env
import selfgen_vehicle_study as base
from selfgen_vehicle_v3_model import probe_logits
from selfgen_vehicle_v3_objective import STATE_FIELDS, capture, clearance


def intervene(scene, name):
    if name == "relocate_decoy_charger":
        return base.modify(scene, charger=scene.decoy, decoy=scene.charger)
    if name in {"swap_cues_only", "swap_decoy_charger"}:
        return base.modify(scene, **{name: True})
    if name is not None:
        raise ValueError(name)
    return scene


@torch.no_grad()
def evaluate(model, scene, steps, *, intervention=None, probe=None, freeze_mask=None,
             wiring=None, routing=False, graph=True):
    scene = intervene(scene, intervention)
    state = base.move_scenario(env.reset(scene), torch.clone)
    batch = len(state.x)
    battery = scene.low_battery
    memory = model.initial_state(batch) if model is not None else None
    tick = torch.zeros((), device=state.x.device, dtype=torch.long)
    flag = state.success
    telemetry = {key: torch.zeros_like(flag) for key in (
        "any_stop", "specified_stop", "row_entered", "row_exited", "row_collision", "wall_collision",
        "first_collision_in_row", "fault_arrival_after_onset", "first_stop_target", "first_stop_right",
    )}
    first_distance = torch.zeros_like(state.x)
    first_side = torch.full_like(state.arrival_step, -1)
    readouts = state.x.new_zeros((4, 2))
    routes = state.x.new_zeros((6, getattr(model, "M", 1)))
    route_steps = state.x.new_zeros(6)
    kwargs = {}
    if freeze_mask is not None:
        kwargs["freeze_mask"] = freeze_mask
    if wiring is not None:
        kwargs["wiring"] = wiring

    def iteration(apply):
        if model is None:
            action = env.teacher_action(state, scene, tick)
            output, next_memory = {}, None
        else:
            output, next_memory = model.step(env.observe(state, scene, tick), memory, **kwargs)
            action = output["action"]
        next_state = env.step(state, action, scene, tick)
        collides = next_state.collisions > state.collisions
        _, wall, in_row = clearance(next_state, scene)
        goal_error = (torch.stack((next_state.x, next_state.y), -1)[:, None] - scene.targets).square().sum(-1)
        nearest = goal_error.argmin(-1)
        stops = (goal_error.amin(-1) < 0.43**2) & (next_state.v.abs() < 0.42)
        valid_stop = stops & (~battery | next_state.depart)
        first_stop = valid_stop & ~telemetry["any_stop"]
        target_side = scene.query ^ scene.cue_swap
        if scene.rule_switch:
            target_side = target_side ^ (tick >= scene.rule_step)
        stopped_right = nearest == target_side.long()
        updates = {
            "any_stop": valid_stop,
            "specified_stop": valid_stop & stopped_right,
            "row_entered": next_state.x >= 4.5,
            "row_exited": next_state.x >= 10,
            "row_collision": in_row & collides,
            "wall_collision": in_row & (wall < 0),
            "first_collision_in_row": in_row & collides & (state.collisions == 0),
            "fault_arrival_after_onset": next_state.success & scene.has_fault
            & (next_state.arrival_step > scene.fault_step),
            "first_stop_target": first_stop & stopped_right,
            "first_stop_right": first_stop & nearest.bool(),
        }
        if not apply:
            return
        first_side.copy_(torch.where(first_stop, nearest, first_side))
        first_distance.copy_(torch.where(first_stop, goal_error.amin(-1).sqrt(), first_distance))
        for key, value in updates.items():
            telemetry[key].logical_or_(value)
        if probe is not None:
            logits = probe_logits(model, probe, next_memory)
            good = (logits[:, 0] > 0) == target_side
            masks = torch.stack((
                (tick >= 9) & (tick < 16) & torch.ones_like(flag),
                env.camera_blackout(scene, tick),
                env.camera_blackout(scene, tick) & (tick >= 85),
                (next_state.x > 10.1) & ~state.success,
            ))
            readouts.add_(torch.stack(((masks & good).sum(1), masks.sum(1)), dim=-1))
        if routing and "route" in output:
            phases = torch.stack((
                torch.ones_like(flag), env.camera_blackout(scene, tick),
                in_row, battery & ~next_state.charged & (next_state.x > 2),
                scene.has_fault & (tick >= scene.fault_step) & in_row,
                (next_state.x > 10.1) & ~state.success,
            )).float()
            routes.add_(phases @ output["route"])
            route_steps.add_(phases.sum(-1))
        for key in STATE_FIELDS:
            getattr(state, key).copy_(getattr(next_state, key))
        if next_memory is not None:
            base.static_copy(memory, next_memory)
        tick.add_(1)

    if graph and state.x.is_cuda:
        training_graph, _ = capture(lambda: iteration(False))
        # Only the warm-up path above is read-only. Capture the write path
        # on CUDA without first advancing the episode.
        del training_graph
        eval_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(eval_graph):
            iteration(True)
        for _ in range(steps):
            eval_graph.replay()
    else:
        for _ in range(steps):
            iteration(True)
    raw = base.raw_metrics(state, scene)
    raw.update(telemetry)
    raw["first_stop_side"] = first_side
    raw["first_stop_distance"] = first_distance
    raw["target_side"] = scene.query ^ scene.cue_swap
    raw["charge_step"] = state.charge_step
    raw["departure_step"] = state.depart_step
    raw["row_safe"] = telemetry["row_entered"] & ~telemetry["row_collision"]
    summary = base.summarize(raw)

    def add(key, event, group=~torch.zeros_like(flag)):
        hits, eligible = int((event & group).sum()), int(group.sum())
        summary[key] = {"count": hits, "n": eligible, "rate": hits / eligible if eligible else None}

    for key in ("any_stop", "row_entered", "row_exited", "first_collision_in_row", "wall_collision"):
        add(key, raw[key])
    add("row_clear", raw["row_safe"], raw["row_entered"])
    add("row_clear_exit", raw["row_safe"] & raw["row_exited"], raw["row_entered"])
    add("specified_given_any_stop", raw["specified_stop"], raw["any_stop"])
    add("first_stop_correct_side", raw["first_stop_target"], raw["any_stop"])
    add("fault_arrival_after_onset", raw["fault_arrival_after_onset"], scene.has_fault)
    add("low_charged_then_reached", raw["resumed"], battery & state.charged)
    departed = state.depart_step[battery & state.depart]
    summary["absolute_departure_step"] = {
        "n": departed.numel(), "median": departed.float().quantile(0.5).item() if departed.numel() else None,
    }
    if probe is not None:
        summary["probe"] = {
            key: {"count": int(hits), "n": int(n), "rate": hits / n if n else None}
            for key, (hits, n) in zip(("early", "blackout", "late_blackout", "after_row"), readouts.tolist())
        }
    if routing:
        phases = ("all", "blackout", "row", "charge", "fault_in_row", "choice")
        summary["routing"] = {
            key: {"steps": int(n), "usage": (counts / n).tolist() if n else None}
            for key, n, counts in zip(phases, route_steps.tolist(), routes, strict=True)
        }
    return summary, raw


def events(raw):
    output = base.paired_events(raw)
    output.update({
        key: "".join("1" if x else "0" for x in values.tolist())
        for key, values in raw.items() if values.dtype == torch.bool
    })
    for key in ("first_stop_side", "first_stop_distance", "departure_step", "charge_step"):
        output[key] = raw[key].tolist()
    return output
