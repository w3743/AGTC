"""Held-out tasks, degree-preserving lesions, and online retention audits."""

import argparse
import copy
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

import selfgen_vehicle_study as v1
from selfgen_vehicle_v2_model import MODELS
from selfgen_vehicle_v2_study import (
    RUN, checkpoint, collect, digest, evaluate, load_model, read, require_gate, sample, write,
)


def switch_edges(mask, rng, passes):
    """Bipartite 2-by-2 switches preserving every source and receiver degree."""
    original = np.asarray(mask, dtype=bool)
    graph = original.copy()
    permutation = np.broadcast_to(np.arange(graph.shape[-1]), graph.shape).copy()
    diagonal = graph.ndim == 2
    if diagonal:
        graph, permutation = graph[None], permutation[None]
    blocks, outputs, inputs = graph.shape
    block = np.arange(blocks)[:, None]
    n_pairs = outputs // 2
    for _ in range(passes):
        # Each receiver participates in at most one parallel switch per pass.
        order = rng.random((blocks, outputs)).argsort(axis=1)
        first, second = order[:, :n_pairs], order[:, n_pairs:2 * n_pairs]
        left, right = graph[block, first], graph[block, second]
        candidates_a, candidates_b = left & ~right, ~left & right
        if diagonal:
            forbidden = np.arange(inputs) == first[..., None]
            forbidden |= np.arange(inputs) == second[..., None]
            candidates_a &= ~forbidden
            candidates_b &= ~forbidden
        a = np.where(candidates_a, rng.random(candidates_a.shape), -1).argmax(axis=-1)
        b = np.where(candidates_b, rng.random(candidates_b.shape), -1).argmax(axis=-1)
        valid = candidates_a.any(axis=-1) & candidates_b.any(axis=-1)
        group, pair = np.nonzero(valid)
        r1, r2 = first[group, pair], second[group, pair]
        c1, c2 = a[group, pair], b[group, pair]
        graph[group, r1, c1], graph[group, r2, c2] = False, False
        graph[group, r1, c2], graph[group, r2, c1] = True, True
        for row in (r1, r2):
            permutation[group, row, c1], permutation[group, row, c2] = (
                permutation[group, row, c2], permutation[group, row, c1],
            )
    if diagonal:
        graph, permutation = graph[0], permutation[0]
    if not (
        (original.sum(-1) == graph.sum(-1)).all()
        and (original.sum(-2) == graph.sum(-2)).all()
        and (np.take_along_axis(original, permutation, -1) == graph).all()
    ):
        raise RuntimeError("Degree-preserving switch corrupted support")
    return permutation, graph


def wiring(model, seed, scope):
    rng = np.random.default_rng(seed)
    device = model.adjacency_mask.device
    white, hidden = model.adjacency_mask.cpu().numpy(), model.hidden_mask.cpu().numpy()
    if scope == "hidden":
        values = (np.broadcast_to(np.arange(model.M), white.shape).copy(), white)
    else:
        values = switch_edges(white, rng, 80)
    if scope != "white":
        values += switch_edges(hidden, rng, 112)
    changed_white = int(np.count_nonzero(white & ~values[1]))
    changed_hidden = int(np.count_nonzero(hidden & ~values[3])) if len(values) == 4 else 0
    return tuple(torch.as_tensor(tensor, device=device) for tensor in values), [changed_hidden, changed_white]


def distribution(model):
    hidden = model.hidden_mask.sum((-2, -1)).cpu().numpy()
    white = model.adjacency_mask.sum(-1).cpu().numpy()
    joint = hidden + white

    def describe(degree):
        return {
            "per_module": degree.tolist(),
            "gini": float(np.abs(degree[:, None] - degree).mean() / (2 * degree.mean())),
            "min": int(degree.min()), "max": int(degree.max()),
        }

    return {"hidden": describe(hidden), "white": describe(white), "joint": describe(joint)}


def hub_groups(model):
    joint = np.asarray(distribution(model)["joint"]["per_module"])
    order = np.lexsort((np.arange(model.M), -joint))
    return order[:4].tolist(), order[12:20].tolist()


def lesion(model, scene, modules):
    mask = torch.zeros(model.M, dtype=torch.bool, device=model.w_h.device)
    mask[modules] = True
    return v1.rollout(model, scene, 256, freeze_mask=mask)[0]


def structural(model, seed, size, device):
    scene = v1.one_scenario(size, 256, "unseen", device, 2_402_691 + 81331 * seed)
    intact, baseline, routes = evaluate(model, scene, 256, record_route=True)
    hub, normal = hub_groups(model)
    lesioned = {}
    # Avoid a large recurrent-state allocation when evaluating all 32 columns.
    for start in range(0, model.M, 4):
        count = min(4, model.M - start)
        mask = F.one_hot(torch.arange(start, start + count, device=device), model.M).bool()
        batch, _ = v1.rollout(model, v1.to_batch(scene, count), 256, freeze_mask=mask.repeat_interleave(size, dim=0))
        for index in range(count):
            lesioned[start + index] = {key: x[size * index:size * (index + 1)] for key, x in batch.items()}
    individual = [
        {"module": unit, "metrics": v1.summarize(modified), "paired": v1.paired_delta(intact, modified)}
        for unit, modified in lesioned.items()
    ]
    contrasts = {
        "hubs": hub,
        "middle_degree": normal,
        "hubs_single_mean": {},
        "middle_single_mean": {},
        "matched_size_group": [],
    }
    for label, columns in (("hubs_single_mean", hub), ("middle_single_mean", normal)):
        for metric in v1.METRICS:
            effects = [individual[unit]["paired"][metric]["delta"] for unit in columns]
            effects = [x for x in effects if x is not None]
            contrasts[label][metric] = float(np.mean(effects)) if effects else None
    hub_lesion = lesion(model, scene, hub)
    rng = np.random.default_rng(8492 + seed)
    ordinary = set(normal)
    usage = routes["route"]
    usage_match = []
    for unit in hub:
        closest = min(ordinary, key=lambda other: (abs(usage[unit] - usage[other]), other))
        usage_match.append(closest)
        ordinary.remove(closest)
    controls = [usage_match, *[rng.choice(normal, size=len(hub), replace=False).tolist() for _ in range(8)]]
    for index, middle in enumerate(controls):
        control = lesion(model, scene, middle)
        contrasts["matched_size_group"].append({
            "middle_modules": middle, "matched_by_route_frequency": index == 0,
            "hubs_vs_intact": v1.paired_delta(intact, hub_lesion),
            "middle_vs_intact": v1.paired_delta(intact, control), "middle_to_hubs": v1.paired_delta(control, hub_lesion),
        })
    shuffled = {}
    for scope in ("white", "hidden", "joint"):
        shuffled[scope] = []
        for repetition in range(4):
            rewire_seed = 72_493 + seed * 113 + repetition
            changed, swaps = wiring(model, rewire_seed, scope)
            raw, _ = v1.rollout(model, scene, 256, wiring=changed)
            shuffled[scope].append({"seed": rewire_seed, "moved_edges_hidden_white": swaps,
                                    "metrics": v1.summarize(raw), "paired": v1.paired_delta(intact, raw)})
    args = SimpleNamespace(seed=seed + 47, lesion_batch=size, device=device)
    return {"distribution": distribution(model), "baseline": baseline, "hub_lesions": contrasts,
            "baseline_route_frequency": routes["route"],
            "individual_lesions": individual, "degree_preserving": shuffled,
            "dissociations": v1.confirm_dissociations(model, individual, args)}


def protected_parameters(model, hubs):
    protected = {}
    for name in (
        "w_in", "w_h", "b", "tau", "group_w", "group_b", "route_w", "route_input", "route_b",
    ):
        parameter = getattr(model, name)
        mask = torch.zeros_like(parameter, dtype=torch.bool)
        mask[hubs] = True
        protected[name] = mask
    for name in ("a_left", "a_right"):
        # Shared factors also affect edges touching a hub at their other end.
        protected[name] = torch.ones_like(getattr(model, name), dtype=torch.bool)
    for name in ("a_base", "read_w", "read_b"):
        parameter = getattr(model, name)
        mask = torch.zeros_like(parameter, dtype=torch.bool)
        if name == "a_base":
            mask[hubs] = True
            mask[:, hubs] = True
        else:
            mask[:, hubs] = True
        protected[name] = mask
    return protected


def retention(old, new):
    retained = {}
    for label in ("safe_arrival", "no_collision", "low_charge", "charged_departure", "low_resume"):
        event, group = v1.METRICS[label]
        eligible = old[event].bool().clone()
        if group is not None:
            eligible &= old[group].bool()
        n = int(eligible.sum())
        count = int((eligible & new[event]).sum())
        retained[label] = {"count": count, "n": n, "rate": count / n if n else None}
    return retained


def adapt(original, seed, shift, protection, size, device):
    model = copy.deepcopy(original)
    protected = protected_parameters(model, hub_groups(model)[0]) if protection else {}
    parameters = dict(model.named_parameters())
    snapshots = {name: parameters[name].detach()[mask].clone() for name, mask in protected.items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00014, weight_decay=0, fused=str(device).startswith("cuda"))
    key = 3_221_687 + 15803 * seed
    old = v1.one_scenario(size, 256, "unseen", device, key)
    new = v1.one_scenario(size, 256, "unseen", device, key, shift)
    old_before, a, _ = evaluate(model, old, 256)
    new_before, b, _ = evaluate(model, new, 256)
    oracle = v1.summarize(v1.rollout(None, new, 256)[0])
    runner = None
    adaptation_curve = []
    batch, chunk, windows = 32, 32, 12
    generator = torch.Generator(device=device).manual_seed(key + 6)
    for round_id in range(4):
        train_seed = key + 317 * (round_id + 1)
        scene = v1.one_scenario(192, 256, "train", device, train_seed, shift)
        model.eval()
        pool, online, _ = collect(model, scene, 256, seed=train_seed + 1, mode="policy", near_weight=3, graph=True)
        change = scene.fault_step if shift == "fault" else scene.rule_step
        after_shift = torch.arange(256, device=device) >= change[:, None]
        pool = pool[0], pool[1], pool[2] * after_shift
        model.train()
        for _ in range(windows):
            x, y, weights = sample(pool, batch, generator)
            state = model.initial_state(batch)
            for start in range(0, 256, chunk):
                end = start + chunk
                inputs = x[:, start:end + 1], y[:, start:end], weights[:, start:end]
                if runner is None:
                    runner = v1.TrainChunk(model, inputs[0], inputs[1], state, True, inputs[2])
                state, _, _ = runner(inputs[0], inputs[1], state, inputs[2])
                for name, mask in protected.items():
                    if parameters[name].grad is not None:
                        parameters[name].grad.masked_fill_(mask, 0)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        adaptation_curve.append(online)
    for name, mask in protected.items():
        if not torch.equal(snapshots[name], parameters[name][mask]):
            raise RuntimeError(f"Hub protection did not freeze {name}")
    old_after, c, _ = evaluate(model, old, 256)
    new_after, d, _ = evaluate(model, new, 256)
    gap = oracle["safe_arrival"]["rate"] - b["safe_arrival"]["rate"]
    recovered_gap = (d["safe_arrival"]["rate"] - b["safe_arrival"]["rate"]) / gap if gap > 0 else None
    retained = retention(old_before, old_after)
    return {
        "old_before": a, "new_before": b, "old_after": c, "new_after": d, "oracle_new": oracle,
        "retention": retained, "new_delta": v1.paired_delta(new_before, new_after),
        "old_delta": v1.paired_delta(old_before, old_after), "safe_arrival_recovery": recovered_gap,
        "recovery_times_retention": {
            key: recovered_gap * value["rate"] if recovered_gap is not None and value["rate"] is not None else None
            for key, value in retained.items()
        },
        "protected_hubs": hub_groups(model)[0] if protection else [],
        "protected_values": sum(int(mask.sum()) for mask in protected.values()),
        "optimizer_steps": 4 * windows * (256 // chunk), "training_rollouts": adaptation_curve,
    }


def tasks(model, seed, size, device):
    result = {}
    for split, steps in (("seen", 256), ("unseen", 256), ("unseen", 384)):
        scene = v1.one_scenario(size, steps, split, device, v1.scenario_key(split, seed))
        raw, metrics, route = evaluate(model, scene, steps, record_route=True)
        row = {"metrics": metrics, "events": v1.paired_events(raw), "route": route}
        if steps == 256:
            row["shortcut"] = {}
            for condition in ("swap_cues_only", "swap_decoy_charger", "relocate_decoy_charger"):
                changed, scores, _ = evaluate(model, scene, steps, intervention=condition)
                row["shortcut"][condition] = {"metrics": scores, "paired": v1.paired_delta(raw, changed)}
        result[f"{split}_{steps}"] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=512)
    args = parser.parse_args()
    torch.set_num_threads(2)
    require_gate(args.label)
    for seed in (0, 1, 2):
        for name in (*MODELS, "random_freetopo"):
            path = checkpoint(name, seed, args.label)
            meta = read(path.with_suffix(".json"))
            checksum = digest(path)
            if not meta["config"]["complete"] or checksum != meta["checkpoint_sha256"]:
                raise RuntimeError(f"Invalid formal checkpoint {path}")
            model = load_model(path, args.device)
            destination = path.with_name(path.stem + "_audit.json")
            result = read(destination) if destination.exists() else {
                "model": name, "seed": seed, "checkpoint_sha256": checksum, "batch": args.batch,
            }
            if result["checkpoint_sha256"] != checksum or result["batch"] != args.batch:
                raise RuntimeError(f"Audit inputs changed for {destination}; preserve it before re-running")
            if "tasks" not in result:
                result["tasks"] = tasks(model, seed, args.batch, args.device)
                write(destination, result)
            if name == "devgrow_freetopo" and "structure" not in result:
                result["structure"] = structural(model, seed, args.batch, args.device)
                write(destination, result)
            if name == "random_freetopo":
                result["structure"] = {"distribution": distribution(model)}
                write(destination, result)
            if name in ("devgrow_freetopo", "mamba_stable", "causal_transformer"):
                for shift in ("fault", "rule"):
                    for protection in ((False, True) if name == "devgrow_freetopo" else (False,)):
                        key = f"{shift}_{'protected' if protection else 'standard'}"
                        online = result.setdefault("online", {})
                        if key not in online:
                            online[key] = adapt(model, seed, shift, protection, args.batch, args.device)
                            write(destination, result)
            print(f"audit complete {name} s{seed}", flush=True)


if __name__ == "__main__":
    main()
