"""Causal structure, reserve routing and fresh-episode adaptation audits."""

import argparse
import copy
from dataclasses import replace
from math import comb

import numpy as np
import torch

import selfgen_vehicle_study as base
from selfgen_vehicle_v2_audit import protected_parameters, retention, wiring
from selfgen_vehicle_v3_audit import degree_statistics, holm
from selfgen_vehicle_v3_eval import evaluate, events
from selfgen_vehicle_v3_objective import paired_training_scene
from selfgen_vehicle_v4_model import MODELS, VehicleFreeTopo, make_model
from selfgen_vehicle_v4_novelty import NoveltyFreeTopo
from selfgen_vehicle_v4_objective import FullBPTT, Objective
from selfgen_vehicle_v4_study import Protocol, SEEDS, digest, load, require_gate, run_path, write


ABLATED_SKILLS = {
    "row_clear": ("row_safe", None),
    "low_charge": ("charged", "low"),
    "correct_stop": ("first_stop_target", None),
}
SKILL_PAIRS = (("row_clear", "low_charge"), ("correct_stop", "low_charge"))


def growth_null(model, seed, draws=4096):
    initial = make_model(MODELS[0], seed, model.shape)
    rng = np.random.default_rng(4_781_339 + 79_591 * seed)
    observed = [model.hidden_mask.sum((-2, -1)).cpu().numpy(), model.adjacency_mask.sum(-1).cpu().numpy()]
    start = [initial.hidden_mask.sum((-2, -1)).numpy(), initial.adjacency_mask.sum(-1).numpy()]
    sizes = (model.width**2, model.M - 1)
    budgets = (model.hidden_budget, model.adjacency_budget)
    if any(int(x.sum()) != budget for x, budget in zip(observed, budgets, strict=True)):
        raise ValueError("The pure-growth null requires fully mature edge counts")
    null = [x + rng.multivariate_hypergeometric(cap - x, budget - x.sum(), size=draws)
            for x, cap, budget in zip(start, sizes, budgets, strict=True)]
    # Uniform additions across fixed increments give the same endpoint law as
    # drawing all added edges without replacement from the common dormant set.
    rows = {}
    for label, values, samples in zip(("hidden", "white", "joint"),
                                      (*observed, sum(observed)), (*null, sum(null)), strict=True):
        stats = degree_statistics(values)
        for metric, statistic, distribution in zip(("gini", "top4_share"), stats,
                                                   degree_statistics(samples), strict=True):
            rows[f"{label}_{metric}"] = {"observed": float(statistic), "null_values": distribution.tolist(),
                                        "p_raw": float((1 + (distribution >= statistic).sum()) / (1 + draws))}
    return {"draws": draws, "initial_column_indegree": [v.tolist() for v in start], "tests": rows}


def groups(model):
    degree = (model.hidden_mask.sum((-2, -1)) + model.adjacency_mask.sum(-1)).tolist()
    indices = sorted(range(model.M), key=lambda i: (-degree[i], i))
    if len(set(degree)) == 1:
        return [], indices
    ordinary = indices[model.M // 4:3 * model.M // 4]
    return indices[:4], ordinary


def skill_delta(a, b, skill):
    event, population = ABLATED_SKILLS[skill]
    cohort = a[population] & b[population] if population else torch.ones_like(a[event])
    left, right = a[event][cohort], b[event][cohort]
    if not left.numel():
        return {"n": 0, "delta": None, "p_raw": 1.0}
    values = right.to(torch.float32) - left.to(torch.float32)
    gain, loss = int((values > 0).sum()), int((values < 0).sum())
    discordant = gain + loss
    p = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(gain, loss) + 1)) / (2**discordant))
    return {"n": int(values.numel()), "gain": gain, "loss": loss,
            "delta": float(values.mean()), "p_raw": p}


def lesion(model, probe, scene, modules):
    mask = torch.zeros(model.M, dtype=torch.bool, device=scene.initial_x.device)
    mask[modules] = True
    return evaluate(model, scene, 256, probe=probe, freeze_mask=mask)


def dissociations(model, probe, seed, device, size, discovery_raw, discovered):
    confirm_seed = 9_051_109 + 81_331 * seed
    scene = base.one_scenario(size, 256, "unseen", device, confirm_seed)
    _, baseline = evaluate(model, scene, 256, probe=probe)
    confirmation = {}
    results = []
    for first, second in SKILL_PAIRS:
        design = []
        for i, left in enumerate(discovered):
            for j, right in enumerate(discovered):
                if i == j:
                    continue
                contrasts = (skill_delta(discovery_raw, left, first), skill_delta(discovery_raw, right, second),
                             skill_delta(left, right, first), skill_delta(right, left, second))
                if all(v["delta"] is not None for v in contrasts):
                    design.append((min(sign * v["delta"] for sign, v in zip((-1, -1, 1, 1), contrasts, strict=True)), i, j))
        if not design:
            continue
        score, a, b = max(design)
        for i in (a, b):
            if i not in confirmation:
                confirmation[i] = lesion(model, probe, scene, [i])[1]
        left, right = confirmation[a], confirmation[b]
        tests = {"a_loss_first": skill_delta(baseline, left, first), "b_loss_second": skill_delta(baseline, right, second),
                 "a_vs_b_first": skill_delta(left, right, first), "b_vs_a_second": skill_delta(right, left, second)}
        results.append({"skills": [first, second], "columns": [a, b], "discovery_min_contrast": score,
                        "confirmation_seed": confirm_seed, "tests": tests})
    holm([test for row in results for test in row["tests"].values()])
    for row in results:
        row["confirmed"] = (row["discovery_min_contrast"] >= 0.025
                            and all(test["delta"] is not None and sign * test["delta"] >= 0.025 and test["p_holm"] <= 0.05
                                    for test, sign in zip(row["tests"].values(), (-1, -1, 1, 1), strict=True)))
    return results


def structure(model, probe, seed, device, size):
    scene_seed = 8_913_307 + seed * 81_331
    scene = base.one_scenario(min(size, 192), 256, "unseen", device, scene_seed)
    baseline, raw = evaluate(model, scene, 256, probe=probe, routing=True)
    discovered, details = [], []
    for i in range(model.M):
        summary, ablated = lesion(model, probe, scene, [i])
        discovered.append(ablated)
        details.append({"column": i, "metrics": summary, "paired": base.paired_delta(raw, ablated)})
    hub, ordinary = groups(model)
    contrast = []
    if hub:
        _, hub_raw = lesion(model, probe, scene, hub)
        usage = baseline["routing"]["all"]["usage"]
        available = set(ordinary)
        matched = []
        for idx in hub:
            other = min(available, key=lambda candidate: (abs(usage[candidate] - usage[idx]), candidate))
            matched.append(other)
            available.remove(other)
        rng = np.random.default_rng(9_183 + seed)
        controls = [matched, *(rng.choice(ordinary, len(hub), replace=False).tolist() for _ in range(5))]
        for i, selection in enumerate(controls):
            _, control = lesion(model, probe, scene, selection)
            contrast.append({"normal": selection, "usage_matched": i == 0,
                             "hubs_vs_intact": base.paired_delta(raw, hub_raw),
                             "normal_vs_intact": base.paired_delta(raw, control),
                             "hubs_vs_normal": base.paired_delta(control, hub_raw)})
    shuffled = {}
    for scope in ("white", "hidden", "joint"):
        shuffled[scope] = []
        for sample in range(3):
            intervention, moved = wiring(model, 1_723_709 + seed * 419 + sample, scope)
            metrics, outcome = evaluate(model, scene, 256, probe=probe, wiring=intervention)
            shuffled[scope].append({"moved": moved, "metrics": metrics, "paired": base.paired_delta(raw, outcome)})
    return {"discovery_seed": scene_seed, "baseline": baseline, "hubs": hub,
            "individual": details, "hub_comparisons": contrast, "degree_preserving": shuffled,
            "double_dissociation": dissociations(model, probe, seed, device, size, raw, discovered)}


def reserve_masks(model, hubs, reserve, route_open):
    protected = protected_parameters(model, hubs)
    frozen = {}
    for name, param in model.named_parameters():
        learn = torch.zeros_like(param, dtype=torch.bool)
        if name in {"w_in", "w_h", "b", "tau", "group_w", "group_b"}:
            learn[reserve] = True
        elif name in {"route_w", "route_input", "route_b"} and route_open:
            learn[reserve] = True
        elif name == "a_base":
            learn[reserve] = True
            learn[:, reserve] = True
            learn &= model.adjacency_mask
        elif name in {"read_w", "read_b"}:
            learn[:, reserve] = True
        if name in protected:
            learn &= ~protected[name]
        frozen[name] = ~learn
    return frozen


def adapt(source, source_probe, cfg, seed, shift, method, device, size, updates, lr):
    protected = method != "full"
    open_route = method == "reserve_open"
    model, probe = copy.deepcopy(source), copy.deepcopy(source_probe)
    hubs, reserve, frozen = [], [], {}
    if protected:
        hubs, _ = groups(source)
        usage = source.ema_usage.tolist()
        candidates = sorted((i for i in range(source.M) if i not in hubs), key=lambda i: (usage[i], i))
        reserve = candidates[:8]
        if open_route:
            model = NoveltyFreeTopo(seed, source.shape, shift, reserve).to(device)
            model.load_state_dict(source.state_dict())
            model.gamma = source.gamma
        frozen = reserve_masks(model, hubs, reserve, open_route)
    params = dict(model.named_parameters())
    snapshots = {key: params[key].detach()[mask].clone() for key, mask in frozen.items()}
    optimizer = torch.optim.AdamW([*params.values(), *probe.parameters()], lr=lr, weight_decay=0,
                                  fused=device == "cuda")
    batches = (seed * 87_997 + 9_241_611, seed * 87_997 + 9_241_611)
    old, new = (base.one_scenario(size, 256, "unseen", device, batch_seed, scenario_shift)
                for batch_seed, scenario_shift in zip(batches, (None, shift), strict=True))
    oracle, _ = evaluate(None, new, 256)
    config = replace(cfg, batch=32, horizon=160, chunk=10, updates=updates, phase_assist=0.0)
    trainer = None
    evaluation_updates = {0, 8, 16, 32, updates}
    trace = []

    def measure():
        model.eval()
        probe.eval()
        routes = isinstance(model, VehicleFreeTopo)
        old_summary, old_raw = evaluate(model, old, 256, probe=probe, routing=routes)
        new_summary, new_raw = evaluate(model, new, 256, probe=probe, routing=routes)
        return old_summary, old_raw, new_summary, new_raw

    a_summary, a, b_summary, b = measure()
    original_old, original_old_raw = evaluate(source, old, 256, probe=source_probe)
    original_new, original_new_raw = evaluate(source, new, 256, probe=source_probe)
    trace.append({"update": 0, "old": a_summary, "new": b_summary,
                  "old_retained": retention(original_old_raw, a),
                  "events": {"old": events(a), "new": events(b)}})
    start_seed = 10_411_593 + 110_597 * seed + 131_171 * (shift == "rule")
    for update in range(1, updates + 1):
        model.train()
        probe.train()
        scene = paired_training_scene(config.batch, device, start_seed + 821 * update, config.jitter, shift, 160)
        mix = scene.initial_x.new_zeros((160, config.batch))
        if trainer is None:
            trainer = FullBPTT(Objective(model, probe, config, shift), scene, 160, 10, cfg.graph)
        loss, usage = trainer(scene, mix, 0.75)
        for key, freeze in frozen.items():
            params[key].grad.masked_fill_(freeze, 0)
        grad = torch.nn.utils.clip_grad_norm_([*params.values(), *probe.parameters()], 1.0)
        if not torch.isfinite(grad).item():
            raise FloatingPointError(f"Adaptation {shift}/{method} update {update} produced {loss.tolist()}")
        optimizer.step()
        if isinstance(model, VehicleFreeTopo) and not protected:
            model.update_usage(usage)
        if update in evaluation_updates:
            old_score, c, new_score, d = measure()
            trace.append({"update": update, "loss": loss.tolist(), "old": old_score, "new": new_score,
                          "old_retained": retention(original_old_raw, c),
                          "old_paired": base.paired_delta(original_old_raw, c),
                          "new_paired": base.paired_delta(original_new_raw, d),
                          "events": {"old": events(c), "new": events(d)}})
    if any(not torch.equal(v, params[key][frozen[key]]) for key, v in snapshots.items()):
        raise RuntimeError("Protected parameters changed during adaptation")
    return {"method": method, "shift": shift, "learning_rate": lr, "hubs": hubs, "reserve": reserve,
            "protected_weights_bitwise": bool(protected), "test_seeds": batches,
            "first_train_seed": start_seed + 821, "seed_increment": 821,
            "oracle_new": oracle, "unmodified_old": original_old, "unmodified_new": original_new, "trajectory": trace}


def pareto(records):
    points = []
    for name, record in records.items():
        for point in record["trajectory"]:
            kept = point["old_retained"]
            values = (point["new"]["safe_arrival"]["rate"], kept["safe_arrival"]["rate"], kept["low_charge"]["rate"])
            if all(value is not None for value in values):
                points.append({"method": name, "update": point["update"], "values": values})
    return [point for point in points if not any(
        all(a >= b for a, b in zip(other["values"], point["values"], strict=True))
        and other["values"] != point["values"] for other in points)]


def run(label, device, size, updates):
    accepted = require_gate(label)
    cfg = Protocol(**accepted["protocol"])
    shape = accepted["shape"]
    all_structure, combined = [], {shift: {} for shift in ("fault", "rule")}
    for seed in SEEDS:
        for name in MODELS:
            path = run_path(label, name, seed, shape)
            output = path.with_name(f"{path.stem}_audit.json")
            identity = {"sha256": digest(path), "size": size, "updates": updates, "seed": seed, "model": name}
            row = base.json_read(output) if output.exists() else {"identity": identity, "online": {}}
            if row["identity"] != identity:
                raise ValueError(f"Audit identity mismatch: {output}")
            model, probe, saved = load(path, device)
            if saved["config"]["seed"] != seed:
                raise ValueError(f"Checkpoint seed mismatch: {path}")
            if isinstance(model, VehicleFreeTopo) and "structure" not in row:
                row["structure"] = structure(model, probe, seed, device, size)
                if name == MODELS[0]:
                    row["null"] = growth_null(model, seed)
                write(output, row)
            if "null" in row:
                all_structure.append((output, row))
            methods = ("full", "reserve_frozen", "reserve_open") if name == MODELS[0] else ("full",)
            for shift in ("fault", "rule"):
                for method in methods:
                    for lr in (0.00013, 0.00039):
                        key = f"{shift}_{method}_{lr}"
                        if key not in row["online"]:
                            row["online"][key] = adapt(model, probe, cfg, seed, shift, method, device, size, updates, lr)
                            write(output, row)
                            print(f"audit {name} s{seed} {key} done", flush=True)
                        combined[shift][f"{name}_s{seed}_{key}"] = row["online"][key]
    holm([item for _, row in all_structure for item in row["null"]["tests"].values()])
    for output, row in all_structure:
        write(output, row)
    output = run_path(label, MODELS[0], 0, shape).with_name(f"selfgen_vehicle_v4_{label}_pareto.json")
    write(output, {shift: {str(seed): pareto({key: value for key, value in rows.items() if f"_s{seed}_" in key})
                          for seed in SEEDS} for shift, rows in combined.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--updates", type=int, default=48)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.label, args.device, args.size, args.updates)


if __name__ == "__main__":
    main()
