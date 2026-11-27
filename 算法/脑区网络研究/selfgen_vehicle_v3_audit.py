"""Matched causal interventions and fresh-trajectory online adaptation."""

import argparse
import copy
from dataclasses import replace

import numpy as np
import torch

import selfgen_vehicle_study as base
from selfgen_vehicle_v2_audit import hub_groups, protected_parameters, retention, structural
from selfgen_vehicle_v3_eval import evaluate, events
from selfgen_vehicle_v3_model import MODELS, RoutedFreeTopo, make_model
from selfgen_vehicle_v3_objective import FullBPTT, Objective, paired_training_scene
from selfgen_vehicle_v3_study import (
    RUN, SEEDS, Protocol, assert_checkpoint, gate_file, load, require_gate,
)


def degree_statistics(degrees):
    degrees = np.asarray(degrees)
    gini = np.abs(degrees[..., None] - degrees[..., None, :]).mean(axis=(-2, -1))
    gini /= 2 * degrees.mean(axis=-1)
    hub_share = np.sort(degrees, axis=-1)[..., -4:].sum(axis=-1) / degrees.sum(axis=-1)
    return gini, hub_share


def pure_growth_null(model, seed, draws=4096):
    start = make_model(MODELS[0], seed)
    rng = np.random.default_rng(4_781_339 + 79_591 * seed)
    actual_h = model.hidden_mask.sum((-2, -1)).cpu().numpy()
    actual_w = model.adjacency_mask.sum(-1).cpu().numpy()
    start_h = start.hidden_mask.sum((-2, -1)).numpy()
    start_w = start.adjacency_mask.sum(-1).numpy()
    h_growth = model.hidden_budget - start_h.sum()
    w_growth = model.adjacency_budget - start_w.sum()
    if int(actual_h.sum()) != model.hidden_budget or int(actual_w.sum()) != model.adjacency_budget:
        raise ValueError("The structural null requires mature endpoint budgets")
    # Sequential uniform sampling without replacement over the seven increments
    # is equivalent to one uniform draw for an endpoint statistic.
    hidden = start_h + rng.multivariate_hypergeometric(model.width**2 - start_h, h_growth, size=draws)
    white = start_w + rng.multivariate_hypergeometric(model.M - 1 - start_w, w_growth, size=draws)
    output = {"draws": draws, "start_hidden": start_h.tolist(), "start_white": start_w.tolist(), "tests": {}}
    for name, actual, null in (("hidden", actual_h, hidden), ("white", actual_w, white),
                               ("joint", actual_h + actual_w, hidden + white)):
        for metric, observed, samples in zip(("gini", "top4_share"), degree_statistics(actual),
                                             degree_statistics(null), strict=True):
            output["tests"][f"{name}_{metric}"] = {
                "observed": float(observed), "null_mean": float(samples.mean()),
                "null_interval_95": np.quantile(samples, [0.025, 0.975]).tolist(),
                "p_raw": float((1 + np.count_nonzero(samples >= observed)) / (draws + 1)),
                "null_draws": samples.tolist(),
            }
    return output


def holm(records):
    ordered = sorted(records, key=lambda row: row["p_raw"])
    upper = 0.0
    for i, row in enumerate(ordered):
        upper = max(upper, min(1.0, (len(ordered) - i) * row["p_raw"]))
        row["p_holm"] = upper


def plastic_mask(model, hubs, reserve):
    frozen = protected_parameters(model, hubs)
    for name, parameter in model.named_parameters():
        plastic = torch.zeros_like(parameter, dtype=torch.bool)
        if name in {"w_in", "w_h", "b", "tau", "group_w", "group_b",
                    "route_w", "route_input", "route_b"}:
            plastic[reserve] = True
        elif name == "a_base":
            plastic[reserve] = True
            plastic[:, reserve] = True
            plastic &= model.adjacency_mask
        elif name in {"read_w", "read_b"}:
            plastic[:, reserve] = True
        if name in frozen:
            plastic &= ~frozen[name]
        frozen[name] = ~plastic
    return frozen


def adapt(model, probe, protocol, seed, shift, protection, device, size, updates):
    model, probe = copy.deepcopy(model), copy.deepcopy(probe)
    hubs, reserve, frozen = [], [], {}
    if protection:
        hubs = hub_groups(model)[0]
        rank = sorted(range(model.M), key=lambda i: (float(model.ema_usage[i]), i))
        reserve = [i for i in rank if i not in hubs][:8]
        frozen = plastic_mask(model, hubs, reserve)
    params = dict(model.named_parameters())
    protected = {name: params[name].detach()[mask].clone() for name, mask in frozen.items()}
    optimizer = torch.optim.AdamW([*params.values(), *probe.parameters()], lr=0.00013,
                                  weight_decay=0, fused=device == "cuda")
    evaluation_seed = 4_013_691 + 151_043 * seed
    old = base.one_scenario(size, 256, "unseen", device, evaluation_seed)
    new = base.one_scenario(size, 256, "unseen", device, evaluation_seed, shift)

    def measure(scene):
        model.eval()
        return evaluate(model, scene, 256, probe=probe, routing=isinstance(model, RoutedFreeTopo))

    before_old, a = measure(old)
    before_new, b = measure(new)
    oracle, _ = evaluate(None, new, 256)
    batch, chunk, horizon = 32, 16, 256
    config = replace(protocol, batch=batch, chunk=chunk, horizon=horizon, updates=updates)
    trainer = None
    records = []
    train_seed = 5_673_709 + 149_447 * seed + 89_821 * (shift == "rule")
    for step in range(1, updates + 1):
        model.train()
        probe.train()
        if protection:
            model.routing_offset[reserve] = 0.12 + 0.13 * (1 - step / updates)
        scene = paired_training_scene(batch, device, train_seed + 491 * step, config.jitter, shift, horizon)
        choice = scene.rule_step if shift == "rule" else scene.fault_step
        ticks = torch.arange(horizon, device=device)[:, None]
        # The complete pre-shift sensor prefix is generated by the current policy.
        teacher_assist = 0.35 * (1 - step / updates)
        mix = ((ticks >= choice) * teacher_assist).float()
        if trainer is None:
            trainer = FullBPTT(Objective(model, probe, config, shift=shift), scene, horizon, chunk)
        loss, usage = trainer(scene, mix, 0.65)
        for name, mask in frozen.items():
            params[name].grad.masked_fill_(mask, 0)
        norm = torch.nn.utils.clip_grad_norm_([*params.values(), *probe.parameters()], 1.0)
        if not bool(norm.isfinite()):
            raise FloatingPointError(f"Non-finite online {shift} update {step}")
        optimizer.step()
        if isinstance(model, RoutedFreeTopo) and not protection:
            model.update_usage(usage)
        if step % 8 == 0 or step == updates:
            records.append({"update": step, "loss": loss.tolist(), "gradient_norm": float(norm)})
    for name, observed in protected.items():
        if not torch.equal(observed, params[name][frozen[name]]):
            raise RuntimeError(f"Protected weights changed in {name}")
    after_old, c = measure(old)
    after_new, d = measure(new)
    gap = oracle["safe_arrival"]["rate"] - before_new["safe_arrival"]["rate"]
    recovered = ((after_new["safe_arrival"]["rate"] - before_new["safe_arrival"]["rate"]) / gap
                 if gap > 0 else None)
    return {
        "update_count": updates, "protected_hubs": hubs, "plastic_reserve": reserve,
        "protected_parameter_count": sum(int(mask.sum()) for mask in frozen.values()),
        "heldout_seed": evaluation_seed, "first_train_seed": train_seed + 491,
        "oracle_new": oracle, "before_old": before_old, "before_new": before_new,
        "after_old": after_old, "after_new": after_new, "retention": retention(a, c),
        "old_paired_delta": base.paired_delta(a, c), "new_paired_delta": base.paired_delta(b, d),
        "fraction_of_oracle_gap_recovered": recovered, "curve": records,
        "events": dict(zip(("before_old", "before_new", "after_old", "after_new"),
                           (events(value) for value in (a, b, c, d)), strict=True)),
    }


def run(label, device, size, updates):
    protocol = Protocol(**base.json_read(gate_file(label))["protocol"])
    require_gate(label, protocol)
    audits = []
    for seed in SEEDS:
        for name in (MODELS[0], *MODELS[2:]):
            path, meta = assert_checkpoint(label, name, seed, protocol)
            output = path.with_name(path.stem + "_audit.json")
            existing = base.json_read(output) if output.exists() else None
            identity = {"sha256": meta["sha256"], "seed": seed, "model": name,
                        "eval_episodes": size, "adaptation_updates": updates}
            if existing and existing["identity"] != identity:
                raise ValueError(f"Audit configuration differs from {output}")
            report = existing or {"identity": identity, "online": {}}
            model, probe, _ = load(path, device)
            if isinstance(model, RoutedFreeTopo):
                if "structure" not in report:
                    report["structure"] = structural(model, seed, size, device)
                    report["null"] = pure_growth_null(model, seed)
                    base.json_write(output, report)
                audits.append((output, report))
            for shift in ("fault", "rule"):
                for protect in ((False, True) if isinstance(model, RoutedFreeTopo) else (False,)):
                    key = f"{shift}_{'protected' if protect else 'standard'}"
                    if key not in report["online"]:
                        report["online"][key] = adapt(model, probe, protocol, seed, shift, protect, device, size, updates)
                        base.json_write(output, report)
                        print(f"audit {name} s{seed} {key} complete", flush=True)
    holm([row for _, report in audits for row in report["null"]["tests"].values()])
    for output, report in audits:
        base.json_write(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--adapt-updates", type=int, default=48)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.label, args.device, args.size, args.adapt_updates)


if __name__ == "__main__":
    main()
