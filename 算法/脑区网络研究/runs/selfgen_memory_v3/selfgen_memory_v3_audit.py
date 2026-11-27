"""Held-out routing, topology, causal interventions, and no-replay adaptation."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from selfgen_memory_v3_core import (
    ADAPT_HASHES, FORMAL_ARMS, MAX_MACS, EventColumns, entropy, inclusion_distribution,
    route_statistics,
)
from selfgen_memory_v2_core import (
    CLASSES, CONDITIONS, EVENT, LENGTHS, N_STREAMS, RULE, VALID, Microcolumns, domain_seed, episode,
)
from selfgen_memory_v2_audit import (
    ADAPT_BATCH, ADAPT_RATES, ADAPT_STEPS, EVAL_BATCH, EVAL_SIZE, NULL_DRAWS,
    boot_interval, metrics, null_summary, plastic_columns, randomization, shuffled, structural_summary,
    summarize_bench, verify_protection,
)
from selfgen_memory_v2_budget import BudgetedMicrocolumns, HARD_MACS
from selfgen_memory_v3_study import DEVICE, SEEDS, exclusive_cuda, guard_gpu, load, telemetry, update, write_json


def stream_labels(item):
    ids = np.full(item.sensor.shape[:2], -1, dtype=np.int64)
    ids[np.arange(len(ids))[:, None, None], item.receives] = item.packets[..., 0, None]
    if not np.array_equal(ids >= 0, item.sensor[..., VALID] == 1):
        raise RuntimeError("Stream labels do not agree with the original delivered frames")
    return ids


@torch.inference_mode()
def evaluate(model, item, *, diagnostics=False, early_mamba=False):
    correct, costs, finite = [], [], []
    columns = diagnostics and isinstance(model, Microcolumns)
    if columns:
        ids = stream_labels(item)
        m = model.modules_count
        counts = torch.zeros((N_STREAMS, m), dtype=torch.long, device=DEVICE)
        soft = torch.zeros_like(counts, dtype=torch.float32)
        entropy_sum = torch.zeros((), device=DEVICE)
    for start in range(0, len(item.sensor), EVAL_BATCH):
        x, q, y = item.tensors(DEVICE, start, start + EVAL_BATCH)
        if early_mamba:
            x = x.clone()
            x[..., RULE] = q[:, :1, RULE]
        if columns:
            if isinstance(model, EventColumns):
                route, _, scores = model.routing(x, q)
                logits = model(x, q)
                prob = inclusion_distribution(scores, route)
            else:
                logits, route, _ = model(x, q, details=True)
                # Exact scores of the unchanged v2 router.
                from selfgen_memory_v2_core import previous
                error = x - (previous(x) * model.predict_gain.sigmoid() + model.predict_bias)
                content = model.route_input(torch.cat((x, error), -1)).tanh() @ model.route_content
                scores = content + (previous(content.tanh() @ model.mail_out) @ model.mail_in) / m**.5
                prob = inclusion_distribution(scores, scores.topk(route.shape[-1]).indices)
            costs.append(model.cost_for(route))
            label = torch.from_numpy(ids[start:start + len(x)]).to(DEVICE)
            valid = label >= 0
            category = label[valid]
            selected = category[:, None] * m + route[valid]
            counts.view(-1).scatter_add_(0, selected.flatten(), torch.ones_like(selected).flatten())
            soft.index_add_(0, category, prob[valid])
            entropy_sum += entropy(prob[valid]).sum()
        else:
            logits = model(x, q)
        finite.append(torch.isfinite(logits).all())
        correct.append(logits.argmax(-1).eq(y))
    if not torch.stack(finite).all().item():
        raise FloatingPointError("A held-out run returned nonfinite logits")
    correct = torch.cat(correct).cpu().numpy()
    info = metrics(correct)
    if diagnostics:
        info["per_stream"] = [dict(n=int((item.ids == s).sum()), correct=int(correct[item.ids == s].sum()))
                              for s in range(N_STREAMS)]
        info["age"] = []
        for low, high in zip((0, 64, 128, 256, 512), (64, 128, 256, 512, 1025)):
            group = (item.ages >= low) & (item.ages < high)
            info["age"].append(dict(low=low, high_exclusive=high, n=int(group.sum()),
                                    correct=int(correct[group].sum())))
        if columns:
            cost = torch.cat(costs).cpu().numpy().ravel()
            info["logical_macs"] = dict(mean=float(cost.mean()), p95=float(np.percentile(cost, 95)),
                                        max=int(cost.max()))
            hard, soft_counts = counts.cpu().numpy(), soft.cpu().numpy()
            info["routing"] = dict(**route_statistics(hard), counts=hard.tolist(),
                                   valid_frames=int((ids >= 0).sum()), soft=route_statistics(soft_counts),
                                   cond_input_bits=float(entropy_sum.cpu()) / ((ids >= 0).sum() * np.log(2)))
        else:
            info["logical_macs"] = {key: model.cost() for key in ("mean", "p95", "max")}
    return correct, info


def capped_null(model, seed, growth, draws=NULL_DRAWS):
    from selfgen_memory_v3_core import build

    original = build(model.arm, seed)
    rng = np.random.default_rng(domain_seed("null", seed))
    counts = {}
    for name, _, initial, legal in original.pools():
        start = initial.flatten(1).sum(1).numpy()
        candidates = (legal & ~initial).flatten(1).sum(1).numpy()
        cap = model.caps[name] - start
        amount = sum(row["added"][name] for row in growth)
        max_candidates = int(candidates.max())
        output = []
        for offset in range(0, draws, 64):
            n = min(64, draws - offset)
            # Random ordering plus per-destination capacity, then keep the
            # scheduled prefix. The prefix at each event is pure growth.
            priorities = rng.random((n, len(start), max_candidates), dtype=np.float32)
            priorities[:, np.arange(max_candidates)[None, :] >= candidates[:, None]] = np.inf
            priorities.sort(axis=-1)
            priorities[:, np.arange(max_candidates)[None, :] >= cap[:, None]] = np.inf
            locations = np.argpartition(priorities.reshape(n, -1), amount - 1, axis=1)[:, :amount]
            destinations = locations // max_candidates + np.arange(n)[:, None] * len(start)
            output.append(np.bincount(destinations.ravel(), minlength=n * len(start)).reshape(n, -1) + start)
        counts[name] = np.concatenate(output)
    score = counts["internal"] / model.width + counts["cross"]
    from selfgen_memory_v2_study import gini

    null = dict(gini=gini(score), hub_share=(score >= 1.5 * score.mean(1, keepdims=True)).mean(1))
    observed = structural_summary(model.rank_score().cpu().numpy())
    return dict(observed=observed, draws=draws, caps=model.caps,
                initial=structural_summary(original.rank_score().numpy()),
                null={name: x.tolist() for name, x in null.items()},
                **{f"{name}_test": randomization(observed[name], x) for name, x in null.items()})


def lesion(model, item, columns):
    try:
        model.dropped[list(columns)] = True
        return evaluate(model, item)[0]
    finally:
        model.dropped.zero_()


def causal(model, seed):
    condition = "late_1of8"
    cues = (0, 2)
    cal = episode(512, EVAL_SIZE // 2, domain_seed("cue_calibration", seed), condition, forced_ids=cues)
    ref = evaluate(model, cal)[0][:, :2].astype(np.int8)
    profile = np.array([(ref - lesion(model, cal, [m])[:, :2]).mean(0)
                        for m in range(model.modules_count)])
    preference = profile[:, 0] - profile[:, 1]
    a = int(preference.argmax())
    preference[a] = np.inf
    b = int(preference.argmin())
    test = episode(512, EVAL_SIZE, domain_seed("cue_holdout", seed), condition, forced_ids=cues)
    base = evaluate(model, test)[0][:, :2].astype(np.int8)
    da = base - lesion(model, test, [a])[:, :2]
    db = base - lesion(model, test, [b])[:, :2]
    directed = np.column_stack((da[:, 0] - db[:, 0], db[:, 1] - da[:, 1]))
    within = np.column_stack((da[:, 0] - da[:, 1], db[:, 1] - db[:, 0]))
    ci = boot_interval(np.column_stack((directed, within)), domain_seed("cue_ci", seed))
    double = dict(cues=cues, columns=[a, b], cal_n=len(cal.sensor), test_n=len(test.sensor),
                  calibration_drop=profile.tolist(), drop_a=da.mean(0).tolist(), drop_b=db.mean(0).tolist(),
                  directed=directed.mean(0).tolist(), within=within.mean(0).tolist(), paired_ci95=ci,
                  strict=bool((np.array(ci)[0] > 0).all() and da[:, 0].mean() > 0 and db[:, 1].mean() > 0))
    data = episode(512, EVAL_SIZE, domain_seed("lesion_test", seed), condition)
    reference = evaluate(model, data)[0].astype(np.int8)
    hubs = model.rank_score().argsort(descending=True, stable=True)[:4].cpu().tolist()
    others = [col for col in range(model.modules_count) if col not in hubs]
    rng = np.random.default_rng(domain_seed("ordinary", seed))
    groups = [sorted(rng.choice(others, 4, replace=False).tolist()) for _ in range(6)]
    hub_diff = (reference - lesion(model, data, hubs)).mean(1)
    other_diff = np.array([(reference - lesion(model, data, g)).mean(1) for g in groups]).mean(0)
    contrast = hub_diff - other_diff
    rewired = []
    for rep in range(3):
        swapped, changes = shuffled(model, seed, rep)
        acc = evaluate(swapped, data)[0]
        rewired.append(dict(changes=changes, drop=float((reference - acc).mean())))
    return dict(single_column_double_dissociation=double, hubs=hubs, ordinary=groups,
                hub_drop=float(hub_diff.mean()), ordinary_drop=float(other_diff.mean()),
                extra_drop=float(contrast.mean()), extra_ci95=boot_interval(contrast, domain_seed("lesion_ci", seed)),
                rewired=rewired)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stress(root, out, seeds):
    for seed in seeds:
        for arm in FORMAL_ARMS:
            key = f"{arm}_seed{seed}"
            record_path, bit_path = out / f"{key}_stress.json", out / f"{key}_paired.npz"
            if record_path.exists() and bit_path.exists():
                continue
            guard_gpu()
            print(f"stress {key}", flush=True)
            model = load(root, arm, seed)
            rows, bits = {}, {}
            for length in LENGTHS:
                for condition in CONDITIONS:
                    tag = f"{length}_{condition}"
                    item = episode(length, EVAL_SIZE, domain_seed("stress", seed, length), condition)
                    bits[tag], data = evaluate(model, item, diagnostics=True)
                    rows[tag] = data
                    digest = hashlib.sha256()
                    item.update_hash(digest)
                    data["sha256"] = digest.hexdigest()
                    if isinstance(model, EventColumns) and data["logical_macs"]["max"] > MAX_MACS:
                        raise RuntimeError(f"Exceeded proven MAC cap: {key}/{tag}")
            record = dict(arm=arm, seed=seed, stress=rows, bench=summarize_bench(model, seed))
            if isinstance(model, Microcolumns):
                training = read_json(root / f"{key}_train.json")
                record["growth_null"] = (capped_null(model, seed, training["growth"])
                    if isinstance(model, EventColumns) else null_summary(model, training, seed))
                record["causal"] = causal(model, seed)
            if arm == "v2_collapse_base":
                old_cap = BudgetedMicrocolumns(model, seed).to(DEVICE).eval()
                capped = {}
                for length in (512, 1024):
                    for condition in CONDITIONS:
                        tag = f"{length}_{condition}"
                        item = episode(length, EVAL_SIZE, domain_seed("stress", seed, length), condition)
                        bits[f"cap_{tag}"], capped[tag] = evaluate(old_cap, item, diagnostics=True)
                        if capped[tag]["logical_macs"]["max"] > HARD_MACS:
                            raise RuntimeError(f"v2 cap failed: {key}/{tag}")
                record["legacy_8434_cap"] = capped
            np.savez_compressed(bit_path, **bits)
            write_json(record_path, record)
            print(f"done stress {key}", flush=True)


METHODS = {
    "v2_frozen_route": ("v2_collapse_base", "plastic"),
    "mi_k5_rule_route": ("mi_homeo_k5", "early_route"),
    "mi_k2_rule_route": ("mi_homeo_k2_wide", "early_route"),
    "mi_k2_frozen_route": ("mi_homeo_k2_wide", "plastic"),
    "mamba_full": ("mamba_matched", "full"),
    "mamba_rule_context": ("mamba_matched", "early_input"),
    "mi_k2_late_map": ("mi_homeo_k2_wide", "late_map"),
    "mamba_late_map": ("mamba_matched", "late_map"),
}


class LateRuleReadout(nn.Module):
    """A frozen encoder and a trainable stream-specific remap of old logits."""

    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.remap = nn.Parameter(next(base.parameters()).new_zeros(N_STREAMS, CLASSES, CLASSES))

    def forward(self, sensor, query):
        old_query = query.clone()
        old_query[..., RULE] = 0
        old = self.base(sensor, old_query)
        stream = query[..., EVENT].argmax(-1)
        mapped = torch.einsum("bqi,bqij->bqj", old, self.remap[stream])
        return torch.where(query[..., RULE, None] > .5, mapped, old)


def plastic_capacity(model, plastic):
    joint = plastic[:, None] & plastic[None, :]
    scopes = {"internal": plastic[:, None, None], "cross": joint}
    limits = {"internal": 192, "cross": 12}
    capacity = {}
    for name, _, mask, legal in model.pools():
        available = (legal & ~mask & scopes[name]).flatten(1).sum(1)
        if isinstance(model, EventColumns):
            available = torch.minimum(available, model.caps[name] - mask.flatten(1).sum(1))
        capacity[name] = min(limits[name], int(available.sum()))
    return capacity


def configure_early_route(model, plastic):
    model.rule_plastic.copy_(plastic)
    model.use_rule_context = True


def verify_adaptation(model, original, plastic):
    if isinstance(model, EventColumns):
        if model.use_rule_context and not torch.equal(model.rule_plastic, plastic):
            raise RuntimeError("Routing scope changed during adaptation")
        actual = model.state_dict()
        if not torch.equal(actual["rule_bias"][:, ~plastic], original["rule_bias"][:, ~plastic]):
            raise RuntimeError("Protected routing bias was modified")
        original = {**original, "rule_plastic": actual["rule_plastic"], "rule_bias": actual["rule_bias"]}
    verify_protection(model, original, plastic)


def adaptation(root, out, seeds):
    for seed in seeds:
        d = domain_seed("adapt_eval", seed)
        old = episode(512, EVAL_SIZE, d, "distributed_1of8")
        new = episode(512, EVAL_SIZE, d, "distributed_1of8", new_rule=True)
        new_short = episode(128, EVAL_SIZE, domain_seed("adapt_eval_short", seed),
                            "distributed_1of8", new_rule=True)
        for method, (arm, mode) in METHODS.items():
            for lr in ADAPT_RATES:
                path = out / f"{method}_seed{seed}_lr{lr:.4f}.json"
                if path.exists() and path.with_suffix(".npz").exists():
                    continue
                guard_gpu()
                print(f"adapt {method} seed={seed} lr={lr:.4f}", flush=True)
                model = load(root, arm, seed)
                early_mamba = mode == "early_input"
                plastic, original, frozen, wake, start, budgets = None, {}, [], [], {}, {}
                if mode == "late_map":
                    model = LateRuleReadout(model)
                elif mode in ("plastic", "early_route"):
                    plastic, frozen, wake = plastic_columns(model, seed)
                    original = {name: value.detach().clone() for name, value in model.state_dict().items()}
                    if mode == "early_route":
                        configure_early_route(model, plastic)
                    start = {name: int(mask.sum()) for name, _, mask, _ in model.pools()}
                    budgets = plastic_capacity(model, plastic)
                opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                        lr=lr, fused=True, weight_decay=0.)
                digest = hashlib.sha256()
                scores, growth, bits = [], [], {}
                for step in range(ADAPT_STEPS[-1] + 1):
                    if step:
                        model.train()
                        item = episode(128 if step % 2 else 64, ADAPT_BATCH, domain_seed("adapt", seed, step),
                                       CONDITIONS[(step - 1) % 4], new_rule=True)
                        digest.update(step.to_bytes(4, "little"))
                        item.update_hash(digest)
                        x, q, y = item.tensors(DEVICE)
                        if early_mamba:
                            x[..., RULE] = q[:, :1, RULE]
                        probe = plastic is not None and step in (24, 48, 72, 96)
                        _, _, route, grads = update(model, opt, (x, q, y), probe=probe, plastic=plastic)
                        if mode == "early_route" and step in ADAPT_STEPS and not plastic[route].all().item():
                            raise RuntimeError("A new-rule route escaped its plastic columns")
                        if probe:
                            targets = {key: count + budgets[key] * (step // 24) // 4
                                       for key, count in start.items()}
                            growth.append(dict(step=step, targets=targets,
                                               added=model.grow(targets, grads, opt, plastic)))
                    if step in ADAPT_STEPS:
                        model.eval()
                        bits[f"old_{step}"], old_scores = evaluate(model, old, early_mamba=early_mamba)
                        bits[f"new_{step}"], new_scores = evaluate(model, new, early_mamba=early_mamba)
                        _, short_scores = evaluate(model, new_short, early_mamba=early_mamba)
                        scores.append(dict(step=step, old512=old_scores, new512=new_scores, new128=short_scores))
                if plastic is not None:
                    verify_adaptation(model, original, plastic)
                if mode == "late_map" and not all(np.array_equal(bits["old_0"], bits[f"old_{step}"]) for step in ADAPT_STEPS):
                    raise RuntimeError("Frozen late readout changed old-rule predictions")
                if digest.hexdigest() != ADAPT_HASHES[seed]:
                    raise RuntimeError(f"Adaptation data SHA differs from v2 for seed {seed}")
                np.savez_compressed(path.with_suffix(".npz"), **bits)
                write_json(path, dict(method=method, arm=arm, mode=mode, seed=seed, lr=lr, scores=scores,
                                      growth=growth, train_sha256=digest.hexdigest(), protected_hubs=frozen,
                                      valid_wake_counts=wake, verified_protection=plastic is not None,
                                      plastic_columns=plastic.nonzero().flatten().tolist() if plastic is not None else []))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("formal"))
    parser.add_argument("--stage", choices=("all", "stress", "adapt"), default="all")
    parser.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    out = args.root / "audit"
    out.mkdir(parents=True, exist_ok=True)
    with exclusive_cuda():
        write_json(out / "audit_environment.json", dict(
            torch=torch.__version__, gpu=telemetry(),
            scripts={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(Path(__file__).parent.glob("selfgen_memory_v3_*.py"))},
        ))
        if args.stage in ("all", "stress"):
            stress(args.root, out, args.seed)
        if args.stage in ("all", "adapt"):
            adaptation(args.root, out, args.seed)


if __name__ == "__main__":
    main()
