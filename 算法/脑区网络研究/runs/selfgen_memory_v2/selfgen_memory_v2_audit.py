"""Run held-out stress tests, causal interventions, and no-replay adaptation."""

import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from selfgen_memory_v2_core import (
    ARMS, CONDITIONS, K, LENGTHS, N_STREAMS, VALID, WIDTH,
    Microcolumns, Transformer, build, domain_seed, episode,
)
from selfgen_memory_v2_study import (
    DEVICE, SEEDS, exclusive_cuda, gini, guard_gpu, telemetry, update, write_json,
)

EVAL_SIZE = 384
EVAL_BATCH = 16
NULL_DRAWS = 4096
ADAPT_RATES = (.0006, .0018, .004)
ADAPT_STEPS = (0, 8, 16, 32, 64, 96, 128)
ADAPT_BATCH = 16
ADAPT_METHODS = {
    "freetopo_full": "devgrow_ondemand",
    "freetopo_protected_growth": "devgrow_ondemand",
    "mamba_full": "mamba_matched",
    "transformer_full": "transformer_matched",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def saved_model(root, arm, seed):
    model = build(arm, seed)
    state = torch.load(root / f"{arm}_seed{seed}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


def metrics(correct):
    return dict(per_query=float(correct.mean()), pair=float(correct[:, :2].all(1).mean()),
                triple=float(correct.all(1).mean()), episodes=len(correct),
                query_count=correct.size, correct=int(correct.sum()),
                correct_pair=int(correct[:, :2].all(1).sum()), correct_triple=int(correct.all(1).sum()))


@torch.inference_mode()
def evaluate(model, item, *, diagnostics=False):
    correct, cost = [], []
    counts = torch.zeros((2, model.modules_count), dtype=torch.int64, device=DEVICE) \
        if diagnostics and isinstance(model, Microcolumns) else None
    for start in range(0, len(item.sensor), EVAL_BATCH):
        x, q, y = item.tensors(DEVICE, start, start + EVAL_BATCH)
        if counts is not None:
            logits, route, _ = model(x, q, details=True)
            cost.append(model.cost_for(route))
            for valid in (0, 1):
                counts[valid].scatter_add_(0, route.flatten(),
                    (x[..., VALID, None] == valid).expand_as(route).reshape(-1).long())
        else:
            logits = model(x, q)
        correct.append(logits.argmax(-1) == y)
    correct = torch.cat(correct).cpu().numpy()
    info = metrics(correct)
    if not diagnostics:
        return correct, info
    info["age"] = []
    for lower, upper in zip((0, 64, 128, 256, 512), (64, 128, 256, 512, 1025)):
        keep = (item.ages >= lower) & (item.ages < upper)
        n = int(keep.sum())
        info["age"].append(dict(low=lower, high_exclusive=upper, n=n,
                                correct=int(correct[keep].sum())))
    info["per_stream"] = [
        dict(n=int((item.ids == stream).sum()), correct=int(correct[item.ids == stream].sum()))
        for stream in range(N_STREAMS)
    ]
    info["age_median"] = float(np.median(item.ages))
    if counts is not None:
        realized = torch.cat(cost).flatten().cpu().numpy()
        info["logical_macs"] = {key: float(value) for key, value in zip(
            ("mean", "p05", "p95", "max"), (realized.mean(), *np.percentile(realized, [5, 95]), realized.max())
        )}
        info["route_counts_invalid_valid"] = counts.cpu().tolist()
    else:
        cost = model.cost(item.sensor.shape[1]) if isinstance(model, Transformer) else model.cost()
        info["logical_macs"] = dict(mean=cost)
    return correct, info


def summarize_bench(model, seed):
    batch = episode(512, 1, domain_seed("bench", seed), "late_1of8")
    x, q, _ = batch.tensors(DEVICE)
    clocks = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(20)]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    wall = []
    with torch.inference_mode():
        for _ in range(5):
            model(x, q)
        torch.cuda.synchronize()
        for start, end in clocks:
            tick = time.perf_counter()
            start.record()
            model(x, q)
            end.record()
            end.synchronize()
            wall.append(1000 * (time.perf_counter() - tick))
    cuda = [start.elapsed_time(end) for start, end in clocks]
    result = dict(n=len(wall), wall_ms=wall, cuda_ms=cuda, wall_p50_ms=float(np.median(wall)),
                  wall_p95_ms=float(np.percentile(wall, 95)), cuda_p50_ms=float(np.median(cuda)),
                  cuda_p95_ms=float(np.percentile(cuda, 95)), after_gpu=telemetry(),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated())
    if isinstance(model, Transformer):
        result["forward_prefix_weighted_macs"] = model.realized_prefix_cost()
        result["architecture_macs"] = {str(n): model.cost(n) for n in LENGTHS}
    return result


def score_from(masks):
    return masks["internal"].sum(axis=(-1, -2)) / WIDTH + masks["cross"].sum(axis=-1)


def structural_summary(score):
    score = np.asarray(score)
    return dict(in_degree=score.tolist(), gini=float(gini(score)), hub_share=float((score >= 1.5 * score.mean()).mean()),
                top_quartile_edge_share=float(np.sort(score)[-len(score) // 4:].sum() / score.sum()))


def null_summary(model, training, seed, draws=NULL_DRAWS):
    start = build(model.arm, seed)
    first = {name: mask.numpy() for name, _, mask, _ in start.pools()}
    legal = {name: ok.numpy() for name, _, _, ok in start.pools()}
    entries = {name: np.flatnonzero((ok & ~first[name]).reshape(-1)) for name, ok in legal.items()}
    observed = structural_summary(model.rank_score().detach().cpu().numpy())
    added = {name: [stage["added"][name] for stage in training["growth"]] for name in first}
    choices = {name: sum(counts) for name, counts in added.items()}
    rng = np.random.default_rng(domain_seed("null", seed))
    null_gini, null_hubs = [], []
    for _ in range(draws):
        # One random ordering, advanced in the same eight increments, equals fresh
        # uniform sampling without replacement at every scheduled growth event.
        masks = {name: mask.copy() for name, mask in first.items()}
        for name, mask in masks.items():
            ordering = rng.choice(entries[name], choices[name], replace=False, shuffle=True)
            cursor = 0
            for count in added[name]:
                mask.reshape(-1)[ordering[cursor:cursor+count]] = True
                cursor += count
        score = score_from(masks)
        null_gini.append(float(gini(score)))
        null_hubs.append(float((score >= 1.5 * score.mean()).mean()))
    null = dict(gini=null_gini, hub_share=null_hubs)
    return dict(observed=observed, draws=draws, initial=structural_summary(score_from(first)), null=null,
                **{f"{key}_test": randomization(observed[key], values) for key, values in null.items()})


def randomization(observed, values):
    x = np.asarray(values)
    return dict(observed=float(observed), null_mean=float(x.mean()),
                null_ci95=np.percentile(x, [2.5, 97.5]).tolist(),
                p_upper=float((1 + (x >= observed - 1e-12).sum()) / (1 + len(x))))


def switches(mask, weight, legal, rng):
    mask = mask.copy()
    weight = weight.copy()
    row, col = np.nonzero(mask)
    count = len(row)
    changes = 0
    trials = rng.integers(count, size=(24 * count, 2))
    for i, j in trials:
        r1, r2, c1, c2 = row[i], row[j], col[i], col[j]
        if r1 == r2 or c1 == c2 or mask[r1, c2] or mask[r2, c1]:
            continue
        if not (legal[r1, c2] and legal[r2, c1]):
            continue
        mask[r1, c1] = mask[r2, c2] = False
        mask[r1, c2] = mask[r2, c1] = True
        weight[r1, c1], weight[r1, c2] = 0, weight[r1, c1]
        weight[r2, c2], weight[r2, c1] = 0, weight[r2, c2]
        col[i], col[j] = c2, c1
        changes += 1
    return mask, weight, changes


@torch.no_grad()
def shuffled(model, seed, repeat):
    swapped = copy.deepcopy(model)
    rng = np.random.default_rng(domain_seed("switch", seed, repeat))
    record = {}
    for name, weight, occupancy, legal in swapped.pools():
        mask = occupancy.detach().cpu().numpy()
        w = weight.detach().cpu().numpy()
        ok = legal.cpu().numpy()
        if mask.ndim == 3:
            altered, moved, counts = zip(*(switches(m, p, a, rng) for m, p, a in zip(mask, w, ok)))
            altered, moved = np.stack(altered), np.stack(moved)
        else:
            altered, moved, count = switches(mask, w, ok, rng)
            counts = [count]
        if not all(np.array_equal(mask.sum(i), altered.sum(i)) for i in (-1, -2)):
            raise RuntimeError("Degree changed under double-edge swaps")
        if not np.array_equal(np.sort(np.where(mask, w, 0), -1),
                              np.sort(np.where(altered, moved, 0), -1)):
            raise RuntimeError("Row weight multisets changed under rewiring")
        occupancy.copy_(torch.from_numpy(altered))
        weight.copy_(torch.from_numpy(moved))
        record[name] = dict(swaps=sum(counts), replaced_fraction=float((mask & ~altered).sum() / mask.sum()))
    return swapped, record


def lesion(model, item, selection):
    try:
        model.dropped[list(selection)] = True
        return evaluate(model, item)[0]
    finally:
        model.dropped.zero_()


def boot_interval(values, seed, draws=2000):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    resamples = rng.integers(len(values), size=(draws, len(values)))
    return np.percentile(values[resamples].mean(axis=1), [2.5, 97.5], axis=0).tolist()


def interventions(model, seed, size):
    length, condition = 512, "late_1of8"
    hubs = model.rank_score().argsort(descending=True, stable=True)[:model.modules_count // 4].cpu().tolist()
    other = [i for i in range(model.modules_count) if i not in hubs]
    rng = np.random.default_rng(domain_seed("ordinary", seed))
    choices = [sorted(rng.choice(other, len(hubs), replace=False).tolist()) for _ in range(6)]
    test = episode(length, size, domain_seed("lesion_test", seed), condition)
    both = evaluate(model, test)[0].astype(np.int8)
    high = lesion(model, test, hubs)
    normal = [lesion(model, test, group) for group in choices]
    shuffle = []
    for rep in range(3):
        shuffled_model, changes = shuffled(model, seed, rep)
        correct = evaluate(shuffled_model, test)[0]
        shuffle.append(dict(changes=changes, drop=(both - correct).mean().item(), score=metrics(correct)))
    high_diff = (both - high).mean(-1)
    normal_diff = (both[None] - np.stack(normal)).mean(axis=(0, 2))
    contrast = high_diff - normal_diff

    cues = (0, 2)
    calibration = episode(length, size // 2, domain_seed("cue_calibration", seed), condition, forced_ids=cues)
    cal_base = evaluate(model, calibration)[0][:, :2].astype(np.int8)
    profile = np.asarray([(cal_base - lesion(model, calibration, [col])[:, :2]).mean(0) for col in hubs])
    indices = (profile[:, 0] - profile[:, 1]).argsort(kind="stable")
    group_b, group_a = [[hubs[k] for k in part] for part in np.split(indices, 2)]
    cue_test = episode(length, size, domain_seed("cue_holdout", seed), condition, forced_ids=cues)
    ref = evaluate(model, cue_test)[0][:, :2].astype(np.int8)
    delta_a = ref - lesion(model, cue_test, group_a)[:, :2]
    delta_b = ref - lesion(model, cue_test, group_b)[:, :2]
    directed = np.column_stack((delta_a[:, 0] - delta_b[:, 0], delta_b[:, 1] - delta_a[:, 1]))
    within = np.column_stack((delta_a[:, 0] - delta_a[:, 1], delta_b[:, 1] - delta_b[:, 0]))
    cue_audit = dict(cues=cues, groups=[group_a, group_b], calibration_profiles=profile.tolist(),
                     cal_n=size // 2, test_n=size, drop_a=delta_a.mean(0).tolist(),
                     drop_b=delta_b.mean(0).tolist(), directed=directed.mean(0).tolist(),
                     directed_ci95=boot_interval(directed, domain_seed("cue_ci", seed)),
                     within_group_preference=within.mean(0).tolist(),
                     within_group_ci95=boot_interval(within, domain_seed("cue_within_ci", seed)),
                     interaction_ci95=boot_interval(directed.sum(1), domain_seed("cue_interaction_ci", seed)),
                     directional_crossing=bool((directed.mean(0) > 0).all() and (within.mean(0) > 0).all()
                                               and delta_a[:, 0].mean() > 0 and delta_b[:, 1].mean() > 0))
    return dict(length=length, condition=condition, baseline=metrics(both), hubs=hubs, ordinary=choices,
                hub_score=metrics(high), ordinary_scores=[metrics(x) for x in normal], shuffled=shuffle,
                hub_drop=float(high_diff.mean()), ordinary_drop=float(normal_diff.mean()),
                extra_drop=float(contrast.mean()), extra_ci95=boot_interval(contrast, domain_seed("lesion_ci", seed)),
                cue_audit=cue_audit)


def stress(root, out, seeds, size):
    for seed in seeds:
        for arm in ARMS:
            guard_gpu()
            path = out / f"{arm}_seed{seed}_stress.json"
            bit_path = out / f"{arm}_seed{seed}_paired.npz"
            if path.exists() and bit_path.exists():
                continue
            print(f"stress {arm} seed={seed}", flush=True)
            model = saved_model(root, arm, seed)
            stats, paired = {}, {}
            for length in LENGTHS:
                for condition in CONDITIONS:
                    key = f"{length}_{condition}"
                    data = episode(length, size, domain_seed("stress", seed, length), condition)
                    paired[key], stats[key] = evaluate(model, data, diagnostics=True)
            np.savez_compressed(bit_path, **paired)
            record = dict(arm=arm, seed=seed, stress=stats, bench=summarize_bench(model, seed))
            if isinstance(model, Microcolumns):
                record["topology"] = structural_summary(model.rank_score().detach().cpu().numpy())
            if arm == "devgrow_ondemand":
                training = read_json(root / f"{arm}_seed{seed}_train.json")
                record["growth_null"] = null_summary(model, training, seed)
                record["interventions"] = interventions(model, seed, size)
            write_json(path, record)
            print(f"done stress {arm} seed={seed}", flush=True)


def plastic_columns(model, seed):
    cal = episode(128, 128, domain_seed("plastic_selection", seed), "distributed_1of8")
    _, info = evaluate(model, cal, diagnostics=True)
    valid_counts = np.asarray(info["route_counts_invalid_valid"][1])
    protected = model.rank_score().argsort(descending=True, stable=True)[:4].cpu().tolist()
    candidates = [i for i in np.argsort(valid_counts, kind="stable") if i not in protected]
    chosen = np.asarray(candidates[:8])
    plastic = torch.tensor(np.isin(np.arange(model.modules_count), chosen), device=DEVICE)
    return plastic, protected, valid_counts.tolist()


def verify_protection(model, original, plastic):
    column_params = {"project", "offset", "internal", "norm", "decoder", "rule_decoder", "mask_internal"}
    joint = plastic[:, None] & plastic[None, :]
    for key, current in model.state_dict().items():
        previous = original[key]
        if key in column_params:
            equal = torch.equal(current[~plastic], previous[~plastic])
        elif key in {"cross", "mask_cross"}:
            equal = torch.equal(current[~joint], previous[~joint])
        else:
            equal = torch.equal(current, previous)
        if not equal:
            raise RuntimeError(f"Protected tensor changed: {key}")


def adaptation(root, out, seeds, size):
    for seed in seeds:
        d = domain_seed("adapt_eval", seed)
        old = episode(512, size, d, "distributed_1of8")
        new = episode(512, size, d, "distributed_1of8", new_rule=True)
        new_short = episode(128, size, domain_seed("adapt_eval_short", seed), "distributed_1of8", new_rule=True)
        for method, arm in ADAPT_METHODS.items():
            for lr in ADAPT_RATES:
                guard_gpu()
                path = out / f"{method}_seed{seed}_lr{lr:.4f}.json"
                if path.exists():
                    continue
                print(f"adapt {method} seed={seed} lr={lr}", flush=True)
                model = saved_model(root, arm, seed)
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, fused=True, weight_decay=0.)
                plastic, frozen, valid_counts, original, first, capacity = None, [], [], {}, {}, {}
                if method == "freetopo_protected_growth":
                    plastic, frozen, valid_counts = plastic_columns(model, seed)
                    original = {key: val.detach().clone() for key, val in model.state_dict().items()}
                    first = {key: int(mask.sum()) for key, _, mask, _ in model.pools()}
                    eligible = model.legal_cross & plastic[:, None] & plastic[None, :] & ~model.mask_cross
                    capacity = dict(internal=192, cross=min(12, int(eligible.sum())))
                scores, growth, paired = [], [], {}
                digest = hashlib.sha256()
                for step in range(ADAPT_STEPS[-1] + 1):
                    if step:
                        model.train()
                        data = episode(128 if step % 2 else 64, ADAPT_BATCH, domain_seed("adapt", seed, step),
                                       CONDITIONS[(step - 1) % 4], new_rule=True)
                        digest.update(step.to_bytes(4, "little"))
                        data.update_hash(digest)
                        probe = plastic is not None and step in (24, 48, 72, 96)
                        _, _, _, grads = update(model, optimizer, data.tensors(DEVICE), probe=probe, plastic=plastic)
                        if probe:
                            targets = {key: start + capacity[key] * (step // 24) // 4 for key, start in first.items()}
                            growth.append(dict(step=step, counts=model.grow(targets, grads, optimizer, plastic),
                                               targets=targets))
                    if step in ADAPT_STEPS:
                        model.eval()
                        old_bits, old_scores = evaluate(model, old)
                        new_bits, new_scores = evaluate(model, new)
                        paired[f"old_{step}"] = old_bits
                        paired[f"new_{step}"] = new_bits
                        _, short_scores = evaluate(model, new_short)
                        scores.append(dict(step=step, old512=old_scores, new512=new_scores, new128=short_scores))
                if plastic is not None:
                    verify_protection(model, original, plastic)
                np.savez_compressed(path.with_suffix(".npz"), **paired)
                write_json(path, dict(method=method, arm=arm, seed=seed, lr=lr, scores=scores, growth=growth,
                                     always_frozen_hubs=frozen, calibration_valid_wake_count=valid_counts,
                                     plastic_columns=plastic.nonzero().flatten().tolist() if plastic is not None else [],
                                     verified_protected=plastic is not None, train_sha256=digest.hexdigest()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("formal"))
    p.add_argument("--stage", choices=("all", "stress", "adapt"), default="all")
    p.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--size", type=int, default=EVAL_SIZE)
    args = p.parse_args()
    out = args.root / "audit"
    out.mkdir(parents=True, exist_ok=True)
    with exclusive_cuda():
        if args.stage in ("all", "stress"):
            stress(args.root, out, args.seed, args.size)
        if args.stage in ("all", "adapt"):
            adaptation(args.root, out, args.seed, args.size)
        write_json(out / "audit_environment.json", dict(pid=os.getpid(), gpu=telemetry(), size=args.size,
                   seeds=args.seed, stages=args.stage, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print("audit complete", flush=True)


if __name__ == "__main__":
    main()
