"""Paired behavioral, random-growth, rewiring and specialization audits."""

import argparse
from copy import deepcopy
import math

import numpy as np
import torch

import selfgen_vehicle_v5_env as env
from selfgen_vehicle_v5_models import K, M, MODELS, make
from selfgen_vehicle_v5_study import (
    RUN, checkpoint_path, evaluate, load, require_gate, save_json, sha256,
)


def entropy(x):
    x = np.asarray(x, dtype=float)
    p = x[x > 0] / x.sum() if x.sum() else np.array([])
    return float(-np.sum(p * np.log2(p)))


def route_mi(profile):
    table = np.asarray(profile).sum(0)
    usage = table.sum(0)
    h = entropy(usage)
    conditional = sum(row.sum() * entropy(row) for row in table) / max(1, table.sum())
    return {"hard_route_bits": h - math.log2(K), "phase_bits": h - conditional,
            "phase_labels": ["first_5", "approach", "blackout", "after_blackout"],
            "phase_module_counts": table.tolist(), "column_usage": usage.tolist()}


def gini(values):
    values = np.sort(values, axis=-1)
    rank = (2 * np.arange(1, values.shape[-1] + 1) - values.shape[-1] - 1)
    return (values * rank).sum(-1) / (values.shape[-1] * values.sum(-1).clip(min=1))


def growth_null(model, seed, n=4096):
    start = make(MODELS[0], seed)
    rng = np.random.default_rng(660_451 + seed * 676)
    rows = {}
    for label, before, after, available in (
        ("local_by_module", start.local_mask, model.local_mask, torch.ones_like(start.local_mask)),
        ("incoming_long", start.long_mask, model.long_mask, start.allowed_long),
        ("outgoing_long", start.long_mask.T, model.long_mask.T, start.allowed_long.T),
    ):
        budget = before.flatten(1).sum(1).numpy()
        remaining = (available & ~before).flatten(1).sum(1).numpy()
        trained = after.cpu().flatten(1).sum(1).numpy()
        draw = rng.multivariate_hypergeometric(remaining, int(trained.sum() - budget.sum()),
                                               size=n, method="marginals")
        expected = gini(budget + draw)
        observed = float(gini(trained))
        rows[label] = {"observed": observed, "null_mean": float(expected.mean()), "n": n,
                       "p_upper": float((1 + (expected >= observed).sum()) / (n + 1)),
                       "null_p95": float(np.quantile(expected, .95)), "degree": trained.tolist()}
    return rows


def holm(rows):
    ordered = sorted(rows, key=lambda row: row["p_upper"])
    adjusted = 0.
    for i, row in enumerate(ordered):
        adjusted = max(adjusted, min(1., (len(ordered) - i) * row["p_upper"]))
        row["p_holm"] = adjusted


def rewire(mask, weights, rng):
    mask, weights = mask.copy(), weights.copy()
    row, col = (x.copy() for x in np.where(mask))
    changed = 0
    for a, b in rng.integers(0, len(row), (7 * len(row), 2)):
        r, s, c, d = row[a], row[b], col[a], col[b]
        if r == s or c == d or mask[r, d] or mask[s, c] or (len(mask) == M and (r == d or s == c)):
            continue
        mask[r, c] = mask[s, d] = False
        mask[r, d] = mask[s, c] = True
        weights[r, d], weights[r, c] = weights[r, c], 0.
        weights[s, c], weights[s, d] = weights[s, d], 0.
        col[a], col[b] = col[b], col[a]
        changed += 1
    return mask, weights, changed


@torch.no_grad()
def shuffled(model, seed):
    altered = deepcopy(model)
    rng = np.random.default_rng(seed)
    swapped = {}
    for key in ("local", "long"):
        original = getattr(altered, key)
        mask = getattr(altered, key + "_mask")
        m, w = mask.cpu().numpy().copy(), original.cpu().numpy().copy()
        old_m = m.copy()
        m = m.reshape(-1, *m.shape[-2:])
        w = w.reshape(-1, *w.shape[-2:])
        count = 0
        for i in range(len(m)):
            m[i], w[i], changes = rewire(m[i], w[i], rng)
            count += changes
        new_m = m.reshape(old_m.shape)
        for axis in (-1, -2):
            np.testing.assert_array_equal(old_m.sum(axis), new_m.sum(axis))
        mask.copy_(torch.from_numpy(new_m))
        original.copy_(torch.from_numpy(w.reshape(original.shape)))
        swapped[key] = count
    return altered, swapped


def compact(payload):
    return {key: payload[key] for key in ("counts", "metrics", "cue_accuracy",
                                           "blackout_ticks", "stop_class", "target", "safe",
                                           "charged", "cue_correct_at_end")}


def paired(values, rng, n=2500):
    a = np.asarray(values, dtype=float)
    draws = a[rng.integers(0, a.size, (n, a.size))].mean(-1)
    return dict(diff=float(a.mean()), ci95=np.quantile(draws, (.025, .975)).tolist())


def seed_audit(label, seed, device):
    path = checkpoint_path(MODELS[0], seed, label)
    model, _ = load(path, device)
    graph = device == "cuda"
    select = env.sample(128, 14_200_607 + seed * 67, device, "unseen", duration=160)
    data = env.sample(512, 14_660_933 + seed * 811, device, "unseen", duration=256)
    base = evaluate(model, data, graph=graph, details=True)
    center = model.long_mask.sum(1).cpu().numpy()
    hub = int(np.argsort(-center, kind="stable")[0])
    ordinary = int(np.argsort(center, kind="stable")[M // 2])
    calibration = []
    with torch.no_grad():
        baseline_select = evaluate(model, select, graph=graph, details=True)["cue_accuracy"][:2]
        for column in range(M):
            model.lesion[column] = 0
            probe = evaluate(model, select, graph=graph, details=True)["cue_accuracy"][:2]
            calibration.append(np.asarray(baseline_select) - probe)
            model.lesion[column] = 1
    difference = np.asarray(calibration)[:, 0] - np.asarray(calibration)[:, 1]
    pair = int(difference.argmax()), int(difference.argmin())
    ablations = {}
    for column in sorted({hub, ordinary, *pair}):
        model.lesion[column] = 0
        ablations[str(column)] = compact(evaluate(model, data, graph=graph, details=True))
        model.lesion[column] = 1
    altered, swaps = shuffled(model, 87_535 + seed)
    shuffled_eval = compact(evaluate(altered, data, graph=graph, details=True))
    paired_base = np.asarray(base["cue_correct_at_end"])[:, :2]
    rng = np.random.default_rng(53_189 + seed)
    effects = []
    for column, task in zip(pair, (0, 1), strict=True):
        ablated = np.asarray(ablations[str(column)]["cue_correct_at_end"])[:, :2]
        drop = paired_base - ablated
        effects.append({"column": column, "task": task,
                        "target_drop": paired(drop[:, task], rng),
                        "selectivity": paired(drop[:, task] - drop[:, 1 - task], rng)})
    pass_dissociation = all(item["target_drop"]["ci95"][0] > 0 and item["selectivity"]["ci95"][0] > 0
                            for item in effects)
    return dict(seed=seed, checkpoint=sha256(path), routes=route_mi(base["route_by_phase"]),
                random_growth=growth_null(model, seed), base=compact(base), hub=hub, ordinary=ordinary,
                candidate_calibration=np.asarray(calibration).tolist(), paired_modules=pair,
                lesions=ablations, shuffled=shuffled_eval, accepted_swaps=swaps,
                double_dissociation=effects, strict_pass=pass_dissociation)


def run(label, device):
    require_gate(label)
    records = []
    for seed in range(3):
        path = RUN / f"selfgen_vehicle_v5_{label}_audit_s{seed}.json"
        if path.exists():
            import json
            record = json.loads(path.read_text(encoding="utf-8"))
        else:
            record = seed_audit(label, seed, device)
            save_json(path, record)
        records.append(record)
        print(f"audit seed {seed}: hub {record['hub']}, paired {record['paired_modules']}, "
              f"strict double dissociation {record['strict_pass']}", flush=True)
    holm([x for record in records for x in record["random_growth"].values()])
    save_json(RUN / f"selfgen_vehicle_v5_{label}_audit.json", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--label", default="final")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.label, args.device)
