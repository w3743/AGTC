"""CPU edge-motion null, conditioned on each run's realized exchange counts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from selfgen_memory_core import make_model
from selfgen_memory_study import SEEDS, write_json


def exchange(mask, allowed, count, rng):
    flat = mask.ravel()
    n_columns = mask.shape[-1]
    active = np.flatnonzero(flat & allowed)
    dormant = np.flatnonzero(~flat & allowed)
    supply = mask.reshape(-1, n_columns).sum(1)
    pruned = []
    sample = rng.choice(active, size=min(len(active), count * 3 + 16), replace=False)
    for position in sample:
        row = position // n_columns
        if supply[row] > 1:
            supply[row] -= 1
            pruned.append(position)
            if len(pruned) == count:
                break
    if len(pruned) != count:
        raise RuntimeError("Insufficient random prune positions")
    flat[pruned] = False
    flat[rng.choice(dormant, size=count, replace=False)] = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="selfgen_memory_results")
    parser.add_argument("--replicates", type=int, default=96)
    args = parser.parse_args()
    root = Path(args.results)
    torch.set_num_threads(1)
    results = {}
    for arm in ("selfgen_global", "selfgen_scaled"):
        results[arm] = []
        for seed in SEEDS:
            path = root / f"selfgen_memory_{arm}_s{seed}.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            model = make_model(arm, seed)
            initial_i = model.mask_internal.numpy()
            initial_c = model.mask_cross.numpy()
            internal_ok = np.ones(initial_i.size, dtype=bool)
            cross_ok = model.off_diagonal.numpy().ravel()
            observed = record["topology"][-1]["gini"]
            schedule = [t["moved"] for t in record["topology"] if t["moved"] is not None]
            rng = np.random.default_rng(8445501 + seed + 16 * model.modules_count)
            end = []
            for _ in range(args.replicates):
                internal, cross = initial_i.copy(), initial_c.copy()
                for moves in schedule:
                    exchange(internal, internal_ok, moves["internal"], rng)
                    exchange(cross, cross_ok, moves["cross"], rng)
                score = internal.sum((1, 2)) / model.width + cross.sum(1)
                gini = np.abs(score[:, None] - score[None, :]).mean() / (2 * score.mean())
                end.append(float(gini))
            results[arm].append({"seed": seed, "moves": len(schedule), "observed_gini": observed,
                                 "random_mean_gini": float(np.mean(end)),
                                 "random_gini_quantiles": np.quantile(end, [.025, .5, .975]).tolist(),
                                 "random_le_observed_fraction": float(np.mean(np.array(end) <= observed)),
                                 "random_gini": end})
    write_json(root / "selfgen_memory_random_null.json", results)
    print("NULL_COMPLETE")


if __name__ == "__main__":
    main()
