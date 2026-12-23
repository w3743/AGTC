"""Reproduce the FreeTopo topology null and score the native lane lesions."""

import sys

from regression import OLD, ROOT, RUNS, digest, load, save

sys.path.insert(0, str(OLD))

from diff_routing_v1_evaluate import holm
from diff_routing_v2_evaluate import degree_null


def main():
    archived = OLD / "runs/diff_routing_v7/topology_audit.json"
    trials = [row for row in load(archived)["tests"] if row["model"] == 0]
    for seed in range(3):
        trials.extend(degree_null(seed, 5, raw=RUNS))
    holm(trials)

    quality = RUNS / "quality.json"
    native = {(r["seed"], r["fault"], r["lesion"]): r["full"]
              for r in load(quality) if r["model"] == 5 and r["fault"] in (0, 1)}
    lesions = []
    for seed in range(3):
        for fault in (0, 1):
            intact, fast, slow = (native[seed, fault, i] for i in range(3))
            passed = (intact["recall"] - slow["recall"] > max(0., intact["recall"] - fast["recall"])
                      and fast["rmse"] - intact["rmse"] > max(0., slow["rmse"] - intact["rmse"]))
            lesions.append({"seed": seed, "fault": fault, "intact": intact,
                            "fast_removed": fast, "slow_removed": slow,
                            "directional_double_dissociation": passed})

    sources = [archived, quality, ROOT / "freetopo_v1_causal_audit.py",
               OLD / "diff_routing_v1_evaluate.py", OLD / "diff_routing_v2_evaluate.py",
               *(RUNS / f"topology_s{seed}_m5.npz" for seed in range(3))]
    save(RUNS / "causal_audit.json", {"draws_per_test": 4096, "holm_family": len(trials),
                                     "sources_sha256": {p.name: digest(p) for p in sources},
                                     "tests": trials, "lesions": lesions})
    return 0 if all(row["directional_double_dissociation"] for row in lesions) else 1


if __name__ == "__main__":
    sys.exit(main())
