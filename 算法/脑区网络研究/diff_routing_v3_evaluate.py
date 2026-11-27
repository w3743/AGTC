"""Re-run the v2 native protocol on the paired Main and bounded checkpoints."""
import argparse
import json

import diff_routing_v2_evaluate as v2
import diff_routing_v3_io as io
from diff_routing_v3_model import BASE, BOUNDED, NAMES


def read(name, root=io.RUN):
    return json.loads((root / f"{name}.json").read_text(encoding="utf-8"))


def compare_reference(evidence):
    original = read("native_summary", io.REFERENCE)
    checks = []
    for cohort, rows in evidence.items():
        previous = {(r["seed"], r.get("fault")): r for r in original[cohort] if r["model"] == 0}
        for row in (r for r in rows if r["model"] == 0):
            key = row["seed"], row.get("fault")
            # The new run instruments each early return while replaying the same tour.
            comparable = row
            if "tour" in row:
                comparable = {**row, "tour": [
                    {k: v for k, v in visit.items() if k != "early_by_group"} for visit in row["tour"]]}
            same = comparable == previous[key]
            checks.append({"cohort": cohort, "seed": key[0], "fault": key[1], "exact": same})
            if not same:
                changed = [k for k, v in comparable.items() if previous[key].get(k) != v]
                raise RuntimeError(f"v2 Main replay mismatch in {cohort} {key}: {changed}")
    assert len(checks) == 30
    return checks


def transition_audit(evidence):
    rows = []
    for suite in ("lifetime", "fresh_lifetime"):
        for run in evidence[suite]:
            if run["seed"] in (1, 11, 2):
                regime = next(r for r in run["tour"] if r["regime"] == 4)
                rows.append({"stream": run["seed"], "model": run["model"], **regime})
    historical = read("native_summary", io.REFERENCE)
    for suite in ("lifetime", "fresh_lifetime"):
        for run in historical[suite]:
            if run["model"] != 2 or run["seed"] not in (1, 11, 2):
                continue
            row = next(r for r in run["tour"] if r["regime"] == 4)
            rows.append({"stream": run["seed"], "model": 2, "historical": True, **row})
    assert sum(r["model"] == BOUNDED for r in rows) == 3
    return sorted(rows, key=lambda r: ((1, 11, 2).index(r["stream"]), r["model"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--core", type=int, default=5)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quality-only", action="store_true")
    modes.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    train = read("training_summary")
    assert {(f["seed"], f["model"]) for f in train["fits"]} == {(s, k) for s in range(3) for k in NAMES}
    assert train["baseline_sha"] == BASE and train["curriculum"] is False
    assert train["source_sha256"] == io.source_hashes()
    if not args.timing_only:
        output = v2.evaluate(train, io=io)
        v2.paired_statistics(output, run=io.RUN, names=NAMES)
        io.save(io.RUN / "transition_audit.json", {"rows": transition_audit(output),
                                                   "v2_main_native_exact": compare_reference(output)})
    if not args.quality_only:
        v2.timing(args.core, train, io=io)


if __name__ == "__main__":
    main()
