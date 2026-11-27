"""Replay the paired v2 quality, lifetime, topology and timing protocol."""
import argparse

import diff_routing_v2_evaluate as v2
from diff_routing_v3_evaluate import compare_reference
import diff_routing_v5_io as io
from diff_routing_v5_model import BASE, NAMES

R4_STREAMS = (1, 11, 2)


def transition_audit(evidence):
    rows = []
    for suite in ("lifetime", "fresh_lifetime"):
        for run in evidence[suite]:
            regime = next(r for r in run["tour"] if r["regime"] == 4)
            rows.append({"stream": run["seed"], "model": run["model"], **regime})
    return {"rows": rows, "v2_main_native_exact": compare_reference(evidence)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--core", type=int, default=5)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quality-only", action="store_true")
    modes.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    io.require_n1x()
    train = io.read("training_summary")
    assert train["baseline_sha"] == BASE and train["curriculum"] is False
    assert train["source_sha256"] == io.source_hashes()
    assert {(f["seed"], f["model"]) for f in train["fits"]} == {(s, k) for s in range(3) for k in NAMES}
    if not args.timing_only:
        output = v2.evaluate(train, io=io)
        v2.paired_statistics(output, run=io.RUN, names=NAMES)
        io.save(io.RUN / "transition_audit.json", transition_audit(output))
    if not args.quality_only:
        v2.timing(args.core, train, io=io)


if __name__ == "__main__":
    main()
