"""Replay the paired v2 quality, lifetime, topology and timing protocol."""
import argparse
import json
import subprocess

import diff_routing_v2_evaluate as v2
from diff_routing_v3_evaluate import compare_reference
import diff_routing_v4_io as io
from diff_routing_v4_model import BASE, NAMES

R4_STREAMS = (1, 11, 2)


def transition_audit(evidence):
    rows = []
    for suite in ("lifetime", "fresh_lifetime"):
        for run in evidence[suite]:
            regime = next(r for r in run["tour"] if r["regime"] == 4)
            rows.append({"stream": run["seed"], "model": run["model"], **regime})
    return {"rows": rows, "v2_main_native_exact": compare_reference(evidence)}


def recruited_timing(core, train):
    source = io.ROOT / "diff_routing_v4_recruited_bench.cpp"
    executable = io.RAW / "recruited_bench"
    flags = io.FLAGS[:-1]
    subprocess.run(["g++", *flags, str(source), "-o", str(executable)], check=True, cwd=io.ROOT)
    records = []
    for fit in train["fits"]:
        seed, kind = fit["seed"], fit["model"]
        weights = io.model_path(seed, kind)
        raw = io.RAW / f"recruited_timing_s{seed}_m{kind}.ns"
        argv = ["taskset", "-c", str(core), str(executable), str(weights), str(raw), str(seed)]
        cells = json.loads(subprocess.check_output(argv, text=True, cwd=io.ROOT))
        assert len(cells) == 8 and all(c["samples"] == 49152 for c in cells)
        assert raw.stat().st_size == sum(c["samples"] for c in cells) * 4
        records.append({"seed": seed, "model": kind, "cells": cells, "raw_file": raw.name,
                        "raw_sha256": io.digest(raw), "weight_sha256": io.digest(weights)})
    io.save(io.RUN / "arm64_recruited_timing_summary.json", {
        "pin": core, "source_sha256": io.digest(source), "executable_sha256": io.digest(executable),
        "flags": flags, "nominal_warmup": 4096, "recruited_warmup": 4096, "results": records,
    })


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
        recruited_timing(args.core, train)


if __name__ == "__main__":
    main()
