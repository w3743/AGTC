"""Score the v7 promotion gates and report the R4 transition mechanism."""
import diff_routing_v6_io as v6
import diff_routing_v7_io as io
from diff_routing_v2_report import CAPACITIES, OPS, aggregate_timing, mark, mean, table
from diff_routing_v5_report import decisions, figure
from diff_routing_v6_report import GATE_LABELS, quality_row


def gate_summary(tours):
    summary = {}
    for side in ("wrong", "correct"):
        groups = [v["early_by_group"][side] for tour in tours for v in tour]
        groups = [g for g in groups if g and g["recruited_fast_gates"]]
        count = sum(g["recruited_fast_gates"] for g in groups)
        low = sum(g["sigmoid_low_tail_gates"] for g in groups)
        high = sum(g["sigmoid_tail_gates"] for g in groups) - low
        summary[side] = {"samples": count, "low_tail": low, "high_tail": high,
                         "min_modulation": min(g["min_gate_modulation"] for g in groups),
                         "max_modulation": max(g["max_gate_modulation"] for g in groups)}
    return summary


def audit(native, diagnostic, floor):
    control_exe = io.RAW / "diagnostic_floor0"
    assert io.digest(control_exe) == diagnostic["arms"]["0"]["executable_sha256"]
    historical = v6.read("native_summary")
    added = ("sigmoid_low_tail_gates", "min_gate_modulation", "max_gate_modulation")
    control, candidate = [], []
    for suite in ("lifetime", "fresh_lifetime"):
        by_stream = {r["seed"]: r for r in historical[suite] if r["model"] == io.MGU}
        for run in native[suite]:
            if run["model"] != io.MGU:
                continue
            stream = run["seed"]
            old = io.invoke(control_exe, "lifetime", io.model_path(stream % 10, io.MGU), stream)
            for observed, saved in zip(old["tour"], by_stream[stream]["tour"], strict=True):
                comparable = {**observed, "early_by_group": {
                    side: {k: v for k, v in g.items() if k not in added} if g else None
                    for side, g in observed["early_by_group"].items()}}
                assert comparable == saved, (stream, observed["regime"])
            control.append(old["tour"])
            candidate.append(run["tour"])
    assert len(control) == len(candidate) == 6
    control_stats, candidate_stats = map(gate_summary, (control, candidate))
    assert all(floor / 100 - 3.e-8 <= g["min_modulation"] <= g["max_modulation"] <= 1.
               for g in candidate_stats.values()), candidate_stats
    return {"sigmoid_tail_cutoffs": [.05, .95], "v6_paired_control_exact": True,
            "v6": control_stats, "v7": candidate_stats}


def floor_sensitivity(native, diagnostic, decision):
    """Check the other screened floors against the locked formal return criteria."""
    results = {}
    for floor in io.FLOORS:
        selected = floor == diagnostic["selected_floor_percent"]
        if not selected:
            exe = io.RAW / f"diagnostic_floor{floor}"
            assert io.digest(exe) == diagnostic["arms"][str(floor)]["executable_sha256"]
        suites = {}
        for suite, start, metric in (("lifetime", 0, "return_rmse"),
                                     ("fresh_lifetime", 10, "fresh_return_rmse")):
            runs = ([r for r in native[suite] if r["model"] == io.MGU] if selected else
                    [io.invoke(exe, "lifetime", io.model_path(seed, io.MGU), seed + start) for seed in range(3)])
            by_stream = {r["seed"]: sum(v["early"]["rmse"] for v in r["tour"]) / len(r["tour"]) for r in runs}
            assert set(by_stream) == set(range(start, start + 3))
            average = sum(by_stream.values()) / len(by_stream)
            limit = decision["paired_quality_limits"][metric]
            suites[metric] = {"mean": average, "by_stream": by_stream, "limit": limit, "pass": average <= limit}
        results[str(floor)] = suites
    return results


def report(paired, train, parity, transition, timing, timings, decision, diagnostic, mechanism):
    models = paired["models"]
    floor = train["fast_gate_floor_percent"]
    count = sum(decision["gates"].values())
    verdict = "Eligible for offline promotion review." if decision["promotion"] else "Promotion gate remains closed."
    rows = {(r["stream"], r["model"]): r for r in transition["rows"]}
    historical = {(r["stream"], r["model"]): r for r in v6.read("transition_audit")["rows"]}

    def diagnostic_row(arm, row):
        r4 = [s["r4"]["early_by_group"] for s in row["streams"]]
        return (arm, f"{row['nominal_rmse']:.5f}", f"{row['ood_recall']:.2%} / {row['ood_rmse']:.5f}",
                f"{row['early_return_rmse']:.5f}",
                *(f"{g[side]['metric']['rmse']:.5f}" if g[side] else "—"
                  for g in r4 for side in ("wrong", "correct")))

    def tail_row(version, side, stats):
        n = stats["samples"]
        return (version, side, n, f"{stats['low_tail'] / n:.2%}", f"{stats['high_tail'] / n:.2%}",
                f"{stats['min_modulation']:.6g}–{stats['max_modulation']:.6g}")

    def r4_comparison(stream):
        for kind in (0, io.MGU):
            yield rows[stream, kind]
        yield {**historical[stream, io.MGU], "model": "v6"}

    r4_table = []
    for stream in (0, 1, 2, 10, 11, 12):
        for r in r4_comparison(stream):
            cohorts = r["early_by_group"]
            r4_table.append((
                stream, io.NAMES.get(r["model"], "RouteAB_v6_GateCentered"), r["early_misroutes"],
                r["first_correct_group_tick"], f"{r['early']['rmse']:.5f}",
                *(f"{cohorts[side]['metric']['rmse']:.5f}" if cohorts[side] else "—"
                  for side in ("wrong", "correct")),
                f"{cohorts['wrong']['stage0_base']['rmse']:.5f}" if cohorts["wrong"] else "—",
            ))
    same_r4_switch = all(
        rows[stream, io.MGU]["first_correct_group_tick"] == historical[stream, io.MGU]["first_correct_group_tick"]
        for stream in (0, 1, 2, 10, 11, 12))

    v6_stats = mechanism["v6"]["wrong"]
    ood_delta = 1. - mean(models[1], "ood_rmse") / mean(models[0], "ood_rmse")
    lines = [
        "# diff_routing_v7 | Positive fast-gate floor", "",
        f"**{count}/10 promotion gates passed. {verdict}**", "",
        "![Quality, transitions and ARM64 latency](diff_routing_v7_results.png)", "",
        table(("Model", "Nominal recall / RMSE", "Strict OOD recall / RMSE", "Original return", "Independent return"),
              [quality_row(m) for m in models]), "",
        f"Strict OOD RMSE reduction versus paired Main was {ood_delta:.2%}. "
        f"The original and independent early-return RMSE limits were "
        f"{decision['paired_quality_limits']['return_rmse']:.8f} and "
        f"{decision['paired_quality_limits']['fresh_return_rmse']:.8f}.", "",
        table(("Promotion gate", "Result"), [(k, mark(v)) for k, v in decision["gates"].items()]), "",
        "## Floor selection", "",
        f"The fast modulation is {floor / 100:.2f} + {1 - floor / 100:.2f} × sigmoid(z), with the same slow gate, "
        "exact Entmax-1.5 router, gate-only prototype centering and convex softsign recurrence as v6. "
        "All fast columns use the floor, including group 0. The ordinary route exposure and learned "
        "rate still multiply this modulation. The affine map adds a scalar multiply and add per active fast gate, "
        "counted as one MAC in the audit. It adds zero projection or recurrent-edge MACs and zero exponentials.", "",
        "The screen used frozen Seed 0 weights on Streams 0 and 1. It prioritized floors that matched or "
        "beat Seed 0 Main in nominal and OOD quality, then minimized mean early-return RMSE. "
        f"The selected floor was {floor / 100:.2f}. The original formal suite overlaps the screen. "
        "Streams 10–12 were held out from floor selection.", "",
        table(("Floor %", "Nominal RMSE", "OOD recall / RMSE", "Mean return RMSE", "R4 S0 wrong", "R4 S0 correct",
               "R4 S1 wrong", "R4 S1 correct"),
              [diagnostic_row(arm if arm != "0" else "0 (v6)", r) for arm, r in diagnostic["arms"].items()]), "",
        "## Lifetime and R4 transition audit", "",
        "The two lifetime suites use Streams 0–2 and 10–12, with paired weights from Seeds 0–2. "
        "Early return is the first 20% of each visit, with online learning disabled. Aggregation weights seeds "
        "and applicable regimes or faults equally.", "",
        table(("Floor %", "Original return RMSE", "Independent return RMSE"),
              [(f, *(f"{s[k]['mean']:.5f} ({mark(s[k]['pass'])})" for k in ("return_rmse", "fresh_return_rmse")))
               for f, s in mechanism["floor_sensitivity"].items()]), "",
        "The sensitivity replays used the same frozen checkpoints after the formal floor selection. "
        "The full quality, parity, topology and timing run uses the selected floor.", "",
        table(("Model", "Seed", "Original return", "Independent return", "Bit-exact groups (original / independent)"),
              [(m["name"], s["seed"], f"{s['return_rmse']:.5f}", f"{s['fresh_return_rmse']:.5f}",
                f"{s['intact_frozen_groups']}/5 · {s['fresh_intact_frozen_groups']}/5")
               for m in models for s in m["seeds"]]), "",
        table(("Stream", "Model", "Wrong ticks", "First correct tick", "Early RMSE",
               "Wrong-group RMSE", "Correct-group RMSE", "Wrong-group base-head RMSE"), r4_table), "",
        ("The first correct-group tick matched v6 in all six R4 streams." if same_r4_switch
         else "The first correct-group tick changed in at least one R4 stream."), "",
        "The frozen Stage-0 head is evaluated on each run’s actual recurrent features. The v6 control "
        "reproduced all 30 historical tour visits with additional low-tail counts.", "",
        table(("Arm", "Group selection", "Recruited fast-gate samples", "Raw sigmoid ≤.05", "Raw sigmoid ≥.95",
               "Effective modulation range"),
              [tail_row(version, side, stats) for version in ("v6", "v7")
               for side, stats in mechanism[version].items()]), "",
        f"The v6 wrong-group tail rate combines {v6_stats['low_tail'] / v6_stats['samples']:.2%} low tails and "
        f"{v6_stats['high_tail'] / v6_stats['samples']:.2%} high tails. The floor bounds the active fast "
        "modulation before multiplication by rate and route exposure. Inactive columns still retain their state.", "",
        "## Routing, stress, topology and FP32", "",
        f"Maximum paired MAC spread was {decision['maximum_paired_mac_spread']:.2%}. "
        f"Native support ≤2 reached at least {decision['min_training_native_le2']:.3%} at training time "
        f"and {decision['min_runtime_native_le2']:.3%} in runtime cohorts. With "
        f"{decision['min_runtime_initial_fast_reach']}/15 minimum fast-column reachability, the "
        "full-dimensional, boundary and delayed-path Entmax gradient checks passed with zero STE. "
        f"Peak absolute state under stress was {decision['stress_peak_abs_state']:.9f}.", "",
        table(("Model", "Holm p ≤ .05", "Nominal dissociation", "Glare dissociation"),
              [(io.NAMES[k], f"{r['holm_significant']}/6", f"{r['nominal_dissociation']}/3",
                f"{r['glare_dissociation']}/3") for k, r in decision["topology"].items()]), "",
        "The topology audit used 4,096 permutation draws per test, Holm correction across 12 tests, "
        "and 12 degree-preserving rewire draws per seed and condition.", "",
        table(("API", "FP32 cases <1e-5", "Maximum absolute error"),
              [(op, f"{decision['fp32_pass_count'][op]}/15", f"{decision['max_fp32_trace_error'][op]:.4g}")
               for op in OPS]), "",
        "## N1X ARM64 C++20 latency", "",
        table(("Model", "API", *CAPACITIES, "Across capacities"),
              [(io.NAMES[k], op, *(f"{c['p50']:.2f} / {c['p99']:.2f}" for c in timings[k, op]["capacity"]),
                f"{timings[k, op]['p50']:.2f} / {timings[k, op]['p99']:.2f}") for k in io.NAMES for op in OPS]), "",
        f"Values are p50 / p99 in µs on CPU {timing['pin']}, GCC {parity['compiler']} "
        f"with `{' '.join(timing['flags'])}`. Each seed, capacity, API and sweep has 49,152 timed calls "
        "after three 4,096-call warmups. The two shuffled sweeps exercise group 0 at each resident capacity. "
        "The gate uses medians of the cell quantiles, paired wins or ties on both quantiles, ≤1.05× paired Main "
        "and p99 ≤11.5 µs. WSL2 telemetry includes GPU and guest memory snapshots. CPU temperature and "
        "frequency were unavailable inside the guest.", "",
        "## Reproduction and deployment scope", "",
        f"Runner source commit `{train['source_commit']}`. Checkpoints were reused from v5 evidence "
        f"`{train['reused_v5_results_commit']}`, including the exact v2 Main checkpoints. "
        "Stage 0 used 3,072 nominal episodes per seed, 640 AdamW steps, 10% dropout and zero OOD curriculum. "
        "Dataset and batch-order hashes matched v2. All 30 paired Main native cohorts matched v2.", "",
        "**Offline local N1X WSL2 ARM64 research benchmark. RK3588 real-board validation is pending.** "
        "Python/PyTorch is the offline graph and reference. Native inference and online learning use C++20. "
        "Vehicle workload, deadline, sustained thermal and power measurements and worst-case latency remain pending.", "",
        "From the N1X worktree, with the ignored v5 checkpoints available.", "",
        "    PY=/opt/agtc-brain-cuda/bin/python",
        "    $PY diff_routing_v7_evaluate.py --diagnostic",
        "    $PY diff_routing_v7_evaluate.py --prepare",
        "    $PY diff_routing_v7_tests.py --trained --skip-build",
        "    $PY diff_routing_v7_evaluate.py --core 5",
        "    $PY diff_routing_v7_report.py", "",
        "[Gate decisions](promotion_gate.json) · [Floor screen](diagnostic_summary.json) · "
        "[Checkpoint provenance](training_summary.json) · [Paired metrics](paired_summary.json) · "
        "[Native cohorts](native_summary.json) · [R4 transitions](transition_audit.json) · "
        "[Gate mechanism](mechanism_audit.json) · [FP32 parity](trained_parity.json) · "
        "[Topology](topology_audit.json) · [Latency](arm64_timing_summary.json)", "",
    ]
    (io.RUN / "README.md").write_text("\n".join(lines), encoding="utf-8")
    figure(models, rows, timings, decision, run=io.RUN, version="v7",
           subtitle="Positive fast-gate floor", gate_labels=GATE_LABELS)


def main():
    io.require_n1x()
    names = ("paired_summary", "training_summary", "trained_parity", "topology_audit", "transition_audit",
             "arm64_timing_summary", "native_summary", "diagnostic_summary")
    paired, train, parity, topology, transition, timing, native, diagnostic = map(io.read, names)
    floor = train["fast_gate_floor_percent"]
    assert floor == diagnostic["selected_floor_percent"]
    assert train["source_sha256"] == parity["source_sha256"] == io.source_hashes()
    assert timing["executable_sha256"] == io.digest(io.EXE)
    assert timing["flags"] == parity["flags"] == io.flags(floor)
    timings = aggregate_timing(timing, tuple(io.NAMES))
    decision = decisions(paired, train, parity, topology, transition, timings, names=io.NAMES)
    decision["fast_gate_floor_percent"] = floor
    mechanism = audit(native, diagnostic, floor)
    mechanism["floor_sensitivity"] = floor_sensitivity(native, diagnostic, decision)
    io.save(io.RUN / "promotion_gate.json", decision)
    io.save(io.RUN / "mechanism_audit.json", mechanism)
    report(paired, train, parity, transition, timing, timings, decision, diagnostic, mechanism)
    print(f"{sum(decision['gates'].values())}/10 gates passed")
    for name, passed in decision["gates"].items():
        print(f"{mark(passed)} {name}")


if __name__ == "__main__":
    main()
