"""Score the ten gates and render the v6 evidence."""
from diff_routing_v2_report import CAPACITIES, OPS, aggregate_timing, mark, mean, table
from diff_routing_v5_report import RETURN, decisions, figure, r4_rows
from diff_routing_v5_evaluate import R4_STREAMS
import diff_routing_v5_io as v5
import diff_routing_v6_io as io

GATE_LABELS = (
    "MAC spread", "Exact Entmax / routing", "Nominal quality", "Strict OOD", "Growth / freeze",
    "Early return", "State bound", "ARM64 latency", "FP32 parity", "Topology / lesions",
)


def quality_row(model):
    return (model["name"], f"{mean(model, 'nominal_recall'):.2%} / {mean(model, 'nominal_rmse'):.5f}",
            f"{mean(model, 'ood_recall'):.2%} / {mean(model, 'ood_rmse'):.5f}",
            *(f"{mean(model, key):.5f}" for key in RETURN))


def probes(transition, native, diagnostic):
    rows = {(r["stream"], r["model"]): r for r in transition["rows"]}
    historical = {(r["stream"], r["model"]): r for r in v5.read("transition_audit")["rows"]}
    replay_exes = {policy: io.RAW / f"diagnostic_{policy}" for policy in ("gate_and_drive", "none")}
    for policy, exe in replay_exes.items():
        assert io.digest(exe) == diagnostic["arms"][policy]["executable_sha256"]
    r4 = []
    for stream in R4_STREAMS:
        main, candidate = (rows[stream, kind]["early_by_group"]["wrong"] for kind in io.NAMES)
        prior = historical[stream, io.MGU]["early_by_group"]["wrong"]
        weights = io.model_path(stream % 10, io.MGU)
        replay = {}
        for policy, exe in replay_exes.items():
            life = io.invoke(exe, "lifetime", weights, stream)
            replay[policy] = next(r for r in life["tour"] if r["regime"] == 4)["early_by_group"]
        old_wrong = replay["gate_and_drive"]["wrong"]
        assert all(old_wrong[k] == v for k, v in prior.items())
        r4.append({
            "stream": stream, "ticks": candidate["metric"]["ticks"], "main_rmse": main["metric"]["rmse"],
            "v5_rmse": prior["metric"]["rmse"], "v6_rmse": candidate["metric"]["rmse"],
            "main": main, "v5": old_wrong, "v6": candidate, "uncentred": replay["none"]["wrong"],
        })

    tails = {}
    for side in ("wrong", "correct"):
        groups = [visit["early_by_group"][side] for suite in ("lifetime", "fresh_lifetime")
                  for run in native[suite] if run["model"] == io.MGU for visit in run["tour"]]
        count = sum(g["recruited_fast_gates"] for g in groups if g)
        total = sum(g["sigmoid_tail_gates"] for g in groups if g)
        tails[side] = {"gate_samples": count, "sigmoid_tail_gates": total, "fraction": total / count}
    r4_diagnostic = {name: next(r for r in row["lifetime"]["tour"] if r["regime"] == 4)
                     for name, row in diagnostic["arms"].items()}
    return rows, {
        "r4_wrong_group": r4, "recruited_fast_sigmoid_tails": tails,
        "tail_cutoffs": [.05, .95], "seed0_stream0_r4": r4_diagnostic,
    }


def report(models, train, parity, rows, timing, timings, decision, diagnostic, mechanism):
    candidate = models[1]
    gate_count = sum(decision["gates"].values())
    verdict = ("Promote the candidate for offline brain/main research." if decision["promotion"]
               else "Keep the current brain/main architecture.")
    prior = v5.read("paired_summary")["models"][1]
    tails = mechanism["recruited_fast_sigmoid_tails"]
    r4 = mechanism["r4_wrong_group"]
    base_errors = [r["v6"]["stage0_base"]["rmse"] for r in r4]

    def r4_gate_probe(row):
        yield row["stream"]
        for variant in ("v6", "uncentred"):
            group = row[variant]
            yield f"{group['sigmoid_tail_gates'] / group['recruited_fast_gates']:.2%}"
            yield f"{group['metric']['rmse']:.5f}"

    diag_arms = {
        "main": "Main Top-K STE", "gate_and_drive": "v5 gate and drive centred",
        "gate_only": "v6 gate-only centring", "none": "Full uncentred input",
    }
    lines = [
        "# diff_routing_v6 | Gate-only prototype centring", "",
        f"**{gate_count}/10 promotion gates passed. {verdict}**", "",
        "![Paired quality, return errors and ARM64 latency](diff_routing_v6_results.png)", "",
        table(("Model", "Nominal recall / RMSE", "Strict OOD recall / RMSE", "Original return", "Independent return"),
              [quality_row(m) for m in (models[0], prior, candidate)]), "",
        table(("Promotion gate", "Result"), [(k, mark(v)) for k, v in decision["gates"].items()]), "",
        "The lifetime suites are Streams 0–2 and 10–12, with paired weights from Seeds 0–2. Early return "
        "covers the first 20% of each visit with online learning disabled. Aggregation weights seeds and "
        "applicable regimes or faults equally. Gates use the tighter of the requested limit and exact paired Main.",
        "", "## Input change and Seed 0 selection", "",
        "Recruited fast columns subtract the slot prototype shift over the first 18 PredCode channels for "
        "`W_g` only. The candidate projection `W_in` receives full PredCode input. Group 0 and the slow column "
        "use full input for both projections. The v5 convex softsign update, router, growth, and Diag-RLS "
        "readout are retained. The gate input and candidate input coincide in group 0, so the frozen "
        "Stage-0 weights are shared by all three MGU variants. Their C++20 nominal replays matched exactly.", "",
        table(("Seed 0 / Stream 0", "Mean early-return RMSE", "R4 wrong-group RMSE"),
              [(label, f"{diagnostic['arms'][policy]['early_return_rmse']:.8f}",
                f"{mechanism['seed0_stream0_r4'][policy]['early_by_group']['wrong']['metric']['rmse']:.5f}")
               for policy, label in diag_arms.items()]), "",
        "The selection metric was mean early-return RMSE across all five regimes. Gate-only won the "
        "two-variant diagnostic and was carried into the formal suite. The formal original suite includes "
        "the selection stream. Streams 10–12 give the independent check.", "",
        "## Lifetime results", "",
        table(("Model", "Seed", "Nominal RMSE", "OOD recall", "OOD RMSE", "Original return", "Independent return",
               "Bit-exact covered groups"), [
            (m["name"], s["seed"], f"{s['nominal_rmse']:.6f}", f"{s['ood_recall']:.2%}", f"{s['ood_rmse']:.6f}",
             *(f"{s[k]:.6f}" for k in RETURN), f"{s['intact_frozen_groups']} / {s['fresh_intact_frozen_groups']}")
            for m in models for s in m["seeds"]]), "",
        "### R4 wrong-group and correct-group error", "",
        table(("Stream", "Model", "Wrong ticks", "Early RMSE", "Wrong-group RMSE", "Correct-group RMSE",
               "Wrong-group share of squared error", "Wrong-group state peak", "Correct-group state peak"),
              r4_rows(rows, names=io.NAMES)), "",
        table(("Stream", "Model", "Wrong-group RMSE", "Base-head RMSE",
               "RMSE with intercept subtracted", "Intercept RMS by tracking axis"),
              [(r["stream"], variant, f"{r[variant]['metric']['rmse']:.5f}",
                f"{r[variant]['stage0_base']['rmse']:.5f}", f"{r[variant]['without_frozen_intercept']['rmse']:.5f}",
                " / ".join(f"{x:.5f}" for x in r[variant]["intercept_rms_by_axis"]))
               for r in mechanism["r4_wrong_group"] for variant in ("main", "v5", "v6")]), "",
        "The base-head probe evaluates the frozen Stage-0 head on the actual recurrent features. The intercept "
        "probe subtracts the active group’s fitted intercept from its prediction while leaving its fitted "
        "feature weights and recurrent trajectory in place.", "",
        f"Gate-only centring reduced the first-axis intercept on all three streams. The frozen base head still "
        f"had wrong-group RMSE of **{min(base_errors):.2f}–{max(base_errors):.2f}**. Subtracting the remaining "
        "intercept left the wrong-group RMSE above Main on all three streams.", "",
        f"Across the formal early returns, recruited fast sigmoid tails (≤.05 or ≥.95) were "
        f"**{tails['correct']['fraction']:.2%}** on correct-group ticks "
        f"({tails['correct']['sigmoid_tail_gates']:,}/{tails['correct']['gate_samples']:,}) and "
        f"**{tails['wrong']['fraction']:.2%}** on wrong-group ticks "
        f"({tails['wrong']['sigmoid_tail_gates']:,}/{tails['wrong']['gate_samples']:,}).", "",
        table(("R4 stream", "Gate-only tail fraction", "Gate-only wrong RMSE",
               "Uncentred tail fraction", "Uncentred wrong RMSE"), [tuple(r4_gate_probe(r)) for r in r4]), "",
        "The uncentred policy reduced both tail frequency and wrong-group RMSE on these streams, with "
        "RMSE still above Main. Each policy replay includes acquisition, so the frozen readouts and "
        "recurrent trajectories can differ.", "",
        "## Routing, state and causal checks", "",
        f"Maximum paired MAC spread was **{decision['maximum_paired_mac_spread']:.2%}**. Minimum native ≤2 routing "
        f"was **{decision['min_training_native_le2']:.3%}** in training and **{decision['min_runtime_native_le2']:.3%}** "
        f"across runtime cohorts. The least-complete cohort reached **{decision['min_runtime_initial_fast_reach']}/15** "
        "fast columns. Exact Entmax-1.5 passed the full-dimensional, support-boundary and delayed-route "
        "gradient checks with zero STE.", "",
        f"The highest absolute state in the three extreme-input tests was **{decision['stress_peak_abs_state']:.8f}**. "
        "The probes include ±100 sensor draws in every group and ±1,000,000 control-channel inputs.", "",
        table(("Model", "Holm p ≤ .05", "Nominal dissociation", "Glare dissociation"),
              [(io.NAMES[k], f"{r['holm_significant']}/6", f"{r['nominal_dissociation']}/3",
                f"{r['glare_dissociation']}/3") for k, r in decision["topology"].items()]), "",
        "Topology uses 4,096 source-label permutation draws for each of 12 Holm-adjusted tests. The lesion "
        "criterion requires a larger tracking loss after fast removal and a larger recall loss after slow "
        "removal, with both focal effects positive. There are 12 degree-preserving rewire draws per seed and condition.",
        "", "## ARM64 C++20 timing and FP32 parity", "",
        table(("Model", "API", *CAPACITIES, "Across capacities"), [
            (io.NAMES[kind], op, *(f"{c['p50']:.2f} / {c['p99']:.2f}" for c in timings[kind, op]["capacity"]),
             f"{timings[kind, op]['p50']:.2f} / {timings[kind, op]['p99']:.2f}")
            for kind in io.NAMES for op in OPS]), "",
        f"Values are p50 / p99 in µs on pinned CPU {timing['pin']}, GCC {parity['compiler']}, "
        f"`{' '.join(parity['flags'])}`. Per seed, capacity, API and sweep, 49,152 calls follow three "
        "4,096-call warmups. The two shuffled sweeps exercise group 0 at each resident capacity. Reported "
        "aggregates are medians of the cell quantiles. WSL2 exposed GPU telemetry and guest memory snapshots. "
        "CPU frequency and CPU temperature were unavailable in the guest. The gate uses the paired aggregate win or tie, "
        "≤1.05× Main and p99 ≤11.5 µs.", "",
        f"FP32 parity passed **{decision['fp32_pass_count']['step']}/15** for step and "
        f"**{decision['fp32_pass_count']['step_and_learn']}/15** for online learning, with peak errors "
        f"**{decision['max_fp32_trace_error']['step']:.3g}** and "
        f"**{decision['max_fp32_trace_error']['step_and_learn']:.3g}**. Traces visit all allocated groups.", "",
        "## Reproduction and deployment scope", "",
        f"The runner was compiled from `{train['source_commit']}` and reused all six exported checkpoints "
        f"from the v5 evidence at `{train['reused_v5_results_commit']}`. The manifests record the original "
        "fit provenance and all checkpoint hashes. Stage 0 used 3,072 nominal episodes per seed, 640 AdamW "
        "steps, 10% dropout and zero OOD curriculum. All three saved dataset and batch-order records matched "
        "v2 and all 30 paired Main native replays matched v2.", "",
        "These are **offline local N1X WSL2 ARM64 research benchmarks**. Offline training used "
        "Python/PyTorch/CUDA. Inference and online learning use C++20. **RK3588 real-board validation is pending.** "
        "Vehicle workload, deadline, sustained thermal and power measurements, and worst-case latency remain pending.", "",
        "From the local N1X worktree, with the ignored v5 raw checkpoints available:", "",
        "    PY=/opt/agtc-brain-cuda/bin/python",
        "    $PY diff_routing_v6_evaluate.py --diagnostic",
        "    $PY diff_routing_v6_evaluate.py --prepare",
        "    $PY diff_routing_v6_tests.py --trained --skip-build",
        "    $PY diff_routing_v6_evaluate.py --core 5",
        "    $PY diff_routing_v6_report.py", "",
        "[Gate decisions](promotion_gate.json) · [Seed 0 diagnostic](diagnostic_summary.json) · "
        "[Checkpoint provenance](training_summary.json) · [Paired metrics](paired_summary.json) · "
        "[Native cohorts](native_summary.json) · [Transitions](transition_audit.json) · "
        "[Mechanism probes](mechanism_audit.json) · [Parity](trained_parity.json) · "
        "[Topology](topology_audit.json) · [Latency](arm64_timing_summary.json)", "",
    ]
    (io.RUN / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    paired, train, parity, topology, transition, timing, native, diagnostic = (io.read(name) for name in (
        "paired_summary", "training_summary", "trained_parity", "topology_audit", "transition_audit",
        "arm64_timing_summary", "native_summary", "diagnostic_summary"))
    assert diagnostic["selected"] == train["centering_policy"] == io.POLICY
    assert train["source_sha256"] == parity["source_sha256"] == io.source_hashes()
    assert timing["executable_sha256"] == io.digest(io.EXE)
    timings = aggregate_timing(timing, tuple(io.NAMES))
    decision = decisions(paired, train, parity, topology, transition, timings, names=io.NAMES)
    rows, mechanism = probes(transition, native, diagnostic)
    io.save(io.RUN / "promotion_gate.json", decision)
    io.save(io.RUN / "mechanism_audit.json", mechanism)
    figure(paired["models"], rows, timings, decision, run=io.RUN, version="v6", subtitle="Gate-only centring",
           gate_labels=GATE_LABELS)
    report(paired["models"], train, parity, rows, timing, timings, decision, diagnostic, mechanism)
    print(f"{sum(decision['gates'].values())}/10 gates passed")
    for name, passed in decision["gates"].items():
        print(f"{mark(passed)} {name}")


if __name__ == "__main__":
    main()
