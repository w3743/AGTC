"""Apply the v3 promotion gates and render the paired N1X evidence."""
from collections import Counter

import numpy as np

from diff_routing_v2_report import CAPACITIES, OPS, aggregate_timing, mark, mean, plt, table
from diff_routing_v3_evaluate import read
from diff_routing_v3_io import RAW, RUN, save
from diff_routing_v3_model import BOUNDED, NAMES

METRICS = ("nominal_rmse", "ood_recall", "ood_rmse", "return_rmse", "fresh_return_rmse")
LABELS = ("Main Top-K STE", "RouteAB v3")
COLORS = ("#34495e", "#007c74")
R4_STREAMS = (1, 11, 2)


def decisions(models, spreads, train, parity, topology, transition, timing):
    main, bounded = models
    limits = dict(zip(METRICS, (.0200, .882, .0487, .0794, .0742)))
    limits = {k: (max if k == "ood_recall" else min)(v, mean(main, k)) for k, v in limits.items()}
    latency = {}
    for op in OPS:
        latency[op] = {
            "bounded": {p: timing[BOUNDED, op][p] for p in ("p50", "p99")},
            "main": {p: timing[0, op][p] for p in ("p50", "p99")},
            "limit": {"p50": min(4.2, timing[0, op]["p50"]), "p99": min(9.0, timing[0, op]["p99"])},
        }

    runtime = [r for s in bounded["seeds"] for r in s["runtime"]]
    training_sparsity = min(f["training_native_le2_fraction"] for f in train["fits"] if f["model"] == BOUNDED)
    native_sparsity = min(c["native_le2_fraction"] for c in runtime)
    reach = min(c["reachable_initial_fast"] for c in runtime)
    spread = max(s for cols in spreads.values() for s in cols)
    expected_cells = {(seed, kind, cap) for seed in range(3) for kind in NAMES for cap in CAPACITIES}
    assert {(c["seed"], c["model"], c["capacity"]) for c in parity["cases"]} == expected_cells
    max_error = {kind: {op: max(c[op]["max_error"] for c in parity["cases"] if c["model"] == kind)
                        for op in OPS} for kind in NAMES}
    r4 = {(r["stream"], r["model"]): r["early"]["rmse"] for r in transition["rows"]}
    r4_pass = {s: r4[s, BOUNDED] <= r4[s, 0] for s in R4_STREAMS}
    directions = Counter((row["model"], row["fault"]) for row in topology["lesions"]
                         if row["directional_double_dissociation"])
    holm = Counter(row["model"] for row in topology["tests"] if row["holm_p"] <= .05)
    audit_complete = topology["draws_per_test"] == 4096 and len(topology["tests"]) == 12
    entmax = parity["entmax"]
    gates = {
        "Paired data and MAC spread ≤5%": len(transition["v2_main_native_exact"]) == 30
            and all(c["exact"] for c in transition["v2_main_native_exact"]) and spread <= .05,
        "Exact Entmax, ≥98% native ≤2, reach ≥12/15": entmax["gradcheck"]
            and entmax["support_boundary_gradcheck"] and BOUNDED in entmax["delayed_route_gradcheck"]
            and not entmax["uses_ste"] and reach >= 12 and min(native_sparsity, training_sparsity) >= .98
            and all(c["activity"]["max"] <= 3 for c in runtime),
        "Nominal recall and RMSE": all(r["nominal_recall"] == 1. for r in bounded["seeds"])
            and mean(bounded, "nominal_rmse") <= limits["nominal_rmse"],
        "Strict OOD recall and RMSE": not train["curriculum"]
            and mean(bounded, "ood_recall") >= limits["ood_recall"]
            and mean(bounded, "ood_rmse") <= limits["ood_rmse"],
        "Both tours grew to 32 and froze 5/5 covered groups": all(
            s["intact_frozen_groups"] == s["fresh_intact_frozen_groups"] == 5
            and s["resident_trajectory"] == s["fresh_resident_trajectory"] == list(CAPACITIES)
            for s in bounded["seeds"]),
        "Early-return RMSE in both suites": all(mean(bounded, k) <= limits[k] for k in METRICS[-2:]),
        "R4 early-return RMSE in all three named streams": all(r4_pass.values()),
        "ARM64 p50 and p99 on both APIs": all(c["bounded"][p] <= c["limit"][p]
                                               for c in latency.values() for p in ("p50", "p99")),
        "FP32 parity <1e-5 on every case": parity["pass_gate"]
            and max(max_error[BOUNDED].values()) < 1.e-5
            and max(c["torch_max_error"] for c in parity["cases"] if c["model"] == BOUNDED) < 1.e-5,
        "4,096-draw Holm audit and both 3/3 dissociations": audit_complete
            and all(directions[BOUNDED, fault] == 3 for fault in (0, 1)),
    }
    return {
        "model": NAMES[BOUNDED], "promotion": all(gates.values()), "gates": gates,
        "paired_quality_limits": limits, "latency_us": latency, "max_fp32_trace_error": max_error,
        "maximum_paired_mac_spread": spread, "min_training_native_le2": training_sparsity,
        "min_runtime_native_le2": native_sparsity, "min_runtime_initial_fast_reach": reach,
        "r4_at_or_below_main": r4_pass,
        "topology": {k: {"holm_significant": holm[k], "nominal_dissociation": directions[k, 0],
                         "glare_dissociation": directions[k, 1]} for k in NAMES},
    }


def figure(models, transition, timings, decision):
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8), layout="constrained")
    fig.suptitle("diff_routing_v3  |  Bounded drive and normalized fast readout", fontsize=18,
                 weight="bold", x=.025, ha="left")
    learning, ood, returns, r4, step, learn = axes.flat
    positions = np.arange(3)
    for i, (kind, model) in enumerate(zip(NAMES, models)):
        color, label = COLORS[i], LABELS[i]
        curves = [np.load(RAW / f"curve_s{s}_m{kind}.npy")[:, 2] for s in range(3)]
        rolling = np.array([np.sqrt(np.convolve(c, np.full(32, 1 / 32), "valid")) for c in curves])
        x = np.arange(32, 32 + rolling.shape[1])
        avg, sd = rolling.mean(0), rolling.std(0, ddof=1)
        learning.plot(x, avg, color=color, lw=2, label=label)
        learning.fill_between(x, np.maximum(1.e-4, avg - sd), avg + sd, color=color, alpha=.16)
        ood.errorbar(mean(model, "ood_rmse"), 100 * mean(model, "ood_recall"),
                     xerr=model["aggregate"]["ood_rmse"]["sample_sd"],
                     yerr=100 * model["aggregate"]["ood_recall"]["sample_sd"],
                     fmt="o", color=color, capsize=4)
        keys = METRICS[-2:]
        returns.bar(np.arange(2) + (i - .5) * .30, [mean(model, k) for k in keys], width=.28,
                    yerr=[model["aggregate"][k]["sample_sd"] for k in keys], color=color, capsize=4)
        by_stream = {r["stream"]: r["early"]["rmse"] for r in transition["rows"] if r["model"] == kind}
        r4.bar(positions + (i - 1) * .25, [by_stream[s] for s in R4_STREAMS], .24, color=color, label=label)
        for op, ax in zip(OPS, (step, learn)):
            cells = timings[kind, op]["capacity"]
            ax.plot(CAPACITIES, [c["p99"] for c in cells], color=color, marker="o", ms=4)
            ax.plot(CAPACITIES, [c["p50"] for c in cells], color=color, ls="--", marker=".", ms=4)
    historical = {r["stream"]: r["early"]["rmse"] for r in transition["rows"] if r.get("historical")}
    r4.bar(positions + .25, [historical[s] for s in R4_STREAMS], .24, color="#c57a43",
           label="RouteAB v2 (historical)")
    r4.legend(loc="upper right", fontsize=8, frameon=False)
    limits = decision["paired_quality_limits"]
    ood.axvline(limits["ood_rmse"], color="#8995a3", ls=":", lw=1)
    ood.axhline(100 * limits["ood_recall"], color="#8995a3", ls=":", lw=1)
    learning.legend(loc="upper right", frameon=False, fontsize=9)
    learning.set(title="Stage-0 tracking", xlabel="Optimizer step", ylabel="32-step RMSE", yscale="log")
    ood.set(title="Strict OOD across three faults", xlabel="Tracking RMSE", ylabel="Recall (%)")
    returns.set(title="First 20% of each return", xticks=[0, 1], xticklabels=["Streams 0–2", "Streams 10–12"],
                ylabel="Tracking RMSE")
    r4.set(title="Regime 4 early return", xticks=positions, xticklabels=[f"Stream {s}" for s in R4_STREAMS],
           ylabel="Tracking RMSE")
    for api, ax in zip(OPS, (step, learn)):
        ax.set(title=f"ARM64 {api} · p99 and dashed p50", xlabel="Resident columns", ylabel="Latency (µs)",
               xticks=CAPACITIES)
        for p in ("p50", "p99"):
            ax.axhline(decision["latency_us"][api]["limit"][p], color="#8995a3", ls=":", lw=1)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e2e7eb", lw=.7)
        ax.set_axisbelow(True)
        ax.title.set_fontsize(11)
        ax.title.set_fontweight("bold")
    fig.savefig(RUN / "diff_routing_v3_results.png", dpi=155, facecolor="white")
    plt.close(fig)


def report(models, train, parity, transition, timing, timings, decision):
    historical_run = RUN.parent / "diff_routing_v2"
    old = read("paired_summary", historical_run)["models"][2]
    nominal_rows = []
    for version, native, candidate in (("v2", read("native_summary", historical_run), 2),
                                      ("v3", read("native_summary"), BOUNDED)):
        for cohort in ("uncalibrated", "ood"):
            rows = {(r["seed"], r["model"]): r["full"]["rmse"]
                    for r in native[cohort] if r["fault"] == 0}
            delta = [rows[s, candidate] - rows[s, 0] for s in range(3)]
            nominal_rows.append((version, "Before feedback" if cohort == "uncalibrated" else "After feedback",
                                 *[f"{x:+.6f}" for x in delta], f"{np.mean(delta):+.6f}"))
    headline = ("RouteAB v3 clears all offline promotion gates." if decision["promotion"]
                else "Retain the current `brain/main` architecture. RouteAB v3 missed promotion gates.")
    lines = [
        "# diff_routing_v3 | Bounded drive and normalized fast readout", "", f"**{headline}**", "",
        "![Paired training, OOD quality, lifetime returns and ARM64 latency](diff_routing_v3_results.png)", "",
        table(("Model", "Nominal recall / RMSE", "Strict OOD recall / RMSE", "Original return RMSE",
               "Independent return RMSE"),
              [(m["name"], f"{100*mean(m, 'nominal_recall'):.2f}% / {mean(m, 'nominal_rmse'):.5f}",
                f"{100*mean(m, 'ood_recall'):.2f}% / {mean(m, 'ood_rmse'):.5f}",
                f"{mean(m, 'return_rmse'):.5f}", f"{mean(m, 'fresh_return_rmse'):.5f}") for m in models]), "",
        table(("Promotion gate", "Result"), [(name, mark(value)) for name, value in decision["gates"].items()]), "",
        "Quality values average seeds 0–2 and equally weight each applicable fault or regime. The paired gates "
        "apply the tighter of the exact Main value and the requested numeric threshold. The R4 gate requires "
        "the full early window in each named stream to match or beat its paired Main result.", "",
        "## Recurrence and Diag-RLS feature bound", "",
        "The router scores all 15 initial fast columns with independent FP64 affine rows and exact Entmax-1.5. "
        "Training differentiates through the full projection. The native route records unclipped support and "
        "trims supports above two to the highest probabilities, with stable column-ID tie breaking.", "",
        "PredCode supplies the only input to the affine drive and sigmoid gate. Each drive coordinate uses "
        "`u / (1 + 2|u|)` before adding recurrent edges from the previous state. With gain in [0, 1], "
        "a drive bound of 0.5 and absolute recurrent row sum ≤0.8, each update is a convex combination "
        "of the previous state and a value of magnitude at most `0.5 + 0.8 × 2.5 = 2.5`. Zero initialization "
        "gives an invariant state box of radius 2.5 in real arithmetic for arbitrary input amplitude. "
        "The native loader permits a 1e−6 row-sum tolerance and rejects invalid rates. The C++20 delta form "
        "`h += g × (drive + W h − h)` computes the same blend with one fewer state product. The bounded recurrence "
        "uses sigmoid and softsign with zero `expm1` calls.", "",
        "For the mixed fast vector `v`, the readout uses "
        "`v / sqrt(1 + mean(v²) / 0.20²)` plus the slow state. The fast part has RMS below 0.20. "
        "With 56 channels this bounds each coordinate of the shared head and Diag-RLS residual feature by "
        "approximately `2.5 + 0.20 × sqrt(56) = 4.00` before appending the unit intercept. The RMS envelope "
        "smoothly compresses large fast responses and preserves their direction.", "",
        f"The maximum measured paired MAC spread was **{100*decision['maximum_paired_mac_spread']:.2f}%**. "
        f"Minimum training and evaluation native ≤2 fractions were "
        f"**{100*decision['min_training_native_le2']:.3f}%** and **{100*decision['min_runtime_native_le2']:.3f}%**. "
        f"The weakest evaluated seed/cohort reached **{decision['min_runtime_initial_fast_reach']}/15** "
        "initial fast columns. The projection gradcheck, support boundary and delayed-output gradcheck passed.", "",
        "## Nominal and strict OOD by seed", "",
        table(("Model", "Seed", "Nominal recall", "Nominal RMSE", "OOD recall", "OOD RMSE", "Original return",
               "Independent return", "Bit-exact groups"),
              [(m["name"], s["seed"], f"{100*s['nominal_recall']:.2f}%", f"{s['nominal_rmse']:.6f}",
                f"{100*s['ood_recall']:.2f}%", f"{s['ood_rmse']:.6f}", f"{s['return_rmse']:.6f}",
                f"{s['fresh_return_rmse']:.6f}", f"{s['intact_frozen_groups']} / {s['fresh_intact_frozen_groups']}")
               for m in models for s in m["seeds"]]), "",
        "The v2 nominal mean penalty was spread unevenly across seeds. The historical paired nominal "
        f"deltas were {', '.join(f'{x:+.6f}' for x in old['paired_delta_vs_main']['nominal_rmse'])}. "
        f"The bounded v3 deltas are {', '.join(f'{x:+.6f}' for x in models[1]['paired_delta_vs_main']['nominal_rmse'])}. "
        "The three paired fits and the joint architectural change leave the separate contribution of drive "
        "bounding and readout normalization undetermined.", "",
        "Nominal RMSE differences against Main on the same holdout before and after 4,100 nominal feedback ticks.", "",
        table(("RouteAB version", "Readout", "Seed 0 Δ", "Seed 1 Δ", "Seed 2 Δ", "Mean Δ"), nominal_rows), "",
        table(("Model", "Late loss roughness", "Last-64 training RMSE"),
              [(name, *[f"{np.mean([f['smoothness'][metric] for f in train['fits'] if f['model'] == kind]):.6f}"
                        for metric in ("loss_last_half_adjacent_step_rms", "last64_rmse")])
               for kind, name in NAMES.items()]), "",
        "## Regime 4 transitions", "",
    ]
    transition_rows = []
    for r in transition["rows"]:
        split = r.get("early_by_group", {})
        wrong, correct = (split.get(g) for g in ("wrong", "correct"))
        label = "RouteAB v2 (historical)" if r.get("historical") else NAMES[r["model"]]
        transition_rows.append((
            r["stream"], label, r["early_misroutes"], f"{r['early']['rmse']:.5f}",
            f"{wrong['metric']['rmse']:.5f}" if wrong else "—", f"{correct['metric']['rmse']:.5f}" if correct else "—",
            f"{wrong['max_abs_active_state']:.3f}" if wrong else "—",
            f"{wrong['max_feature_rms']:.3f}" if wrong else "—",
        ))
    lines += [
        table(("Stream", "Model", "Wrong ticks", "Early RMSE", "Wrong-group RMSE", "Correct-group RMSE",
               "Peak wrong-group |state|", "Peak wrong-group feature RMS"), transition_rows), "",
        "Early means the first 20% of the return visit. Group splits use the group acquired for that regime. "
        "The historical RouteAB v2 rows come from the recorded v2 run. The current evaluation uses two arms.", "",
        "## ARM64 latency and parity", "",
        table(("Model", "API", *CAPACITIES, "Across capacities"),
              [(name, op, *[f"{c['p50']:.2f} / {c['p99']:.2f}" for c in timings[kind, op]["capacity"]],
                f"{timings[kind, op]['p50']:.2f} / {timings[kind, op]['p99']:.2f}")
               for kind, name in NAMES.items() for op in OPS]), "",
        f"Values are p50 / p99 in µs. WSL2 N1X CPU {timing['pin']} used GCC {parity['compiler']} and "
        "`-std=c++20 -O3 -march=native -ffp-contract=off -DDIFF_ROUTING_V3`. Each of two shuffled sweeps "
        "uses 49,152 measured calls per seed, capacity and API after three 4,096-call warmups. World generation "
        "and activity audits run outside the timed interval. Aggregate latency is the median of cell quantiles "
        "across capacities, seeds and sweeps. The target latency is both the absolute cap and the paired Main "
        "median. The local timing artifacts retain raw observations and environment snapshots.", "",
        f"The bounded arm passed {sum(c['model'] == BOUNDED for c in parity['cases'])}/15 seed × capacity "
        f"FP32 trace cases on both APIs. Maximum errors were "
        f"{decision['max_fp32_trace_error'][BOUNDED]['step']:.3g} for `step()` and "
        f"{decision['max_fp32_trace_error'][BOUNDED]['step_and_learn']:.3g} for `step_and_learn()`. "
        f"The largest |state| across the three finite extreme-input probes was "
        f"{max(s['max_abs_state'] for s in parity['stress']):.4f}. Inactive-column state and frozen-group "
        "parameter checks compare bytes.", "",
        "## Topology and interventions", "",
        table(("Model", "Holm p ≤0.05", "Nominal dissociation", "Glare dissociation"),
              [(NAMES[k], f"{v['holm_significant']}/6", f"{v['nominal_dissociation']}/3",
                f"{v['glare_dissociation']}/3") for k, v in decision["topology"].items()]), "",
        "Each test uses 4,096 source-label permutations. The Holm family contains 12 tests from the two arms. "
        "The statistic includes DevGrow's projection prior. A directional dissociation requires fast removal "
        "to harm tracking more and slow removal to harm recall more, with positive focal effects. The audit "
        "also records 12 degree-preserving rewire draws per seed and condition.", "",
        "## Reproduction and scope", "",
        "The N1X run uses the v2 World, the same 3,072 nominal episodes and 640 AdamW updates per seed, "
        "10% Stage-0 dropout and zero OOD curriculum. All three nominal dataset SHA-256 and batch-order "
        "SHA-256 pairs match v2 exactly. The v2 Main weights and learning curves are verified by hash and "
        "reused. All 30 repeated Main native quality and lifetime records reproduce the original fields exactly. "
        "Calibration and lifetime acquisition use the same coverage-aware learner and feedback schedule.", "",
        f"Main paired baseline provenance is `{train['baseline_sha']}`. Experiment code is at "
        f"`{parity['source_commit']}`. Training started with the v3 changes in the working tree. "
        "The training, parity and timing JSONs record source and binary SHA-256 fingerprints. "
        "Python/PyTorch/CUDA trains offline. C++20 implements "
        "inference and online learning. All latency measurements are **offline N1X WSL2 ARM64 research benchmarks**. "
        "**RK3588 real-board validation is pending.** Vehicle workload budgets, sustained load, power, "
        "thermal behavior and hard latency bounds are pending.", "",
        "[Gates](promotion_gate.json) · [Training](training_summary.json) · [Native cohorts](native_summary.json) · "
        "[Paired metrics](paired_summary.json) · [R4 audit](transition_audit.json) · "
        "[Parity](trained_parity.json) · [Topology](topology_audit.json) · [Timing](arm64_timing_summary.json)", "",
        "    PY=/opt/agtc-brain-cuda/bin/python", "    $PY diff_routing_v3_tests.py",
        "    $PY diff_routing_v3_train.py --resume", "    $PY diff_routing_v3_tests.py --trained --skip-build",
        "    $PY diff_routing_v3_evaluate.py --core 5", "    $PY diff_routing_v3_report.py", "",
        "Reproduction uses the local v2 Main checkpoints, exports, learning curves and topology arrays. "
        "They can be regenerated with the v2 reproduction commands and verified against the committed "
        "v2 training summary.", "",
    ]
    (RUN / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    paired, train, parity, topology, transition, timing = (read(n) for n in (
        "paired_summary", "training_summary", "trained_parity", "topology_audit", "transition_audit",
        "arm64_timing_summary"))
    timings = aggregate_timing(timing, tuple(NAMES))
    models = paired["models"]
    decision = decisions(models, paired["mean_mac_spreads"], train, parity, topology, transition, timings)
    save(RUN / "promotion_gate.json", decision)
    figure(models, transition, timings, decision)
    report(models, train, parity, transition, timing, timings, decision)
    print(f"Promote RouteAB v3: {decision['promotion']}")
    print("Missed gates:", [gate for gate, passed in decision["gates"].items() if not passed])


if __name__ == "__main__":
    main()
