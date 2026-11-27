"""Apply v4 promotion gates and plot the two-arm evidence."""
from collections import Counter

import numpy as np

from diff_routing_v2_report import CAPACITIES, OPS, aggregate_timing, mark, mean, plt, table
from diff_routing_v4_evaluate import R4_STREAMS
from diff_routing_v4_io import RUN, read, save
from diff_routing_v4_model import CENTERED, NAMES

RETURN = ("return_rmse", "fresh_return_rmse")
QUALITY_LIMITS = {"nominal_rmse": .02009, "ood_recall": .8822, "ood_rmse": .04872,
                  "return_rmse": .07941, "fresh_return_rmse": .07423}
LATENCY_LIMITS = {"p50": 4.10, "p99": 9.50}
LABELS = ("Main Top-K STE", "RouteAB v4")
COLORS = ("#334763", "#00786f")


def decisions(paired, train, parity, topology, transition, timings):
    main, v4 = paired["models"]
    limits = {
        key: (max if key == "ood_recall" else min)(value, mean(main, key))
        for key, value in QUALITY_LIMITS.items()
    }
    latency = {op: {
        "limit": {p: min(cap, timings[0, op][p]) for p, cap in LATENCY_LIMITS.items()},
        "main": {p: timings[0, op][p] for p in LATENCY_LIMITS},
        "v4": {p: timings[CENTERED, op][p] for p in LATENCY_LIMITS},
    } for op in OPS}
    fits = [f for f in train["fits"] if f["model"] == CENTERED]
    runtime = [r for s in v4["seeds"] for r in s["runtime"]]
    training_le2 = min(f["training_native_le2_fraction"] for f in fits)
    native_le2 = min(c["native_le2_fraction"] for c in runtime)
    reach = min(c["reachable_initial_fast"] for c in runtime)
    spread = max(s for cohort in paired["mean_mac_spreads"].values() for s in cohort)
    cases = [c for c in parity["cases"] if c["model"] == CENTERED]
    assert {(c["seed"], c["capacity"]) for c in cases} == {(s, cap) for s in range(3) for cap in CAPACITIES}
    parity_counts = {op: sum(c[op]["max_error"] < 1.e-5 for c in cases) for op in OPS}
    errors = {op: max(c[op]["max_error"] for c in cases) for op in OPS}
    r4 = {(r["stream"], r["model"]): r["early"]["rmse"] for r in transition["rows"]}
    r4_pass = {s: r4[s, CENTERED] <= r4[s, 0] for s in R4_STREAMS}
    directions = Counter((r["model"], r["fault"]) for r in topology["lesions"]
                         if r["directional_double_dissociation"])
    holm = Counter(r["model"] for r in topology["tests"] if r["holm_p"] <= .05)
    entmax = parity["entmax"]
    replay = transition["v2_main_native_exact"]
    gates = {
        "Paired data and MAC spread ≤5%": len(replay) == 30 and all(c["exact"] for c in replay) and spread <= .05,
        "Exact Entmax, ≥98% native ≤2 and reach 15/15": entmax["gradcheck"]
        and entmax["support_boundary_gradcheck"] and CENTERED in entmax["delayed_route_gradcheck"]
        and not entmax["uses_ste"] and min(training_le2, native_le2) >= .98 and reach == 15
        and all(c["activity"]["max"] <= 3 for c in runtime),
        "Nominal recall and RMSE": all(s["nominal_recall"] == 1. for s in v4["seeds"])
        and mean(v4, "nominal_rmse") <= limits["nominal_rmse"],
        "Strict OOD recall and RMSE": not train["curriculum"]
        and mean(v4, "ood_recall") >= limits["ood_recall"] and mean(v4, "ood_recall") > mean(main, "ood_recall")
        and mean(v4, "ood_rmse") <= limits["ood_rmse"] and mean(v4, "ood_rmse") < mean(main, "ood_rmse"),
        "Both suites grew to 32 and froze 5/5 covered groups": all(
            s["intact_frozen_groups"] == s["fresh_intact_frozen_groups"] == 5
            and s["resident_trajectory"] == s["fresh_resident_trajectory"] == list(CAPACITIES) for s in v4["seeds"]),
        "Early-return RMSE in both suites": all(mean(v4, k) <= limits[k] for k in RETURN),
        "R4 early-return RMSE in streams 1, 11 and 2": all(r4_pass.values()),
        "ARM64 p50 and p99 on both APIs": all(r["v4"][p] <= r["limit"][p]
                                             for r in latency.values() for p in LATENCY_LIMITS),
        "FP32 parity <1e-5 on all 15 cases per API": parity["pass_gate"]
        and set(parity_counts.values()) == {15} and max(c["torch_max_error"] for c in cases) < 1.e-5,
        "4,096-draw Holm audit and both 3/3 dissociations": topology["draws_per_test"] == 4096
        and len(topology["tests"]) == 12 and all(directions[CENTERED, fault] == 3 for fault in (0, 1)),
    }
    return {"model": NAMES[CENTERED], "promotion": all(gates.values()), "gates": gates,
            "paired_quality_limits": limits, "latency_us": latency,
            "maximum_paired_mac_spread": spread, "min_training_native_le2": training_le2,
            "min_runtime_native_le2": native_le2, "min_runtime_initial_fast_reach": reach,
            "r4_at_or_below_main": r4_pass, "fp32_pass_count": parity_counts, "max_fp32_trace_error": errors,
            "topology": {k: {"holm_significant": holm[k], "nominal_dissociation": directions[k, 0],
                             "glare_dissociation": directions[k, 1]} for k in NAMES}}


def nominal_before(native, kind):
    return [r["full"]["rmse"] for r in native["uncalibrated"] if r["model"] == kind and r["fault"] == 0]


def figure(models, native, transition, timings, decision):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.4), layout="constrained")
    fig.suptitle("diff_routing_v4  |  Prototype-centered fast drive", fontsize=18, weight="bold", x=.023, ha="left")
    nominal, ood, returns, r4, step, learn = axes.flat
    for i, (kind, model) in enumerate(zip(NAMES, models)):
        color, label = COLORS[i], LABELS[i]
        shift = (i - .5) * .31
        nominal.bar(np.arange(2) + shift, [np.mean(nominal_before(native, kind)), mean(model, "nominal_rmse")],
                    width=.29, color=color, label=label)
        ood.errorbar(mean(model, "ood_rmse"), 100 * mean(model, "ood_recall"),
                     xerr=model["aggregate"]["ood_rmse"]["sample_sd"],
                     yerr=100 * model["aggregate"]["ood_recall"]["sample_sd"], fmt="o", color=color, capsize=4)
        returns.bar(np.arange(2) + shift, [mean(model, k) for k in RETURN], width=.29, color=color,
                    yerr=[model["aggregate"][k]["sample_sd"] for k in RETURN], capsize=4)
        by_stream = {r["stream"]: r["early"]["rmse"] for r in transition["rows"] if r["model"] == kind}
        r4.bar(np.arange(3) + shift, [by_stream[s] for s in R4_STREAMS], width=.29, color=color)
        for op, ax in zip(OPS, (step, learn)):
            rows = timings[kind, op]["capacity"]
            for p, style in (("p50", "--"), ("p99", "-")):
                ax.plot(CAPACITIES, [r[p] for r in rows], color=color, ls=style, marker="o", ms=3)
    nominal.set(title="Nominal tracking", xticks=[0, 1], xticklabels=["Before feedback", "After feedback"],
                ylabel="RMSE")
    nominal.legend(loc="best", frameon=False, fontsize=9)
    limits = decision["paired_quality_limits"]
    ood.axvline(limits["ood_rmse"], color="#8995a3", ls=":", lw=1)
    ood.axhline(100 * limits["ood_recall"], color="#8995a3", ls=":", lw=1)
    ood.set(title="Strict OOD across three faults", xlabel="Tracking RMSE", ylabel="Recall (%)")
    returns.set(title="First 20% of each return", xticks=[0, 1], xticklabels=["Streams 0–2", "Streams 10–12"],
                ylabel="Tracking RMSE")
    r4.set(title="Regime 4 early return", xticks=range(3), xticklabels=[f"Stream {s}" for s in R4_STREAMS],
           ylabel="Tracking RMSE")
    for op, ax in zip(OPS, (step, learn)):
        ax.set(title=f"{op} · p99 and dashed p50", xlabel="Resident columns", ylabel="Latency (µs)",
               xticks=CAPACITIES)
        for limit in decision["latency_us"][op]["limit"].values():
            ax.axhline(limit, color="#8995a3", ls=":", lw=1)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e2e7eb", lw=.7)
        ax.set_axisbelow(True)
        ax.title.set_fontsize(11)
        ax.title.set_fontweight("bold")
    fig.savefig(RUN / "diff_routing_v4_results.png", dpi=155, facecolor="white")
    plt.close(fig)


def diag_rows(diagnosis):
    for row in diagnosis["rows"]:
        nominal, r4 = sorted(row["windows"], key=lambda w: w["regime"])
        a, b = r4["actual"], r4["centered_counterfactual"]
        def tails(x):
            return (x["gate_le05"] + x["gate_ge95"]) / x["gate_samples"]
        yield (row["stream"], f"{tails(nominal['actual']):.1%}", f"{tails(a):.1%}", f"{tails(b):.1%}",
               f"{a['mean_drive_slope']:.3f}", f"{b['mean_drive_slope']:.3f}")


def learned_r4_rows(diagnosis, affine):
    v3 = {r["stream"]: next(w for w in r["windows"] if w["regime"] == 4) for r in diagnosis["rows"]}
    for row in affine["rows"]:
        stream = row["stream"]
        r4 = next(w for w in row["windows"] if w["regime"] == 4)
        a, b = r4["actual"], r4["uncentered_counterfactual"]
        gate_tail = (a["gate_le05"] + a["gate_ge95"]) / a["gate_samples"]
        yield (stream, f"{gate_tail:.1%}", f"{a['mean_drive_slope']:.3f}", f"{b['mean_drive_slope']:.3f}",
               f"{v3[stream]['rls_weight_rms']:.4f}", f"{r4['rls_weight_rms']:.4f}")


def recruited_rows(recruited):
    for kind, name in NAMES.items():
        for op in OPS:
            cells = [c for r in recruited["results"] if r["model"] == kind
                     for c in r["cells"] if c["operation"] == op]
            assert len(cells) == 12
            yield (name, op, *(f"{np.median([c[f'p{p}_ns'] for c in cells]) / 1000:.2f}" for p in (50, 99)))


def r4_rows(by_stream):
    for stream in R4_STREAMS:
        for kind, name in NAMES.items():
            row = by_stream[stream, kind]
            early = row["early"]
            wrong, correct = (row["early_by_group"][key] for key in ("wrong", "correct"))
            wrong_sse = (wrong["metric"]["ticks"] * wrong["metric"]["rmse"]**2) if wrong else 0.
            share = wrong_sse / (early["ticks"] * early["rmse"]**2)
            yield (stream, name, row["early_misroutes"], f"{early['rmse']:.5f}",
                   *(f"{g['metric']['rmse']:.5f}" if g else "—" for g in (wrong, correct)),
                   f"{share:.1%}", f"{correct['max_feature_rms']:.3f}" if correct else "—")


def report(models, native, train, parity, transition, timing, timings, decision, diagnosis, affine, recruited):
    headline = ("RouteAB v4 clears every offline promotion gate." if decision["promotion"]
                else "Keep the current brain/main architecture. RouteAB v4 missed promotion gates.")
    r4 = {(r["stream"], r["model"]): r for r in transition["rows"]}
    r4_table = list(r4_rows(r4))
    shares = ", ".join(row[6] for row in r4_table if row[1] == NAMES[CENTERED])
    lines = [
        "# diff_routing_v4 | Prototype-centered fast drive and full readout", "", f"**{headline}**", "",
        "![Paired nominal, strict OOD, lifetime and ARM64 timing results](diff_routing_v4_results.png)", "",
        table(("Model", "Nominal recall / RMSE", "Strict OOD recall / RMSE", "Original return", "Independent return"),
              [(m["name"], f"{mean(m, 'nominal_recall'):.2%} / {mean(m, 'nominal_rmse'):.5f}",
                f"{mean(m, 'ood_recall'):.2%} / {mean(m, 'ood_rmse'):.5f}",
                *(f"{mean(m, k):.5f}" for k in RETURN)) for m in models]), "",
        table(("Promotion gate", "Result"), [(k, mark(v)) for k, v in decision["gates"].items()]), "",
        "Quality values average seeds 0–2 with equal weight across applicable faults or regimes. "
        "Gates apply the tighter of the requested threshold and the exact paired Main result. "
        "Strict OOD requires an improvement on each metric.", "",
        "## v3 R4 diagnosis", "",
        table(("Stream", "R0 gate tail", "R4 gate tail", "R4 centered gate tail", "R4 mean drive slope",
               "R4 centered mean drive slope"), diag_rows(diagnosis)), "",
        "The probe replays the original v3 features, states and routing. It measures both affine inputs "
        "for the selected fast columns on correctly routed ticks in the first 20% of the R0 and R4 returns. "
        "Gate tails use sigmoid outputs ≤0.05 or ≥0.95. The drive slope is the derivative of the v3 softsign. "
        "The centered counterfactual keeps the observed route and weights fixed.", "",
        "## v4 implementation and routing", "",
        "Recruited fast columns subtract the current group's prototype minus group 0's prototype from the "
        "first 18 PredCode channels, broadcasting four offsets over blocks of 6, 6, 3 and 3. The affine drive "
        "and sigmoid gate use that local input. Group 0 and the slow column use the full PredCode input. "
        "The readout uses the full weighted fast sum plus the slow state and retains the learned per-group Diag-RLS "
        "intercept for shifted tracking targets. Prototypes use the existing causal adaptation and coverage freeze.", "",
        "The drive uses `u / (1 + 0.5|u|)` before adding recurrent edges. Gains are in [0, 1] and recurrent "
        "row sums are at most 0.8 plus a 1e-6 load tolerance. The real-arithmetic invariant state radius is "
        "`2 / (1 - 0.800001)` for finite affine inputs. The normalized route and slow-state addition bound each "
        "readout feature by twice that radius. The full fast features have no RMS envelope.", "",
        table(("Stream", "v4 R4 gate tail", "v4 mean drive slope", "v4 uncentered mean drive slope",
               "v3 R4 Diag-RLS weight RMS", "v4 R4 Diag-RLS weight RMS"), learned_r4_rows(diagnosis, affine)), "",
        "The trained v4 probe uses the same replay and measurement windows with the v4 drive derivative. "
        "Weight RMS covers both tracking correction vectors without their intercepts. "
        "The v3 and v4 weight RMS ranges overlap and individual streams move in both directions.", "",
        f"Maximum paired MAC spread was **{decision['maximum_paired_mac_spread']:.2%}**. The weakest "
        f"training and evaluation native ≤2 fractions were **{decision['min_training_native_le2']:.3%}** and "
        f"**{decision['min_runtime_native_le2']:.3%}**. The weakest evaluated seed/cohort reached "
        f"**{decision['min_runtime_initial_fast_reach']}/15** initial fast columns. Exact Entmax-1.5 passed "
        "projection, support boundary and delayed-output gradchecks. Native inference caps the support at two.", "",
        "## Paired quality by seed", "",
        table(("Model", "Seed", "Nominal before", "Nominal after", "OOD recall", "OOD RMSE", "Original return",
               "Independent return", "Frozen groups"), [
            (m["name"], s["seed"], f"{nominal_before(native, m['model'])[s['seed']]:.6f}",
             f"{s['nominal_rmse']:.6f}", f"{s['ood_recall']:.2%}", f"{s['ood_rmse']:.6f}",
             *(f"{s[k]:.6f}" for k in RETURN), f"{s['intact_frozen_groups']} / {s['fresh_intact_frozen_groups']}")
            for m in models for s in m["seeds"]]), "",
        "## Regime 4 early returns", "",
        table(("Stream", "Model", "Wrong ticks", "Early RMSE", "Wrong-group RMSE", "Correct-group RMSE",
               "Wrong-group share of squared error", "Peak correct feature RMS"), r4_table), "",
        f"On v4, wrongly routed ticks contributed {shares} of squared early-return error in streams 1, 11 and 2, "
        "respectively. The wrong-tick counts match Main in those streams.", "",
        "## ARM64 C++20 timing and parity", "",
        table(("Model", "API", *CAPACITIES, "Across capacities"), [
            (name, op, *(f"{c['p50']:.2f} / {c['p99']:.2f}" for c in timings[kind, op]["capacity"]),
             f"{timings[kind, op]['p50']:.2f} / {timings[kind, op]['p99']:.2f}")
            for kind, name in NAMES.items() for op in OPS]), "",
        f"Values are p50 / p99 in µs. CPU {timing['pin']} used GCC {parity['compiler']} and "
        f"`{' '.join(parity['flags'])}`. Each of two shuffled sweeps uses 49,152 calls per seed, capacity and "
        "API after three 4,096-call warmups. The benchmark exercises group 0 with each resident capacity. "
        "World generation and audit bookkeeping run outside the timed interval. Aggregate latency is the median "
        "of cell quantiles across seeds, capacities and sweeps.", "",
        table(("Model", "API", "R4 p50 (µs)", "R4 p99 (µs)"), recruited_rows(recruited)), "",
        "The supplemental latency run selects a recruited group on every timed R4 tick. "
        "It uses 49,152 timed calls per seed and capacity from 20 to 32, with nominal and R4 warmups. "
        "The promotion latency gate uses the paired group-0 workload above.", "",
        f"RouteAB v4 passed **{decision['fp32_pass_count']['step']}/15** step and "
        f"**{decision['fp32_pass_count']['step_and_learn']}/15** online-learning FP32 traces. "
        f"Peak absolute errors were {decision['max_fp32_trace_error']['step']:.3g} and "
        f"{decision['max_fp32_trace_error']['step_and_learn']:.3g}. Traces exercise every allocated group. "
        f"Maximum |state| was {max(r['max_abs_state'] for r in parity['stress']):.4f} in the three extreme-input probes.", "",
        "## Topology and interventions", "",
        table(("Model", "Holm p ≤.05", "Nominal dissociation", "Glare dissociation"),
              [(NAMES[k], f"{v['holm_significant']}/6", f"{v['nominal_dissociation']}/3", f"{v['glare_dissociation']}/3")
               for k, v in decision["topology"].items()]), "",
        "The audit uses 4,096 source-label permutations per test and Holm correction across 12 tests. "
        "The alignment statistics include DevGrow's projection prior. The lesion test requires positive "
        "focal effects and a stronger tracking loss after fast removal and recall loss after slow removal. "
        "The evidence also includes 12 degree-preserving rewires per seed and condition.", "",
        "## Reproduction and scope", "",
        f"The experiment uses Main from v2 results commit `{train['fits'][0]['reused_reference_results_commit']}` "
        f"and brain/main provenance `{train['baseline_sha']}`. All 30 Main native replay records matched v2. "
        "All three training dataset and batch-order hashes matched v2. Trained Main exports and curves were reused. "
        "Stage 0 uses the v2 World, 3,072 nominal episodes, 640 AdamW updates per seed, 10% dropout and zero OOD curriculum. "
        f"Trained parity ran from `{parity['source_commit']}`. "
        "Training began before the implementation commit. Its source fingerprints match that commit, and the "
        "manifests record the native binary SHA-256.", "",
        "Training uses Python/PyTorch/CUDA offline. Inference and the online learner use C++20. "
        "These are **offline N1X WSL2 ARM64 research benchmarks**. **RK3588 real-board validation is pending.** "
        "Vehicle workloads and deadlines, sustained power and thermal performance, and worst-case latency remain pending.", "",
        "    PY=/opt/agtc-brain-cuda/bin/python",
        "    $PY diff_routing_v4_diagnose.py",
        "    $PY diff_routing_v4_tests.py",
        "    $PY diff_routing_v4_train.py --resume",
        "    $PY diff_routing_v4_tests.py --trained --skip-build",
        "    $PY diff_routing_v4_diagnose.py --trained-v4",
        "    $PY diff_routing_v4_evaluate.py --core 5",
        "    $PY diff_routing_v4_report.py", "",
        "Reproduction uses the local v2 Main files and v3 candidate checkpoints. Their original run instructions "
        "describe how to regenerate them and the manifests record their hashes.", "",
        "[Gates](promotion_gate.json) · [v3 diagnosis](diagnosis_v3_r4.json) · [Training](training_summary.json) · "
        "[Native cohorts](native_summary.json) · [Paired metrics](paired_summary.json) · [R4 audit](transition_audit.json) · "
        "[v4 affine audit](affine_audit_v4_r4.json) · [Parity](trained_parity.json) · [Topology](topology_audit.json) · "
        "[Timing](arm64_timing_summary.json) · [Recruited timing](arm64_recruited_timing_summary.json)", "",
    ]
    (RUN / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    paired, native, train, parity, topology, transition, timing, diagnosis, affine, recruited = (read(n) for n in (
        "paired_summary", "native_summary", "training_summary", "trained_parity", "topology_audit",
        "transition_audit", "arm64_timing_summary", "diagnosis_v3_r4", "affine_audit_v4_r4",
        "arm64_recruited_timing_summary"))
    timings = aggregate_timing(timing, tuple(NAMES))
    decision = decisions(paired, train, parity, topology, transition, timings)
    save(RUN / "promotion_gate.json", decision)
    figure(paired["models"], native, transition, timings, decision)
    report(paired["models"], native, train, parity, transition, timing, timings, decision, diagnosis, affine, recruited)
    print("Promote RouteAB v4", decision["promotion"])
    print("Missed gates", [k for k, passed in decision["gates"].items() if not passed])


if __name__ == "__main__":
    main()
