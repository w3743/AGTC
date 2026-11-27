"""Apply the paired v5 promotion gates and render compact research evidence."""
from collections import Counter

import numpy as np

from diff_routing_v2_report import CAPACITIES, OPS, aggregate_timing, mark, mean, plt, table
from diff_routing_v5_evaluate import R4_STREAMS
from diff_routing_v5_io import RUN, read, save
from diff_routing_v5_model import MGU, NAMES

RETURN = ("return_rmse", "fresh_return_rmse")
LIMITS = {"nominal_rmse": .02009, "ood_recall": .8822, "ood_rmse": .04872,
          "return_rmse": .07941, "fresh_return_rmse": .07423}
COLORS = ("#405474", "#087b72")


def peaks(row):
    return {key: group["max_abs_active_state"] for key, group in row["early_by_group"].items() if group}


def decisions(paired, train, parity, topology, transition, timings, *, names=NAMES):
    main, candidate = paired["models"]
    limits = {key: (max if key == "ood_recall" else min)(limit, mean(main, key))
              for key, limit in LIMITS.items()}
    fits = [f for f in train["fits"] if f["model"] == MGU]
    runtime = [r for s in candidate["seeds"] for r in s["runtime"]]
    training_le2 = min(f["training_native_le2_fraction"] for f in fits)
    native_le2 = min(r["native_le2_fraction"] for r in runtime)
    reach = min(r["reachable_initial_fast"] for r in runtime)
    spread = max(s for cohort in paired["mean_mac_spreads"].values() for s in cohort)
    cases = [c for c in parity["cases"] if c["model"] == MGU]
    assert {(c["seed"], c["capacity"]) for c in cases} == {(s, cap) for s in range(3) for cap in CAPACITIES}
    parity_counts = {op: sum(c[op]["max_error"] < 1.e-5 for c in cases) for op in OPS}
    errors = {op: max(c[op]["max_error"] for c in cases) for op in OPS}
    latency = {}
    for op in OPS:
        main_us = {p: timings[0, op][p] for p in ("p50", "p99")}
        v5_us = {p: timings[MGU, op][p] for p in main_us}
        latency[op] = {
            "main": main_us, "candidate": v5_us, "ratio": {p: v5_us[p] / main_us[p] for p in main_us},
            "paired_win_or_tie": all(v5_us[p] <= main_us[p] for p in main_us),
            "within_envelope": v5_us["p99"] <= 11.5 and all(v5_us[p] <= 1.05 * main_us[p] for p in main_us),
        }
    r4_peak = {r["stream"]: max(peaks(r).values()) for r in transition["rows"] if r["model"] == MGU}
    stress_peak = max(r["max_abs_state"] for r in parity["stress"])
    directions = Counter((r["model"], r["fault"]) for r in topology["lesions"]
                         if r["directional_double_dissociation"])
    holm = Counter(r["model"] for r in topology["tests"] if r["holm_p"] <= .05)
    entmax = parity["entmax"]
    replay = transition["v2_main_native_exact"]
    gates = {
        "Exact v2 paired data and MAC spread ≤5%": len(replay) == 30 and all(r["exact"] for r in replay)
        and spread <= .05,
        "Exact Entmax, ≥98% native ≤2 and reach 15/15": entmax["gradcheck"]
        and entmax["support_boundary_gradcheck"] and MGU in entmax["delayed_route_gradcheck"]
        and not entmax["uses_ste"] and min(training_le2, native_le2) >= .98 and reach == 15
        and all(r["activity"]["max"] <= 3 for r in runtime),
        "Nominal recall and RMSE": all(s["nominal_recall"] == 1. for s in candidate["seeds"])
        and mean(candidate, "nominal_rmse") <= limits["nominal_rmse"],
        "Strict no-curriculum OOD recall and RMSE": train["curriculum"] is False
        and mean(candidate, "ood_recall") >= limits["ood_recall"]
        and mean(candidate, "ood_rmse") <= limits["ood_rmse"],
        "Both suites grew to 32 and froze 5/5 covered groups": all(
            s["intact_frozen_groups"] == s["fresh_intact_frozen_groups"] == 5
            and s["resident_trajectory"] == s["fresh_resident_trajectory"] == list(CAPACITIES)
            for s in candidate["seeds"]),
        "Early-return RMSE in both suites": all(mean(candidate, k) <= limits[k] for k in RETURN),
        "Absolute state ≤1 under stress and on R4 early returns": set(R4_STREAMS) <= r4_peak.keys()
        and max(stress_peak, *r4_peak.values(), *(c[op]["max_abs_state"] for op in OPS for c in cases)) <= 1.,
        "ARM64 paired p50 and p99 on both APIs": all(
            r["paired_win_or_tie"] and r["within_envelope"] for r in latency.values()),
        "FP32 parity <1e-5 on all 15 cases per API": parity["pass_gate"]
        and set(parity_counts.values()) == {15} and max(c["torch_max_error"] for c in cases) < 1.e-5,
        "4,096-draw Holm audit and both 3/3 dissociations": topology["draws_per_test"] == 4096
        and len(topology["tests"]) == 12 and all(directions[MGU, fault] == 3 for fault in (0, 1)),
    }
    return {
        "model": names[MGU], "promotion": all(gates.values()), "gates": gates, "paired_quality_limits": limits,
        "latency_us": latency, "maximum_paired_mac_spread": spread, "min_training_native_le2": training_le2,
        "min_runtime_native_le2": native_le2, "min_runtime_initial_fast_reach": reach,
        "r4_peak_abs_state": r4_peak, "stress_peak_abs_state": stress_peak,
        "fp32_pass_count": parity_counts, "max_fp32_trace_error": errors,
        "topology": {k: {"holm_significant": holm[k], "nominal_dissociation": directions[k, 0],
                         "glare_dissociation": directions[k, 1]} for k in names},
    }


def figure(models, rows, timings, decision, *, run=RUN, version="v5", subtitle="Convex bounded Entmax MGU",
           gate_labels=None):
    fig = plt.figure(figsize=(13.8, 9.0 if gate_labels else 7.7), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=(1, 1, .31)) if gate_labels else fig.add_gridspec(2, 3)
    axes = [fig.add_subplot(grid[i, j]) for i in range(2) for j in range(3)]
    gate_count = sum(decision["gates"].values())
    fig.suptitle(f"diff_routing_{version}  |  {subtitle}  |  {gate_count}/10 gates",
                 fontsize=18, weight="bold", x=.02, ha="left")
    nominal, ood, returns, r4, step, learn = axes
    labels = ("Main Top-K STE", f"RouteAB {version}")
    for i, model in enumerate(models):
        kind, color = model["model"], COLORS[i]
        shift = (i - .5) * .31
        nominal.bar(i, mean(model, "nominal_rmse"), width=.56, color=color, label=labels[i])
        nominal.scatter([i] * 3, [s["nominal_rmse"] for s in model["seeds"]], color="#191f26", s=12, zorder=3)
        ood.scatter([mean(model, "ood_rmse")], [100 * mean(model, "ood_recall")],
                    color=color, s=48, zorder=3)
        ood.scatter([s["ood_rmse"] for s in model["seeds"]], [100 * s["ood_recall"] for s in model["seeds"]],
                    color=color, marker="x", alpha=.65)
        returns.bar(np.arange(2) + shift, [mean(model, k) for k in RETURN], width=.29, color=color)
        for j, stream in enumerate(R4_STREAMS):
            row = rows[stream, kind]
            wrong = row["early_by_group"]["wrong"]
            correct = row["early_by_group"]["correct"]
            if wrong:
                r4.bar(j + shift, wrong["metric"]["rmse"], width=.29, color=color, alpha=.48)
            if correct:
                r4.scatter(j + shift, correct["metric"]["rmse"], color=color, s=22, zorder=3)
        for op, ax in zip(OPS, (step, learn)):
            cells = timings[kind, op]["capacity"]
            for quantile, style in (("p50", "--"), ("p99", "-")):
                ax.plot(CAPACITIES, [c[quantile] for c in cells], color=color, ls=style, marker="o", ms=3)
    limits = decision["paired_quality_limits"]
    nominal.axhline(limits["nominal_rmse"], color="#7c8997", ls=":", lw=1)
    nominal.set(title="Nominal tracking after feedback", ylabel="RMSE", xticks=[0, 1], xticklabels=labels)
    ood.axvline(limits["ood_rmse"], color="#7c8997", ls=":", lw=1)
    ood.axhline(100 * limits["ood_recall"], color="#7c8997", ls=":", lw=1)
    ood.set(title="Strict OOD across three faults", xlabel="Tracking RMSE", ylabel="Recall (%)")
    returns.set(title="First 20% of each return", xticks=[0, 1], xticklabels=["Streams 0–2", "Streams 10–12"],
                ylabel="RMSE")
    r4.set(title="R4 wrong-group bars and correct-group dots", ylabel="RMSE",
           xticks=range(3), xticklabels=[f"Stream {s}" for s in R4_STREAMS])
    for op, ax in zip(OPS, (step, learn)):
        ax.axhline(11.5, color="#7c8997", ls=":", lw=1)
        ax.set(title=f"{op} · p99 and dashed p50", xlabel="Resident columns", ylabel="µs", xticks=CAPACITIES)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e2e7eb", lw=.7)
        ax.set_axisbelow(True)
        ax.title.set_fontsize(11)
        ax.title.set_fontweight("bold")
    if gate_labels:
        gates = fig.add_subplot(grid[2, :])
        gates.set_axis_off()
        for i, (label, passed) in enumerate(zip(gate_labels, decision["gates"].values(), strict=True)):
            x, y = (i % 5 + .5) / 5, .76 - .50 * (i // 5)
            color = "#087b72" if passed else "#a23832"
            gates.text(x, y, f"{mark(passed)} · {label}", transform=gates.transAxes,
                       ha="center", va="center", color=color, fontsize=10, weight="bold")
    fig.savefig(run / f"diff_routing_{version}_results.png", dpi=155, facecolor="white")
    plt.close(fig)


def r4_rows(rows, *, names=NAMES):
    for stream in R4_STREAMS:
        for kind, name in names.items():
            row = rows[stream, kind]
            wrong = row["early_by_group"]["wrong"]
            correct = row["early_by_group"]["correct"]
            early = row["early"]
            wrong_sse = wrong["metric"]["ticks"] * wrong["metric"]["rmse"]**2 if wrong else 0.
            yield (stream, name, row["early_misroutes"], f"{early['rmse']:.5f}",
                   *(f"{g['metric']['rmse']:.5f}" if g else "—" for g in (wrong, correct)),
                   f"{wrong_sse / (early['ticks'] * early['rmse']**2):.1%}",
                   *(f"{g['max_abs_active_state']:.8f}" if g else "—" for g in (wrong, correct)))


def report(models, train, parity, rows, timing, timings, decision):
    verdict = ("Promote RouteAB v5 for offline brain/main research." if decision["promotion"]
               else "Keep the current brain/main architecture.")
    wrong_ticks_match = all(rows[s, 0]["early_misroutes"] == rows[s, MGU]["early_misroutes"] for s in R4_STREAMS)
    route_note = ("Both models selected the wrong group on the same number of ticks in each of these streams. "
                  if wrong_ticks_match else "")
    lines = [
        "# diff_routing_v5 | Prototype-centered Entmax MGU", "", f"**{verdict}**", "",
        "![Paired quality, transitions and ARM64 latency](diff_routing_v5_results.png)", "",
        table(("Model", "Nominal recall / RMSE", "Strict OOD recall / RMSE", "Original return", "Independent return"),
              [(m["name"], f"{mean(m, 'nominal_recall'):.2%} / {mean(m, 'nominal_rmse'):.5f}",
                f"{mean(m, 'ood_recall'):.2%} / {mean(m, 'ood_rmse'):.5f}",
                *(f"{mean(m, k):.5f}" for k in RETURN)) for m in models]), "",
        table(("Promotion gate", "Result"), [(k, mark(v)) for k, v in decision["gates"].items()]), "",
        "Quality means weight seeds and applicable faults or regimes equally. Gates use the tighter of the "
        "specified threshold and the exact paired Main result. The paired latency gate requires a win or tie "
        "at both aggregate quantiles on both APIs, a ratio ≤1.05× Main and aggregate p99 ≤11.5 µs.", "",
        "## Recurrence and routing", "",
        "Recruited fast columns subtract the current prototype minus group 0’s prototype over the first "
        "18 PredCode channels. Group 0 and the slow column use the full PredCode input. The route combines "
        "the full weighted fast features with the slow state and the online head retains its Diag-RLS intercept.", "",
        "For each active column, the sparse edges act on the previous state. Softsign bounds the sum of "
        "input projection, sparse recurrence and bias before the update. The gain is the product of a "
        "learned per-coordinate rate, the Entmax exposure and the input-dependent sigmoid gate. The slow "
        "column uses exposure 1. With zero initial state, candidate in [−1, 1] and gain in [0, 1], "
        "`h + gain * (candidate - h)` is a convex combination and preserves [−1, 1]. The FP32 "
        "implementation clamps roundoff at the endpoints. Softsign uses a division and avoids an extra "
        "transcendental in each state coordinate.", "",
        f"Maximum paired MAC spread was **{decision['maximum_paired_mac_spread']:.2%}**. The weakest "
        f"training and runtime native ≤2 fractions were **{decision['min_training_native_le2']:.3%}** and "
        f"**{decision['min_runtime_native_le2']:.3%}**. The weakest cohort reached "
        f"**{decision['min_runtime_initial_fast_reach']}/15** initial fast columns. The exact full-dimensional "
        "Entmax passed the projection, support-boundary and delayed-output gradchecks, with zero STE. "
        "Native inference retains the two largest probabilities when support exceeds two.", "",
        "## Paired quality by seed", "",
        table(("Model", "Seed", "Nominal RMSE", "OOD recall", "OOD RMSE", "Original return", "Independent return",
               "Frozen groups"), [
            (m["name"], s["seed"], f"{s['nominal_rmse']:.6f}", f"{s['ood_recall']:.2%}", f"{s['ood_rmse']:.6f}",
             *(f"{s[k]:.6f}" for k in RETURN), f"{s['intact_frozen_groups']} / {s['fresh_intact_frozen_groups']}")
            for m in models for s in m["seeds"]]), "",
        "## Regime 4 early returns", "",
        table(("Stream", "Model", "Wrong ticks", "Early RMSE", "Wrong-group RMSE", "Correct-group RMSE",
               "Wrong-group share of squared error", "Wrong-group state peak", "Correct-group state peak"),
              r4_rows(rows)), "",
        route_note + "The v4 peak of 4.7711 came from its extreme-input probe. Its wrong-group R4 peaks on streams "
        "1, 11 and 2 were 1.8802, 1.3646 and 1.3660. [v4 transition audit](../diff_routing_v4/transition_audit.json)", "",
        f"Peak absolute state in the three extreme-input probes was **{decision['stress_peak_abs_state']:.8f}**. "
        "The probes include ±100 sensor draws in every group and ±1,000,000 control-channel inputs. "
        "State peaks measure the maximum absolute coordinate across the active columns.", "",
        "## ARM64 C++20 timing and parity", "",
        table(("Model", "API", *CAPACITIES, "Across capacities"), [
            (name, op, *(f"{c['p50']:.2f} / {c['p99']:.2f}" for c in timings[kind, op]["capacity"]),
             f"{timings[kind, op]['p50']:.2f} / {timings[kind, op]['p99']:.2f}")
            for kind, name in NAMES.items() for op in OPS]), "",
        f"Values are p50 / p99 in µs. CPU {timing['pin']} used GCC {parity['compiler']} and "
        f"`{' '.join(parity['flags'])}`. Two shuffled sweeps each time 49,152 calls per seed, capacity and "
        "API after three 4,096-call warmups. The workload exercises group 0 with each resident capacity. "
        "World generation and audit bookkeeping run outside the timed interval. Across-capacity values are "
        "medians of the cell quantiles across seeds, capacities and sweeps.", "",
        f"FP32 parity passed **{decision['fp32_pass_count']['step']}/15** step and "
        f"**{decision['fp32_pass_count']['step_and_learn']}/15** online-learning traces. Peak absolute errors "
        f"were {decision['max_fp32_trace_error']['step']:.3g} and "
        f"{decision['max_fp32_trace_error']['step_and_learn']:.3g}. The traces exercise every allocated group.", "",
        "## Topology and interventions", "",
        table(("Model", "Holm p ≤.05", "Nominal dissociation", "Glare dissociation"),
              [(NAMES[k], f"{v['holm_significant']}/6", f"{v['nominal_dissociation']}/3",
                f"{v['glare_dissociation']}/3") for k, v in decision["topology"].items()]), "",
        "The audit uses 4,096 source-label permutations per test and Holm correction across 12 tests. "
        "The alignment statistics include the DevGrow projection prior. The lesion test requires positive "
        "focal effects and stronger tracking loss after fast removal and recall loss after slow removal. "
        "The audit records 12 degree-preserving rewires per seed and condition.", "",
        "## Reproduction and scope", "",
        f"Main exports and curves come from v2 results commit `{train['fits'][0]['reused_reference_results_commit']}` "
        f"and brain/main provenance `{train['baseline_sha']}`. All 30 Main native replay records and all "
        "three Stage-0 dataset and batch-order hashes matched v2. Stage 0 uses 3,072 nominal episodes, "
        f"640 AdamW steps per seed, 10% dropout and zero OOD curriculum. Training source was `{train['source_commit']}`. "
        f"Trained parity ran at `{parity['source_commit']}`. "
        "The training, parity and latency manifests record source and native binary digests.", "",
        "Training uses Python/PyTorch/CUDA offline. Inference and online learning use C++20. "
        "These are **offline local N1X WSL2 ARM64 research benchmarks**. **RK3588 real-board validation is pending.** "
        "Vehicle workloads, control deadlines, sustained power and thermal behavior, and worst-case latency "
        "remain pending.", "",
        "Run from the N1X research directory on the experiment branch with the local v2 Main files available. "
        "The original measurement used local isolated Git metadata at `runs/diff_routing_v5/raw/n1x-git/.git`. "
        "This report and the compact evidence are tracked on `brain/exp-diff-routing` in the normal N1X worktree.", "",
        "    PY=/opt/agtc-brain-cuda/bin/python",
        "    $PY diff_routing_v5_tests.py",
        "    $PY diff_routing_v5_train.py --resume",
        "    $PY diff_routing_v5_tests.py --trained --skip-build",
        "    $PY diff_routing_v5_evaluate.py --core 5",
        "    $PY diff_routing_v5_report.py", "",
        "[Gates](promotion_gate.json) · [Pretraining](pretraining_gate.json) · [Training](training_summary.json) · "
        "[Paired metrics](paired_summary.json) · "
        "[Native cohorts](native_summary.json) · [R4 audit](transition_audit.json) · [Parity](trained_parity.json) · "
        "[Topology](topology_audit.json) · [Latency](arm64_timing_summary.json)", "",
    ]
    (RUN / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    paired, train, parity, topology, transition, timing = (read(name) for name in (
        "paired_summary", "training_summary", "trained_parity", "topology_audit",
        "transition_audit", "arm64_timing_summary"))
    timings = aggregate_timing(timing, tuple(NAMES))
    decision = decisions(paired, train, parity, topology, transition, timings)
    rows = {(r["stream"], r["model"]): r for r in transition["rows"]}
    save(RUN / "promotion_gate.json", decision)
    figure(paired["models"], rows, timings, decision)
    report(paired["models"], train, parity, rows, timing, timings, decision)
    print("Promote RouteAB v5", decision["promotion"])
    print("Missed gates", [k for k, passed in decision["gates"].items() if not passed])


if __name__ == "__main__":
    main()
