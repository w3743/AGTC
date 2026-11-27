"""Build the paired promotion record and the reproducible research figure."""
from collections import defaultdict
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diff_routing_v2_io import RAW, RUN, save
from diff_routing_v2_model import NAMES

CAPACITIES = (16, 20, 24, 28, 32)
OPS = ("step", "step_and_learn")
LABELS = ("Main", "Route A", "Route AB-Lite")
COLORS = ("#34465e", "#06766c", "#ae572d")


def read(name):
    return json.loads((RUN / f"{name}.json").read_text())


def mean(model, key):
    return model["aggregate"][key]["mean"]


def aggregate_timing(timing, kinds=(0, 1, 2)):
    cells = defaultdict(list)
    for run in timing["results"]:
        for cell in run["cells"]:
            cells[run["model"], cell["operation"], cell["capacity"]].append(cell)
    assert len(cells) == len(kinds) * len(OPS) * len(CAPACITIES)
    assert all(len(v) == 6 for v in cells.values())
    summary = {}
    for kind in kinds:
        for op in OPS:
            rows = [r for capacity in CAPACITIES for r in cells[kind, op, capacity]]
            summary[kind, op] = {
                **{f"p{p}": float(np.median([c[f"p{p}_ns"] for c in rows]) / 1000) for p in (50, 95, 99)},
                "capacity": [{
                    **{f"p{p}": float(np.median([c[f"p{p}_ns"] for c in cells[kind, op, cap]]) / 1000)
                       for p in (50, 95, 99)},
                    "max_us": max(c["max_ns"] for c in cells[kind, op, cap]) / 1000,
                    "bytes": cells[kind, op, cap][0]["bytes"],
                } for cap in CAPACITIES],
            }
    return summary


def promotion(paired, train, parity, timings):
    models = paired["models"]
    baseline = models[0]
    spreads = [s for cells in paired["mean_mac_spreads"].values() for s in cells]
    macs = [r["mean_forward_macs"] for m in models for s in m["seeds"] for r in s["runtime"]]
    budget = {"min_mean_forward_macs": min(macs), "max_mean_forward_macs": max(macs),
              "max_mean_mac_spread": max(spreads), "pass": max(spreads) <= .05
              and min(macs) >= 9750 and max(macs) <= 10450}
    assert len(parity["cases"]) == 45
    assert {(r["seed"], r["model"], r["capacity"]) for r in parity["cases"]} == {
        (s, k, c) for s in range(3) for k in range(3) for c in CAPACITIES}
    checks_by_model = []
    for kind, model in enumerate(models):
        fits = [f for f in train["fits"] if f["model"] == kind]
        runtime = [c for s in model["seeds"] for c in s["runtime"]]
        native = min(c["native_le2_fraction"] for c in runtime)
        training = min(f["training_native_le2_fraction"] for f in fits)
        reach = min(c["reachable_initial_fast"] for c in runtime)
        cases = [c for c in parity["cases"] if c["model"] == kind]
        max_error = max([c["torch_max_error"] for c in cases] + [
            e for c in cases for op in OPS for name, e in c[op].items() if name != "inactive_state_checks"])
        latency = {op: {key: timings[kind, op][key] for key in ("p50", "p95", "p99")}
                   for op in OPS}
        speed = all(latency[op]["p50"] <= min(4.5, 1.1 * timings[0, op]["p50"])
                    and latency[op]["p99"] <= min(11.5, 1.1 * timings[0, op]["p99"]) for op in OPS)
        gates = {
            "matched_macs": budget["pass"],
            "exact_entmax_95pct_and_reach_8": kind == 0 or (parity["entmax"]["gradcheck"]
                and min(native, training) >= .95 and reach >= 8),
            "active_fast_cap": all(c["activity"]["mean"] <= 3 and c["activity"]["p99"] <= 3
                                   and c["activity"]["max"] <= 3 for c in runtime),
            "native_98pct_design_target": min(native, training) >= .98,
            "nominal": all(s["nominal_recall"] == 1. for s in model["seeds"])
                and mean(model, "nominal_rmse") <= mean(baseline, "nominal_rmse"),
            "strict_ood": mean(model, "ood_recall") >= mean(baseline, "ood_recall") - .005
                and mean(model, "ood_rmse") <= mean(baseline, "ood_rmse") + .0025,
            "covered_bit_exact": all(s["intact_frozen_groups"] == s["fresh_intact_frozen_groups"] == 5
                                     for s in model["seeds"]),
            "early_return": all(mean(model, prefix + "return_recall") >= mean(baseline, prefix + "return_recall")
                                and mean(model, prefix + "return_rmse") <= mean(baseline, prefix + "return_rmse")
                                for prefix in ("", "fresh_")),
            "arm64_speed": speed,
            "fp32_parity": max_error < 1.e-5,
        }
        checks_by_model.append({
            "name": model["name"], "model": kind, "gates": gates,
            "recommend_promotion": bool(kind and all(gates.values())),
            "min_runtime_native_le2": native, "min_training_native_le2": training,
            "min_runtime_reach": reach, "latency_us": latency,
            "parity_cases": len(cases), "max_fp32_error": max_error,
        })
    return {"budget": budget, "models": checks_by_model}


def figure(models, timings):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), layout="constrained")
    fig.suptitle("diff_routing_v2  |  Full-15D routing across three paired seeds",
                 fontsize=18, weight="bold", x=.02, ha="left")
    training, quality, lifetime, reach, step, learn = axes.flat
    usage = np.arange(6)
    for k, model in enumerate(models):
        color = COLORS[k]
        curves = [np.load(RAW / f"curve_s{s}_m{k}.npy")[:, 2] for s in range(3)]
        rolling = np.array([np.sqrt(np.convolve(c, np.ones(32) / 32, "valid")) for c in curves])
        avg, sd = rolling.mean(0), rolling.std(0, ddof=1)
        ticks = np.arange(32, 32 + len(avg))
        training.plot(ticks, avg, color=color, lw=2, label=LABELS[k])
        training.fill_between(ticks, np.maximum(avg - sd, 1e-4), avg + sd, color=color, alpha=.16)
        quality.errorbar(mean(model, "ood_rmse"), 100 * mean(model, "ood_recall"),
                         xerr=model["aggregate"]["ood_rmse"]["sample_sd"],
                         yerr=100 * model["aggregate"]["ood_recall"]["sample_sd"],
                         fmt="o", ms=7, color=color, capsize=3, label=LABELS[k])
        lifetime.bar(np.arange(2) + (k - 1) * .23,
                     [mean(model, "return_rmse"), mean(model, "fresh_return_rmse")], width=.22,
                     yerr=[model["aggregate"][m]["sample_sd"] for m in ("return_rmse", "fresh_return_rmse")],
                     color=color, alpha=.90, capsize=3)
        reach.bar(usage + (k - 1) * .23, [min(s["runtime"][i]["reachable_initial_fast"] for s in model["seeds"])
                                        for i in usage], width=.22, color=color, alpha=.90)
        for op, ax in zip(OPS, (step, learn)):
            cells = timings[k, op]["capacity"]
            ax.plot(CAPACITIES, [c["p99"] for c in cells], color=color, lw=1.8, marker="o", ms=4)
            ax.plot(CAPACITIES, [c["p50"] for c in cells], color=color, lw=1.35, marker=".", ls="--")
    training.set(title="Stage-0 tracking", xlabel="Optimizer step", ylabel="32-step RMSE")
    training.set_yscale("log")
    training.legend(loc="upper right", frameon=False, fontsize=9)
    quality.set(title="Strict OOD   ·   three-fault mean", xlabel="Tracking RMSE", ylabel="Recall (%)")
    quality.axvline(mean(models[0], "ood_rmse") + .0025, color="#8490a0", ls=":", lw=1)
    quality.axhline(100 * (mean(models[0], "ood_recall") - .005), color="#8490a0", ls=":", lw=1)
    lifetime.set(title="First 20% of each return", xticks=[0, 1], xticklabels=["Streams 0–2", "Streams 10–12"],
                 ylabel="Tracking RMSE")
    reach.set(title="Initial-bank reachability   ·   minimum seed", xticks=usage,
              xticklabels=["Nominal", "Glare", "Mud", "Freeze", "Tour", "Fresh"],
              ylabel="Visited fast columns", ylim=(0, 16), yticks=[0, 4, 8, 12, 15])
    reach.axhline(8, color="#8490a0", ls=":", lw=1)
    for name, ax in zip(("Inference", "Inference + learner"), (step, learn)):
        ax.set(title=f"ARM64 {name}   ·   p99 / dashed p50", xlabel="Resident columns",
               ylabel="Latency (µs)", xticks=CAPACITIES)
        ax.axhline(11.5, color="#8490a0", ls=":", lw=1)
        ax.axhline(4.5, color="#8490a0", ls=":", lw=1)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dfe5ed", lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)
        ax.title.set_fontsize(11)
        ax.title.set_fontweight("bold")
    fig.savefig(RUN / "diff_routing_v2_results.png", dpi=155, facecolor="white")
    plt.close(fig)


def table(headers, rows):
    return "\n".join(["| " + " | ".join(map(str, headers)) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def mark(value):
    return "Pass" if value else "Miss"


def scores(model, prefix):
    return f"{100 * mean(model, prefix + '_recall'):.2f}% / {mean(model, prefix + '_rmse'):.5f}"


def report(paired, train, parity, native, topology, timing, timings, decision):
    models = paired["models"]
    decisions = decision["models"]
    promoted = [d["name"] for d in decisions if d["recommend_promotion"]]
    verdict = ("Recommend promotion to `brain/main` for " + ", ".join(f"`{n}`" for n in promoted) + "."
               if promoted else "Retain EdgeSelfGen-Scale on `brain/main`. Both candidates missed promotion gates.")
    rows = [[m["name"], scores(m, "nominal"), scores(m, "ood"), scores(m, "return"),
             scores(m, "fresh_return"), f"{mean(m, 'impulse_rmse'):.5f}"] for m in models]
    gates = list(decisions[1]["gates"])
    gate_names = ("Measured MAC match", "Exact projection, ≥95% native ≤2, reach ≥8/15",
                  "Runtime mean, p99 and max ≤2 fast", "≥98% native ≤2 design target",
                  "Nominal recall and RMSE", "Strict OOD recall and RMSE",
                  "5/5 covered groups bit-exact in both tours", "Early return in both tours",
                  "ARM64 p50/p99 and paired 10% margin", "FP32 parity <1e−5")
    gate_rows = [[name, *[mark(d["gates"][key]) for d in decisions[1:]]]
                 for name, key in zip(gate_names, gates)]
    def delta(model, metric):
        return mean(model, metric) - mean(models[0], metric)

    deltas = [[model["name"], f"{delta(model, 'nominal_rmse'):+.8f}",
               f"{100 * delta(model, 'ood_recall'):+.2f} pp", f"{delta(model, 'ood_rmse'):+.5f}",
               f"{delta(model, 'return_rmse'):+.5f}", f"{delta(model, 'fresh_return_rmse'):+.5f}"]
              for model in models[1:]]
    lines = [
        "# diff_routing_v2 | Exact full-15D Entmax and bounded gated linear columns", "",
        f"**{verdict}**", "",
        "![Paired learning, strict OOD, return tracking, reachability and ARM64 latency](diff_routing_v2_results.png)", "",
        table(("Model", "Nominal recall / RMSE", "Strict OOD recall / RMSE", "Early return recall / RMSE",
               "Independent early return recall / RMSE", "Impulse-tick RMSE"), rows), "",
        "Quality values are means over seeds 0, 1 and 2. Each OOD fault and each lifetime regime receives equal "
        "weight in its respective aggregate. The paired tests compare these means, with 100% nominal recall required "
        "on every seed. Both lifetime stream sets must clear the retention and early-return gates. Impulse RMSE "
        "uses ticks with at least one newly injected impulse.", "",
        table(("Promotion gate", "Route A", "Route AB-Lite"), gate_rows), "",
        table(("Paired change vs Main", "Nominal ΔRMSE", "OOD Δrecall", "OOD ΔRMSE",
               "Lifetime return ΔRMSE", "Independent return ΔRMSE"), deltas), "",
        "## Router, column recurrence and active work", "",
        "The candidates score all 15 initial fast columns using independent trainable affine rows over the same four "
        "causal sensor-context inputs as the reference. The initial rows come from eight four-dimensional nominal "
        "training centroids, with seven nearby pairs and one lower-prior singleton. The initial prior gives both "
        "members of a pair room inside exact Entmax support. Each row can train independently. The temperature uses "
        "a nominal-only third-entry margin quantile, ramps from 85% to its final value over the first 128 updates, "
        "and then stays fixed. The objective adds a softplus-squared entropy penalty to the shared MI and EMA terms.",
        "",
        "Training differentiates through the full sorted Entmax-1.5 projection. C++ sorts all available affinities, "
        "solves the closed-form threshold, and records native support before applying the budget. For support above "
        "two, the runtime retains the two largest probabilities and renormalizes them. Exact score ties favor lower "
        "column IDs. Clipping is evaluated separately from the continuously differentiable training map. "
        "[Entmax-1.5 paper](https://aclanthology.org/P19-1146/)", "",
        "The trained affine matrices have centered rank four and 15 distinct affine rows on every candidate/seed. "
        "Entmax affine scores and thresholds use FP64 intermediates to resolve near ties at the calibrated "
        "temperature. Routing weights, column states, learner arithmetic and outputs use FP32. Timings include "
        "the FP64 router.", "",
        "Fast-state exposure is `1 - (1 - p)^4` and vanishes at zero probability. Recruited banks clone three fast "
        "templates and one slow column. Entmax recruits center the inherited pair's affine difference on the "
        "local prototype and use the third template for large local excursions. The seed-0 pilot exposed excessive "
        "one-fast-column activity in recruited banks. The final experiment uses the revised affine initialization "
        "and faster nonzero exposure for both candidates. The pilot inspected seed-0 quality and stream 10. "
        "The evaluation cohorts for seeds 1 and 2 and streams 11 and 12 were first inspected after the revision.", "",
        "AB-Lite uses a sigmoid per active column from PredCode's denoised input alone. Per-channel rates and "
        "exposure multiply the sigmoid. Each state update blends the previous state with an affine input plus "
        "the sparse **previous-state** drive. The learned slow gate uses the causal write flag to initialize a sharper "
        "write and slower hold. The training projection bounds the absolute recurrent row sum by 0.8. For a bounded "
        "input drive of magnitude at most B, this makes the state box of radius B/(1 − 0.8) invariant for gains in "
        "[0, 1].", "",
    ]
    budget = decision["budget"]
    work = [[m["name"], *[f"{np.mean([s['runtime'][i]['mean_forward_macs'] for s in m['seeds']]):,.0f}"
                          for i in range(6)]] for m in models]
    work.append(["Largest paired spread", *[f"{100 * max(v):.2f}%" for v in paired["mean_mac_spreads"].values()]])
    gate_budget = parity["gate_budget"]
    lines += [
        table(("Forward MACs", "Nominal", "Glare", "Mud", "Freeze", "Lifetime", "Independent"), work), "",
        f"Across paired seed/workload cells, observed mean forward work spans {budget['min_mean_forward_macs']:,.0f} "
        f"to {budget['max_mean_forward_macs']:,.0f} MACs and the maximum spread is "
        f"{100 * budget['max_mean_mac_spread']:.2f}%. Counts include executed projections, recurrent edges, "
        "state and fully initialized learner readout arithmetic, and router arithmetic. Sort comparisons, divisions, square roots "
        "and nonlinearities are reflected in timing. Zero-weight fast lanes skip column computation.", "",
        "The AB-Lite recurrent row-sum maxima by seed were "
        + "/".join(f"{g['recurrent_max_abs_row_sum']:.3f}" for g in gate_budget)
        + ". In a separate paired ±7 sensor-impulse probe, the p99 absolute sigmoid-gate shifts were "
        + "/".join(f"{g['gate_abs_change_p99']:.4f}" for g in gate_budget)
        + " and the largest shift was "
        + f"{max(g['gate_abs_change_max'] for g in gate_budget):.4f}.", "",
    ]
    route_rows = []
    for model in models:
        d = decisions[model["model"]]
        for i, name in enumerate(paired["runtime_cohort_order"]):
            group = [s["runtime"][i] for s in model["seeds"]]
            fast_mean = np.mean([c["activity"]["mean"] - 1 for c in group])
            reached = "/".join(str(c["reachable_initial_fast"]) for c in group)
            route_rows.append([model["name"], name, f"{reached} of 15", f"{fast_mean:.4f}",
                               max(c["activity"]["p99"] - 1 for c in group),
                               f"{100 * min(c['native_le2_fraction'] for c in group):.3f}%",
                               sum(c["clipped_ticks"] for c in group)])
    lines += [
        table(("Model", "Cohort", "Initial fast columns by seed", "Mean active fast", "Max seed p99",
               "Minimum native ≤2", "Clipped ticks"), route_rows), "",
        "Minimum training native ≤2 by arm was "
        + ", ".join(f"{LABELS[d['model']]} {100 * d['min_training_native_le2']:.3f}%" for d in decisions)
        + ". The JSONs retain per-column visit counts and exact native support histograms.", "",
        "## Quality by seed and consolidation", "",
    ]
    detail = []
    for model in models:
        for s in model["seeds"]:
            def pair(prefix):
                return f"{100*s[prefix + 'recall']:.2f}% / {s[prefix + 'rmse']:.5f}"
            nonvisual = " / ".join(f"{100 * x:.1f}%" for x in s["nonvisual_recall"])
            detail.append([model["name"], s["seed"], pair("nominal_"), pair("ood_"), nonvisual,
                           pair("return_"), pair("fresh_return_"),
                           f"{s['intact_frozen_groups']} / {s['fresh_intact_frozen_groups']}"])
    lines += [
        table(("Model", "Seed", "Nominal", "OOD", "Nonvisual glare/mud/freeze", "Return", "Independent return",
               "Bit-exact groups"), detail), "",
        "Each fit uses 3,072 nominal episodes, 640 AdamW steps, identical batches within each seed, and 10% "
        "training dropout. The dataset and batch-order hashes match v1 for all three seeds. Native evaluation "
        "calibrates with 4,100 nominal feedback ticks and uses frozen holdouts "
        "with 35% dropout and 5% ±7 impulses on nonheld sensors, plus 120-tick sensor holds. Nonvisual freeze "
        "recall requires the write and query to occur within the same frozen window.", "",
        "The five-regime tour expands to 32 columns via 16→20→24→28→32 on each completed trajectory. A group may "
        "freeze after 4,100 updates and class coverage, with a 5,900-update cap. Bit checks cover the frozen "
        "prototype, router, column parameters and learner. Recurrent state continues evolving on inference. "
        "The independent suite pairs training seeds 0–2 with streams 10–12.", "",
    ]
    tours = {(r["model"], r["seed"], visit["regime"]): visit
             for cohort in ("lifetime", "fresh_lifetime") for r in native[cohort] for visit in r["tour"]}
    diagnostic = [
        [seed, f"R{regime}", *[f"{tours[k, seed, regime]['early']['rmse']:.4f}" for k in range(3)],
         "/".join(str(tours[k, seed, regime]["early_misroutes"]) for k in range(3))]
        for _, seed, regime in sorted(
            ((tours[2, s, r]["early"]["rmse"] - tours[0, s, r]["early"]["rmse"], s, r)
             for s in (0, 1, 2, 10, 11, 12) for r in range(5)), reverse=True)[:3]
    ]
    lines += [
        "The largest AB-Lite early-return RMSE gaps concentrate in a few stream/regime pairs. "
        "The wrong-group tick counts are shown in Main / A / AB-Lite order.", "",
        table(("Stream", "Regime", "Main RMSE", "A RMSE", "AB-Lite RMSE", "Wrong-group ticks"), diagnostic), "",
    ]
    fit_rows = []
    for k, label in enumerate(NAMES):
        fits = [f for f in train["fits"] if f["model"] == k]
        smooth = [f["smoothness"] for f in fits]
        fit_rows.append([label, "/".join(str(s["converge_joint_step"]) for s in smooth),
                         f"{np.mean([s['loss_last_half_adjacent_step_rms'] for s in smooth]):.6f}",
                         f"{np.mean([s['last64_rmse'] for s in smooth]):.5f}"])
    lines += [table(("Model", "Joint convergence step by seed", "Late task-loss roughness", "Last 64 RMSE"), fit_rows), "",
              "Joint convergence uses trailing 64-step means of ≥95% recall and ≤0.04 tracking RMSE.", "",
              "## ARM64 latency and FP32 parity", ""]
    latency = []
    for k, label in enumerate(NAMES):
        for op in OPS:
            data = timings[k, op]
            latency.append([label, op, *[f"{c['p50']:.2f} / {c['p99']:.2f}" for c in data["capacity"]],
                            f"{data['p50']:.2f} / {data['p99']:.2f}"])
    largest = max(d["max_fp32_error"] for d in decisions)
    inactive = sum(c[op]["inactive_state_checks"] for c in parity["cases"] for op in OPS)
    lines += [
        table(("Model", "API", *CAPACITIES, "Across sizes"), latency), "",
        f"Cells show median p50 / p99 in µs. Testing pinned WSL2 N1X CPU {timing['pin']} and used GCC "
        f"{parity['compiler']} with `{' '.join(timing['flags'])}`. Each capacity and API has 49,152 timed "
        "calls per seed per sweep in three batches after 4,096 warmup calls each. Two shuffled sweeps use nominal "
        "traces with world generation and routing audit outside the timed interval. The learner remains active in "
        "its API measurement. The promotion comparison uses medians across capacity, seed and sweep. Raw distributions, "
        "per-capacity p95 and observed maxima remain available locally or in the timing JSON as appropriate.", "",
        f"All 45 trained model × seed × capacity cases passed under both APIs. The largest absolute error was "
        f"{largest:.3g}, with {inactive:,} bit-exact inactive-state probes. Gradcheck covered the exact projection, "
        "a support boundary and delayed model outputs. A separate numerical root solve covered all 15 support sizes, "
        "and a native all-positive tie verified projection, clipping and renormalization.", "",
    ]
    rows = []
    for kind, label in enumerate(NAMES):
        null = [x for x in topology["tests"] if x["model"] == kind]
        lesions = [sum(x["directional_double_dissociation"] for x in topology["lesions"]
                       if x["model"] == kind and x["fault"] == fault) for fault in (0, 1)]
        rewires = [np.mean([x["rmse_change"] for x in topology["rewires"]
                           if x["model"] == kind and x["fault"] == fault]) for fault in (0, 1)]
        rows.append([label, f"{sum(x['holm_p'] <= .05 for x in null)}/{len(null)}",
                     *[f"{x}/3" for x in lesions], *[f"{x:+.5f}" for x in rewires]])
    lines += ["## Topology and interventions", "",
              table(("Model", "Holm p ≤ 0.05", "Nominal dissociation", "Glare dissociation",
                     "Nominal rewire ΔRMSE", "Glare rewire ΔRMSE"), rows), "",
              "Each null uses 4,096 source-label permutations. Holm correction covers 18 tests. The statistic "
              "measures projection and modality alignment and reflects the DevGrow prior. Degree-preserving rewires "
              "use 12 draws per seed and condition. Dissociation requires fast removal to harm tracking more and "
              "slow removal to harm recall more, with positive focal effects.", "",
              "## Reproduction and scope", "",
              f"- Stage-0 and native runtime source `{train['source_commit']}`. Paired baseline provenance "
              f"`{train['baseline_sha']}`. Training and timing JSONs record source, weight, dataset and binary hashes.",
              "- The reference uses the v1 paired linear Top-K STE training path with DevGrow, PredCode and the "
              "coverage-aware native learner. The historical Scale reference used fixed router buffers.",
              "- Python/PyTorch/CUDA is offline experiment infrastructure. C++20 is the inference and online "
              "learning path. These are offline N1X WSL2 ARM64 research results. **RK3588 real-board validation is "
              "pending.** Vehicle deadlines, sustained-load behavior, power, temperature and hard timing bounds are pending.",
              "- [Promotion gates](promotion.json), [paired data](paired_summary.json), [native cohorts](native_summary.json), "
              "[training](training_summary.json), [parity](trained_parity.json), [topology](topology_audit.json), "
              "[ARM64 timing](arm64_timing_summary.json). Local raw checkpoints, binaries, logs and latency traces are ignored.",
              "", "```bash", "PY=/opt/agtc-brain-cuda/bin/python",
              "$PY diff_routing_v2_tests.py", "$PY diff_routing_v2_train.py --resume",
              "$PY diff_routing_v2_tests.py --trained --skip-build", "$PY diff_routing_v2_evaluate.py --core 5",
              "$PY diff_routing_v2_report.py", "```", ""]
    (RUN / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    paired, train, parity, native, topology, timing = (read(name) for name in (
        "paired_summary", "training_summary", "trained_parity", "native_summary", "topology_audit",
        "arm64_timing_summary"))
    timings = aggregate_timing(timing)
    decision = promotion(paired, train, parity, timings)
    save(RUN / "promotion.json", decision)
    figure(paired["models"], timings)
    report(paired, train, parity, native, topology, timing, timings, decision)


if __name__ == "__main__":
    main()
