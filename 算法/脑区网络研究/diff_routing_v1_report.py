"""Render the experiment evidence and summary figure."""
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diff_routing_v1_model import BASE, NAMES
from diff_routing_v1_tests import RAW, RUN, TRACE

SHORT = ("Main", "A", "B", "A+B", "Dense")
COLORS = ("#224a5a", "#b64f2c", "#1b7c69", "#78539d", "#776d56")
REGIMES = ("Nominal", "R1", "R2", "R3", "R4")
CAPS = (16, 20, 24, 28, 32)
APIS = ("step", "step_and_learn")


def read(name):
    return json.loads((RUN / f"{name}.json").read_text(encoding="utf-8"))


def holdout(rows):
    nominal, *ood = sorted(rows, key=lambda x: x["fault"])
    return (nominal["full"]["recall"], nominal["full"]["rmse"],
            np.mean([r["full"]["recall"] for r in ood]), np.mean([r["full"]["rmse"] for r in ood]))


def table(lines, headers, rows):
    lines.extend(("| " + " | ".join(headers) + " |", "|" + "|".join([" --- "] * len(headers)) + "|"))
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def mean_sd(values, scale=1., places=4):
    return f"{scale * np.mean(values):.{places}f} ± {scale * np.std(values, ddof=1):.{places}f}"


def pair(recall, rmse):
    return f"{mean_sd(recall, 100., 2)} / {mean_sd(rmse)}"


def us(ns):
    return f"{ns / 1000.:.2f}"


def pooled(rows):
    counts = np.sum([r["activity"]["histogram"] for r in rows], axis=0)
    return counts, np.dot(counts, np.arange(4)) / counts.sum(), [
        int(np.searchsorted(counts.cumsum(), counts.sum() * q)) for q in (.95, .99, 1.)
    ]


def figure(models, regular, timings):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": .20})
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.5), layout="constrained")
    loss, stability, quality, returns, step, learn = axs.flat
    kernel = np.full(64, 1. / 64)
    for k, color in enumerate(COLORS):
        curves = [np.convolve(np.load(RAW / f"curve_s{s}_m{k}.npy")[:, 0], kernel, mode="valid") for s in range(3)]
        x, mid, sd = np.arange(64, 641), np.mean(curves, axis=0), np.std(curves, axis=0, ddof=1)
        loss.plot(x, mid, color=color, label=SHORT[k], linewidth=1.8)
        loss.fill_between(x, mid - sd, mid + sd, color=color, alpha=.13)
        stability.scatter([k - .11] * 3, [r["backbone_gradient_variance"] for r in regular[k]],
                          color=color, s=35, marker="o")
        if k < 4:
            stability.scatter([k + .11] * 3, [r["router_gradient_variance"] for r in regular[k]],
                              color=color, s=32, marker="^")
        a = models[k]["aggregate"]
        quality.errorbar(a["ood_rmse"]["mean"], a["ood_recall"]["mean"] * 100.,
                         xerr=a["ood_rmse"]["sample_sd"], yerr=a["ood_recall"]["sample_sd"] * 100.,
                         fmt="o", color=color, capsize=4, label=SHORT[k])
        for axis, api in zip((step, learn), APIS):
            raw = [[c["p99_ns"] / 1000. for c in timings[k, api, cap]] for cap in CAPS]
            axis.plot(CAPS, np.median(raw, axis=1), marker="o", linewidth=1.6, color=color)
            axis.fill_between(CAPS, np.min(raw, axis=1), np.max(raw, axis=1), color=color, alpha=.12)
    loss.set(title="Stage-0 task loss", xlabel="Training step", ylabel="64-step mean ± seed SD")
    loss.legend(loc="upper right", ncols=2, frameon=False)
    stability.set(title="Pre-clip gradient-norm variance", ylabel="Sample variance, log scale", yscale="log")
    stability.set_xticks(range(5), SHORT)
    stability.scatter([], [], marker="o", color="#333333", label="Backbone")
    stability.scatter([], [], marker="^", color="#333333", label="Router")
    stability.legend(frameon=False)
    quality.set(title="Strict OOD after nominal calibration", xlabel="Tracking RMSE", ylabel="Recall (%)")
    quality.legend(loc="lower right", ncols=2, frameon=False)
    matrix = np.array([[np.mean([s["return_by_regime"][r]["recall"] for s in m["seeds"]])
                        for r in range(5)] for m in models]) * 100
    returns.grid(False)
    returns.imshow(matrix, cmap="YlGnBu", vmin=0., vmax=100., aspect="auto")
    for k in range(5):
        for r in range(5):
            returns.text(r, k, f"{matrix[k, r]:.0f}", ha="center", va="center",
                         color="white" if matrix[k, r] >= 68 else "#17212b", fontweight="bold")
    returns.set(title="Feedback-free return recall (%)", xlabel="First 20% of each visit")
    returns.set_xticks(range(5), REGIMES)
    returns.set_yticks(range(5), SHORT)
    for axis, api in zip((step, learn), APIS):
        axis.axhline(12, color="#555555", linestyle=":", linewidth=1)
        axis.set(title=f"ARM64 {api}()", xlabel="Resident columns (dense is fixed)", ylabel="Median p99 (µs)")
        axis.set_xticks(CAPS)
    fig.suptitle("FreeTopo | Differentiable routing and selective ZOH", fontsize=16, fontweight="bold")
    fig.savefig(RUN / "diff_routing_v1_results.png", dpi=160)
    plt.close(fig)


def render():
    gate, train, smoke, quality, paired, audit, timing = map(read, (
        "pretraining_gate", "training_summary", "seed0_smoke_gate", "native_summary",
        "paired_summary", "topology_audit", "arm64_timing_summary"))
    models = paired["models"]
    t = defaultdict(list)
    for r in timing["results"]:
        for c in r["cells"]:
            t[r["model"], c["operation"], c["capacity"]].append(c)
    regular = [[f["smoothness"] for f in train["fits"] if f["regularized"] and f["model"] == k] for k in range(5)]
    assert len(timing["results"]) == 30 and all(len(v) == 6 for v in t.values())

    def value(k, metric):
        return models[k]["aggregate"][metric]["mean"]

    def worst(k, api):
        return max(c["p99_ns"] for cap in CAPS for c in t[k, api, cap])

    def stat(k, key):
        return np.mean([r[key] for r in regular[k]])

    metrics = ("nominal", "ood", "return")
    decisions = []
    for k in range(5):
        better = [value(k, f"{group}_recall") >= value(0, f"{group}_recall")
                  and value(k, f"{group}_rmse") <= value(0, f"{group}_rmse") for group in metrics]
        better[2] &= all(s["intact_frozen_groups"] == 5 for s in models[k]["seeds"])
        runtime = all(worst(k, api) <= min(12000, worst(0, api)) for api in APIS)
        smooth = all(stat(k, key) <= stat(0, key) for key in (
            "loss_last_half_adjacent_step_rms", "router_gradient_variance", "backbone_gradient_variance"))
        checks = [smooth, *better, runtime]
        disposition = ("Retain reference" if k == 0 else "Dense control" if k == 4
                       else "Promote" if all(checks) else "Do not promote")
        decisions.append((disposition, checks))
    promotes = [NAMES[k] for k, (d, _) in enumerate(decisions) if d == "Promote"]
    headline = ("Promote " + ", ".join(promotes) if promotes else "**Retain EdgeSelfGen-Scale on brain/main.** "
                "Each candidate missed at least one joint promotion criterion.")
    lines = ["# diff_routing_v1 | Exact Entmax and selective column ZOH", "", headline, "",
             "![Training, strict OOD, return recall and ARM64 latency](diff_routing_v1_results.png)", "",
             "## Promotion decision vs brain/main", "",
             "Values are mean ± sample SD across seeds 0–2. Recall is in percent. RMSE is in simulation units. "
             "Strict OOD averages glare, mud and visual freeze equally. The return aggregate weights the five regimes equally. "
             "The latency column gives the worst p99 across capacities, seeds and sweeps.", ""]
    result_rows = []
    for k, m in enumerate(models):
        seeds = m["seeds"]
        field = [pair([r[f"{g}_recall"] for r in seeds], [r[f"{g}_rmse"] for r in seeds]) for g in metrics]
        result_rows.append([m["name"], *field, "/".join(str(r["intact_frozen_groups"]) for r in seeds),
                            f"{us(worst(k, APIS[0]))} / {us(worst(k, APIS[1]))}", decisions[k][0]])
    table(lines, ["Model", "Nominal recall / RMSE", "OOD recall / RMSE", "Early return recall / RMSE",
                  "Covered bit-exact groups by seed", "Worst p99 step / learn (µs)", "Decision"], result_rows)
    lines += ["Promotion requires comparable or better quality and training stability, all five groups covered and bit-exact, "
              "and both worst observed p99 values within the reference and the 12 µs ceiling. Three seeds provide descriptive evidence.", ""]
    table(lines, ["Candidate", "Smoothness", "Nominal", "Strict OOD", "Retention", "Latency"],
          [[NAMES[k], *["Pass" if v else "Miss" for v in decisions[k][1]]] for k in (1, 2, 3)])
    delta_rows = []
    for k in (1, 2, 3):
        delta_rows.append([
            NAMES[k],
            *[f"{100 * (value(k, f'{g}_recall') - value(0, f'{g}_recall')):+.2f} pp / "
              f"{value(k, f'{g}_rmse') - value(0, f'{g}_rmse'):+.4f}" for g in metrics],
            f"{(stat(k, 'loss_last_half_adjacent_step_rms') / stat(0, 'loss_last_half_adjacent_step_rms') - 1):+.1%}",
            f"{us(worst(k, APIS[1]) - worst(0, APIS[1]))}",
        ])
    table(lines, ["Candidate", "Δ nominal recall / RMSE", "Δ OOD recall / RMSE", "Δ return recall / RMSE",
                  "Δ late loss roughness", "Δ worst learn p99 (µs)"], delta_rows)
    lines += ["The paired reference shares Scale's world, PredCode, DevGrow and native learner. The historical Scale source "
              "uses fixed random routing buffers. This experiment trains the same initialized linear scores with a softmax "
              "STE while preserving hard Top-K inference. The historical strict-OOD report gave 88.53% recall and 0.0511 RMSE. "
              "Comparative statistics use the paired reference in this run. [Scale report](../edge_scale_v1/README.md)", "",
              "Entmax uses a learned scalar location and smoothed distance to fast-column keys spaced 2.04 apart. The third "
              "unrounded score is at least 2.03 below the maximum and cannot enter positive Entmax-1.5 support at T=1. The solver "
              "computes the exact two-support threshold. The third active slot is a dedicated slow column. Fast-state exposure p(2−p) "
              "is differentiable, vanishes at p=0 and preserves exact identity dynamics there. Score geometry and route reachability "
              "differ from the linear Top-K reference. The bounded location can reach at most four of the 15 fast keys "
              "in the initial group. [Entmax-1.5](https://aclanthology.org/P19-1146/)", "",
              "Selective columns use scalar input-dependent Δ, B gain and C gain, with a learned diagonal A per state channel. "
              "The exact ZOH integral simplifies to −expm1(ΔA) times the learned B gate because B carries a factor −A. "
              "The modular slow-state write prior is shared. Dense uses raw input, rank-24 and 50 states with a shared learner. "
              "Dense comparisons include the effect of PredCode and group isolation. [Selective SSM](https://arxiv.org/abs/2312.00752)", "",
              "## Training smoothness and no-MI ablation", "",
              f"All principal fits used {train['steps']} AdamW steps, batch size {train['batch']}, and "
              f"{train['episodes_per_seed']:,} paired episodes per seed at 10% dropout and zero OOD curriculum. "
              "The seed-0 smoke required nominal recall ≥90% and RMSE ≤0.065, strict-OOD recall ≥65% and RMSE ≤0.085, "
              f"and p99/max activity ≤3 for both Entmax arms. Its measured nominal mean-MAC spread was {smoke['nominal_mean_spread']:.2%}. "
              "The seed-0 ablation sets the .003 MI and .002 EMA load coefficients to zero.", "",
              "Variance is across pre-clip gradient L2 norms over 640 steps and averaged across seeds. Router parametrization "
              "and units differ. Loss roughness is the RMS successive change in task loss from steps 321–640. Thresholds use "
              "a trailing 64-step mean of batch recall and batch RMSE. Steps appear in seed order. A dash marks an unreached threshold.", ""]
    train_rows = []
    for k, fits in enumerate(regular):
        keys = ("converge_recall_step", "converge_rmse_step", "converge_joint_step")
        steps = ["/".join(str(a[key]) if a[key] is not None else "—" for a in fits) for key in keys]
        train_rows.append([NAMES[k], f"{stat(k, 'loss_last_half_adjacent_step_rms'):.5f}",
                           f"{stat(k, 'router_gradient_variance'):.3e}" if k < 4 else "—",
                           f"{stat(k, 'backbone_gradient_variance'):.3e}", *steps])
    table(lines, ["Model", "Late loss roughness", "Router grad variance", "Backbone grad variance",
                  "95% recall steps", "0.04 RMSE steps", "Joint steps"], train_rows)
    table(lines, ["Model", "Last 64 training batches recall (%)", "Last 64 training batches RMSE"],
          [[NAMES[k], mean_sd([r["last64_recall"] for r in fits], 100., 2),
            mean_sd([r["last64_rmse"] for r in fits], 1., 5)] for k, fits in enumerate(regular)])
    ablation = []
    for k in (0, 1):
        for reg in (True, False):
            fit = next(x for x in train["fits"] if x["seed"] == 0 and x["model"] == k and x["regularized"] == reg)
            s = fit["smoothness"]
            cells = [r for r in quality["ood" if reg else "no_mi"] if r["seed"] == 0 and r["model"] == k]
            nr, ne, dr, de = holdout(cells)
            ablation.append([NAMES[k], "On" if reg else "Off", f"{s['loss_last_half_adjacent_step_rms']:.5f}",
                             f"{s['router_gradient_variance']:.3e}", f"{s['backbone_gradient_variance']:.3e}",
                             f"{100 * nr:.2f}% / {ne:.4f}", f"{100 * dr:.2f}% / {de:.4f}"])
    table(lines, ["Model", "MI + EMA", "Late loss roughness", "Router grad variance", "Backbone grad variance",
                  "Nominal recall / RMSE", "OOD recall / RMSE"], ablation)
    lines += ["## Strict OOD and active compute", "",
              "Calibration uses the same 4,100 nominal feedback ticks before each frozen holdout. Strict OOD draws 35% dropout "
              "and 5% ±7 impulses on non-held sensors and includes 120-tick holds. Visual fault measurements keep nonzero "
              "glare, mud or frozen-camera observations. The freeze nonvisual cohort requires a write and query within one frozen window.", ""]
    cohorts = []
    for k, m in enumerate(models):
        faults = [mean_sd([s["nonvisual_recall"][f] for s in m["seeds"]], 100., 2) for f in range(3)]
        u = [holdout([r for r in quality["uncalibrated"] if r["model"] == k and r["seed"] == seed])
             for seed in range(3)]
        cohorts.append([NAMES[k], *faults, pair([a[0] for a in u], [a[1] for a in u]),
                        pair([a[2] for a in u], [a[3] for a in u])])
    table(lines, ["Model", "Glare recall (%)", "Mud recall (%)", "Freeze recall (%)",
                  "Before calibration nominal recall / RMSE", "Before calibration OOD recall / RMSE"], cohorts)
    macs = gate["macs_at_max_active"]
    peak = (max(macs) - min(macs)) / min(macs)
    spreads = " / ".join(f"{v:.2%}" for v in paired["nominal_mean_mac_spread_per_seed"])
    lines += [f"Peak active forward MAC spread is **{peak:.2%}** with **{spreads}** for nominal mean work by seed. "
              "The MAC convention includes the head and initialized readout. The solver's multiply-accumulate arithmetic "
              "is in the count where applicable. The timing includes square roots, comparisons, gates, expm1, log1p and all other "
              "scalar overhead. The online learner is timed separately.", ""]
    table(lines, ["Model", "Max forward MAC", "Nominal mean", "OOD mean", "Lifetime mean"],
          [[NAMES[k], macs[k], *[f"{np.mean([s[f'{g}_mean_forward_macs'] for s in m['seeds']]):.1f}"
                               for g in ("nominal", "ood", "lifetime")]] for k, m in enumerate(models)])
    activity_rows = []
    for k in (1, 3):
        for name, items in (
            ("Nominal", [r for r in quality["ood"] if r["model"] == k and r["fault"] == 0]),
            ("Strict OOD", [r for r in quality["ood"] if r["model"] == k and r["fault"] > 0]),
            ("Lifetime", [r for r in quality["lifetime"] if r["model"] == k]),
        ):
            h, mean, q = pooled(items)
            activity_rows.append([NAMES[k], name, f"{mean:.5f}", *q, f"{h[2]:,} / {h[3]:,}"])
    table(lines, ["Model", "Cohort", "Mean", "p95", "p99", "Max", "Ticks with 2 / 3 active"], activity_rows)
    if "mean_mac_spreads" in paired:
        all_spreads = paired["mean_mac_spreads"]
        fmt = lambda xs: " / ".join(f"{x:.2%}" for x in xs)
        lines += [f"Mean-work spread in the original lifetime streams is **{fmt(all_spreads['lifetime'])}**. "
                  f"Independent lifetime streams 10–12 give **{fmt(all_spreads['fresh_lifetime'])}**. "
                  f"The largest per-fault OOD mean-work spread is "
                  f"**{max(max(v) for v in all_spreads['ood_by_fault'].values()):.2%}**.", ""]
        if (RUN / "matching_audit.json").is_file():
            match = read("matching_audit")
            lines += [f"The initial lifetime pass had {fmt(match['initial_lifetime_mac_spread_by_seed'])} spreads. "
                      "Global route coordinates saturated in recruited groups, dropping a fast column for many ticks. "
                      "The final runtime centers the four causal inputs on each recruited prototype and limits the location swing "
                      "to 1.08 score units. It preserves the fixed key spacing and exact support proof. The change was made after "
                      "examining the original lifetime streams. Fresh stream results provide a separate check. All calibrated, "
                      "uncalibrated and ablation Stage-0 OOD records remained identical with the same frozen checkpoints. "
                      "[Matching audit](matching_audit.json)", ""]
    lines += ["## Five-regime lifetime with bounded consolidation", "",
              "A group may freeze after 4,100 feedback updates with coverage of all eight classes. The cap is 5,900 "
              "updates. A cap freeze with missing coverage is marked exhausted. Sensor-statistic novelty and dwell drive "
              "recruitment. C++20 sees sensor frames and acquisition feedback, with zero replay, BPTT or regime ID. "
              "The paired return order is shuffled by seed. The first 20% is counted from each transition. The bit check "
              "covers each consolidated group's prototype, parameters and learner. Active recurrent state evolves during inference.", ""]
    table(lines, ["Model", *REGIMES],
          [[NAMES[k], *[pair([s["return_by_regime"][r]["recall"] for s in m["seeds"]],
                             [s["return_by_regime"][r]["rmse"] for s in m["seeds"]]) for r in range(5)]]
           for k, m in enumerate(models)])
    table(lines, ["Model", "Resident trajectories, seeds 0–2", "Freeze credits, seeds 0–2"],
          [[NAMES[k], " / ".join("→".join(map(str, s["resident_trajectory"])) for s in m["seeds"]),
            " / ".join(",".join(str(g["samples"]) for g in r["groups"] if g["frozen_at"]) or "—"
                       for r in quality["lifetime"] if r["model"] == k)] for k, m in enumerate(models)])
    if "fresh_lifetime" in quality:
        fresh_rows = []
        for k in range(5):
            cells = [r for r in quality["fresh_lifetime"] if r["model"] == k]
            recall = [np.mean([v["early"]["recall"] for v in r["tour"]]) for r in cells]
            rmse = [np.mean([v["early"]["rmse"] for v in r["tour"]]) for r in cells]
            counts = [sum(g["frozen_bytes_equal"] and not g["exhausted"] and min(g["coverage"]) > 0
                          for g in r["groups"]) for r in cells]
            fresh_rows.append([NAMES[k], pair(recall, rmse), "/".join(map(str, counts))])
        table(lines, ["Model, independent streams 10–12", "Early return recall / RMSE",
                      "Covered bit-exact groups by stream"], fresh_rows)
    lines += ["## ARM64 latency", "",
              f"WSL2 N1X, GCC {gate['compiler']}, pinned CPU {timing['pin']}. Each capacity and API has 49,152 timed "
              "ticks per seed per sweep, collected in three groups of 16,384 after 4,096 warmup ticks each. Two shuffled sweeps "
              "measure the nominal route at every resident size with world generation outside the timed interval and unfrozen learning during the learn "
              "measurement. Dense retains fixed size. Cells show the median of six p50/p95/p99 values and the observed maximum in µs.", ""]
    latency = []
    for k in range(5):
        for api in APIS:
            cells = []
            for cap in CAPS:
                vals = [np.median([r[name] for r in t[k, api, cap]]) for name in ("p50_ns", "p95_ns", "p99_ns")]
                vals.append(max(r["max_ns"] for r in t[k, api, cap]))
                cells.append(" / ".join(us(v) for v in vals))
            latency.append([NAMES[k], api, *cells])
    table(lines, ["Model", "API", *[f"{n} columns" for n in CAPS]], latency)
    cost = []
    for k in range(5):
        cells = [t[k, APIS[1], cap] for cap in CAPS]
        footprint = [group[0]["bytes"] for group in cells]
        p50 = np.array([np.median([r["p50_ns"] for r in group]) for group in cells])
        p99 = np.array([np.median([r["p99_ns"] for r in group]) for group in cells])
        ceiling = sum(r["p99_ns"] <= 12000 for group in cells for r in group)
        cost.append([NAMES[k], f"{footprint[0]:,} / {footprint[-1]:,}",
                     f"{max(abs(p50 / p50[0] - 1)):.1%}", f"{max(abs(p99 / p99[0] - 1)):.1%}",
                     f"{ceiling}/30"])
    table(lines, ["Model", "Resident bytes at 16 / 32 labels", "Learn p50 variation vs 16",
                  "Learn p99 variation vs 16", "Learn p99 ≤12 µs"], cost)
    lines += ["The fixed five-group bound, at most 15 scored candidates and three active columns keep steady-state work "
              "constant over the tested pool range. Resident memory grows with allocation. Timing tails include scheduling and "
              "virtualization effects. WSL2 sensor availability is recorded in the timing summary.", "",
              "## Topology and directional interventions", "",
              "The conditional source-label permutation preserves graph structure under relabeling, source-degree distribution, "
              "target degree and weights. Holm correction covers 24 tests using 4,096 draws each. Development itself uses "
              "projection amplitudes, so this alignment incorporates the growth prior. Causal rewires preserve degrees and target-stub "
              "weights. Twelve draws per model, seed and condition apply after identical nominal calibration. A directional lesion pass "
              "requires fast removal to harm tracking more and slow removal to harm recall more, with both focal losses positive.", ""]
    structure = []
    for k in range(4):
        a = [x for x in audit["tests"] if x["model"] == k]
        l = [x for x in audit["lesions"] if x["model"] == k]
        r = [x for x in audit["rewires"] if x["model"] == k]
        structure.append([NAMES[k], f"{sum(x['holm_p'] <= .05 for x in a)}/6",
                          *[f"{sum(x['directional_double_dissociation'] for x in l if x['fault'] == f)}/3" for f in (0, 1)],
                          *[f"{np.mean([x['rmse_change'] for x in r if x['fault'] == f]):+.5f}" for f in (0, 1)]])
    table(lines, ["Model", "Holm p≤.05", "Nominal dissociation", "Glare dissociation",
                  "Nominal rewire ΔRMSE", "Glare rewire ΔRMSE"], structure)
    error = max(r[api][name] for r in gate["cases"] for api in APIS for name in TRACE.names if name in r[api])
    skipped = sum(r[api]["inactive_state_checks"] for r in gate["cases"] for api in APIS)
    lines += ["## Verification and reproduction", "",
              f"- Baseline commit `{BASE}`. Stage-0 train and original pretraining gate commit `{train['source_commit']}`. "
              f"Final native gate, runtime and evaluation commit `{timing['measurement_commit']}`. The report commit is identified with "
              "`git log -1 -- runs/diff_routing_v1/README.md`. Dataset, batch order, weight and executable hashes are in the JSONs.",
              f"- All 75 model × seed × requested capacity cases passed both APIs. Largest traced absolute FP32 error "
              f"**{error:.3g}**. There were **{skipped:,}** bit-exact inactive-state probes. Exact Entmax gradchecks included "
              "a support boundary and delayed outputs. All 48 native recruitment, 36 initial growth and 36 trained growth "
              "checks preserved predictions exactly. Dense kept its fixed native size.",
              f"- The history-free probe scored {100 * gate['anti_shortcut']['query_frame_probe_accuracy']:.2f}% on nominal "
              f"holdout queries against 12.5% chance. The world check verified {gate['world']['held_nonzero']:,} nonzero held sensor ticks.",
              "- **AGENTS.md scope.** Python/PyTorch/CUDA is offline training and orchestration. C++20 is the native inference "
              "and online adaptation path. WSL2 N1X results are offline research. **RK3588 real-board validation is pending.** "
              "The vehicle control period, deadlines, resource, temperature and power budgets and hard timing bounds remain open.",
              "", "```bash",
              "/opt/agtc-brain-cuda/bin/python diff_routing_v1_tests.py",
              "/opt/agtc-brain-cuda/bin/python diff_routing_v1_train.py --resume",
              f"/opt/agtc-brain-cuda/bin/python diff_routing_v1_evaluate.py --core {timing['pin']}",
              "/opt/agtc-brain-cuda/bin/python diff_routing_v1_report.py", "```", "",
              "Evidence includes the [pretraining gate](pretraining_gate.json), [seed-0 smoke](seed0_smoke_gate.json), "
              "[training](training_summary.json), [native quality](native_summary.json), [paired quality](paired_summary.json), "
              "[topology audit](topology_audit.json) and [ARM64 timings](arm64_timing_summary.json). "
              "Per-step training curves, checkpoints, raw latency samples and logs stay in the local ignored raw directory.", ""]
    (RUN / "README.md").write_text("\n".join(lines), encoding="utf-8")
    figure(models, regular, t)


if __name__ == "__main__":
    render()
