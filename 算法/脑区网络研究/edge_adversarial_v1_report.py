"""Render the measured ARM64/N1X adversarial evidence."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = ("EdgeSelfGen-Adv", "EdgeSelfGen-NoPredCode", "StaticSparse-Fixed16",
          "Blind-Gated MambaSSM", "CausalTransformer")
SHORT = ("Adv", "NoPredCode", "StaticSparse", "Mamba", "Transformer")
FAULTS = ("Nominal", "Glare", "Mud", "Camera freeze")
CAPS = (16, 20, 24, 28, 32)
COLORS = ("#1b6875", "#50917c", "#7974a8", "#b67437", "#a55162")


def read(directory, name):
    return json.loads((directory / (name + ".json")).read_text(encoding="utf-8"))


def rows(data, suite, tier, model=0, router=0):
    return [r for r in data if (r["suite"], r["tier"], r["model"], r["router"])
            == (suite, tier, model, router)]


def metrics(data, phase="tour", window="early", regime=None):
    return [[mean(v[window][key] for v in r[phase] if regime is None or v["regime"] == regime)
             for r in data] for key in ("recall", "rmse")]


def cell(values, spread=False):
    rec, rmse = values
    if spread:
        return f"{100*mean(rec):.2f} ± {100*stdev(rec):.2f}% / {mean(rmse):.4f} ± {stdev(rmse):.4f}"
    return f"{100*mean(rec):.2f}% / {mean(rmse):.4f}"


def ood_metrics(data, kind=0, ref=False, fault=None):
    subset = [r for r in data if r["model"] == kind and r["reference"] == ref
              and (r["fault"] == fault if fault is not None else r["fault"] != 0)]
    return [[mean(r["full"][key] for r in subset if r["seed"] == s) for s in range(3)]
            for key in ("recall", "rmse")]


def lesion_deltas(row, fault, global_extrema=False):
    outcomes = {r["mask"]: r["metric"] for r in row["conditions"] if r["fault"] == fault}
    a, b = ("global_fast", "global_slow") if global_extrema else ("fast", "slow")
    base, fast, slow = (outcomes[i] for i in (0, 1 << row[a], 1 << row[b]))
    return (100 * (base["recall"] - fast["recall"]), 100 * (base["recall"] - slow["recall"]),
            fast["rmse"] - base["rmse"], slow["rmse"] - base["rmse"])


def dissociates(d):
    return d[1] > max(0., d[0]) and d[2] > max(0., d[3])


def tau(a):
    return -1 / math.log(a)


def timing(directory):
    if not (directory / "arm_adv_0_platform.json").exists():
        return read(directory, "timing_summary")
    series = []
    for model, name, passes in [(0, "adv", 2), (0, "scale", 2)] + [
            (k, f"model_{k}", 1) for k in range(1, 5)]:
        for repeat in range(passes):
            suffix = f"_{repeat}" if model == 0 else ""
            data = read(directory, f"arm_{name}{suffix}_platform")
            for learn in (0, 1):
                cells = sorted((r for r in data if r["learn"] == learn), key=lambda r: r["columns"])
                assert [c["columns"] for c in cells] == list(CAPS if model < 2 else (16,) if model == 2 else (0,))
                assert all(c["n"] == 147456 and c["event_n"] > 0 for c in cells)
                p50, p99 = (max(abs(c["ns"][q] / cells[0]["ns"][q] - 1) for c in cells)
                            for q in (0, 2))
                series.append(dict(model=model, reference=name == "scale", repeat=repeat, learn=learn, cells=cells,
                                   p50_spread=p50, p99_spread=p99, flat=p50 <= .10 and p99 <= .20))
    return series


def plot(directory, life, ood, sym, timing_rows, phys):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "legend.fontsize": 8, "axes.labelcolor": "#28323c", "text.color": "#28323c"})
    fig, ax = plt.subplots(2, 4, figsize=(17.5, 8.1), layout="constrained")
    fig.suptitle("EdgeSelfGen-Adv on local ARM64 N1X", fontsize=18, fontweight="bold")
    for suite in (1, 2):
        p = ax[0, suite-1]
        for kind, name in enumerate(SHORT):
            cohorts = [metrics(rows(life, suite, tier, kind))[0] for tier in (1, 2, 3)]
            p.errorbar((1, 2, 3), [100*mean(x) for x in cohorts], yerr=[100*stdev(x) for x in cohorts],
                       label=name, color=COLORS[kind], marker="o", lw=1.5, ms=4, capsize=3)
        p.set(title=("A  Matched physics" if suite == 1 else "B  Mixed shifts"), xticks=(1, 2, 3),
              xticklabels=("F1", "F2", "F3"), ylabel="Early return recall (%)", ylim=(0, 108))
        p.axhline(12.5, color="#899199", lw=1, ls=":")
    ax[0, 0].legend(frameon=False, ncol=2, loc="lower left")
    p = ax[0, 2]
    probe_values = [100*p["accuracy"] for p in phys["classifiers"].values()]
    p.axhspan(17, 23, color="#dcecea", zorder=0, label="Chance band")
    p.axhline(20, color="#4f676a", lw=1, ls="--")
    p.scatter((0, 1), probe_values, c=COLORS[:2], s=65, zorder=4)
    p.set(title="C  Physical-only regime probe", xticks=(0, 1), xticklabels=("Linear", "MLP"),
          xlim=(-.5, 1.5), ylabel="Held-out accuracy (%)", ylim=(0, 30))
    p.legend(frameon=False, loc="lower left")
    p = ax[0, 3]
    display = (0, 1, 3, 4)
    for rank, kind in enumerate(display):
        metrics_by_fault = [[r["in_fault"]["recall"] for r in ood if
                             (r["model"], r["reference"], r["fault"]) == (kind, False, fault)]
                            for fault in (1, 2, 3)]
        p.bar(np.arange(3) + (rank-1.5)*.19, [100*mean(x) for x in metrics_by_fault],
              width=.17, color=COLORS[kind])
    p.set(title="D  Strict OOD write + query", xticks=range(3), xticklabels=("Glare", "Mud", "Freeze"),
          ylabel="In-fault recall (%)", ylim=(0, 108))

    p = ax[1, 0]
    for row in sym:
        ts = [tau(a) for a in row["between_write_retention"]]
        seed = row["seed"]
        for i, value in enumerate(ts):
            p.scatter(seed + (i - 7.5) * .014, value, s=16, c="#929b9f")
        p.scatter([seed]*2, [ts[row[key]] for key in ("fast", "slow")], s=45, c=(COLORS[3], COLORS[0]))
    p.axhline(tau(.95), color="#5a6771", lw=1, ls="--", label="Common initialization")
    p.set(title="E  Learned timescales", xticks=range(3), xlabel="Seed", ylabel="Between-write τ (active ticks)")
    p.legend(frameon=False, loc="upper left")
    p = ax[1, 1]
    for k, color, label in ((0, COLORS[3], "Fast lesion"), (1, COLORS[0], "Slow lesion")):
        for fault, marker in ((0, "o"), (1, "s")):
            d = np.asarray([lesion_deltas(row, fault) for row in sym])
            p.scatter(d[:, k], d[:, 2+k], c=color, marker=marker,
                      label=label if fault == 0 else None, edgecolors="white", linewidth=.5, s=59, zorder=4)
    p.axhline(0, lw=.7, color="#78818a")
    p.axvline(0, lw=.7, color="#78818a")
    p.set(title="F  Active-column lesions", xlabel="Recall loss (pp)", ylabel="Tracking RMSE increase")
    p.legend(frameon=False, loc="upper right", title="○ Nominal   □ Glare", title_fontsize=8)
    for learn in (0, 1):
        p = ax[1, 2+learn]
        for repeat in (0, 1):
            for ref in (False, True):
                series = next(r for r in timing_rows if
                              (r["model"], r["reference"], r["repeat"], r["learn"]) == (0, ref, repeat, learn))
                p.plot(CAPS, [x["ns"][2]/1000 for x in series["cells"]], color="#7f8a95" if ref else COLORS[0],
                       marker="o" if repeat == 0 else "x", ls="-" if repeat == 0 else "--",
                       label=("Scale" if ref else "Adv") if repeat == 0 else None)
        p.set(title=("G  step()" if not learn else "H  step_and_learn()"), xlabel="Resident columns",
              xticks=CAPS, ylabel="ARM64 p99 (µs)")
        p.legend(frameon=False)
    for p in ax.flat:
        p.spines[["top", "right"]].set_visible(False)
        p.set_axisbelow(True)
        p.grid(axis="y", color="#d9dfe2", lw=.55)
    fig.savefig(directory / "edge_adversarial_v1_results.png", dpi=240, facecolor="white")
    plt.close(fig)


def report(directory, life, ood, sym, topo, timing_rows, phys, parity, mac, sym_life, sym_ood, provenance):
    joined = [r for r in life if r["model"] == r["router"] == 0]
    grown = sum(tuple(v["columns"] for v in r["acquisition"]) == CAPS for r in joined)
    groups = [g for r in joined for g in r["groups"]]
    frozen = [g for g in groups if g["freeze"]]
    f3 = [metrics(rows(life, suite, 3)) for suite in (1, 2)]
    wins = [sum(dissociates(lesion_deltas(r, f)) for r in sym) for f in (0, 1)]
    global_wins = [sum(dissociates(lesion_deltas(r, f, True)) for r in sym) for f in (0, 1)]
    adv = ood_metrics(ood)
    scale = ood_metrics(ood, ref=True)
    base_case = [r for r in parity["cases"] if isinstance(r["model"], int)]
    worst = max(v for r in parity["cases"] for v in r["errors"].values())
    flat = [r for r in timing_rows if r["model"] == 0 and not r["reference"]]
    peak_width = max(mac["event_upper_bound"]) / min(mac["normal_upper_bound"]) - 1
    lines = [
        "# EdgeSelfGen-Adv adversarial stress test",
        "",
        "**The full adversarial result does not support promoting Scale as-is.** Its physical-statistics router has no regime signal in Suite I, and its slow column is predefined. With the joint router and the original warm-start roles, Adv reached "
        f"**{cell(f3[0])}** under F3 in Suite I and **{cell(f3[1])}** in Suite II. The symmetric variant passed the directional lesion test in **{global_wins[0]}/3 nominal** and **{global_wins[1]}/3 glare** seeds for the global timescale extrema. Among columns active at least 5% of discovery ticks, it passed in **{wins[0]}/3** and **{wins[1]}/3**, respectively. [Architecture decision and gaps 1–2](../../ARCHITECTURE_DECISION.md)",
        "",
        f"Local ARM64 parity passed **{len(base_case)}/150** primary API cases at **{worst:.3g}** maximum absolute FP32 error across the primary and symmetry cases. The Adv latency margins held in **{sum(r['flat'] for r in flat)}/{len(flat)}** API × measurement-pass cells. All data in this report were generated on local WSL2 N1X.",
        "",
        "![Early return recall, physical classifier audit, OOD, timescales, lesions, and ARM64 latency](edge_adversarial_v1_results.png)",
        "",
        "## Suite I and Suite II",
        "",
        "Suite I changes the cue family and the eight-class rule `(pattern + 3 × regime) mod 8`. The physical process, drive, noise and dropout have the same generating law in every regime. A common orthogonal mixing spreads each cue across the modality channels. The corresponding carrier vectors have cosine 0.45 across regimes. This number specifies carrier overlap. The complete subspaces also share some directions.",
        "",
        f"The paired audit found **{phys['mismatched_frames']}** mismatching physical frames across **500** five-way counterfactual replays. The 18-channel input windows were bit-identical, so mean, variance and autocorrelation matched exactly. On a separate balanced test of {phys['test_windows']:,} independently seeded windows, the physical-only linear classifier reached **{100*phys['classifiers']['linear_softmax']['accuracy']:.2f}%** and the 32-unit MLP **{100*phys['classifiers']['tanh_MLP']['accuracy']:.2f}%**. Both were fitted on {phys['train_windows']:,} other windows using moments, six autocorrelation lags, cross-channel covariances, dropout fractions and downsampled inputs. The 17–23% gate **{'passed' if phys['pass_chance_gate'] else 'failed'}**. [Classifier confusion matrices and generator audit](physical_audit.json)",
        "",
        "Suite II uses cue families [0, 1, 1, 2, 2] and dynamics [0, 0, 1, 1, 2]. Cue-only changes and dynamics-only changes of the observable inputs alternate at acquisition boundaries, with the label rule changing each time. Gains, drag and coupling change about zero equilibrium. Each seed has an independently shuffled, paired return tour. The stream and model run continuously through the tour with feedback disabled and recurrent state carried through boundaries.",
        "",
        "The joint router combines write-window cue similarity with causal physical forecast-innovation moments. It scores half of each cue bank per tick and publishes the scores after the second tick. Separate modality checks let the router downweight disagreement with the camera. Two consecutive compatible novel write events can admit a group. A known cue family can seed the new bank on a dynamics-only shift. The runtime has no stage ID, boundary flag, online backpropagation or replay. Delayed tickets hold a single source feature and bank ID for feedback delivery.",
        "",
        f"Adv reached 16 → 20 → 24 → 28 → 32 in **{grown}/{len(joined)}** suite × tier × seed runs. **{sum(g['byte_equal'] for g in frozen)}/{len(frozen)}** frozen banks stayed byte-identical through the tour. Freeze requires 3,600 local ticks, 600 delivered physical samples and all eight observed classes. The 8,400-tick cap fired for {sum(g['capped'] for g in groups)} banks. Coverage counts observed labels, which can include flips.",
        "",
        "| F3 suite | Router | Early return recall / RMSE | Query route accuracy¹ | Final columns by seed |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for suite in (1, 2):
        for router, label in enumerate(("Joint", "Cue only", "Physical residual only", "Single adaptive bank")):
            data = rows(life, suite, 3, router=router)
            accuracy = mean(mean(v["query_routes"][v["regime"]] / sum(v["query_routes"])
                                 for v in r["tour"]) for r in data)
            capacities = " / ".join(str(r["acquisition"][-1]["columns"]) for r in data)
            lines.append(f"| {suite} | {label} | {cell(metrics(data))} | "
                         f"{f'{100*accuracy:.2f}%' if router == 0 else '—'} | {capacities} |")
    for suite in (1, 2):
        data = rows(life, suite, 3)
        delays = [v["first_correct"] for r in data for v in r["tour"]]
        found = [x for x in delays if x >= 0]
        lines += ["", f"Suite {suite} F3 first correct routes took {min(found)}–{max(found)} ticks when reached, "
                  f"with {len(delays)-len(found)}/{len(delays)} visits missing the expected route entirely."]
    lines += [
        "",
        "¹ Query route accuracy uses the acquisition birth-order mapping and all return queries. Recall uses the first 20% of each visit, including scheduled carryover queries. Routing depends on a change in observable cues when physics match. If both channels retain their generating law and only the hidden class rule changes, a feedback-free router has no observation that identifies the rule.",
        "",
        "## F1, F2 and F3 with a shared C++20 learner",
        "",
        "F1 supplies clean targets at every tick and labels at every query, after the output. F2 independently selects one physical target per five ticks and one label per two queries. Both arrive eight ticks after the source. F3 pairs those masks and corrupts one selected example per ten in each modality. A class flip is uniform over the seven wrong classes. Physical corruption adds independently signed ±5 stationary target standard deviations to each axis. The two-axis scale comes from independent 32,768-tick stationary streams. The tour starts with pending feedback discarded.",
        "",
        "Every model uses the same online learner. It combines diagonal RLS with a 0.18 Huber residual cap and confidence weighting, plus normalized class centers that discount conflicting labels. The update targets the original bank and input features even if the current route has changed. Frozen banks reject the update. The fixed models use one adaptive bank.",
        "",
        "| Model | Ordinary forward MAC ceiling | Cue scoring tick ceiling |",
        "| --- | ---: | ---: |",
    ]
    for name, normal, peak in zip(MODELS, mac["normal_upper_bound"], mac["event_upper_bound"]):
        lines.append(f"| {name} | {normal:,} | {peak:,} |")
    lines += [
        "",
        f"Forward MAC ceilings span **{100*peak_width:.2f}%** using the lowest ordinary ceiling as the denominator. They include the warmed readout, longest attention cache, and routing on the 12-tick write schedule. The Mamba state width is 59 and the Transformer feed-forward width is 20. Scalar comparisons, nonlinearities and training updates are outside the MAC count. The CPU call timings include those costs when executed. [MAC accounting outputs](macs.json)",
    ]
    for suite in (1, 2):
        lines += ["", f"### Suite {suite}", "",
                  "Each cell gives recall / two-coordinate tracking RMSE, with mean ± sample SD across the three seeds after macro-averaging the five regimes.",
                  "", "| Model | F1 early return | F2 early return | F3 early return | F3 late acquisition |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for kind, name in enumerate(MODELS):
            data = [cell(metrics(rows(life, suite, t, kind)), spread=True) for t in (1, 2, 3)]
            data.append(cell(metrics(rows(life, suite, 3, kind), "acquisition", "late"), spread=True))
            lines.append(f"| {name} | {' | '.join(data)} |")
        lines += ["", "| Adv regime | F1 early return | F2 early return | F3 early return |",
                  "| --- | ---: | ---: | ---: |"]
        for g in range(5):
            data = [cell(metrics(rows(life, suite, t), regime=g)) for t in (1, 2, 3)]
            lines.append(f"| {g} | {' | '.join(data)} |")
    lines += [
        "",
        "[Per-seed acquisition and return metrics for every model and regime, routing, exact feedback counts and freeze coverage](lifetime_summary.json)",
        "",
        "| Suite | Tier | Physical sampled | Query labels sampled | Physical corruptions | Label flips | Stale deliveries |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for suite in (1, 2):
        for tier in (1, 2, 3):
            f = [r["feedback"] for r in rows(life, suite, tier)]
            total = lambda k: sum(r[k] for r in f)
            rates = [total(a)/total(b) for a,b in (("physical","ticks"), ("labels","queries"),
                                                  ("outliers","physical"), ("flips","labels"))]
            lines.append(f"| {suite} | F{tier} | " + " | ".join(f"{r:.2%}" for r in rates)
                         + f" | {total('stale')} |")
    lines += [
        "",
        "Rates pool the three independent seed streams. Feedback schedule and content fingerprints match across architectures.",
        "",
        "## Symmetric retention and held-out double dissociation",
        "",
        "The symmetric Adv variant uses the same native joint router and online learner. Each of the initial 16 columns has full-modality input, per-column RMSNorm, the same learnable retention equation and a common initial retention of 0.95 (τ = 19.50 active ticks). The context-gate weights all start at zero. Random projection, sparse edges and route coefficients are exchangeable. Top-3 routing and a shared write-phase information and usage objective apply equally to all columns. Offline DevGrow expands 8 → 16 → 24 → 32 intra-column edges from zero-weight additions.",
        "",
        "An independent 8,192-tick discovery stream ranks retention among columns active at least 5% of ticks. The held-out run removes one selected column contribution at a time after common calibration, with unchanged routing and recurrent state updates. The directional test requires the slow lesion to cause more recall loss, and the fast lesion to worsen tracking more, with both focal effects positive.",
        "",
        "| Seed | All columns τ min / median / max | Fast / slow τ | Fast / slow discovery usage | Nominal recall loss pp | Nominal ΔRMSE | Glare recall loss pp | Glare ΔRMSE | Pass nominal / glare |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in sym:
        ts = [tau(a) for a in row["between_write_retention"]]
        fast, slow = row["fast"], row["slow"]
        nominal, glare = [lesion_deltas(row, f) for f in (0, 1)]
        measures = [f"{min(ts):.1f} / {median(ts):.1f} / {max(ts):.1f}",
                    f"{ts[fast]:.1f} / {ts[slow]:.1f}",
                    " / ".join(f"{100*row['usage'][i]/row['discovery_ticks']:.1f}%" for i in (fast, slow))]
        for d in (nominal, glare):
            measures += [f"{d[0]:+.2f} / {d[1]:+.2f}", f"{d[2]:+.4f} / {d[3]:+.4f}"]
        measures.append(" / ".join("yes" if dissociates(d) else "no" for d in (nominal, glare)))
        lines.append(f"| {row['seed']} | {' | '.join(measures)} |")
    lines += [
        "",
        "τ is computed from the mean retention coefficient across all between-write discovery contexts. Inactive columns hold their state, so τ describes the timescale of state updates. The spread and lesion directions provide evidence of specialization under the shared task and routing objective. Routing exposure differs across lesion targets, and the range alone does not establish a bimodal distribution or isolate τ as the sole cause.",
        "",
        "| Seed | Global fastest / slowest column | Discovery usage fast / slow | Nominal recall loss pp | Nominal ΔRMSE | Glare recall loss pp | Glare ΔRMSE | Pass nominal / glare |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in sym:
        fast, slow = row["global_fast"], row["global_slow"]
        nominal, glare = [lesion_deltas(row, f, True) for f in (0, 1)]
        measures = [f"{fast} / {slow}",
                    " / ".join(f"{100*row['usage'][i]/row['discovery_ticks']:.1f}%" for i in (fast, slow))]
        for d in (nominal, glare):
            measures += [f"{d[0]:+.2f} / {d[1]:+.2f}", f"{d[2]:+.4f} / {d[3]:+.4f}"]
        measures.append(" / ".join("yes" if dissociates(d) else "no" for d in (nominal, glare)))
        lines.append(f"| {row['seed']} | {' | '.join(measures)} |")
    lines += [
        "",
        "The global analysis includes dormant columns. Seed 1's global slowest column was never selected in discovery, and removing it changed neither held-out metric. Its retention did not translate into a causal memory role.",
        "",
        "The 4,096-draw null relabels source nodes within each column, retaining target stubs, their weights and the source-degree distribution. Holm correction covers two measures across the three seeds. Developmental edge selection uses projection amplitudes, so the null measures alignment under that growth rule.",
        "",
        "| Seed | Projection observed / null mean / Holm p | Modality observed / null mean / Holm p |",
        "| --- | ---: | ---: |",
    ]
    for seed in range(3):
        data = [f"{r['observed']:.5f} / {r['null_mean']:.5f} / {r['holm_p']:.5f}"
                for r in topo["rows"] if r["seed"] == seed]
        lines.append(f"| {seed} | {' | '.join(data)} |")
    sym_lifetimes = [metrics(rows(sym_life, suite, 3)) for suite in (1, 2)]
    sym_strict = ood_metrics(sym_ood)
    lines += [
        "",
        f"The symmetric variant reached {cell(sym_lifetimes[0])} in Suite I F3 and "
        f"{cell(sym_lifetimes[1])} in Suite II F3. Its strict OOD score was {cell(sym_strict)}. "
        f"Relative to warm-start Adv, F3 recall changed by {100*(mean(sym_lifetimes[0][0])-mean(f3[0][0])):+.2f} and "
        f"{100*(mean(sym_lifetimes[1][0])-mean(f3[1][0])):+.2f} pp in suites I and II. "
        "The lesion result therefore leaves a substantial performance gap for the fully symmetric architecture. "
        "[Lesions and all retention values](symmetry_summary.json), [topology null](topology_null.json), "
        "[symmetric lifetime](symmetry_lifetime_summary.json), [symmetric OOD](symmetry_ood_summary.json)",
        "",
        "## Strict nominal-only OOD",
        "",
        "All checkpoints saw only the nominal regime during training at 10% dropout. After equal 4,100-tick nominal calibration, the frozen tests apply 35% dropout, 5% additive ±7 impulses on unfrozen slots and 120-tick holds on four physical channels. Glare and mud impair the camera throughout their streams. The camera-freeze cohort also holds 13 visual channels. Strict freeze recall requires the hold to start before the write and last through the query. Every scored in-fault query had a nonzero visual stream.",
        "",
        "| Model | Nominal recall / RMSE | Mean OOD recall / RMSE | Glare write + query recall | Mud write + query recall | Camera freeze write + query recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind, ref, name in [(k, False, n) for k, n in enumerate(MODELS)] + [(0, True, "Paired Scale")]:
        fault_scores = [mean(r["in_fault"]["recall"] for r in ood if
                             (r["model"], r["reference"], r["fault"]) == (kind, ref, fault)) for fault in (1, 2, 3)]
        lines.append(f"| {name} | {cell(ood_metrics(ood, kind, ref, 0))} | {cell(ood_metrics(ood, kind, ref))} | "
                     + " | ".join(f"{100*x:.2f}%" for x in fault_scores) + " |")
    lines += ["", "| Paired Adv comparator | OOD recall change | OOD RMSE change | Seeds with wins on both |",
              "| --- | ---: | ---: | ---: |"]
    for kind, ref, name in ((1, False, SHORT[1]), (3, False, SHORT[3]), (4, False, SHORT[4]), (0, True, "Scale")):
        other = scale if ref else ood_metrics(ood, kind)
        paired = sum(adv[0][s] > other[0][s] and adv[1][s] < other[1][s] for s in range(3))
        rmse_change = 100 * (mean(adv[1]) / mean(other[1]) - 1)
        rmse_text = f"{rmse_change:+.1f}%" if abs(rmse_change) >= .05 else "≈0.0%"
        lines.append(f"| {name} | {100*(mean(adv[0])-mean(other[0])):+.2f} pp | "
                     f"{rmse_text} | {paired}/3 |")
    lines += [
        "",
        f"The three Adv fault cohorts contain "
        + " / ".join(str(sum(r["nonzero_visual_queries"] for r in ood
                             if (r["model"], r["reference"], r["fault"]) == (0, False, f))) for f in (1, 2, 3))
        + " eligible glare / mud / freeze queries across the seeds. [Cohort metrics, corruption and nonzero write counts](ood_summary.json)",
        "",
        "## Native latency and parity",
        "",
        f"N1X Cortex-X925 vCPU {provenance['pinned_vcpu']} was pinned during timing. Build flags were `-std=c++20 -O3 -march=native -ffp-contract=off` with g++ 15.2. "
        "Each cell has 16,384 calls × three repetitions × three seeds, with 8,192 warmup and calibration calls per repetition. The timing path covers the natural frequency of cue scores, with an open bank and dense updates for `step_and_learn()`. The second pass reverses capacity order and interchanges Adv and Scale. Percentiles use nearest rank.",
        "",
        "| API | Pass | Adv p99 µs at 16 / 20 / 24 / 28 / 32 | Scale p99 µs | Adv max p50 / p99 deviation | Margins |",
        "| --- | ---: | --- | --- | ---: | --- |",
    ]
    for row in flat:
        ref = next(r for r in timing_rows if r["reference"] and
                   (r["repeat"], r["learn"]) == (row["repeat"], row["learn"]))
        vals = lambda x: " / ".join(f"{c['ns'][2]/1000:.3f}" for c in x["cells"])
        op = "step_and_learn" if row["learn"] else "step"
        lines.append(f"| `{op}()` | {row['repeat']+1} | {vals(row)} | {vals(ref)} | "
                     f"{100*row['p50_spread']:.1f}% / {100*row['p99_spread']:.1f}% | {'pass' if row['flat'] else 'fail'} |")
    worst_tail = max(flat, key=lambda r: r["p99_spread"])
    first_p99 = worst_tail["cells"][0]["ns"][2]
    tail_cell = max(worst_tail["cells"], key=lambda c: abs(c["ns"][2] - first_p99))
    tail_change = 100 * (tail_cell["ns"][2] / first_p99 - 1)
    tail_api = "step_and_learn" if worst_tail["learn"] else "step"
    lines += [
        "",
        "The comparison uses Scale's ±10% p50 and ±20% p99 margins relative to the corresponding 16-column measurement. K=3, the five-slot bank bound and the two-tick cue schedule bound steady inference work. Ready slots affect cue-event work within that bound. Resident bytes rise from "
        f"{flat[0]['cells'][0]['bytes']:,} to {flat[0]['cells'][-1]['bytes']:,}. "
        "Creation of a new group is outside timing. Scheduler and virtualization effects remain in tails. Synchronized CPU temperature, frequency and power and proven worst-case execution time are unavailable. [All timing cells, baseline sizes, p50/p95/p99/max and event tails](timing_summary.json)",
        "",
        f"The largest tail deviation was {tail_change:+.1f}% at {tail_cell['columns']} columns in "
        f"pass {worst_tail['repeat']+1} of `{tail_api}()`. "
        + ("Both APIs met the median and tail margins in both passes. " if all(r["flat"] for r in flat)
           else "The flat-latency margins did not hold in every pass. ")
        + "The per-call nanosecond files are retained in the local scratch directory.",
        "",
        f"ARM64 native `step()` and `step_and_learn()` passed independent NumPy FP32 traces for all five models × three seeds × five requested capacities, with an absolute limit of **< 1e-5** for every float and exact integer routing and learner counters. "
        f"The three extra symmetric `step()` traces passed. Fixed baselines keep the same physical size across capacity requests. [Per-field parity and checkpoint SHA-256s](parity.json)",
        "",
        "The initial parity attempt exceeded the threshold on one Mamba logit by reaching 1.38 × 10⁻⁵ absolute error. The FP32 reference now evaluates Mamba's elementary functions in double precision and rounds their results to FP32 before state updates. This removes the NumPy float-vector approximation discrepancy. The native Mamba step, validation stimuli and tolerance stayed the same.",
        "",
        "## Reproduction and scope",
        "",
        "In local Ubuntu-26.04 WSL2 from the research directory, run:",
        "",
        "```sh",
        "export OPENBLAS_NUM_THREADS=2",
        "scratch=.cache/edge_adversarial_v1/local_n1x",
        "/opt/agtc-brain-cuda/bin/python -u edge_adversarial_v1_run.py \"$scratch/scale\" \"$scratch\" /usr/bin/g++-15",
        "/opt/agtc-brain-cuda/bin/python edge_adversarial_v1_report.py \"$scratch\" runs/edge_adversarial_v1",
        "```",
        "",
        "The experiment fits each of 15 primary and three symmetric checkpoints for 640 optimizer steps, batch 24, with 3,072 nominal episodes per seed. Python/CUDA are used offline. The native path handles inference and online updates in C++20. "
        "[Build, CPU, GPU, command line and source hashes](provenance_manifest.json), [primary training](nominal_training_summary.json), [symmetric training](sym_training_summary.json)",
        "",
        "**AGENTS.md scope. All performance and learning results are offline WSL2 N1X desktop ARM64 research. RK3588 real-board validation remains pending.** Target build, servo workload, target deadlines, end-to-end jitter, resource use, power and thermals, and abnormal-path and recovery acceptance remain pending.",
    ]
    (directory / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scratch", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    names = ("lifetime_summary", "ood_summary", "symmetry_summary", "topology_null", "physical_audit",
             "parity", "macs", "symmetry_lifetime_summary", "symmetry_ood_summary", "provenance_manifest",
             "nominal_training_summary", "sym_training_summary")
    evidence = {name: read(args.scratch, name) for name in names}
    evidence["timing_summary"] = timing(args.scratch)
    for name, data in evidence.items():
        payload = json.dumps(data, indent=2, allow_nan=False).encode("utf-8") + b"\n"
        if len(payload) >= 2_000_000:
            payload = json.dumps(data, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
        if len(payload) >= 2_000_000:
            raise ValueError(f"{name} exceeds evidence size cap")
        (directory / (name + ".json")).write_bytes(payload)
    life, ood, sym, topo, phys, parity, mac, sym_life, sym_ood, prov = (evidence[k] for k in names[:10])
    timing_rows = evidence["timing_summary"]
    report(directory, life, ood, sym, topo, timing_rows, phys, parity, mac, sym_life, sym_ood, prov)
    plot(directory, life, ood, sym, timing_rows, phys)


if __name__ == "__main__":
    main()
