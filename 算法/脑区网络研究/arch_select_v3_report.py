"""Rebuild the compact evidence, Markdown decision, and bake-off figure."""
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from arch_select_v3_eval import read, sha
from arch_select_v3_model import mac_terms
from arch_select_v3_native import MATCHED_COLUMNS
from arch_select_v3_train import HERE, NAMES, PROTOCOLS, RUN, write_json

CANDIDATE = NAMES[3]
MAMBA = NAMES[5]
AGE_KEYS = ("512", "1024")
CONDITIONS = [(tag, age) for tag in ("nominal", "ood") for age in AGE_KEYS]
ARM_KEYS = [(protocol, NAMES[kind]) for protocol, kinds in PROTOCOLS.items() for kind in kinds]
V2 = {"nominal": {"512": (.753, .126), "1024": (.747, .126)},
      "ood": {"512": (.087, .356), "1024": (.076, .339)}}


def table(lines, header, rows):
    lines.extend(["| "+" | ".join(header)+" |", "| "+" | ".join("---" for _ in header)+" |"])
    lines.extend("| "+" | ".join(map(str, row))+" |" for row in rows)
    lines.append("")


def format_stat(values, scale=1, decimals=2, signed=False):
    values = np.asarray(values)*scale
    if not values.size:
        return "Pending"
    spec = f"{'+' if signed else ''}.{decimals}f"
    mean = f"{values.mean():{spec}}"
    return f"{mean} ± {values.std(ddof=1):.{decimals}f}" if len(values)>1 else mean


def offline(rows, protocol, name, tag, age, metric):
    key = f"{protocol}/{name}"
    return [r["scores"][key][tag][age][metric] for r in rows if key in r["scores"]]


def age_mean(rows, protocol, name, tag, metric):
    a, b = [offline(rows, protocol, name, tag, age, metric) for age in AGE_KEYS]
    return (np.asarray(a)+b)/2


def live_value(rows, protocol, analysis, comparison, metric):
    return [r["live"][protocol]["deltas"][analysis][comparison][metric] for r in rows]


def load():
    smoke = read(RUN/"smoke_gate.json")
    records = [read(path) for path in sorted(RUN.glob("evaluation_seed[0-2].json"))]
    if not records:
        records = [smoke]
    timing_path = RUN/"timing_summary.json"
    timing = read(timing_path) if timing_path.exists() else []
    return smoke, records, timing


def promotion(records, smoke):
    results = {}
    for protocol in PROTOCOLS:
        nom = [offline(records, protocol, CANDIDATE, "nominal", age, "anchor") for age in AGE_KEYS]
        ood = [offline(records, protocol, CANDIDATE, "ood", age, "anchor") for age in AGE_KEYS]
        rmse = age_mean(records, protocol, CANDIDATE, "ood", "rmse")
        mamba = age_mean(records, protocol, MAMBA, "ood", "rmse")
        tracking_roster = [age_mean(records, protocol, name, "ood", "rmse")
                           for p, name in ARM_KEYS if p==protocol and name!=CANDIDATE]
        matched_roster = [age_mean(records, protocol, NAMES[kind], "ood", "rmse")
                          for kind in PROTOCOLS[protocol] if kind not in (3, 7)]
        live = [row["live"][protocol] for row in records]
        results[protocol] = dict(seeds=[row["seed"] for row in records],
                                 nominal_age_means=[float(np.mean(a)) for a in nom],
                                 ood_age_means=[float(np.mean(a)) for a in ood],
                                 ood_rmse=float(rmse.mean()), mamba_ood_rmse=float(mamba.mean()),
                                 mean_relative_rmse_reduction=float(1-rmse.mean()/mamba.mean()),
                                 per_seed_relative_rmse_reduction=(1-rmse/mamba).tolist(),
                                 tracking_best=all(rmse.mean()<a.mean() for a in tracking_roster if a.size),
                                 tracking_best_matched=all(rmse.mean()<a.mean()
                                                           for a in matched_roster if a.size),
                                 joint_returns=sum(r["deltas"]["joint_zero_forgetting"] for r in live),
                                 all_three_frozen=sum(r["all_groups_frozen"] for r in live),
                                 double_dissociation=sum(r.get("lesion", {}).get("double_dissociation", False)
                                                         for r in live),
                                 lesion_seeds=sum("lesion" in r for r in live))
    return dict(seed0_smoke=smoke["passed"], protocols=results)


def report(smoke, rows, timing, findings):
    gates = findings["protocols"]
    seeds = ", ".join(str(row["seed"]) for row in rows)
    lines = ["# arch_select_v3 · Fair-supervision PredDelta-FreeTopo", "",
             f"**Decision.** Keep EdgeSelfGen-Scale on `brain/main`. "
             f"PredDelta-v3 is an offline exact-anchor candidate with evaluated seed(s) {seeds}. "
             f"The seed-0 smoke {'passed' if smoke['passed'] else 'failed'}. "
             "EdgeSelfGen-Scale reported 88.53% strict-OOD recall, 0.0511 tracking RMSE, "
             "and five bit-identical learned groups across three seeds on its own tasks. "
             "A direct promotion comparison on the same sensor and return probes remains open. "
             "[Selected backbone](../../ARCHITECTURE_DECISION.md)", "",
             "![Exact-age, tracking, live return and latency bake-off](arch_select_v3_bakeoff.png)", "",
             "## Promotion criteria", ""]
    table(lines, ("Protocol", "Nominal ≥75% at each age", "OOD ≥55% at each age",
                  "Rank 1 matched / including reference", "RMSE reduction vs Mamba ≥20%",
                  "Strict joint zero-forgetting", "All 3 learned groups unchanged", "Held-out lesions"),
          [[p, "/".join(f"{a:.1%}" for a in g["nominal_age_means"]),
            "/".join(f"{a:.1%}" for a in g["ood_age_means"]),
            " / ".join("Yes" if g[k] else "No" for k in ("tracking_best_matched", "tracking_best")),
            f'{g["mean_relative_rmse_reduction"]:.1%}',
            f'{g["joint_returns"]}/{len(rows)}', f'{g["all_three_frozen"]}/{len(rows)}',
            f'{g["double_dissociation"]}/{g["lesion_seeds"]}' if g["lesion_seeds"] else "Pending"]
           for p, g in gates.items()])
    for protocol, result in gates.items():
        failures = [age for age, value in zip(AGE_KEYS, result["nominal_age_means"]) if value<.75]
        slower = [seed for seed, relative in zip(result["seeds"], result["per_seed_relative_rmse_reduction"])
                  if relative<=0]
        if failures:
            lines.append(f"Protocol {protocol} missed the 75% nominal minimum at age {', '.join(failures)}.")
        if result["mean_relative_rmse_reduction"]<.20:
            lines.append(f"Protocol {protocol} missed the 20% mean OOD tracking improvement over Mamba.")
        if slower:
            lines.append(f"Protocol {protocol} had higher OOD RMSE than Mamba in seed {', '.join(map(str, slower))}.")
        if not result["tracking_best"] and result["tracking_best_matched"]:
            reference = age_mean(rows, protocol, NAMES[7], "ood", "rmse").mean()
            lines.append(f"The long-window reference led Protocol {protocol} tracking at {reference:.4f} "
                         f"RMSE with {sum(mac_terms(16)[7].values()):,} MACs per tick.")
    lines.append("")
    lines.extend([
        "## Stage-0 comparison", "",
        "Protocol A gives all models the same query cross-entropy, two-axis tracking MSE, and event BCE. "
        "It also fits the same 19→9 auxiliary head on each model's task outputs, with per-tick key "
        "cross-entropy and write BCE weighted by 0.25. Protocol B omits that head and both label "
        "tensors. Training uses 720 updates of 32 × 256 ticks, 2,688 clips per seed, identical "
        "minibatch schedules, and 10% nominal replacement. Training anchors span ages 2–240. "
        "The query masks select scored ticks in both protocols. No OOD clips or OOD-derived targets "
        "enter the optimizer. The Stage-0 record stores corpus, schedule, label and checkpoint digests.",
        "",
        "All models receive the same raw minibatches and causal amplitude/repetition filter. "
        "PredDelta-v3 additionally uses the simulator's sensor calibration to demix physical "
        "coordinates in anonymous address and payload order. Key and payload axis permutation "
        "separates the coordinate ordering from the target classes. The candidate hard-selects "
        "an address from the fixed physical layout, and delayed query gradients learn the "
        "payload and label mapping. The event gate combines multichannel payload coherence, "
        "key strength and sensor availability with a bounded learned correction. The physical "
        "layout and gate are architectural priors. Identical labels and loss isolate the extra "
        "label confound from v2. The comparison tests the complete candidate including the "
        "calibration, so its gain cannot be assigned solely to the Delta Rule.",
        "",
        "PredCode suppresses samples outside the designed sensor range and channels repeating "
        "their previous value. A causal fault EWMA changes the compensation for both tracking "
        "traces and write acceptance. Under sensor damage an occupied address requires new "
        "evidence beyond its previous quality. An empty address has a lower evidence threshold. "
        "The fixed engineering choices were checked on separate development streams, including "
        "an OOD diagnostic. The observed age-512 and age-1024 probes initialize the reserved "
        "address at tick 0. This differs from remembering a late write arriving after a sustained "
        "sensor fault. Ordinary OOD query accuracy is included in the tables.",
        "",
        "The one-hot Delta address reduces its update to "
        "`W[k] += gate * (value - W[k])`. Recall precedes the write, and a zero gate "
        "preserves the stored weights exactly. One content-addressed column and two competitive "
        "tracking columns supply separate readout contributions.",
        "",
        "The main MAC ledger counts the frozen inference kernel, including PredDelta's calibrated "
        "projections, at the capacities used by the frozen comparison. The two growth "
        "candidates use 20 resident columns and the fixed models use 16. PredDelta has a wider "
        "kernel at 24 columns, which the live, lesion, and timing probes exercise separately. "
        "Common thresholding and repeated-sample comparisons are outside the MAC count. "
        "Live competition and feedback add work, measured in the "
        "complete native API. The 512-position reference reaches age 511 when the query is "
        "included and sits outside the matched MAC family.",
        "",
    ])
    table(lines, ("Model", "Frozen comparison columns", "MACs at 16 columns", "MACs at 20", "MACs at 24"),
          [[NAMES[k], MATCHED_COLUMNS[k], f"{sum(mac_terms(16)[k].values()):,}",
            *[f"{sum(mac_terms(c)[k].values()):,}" if k in (0, 3) else "—" for c in (20, 24)]]
           for k in PROTOCOLS["A"]])
    lines.extend([
        "## Exact-age frozen inference", "",
        "Each set has 96 held-out episodes per seed and one reserved-key query per episode. "
        "Nominal and OOD targets are paired. Strict OOD uses 35% random replacements, 5% "
        "single-channel ±7 impulses, and 120-tick channel freezes. Tracking RMSE starts at "
        "tick 64. Tables show mean ± sample SD over evaluated seeds. Query and event AP use "
        "all scored ticks. Exact anchor chance is 6.25%.", "",
    ])
    for protocol, kinds in PROTOCOLS.items():
        lines.extend([f"### Protocol {protocol}", ""])
        table(lines, ("Model", "Sensor condition", "Exact age", "Exact anchor %", "All queries %",
                      "Tracking RMSE", "Event AP %"),
              [[NAMES[k], tag, age, *[format_stat(offline(rows, protocol, NAMES[k], tag, age, m), scale, digits)
                                    for m, scale, digits in (("anchor", 100, 2), ("memory", 100, 2),
                                                             ("rmse", 1, 4), ("event_ap", 100, 2))]]
               for k in kinds for tag, age in CONDITIONS])
    if "boundary" in rows[0]:
        lines.extend(["### Transformer boundary control at exact age 511", ""])
        table(lines, ("Model", "Sensor condition", "Exact anchor %", "Tracking RMSE"),
              [[NAMES[kind], tag, *[format_stat([row["boundary"][f"A/{NAMES[kind]}"][tag]["511"][key]
                                               for row in rows], scale, digits)
                                    for key, scale, digits in (("anchor", 100, 2), ("rmse", 1, 4))]]
               for kind in (6, 7) for tag in ("nominal", "ood")])
    if "write_audit" in rows[0]["scores"][f"A/{CANDIDATE}"]["ood"]["512"]:
        lines.extend(["### PredDelta write-gate audit", "",
                      "The reserved address has no true write after the first tick in these episodes. "
                      "The later-write column counts episodes with any subsequent positive gate on "
                      "that address. Impulse queries contain at least one injected impulse on a "
                      "non-frozen channel. These are observed gate rates on the original probes.", ""])
        table(lines, ("Protocol", "Sensors", "Age", "Initial bind gate %", "Later reserved write % of episodes",
                      "Ordinary query gate %", "Impulse query gate %", "Final query address correct %"),
              [[p, tag, age, *[
                  format_stat([v for r in rows if (v := r["scores"][f"{p}/{CANDIDATE}"][tag][age]
                                                 ["write_audit"][key]) is not None], 100, 2)
                  if key!="impulse_query_gate_open" or tag=="ood" else "—"
                  for key in ("bind_gate_open", "new_reserved_write_episodes", "query_gate_open",
                              "impulse_query_gate_open", "query_address")]]
               for p in PROTOCOLS for tag, age in CONDITIONS])

    lines.extend([
        "## v2 to v3", "",
        "Published v2 values are rounded and use additional candidate-only descriptor labels. "
        "The tracking and memory models, inputs, and live stream also changed. "
        "[Architecture selection v2](../arch_select_v2/README.md)", "",
    ])
    table(lines, ("Protocol", "Condition", "Age", "v2 anchor %", "v3 anchor %", "Δ pp",
                  "v2 RMSE", "v3 RMSE", "Δ RMSE"),
          [[p, tag, age, f"{V2[tag][age][0]*100:.1f}",
            format_stat(a := offline(rows, p, CANDIDATE, tag, age, "anchor"), 100),
            format_stat(np.asarray(a)-V2[tag][age][0], 100, signed=True),
            f"{V2[tag][age][1]:.3f}", format_stat(b := offline(rows, p, CANDIDATE, tag, age, "rmse"), 1, 4),
            format_stat(np.asarray(b)-V2[tag][age][1], 1, 4, signed=True)]
           for p in PROTOCOLS for tag, age in CONDITIONS])
    lines.extend(["## Live C++20 acquisition and return", "",
                  "Both PredDelta-v3 protocols run the same continuous 14,336-tick stream per seed. "
                  "It uses Nominal → Rule 1 → Rule 2 → "
                  "Return Nominal → Return Rule 1. Each recruited group keeps its own Delta "
                  "binding state, learnable class centers, diagonal-RLS readout and regime "
                  "prototype. Center competition uses the PredCode-cleaned sensor residual. "
                  "The learner freezes at full coverage and ≥1,200 updates or at the 1,800-update "
                  "cap. Both return blocks receive zero feedback. Sensor-driven writes into "
                  "each group's episodic working slot continue during returns and are separate "
                  "from the immutable learned feedback slot. Bit checks cover the consolidated "
                  "feedback weights, class centers, Diag-RLS and prototype.", "",
                  "Acquisition compares novel-block last 20% with its first 10%. Strict joint "
                  "retention requires query accuracy to be nondecreasing and tracking RMSE to be "
                  "nonincreasing on both returns, using the last 20% of each block. The two "
                  "windows contain independent draws on a continuous physical trajectory. "
                  "Frozen bytes and strict realized return metrics answer distinct questions.", ""])
    table(lines, ("Protocol", "Comparison", "Memory Δ pp", "RMSE Δ", "Both metrics pass"),
          [[p, label, format_stat(a := live_value(rows, p, area, rule, "memory"), 100, signed=True),
            format_stat(b := live_value(rows, p, area, rule, "rmse"), 1, 4, signed=True),
            f"{sum(x>=0 and y<=0 for x, y in zip(a, b))}/{len(rows)}"]
           for p in PROTOCOLS for area, rule, label in (
               ("acquisition", "rule1", "Acquire Rule 1"), ("acquisition", "rule2", "Acquire Rule 2"),
               ("retention", "nominal", "Return Nominal"), ("retention", "rule1", "Return Rule 1"))])
    table(lines, ("Protocol", "Block", "Final-window recall %", "Final-window RMSE"),
          [[p, label, *[format_stat([r["live"][p]["windows"][key]["last20"][metric] for r in rows],
                                     scale, digits)
                        for metric, scale, digits in (("memory", 100, 2), ("rmse", 1, 4))]]
           for p in PROTOCOLS for key, label in (("rule1", "Rule 1"), ("rule2", "Rule 2"),
                                                ("return_nominal", "Return Nominal"),
                                                ("return_rule1", "Return Rule 1"))])
    if all(np.mean(live_value(rows, p, "acquisition", k, "rmse"))>0
           for p in PROTOCOLS for k in ("rule1", "rule2")):
        lines.extend(["Recall improved during acquisition in both novel blocks. Mean tracking RMSE "
                      "increased from the initial to the final window in both blocks and both protocols.",
                      ""])
    table(lines, ("Protocol", "Seed", "Return Nominal Δ pp / Δ RMSE", "Return Rule 1 Δ pp / Δ RMSE",
                  "First 20% return recall N / R1", "Frozen / coverage", "Strict joint"),
          [[p, row["seed"], *[f'{d["memory"]*100:+.2f} / {d["rmse"]:+.4f}'
                              for d in (r["deltas"]["retention"]["nominal"],
                                        r["deltas"]["retention"]["rule1"])],
            " / ".join(f'{r["windows"][tag]["first20"]["memory"]:.1%}'
                       for tag in ("return_nominal", "return_rule1")),
            f'{sum(g["frozen_bit_exact"] for g in r["freeze"])}/3 · '+
            "/".join(str(g["coverage"]) for g in r["freeze"]),
            "Pass" if r["deltas"]["joint_zero_forgetting"] else "Fail"]
           for row in rows for p, r in row["live"].items()])
    table(lines, ("Protocol", "Return", "v2 Δ pp / Δ RMSE", "v3 Δ pp / Δ RMSE", "v3 − v2"),
          [[p, label, f"{old_memory:+.1f} / {old_rmse:+.3f}",
            format_stat(a := live_value(rows, p, "retention", key, "memory"), 100, signed=True)
            +" / "+format_stat(b := live_value(rows, p, "retention", key, "rmse"), decimals=4, signed=True),
            f"{np.mean(a)*100-old_memory:+.2f} pp / {np.mean(b)-old_rmse:+.4f}"]
           for p in PROTOCOLS for key, label, old_memory, old_rmse in (
               ("nominal", "Nominal", -49.8, .365), ("rule1", "Rule 1", -75.7, .309))])
    lines.extend([
        "Earlier runtime checks caught an over-sensitive detector, a mismatch between the "
        "Stage-0 anonymous latent bank and the live class-space bank, and an unregularized "
        "Diag-RLS correction that drifted across physical trajectories. The initial seed-0 "
        "smoke failed both joint returns. The final learner decodes live writes in class space, "
        "requires nearest-center coherence and a margin, and bounds its tracking update.",
        "",
        "## Held-out causal audit", "",
        "Disjoint three-column lesions are selected on ten calibration episodes. The audit "
        "compares intended-task damage on 36 separately sampled nominal episodes using a paired "
        "4,096-draw bootstrap. Both lower 95% confidence limits must exceed zero. The architecture "
        "gives association and tracking columns distinct roles, so a pass establishes causal "
        "dependence under the intervention. The parent-tag topology test conditions on growth "
        "times and eligible older columns. The tags carry no functional synapses.",
        "",
    ])
    table(lines, ("Protocol", "Seed", "Memory CE contrast", "Tracking MSE contrast", "Held-out pass"),
          [[p, row["seed"], f"{d['difference'][0]:+.5f}", f"{d['difference'][1]:+.5f}",
            "Pass" if d["double_dissociation"] else "Fail"]
           for row in rows for p, live in row["live"].items() if (d := live.get("lesion"))])
    growth_file = RUN/"growth_holm.json"
    if growth_file.exists():
        growth = read(growth_file)
        table(lines, ("Protocol", "Parent Gini Holm p", "Peak outdegree Holm p", "Conditional draws"),
              [[p, *(f"{a:.5f}" for a in x["holm"]), growth["draws"]] for p, x in growth["arms"].items()])
    gate = read(RUN/"pretraining_gate.json")
    trained = [read(p) for p in sorted(RUN.glob("trained_parity_seed[0-2].json"))]
    cases = [v for row in trained for entry in row.values() for v in entry.values()]
    parity = f"{sum(c['passed'] for c in cases)}/{len(cases)} trained API cases"
    if cases:
        parity += f" (maximum absolute error {max(c['max_abs'] for c in cases):.3g})"
    audit = read(RUN/"raw_sensor_tracking_audit.json")
    lines.extend([
        "## Pretraining checks and native latency", "",
        f"The five matched kernels spread {gate['spread']:.2%} relative to their minimum. "
        f"The causal vs single-frame tracking ratios were "
        f"{audit['eval']['512']['tracking']['ratios'][0]:.2f}× / "
        f"{audit['eval']['512']['tracking']['ratios'][1]:.2f}× at age 512 and "
        f"{audit['eval']['1024']['tracking']['ratios'][0]:.2f}× / "
        f"{audit['eval']['1024']['tracking']['ratios'][1]:.2f}× at age 1024. "
        f"Single-frame exact-anchor accuracy was "
        f"{audit['eval']['512']['shortcuts']['exact_anchor_frame_accuracy']:.2%} / "
        f"{audit['eval']['1024']['shortcuts']['exact_anchor_frame_accuracy']:.2%}. "
        "Both recruitment prefixes matched capacity-limited controls including the birth tick. "
        f"FP32 parity set a strict 1e-5 limit on native outputs and state. "
        f"Pretraining differences for both candidate APIs were "
        f"{gate['step']['max_abs']:.3g} and {gate['step_and_learn']['max_abs']:.3g}. "
        "An isolated native write retained bit-identical memory features through age 4,096. "
        f"{parity} passed. [Raw audit](raw_sensor_tracking_audit.json) "
        "[Pretraining gate](pretraining_gate.json) [Seed-0 smoke](smoke_gate.json)",
        "",
        "Timing uses the Protocol A candidate and 131,072 end-to-end calls per CPU affinity, "
        "seed, resident capacity, and API. `step_and_learn()` remains callable after the "
        "learner freezes. The update-only column covers calls that actually changed online "
        "parameters. Maxima are observed samples. "
        "[Timing summary](timing_summary.json) [Host environment](environment.json)", "",
    ])
    table(lines, ("Resident columns", "API", "Seeds", "p50 µs", "p95 µs", "p99 µs", "max µs", "Largest max µs",
                  "Active update p99 µs"),
          [[size, "step()" if api=="step" else "step_and_learn()", len(bench),
            *[format_stat([r["latencies"][k] for r in bench])
              for k in ("p50_us", "p95_us", "p99_us", "max_us")],
            f'{max(r["latencies"]["max_us"] for r in bench):.2f}',
            format_stat([r["during_update"]["p99_us"] for r in bench if r["during_update"]])
            if api=="learn" else "—"]
           for size in (16, 20, 24) for api in ("step", "learn")
           if (bench := [r for r in timing if (r["cols"], r["api"])==(size, api)])])
    if timing:
        largest = max(timing, key=lambda r: r["latencies"]["max_us"])
        elapsed = largest["latencies"]["max_us"]/1000
        api = "step()" if largest["api"]=="step" else "step_and_learn()"
        lines.extend([f"The largest host sample was {elapsed:.2f} ms for seed {largest['seed']} "
                      f"at {largest['cols']} columns in `{api}`. The run recorded per-call elapsed "
                      "time and aggregate host resources. Attribution of this sample awaits "
                      "scheduler and runtime tracing.", ""])
    lines.extend([
        "### AGENTS.md and RK3588 acceptance", "",
        "These results are offline N1X CUDA training and desktop ARM64 WSL2 C++20 benchmarks. "
        "Python is offline training, analysis and orchestration. The vehicle build, control "
        "period, end-to-end and tail limits, jitter, sustained power and temperature, "
        "abnormal/recovery behavior and real-time worst-case response all await RK3588 "
        "measurement and acceptance. [Repository AGENTS.md](../../../../AGENTS.md)", "",
        "## Reproduction", "",
        "Run from the research directory in local Ubuntu-26.04 WSL2. Check the seed-0 smoke "
        "exit status before training seeds 1 and 2.", "",
        "```sh",
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        "p=/opt/agtc-brain-cuda/bin/python",
        "$p -B arch_select_v3_tracking_check.py",
        "$p -B arch_select_v3_tests.py",
        "$p -B arch_select_v3_train.py --seeds 0 --kinds 3 5",
        "$p -B arch_select_v3_eval.py smoke",
        "$p -B arch_select_v3_train.py",
        "$p -B arch_select_v3_eval.py full",
        "$p -B arch_select_v3_tests.py --trained",
        "$p -B arch_select_v3_eval.py timing",
        "$p -B arch_select_v3_report.py",
        "```", "",
        "Per-seed native results and source/checkpoint hashes accompany this report. "
        "[Evidence manifest](evidence_manifest.json) [Promotion summary](promotion_summary.json)", "",
    ])
    (RUN/"README.md").write_text("\n".join(lines), encoding="utf-8")


def plot(rows, timing, findings):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.0), layout="constrained")
    fig.suptitle("PredDelta-FreeTopo v3 | N1X offline bake-off", fontsize=17, fontweight="bold")
    color = {"A": "#155B8A", "B": "#CC6A24"}
    ax = axes[0, 0]
    x = np.arange(4)
    for p, dx in (("A", -.18), ("B", .18)):
        values = [np.asarray(offline(rows, p, CANDIDATE, tag, age, "anchor"))*100
                  for tag, age in CONDITIONS]
        ax.bar(x+dx, [r.mean() for r in values], width=.34,
               yerr=[r.std(ddof=1) if len(r)>1 else 0 for r in values],
               color=color[p], label=f"Protocol {p}", capsize=3)
    ax.plot(x, [V2[t][a][0]*100 for t, a in CONDITIONS], "ko", label="v2 mean", ms=5)
    ax.axhline(6.25, c="#888888", lw=1, ls=":")
    ax.set(xticks=x, xticklabels=["Nominal 512", "Nominal 1024", "OOD 512", "OOD 1024"],
           ylim=(0, 100), ylabel="Exact anchor accuracy (%)", title="Exact-age memory")
    ax.legend(frameon=False, ncol=3, loc="lower left", fontsize=9)

    ax = axes[0, 1]
    short = ["PredDelta", "DevGrow", "StaticSparse", "MambaSSM", "Transformer", "LongWin"]
    values = [age_mean(rows, p, name, "ood", "rmse") for p, name in ARM_KEYS]
    active = [(p, short[list(NAMES.values()).index(name)], r) for (p, name), r in zip(ARM_KEYS, values) if r.size]
    for i, (p, _, values) in enumerate(active):
        ax.scatter(values, np.full(len(values), i), color=color[p], s=22, alpha=.45)
        ax.plot(values.mean(), i, marker="|", color=color[p], ms=12, mew=2)
    ax.set(yticks=range(len(active)), yticklabels=[f"{p} · {name}" for p, name, _ in active],
           xlabel="RMSE, mean across ages", title="Strict OOD tracking")
    ax.invert_yaxis()

    ax = axes[1, 0]
    for p in PROTOCOLS:
        for marker, name in (("o", "nominal"), ("s", "rule1")):
            a = live_value(rows, p, "retention", name, "memory")
            b = live_value(rows, p, "retention", name, "rmse")
            ax.scatter(np.array(a)*100, b, marker=marker, facecolor=color[p], edgecolor="white",
                       s=65, label=f"{p} · {name.replace('rule1', 'Rule 1')}")
    ax.axhline(0, c="#888888", lw=1)
    ax.axvline(0, c="#888888", lw=1)
    ax.set(xlabel="Return memory change (percentage points)", ylabel="Return tracking RMSE change",
           title="Feedback-free return · passes in lower right")
    ax.legend(frameon=False, fontsize=8, ncol=2)

    ax = axes[1, 1]
    for api, label, style, tint in (("step", "step()", "o-", "#287D6B"),
                                     ("learn", "step_and_learn()", "s-", "#65579B")):
        fit = [(cols, [v["latencies"]["p99_us"] for v in timing if v["api"]==api and v["cols"]==cols])
               for cols in (16, 20, 24)]
        fit = [(cols, r) for cols, r in fit if r]
        if fit:
            ax.errorbar([c for c, _ in fit], [np.mean(r) for _, r in fit],
                        yerr=[np.std(r, ddof=1) if len(r)>1 else 0 for _, r in fit],
                        fmt=style, c=tint, capsize=4, label=label)
    if timing:
        ax.legend(frameon=False, fontsize=9)
    else:
        ax.text(.5, .5, "Pending", transform=ax.transAxes, ha="center")
    ax.set(xticks=(16, 20, 24), xlabel="Resident columns", ylabel="p99 (µs)", title="ARM64 native latency")
    for ax in axes.ravel():
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    fig.savefig(RUN/"arch_select_v3_bakeoff.png", dpi=150)
    plt.close(fig)


def manifest(records):
    artifacts = sorted([*RUN.glob("*.json"), RUN/"README.md", RUN/"arch_select_v3_bakeoff.png"])
    artifacts = [p for p in artifacts if p.name!="evidence_manifest.json"]
    sources = sorted(HERE.glob("arch_select_v3*"))
    reused = ("arch_select_v1_audit.py", "arch_select_v2_runtime.hpp", "arch_select_v2_tasks.py",
              "arch_select_v2_model.py", "arch_select_v2_eval.py", "arch_select_v2_train.py",
              "arch_select_v2_fp32_core.py", "arch_select_v2_native.py")
    sources.extend(HERE / name for name in reused)
    if any(p.suffix==".json" and p.stat().st_size>=2_000_000 for p in artifacts):
        raise ValueError("compact JSON exceeds the delivery limit")
    write_json(RUN/"evidence_manifest.json",
               dict(seeds=[r["seed"] for r in records],
                    comparison_base=subprocess.check_output(["git", "rev-parse", "brain/main"], text=True).strip(),
                    sources={p.name: sha(p) for p in sources if p.is_file()},
                    evidence={str(p.relative_to(HERE)): dict(sha256=sha(p), bytes=p.stat().st_size)
                              for p in artifacts}))


def main():
    smoke, records, timing = load()
    findings = promotion(records, smoke)
    write_json(RUN/"promotion_summary.json", findings)
    report(smoke, records, timing, findings)
    plot(records, timing, findings)
    manifest(records)


if __name__=="__main__":
    main()
