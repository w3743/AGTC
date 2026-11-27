"""Summarize completed v2 native probes and keep incomplete gates visible."""
import argparse
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from arch_select_v2_eval import (
    AGES, BENCH_MODES, CANDIDATES, LIVE_CONTROLS, LIVE_MODES, read, sha256, write_json,
)
from arch_select_v2_model import KINDS, NAMES, REF, mac_terms
from arch_select_v2_native import HERE, RUN
from arch_select_v2_tasks import BLOCKS
from arch_select_v2_train import path_for

SEEDS = (0, 1, 2)
V1_RUN = HERE / "runs" / "arch_select_v1"
V1_NAMES = {3: "C3_FastWeight_DeltaCols", **{kind: NAMES[kind] for kind in KINDS if kind != 3}}
BASELINES = (4, 5, 6)
METRICS = ("memory", "anchor", "rmse", "event_ap")
LIVE_METRICS = ("memory", "rmse", "event_ap", "memory_ce")
WINDOWS = (("acquisition", "rule1"), ("acquisition", "rule2"),
           ("retention", "nominal"), ("retention", "rule1"))
SPECS = ((100, 1), (100, 1), (1, 3), (100, 1))
TIMING_COLS = ("p50", "p95", "p99", "max")


def present(path):
    return read(path) if path.is_file() else None


def rows_for(kinds):
    data = {}
    for kind in kinds:
        data[kind] = {}
        for seed in SEEDS:
            root = path_for(seed, kind)
            row = {key: present(root / f"{key}.json") for key in ("stage0", "offline", "live", "timing", "window_edge")}
            data[kind][seed] = row
    return data


def values(rows, area, *keys):
    result = {}
    for seed, row in rows.items():
        node = row[area]
        for key in keys:
            node = node.get(key) if node is not None else None
        if node is not None:
            result[seed] = node
    return result


def stats(data):
    a = np.array(list(data.values()), dtype=float)
    return dict(values_by_seed=data, n=len(a), mean=float(a.mean()) if len(a) else None,
                sample_sd=float(a.std(ddof=1)) if len(a) >= 2 else None)


def stat(data, scale=1, digits=2, signed=False):
    if not data:
        return "—"
    result = stats(data)
    modifier = "+" if signed else ""
    mean = f"{result['mean']*scale:{modifier}.{digits}f}"
    sd = result["sample_sd"]
    if sd is None:
        return f"{mean} (n=1)"
    return f"{mean} ± {sd*scale:.{digits}f}" + (f" (n={len(data)})" if len(data) != 3 else "")


def matched(a, b):
    return {seed: value-b[seed] for seed, value in a.items() if seed in b}


def table(lines, header, body):
    lines.extend(["| " + " | ".join(header) + " |",
                  "| " + " | ".join("---" for _ in header) + " |"])
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    lines.append("")


def mean_ages(rows, tag, metric):
    pair = [values(rows, "offline", tag, str(age), metric) for age in AGES]
    return {s: (pair[0][s]+pair[1][s])/2 for s in pair[0].keys() & pair[1].keys()}


def live_values(rows, mode, group, rule, metric):
    return values(rows, "live", mode, "deltas", group, rule, metric)


def timing_values(rows, mode, i):
    return {s: val[i]/1000 for s, val in values(rows, "timing", mode, "ns").items()}


def growth_values(rows, what):
    return values(rows, "live", "audit", "growth", what)


def delta_records(data):
    rows = data[3]
    for baseline in BASELINES:
        for tag in ("nominal", "ood"):
            for age in AGES:
                for metric in METRICS:
                    a = values(rows, "offline", tag, str(age), metric)
                    b = values(data[baseline], "offline", tag, str(age), metric)
                    yield dict(baseline=NAMES[baseline], probe=tag, age=age, metric=metric,
                               **stats(matched(a, b)))
        for group, rule in WINDOWS:
            for metric in LIVE_METRICS:
                for mode in LIVE_MODES:
                    a = live_values(rows, mode, group, rule, metric)
                    b = live_values(data[baseline], mode, group, rule, metric)
                    yield dict(baseline=NAMES[baseline], probe=group, rule=rule, mode=mode, metric=metric,
                               **stats(matched(a, b)))


def legacy(kind):
    rows = {}
    for seed in SEEDS:
        root = V1_RUN / f"seed{seed}" / V1_NAMES[kind]
        rows[seed] = {key: present(root / f"{key}.json") for key in ("offline", "live", "timing")}
    return rows


def v1_deltas(data):
    for kind in KINDS:
        new, old = data[kind], legacy(kind)
        for tag in ("nominal", "ood"):
            for age in AGES:
                for metric in ("anchor", "rmse"):
                    yield (kind, f"{tag} {age}", metric,
                           values(old, "offline", tag, str(age), metric),
                           values(new, "offline", tag, str(age), metric))
        for group, rule in WINDOWS:
            for metric in ("memory", "rmse"):
                yield (kind, f"{group} {rule}", metric,
                       values(old, "live", "deltas", group, rule, metric),
                       live_values(new, "learn", group, rule, metric))
        yield (kind, "joint retention", "passes",
               values(old, "live", "deltas", "joint_zero_forgetting"),
               values(new, "live", "learn", "deltas", "joint_zero_forgetting"))
        yield (kind, "held-out lesion", "passes",
               values(old, "live", "audit", "lesion", "double_dissociation"),
               values(new, "live", "audit", "lesion", "double_dissociation"))
        for before, after in zip(("bench", "bench-learn"), BENCH_MODES):
            yield (kind, after, "p99", timing_values(old, before, 2), timing_values(new, after, 2))


def passes(data):
    return f"{sum(data.values())}/{len(data)}" if data else "—"


def decision(data, smoke):
    if smoke is None:
        return "The seed-0 native smoke gate is pending. Full bake-off outcomes are pending."
    if not smoke["passed"]:
        return ("Keep v1’s provisional offline recommendation. PredDelta-FreeTopo failed the seed-0 "
                "advancement gate. The full three-seed bake-off was gated on both seed-0 criteria.")
    def complete(kind):
        return all(all(row[key] is not None for key in ("offline", "live", "timing"))
                   for row in data[kind].values())
    if not all(complete(kind) for kind in KINDS):
        return "The seed-0 gate passed. A full architecture decision remains pending."
    rows = data[3]
    nominal_512 = values(rows, "offline", "nominal", "512", "anchor")
    nominal_1024 = values(rows, "offline", "nominal", "1024", "anchor")
    ood_delta = matched(mean_ages(rows, "ood", "rmse"), mean_ages(data[5], "ood", "rmse"))
    strict = values(rows, "live", "learn", "deltas", "joint_zero_forgetting")
    anchor_mean = float(np.mean(list(nominal_1024.values())))
    ood_mean = float(np.mean(list(ood_delta.values())))
    if all(strict.values()) and ood_mean < 0 and anchor_mean >= .70:
        choice = ("Advance PredDelta-FreeTopo in offline integration. It met the joint live "
                  "retention criterion and maintained its long-age and OOD tracking advantage.")
    elif ood_mean < 0 and anchor_mean >= .70:
        choice = ("Advance PredDelta-FreeTopo as an offline frozen backbone candidate. "
                  "Keep protected live learning in research pending consistent retention on both returns.")
    else:
        choice = ("Keep v1’s provisional offline integration backbone. Continue PredDelta-FreeTopo "
                  "research on the unmet long-age or strict OOD capability.")
    ood_anchors = mean_ages(rows, "ood", "anchor")
    return (f"{choice} PredDelta-FreeTopo recorded nominal exact-age accuracy of "
            f"{stat(nominal_512, 100, 1)}% at 512 and {stat(nominal_1024, 100, 1)}% at 1,024. "
            f"Under strict OOD its exact-anchor accuracy averaged {stat(ood_anchors, 100, 1)}% "
            f"across ages, with 6.25% chance. Its OOD tracking RMSE delta relative to Mamba "
            f"was {stat(ood_delta, signed=True)}. Joint retention passed in {passes(strict)} seeds. "
            "The target-board decision awaits RK3588 evidence.")


def report_interventions(lines, data):
    rows = data[3]
    lines.extend(["### PredDelta return endpoints and group assignments", "",
                  "The paired controls use the same stream and checkpoint. Frozen learner checks cover "
                  "readout, diagonal precision and associative binding. Separate recurrent states can "
                  "evolve from sensor input when a group is active.", ""])
    table(lines, ["PredDelta mode", "Return nominal memory %", "Return nominal RMSE",
                  "Return Rule 1 memory %", "Return Rule 1 RMSE"], [
        (mode, *(stat(values(rows, "live", mode, "windows", block, "last20", metric), scale, digits)
                 for block in ("return_nominal", "return_rule1")
                 for metric, scale, digits in (("memory", 100, 1), ("rmse", 1, 3))))
        for mode in ("step", "fixed", "learn", *LIVE_CONTROLS)
    ])
    table(lines, ["Protected PredDelta block", "Group 0 share %", "Group 1 share %", "Group 2 share %"], [
        (block, *(stat({seed: counts[group]/sum(counts) for seed, counts in group_counts.items()}, 100, 1)
                  for group in range(3)))
        for block in ("nominal", "ood", "rule1", "rule2", "return_nominal", "return_rule1")
        for group_counts in [values(rows, "live", "learn", "group_occupancy", block)]
    ])
    return_routes = []
    stops = {}
    start = 0
    for block, length, *_ in BLOCKS:
        stop = start+length
        if block.startswith("return_"):
            stops[block] = slice(stop-int(length*.2), stop)
        start = stop
    for kind in CANDIDATES:
        for seed in data[kind]:
            trace = path_for(seed, kind) / "live.npz"
            if not trace.is_file():
                continue
            with np.load(trace) as traces:
                groups = traces["learn"]["group"]
            shares = [float((groups[span] == intended).mean()) for intended, span in enumerate(stops.values())]
            return_routes.append((NAMES[kind], str(seed), *(f"{100*share:.1f}" for share in shares)))
    table(lines, ["Candidate", "Seed", "Final 20% nominal return to group 0 %",
                  "Final 20% Rule 1 return to group 1 %"], return_routes)
    controls = []
    for kind in CANDIDATES:
        candidate = data[kind]
        frozen = [flag for part in values(candidate, "live", "learn", "frozen_learner_bit_exact").values()
                  for flag in part]
        births = [event for part in values(candidate, "live", "learn", "birth_continuity").values()
                  for event in part]
        recruitments = values(candidate, "live", "learn", "events")
        controls.append((NAMES[kind], f"{sum(frozen)}/{len(frozen)}" if frozen else "—",
                         " / ".join(str(len(events)) for events in recruitments.values()),
                         f"{sum(check['prefix_bit_exact'] for check in births)}/{len(births)}"
                         if births else "—"))
    table(lines, ["Candidate", "Bit-identical frozen learners", "Recruitments by seed",
                  "Bit-identical birth checks"], controls)
    protected = values(rows, "live", "learn", "windows", "return_nominal", "last20", "memory")
    no_binding = values(rows, "live", "no_binding", "windows", "return_nominal", "last20", "memory")
    recovered = matched(no_binding, protected)
    if recovered:
        lines.extend([f"Disabling the episodic binding path changed final nominal-return memory by "
                      f"{stat(recovered, 100, 1, True)} pp. Binding changes live outputs even when "
                      "the sensory group detector is held fixed. An improvement under this intervention "
                      "is consistent with stale associative entries on return. The occupancy trace "
                      "separately shows how often the intended group was selected.", ""])
    for rule in ("rule1", "rule2"):
        gain = live_values(rows, "learn", "acquisition", rule, "memory")
        if gain:
            reaches = sum(delta >= .30 for delta in gain.values())
            lines.extend([f"Rule {rule[-1]} reached the +30 pp lower acquisition target in "
                          f"{reaches}/{len(gain)} seeds. Compare first and final windows above to "
                          "account for the learner's starting level.", ""])


def report(data, smoke):
    lines = ["# AGTC PredDelta-FreeTopo architecture bake-off", "", "## Architecture decision", "",
             decision(data, smoke), ""]
    if smoke is not None:
        table(lines, ["Seed 0 native gate", "Observed", "Threshold", "Result"], [
            ("Nominal exact age-512 anchor", f"{100*smoke['nominal_512_anchor']:.2f}%",
             "≥70%", "Pass" if smoke["gates"]["nominal_512_anchor_at_least_70_percent"] else "Fail"),
            ("Strict OOD tracking RMSE, equally weighted over ages",
             f"{smoke['strict_ood_mean_rmse']:.5f}", f"< Mamba {smoke['mamba_strict_ood_mean_rmse']:.5f}",
             "Pass" if smoke["gates"]["strict_ood_mean_rmse_below_mamba"] else "Fail")])
        lines.extend(["The gate used 96 matched episodes per condition and age, with checkpoint and "
                      "raw metric records in [smoke.json](smoke.json).", ""])

    lines.extend(["## Architecture and comparability", "",
                  "PredDelta uses a nominal predictive filter for tracking and a separate full-modality "
                  "event/key/value descriptor for associative storage. The descriptor is fitted "
                  "with nominal key and write annotations, extra auxiliary supervision specific "
                  "to PredDelta. Its comparison includes that supervision along with the memory "
                  "architecture. Isolating their contributions requires a matched auxiliary-supervision ablation.", "",
                  "PredDelta discretizes the decoded key onto fixed orthonormal 16-dimensional "
                  "addresses. It routes one winner to a stable key slot and selects two competitive "
                  "winners. The active delta memory has zero decay when the calibrated write gate "
                  "is zero. A one-tick exact key overwrite requires gate × plasticity = 1, and a "
                  "spurious write can still change retained content.", "",
                  "All online learners use a common sensory adapter fitted on separate nominal "
                  "data. Protected routing also uses task-informed circular autocorrelations "
                  "computed from the calibrated class axes. Runtime receives sensor frames and "
                  "post-prediction feedback through separate calls. The online associative cache "
                  "can learn from ordinary query feedback as well as from write labels. "
                  "The learner receives feedback after prediction on all ticks. Online learning "
                  "uses fixed-size state, zero replay and zero backpropagation through time. Live "
                  "accuracy measures next-answer adaptation in the presence of this feedback.", ""])
    stage0 = values(data[3], "stage0")
    if stage0:
        record = next(iter(stage0.values()))
        lines.extend([f"Each Stage-0 fit uses {record['steps']:,} optimizer updates of "
                      f"{record['batch']} clips of {record['ticks']} ticks. Each seed corpus has "
                      f"{record['distinct_sequences']:,} nominal clips with training anchors at ages "
                      "2 through 240. Native exact-age evaluation uses held-out clips and "
                      "shared targets across corruption conditions.", ""])
    growth = present(RUN / "growth_holm.json")
    growth_by_name = ({item["name"]: item for item in growth["results"]}
                      if growth and tuple(growth.get("seeds", ())) == SEEDS else {})
    lines.extend(["## Five-model capability scorecard", "",
                  "Cells use the mean ± sample SD over seeds 0–2. An em dash marks unavailable "
                  "or out-of-scope evidence. P1/P2 give query accuracy %, anchor accuracy %, "
                  "tracking RMSE and event AP %, averaged equally across ages. P3 gives "
                  "Rule 1 / Rule 2 acquisition in pp and both-return strict passes. P4 gives "
                  "held-out lesion passes and Holm-adjusted Gini / hub p-values. P5 gives "
                  "step / protected step-and-learn p99 in µs.", ""])
    body = []
    for kind, rows in data.items():
        name = NAMES[kind]
        nominal, ood = (
            " / ".join(stat(mean_ages(rows, tag, metric), scale, digits)
                       for metric, (scale, digits) in zip(METRICS, SPECS))
            for tag in ("nominal", "ood"))
        acquired = " / ".join(stat(live_values(rows, "learn", "acquisition", rule, "memory"),
                                   100, 1, True) for rule in ("rule1", "rule2"))
        strict = passes(values(rows, "live", "learn", "deltas", "joint_zero_forgetting"))
        lesion = passes(values(rows, "live", "audit", "lesion", "double_dissociation"))
        g = growth_by_name.get(name)
        p = " / ".join(f"{v:.4f}" for v in g["holm"]) if g and g["holm"] is not None else "—"
        tail = " / ".join(stat(timing_values(rows, mode, 2)) for mode in BENCH_MODES)
        if kind in KINDS:
            body.append((name, nominal, ood, acquired + " / " + strict, lesion + " / " + p, tail))
    table(lines, ["Architecture", "P1 nominal", "P2 strict OOD", "P3 live", "P4 causal audit", "P5 native p99"], body)
    smoke_only = smoke is not None and not values(data[3], "offline", "nominal", "512", "anchor")
    if smoke_only:
        lines.extend(["### Seed-0 observations from the gated run", ""])
        table(lines, ["Architecture", "Sensors", "Age", "Query accuracy %", "Anchor accuracy %", "RMSE", "Event AP %"], [
            (name, tag, str(age), *(f"{score[metric]*scale:.{digits}f}"
                                   for metric, (scale, digits) in zip(METRICS, SPECS)))
            for name, cases in smoke["scores"].items() for tag, ages in cases.items() for age, score in ages.items()
        ])
    lines.extend(["## P1 and P2 · Matched exact-age episodes", "",
                  "Frozen inference uses paired targets at each age. The anchors come from "
                  "a reserved key queried at exactly 512 or 1,024 ticks. Tracking starts at tick 64. "
                  "Training clips use nominal corruption. Strict OOD applies 35% sampled replacement, "
                  "5% sampled impulses and 120-tick freezes.", ""])
    table(lines, ["Architecture", "Sensors", "Age", "Query accuracy %", "Exact anchor %", "RMSE", "Event AP %"], [
        (NAMES[kind], tag, str(age), *(stat(values(rows, "offline", tag, str(age), metric), scale, digits)
                                       for metric, (scale, digits) in zip(METRICS, SPECS)))
        for kind, rows in data.items() for tag in ("nominal", "ood") for age in AGES
    ])
    lines.extend(["A 512-position causal window includes the query tick and reaches 511 ticks "
                  "into the past. Both required anchors lie outside that direct lookback. "
                  "The optional exact age-511 probe compares both Transformer checkpoints at the boundary.", ""])
    table(lines, ["Transformer", "Sensors", "Exact age-511 accuracy %", "Tracking RMSE"], [
        (NAMES[kind], tag, stat(values(data[kind], "window_edge", tag, "511", "anchor"), 100, 1),
         stat(values(data[kind], "window_edge", tag, "511", "rmse"), digits=3))
        for kind in (6, REF) for tag in ("nominal", "ood")
    ])
    track = present(RUN / "raw_sensor_tracking_audit.json")
    if track is not None:
        table(lines, ["Exact age", "Axis 1 frame/causal RMSE", "Axis 2 frame/causal RMSE",
                      "Single-frame anchor accuracy"], [
            (age, *(f"{ratio:.2f}×" for ratio in row["tracking"]["ratios"]),
             f"{100*row['shortcuts']['exact_anchor_frame_accuracy']:.2f}%")
            for age, row in track["eval"].items()
        ])
        lines.extend(["The raw nominal sensor audit retains the generator and split details. "
                      "[raw_sensor_tracking_audit.json](raw_sensor_tracking_audit.json)", ""])

    lines.extend(["## P3 · Continual native feedback and recovery", "",
                  "One uninterrupted 16,384-tick stream covers nominal, OOD, Rule 1, Rule 2 and "
                  "both returns. Novel acquisition compares the first 10% with the final 20%. "
                  "Each return compares its final 20% with the corresponding preceding block. "
                  "A joint pass requires non-decreasing accuracy and non-increasing tracking RMSE "
                  "on both paired returns. Candidate learn mode uses protected recruitment. "
                  "Baselines use the fixed-capacity version of the same feedback learner.", ""])
    table(lines, ["Architecture", "Mode", "Comparison", "Memory Δ pp", "Tracking Δ RMSE", "Joint passes"], [
        (NAMES[kind], mode, f"{group} {rule}",
         stat(live_values(rows, mode, group, rule, "memory"), 100, 1, True),
         stat(live_values(rows, mode, group, rule, "rmse"), 1, 3, True),
         passes(values(rows, "live", mode, "deltas", "joint_zero_forgetting")))
        for kind, rows in data.items() if kind != REF for mode in LIVE_MODES for group, rule in WINDOWS
    ])

    lines.extend(["Live windows without positive events have undefined average precision. "
                  "Raw window and delta records represent this as null.", ""])
    if any(values(data[kind], "live", "learn", "windows") for kind in KINDS):
        table(lines, ["Architecture", "Live block", "First 10% memory %", "Final 20% memory %",
                      "Final 20% tracking RMSE"], [
            (NAMES[kind], block,
             stat(values(data[kind], "live", "learn", "windows", block, "first10", "memory"), 100, 1),
             stat(values(data[kind], "live", "learn", "windows", block, "last20", "memory"), 100, 1),
             stat(values(data[kind], "live", "learn", "windows", block, "last20", "rmse"), digits=3))
            for kind in KINDS for block in ("nominal", "ood", "rule1", "rule2", "return_nominal", "return_rule1")
        ])
        report_interventions(lines, data)
    lines.extend(["## P4 · Conditional growth and held-out specialization", "",
                  "Calibration ranks individual columns by standardized memory cross-entropy harm "
                  "minus tracking MSE harm. The highest and lowest three form disjoint lesions. "
                  "The lesion groups are ranked on 10 calibration episodes. The 36 independent held-out "
                  "episodes require positive intended-task damage and both paired 95% lower bootstrap "
                  "limits above zero. Silencing removes a column's readout contributions while preserving "
                  "routing and recurrent updates. This tests the trained frozen pool. "
                  "The bootstrap and conditional parent-assignment reference each "
                  "use 4,096 draws. Holm correction covers Gini and hub across the candidates. "
                  "Parent tags describe recruitment ancestry. The design installs no functional "
                  "synapses, so the null concerns parent assignments.", ""])
    table(lines, ["Candidate", "Held-out memory CE contrast", "Held-out tracking MSE contrast",
                  "Double dissociation", "Identifiable growth seeds"], [
        (NAMES[kind], *(stat({s: v[i] for s, v in values(data[kind], "live", "audit", "lesion",
                                                         "difference").items()}, 1, 5, True) for i in (0, 1)),
         passes(values(data[kind], "live", "audit", "lesion", "double_dissociation")),
         passes(growth_values(data[kind], "identifiable"))) for kind in CANDIDATES
    ])
    if growth_by_name:
        table(lines, ["Candidate", "Observed out-degree Gini", "Observed peak out-degree",
                      "Holm Gini p", "Holm hub p"], [
            (name, f"{g['gini']:.4f}", f"{g['hub']:.2f}", *(f"{p:.4f}" for p in g["holm"]))
            for name, g in growth_by_name.items()
        ])
        lines.extend(["The conditional design and pooled test statistics are available. "
                      "[growth_holm.json](growth_holm.json)", ""])
    table(lines, ["PredDelta minus baseline", "Nominal anchor age 512 pp", "Nominal anchor age 1024 pp",
                  "OOD RMSE age 512", "OOD RMSE age 1024", "Rule 1 / Rule 2 live acquisition pp"], [
        (NAMES[kind],
         *(stat(matched(values(data[3], "offline", tag, str(age), metric),
                        values(data[kind], "offline", tag, str(age), metric)), scale, digits, signed=True)
           for tag, metric, scale, digits in (("nominal", "anchor", 100, 1), ("ood", "rmse", 1, 3))
           for age in AGES),
         " / ".join(stat(matched(live_values(data[3], "learn", "acquisition", rule, "memory"),
                                 live_values(data[kind], "learn", "acquisition", rule, "memory")), 100, 1, True)
                    for rule in ("rule1", "rule2")))
        for kind in BASELINES
    ])
    lines.extend(["Matched-seed PredDelta minus Static Sparse, Mamba and Transformer deltas are "
                  "in [paired_differences.json](paired_differences.json).", "",
                  "## P5 · Runtime and reproducibility", "",
                  "Native timing reports p50, p95, p99 and the observed maximum. Each measured model "
                  "and API uses 131,072 ticks per seed on a pinned CPU. These offline results include "
                  "host scheduling and clock overhead. RK3588 acceptance, control deadline, sustained "
                  "power and thermal budgets, and worst-case bounds remain pending.", ""])
    ledger = {kind: {columns: sum(mac_terms(kind, columns).values())
                     for columns in ((16, 20, 24) if kind in CANDIDATES else (16,))}
              for kind in data}
    macs = [mac for kind in KINDS for mac in ledger[kind].values()]
    lo, hi = min(macs), max(macs)
    lines.extend([f"The five matched frozen inference kernels span {lo:,} to {hi:,} MACs/tick "
                  f"with all columns eligible, a {(hi/lo-1)*100:.2f}% spread relative to the minimum. "
                  "Protected learning restricts routing to 16 eligible columns in group 0 and four "
                  "in each recruited group, with three winners in all groups. The approximate "
                  f"four-eligible-column core counts are {sum(mac_terms(3, 4).values()):,} for PredDelta "
                  f"and {sum(mac_terms(0, 4).values()):,} for C1. Prototype matching, sensory decoding "
                  "and diagonal RLS add work in live mode. The 5% match applies to the frozen core "
                  "ledger. Timed learning includes the complete runtime API.", ""])
    table(lines, ["Architecture", "Columns available", "Kernel MACs/tick"], [
        (NAMES[kind], " / ".join(map(str, counts)), " / ".join(f"{count:,}" for count in counts.values()))
        for kind, counts in ledger.items()
    ])
    table(lines, ["Architecture", "API", *(f"{label} µs" for label in TIMING_COLS), "Largest observed max µs"], [
        (NAMES[kind], mode, *(stat(timing_values(rows, mode, i)) for i in range(4)),
         f"{max(worst):.2f}" if (worst := timing_values(rows, mode, 3).values()) else "—")
        for kind, rows in data.items() for mode in BENCH_MODES
    ])
    lines.extend(["Pure step timing starts with 16 available columns. Protected learning starts "
                  "with 16 and can recruit to 20 and 24. Raw timing records include the observed "
                  "column counts and conditional p99 within each count.", ""])
    table(lines, ["Protected candidate learning", "Columns", "Conditional p99 µs"], [
        (NAMES[kind], str(count), stat({seed: ns/1000 for seed, ns in
                                      values(data[kind], "timing", "bench-learn", "by_columns",
                                             str(count), "p99_ns").items()}))
        for kind in CANDIDATES for count in (16, 20, 24)
    ])
    table(lines, ["Protected candidate learning", "Active group", "Eligible columns", "Conditional p99 µs"], [
        (NAMES[kind], str(group), "16" if group == 0 else "4",
         stat({seed: ns/1000 for seed, ns in values(data[kind], "timing", "bench-learn", "by_group",
                                                   str(group), "p99_ns").items()}))
        for kind in CANDIDATES for group in (0, 1, 2)
    ])
    table(lines, ["Long minus short Transformer", "Matched p99 Δ µs"], [
        (mode, stat(matched(timing_values(data[REF], mode, 2), timing_values(data[6], mode, 2)), signed=True))
        for mode in BENCH_MODES
    ])
    environment = present(RUN / "environment.json")
    if environment:
        gxx = environment["compiler"].splitlines()[0]
        lines.extend([f"Timing ran on pinned CPU {environment['cpu']} with {gxx} in "
                      f"{environment['platform']}. Compiler flags, host topology, affinity and binary digest "
                      "are available. [environment.json](environment.json)", ""])
    parity_files = sorted(path.name for path in RUN.glob("*parity*.json"))
    parity = [present(RUN / f"trained_parity_seed{seed}.json") for seed in SEEDS]
    verified = [item for item in parity if item and "models" in item]
    if verified:
        paired = []
        for kind in data:
            for api in ("step", "learn"):
                entries = [item["models"][NAMES[kind]][api] for item in verified]
                core = max(error for result in entries for error in result["core"].values())
                learning = max((error for result in entries for error in result["learned"].values()),
                               default=None)
                status = "Pass" if max(core, learning or 0) < 1e-5 else "Fail"
                paired.append((NAMES[kind], api, str(len(entries)), str(sum(x["ticks"] for x in entries)),
                               f"{core:.3g}", f"{learning:.3g}" if learning is not None else "—", status))
        table(lines, ["Independent trained FP32 comparison", "API", "Seeds", "Ticks", "Core max error",
                      "Learner max error", "Strict 1e-5"], paired)
        fixture = verified[0]["decay"]
        ages = ", ".join(map(str, fixture["bit_exact_ticks"]))
        lines.extend([f"The isolated PredDelta fixture retained bitwise fast-weight state at ages {ages} "
                      f"with a zero write gate. A full-strength overwrite switched recall from class "
                      f"{fixture['first_bound_class']} to class {fixture['one_tick_overwrite_class']} in one tick.", ""])
    elif parity_files:
        lines.extend(["Random-initialized native FP32 verification is available. Trained verification remains pending.", ""])
    else:
        lines.extend(["Native FP32 parity evidence is pending.", ""])
    if parity_files:
        lines.extend(["Native FP32 verification evidence. "
                      + " ".join(f"[{name}]({name})" for name in parity_files), ""])
    lines.extend(["### AGENTS.md compliance", "",
                  "This deliverable covers offline research. Training used the RTX Spark N1X CUDA "
                  "environment under WSL2. Inference and feedback learning ran in the desktop ARM64 "
                  "C++20 executable. All changes are scoped to the research workspace and its "
                  "artifacts. RK3588 control deadlines, end-to-end and tail latency budgets, "
                  "sustained power and temperature, and worst-case response remain pending "
                  "target-board validation.", ""])
    lines.extend(["Per-seed directories carry the exported .ftbin, checkpoint metadata and any "
                  "completed probe traces. [evidence_manifest.json](evidence_manifest.json) records "
                  "source and artifact hashes. The long-window reference is evaluated on P1/P2 "
                  "with separate timing. It sits outside the matched five-model MAC comparison.", ""])

    lines.extend(["Run from the research directory with the ARM64 CUDA environment and "
                  "a pinned, otherwise idle CPU for the timing phase.", "", "```sh",
                  "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
                  "python -B arch_select_v2_tracking_check.py",
                  "python -B arch_select_v2_verify.py --random --seeds 0",
                  "python -B arch_select_v2_train.py --seeds 0 --kinds 3 5",
                  "python -B arch_select_v2_eval.py smoke",
                  "python -B arch_select_v2_train.py",
                  "python -B arch_select_v2_eval.py full",
                  "python -B arch_select_v2_verify.py",
                  "python -B arch_select_v2_eval.py timing",
                  "python -B arch_select_v2_report.py",
                  "```", ""])
    lines.extend(["## v1 → v2", "",
                  "PredDelta is compared against v1 C3, its fast-weight predecessor. Revised physics, "
                  "training horizons and live learner change between versions. Differences therefore "
                  "reflect the combined benchmark and architecture changes.", ""])
    body = []
    for kind, probe, metric, a, b in v1_deltas(data):
        scale, digits = (100, 1) if metric in ("anchor", "memory") else (1, 3)
        if metric == "passes":
            prior, updated, delta = passes(a), passes(b), "—"
        else:
            prior, updated, delta = stat(a, scale, digits), stat(b, scale, digits), stat(matched(b, a), scale, digits, True)
        body.append((NAMES[kind], probe, metric, prior, updated, delta))
    table(lines, ["v2 architecture", "Probe", "Metric", "v1", "v2", "v2 − v1"], body)
    (RUN / "README.md").write_text("\n".join(lines), encoding="utf-8")


def plot(data, smoke):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), layout="constrained")
    labels = {3: "PredDelta", 0: "Vector", 4: "Static", 5: "Mamba", 6: "Transformer", REF: "Long-window"}
    panels = [
        ("P1 · Nominal exact anchors", "% correct", [str(age) for age in AGES],
         lambda rows: [values(rows, "offline", "nominal", str(age), "anchor") for age in AGES], 100),
        ("P2 · Strict OOD tracking", "RMSE", [str(age) for age in AGES],
         lambda rows: [values(rows, "offline", "ood", str(age), "rmse") for age in AGES], 1),
        ("P3 · Live rule acquisition", "Δ pp", ["Rule 1", "Rule 2"],
         lambda rows: [live_values(rows, "learn", "acquisition", key, "memory")
                       for key in ("rule1", "rule2")], 100),
        ("P3 · Live retention", "Δ pp", ["Return nominal", "Return Rule 1"],
         lambda rows: [live_values(rows, "learn", "retention", key, "memory")
                       for key in ("nominal", "rule1")], 100),
        ("P4 · Held-out specialization", "Pass rate %", ["Double dissociation"],
         lambda rows: [values(rows, "live", "audit", "lesion", "double_dissociation")], 100),
        ("P5 · Native API latency", "p99 µs", ["Step", "Step and learn"],
         lambda rows: [timing_values(rows, mode, 2) for mode in BENCH_MODES], 1),
    ]
    for index, (ax, panel) in enumerate(zip(axes.flat, panels)):
        title, ylabel, categories, collect, scale = panel
        ax.set(title=title, ylabel=ylabel, xticks=range(len(categories)), xticklabels=categories)
        ax.grid(axis="y", color="#d6dee9", linewidth=.6)
        ax.spines[["top", "right"]].set_visible(False)
        plotted = False
        for i, (kind, rows) in enumerate(data.items()):
            colors = ("#126b67", "#be5f1c", "#66768a", "#7b57a1", "#2778bb", "#ad456e")
            color = colors[i]
            items = collect(rows)
            if index in (0, 1) and smoke and NAMES[kind] in smoke["scores"] and not any(items):
                tag, metric = ("nominal", "anchor") if index == 0 else ("ood", "rmse")
                items = [{0: smoke["scores"][NAMES[kind]][tag][str(age)][metric]} for age in AGES]
            for j, item in enumerate(items):
                if not item:
                    continue
                result = stats(item)
                ax.bar(j + (i-2.5)*.13, result["mean"]*scale, width=.12, color=color,
                       label=labels[kind] if j == 0 else None,
                       yerr=(result["sample_sd"] or 0)*scale, capsize=2, zorder=3)
                plotted = True
        if not plotted:
            ax.text(.5, .5, "Pending", transform=ax.transAxes, ha="center", color="#66768a")
        if index == 0 and plotted:
            ax.axhline(6.25, ls=":", color="#778393")
            ax.axhline(70, ls="--", color="#778393", linewidth=.8)
        if plotted and index == 0:
            ax.legend(fontsize=8, frameon=False, ncol=2)
    measured_seeds = values(data[3], "offline", "nominal", "512", "anchor")
    subtitle = "Seed-0 native gate" if smoke and not measured_seeds else "Offline C++20 evaluation"
    fig.suptitle(f"PredDelta-FreeTopo · {subtitle}", fontsize=20)
    fig.savefig(RUN / "arch_select_v2_bakeoff.png", dpi=160)
    plt.close(fig)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    data = rows_for((*KINDS, REF))
    smoke = present(RUN / "smoke.json")
    sources = {p.name: sha256(p) for p in HERE.glob("arch_select_v2*") if p.is_file()}
    sources["arch_select_v1_audit.py"] = sha256(HERE / "arch_select_v1_audit.py")
    sources["runs/arch_select_v1/README.md"] = sha256(V1_RUN / "README.md")
    artifacts = {p.relative_to(RUN).as_posix(): sha256(p) for p in RUN.rglob("*")
                 if p.is_file() and p.suffix in (".json", ".ftbin", ".pt", ".npz", ".npy")
                 and p.name != "evidence_manifest.json"}
    records = list(delta_records(data))
    records.extend(dict(baseline="PredDelta learn mode", probe=group, rule=rule, metric=metric,
                        mode=mode, **stats(matched(live_values(data[3], "learn", group, rule, metric),
                                                   live_values(data[3], mode, group, rule, metric))))
                   for group, rule in WINDOWS for metric in LIVE_METRICS for mode in LIVE_CONTROLS)
    write_json(RUN / "paired_differences.json", records)
    report(data, smoke)
    plot(data, smoke)
    for name in ("paired_differences.json", "README.md", "arch_select_v2_bakeoff.png"):
        artifacts[name] = sha256(RUN / name)
    legacy_names = set(V1_NAMES.values()) | {"C2_PredCode_FreeTopo"}
    old_inputs = {
        p.relative_to(V1_RUN).as_posix(): sha256(p)
        for seed in SEEDS for name in legacy_names for tag in ("offline", "live", "timing")
        if (p := V1_RUN / f"seed{seed}" / name / f"{tag}.json").is_file()
    }
    write_json(RUN / "evidence_manifest.json",
               dict(source_sha256=sources, artifact_sha256=artifacts, v1_artifact_sha256=old_inputs,
                    report_platform=platform.platform(), seeds=SEEDS))


if __name__ == "__main__":
    main()
