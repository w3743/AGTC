#!/usr/bin/env python3
"""Publish the matched seed-0 pilot, topology forensics, and timing audit."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
from datetime import datetime
import json
import math

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import torch

import protocol_ng as ng
from protocol_ng import v3
from run_ng import ARMS, DAG, MARKER, SELF, STATIC, cell_for, pilot, record, selection, sources
from selection_v3 import LUNAR_ARCHIVE, RULES
from models_v3 import CLEAN, UNIFIED

V1 = "AxiomNet v1"
ARCHIVE_ARMS = (UNIFIED, CLEAN, V1)
COLORS = {SELF: "#087d70", STATIC: "#4c6f9c", DAG: "#a66e19", UNIFIED: "#70558b", CLEAN: "#798292"}
LABELS = dict(zip((*ARMS, UNIFIED, CLEAN), ("SelfOrg", "Static", "NoFeedback", "v3 Unified", "v3 CleanGate"), strict=True))
METRICS = {task: [(r, metric) for r, metric, _, _ in RULES[task]] for task in ng.TASKS}
METRICS[v3.FORECAST] = [(r, k) for r in ("clean", "sensor_stress") for k in ("mse", "mae")]


def topology_stats(topology):
    n = topology["capacity"]
    nodes = sum(topology["alive"])
    inter = [e for e in topology["edges"] if e["src"] < n and e["dst"] < n]
    active = [e for e in inter if e["admission"] > 0 and topology["column_admission"][e["src"]] > 0]
    cyclic = [g["slots"] for g in topology["components"] if g["cyclic"]]
    return dict(alive=nodes, inter_edges=len(inter), active_inter_edges=len(active),
                feedback_reserved=sum(e["delay"] for e in inter), feedback_active=sum(e["delay"] for e in active),
                max_input_degree=max((sum(e["dst"] == d for e in topology["edges"]) for d in range(n)), default=0),
                inter_density=len(active) / (nodes * nodes), cyclic_slots=cyclic,
                largest_cyclic_scc=max(map(len, cyclic), default=0))


def lifecycle(cell, result):
    topologies = {key: result[key] for key in ("initial_topology", "selected_topology", "terminal_topology")}
    out = dict(topologies=topologies, topology_counts={k: topology_stats(t) for k, t in topologies.items()})
    file = cell.path / "plasticity.json"
    if cell.adaptive:
        data = v3.read(file)
        events = data["events"]
        by_kind = Counter(e["kind"] for e in events)
        trajectory = [dict(update=t["update"], **topology_stats(t)) for t in data["snapshots"]]
        config = data["config"]
        for t in trajectory:
            if (t["max_input_degree"] > config["max_in_degree_per_col"]
                    or t["inter_edges"] > round(config["max_total_inter_edges_factor"] * t["alive"])
                    or t["feedback_reserved"] > max(2, t["alive"])
                    or t["largest_cyclic_scc"] > 2 or sum(map(len, t["cyclic_slots"])) >= t["alive"]
                    or (cell.family == DAG and t["feedback_reserved"])):
                raise RuntimeError(f"Invalid topology in {cell.task}/{cell.family} at update {t['update']}")
        out.update(config=data["config"], event_counts=dict(by_kind),
                   retirement_causes=dict(Counter(e["cause"] for e in events if "cause" in e)),
                   sprout_directions=dict(Counter("feedback" if e["delay"] else "forward" for e in events
                                                 if e["kind"] == "sprout")),
                   event_timeline=[e for e in events if e["kind"] in {
                       "sprout", "mitosis", "edge_fade", "edge_apoptosis", "column_fade", "column_apoptosis"}],
                   topology_trajectory=trajectory,
                   plasticity_sha256=v3.digest(file))
    else:
        if len({json.dumps(t, sort_keys=True) for t in topologies.values()}) != 1:
            raise RuntimeError(f"Static topology changed for {cell.task}")
        out.update(event_counts={}, retirement_causes={}, sprout_directions={}, event_timeline=[])
    return out


def terminal_cost(cell, result):
    topology = result["terminal_topology"]
    with torch.device("meta"):
        graph = ng.graph_of(ng.make_model(cell.task, cell.family, result["width"], result["inner"]))
    graph.alive = topology["alive"]
    graph.admission = topology["column_admission"]
    n = topology["capacity"] + 1
    graph.edges = [[False] * n for _ in range(n)]
    graph.edge_admission = [[0.] * n for _ in range(n)]
    for edge in topology["edges"]:
        src, dst = edge["src"], edge["dst"]
        graph.edges[dst][src] = True
        graph.edge_admission[dst][src] = edge["admission"]
    return graph.cost()


def legacy_value(v1, public, previous_rows, task, regime, metric):
    if task == v3.LUNAR:
        return v1["control"][LUNAR_ARCHIVE[regime]]["AxiomNet"]["seeds"][0], "axiomnet_v1/control"
    if task in v3.TRACKING:
        return previous_rows[task, regime, metric]["v1"]["seeds"][0], "axiomnet_v2/rows/v1"
    return public["metrics"][task]["AxiomNet"][f"{regime}/{metric}"]["seeds"][0], "axiomnet_public_suite_v1/metrics"


def recipe(task):
    if task in v3.TRACKING:
        track = v3.tracking
        return dict(optimizer="AdamW", updates=track.STEPS, batch=track.BATCH, train_length=32,
                    train_rng_seed=1_500_017, validation=dict(seed=42_000_017, sequences=2048, length=32),
                    test={f"L{t}": dict(seed=47_000_013 + t, sequences=track.SAMPLES) for t in track.LENGTHS[task]})
    if task == v3.LUNAR:
        return dict(optimizer="Adam", arena="LunarLander-v3", envs=64, horizon=32, updates=513,
                    transitions=513 * 32 * 64, gradient_steps=513 * 8, action_rng_seed=431, shuffle_rng_seed=133,
                    eval_episodes_per_regime=32, eval_first_seed=90_000_000, eval_policy_rng_offset=131_071)
    from train import schedule

    out = dict(optimizer="AdamW", full=asdict(schedule(task, "full")), train_epoch_rng_seed="epoch (zero-based)",
               validation_rng_seed=32_231, test_rng_seed=43_981, disturbance_rng_seed=43_982)
    if task == v3.FORECAST:
        out["sweep"] = asdict(schedule(task, "sweep"))
        out["source_rows"] = dict(train=[0, 34560], valid=[34560, 46080], test=[46080, 57600])
    return out


def resource_audit(finished):
    journal = ng.CACHE / "parallel_attempt.json"
    interrupted = [v3.read(journal)] if journal.is_file() else []
    runs = sorted([*finished.values(), *interrupted], key=lambda r: r["start_utc"])
    overlap = []
    for i, earlier in enumerate(runs):
        for later in runs[i + 1:]:
            if later["start_utc"] >= earlier["end_utc"]:
                break
            start = datetime.fromisoformat(later["start_utc"])
            end = datetime.fromisoformat(min(earlier["end_utc"], later["end_utc"]))
            if end > start:
                overlap.append(dict(cells=[earlier["cell"], later["cell"]], seconds=(end - start).total_seconds()))
    file = ng.CACHE / "gpu_telemetry.csv"
    telemetry = {}
    if file.is_file():
        with file.open(encoding="utf-8", newline="") as stream:
            fields = list(csv.reader(stream))
        rows = [row for row in fields[1:] if len(row) == 7]
        if rows:
            telemetry = dict(path=str(file.relative_to(v3.ROOT)), sample_interval_seconds=20, samples=len(rows),
                             first_timestamp=rows[0][0], last_timestamp=rows[-1][0],
                             max_gpu_utilization_pct=max(int(row[1].split()[0]) for row in rows),
                             max_gpu_memory_used_mib=max(int(row[2].split()[0]) for row in rows),
                             max_gpu_smi_temperature_c=max(float(row[4].split()[0]) for row in rows))
    return dict(attempts=runs, checkpoint_interruptions=interrupted, overlaps=overlap, gpu_telemetry=telemetry)


def assemble():
    archive_paths = {key: folder / "benchmark_summary.json" for key, folder in
                     (("v3", v3.HERE), ("v2", v3.V2), ("v1", v3.V1), ("public", v3.PUBLIC))}
    archives = {k: v3.read(p) for k, p in archive_paths.items()}
    v1, archive, public = (archives[key] for key in ("v1", "v3", "public"))
    archive_rows = {(r["task"], r["regime"], r["metric"]): r for r in archive["rows"]}
    previous_rows = {(r["task"], r["regime"], r["metric"]): r for r in archives["v2"]["rows"]}
    verified = v3.read(ng.HERE / "verification.json")
    timings = verified["gates"].get("gpu_timing", {}).get("results", {})
    integration = verified["gates"].get("integration", {}).get("results", {}).get("tasks", {})
    matched_data = verified["gates"].get("integration", {}).get("results", {}).get("archived_inputs", {})
    if any(archive["data"][name]["sha256"] != digest for name, digest in matched_data.items()):
        raise RuntimeError("The current dataset digests differ from the archived AxiomNet v3 experiment")
    pairing_file = ng.CACHE / "init_parity.json"
    pairing = v3.read(pairing_file) if pairing_file.is_file() else None
    if pairing is not None and (set(pairing) != set(ng.TASKS) or any(
            values != {STATIC: True, DAG: True} for values in pairing.values())):
        raise RuntimeError("Seed-0 initialization audit reports a mismatch")
    smoke = {}
    for task, name in (("Parity", "parity_smoke"), ("MQAR-256", "mqar_smoke")):
        probe = verified["gates"].get(name, {}).get("results")
        if probe:
            smoke[task] = dict({k: probe[k] for k in ("steps", "first_heldout_loss", "last_heldout_loss",
                                                     "forward_sprouts", "feedback_sprouts", "measured_weak_edge_pruned")},
                               terminal=topology_stats(probe["topology_history"][-1]))
    suite = v3.read(MARKER) if MARKER.exists() else {"status": "pending", "sessions": []}
    tasks, rows, pending, finished_cells = {}, [], [], {}

    def mark(cell, result):
        finished_cells[cell.path] = dict(cell=f"{cell.task} / {cell.family} / {cell.stage} / {cell.lr:g}",
                                         start_utc=result["start_utc"], end_utc=result["end_utc"])

    for task in ng.TASKS:
        chosen, scored, tests = selection(task), {}, {}
        for published in (UNIFIED, CLEAN):
            test = archive["phase1"]["candidate_ablation"][task][published]
            if test["seed"] != 0 or test["stage"] != "full":
                raise RuntimeError(f"Unexpected archive recipe for {task}/{published}")
            tests[published] = test["test"]
        selected_cells = [cell_for(task, arm, chosen["lr"]) for arm in ARMS] if chosen else []
        for cell in selected_cells:
            result = record(cell)
            if result is None:
                continue
            tests[cell.family] = result["test"]
            mark(cell, result)
            keys = ("width", "inner", "parameters", "gradient_steps", "transitions", "epochs", "selected_step",
                    "selected_epoch", "validation", "test", "selected_backbone_cost", "cuda_training_steps",
                    "elapsed_seconds", "peak_cuda_allocated_mib", "start_utc", "end_utc", "gpu_before", "gpu_after")
            scored[cell.family] = dict(lr=cell.lr, **{k: result[k] for k in keys if k in result},
                                       result_sha256=v3.digest(cell.path / "result.json"),
                                       terminal_backbone_cost=terminal_cost(cell, result),
                                       **lifecycle(cell, result))
        missing = [arm for arm in ARMS if arm not in scored]
        if len({json.dumps(r["topologies"]["initial_topology"], sort_keys=True) for r in scored.values()}) > 1:
            raise RuntimeError(f"Initial topology differs across ablations on {task}")
        pending.extend([f"{task}/{arm}" for arm in missing])
        trials = []
        for cell in pilot(task):
            result = record(cell)
            if result is not None:
                mark(cell, result)
                keys = ("lr", "stage", "validation", "gradient_steps", "epochs", "selected_step", "selected_epoch",
                        "parameters", "elapsed_seconds", "test", "cuda_training_steps")
                trials.append(dict({k: result[k] for k in keys if k in result},
                                   result_sha256=v3.digest(cell.path / "result.json")))
        tasks[task] = dict(recipe=recipe(task), lr_selection=chosen, trials=trials, arms=scored, pending=missing,
                           budget={k: v for k, v in integration.get(task, {}).items() if k != "variants"},
                           archived_v3={f: {k: r[k] for k in ("lr", "parameters", "width", "inner", "elapsed_seconds")}
                                        for f, r in archive["phase1"]["candidate_ablation"][task].items()})
        for regime, metric in METRICS[task]:
            legacy, origin = legacy_value(v1, public, previous_rows, task, regime, metric)
            if legacy != archive_rows[task, regime, metric]["v1"]["seeds"][0]:
                raise RuntimeError(f"Archived v1 comparison disagrees for {task}/{regime}/{metric}")
            values = dict({arm: test[regime][metric] for arm, test in tests.items()}, **{V1: legacy})
            deltas = {arm: {ref: values[arm] - values[ref] for ref in (*ARCHIVE_ARMS, STATIC, DAG)
                            if ref in values and arm != ref} for arm in scored}
            row = dict(task=task, regime=regime, metric=metric, values=values, deltas=deltas, v1_origin=origin)
            if task == v3.LUNAR:
                episode_deltas = {}
                for arm in scored:
                    a = tests[arm][regime]
                    episode_deltas[arm] = {}
                    for ref in (UNIFIED, CLEAN, STATIC, DAG):
                        if ref not in tests or ref == arm:
                            continue
                        b = tests[ref][regime]
                        if a["seeds"] != b["seeds"]:
                            raise RuntimeError(f"Lunar episode seeds differ for {arm}/{ref}")
                        episode_deltas[arm][ref] = [x - y for x, y in zip(a["returns"], b["returns"], strict=True)]
                row["episode_return_deltas"] = episode_deltas
            rows.append(row)
    return dict(status="complete" if not pending else "partial", seed=0, completed_runs=len(finished_cells),
                expected_runs=sum(map(len, ng.RATES.values())) + 1 + 2 * len(ng.TASKS), tasks=tasks, rows=rows, pending=pending,
                provenance=dict(suite=suite, training_source_sha256=sources(),
                                report_source_sha256=v3.digest(ng.HERE / "report_ng.py"),
                                verification_status=verified["status"],
                                verification_sha256=v3.digest(ng.HERE / "verification.json"),
                                v3_matched_dataset_sha256=matched_data,
                                initialization_parity=pairing,
                                gates={k: v["status"] for k, v in verified["gates"].items()},
                                archived_summary_sha256={k: v3.digest(p) for k, p in archive_paths.items()}),
                timing=timings, smoke=smoke, resources=resource_audit(finished_cells))


def draw_topology(ax, task, arm):
    ax.set_title(task, loc="left", fontweight="bold", pad=6)
    ax.set(xlim=(-.28, 4.28), ylim=(-.36, 1.36))
    ax.axis("off")
    if arm is None:
        ax.text(.5, .5, "SelfOrg run pending", ha="center", va="center", transform=ax.transAxes, color="#697583")
        return
    top = arm["topologies"]["terminal_topology"]
    n = top["capacity"]
    places = {i: (1 + 2 * (i // 2) / (n // 2 - 1), .86 if i % 2 == 0 else .14) for i in range(n)}
    places["IN"], places["OUT"] = (0, .5), (4, .5)

    def edge(s, d, delay, pruned=False):
        start, end = places["IN" if s == n else s], places["OUT" if d == n else d]
        color, style = ("#aa6872", ":") if pruned else ("#9b4e3c", "--") if delay else ("#345c76", "-")
        curve = .14 if delay else .085
        shrink_a = shrink_b = 12
        if start == end:
            start, end = (start[0] - .07, start[1] + .08), (end[0] + .07, end[1] + .08)
            curve, shrink_a, shrink_b = -2.7, 2, 2
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9,
                                     connectionstyle=f"arc3,rad={curve}", shrinkA=shrink_a, shrinkB=shrink_b,
                                     color=color, linestyle=style, linewidth=.9 if pruned else 1.25,
                                     alpha=.43 if pruned else .88, zorder=1))

    live = {(e["src"], e["dst"]) for e in top["edges"] if e["admission"] > 0.}
    pruned = {(e["src"], e["dst"]) for e in arm["event_timeline"] if e["kind"] == "edge_apoptosis"} - live
    for s, d in sorted(pruned):
        edge(s, d, d <= s < n, True)
    for s, d in sorted(live):
        edge(s, d, d <= s < n)
    for slot in (*range(n), "IN", "OUT"):
        x, y = places[slot]
        if isinstance(slot, str):
            ax.scatter(x, y, s=295, marker="s", facecolor="#26384a", linewidths=0, zorder=3)
            ax.text(x, y, slot, fontsize=7, color="white", weight="bold", ha="center", va="center", zorder=4)
        elif top["alive"][slot]:
            delta = top["kinds"][slot] == "DeltaColumn"
            if top["generation"][slot] > 0:
                ax.scatter(x, y, s=460, facecolor="none", edgecolor="#d39121", linewidth=1.7, zorder=2)
            ax.scatter(x, y, s=300, color="#0d6f77" if delta else "#525689", zorder=3)
            ax.text(x, y, f"{'D' if delta else 'G'}{slot}", fontsize=8, color="white", weight="bold",
                    ha="center", va="center", zorder=4)
        elif top["generation"][slot] > 0:
            ax.scatter(x, y, s=95, marker="x", color="#a76872", linewidth=1.8, zorder=3)
    stats = arm["topology_counts"]["terminal_topology"]
    ax.text(.5, .01, f"{stats['alive']}/{n} slots · {stats['active_inter_edges']} inter-column edges · "
            f"{stats['feedback_active']} delayed", transform=ax.transAxes, ha="center", color="#526375", fontsize=8)


def render(summary):
    fig = plt.figure(figsize=(15, 13), layout="constrained", facecolor="#f5f8fb")
    fig.get_layout_engine().set(h_pad=.11, w_pad=.19)
    grid = fig.add_gridspec(6, 3, height_ratios=(.18, 1., 1., .24, .88, .88))
    fig.suptitle(f"NeuroGraph on RTX Spark N1X   /   Seed 0{'   /   Partial results' if summary['pending'] else ''}",
                 x=.04, ha="left", fontsize=19, color="#183247", weight="bold")
    for i, task in enumerate(ng.TASKS):
        row, col = divmod(i, 3)
        score = fig.add_subplot(grid[row + 1, col])
        score.set_title(task, loc="left", fontweight="bold", pad=8)
        score.set_facecolor("white")
        rows = [r for r in summary["rows"] if r["task"] == task and r["metric"] != "mae"]
        for j, arm in enumerate((*ARMS, UNIFIED, CLEAN)):
            values = [r["values"].get(arm, math.nan) for r in rows]
            order = [k + .15 * (j - 2) for k in range(len(rows))]
            score.bar(order, values, width=.13, color=COLORS[arm], zorder=2)
        score.set_xticks(range(len(rows)), [r["regime"].replace("sensor_", "sensor\n").replace("time_", "time\n")
                                         for r in rows], fontsize=8)
        metric = rows[0]["metric"]
        score.set_ylabel({"accuracy": "Accuracy", "mse": "MSE ↓", "return": "Mean return"}[metric])
        if metric == "accuracy":
            score.set_ylim(0, 1.05)
        score.grid(axis="y", color="#dbe2e8", linewidth=.7, zorder=0)
        score.spines[["top", "right", "left"]].set_visible(False)
        draw_topology(fig.add_subplot(grid[row + 4, col]), task, summary["tasks"][task]["arms"].get(SELF))
    legend = [Line2D([0], [0], color=COLORS[a], lw=5, label=LABELS[a]) for a in (*ARMS, UNIFIED, CLEAN)]
    metric_legend = fig.add_subplot(grid[0, :])
    metric_legend.axis("off")
    metric_legend.legend(handles=legend, loc="center", ncols=5, frameon=False, fontsize=10)
    markers = [Line2D([], [], marker=m, color=c, markerfacecolor="none" if l == "Mitosis" else c,
                      linestyle="None", label=l, markersize=7)
               for m, c, l in (("o", "#0d6f77", "DeltaColumn"), ("o", "#525689", "GRUColumn"),
                               ("o", "#d39121", "Mitosis"), ("x", "#a76872", "Retired slot"))]
    markers += [Line2D([], [], color=c, ls=s, label=l) for c, s, l in
                (("#345c76", "-", "Forward"), ("#9b4e3c", "--", "1-tick feedback"), ("#aa6872", ":", "Pruned"))]
    topology_legend = fig.add_subplot(grid[3, :])
    topology_legend.axis("off")
    topology_legend.legend(handles=markers, title="Terminal SelfOrg graphs", loc="center", frameon=False, ncols=7,
                           fontsize=9, columnspacing=1.6)
    path = ng.HERE / "neurograph_v1_results.png"
    temp = path.with_suffix(".tmp.png")
    fig.savefig(temp, dpi=160)
    temp.replace(path)
    plt.close(fig)


def markdown(summary):
    status = summary["status"]
    good = sum(v == "passed" for v in summary["provenance"]["gates"].values())
    lines = ["# NeuroGraph v1 Phase 2", "",
             f"Seed 0 on NVIDIA RTX Spark N1X under WSL2. Suite status **{status}**. "
             f"{18 - len(summary['pending'])}/18 selected cells scored, {summary['completed_runs']}/{summary['expected_runs']} "
             f"total runs including LR trials, {good}/12 verification gates passed.", "",
             "SelfOrg adapts edges and columns. Static trains weights on the shared initial graph. "
             "NoFeedback adapts columns and feedforward edges. It disables one-tick graph feedback and retains recurrence within each column. "
             "All three arms share the initial weights, allocated parameter count, task wrapper and selected SelfOrg LR.", "",
             "Selection maximizes validation accuracy on Parity and A4 and minimizes validation MSE on ETTm1-H96. "
             "Ties use the smaller LR. Forecast uses the archived five-epoch sweep with the published early-stop rule, "
             "then trains the full recipe from the same seed at the selected LR. MQAR, SpeechCommands and LunarLander use fixed published rates. "
             "Archived AxiomNet v3 columns use each candidate's own previously selected LR. "
             f"The verified ETTm1 and SpeechCommands inputs match all {len(summary['provenance']['v3_matched_dataset_sha256'])} published data digests.", "",
             "## Held-out performance", "",
             "Accuracy is a fraction. PPO returns are means over 32 episodes per regime. MSE and MAE are lower-is-better. "
             "The JSON preserves unrounded values, raw signed deltas and Lunar per-episode return deltas where seeds can be verified. "
             "The archived v1 references are from v1 control for Lunar, v2's v1 reruns for tracking, and the public suite's AxiomNet rows for the supervised tasks.", "",
             "| Task | Held-out condition | Metric | SelfOrg | Static | NoFeedback | v3 Unified | v3 CleanGate | v1 |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary["rows"]:
        values = [f"{row['values'][arm]:.9g}" if arm in row["values"] else "—" for arm in (*ARMS, *ARCHIVE_ARMS)]
        lines.append(f"| {row['task']} | {row['regime']} | {row['metric']} | " + " | ".join(values) + " |")
    lines += ["", "### Paired comparisons", ""]
    for arm in (STATIC, DAG, *ARCHIVE_ARMS):
        paired = [(r, (r["values"][SELF] - r["values"][arm]) * (-1 if r["metric"] in ("mse", "mae") else 1))
                  for r in summary["rows"] if SELF in r["values"] and arm in r["values"]]
        if not paired:
            continue
        wins, losses = sum(v > 0 for _, v in paired), sum(v < 0 for _, v in paired)
        lines.append(f"- SelfOrg relative to {arm} improved {wins}, declined {losses}, and tied "
                     f"{len(paired) - wins - losses} of {len(paired)} metrics. Conditions and metrics within a task are correlated.")
    highlights = {"Parity": ("L256",), "A4": ("L128",), "MQAR-256": ("L512",),
                  "SpeechCommands-v2": ("clean", "noise_5db"), v3.LUNAR: ("nominal", "sensor_faults", "composite"),
                  v3.FORECAST: ("sensor_stress",)}
    lines += ["", "Raw deltas below subtract each reference from SelfOrg. Positive MSE deltas indicate higher error.", "",
              "| Task | Condition | Metric | Δ Static | Δ NoFeedback | Δ v3 Unified | Δ v3 CleanGate | Δ v1 |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for row in summary["rows"]:
        if row["regime"] not in highlights[row["task"]] or row["metric"] == "mae":
            continue
        delta = row["deltas"].get(SELF, {})
        values = [f"{delta[ref]:+.8g}" if ref in delta else "—" for ref in (STATIC, DAG, *ARCHIVE_ARMS)]
        lines.append(f"| {row['task']} | {row['regime']} | {row['metric']} | " + " | ".join(values) + " |")
    by_metric = {(r["task"], r["regime"], r["metric"]): r["values"] for r in summary["rows"]}
    parity = by_metric["Parity", "L256", "accuracy"]
    if all(parity.get(arm) == 1. for arm in ARMS):
        lines += ["", "Parity hit the accuracy ceiling with all three NeuroGraph variants. The extra columns and feedback produced no measured "
                  "accuracy gain at this ceiling."]
    a4 = by_metric["A4", "L128", "accuracy"]
    if all(arm in a4 for arm in ARMS):
        lines += ["", f"A4 L128 reached {a4[SELF]:.4%} with SelfOrg, {a4[STATIC]:.4%} with Static and {a4[DAG]:.4%} "
                  f"with NoFeedback. The strongest archived v3 candidate reached {max(a4[CLEAN], a4[UNIFIED]):.4%}. "
                  "Static closes most of the gap using the shared NeuroGraph column architecture and initial graph."]
    mqar = by_metric["MQAR-256", "L512", "accuracy"]
    if all(arm in mqar for arm in ARMS):
        lines += ["", f"MQAR L512 reached {mqar[SELF]:.4%} with SelfOrg, {mqar[STATIC]:.4%} with Static and {mqar[DAG]:.4%} "
                  f"with NoFeedback. The measured feedback contrast is {(mqar[SELF] - mqar[DAG]) * 100:+.4f} percentage points. "
                  "Enabling feedback changes the subsequent growth and pruning trajectory, so this contrast measures the whole intervention."]
    lunar = by_metric[v3.LUNAR, "nominal", "return"]
    if all(arm in lunar for arm in ARMS):
        lines += ["", f"Lunar nominal return changed by {lunar[SELF] - lunar[STATIC]:+.4f} from Static to SelfOrg and by "
                  f"{lunar[SELF] - lunar[DAG]:+.4f} from NoFeedback to SelfOrg. The SelfOrg return was "
                  f"{lunar[SELF] - lunar[UNIFIED]:+.4f} relative to archived v3 Unified."]
    clean = by_metric[v3.FORECAST, "clean", "mse"]
    stress = by_metric[v3.FORECAST, "sensor_stress", "mse"]
    if all(arm in clean for arm in ARMS):
        clean_arm = min(ARMS, key=clean.get)
        stress_arm = min(ARMS, key=stress.get)
        lines += ["", f"ETTm1 lowest NeuroGraph MSE was {clean[clean_arm]:.6f} ({LABELS[clean_arm]}) on clean data and "
                  f"{stress[stress_arm]:.6f} ({LABELS[stress_arm]}) under sensor stress."]
    audio = by_metric["SpeechCommands-v2", "noise_5db", "accuracy"]
    if all(arm in audio for arm in ARMS):
        audio_arm = max(ARMS, key=audio.get)
        lines += ["", f"At 5 dB noise, {LABELS[audio_arm]} led the NeuroGraph arms at {audio[audio_arm]:.4%}. "
                  f"SelfOrg scored {audio[SELF]:.4%}, and the strongest archived v3 candidate scored "
                  f"{max(audio[UNIFIED], audio[CLEAN]):.4%}."]
    lines += ["", "| Task | LR trials (validation) | Selected LR | Target | Allocated | Width / inner | Slots initially active / capacity |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for task, data in summary["tasks"].items():
        selection_data = data["lr_selection"]
        budget = data["budget"]
        trials = ", ".join(f"{r['lr']:g} ({next(iter(r['validation'].values())):.6g})" if r.get("validation") else
                           f"{r['lr']:g}" for r in data["trials"]) or "—"
        lr = f"{selection_data['lr']:g}" if selection_data else "—"
        capacity = "—" if not budget else ("3 / 6" if budget["target"] <= 200_000 else "4 / 8")
        shape = f"{budget['width']} / {budget['inner']}" if budget else "—"
        lines.append(f"| {task} | {trials} | {lr} | {budget.get('target', '—')} | {budget.get('parameters', '—')} | "
                     f"{shape} | {capacity} |")
    lines += ["", "## Topology evolution", "",
              "The PNG draws terminal SelfOrg graphs. Gold rings mark living columns born by mitosis. Dotted arrows show retired links "
              "absent at the terminal checkpoint. Crosses mark retired slots. The JSON also records the topology at the validation-selected checkpoint "
              "used for each held-out score. A reserved edge includes a newborn at zero admission and any fading edge awaiting release.", "",
              "| Task / variant | Alive initial → terminal (selected) | Inter-column active terminal / reserved | Feedback active | Largest terminal SCC | Sprouts F / FB | Mitoses | Edge / column retirements | Backbone MACs/tick selected / terminal |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for task, data in summary["tasks"].items():
        for family, arm in data["arms"].items():
            counts = arm["topology_counts"]
            initial, selected, terminal = (counts[f"{when}_topology"] for when in ("initial", "selected", "terminal"))
            events, sprouts = arm["event_counts"], arm["sprout_directions"]
            lines.append(f"| {task} / {LABELS[family]} | {initial['alive']} → {terminal['alive']} ({selected['alive']}) | "
                         f"{terminal['active_inter_edges']} / {terminal['inter_edges']} | {terminal['feedback_active']} | "
                         f"{terminal['largest_cyclic_scc']} | {sprouts.get('forward', 0)} / {sprouts.get('feedback', 0)} | "
                         f"{events.get('mitosis', 0)} | {events.get('edge_apoptosis', 0)} / {events.get('column_apoptosis', 0)} | "
                         f"{arm['selected_backbone_cost']['macs']:,} / {arm['terminal_backbone_cost']['macs']:,} |")
    lines += ["", "The controller budgets incoming edges (including IN) at four per column, reserved inter-column edges at `round(2.2 × alive)`, "
              "and reserved one-tick feedback edges at `max(2, alive)`. Multi-column SCCs contain at most two slots, "
              "and at least one living slot stays outside all feedback SCCs. A stronger proposal can initiate tapering of a weaker "
              "synapse while its budget slot remains occupied. A subsequent decision can fill the slot after zero-admission removal. "
              "Observed-gradient steps occur every 50 updates. Longer recipes space creation and retirement decisions across observation intervals. "
              "The caps apply throughout the admission ramps. Each change to a ramp or fade invalidates the corresponding CUDA Graph.", ""]
    for task, smoke in summary["smoke"].items():
        top = smoke["terminal"]
        lines.append(f"- {task} smoke ended with {top['active_inter_edges']} active inter-column edges across {top['alive']} live slots "
                     f"and a largest feedback SCC of {top['largest_cyclic_scc']}. Held-out loss moved from "
                     f"{smoke['first_heldout_loss']:.6g} to {smoke['last_heldout_loss']:.6g} over {smoke['steps']} updates.")
    lines += ["",
              "## Silicon timing audit", "",
              "N1X timing uses synchronized forward, cross entropy, backward and fused AdamW at batch 8 with BF16 autocast and FP32 recurrent state. "
              "Each row uses seven eager and twelve replay samples after three warmups. P99 is a descriptive sample quantile. "
              "Replay excludes capture, data loading, evaluation, topology edits and watched updates.", "",
              "| Sequence length | Arm | Eager p50 / p99 (ms) | Replay p50 / p99 (ms) | p50 speedup |",
              "|---:|---|---:|---:|---:|"]
    for length, entries in summary["timing"].get("lengths", {}).items():
        for arm, timing in entries.items():
            eager, replay = timing["eager"], timing["cuda_graph"]
            lines.append(f"| {length} | {arm.replace('_', ' ')} | {eager['p50_ms']:.3f} / {eager['p99_ms']:.3f} | "
                         f"{replay['p50_ms']:.3f} / {replay['p99_ms']:.3f} | {eager['p50_ms'] / replay['p50_ms']:.2f}× |")
    lines += ["", "| Task / variant | Wall seconds | Peak CUDA allocated (MiB) | Eager / watch / capture / replay |",
              "|---|---:|---:|---:|"]
    for task, data in summary["tasks"].items():
        for family, arm in data["arms"].items():
            counts = arm["cuda_training_steps"]
            counters = " / ".join(str(counts[key]) for key in ("eager", "watch", "captures", "replays")) if counts else "—"
            lines.append(f"| {task} / {LABELS[family]} | {arm['elapsed_seconds']:.2f} | "
                         f"{arm['peak_cuda_allocated_mib']:.1f} | {counters} |")
    lines += ["", "The timing gate compares eager and cached optimizer updates across a topology edit and two watched updates in FP32 and BF16. "
              "The held-out replay check changes weights, indices and topology between batches. See `verification.json` for tolerances, raw errors, "
              "runtime versions and GPU samples. Cell wall times include loaders, evaluation and checkpoint writes, and Lunar timing counters reflect the current process after any resume.", ""]
    resources = summary["resources"]
    if resources["gpu_telemetry"]:
        gpu = resources["gpu_telemetry"]
        lines += [f"The separate 20-second GPU sampling log recorded {gpu['samples']} samples, with observed peaks of "
                  f"{gpu['max_gpu_utilization_pct']}% device utilization, {gpu['max_gpu_memory_used_mib']:,} MiB device memory, "
                  f"and {gpu['max_gpu_smi_temperature_c']:.1f} °C. Samples include display activity and gaps between cells.", ""]
    if resources["overlaps"]:
        lines += ["The following cells overlapped. Their wall times include shared-device scheduling.", "",
                  *[f"- {' and '.join(row['cells'])} overlapped for {row['seconds']:.0f} seconds." for row in resources["overlaps"]], ""]
    for attempt in resources["checkpoint_interruptions"]:
        lines += [f"The parallel MQAR trial saved epoch {attempt['checkpoint_epoch']} before returning to the serial schedule. "
                  f"{attempt['reason']}", ""]
    lines += [
              "## Scope and limitations", "",
              "This is a single-seed matched pilot. The ablations estimate within-seed changes under this recipe and initial graph. "
              "They leave training-seed variability, behavior under independently tuned ablation LRs, and acceptance-cycle performance open. "
              "The archive comparisons combine architectural differences and the allocation of parameters across active and dormant slots. "
              "Backbone MAC counts omit task heads, non-MAC operations and memory traffic.", "",
              "`AGENTS.md` scope is offline training, simulation and evaluation only. A compiled vehicle runtime, RK3588 latency and resource budgets, "
              "hardware fault and recovery testing, and on-vehicle acceptance remain pending.", ""]
    if summary["pending"]:
        lines += ["## Pending measurements", "", *[f"- {item}" for item in summary["pending"]], ""]
    lines += ["## Reproduction", "",
              "From the worktree root inside WSL2, use the archived N1X environment and cached datasets.", "", "```bash",
              "entry=算法/脑区网络研究/runs/neurograph_v1/local.sh",
              "bash \"$entry\" verify_ng", "bash \"$entry\" run_ng", "bash \"$entry\" report_ng", "```", "",
              "The pilot reuses matching result records and resumes checkpoints under `.cache/neurograph_v1/pilot`. "
              "Each cell keeps its training log, source digests and plasticity history alongside the checkpoint.", "",
              "[Benchmark data](benchmark_summary.json) · [Verification](verification.json) · [Full-size figure](neurograph_v1_results.png)", ""]
    return "\n".join(lines)


def publish(allow_partial=False):
    data = assemble()
    if data["pending"] and not allow_partial:
        raise RuntimeError(f"Missing selected cells: {data['pending']}")
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    if len(body.encode("utf-8")) >= 2_000_000:
        raise RuntimeError("Summary exceeds decimal 2 MB")
    for name, value in (("benchmark_summary.json", body), ("README.md", markdown(data))):
        path = ng.HERE / name
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(value, encoding="utf-8")
        tmp.replace(path)
    render(data)
    print(f"Published {data['status']} NeuroGraph report ({len(body.encode('utf-8')):,} JSON bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Publish completed measurements while other cells are pending")
    args = parser.parse_args()
    publish(allow_partial=args.partial)
