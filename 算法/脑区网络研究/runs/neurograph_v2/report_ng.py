#!/usr/bin/env python3
"""Publish the seed-0 matched benchmark, topology forensics, and N1X timing audit."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
from datetime import datetime
import math

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import torch

import protocol_ng as ng
from protocol_ng import v3
from run_ng import ARMS, DAG, MARKER, SELF, STATIC, cell_for, pilot, record, selection, sources
from models_v3 import CLEAN, UNIFIED
from selection_v3 import LUNAR_ARCHIVE

NG1 = "NeuroGraph-SelfOrg"
NG1_ARMS = (NG1, "NeuroGraph-Static", "NeuroGraph-NoFeedback")
AX1 = "AxiomNet v1"
PLOT_ARMS = (*ARMS, NG1, UNIFIED, CLEAN)
COLORS = dict(zip(PLOT_ARMS, ("#087d70", "#4c6f9c", "#c08028", "#78507c", "#454952", "#9b9eaa"), strict=True))
LABELS = dict(zip(PLOT_ARMS, ("v2 SelfOrg", "v2 Static", "v2 NoFeedback", "v1 SelfOrg",
                             "v3 Unified", "v3 CleanGate"), strict=True))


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

    live = {(e["src"], e["dst"]) for e in top["edges"] if e["admission"] > 0.
            and (e["src"] == n or top["column_admission"][e["src"]] > 0.)}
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
    fig.suptitle(f"NeuroGraph v2 on RTX Spark N1X   /   Seed 0{'   /   Partial results' if summary['pending'] else ''}",
                 x=.04, ha="left", fontsize=19, color="#183247", weight="bold")
    for i, task in enumerate(ng.TASKS):
        row, col = divmod(i, 3)
        score = fig.add_subplot(grid[row + 1, col])
        score.set_title(task, loc="left", fontweight="bold", pad=8)
        score.set_facecolor("white")
        rows = [r for r in summary["rows"] if r["task"] == task and r["metric"] != "mae"]
        for j, arm in enumerate(PLOT_ARMS):
            values = [r["values"].get(arm, math.nan) for r in rows]
            order = [k + .135 * (j - (len(PLOT_ARMS) - 1) / 2) for k in range(len(rows))]
            score.bar(order, values, width=.117, color=COLORS[arm], zorder=2)
        score.set_xticks(range(len(rows)), [r["regime"].replace("sensor_", "sensor\n").replace("time_", "time\n")
                                         for r in rows], fontsize=8)
        metric = rows[0]["metric"]
        score.set_ylabel({"accuracy": "Accuracy", "mse": "MSE ↓", "return": "Mean return"}[metric])
        if metric == "accuracy":
            score.set_ylim(0, 1.05)
        score.grid(axis="y", color="#dbe2e8", linewidth=.7, zorder=0)
        score.spines[["top", "right", "left"]].set_visible(False)
        draw_topology(fig.add_subplot(grid[row + 4, col]), task, summary["tasks"][task]["arms"].get(SELF))
    legend = [Line2D([0], [0], color=COLORS[a], lw=5, label=LABELS[a]) for a in PLOT_ARMS]
    metric_legend = fig.add_subplot(grid[0, :])
    metric_legend.axis("off")
    metric_legend.legend(handles=legend, loc="center", ncols=6, frameon=False, fontsize=10)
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
    path = ng.HERE / "neurograph_v2_results.png"
    temp = path.with_suffix(".tmp.png")
    fig.savefig(temp, dpi=160)
    temp.replace(path)
    plt.close(fig)



EDIT_KINDS = {"sprout", "mitosis", "edge_fade", "edge_apoptosis", "column_fade", "column_apoptosis"}
TOPOLOGY_EDITS = EDIT_KINDS | {"edge_admission", "column_admission"}


def lifecycle(cell, result):
    snapshots = {key: result[key] for key in ("initial_topology", "selected_topology", "terminal_topology")}
    out = dict(topologies=snapshots, topology_counts={key: topology_stats(t) for key, t in snapshots.items()})
    if cell.family == STATIC:
        distinct = list(snapshots.values())
        if any(t != distinct[0] for t in distinct[1:]):
            raise RuntimeError(f"Static topology changed for {cell.task}")
        return dict(out, event_counts={}, event_timeline=[])
    path = cell.path / "plasticity.json"
    data = v3.read(path)
    config = data["config"]
    events = data["events"]
    trajectory = [dict(update=t["update"], **topology_stats(t)) for t in data["snapshots"]]
    for t in trajectory:
        if (t["max_input_degree"] > config["max_in_degree_per_col"]
                or t["inter_edges"] > round(config["max_total_inter_edges_factor"] * t["alive"])
                or t["feedback_reserved"] > max(2, t["alive"]) or t["largest_cyclic_scc"] > 2
                or sum(map(len, t["cyclic_slots"])) >= t["alive"]
                or (cell.family == DAG and t["feedback_reserved"])):
            raise RuntimeError(f"Invalid topology in {cell.task}/{cell.family} at update {t['update']}")
    growth_stop, freeze = data["growth_stop"], data["freeze_step"]
    late_growth = [e for e in events if e["kind"] in {"sprout", "mitosis"} and e["update"] >= growth_stop]
    late_edits = [e for e in events if e["kind"] in TOPOLOGY_EDITS and e["update"] >= freeze]
    final_phase = result.get("phase_cuda_steps", {}).get("myelination", {})
    unsettled = [row for row in (*data["edges"], *data["columns"]) if row[-1]["phase"] != "steady"]
    if late_growth or late_edits or final_phase.get("watch", 0) or (data["index"] >= freeze and unsettled):
        raise RuntimeError(f"Unexpected critical-period transitions in {cell.task}/{cell.family}")
    return dict(out, config=config, event_counts=dict(Counter(e["kind"] for e in events)),
                retirement_causes=dict(Counter(e["cause"] for e in events if "cause" in e)),
                sprout_directions=dict(Counter("apical" if e["delay"] else "basal" for e in events
                                              if e["kind"] == "sprout")),
                event_timeline=[e for e in events if e["kind"] in EDIT_KINDS],
                d0_apical_sprout_steps=[e["update"] for e in events
                                      if e["kind"] == "sprout" and e["delay"] and e["dst"] == 0],
                topology_trajectory=trajectory, plasticity_sha256=v3.digest(path),
                development=dict(planned_steps=data["total_steps"], observed_steps=data["index"],
                                 growth_stop=growth_stop, freeze_step=freeze,
                                 frozen_updates=max(0, data["index"] - freeze + 1),
                                 late_growth=len(late_growth), late_edits=len(late_edits),
                                 last_edit=max((e["update"] for e in events if e["kind"] in TOPOLOGY_EDITS),
                                               default=None),
                                 terminal_transitions={
                                     "edges": dict(Counter(row[-1]["phase"] for row in data["edges"])),
                                     "columns": dict(Counter(row[-1]["phase"] for row in data["columns"])),
                                 }))


def resource_audit(runs):
    cells = sorted(runs, key=lambda r: r["start_utc"])
    overlaps = []
    for i, first in enumerate(cells):
        for second in cells[i + 1:]:
            if second["start_utc"] >= first["end_utc"]:
                break
            duration = (datetime.fromisoformat(min(first["end_utc"], second["end_utc"]))
                        - datetime.fromisoformat(second["start_utc"])).total_seconds()
            overlaps.append(dict(cells=[first["cell"], second["cell"]], seconds=duration))
    log = ng.CACHE / "gpu_telemetry.csv"
    sample = {}
    if log.is_file():
        fields = ("gpu_utilization_pct", "gpu_memory_mib", "memory_capacity_mib", "temperature_c", "sm_mhz", "watts")
        rows = []
        with log.open(encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream):
                if len(row) == 7 and row[0][:4].isdigit():
                    rows.append([field.strip().split()[0] for field in row[1:]])
        sample = dict(interval_seconds=20, samples=len(rows), path=str(log.relative_to(v3.ROOT)))
        for i, name in enumerate(fields):
            values = [float(row[i]) for row in rows if row[i].replace(".", "", 1).isdigit()]
            if values:
                sample[name] = dict(min=min(values), max=max(values))
    return dict(cells=cells, overlaps=overlaps, device_telemetry=sample)


def assemble():
    archive_paths = dict(neurograph_v1=ng.HERE.parent / "neurograph_v1" / "benchmark_summary.json",
                         axiomnet_v3=v3.HERE / "benchmark_summary.json",
                         axiomnet_v1=v3.V1 / "benchmark_summary.json",
                         axiomnet_v2=v3.V2 / "benchmark_summary.json",
                         public_v1=v3.PUBLIC / "benchmark_summary.json")
    prior, baseline, ax1, ax2, public = (v3.read(p) for p in archive_paths.values())
    ax2_rows = {(r["task"], r["regime"], r["metric"]): r for r in ax2["rows"]}
    old_rows = {(r["task"], r["regime"], r["metric"]): r for r in prior["rows"]}
    axiom_rows = {(r["task"], r["regime"], r["metric"]): r for r in baseline["rows"]}
    verified_path = ng.HERE / "verification.json"
    verified = v3.read(verified_path)
    verification = verified["gates"]
    data = verification.get("integration", {}).get("results", {}).get("archived_inputs", {})
    prior_data = prior["provenance"]["v3_matched_dataset_sha256"]
    if data and (data != prior_data or any(baseline["data"][k]["sha256"] != v for k, v in data.items())):
        raise RuntimeError("Current ETTm1/SpeechCommands digests differ from a published baseline")
    status = v3.read(MARKER) if MARKER.exists() else dict(status="pending", sessions=[])
    tasks, pending, rows, finished = {}, [], [], {}

    def mark(cell, result):
        finished[cell.path] = dict(cell=f"{cell.task} / {cell.family} / {cell.stage} / {cell.lr:g}",
                                   start_utc=result["start_utc"], end_utc=result["end_utc"])

    for task in ng.TASKS:
        selected = selection(task)
        ref = baseline["phase1"]["candidate_ablation"][task]
        archived = prior["tasks"][task]["arms"]
        tests = {family: ref[family]["test"] for family in (CLEAN, UNIFIED)}
        tests.update({family: archived[family]["test"] for family in NG1_ARMS})
        scored, trials = {}, []
        for cell in pilot(task):
            result = record(cell)
            if result is not None:
                mark(cell, result)
                trials.append({k: result[k] for k in
                               ("lr", "stage", "validation", "gradient_steps", "elapsed_seconds") if k in result})
        for family in ARMS if selected else ():
            cell = cell_for(task, family, selected["lr"])
            result = record(cell)
            if result is None:
                continue
            mark(cell, result)
            tests[family] = result["test"]
            keys = ("lr", "width", "inner", "parameters", "selected_active_parameters", "gradient_steps",
                    "epochs", "selected_epoch", "selected_step", "validation", "test", "selected_backbone_cost",
                    "cuda_training_steps", "elapsed_seconds", "peak_cuda_allocated_mib", "start_utc", "end_utc",
                    "gpu_before", "gpu_after", "phase_cuda_steps")
            terminal = terminal_cost(cell, result)
            active_total = result["parameters"] - terminal["allocated_parameters"] + terminal["active_parameters"]
            scored[family] = dict({k: result[k] for k in keys if k in result}, **lifecycle(cell, result),
                                  terminal_backbone_cost=terminal, terminal_active_parameters=active_total,
                                  result_sha256=v3.digest(cell.path / "result.json"))
        initial = [c["topologies"]["initial_topology"] for c in scored.values()]
        if initial and any(t != initial[0] for t in initial):
            raise RuntimeError(f"Initial topology differs across ablations for {task}")
        missing = [family for family in ARMS if family not in scored]
        pending.extend(f"{task}/{family}" for family in missing)
        baseline_keys = ("lr", "width", "inner", "parameters", "elapsed_seconds", "gradient_steps")
        tasks[task] = dict(recipe=recipe(task), selection=selected, lr_trials=trials, arms=scored, pending=missing,
                           budget={k: v for k, v in verification.get("integration", {}).get("results", {})
                                   .get("tasks", {}).get(task, {}).items() if k != "variants"},
                           neurograph_v1={f: {k: archived[f][k] for k in baseline_keys if k in archived[f]}
                                          for f in NG1_ARMS},
                           axiomnet_v3={f: {k: ref[f][k] for k in baseline_keys if k in ref[f]}
                                        for f in (UNIFIED, CLEAN)})
        for (old_task, regime, metric), old in old_rows.items():
            if old_task != task:
                continue
            if task == v3.LUNAR:
                ax1_stat = ax1["control"][LUNAR_ARCHIVE[regime]]["AxiomNet"]
            elif task in v3.TRACKING:
                ax1_stat = ax2_rows[task, regime, metric]["v1"]
            else:
                ax1_stat = public["metrics"][task]["AxiomNet"][f"{regime}/{metric}"]
            legacy = ax1_stat["seeds"][0]
            if legacy != old["values"][AX1] or legacy != axiom_rows[task, regime, metric]["v1"]["seeds"][0]:
                raise RuntimeError(f"AxiomNet v1 archive disagrees for {task}/{regime}/{metric}")
            values = {family: values[regime][metric] for family, values in tests.items()}
            for family in (*NG1_ARMS, UNIFIED, CLEAN):
                if values[family] != old["values"][family]:
                    raise RuntimeError(f"Archive metric disagrees for {task}/{regime}/{family}")
            values[AX1] = legacy
            deltas = {f: {ref: values[f] - val for ref, val in values.items() if ref != f} for f in scored}
            row = dict(task=task, regime=regime, metric=metric, values=values, deltas=deltas,
                       direction="lower" if metric in ("mae", "mse") else "higher",
                       axiomnet_v1_origin=old["v1_origin"])
            if task == v3.LUNAR:
                paired = {}
                for family in scored:
                    a = tests[family][regime]
                    paired[family] = {}
                    for other, b in tests.items():
                        if other == family:
                            continue
                        b = b[regime]
                        if a["seeds"] != b["seeds"]:
                            raise RuntimeError(f"Different LunarLander episode seeds for {family}/{other}")
                        paired[family][other] = [x - y for x, y in zip(a["returns"], b["returns"], strict=True)]
                row["paired_episode_return_deltas"] = paired
            rows.append(row)
    resources = resource_audit(finished.values())
    if resources["overlaps"]:
        raise RuntimeError("Training cell wall-clock intervals overlap")
    return dict(status="complete" if not pending and status["status"] == "complete" else "partial", seed=0,
                completed_runs=len(finished), expected_runs=sum(map(len, ng.RATES.values())) + 1 + 2 * len(ng.TASKS),
                tasks=tasks, rows=rows, pending=pending, resources=resources,
                timing={name: verification.get(name, {}).get("results", {}) for name in ("cpu_timing", "gpu_timing")},
                provenance=dict(scheduler=status, datasets=data, verification_status=verified["status"],
                                verification_sha256=v3.digest(verified_path),
                                gates={k: row["status"] for k, row in verification.items()},
                                training_source_sha256=sources(), report_source_sha256=v3.digest(ng.HERE / "report_ng.py"),
                                baseline_summary_sha256={k: v3.digest(p) for k, p in archive_paths.items()},
                                neurograph_v1_reported_gpu_overlap=prior["resources"]["overlaps"]))



def markdown(summary):
    tasks = summary["tasks"]
    gates = summary["provenance"]["gates"]
    completed = sum(len(t["arms"]) for t in tasks.values())
    lines = [
        "# NeuroGraph v2 on RTX Spark N1X", "",
        f"Seed-0 offline experiment under WSL2. Suite status **{summary['status']}**. "
        f"{completed}/18 selected cells and {summary['completed_runs']}/{summary['expected_runs']} runs "
        f"including learning-rate trials. {sum(v == 'passed' for v in gates.values())}/14 verification gates passed.",
        "",
        "NeuroGraph v2 gives each column independently normalized basal and apical input. The signed delayed input "
        "is an RMS-bounded residual whose learned per-column scale starts at 0.5 before tanh. Basal routes include IN "
        "and forward edges. The four-tap causal GRU input starts at identity and carries three normalized samples "
        "with reset masking. Seed input reaches GRUs through sensory Delta columns. Direct IN-to-GRU edges remain "
        "eligible for salience-based growth.",
        "",
        "Static holds the seed topology. NoFeedback permits mitosis and basal edge changes and keeps recurrence "
        "inside each column. The experiments use the same training seeds, data order, horizons, evaluation splits, "
        "stress protocols and selection criteria as the archived recipes. Each v2 ablation uses the selected v2 "
        "SelfOrg LR. The archived v1 and v3 arms retain their own published learning rates and allocated widths. "
        "Accuracy differences are percentage points. MSE and MAE differences are signed in native units, so lower "
        "scores favor the new arm. LunarLander deltas are in return points.",
        "",
    ]

    def value(numbers, arm, metric, delta=False):
        if arm not in numbers:
            return "pending"
        number = numbers[arm]
        style = ("+.2f" if delta else ".2f") if metric in ("accuracy", "return") else ("+.4f" if delta else ".4f")
        if metric == "accuracy":
            number *= 100
        return format(number, style)

    lines.extend([
        "## NeuroGraph v2 versus NeuroGraph v1", "",
        "| Task / regime / metric | v2 SelfOrg | v2 Static | v2 NoFeedback | v1 SelfOrg | SelfOrg Δ |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in summary["rows"]:
        metric = row["metric"]
        scores = [value(row["values"], a, metric) for a in (*ARMS, NG1)]
        delta = value(row["deltas"].get(SELF, {}), NG1, metric, True)
        lines.append(f"| {row['task']} / {row['regime']} / {metric} | " + " | ".join([*scores, delta]) + " |")
    lines.extend([
        "", "## NeuroGraph v2 SelfOrg versus AxiomNet", "",
        "| Task / regime / metric | v2 SelfOrg | v3 Unified | Δ Unified | v3 CleanGate | Δ CleanGate | AxiomNet v1 | Δ v1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary["rows"]:
        metric = row["metric"]
        scores = [value(row["values"], SELF, metric)]
        for arm in (UNIFIED, CLEAN, AX1):
            scores += [value(row["values"], arm, metric), value(row["deltas"].get(SELF, {}), arm, metric, True)]
        lines.append(f"| {row['task']} / {row['regime']} / {metric} | " + " | ".join(scores) + " |")
    diagnostics = {
        ("A4", "L128", "accuracy"): "A4 length extrapolation",
        ("MQAR-256", "L256", "accuracy"): "MQAR associative recall",
        ("SpeechCommands-v2", "noise_5db", "accuracy"): "SpeechCommands 5 dB noise",
        (v3.LUNAR, "nominal", "return"): "LunarLander nominal return",
        (v3.FORECAST, "clean", "mse"): "ETTm1 clean fit",
    }
    highlights = []
    for row in summary["rows"]:
        name = diagnostics.get((row["task"], row["regime"], row["metric"]))
        if name is None or SELF not in row["values"]:
            continue
        metric, scores, delta = row["metric"], row["values"], row["deltas"][SELF]
        message = f"- {name}. v2 SelfOrg {value(scores, SELF, metric)} (Δ {value(delta, NG1, metric, True)} vs v1 SelfOrg)."
        if DAG in scores:
            message += f" v2 NoFeedback scored {value(scores, DAG, metric)}."
        highlights.append(message)
    if highlights:
        lines += ["", *highlights]
    lines.extend([
        "", "The JSON includes every inspected metric for all v2 and v1 arms, all signed deltas and paired "
        "LunarLander episode returns against the baselines with published episode-level data. Accuracy scores and "
        "deltas are stored as fractions. The PNG shows the six scorecard series and terminal SelfOrg graphs.",
        "", "## Allocated capacity, active work and LR selection", "",
        "| Task | Seed / capacity | Width / FFN | v2 allocated | v3 Unified / CleanGate | LR trials and selected LR |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for task, item in tasks.items():
        b = item["budget"]
        if not b:
            continue
        selected = item["selection"]
        slots = (2, 4) if b["target"] <= 80_000 else (3, 6) if b["target"] <= 250_000 else (4, 6)
        widths = f"{b['width']} / {b['inner']}"
        base = b["baselines"]
        candidates = ", ".join(
            f"{t['lr']:g} → {next(iter(t['validation'].values())):.5f}" if t.get("validation") else f"{t['lr']:g}"
            for t in item["lr_trials"]
        )
        lr = f"{candidates} · selected {selected['lr']:g}" if selected else candidates or "pending"
        lines.append(f"| {task} | {slots[0]} / {slots[1]} | {widths} | {b['parameters']:,} | "
                     f"{base[UNIFIED]:,} / {base[CLEAN]:,} | {lr} |")
    lines.extend([
        "", "| Task / arm | Active model params selected → terminal | Backbone MACs/tick selected → terminal |",
        "|---|---:|---:|",
    ])
    for task, item in tasks.items():
        for arm, row in item["arms"].items():
            sel, terminal = row["selected_backbone_cost"], row["terminal_backbone_cost"]
            lines.append(f"| {task} / {LABELS[arm]} | {row['selected_active_parameters']:,} → "
                         f"{row['terminal_active_parameters']:,} | {sel['macs']:,} → {terminal['macs']:,} |")
    lines.extend([
        "", "Allocated counts include every dormant slot and task wrapper. Active parameter counts include live "
        "columns, participating route parameters and the task wrapper. The MAC proxy measures scheduled backbone "
        "projections and route mixing per example per tick. Elementwise norms, sorting, activation functions, "
        "memory traffic and task wrappers contribute additional runtime.", "",
        "## Development and topology churn", "",
        "An outgoing ramp suspends the source column's memory aging. A newborn edge starts aging after its last "
        "ramp observation. Newborns receive six full post-ramp observations before they can expire. Learning "
        "updates 0–65% permit growth and memory-based retirement. Growth closes at ceil(0.65 × planned updates), "
        "and edits close at ceil(0.82 × planned updates). Consolidation finishes in-flight ramps and fades. "
        "The controller starts a new retirement only when the remaining observation intervals can finish it. "
        "The forecast early-stopping rule can end a run before reaching its planned phase boundary.",
        "",
        "| Task / arm | Basal / apical sprouts | Mitoses / column deaths | Edge deaths | Live seed → selected → terminal | Freeze / last edit |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for task, item in tasks.items():
        for arm, row in item["arms"].items():
            events, dirs = row["event_counts"], row.get("sprout_directions", {})
            live = [row["topology_counts"][f"{phase}_topology"]["alive"] for phase in ("initial", "selected", "terminal")]
            phase = row.get("development", {})
            lines.append(f"| {task} / {LABELS[arm]} | {dirs.get('basal', 0)} / {dirs.get('apical', 0)} | "
                         f"{events.get('mitosis', 0)} / {events.get('column_apoptosis', 0)} | "
                         f"{events.get('edge_apoptosis', 0)} | {' → '.join(map(str, live))} | "
                         f"{phase.get('freeze_step', '—')} / {phase.get('last_edit') or '—'} |")
    mqar = tasks["MQAR-256"]["arms"].get(SELF)
    if mqar:
        d0_steps = ", ".join(str(step) for step in mqar["d0_apical_sprout_steps"]) or "none"
        lines.extend(["", f"MQAR-256 SelfOrg reserved delayed edges into D0 at optimizer steps {d0_steps}. "
                      "A delayed edge can still affect the column through its residual. Its arrival leaves the "
                      "basal simplex invariant, as checked in the isolation gate."])
    speech = tasks["SpeechCommands-v2"]["arms"].get(SELF)
    if speech:
        events = speech["event_counts"]
        births, deaths = events.get("mitosis", 0), events.get("column_apoptosis", 0)
        lines.extend(["", "SpeechCommands SelfOrg v1 recorded 12 column births and 11 column deaths. "
                      f"v2 recorded {births} births and {deaths} deaths "
                      f"over {speech['gradient_steps']:,} optimizer steps. The JSON gives edit timestamps, "
                      "individual retirement causes and terminal graphs."])
    lines.extend([
        "", "For each target d, the basal mask is the set of admitted sources with s = IN or s < d. "
        "The apical mask is the set of admitted sources with d ≤ s < capacity. At fixed query and basal "
        "parameters, every basal score and every basal mask bit is invariant under changes to the apical mask, "
        "keys and admissions. Entmax therefore returns identical weights at every basal position. The apical "
        "scatter adds exactly zero there. The CPU and CUDA gate checks both sprouting and activation. "
        "When a column has no active apical edge, the model skips its feedback projection and residual.",
        "",
        "For apical raw mean square m, the residual RMS is |tanh(scale)| × sqrt(m / (1 + m)), which is below 1. "
        "A newly reserved edge at zero admission causes an exact zero output jump and receives a zero gain "
        "gradient at that instant. The gate checks a nonzero gain gradient once its admission and route support "
        "are positive while its gain remains zero. The dormant-edge salience test compares the three-factor "
        "score against autograd, including the apical-normalization Jacobian and delayed reset masking.", "",
        "## Silicon timing audit", "",
        "| Task / arm | Wall seconds | Peak CUDA allocated MiB | Eager / watch / capture / replay |",
        "|---|---:|---:|---:|",
    ])
    for task, item in tasks.items():
        for arm, row in item["arms"].items():
            c = row["cuda_training_steps"] or {}
            counts = " / ".join(str(c.get(k, "—")) for k in ("eager", "watch", "captures", "replays"))
            lines.append(f"| {task} / {LABELS[arm]} | {row['elapsed_seconds']:.2f} | "
                         f"{row['peak_cuda_allocated_mib']:.1f} | {counts} |")
    lines += ["", "| Adaptive arm / task | Myelination replay / warmup / remainder / watch |",
              "|---|---:|"]
    for task, item in tasks.items():
        for arm, row in item["arms"].items():
            if "development" not in row:
                continue
            phase = row.get("phase_cuda_steps", {}).get("myelination", {})
            counts = " / ".join(str(phase.get(k, 0)) for k in ("replay", "warmup", "remainder", "watch"))
            lines.append(f"| {LABELS[arm]} / {task} | {counts} |")
    resources = summary["resources"]
    lines.extend(["", f"The single-worker scheduler recorded {len(resources['overlaps'])} overlapping v2 "
                  "cell intervals. Wall time includes data loading, held-out scoring and checkpoint I/O. "
                  "Cold Python startup occurs between the recorded cell intervals. "
                  "Display activity shares the device. Published v1 includes overlapping cells, so its wall times "
                  "describe that recorded run configuration. CUDA capture calls are setup events. Evaluation, "
                  "remainder batches and post-resume warmups are tracked separately from capture-eligible full "
                  "batches. Process peak memory is distinct from device memory sampled by NVIDIA-SMI.", ""])
    lines += ["", "| SelfOrg task | v2 wall s | v1 wall s | v3 Unified wall s | v3 CleanGate wall s |",
              "|---|---:|---:|---:|---:|"]
    for task, item in tasks.items():
        v2 = item["arms"].get(SELF, {}).get("elapsed_seconds")
        old = item["neurograph_v1"][NG1].get("elapsed_seconds")
        u = item["axiomnet_v3"][UNIFIED].get("elapsed_seconds")
        c = item["axiomnet_v3"][CLEAN].get("elapsed_seconds")
        times = " | ".join("pending" if t is None else f"{t:.2f}" for t in (v2, old, u, c))
        lines.append(f"| {task} | {times} |")
    lines.append("")
    cpu = summary["timing"]["cpu_timing"].get("arms", {})
    if cpu:
        lines += ["| CPU streaming arm | p50 ms | p99 ms | samples |", "|---|---:|---:|---:|"]
        lines += [f"| {name} | {r['p50_ms']:.3f} | {r['p99_ms']:.3f} | {r['n']} |" for name, r in cpu.items()]
    gpu = summary["timing"]["gpu_timing"].get("lengths", {})
    if gpu:
        lines += ["", "| GPU training arm / T | eager p50 / p99 ms | replay p50 / p99 ms | eager / replay n |",
                  "|---|---:|---:|---:|"]
        for length, arms in gpu.items():
            for name, r in arms.items():
                eager, replay = r["eager"], r["cuda_graph"]
                lines.append(f"| {name} / {length} | {eager['p50_ms']:.3f} / {eager['p99_ms']:.3f} | "
                             f"{replay['p50_ms']:.3f} / {replay['p99_ms']:.3f} | {eager['n']} / {replay['n']} |")
    device = resources["device_telemetry"]
    if device:
        ranges = ", ".join(f"{k} {v['min']:g}–{v['max']:g}" for k, v in device.items() if isinstance(v, dict))
        lines.extend(["", f"NVIDIA-SMI logged {device['samples']} samples at {device['interval_seconds']} s intervals. "
                      f"Observed ranges were {ranges}."])
    pending = summary["pending"]
    if pending:
        lines.extend(["", "## Pending cells", "", *[f"- {cell}" for cell in pending]])
    lines.extend([
        "", "## Experimental and AGENTS.md scope", "",
        "This pilot uses one training seed. The difference between SelfOrg and NoFeedback also includes their "
        "resulting differences in basal routing, births and retirements. The four changes together distinguish "
        "v2 from v1. Architecture-specific attribution and training-seed variability need separate experiments.",
        "",
        "Python, PyTorch and Triton in this directory support offline development-machine research under AGENTS.md. "
        "RK3588 deployment, acceptance, control deadlines, worst-case latency bounds, thermal and fault recovery "
        "tests remain open. Any deployment requires an approved compiled vehicle runtime and target hardware "
        "measurement.", "",
        "Reproduce with local.sh verify_ng, local.sh run_ng and local.sh report_ng on the N1X WSL worktree. "
        "Verification includes exact CPU/CUDA handoffs, FP32 stream parity, Triton backward, salience, replay "
        "equivalence, maturation and the dataset/budget checks. Source hashes, test intervals and held-out results "
        "are recorded in benchmark_summary.json and verification.json.", "",
    ])
    return "\n".join(lines)


def publish(allow_partial=False):
    summary = assemble()
    if summary["status"] != "complete" and not allow_partial:
        raise RuntimeError("The benchmark is incomplete. Use --allow-partial for the measured subset.")
    path = ng.HERE / "benchmark_summary.json"
    ng.write_json(path, summary)
    if path.stat().st_size >= 2_000_000:
        raise RuntimeError("The benchmark summary exceeds 2 MB")
    render(summary)
    readme = ng.HERE / "README.md"
    tmp = readme.with_suffix(".tmp")
    tmp.write_text(markdown(summary), encoding="utf-8")
    tmp.replace(readme)
    print(f"Published {summary['status']} seed-0 report with {summary['completed_runs']} runs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true")
    publish(parser.parse_args().allow_partial)
