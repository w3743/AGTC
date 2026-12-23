"""Publish the offline NeuroGraph v3 scorecard, provenance and topology evidence."""
import argparse
from collections import Counter
import math
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

import protocol_ng as ng


PRIMARY = dict(Parity=("L256", "accuracy"), A4=("L128", "accuracy"),
               **{"MQAR-256": ("L256", "accuracy"), "SpeechCommands-v2": ("clean", "accuracy"),
                  ng.v3.LUNAR: ("nominal", "return"), ng.v3.FORECAST: ("clean", "mse")})
SEEDS = (0, 1, 2)
AXIOM_UNIFIED = "AxiomV3-Unified"
AXIOM_CLEAN = "AxiomV3-CleanGate"
TASK_LABELS = {"SpeechCommands-v2": "SpeechCommands v2", ng.v3.LUNAR: "LunarLander v3"}
A_BASIS = ng.HERE / "diagnostic_probe.json"


def stat(samples):
    values = list(samples.values())
    complete = len(values) == len(SEEDS)
    return dict(values=samples, n=len(values), mean=mean(values) if complete else None,
                sd=stdev(values) if complete else None)


def score(row, regime, metric):
    return row.get("test", {}).get(regime, {}).get(metric) if row else None


def safe_relative(path):
    return path.relative_to(ng.ROOT).as_posix()


def compact(row, cell):
    path = cell.path / "result.json"
    keys = ("test", "validation", "task", "family", "seed", "lr", "stage", "width", "inner", "parameters",
            "gradient_steps", "selected_epoch", "selected_step", "selected_update", "selected_active_parameters",
            "selected_backbone_cost", "cuda_training_steps", "phase_cuda_steps", "hardware", "data",
            "initial_topology", "selected_topology", "terminal_topology", "gpu_before", "gpu_after",
            "peak_cuda_allocated_mib", "elapsed_seconds", "start_utc", "end_utc", "source_sha256",
            "checkpoint_sha256", "checkpoint_utc", "checkpoint_initial_cell_sources")
    output = {key: row[key] for key in keys if key in row}
    output["result"] = dict(path=safe_relative(path), sha256=ng.v3.digest(path))
    if cell.adaptive:
        path = cell.path / "plasticity.json"
        lifecycle = ng.v3.read(path)
        counts = Counter(event["kind"] for event in lifecycle["events"])
        sprouts = Counter("apical" if event["delay"] else "basal" for event in lifecycle["events"]
                          if event["kind"] == "sprout")
        output["plasticity"] = dict(path=safe_relative(path), sha256=ng.v3.digest(path),
                                    growth_stop=lifecycle["growth_stop"], freeze_step=lifecycle["freeze_step"],
                                    events=dict(counts), sprouts=dict(sprouts),
                                    nonfinite_diagnostics=lifecycle.get("nonfinite_diagnostics", []))
    return output


def established_results(baseline, task, clean):
    return {seed: baseline["cells"][task][str(seed)] for seed in SEEDS}, clean[task][AXIOM_CLEAN]


def stage_a_summary(diagnostic):
    probes = {}
    for key, row in diagnostic["probes"].items():
        spec = row["probe"]
        metric = "return" if spec["task"] == ng.v3.LUNAR else "accuracy"
        probes[key] = dict(spec=spec, status=row["status"], primary_regime=row["primary_metric"], metric=metric,
                           scores={regime: values.get(metric) for regime, values in row["test"].items()},
                           delta_vs_control=row["delta_vs_control"],
                           apical_sprout_steps=row.get("events", {}).get("apical_sprout_steps", []))
    return dict(status=diagnostic["status"], seed=0, gpu=diagnostic["provenance"]["gpu"],
                interpretation=diagnostic["interpretation"], probes=probes)


def assemble():
    archive_paths = {folder: ng.HERE.parent / folder / "benchmark_summary.json"
                     for folder in ("neurograph_v1", "neurograph_v2", "axiomnet_v3")}
    archives = {folder: ng.v3.read(path) for folder, path in archive_paths.items()}
    baseline = archives["axiomnet_v3"]
    clean = baseline["phase1"]["candidate_ablation"]
    diagnostic = ng.v3.read(A_BASIS)
    verification_path = ng.HERE / "verification.json"
    checks = ng.v3.read(verification_path) if verification_path.exists() else {"status": "pending", "gates": {}}
    verification = dict(status=checks["status"], gates={name: data["status"] for name, data in checks["gates"].items()})
    configurations = checks["gates"].get("integration", {}).get("results", {}).get("tasks", {})
    if verification_path.is_file():
        verification.update(path=safe_relative(verification_path), sha256=ng.v3.digest(verification_path))
    verification["n1x_timings"] = {name: checks["gates"][name]["results"] for name in ("cpu_timing", "gpu_timing")
                                   if checks["gates"].get(name, {}).get("status") == "passed"}
    if checks["status"] == "passed" and checks["environment"]["source_sha256"] != ng.verification_hashes():
        verification["status"] = "superseded"
    summary = dict(status="partial", scope="Offline research. RK3588 acceptance pending.",
                   sources_sha256=ng.source_hashes(), verification=verification, tasks={}, missing=[],
                   report_source_sha256=ng.v3.digest(ng.HERE / "report_ng.py"),
                   macro_residual_check=diagnostic["macro_residual_check"], stage_a=stage_a_summary(diagnostic),
                   archive_sha256={name: ng.v3.digest(path) for name, path in archive_paths.items()},
                   timing_by_host={"n1x": [], "rtx_5070_ti": []},
                   timing_scope="Per-cell elapsed training and evaluation time. N1X kernel and CPU latency is in verification.json.")
    remote_check = ng.CACHE / "preflight-5070ti.json"
    if remote_check.exists():
        remote_preflight = ng.v3.read(remote_check)
        if ng.compatible_sources(remote_preflight["source_sha256"]):
            summary["remote_preflight"] = remote_preflight
    overlap = archives["neurograph_v2"]["provenance"]["neurograph_v1_reported_gpu_overlap"]
    summary["archived_v1_timing_overlap"] = overlap
    schedule = {"n1x": {}, "rtx_5070_ti": {}}
    for task in ng.TASKS:
        regime, metric = PRIMARY[task]
        choice = ng.selection(task)
        trials = []
        for cell in ng.pilot(task):
            row = ng.record(cell)
            if row:
                trials.append(compact(row, cell))
        runs = dict.fromkeys(ng.FAMILIES)
        confirmations = dict.fromkeys(SEEDS)
        if choice is not None:
            for family in ng.FAMILIES:
                cell = ng.cell_for(task, family, choice["lr"])
                row = ng.record(cell)
                if row is not None:
                    runs[family] = compact(row, cell)
            confirmations[0] = runs[ng.SELF]
        rate = choice["lr"] if choice else ng.RATES[task][0] if len(ng.RATES[task]) == 1 else None
        if rate is not None:
            for seed in (1, 2):
                cell = ng.cell_for(task, ng.SELF, rate, seed=seed)
                row = ng.record(cell)
                if row is not None:
                    confirmations[seed] = compact(row, cell)
        if all(runs.values()):
            selforg, static, no_feedback = (runs[arm] for arm in ng.FAMILIES)
            if (selforg["initial_topology"] != static["initial_topology"]
                    or no_feedback["initial_topology"] != static["initial_topology"]
                    or static["initial_topology"] != static["terminal_topology"]
                    or any(edge["delay"] for edge in no_feedback["terminal_topology"]["edges"])):
                raise RuntimeError(f"Seed graph or topology ablation mismatch for {task}")
        missing = [f"{task}: {family} s0" for family, row in runs.items() if row is None]
        missing.extend(f"{task}: {ng.SELF} s{seed}" for seed in (1, 2) if confirmations[seed] is None)
        summary["missing"].extend(missing)
        axiom, clean_row = established_results(baseline, task, clean)
        archived_seed0 = {folder: archive["tasks"][task]["arms"] for folder, archive in archives.items()
                          if folder.startswith("neurograph")}
        historical_allocation = {family: row["parameters"] for arms in archived_seed0.values()
                                 for family, row in arms.items()}
        archived_n1x_timing = {family: row.get("elapsed_seconds") for arms in archived_seed0.values()
                               for family, row in arms.items()}
        archived_n1x_timing.update({AXIOM_UNIFIED: axiom[0].get("elapsed_seconds"),
                                    AXIOM_CLEAN: clean_row.get("elapsed_seconds")})
        comparison = []
        for archived_score in baseline["rows"]:
            if archived_score["task"] != task:
                continue
            r, m = archived_score["regime"], archived_score["metric"]
            comparison.append(dict(regime=r, metric=m, higher_is_better=m not in ("mse", "mae"),
                                   seed0={family: score(row, r, m) for family, row in runs.items()},
                                   selforg=stat({seed: value for seed, row in confirmations.items()
                                                 if (value := score(row, r, m)) is not None}),
                                   axiom_unified=stat({seed: score(row, r, m) for seed, row in axiom.items()}),
                                   axiom_cleangate_seed0=score(clean_row, r, m),
                                   prior_neurograph_seed0={ver: {family: score(row, r, m) for family, row in arms.items()}
                                                           for ver, arms in archived_seed0.items()}))
        for row in (*runs.values(), confirmations[1], confirmations[2]):
            if row is None:
                continue
            host = "rtx_5070_ti" if row["hardware"]["remote_gpu"] else "n1x"
            summary["timing_by_host"][host].append({key: row[key] for key in (
                "task", "family", "seed", "elapsed_seconds", "hardware", "gpu_before", "gpu_after", "start_utc", "end_utc")})
        for row in (*trials, *runs.values(), confirmations[1], confirmations[2]):
            if row is not None:
                host = "rtx_5070_ti" if row["hardware"]["remote_gpu"] else "n1x"
                schedule[host][row["result"]["path"]] = (row["start_utc"], row["end_utc"])
        summary["tasks"][task] = dict(primary=dict(regime=regime, metric=metric), allocation=configurations.get(task),
                                      selection=choice, lr_trials=trials,
                                      seed0=runs, selforg_seeds=confirmations, comparison=comparison,
                                      archived_n1x_seed0_wall_seconds=archived_n1x_timing,
                                      historical_neurograph_parameters=historical_allocation,
                                      comparators={AXIOM_UNIFIED: {seed: dict(lr=row["lr"], parameters=row["parameters"])
                                                                 for seed, row in axiom.items()},
                                                   AXIOM_CLEAN: dict(seed=0, lr=clean_row["lr"], parameters=clean_row["parameters"])})
    summary["schedule_audit"] = {}
    for host, ranges in schedule.items():
        intervals = sorted(ranges.values())
        if any(end > next_start for (_, end), (next_start, _) in zip(intervals, intervals[1:])):
            raise RuntimeError(f"Cell windows overlap on {host}")
        summary["schedule_audit"][host] = dict(completed_cells=len(ranges), overlapping_cells=0)
    if not summary["missing"] and verification["status"] == "passed":
        summary["status"] = "complete"
    return summary


def primary(task):
    return next(row for row in task["comparison"] if (row["regime"], row["metric"]) ==
                (task["primary"]["regime"], task["primary"]["metric"]))


COLORS = {"self": "#155e75", "static": "#9a3412", "no_feedback": "#9362aa",
          "unified": "#1e3a8a", "clean": "#59636f", "added": "#088382", "apical": "#b13a58", "seed": "#728395"}


def draw_scores(ax, task, results, accuracy_limits):
    row = primary(results)
    labels = ("SelfOrg · 3 seeds", "SelfOrg · s0", "Static · s0", "NoFeedback · s0", "Unified · 3 seeds", "CleanGate · s0")
    data = ((row["selforg"]["mean"], row["selforg"]["sd"], "self", "o"),
            (row["seed0"][ng.SELF], None, "self", "s"), (row["seed0"][ng.STATIC], None, "static", "s"),
            (row["seed0"][ng.NO_FEEDBACK], None, "no_feedback", "s"),
            (row["axiom_unified"]["mean"], row["axiom_unified"]["sd"], "unified", "o"),
            (row["axiom_cleangate_seed0"], None, "clean", "s"))
    scale = 100 if row["metric"] == "accuracy" else 1
    for level, (value, spread, color, marker) in enumerate(data):
        if value is None:
            ax.text(.02, level, "pending", transform=ax.get_yaxis_transform(), color="#8b98a5", fontsize=8)
        else:
            ax.errorbar(value * scale, level, xerr=None if spread is None else spread * scale, fmt=marker,
                        color=COLORS[color], markersize=5.8, capsize=3.5, elinewidth=1.2, zorder=3)
    units = {"accuracy": "Accuracy (%)", "return": "Mean episodic return", "mse": "MSE"}[row["metric"]]
    direction = "higher" if row["higher_is_better"] else "lower"
    ax.set_title(f"{TASK_LABELS.get(task, task)}  ·  {row['regime']}", loc="left", fontweight="bold", fontsize=10)
    ax.set_xlabel(f"{units} ({direction} is better)", fontsize=8)
    ax.set_yticks(range(len(data)), labels, fontsize=8)
    ax.set_ylim(len(data) - .5, -.5)
    if row["metric"] == "accuracy":
        ax.set_xlim(*accuracy_limits)
        ax.set_xticks(range(math.ceil(accuracy_limits[0] / 20) * 20, math.floor(accuracy_limits[1] / 20) * 20 + 1, 20))
    ax.grid(axis="x", alpha=.24, color="#7f92a8")
    ax.tick_params(axis="both", length=0, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_topology(ax, row):
    ax.set(xlim=(-.43, 4.43), ylim=(-1.45, 1.45))
    ax.axis("off")
    if row is None:
        ax.text(2, 0, "pending", ha="center", va="center", color="#8b98a5", fontsize=8)
        return
    graph = row["terminal_topology"]
    n = graph["capacity"]
    xy = {slot: (slot // 2 + 1, .75 if slot % 2 == 0 else -.75) for slot in range(n)}
    positions_out, positions_in = xy.copy(), xy.copy()
    positions_out[n], positions_in[n] = (4, 0), (0, 0)
    basal = {(e["src"], e["dst"]) for e in row["initial_topology"]["edges"]}
    for edge in graph["edges"]:
        s, d = edge["src"], edge["dst"]
        if edge["admission"] <= 0:
            continue
        start, end = positions_in[s], positions_out[d]
        delay = bool(edge["delay"])
        color = COLORS["apical" if delay else "seed" if (s, d) in basal else "added"]
        if s == d:
            sign = 1 if s % 2 == 0 else -1
            start, end = (start[0] - .17, start[1] + sign * .25), (end[0] + .17, end[1] + sign * .25)
            curvature = -1.1 * sign
        else:
            curvature = -.24 if delay else .09 if s < n and d == n else 0
        shrink = 2 if s == d else 8
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", color=color, connectionstyle=f"arc3,rad={curvature}",
                                     mutation_scale=8, shrinkA=shrink, shrinkB=shrink, linewidth=1.15,
                                     linestyle="--" if delay else "-", alpha=.85, zorder=2))
    for slot, (x, y) in xy.items():
        live = graph["alive"][slot]
        label = f"{'D' if slot % 2 == 0 else 'G'}{slot}"
        ax.text(x, y, label, fontsize=7.4, ha="center", va="center", zorder=4,
                color="#123047" if live else "#8795a3",
                bbox=dict(boxstyle="round,pad=.19", fc="#e0f2fe" if live else "#f5f7fa",
                          ec="#87a9bf" if live else "#d4dbe2", lw=.7))
    for x, label in ((0, "IN"), (4, "OUT")):
        ax.text(x, 0, label, ha="center", va="center", color="#12223a", fontsize=7.2,
                fontweight="bold", zorder=5, bbox=dict(boxstyle="round,pad=.15", fc="white", ec="#a5b3c4", lw=.7))


def render(summary):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#172637", "axes.labelcolor": "#293f54"})
    figure = plt.figure(figsize=(16.5, 11.4), facecolor="white")
    figure.text(.045, .962, "NeuroGraph v3", fontsize=25, weight="bold", va="top")
    figure.text(.045, .922, "Offline scorecard  |  Same-hardware Seed 0 ablations and three-seed confirmation",
                fontsize=11, color="#4d6278", va="top")
    scores = figure.add_gridspec(2, 3, left=.113, right=.977, bottom=.477, top=.875, hspace=.58, wspace=.42)
    accuracy_intervals = [stats for results in summary["tasks"].values() if primary(results)["metric"] == "accuracy"
                          for stats in (primary(results)["selforg"], primary(results)["axiom_unified"]) if stats["n"] == 3]
    low = min([0., *(100 * (stats["mean"] - stats["sd"]) for stats in accuracy_intervals)])
    high = max([100., *(100 * (stats["mean"] + stats["sd"]) for stats in accuracy_intervals)])
    accuracy_limits = (math.floor((low - 3) / 10) * 10 if low < 0 else 0,
                       math.ceil((high + 3) / 10) * 10 if high > 100 else 104)
    for i, (task, results) in enumerate(summary["tasks"].items()):
        draw_scores(figure.add_subplot(scores[i // 3, i % 3]), task, results, accuracy_limits)
    figure.text(.045, .416, "Terminal SelfOrg topology by task and seed", fontsize=14, weight="bold")
    figure.text(.045, .391, "D = Delta column   G = GRU column   Faint slots are dormant", fontsize=9, color="#4d6278")
    graphs = figure.add_gridspec(3, 6, left=.064, right=.979, bottom=.102, top=.355, hspace=.32, wspace=.14)
    for col, (task, results) in enumerate(summary["tasks"].items()):
        for seed in SEEDS:
            ax = figure.add_subplot(graphs[seed, col])
            draw_topology(ax, results["selforg_seeds"][seed])
            if seed == 0:
                ax.set_title(TASK_LABELS.get(task, task), fontsize=8.2, fontweight="bold", pad=2)
            if col == 0:
                ax.text(-.10, .50, f"s{seed}", transform=ax.transAxes, fontsize=9, va="center", weight="bold")
    legend = [Line2D([0], [0], color=COLORS[key], linestyle=style, label=label, linewidth=1.5)
              for key, style, label in (("seed", "-", "Seed edge"), ("added", "-", "Learned basal edge"),
                                        ("apical", "--", "Learned apical edge · one tick"))]
    figure.legend(handles=legend, loc="lower center", bbox_to_anchor=(.52, .064), ncol=3, frameon=False, fontsize=9)
    note = "Dots show mean ± sample SD where all three seeds are available. Squares show Seed 0."
    if low < 0 or high > 100:
        note += " Symmetric SD bars can extend beyond the accuracy scale of 0–100%."
    if summary["status"] != "complete":
        note += f"  Partial benchmark · {len(summary['missing'])} selected cells pending."
    figure.text(.045, .035, note, fontsize=8.6, color="#4d6278")
    figure.savefig(ng.HERE / "neurograph_v3_results.png", dpi=215, facecolor="white")
    plt.close(figure)


def format_score(value, metric):
    if value is None:
        return "Pending"
    return f"{100 * value:.2f}%" if metric == "accuracy" else f"{value:.4f}" if metric == "mse" else f"{value:.2f}"


def average(stats, metric):
    if stats["mean"] is None:
        return f"Pending (n={stats['n']}/3)"
    spread = f"{100 * stats['sd']:.2f} pp" if metric == "accuracy" else format_score(stats["sd"], metric)
    return f"{format_score(stats['mean'], metric)} ± {spread}"


def markdown(summary):
    check = summary["macro_residual_check"]
    lunar, mqar = check["trials"][ng.v3.LUNAR], check["trials"]["MQAR-256"]
    passed = sum(value == "passed" for value in summary["verification"]["gates"].values())
    lines = ["# NeuroGraph v3 · Milestone 1", "",
             f"Offline benchmark status **{summary['status']}**. N1X verification passed **{passed}/14** gates.", "",
             "## Primary held-out scores", "",
             "The Seed 0 ablations share initialization, data, configured training budget and the selected SelfOrg learning rate. "
             "SelfOrg can develop basal and one-tick apical edges. Static fixes the seed topology. NoFeedback allows basal plasticity.", "",
             "| Task and regime | SelfOrg s0 | Static s0 | NoFeedback s0 | SelfOrg mean ± SD | AxiomV3-Unified mean ± SD | AxiomV3-CleanGate s0 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, results in summary["tasks"].items():
        row = primary(results)
        metric = row["metric"]
        seed0 = [format_score(row["seed0"][family], metric) for family in ng.FAMILIES]
        values = [f"{name} {row['regime']} ({metric})", *seed0, average(row["selforg"], metric),
                  average(row["axiom_unified"], metric), format_score(row["axiom_cleangate_seed0"], metric)]
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(["", "Each uncertainty is the sample standard deviation across three training seeds. "
                  "The AxiomNet scores come from its archived suite. The JSON includes all held-out regimes, validation LR trials, "
                  "and earlier NeuroGraph Seed 0 results. Mixed-host SelfOrg means describe those observed seeds together. "
                  "They cannot disentangle training seed from host effects.", ""])
    if summary["missing"]:
        lines.extend([
            f"**{len(summary['missing'])} of 30 selected cells are pending.** The scorecard marks unavailable observations.", ""])
    flagged = [(task, row) for task, result in summary["tasks"].items()
               for row in (*result["lr_trials"], *result["seed0"].values(), *result["selforg_seeds"].values())
               if row and row.get("plasticity", {}).get("nonfinite_diagnostics")]
    if flagged:
        lines.extend(["The archived writer could not serialize nonfinite lifecycle numbers. The output revision records each "
                      "nonfinite value and its location in `plasticity.json`. Scores retain the strict finite-value check. "
                      "Each cell retains its actual source hashes and available resume-checkpoint digest.", ""])
        for task, family, seed, rate, count in sorted({(task, row["family"], row["seed"], row["lr"],
                                                       len(row["plasticity"]["nonfinite_diagnostics"])) for task, row in flagged}):
            lines.append(f"- {task} · {family} · s{seed} · LR {rate:g} · {count} nonfinite lifecycle diagnostics")
        lines.append("")
    allocations = {name: result["allocation"] for name, result in summary["tasks"].items() if result["allocation"]}
    if allocations:
        lines.extend(["## Matched allocations", "",
                      "The search maximizes width in multiples of eight with `inner >= width`, subject to a 1.10× "
                      "pairwise parameter cap against the task target and both Axiom v3 comparators. "
                      "The LunarLander macro-residual probe used width 32 and inner 96, as specified for that isolated check.", "",
                      "| Task | Width | Inner | Allocated parameters | Capacity | Seed slots |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for name, allocation in allocations.items():
            topology = allocation["seed_topology"]
            lines.append(f"| {name} | {allocation['width']} | {allocation['inner']} | {allocation['parameters']:,} "
                         f"| {topology['capacity']} | {sum(topology['alive'])} |")
        lines.append("")
        speech = allocations.get("SpeechCommands-v2")
        if speech:
            v2 = summary["tasks"]["SpeechCommands-v2"]["historical_neurograph_parameters"]["NeuroGraphV2-SelfOrg"]
            diff = 100 * (speech["parameters"] / v2 - 1)
            lines.extend([f"SpeechCommands v3 allocates {speech['parameters']:,} parameters, {diff:+.2f}% versus the "
                          f"archived v2 SelfOrg allocation of {v2:,}. Its Axiom v3 pairwise comparisons satisfy the cap above.", ""])
    lines.extend(["## Macro-residual decision", "",
                  f"Both isolated arms ran on N1X with the same Stage A initialization, Seed 0 and a 1.0 OUT gain. "
                  f"Enabling the residual changed LunarLander nominal mean return from {lunar['residual_off']:.2f} to "
                  f"{lunar['residual_on']:.2f} and MQAR L256 accuracy from {100*mqar['residual_off']:.2f}% to "
                  f"{100*mqar['residual_on']:.2f}%. The decision was **`macro_residual={check['adopt_macro_residual']}`**. "
                  "Adoption required a LunarLander improvement and at least 95% MQAR L256 accuracy.", "",
                  "## Stage A diagnostic context", "",
                  "- At width 72 and FFN width 80, the isolated dual-stream change raised MQAR Static L256 from 4.91% to 97.03%. "
                  "Standard dual-stream SelfOrg reached 98.36% L256 and 98.34% L512, with four apical sprouts. "
                  "The isolated 0.15 apical initialization reduced L256 accuracy by 48.23 percentage points.",
                  "- The matched A4 dual-stream arms at LR 0.003 gave 99.95% L128 for SelfOrg and 32.28% for Static.",
                  "- LunarLander dual-stream SelfOrg with three initial columns returned 109.12 in the nominal regime. "
                  "Matched Static returned 40.89.", "",
                  "## Hardware and timing", "",
                  "The results carry per-cell GPU name, operating system, Python, PyTorch, CUDA, cuDNN and Triton versions, "
                  "plus source and relevant data hashes. N1X and 5070 Ti elapsed times are in separate JSON groups. "
                  "The Seed 0 schedule uses one N1X cell at a time. The v1 archive records overlapping GPU work in three pairs, "
                  "so those durations cannot support a serial timing comparison. Hardware identity alone does not establish "
                  "matching GPU clocks, thermals or system load across archived runs.", ""])
    preflight = summary.get("remote_preflight")
    if preflight and preflight["failures"]:
        lines.append("The remote preflight reported the following task dependencies or data failures.")
        lines.append("")
        lines.extend(f"- `{task}` · {reason}" for task, reason in preflight["failures"].items())
        lines.append("")
    timings = summary["verification"]["n1x_timings"].get("gpu_timing")
    if timings:
        arms = timings["lengths"]["256"]
        lines.extend(["### N1X offline training-step latency", "",
                      f"The verification probe uses batch {timings['batch']}, length 256 and BF16 autocast. The timed step "
                      "includes forward, cross entropy, backward, fused AdamW and device synchronization. The SCC fixture "
                      "executes its cyclic columns tick by tick within the sequence.", "",
                      "| Architecture | Eager p50, ms | CUDA Graph replay p50, ms |",
                      "| --- | ---: | ---: |"])
        for name, label in (("axiom_v3_unified", "AxiomV3-Unified"), ("neurograph_dag", "NeuroGraph v3 DAG"),
                            ("neurograph_scc", "NeuroGraph v3 with feedback SCC")):
            row = arms[name]
            lines.append(f"| {label} | {row['eager']['p50_ms']:.2f} | {row['cuda_graph']['p50_ms']:.2f} |")
        lines.append("")
    lines.extend(["### Historical N1X Seed 0 wall time", "",
                  "The archive durations retain their original scheduling and operating conditions. The AxiomNet v3 suite supported "
                  "concurrent workers. Treat the values as recorded run durations.", "",
                  "| Task | NeuroGraph v3 SelfOrg | NeuroGraph v2 SelfOrg | NeuroGraph v1 SelfOrg | AxiomV3-Unified | AxiomV3-CleanGate |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for task, result in summary["tasks"].items():
        v3 = result["seed0"][ng.SELF]
        archive = result["archived_n1x_seed0_wall_seconds"]
        seconds = [v3["elapsed_seconds"] if v3 else None, *(archive.get(family) for family in (
            "NeuroGraphV2-SelfOrg", "NeuroGraph-SelfOrg", AXIOM_UNIFIED, AXIOM_CLEAN))]
        lines.append("| " + " | ".join([task, *(f"{value:.1f} s" if value is not None else "Pending" for value in seconds)]) + " |")
    lines.append("")
    for host, heading in (("n1x", "N1X cell wall time"), ("rtx_5070_ti", "RTX 5070 Ti cell wall time")):
        lines.extend([f"### {heading}", ""])
        rows = summary["timing_by_host"][host]
        if rows:
            lines.extend(["| Task | Arm | Seed | Seconds |", "| --- | --- | ---: | ---: |"])
            lines.extend(f"| {r['task']} | {r['family']} | {r['seed']} | {r['elapsed_seconds']:.1f} |" for r in rows)
        else:
            lines.append("No selected cells recorded yet.")
        lines.append("")
    lines.extend(["## Reproduction and RK3588 scope", "",
                  "Run `bash benchmark_local.sh verify_ng`, `bash benchmark_local.sh run_ng seed0`, and "
                  "`bash benchmark_local.sh report_ng` from this directory under WSL2. The Windows runner uses "
                  "`run_ng.py confirm --allow-remote-gpu` with the verified sources and the Seed 0 LR selections. "
                  "Use `protocol_ng.py --preflight` to check task inputs on the assigned device. "
                  "The local runner can fill remaining confirmation seeds after Seed 0 finishes.", "",
                  "The benchmark executes Python and GPU kernels offline. The graph uses fixed slot and edge capacities, "
                  "widths divisible by eight, independent basal and apical normalization, four-tap causal convolutions, "
                  "and one scheduled evaluation per active column per tick. At initialization, Delta and GRU columns only receive "
                  "input or a basal route from their own stream. The apical scale starts at 0.5. The developmental schedule stops "
                  "growth at 65% of planned updates and freezes topology at 82%. `total_steps=None` keeps plasticity open.", "",
                  "The binary export starts with `NGV3FP32`, a little-endian uint32 manifest length, a UTF-8 JSON manifest and "
                  "a 32-byte-aligned payload. The manifest describes row-major FP32 tensors, topology masks, admissions and static "
                  "schedule indices, with array offsets relative to the payload. It uses column kinds 1 for Delta and 2 for GRU. "
                  "Task encoders and heads are outside the core export.", "",
                  "RK3588 deployment, NEON implementation, target-device parity, performance budget, vehicle-loop timing, "
                  "fault recovery and real-time worst-case bounds remain pending under AGENTS.md. Verification timings characterize "
                  "this workstation only.", "",
                  "[Benchmark summary](benchmark_summary.json) · [Scorecard and topology](neurograph_v3_results.png) · "
                  "[Stage A and macro-residual results](diagnostic_probe.json) · [Verification gates](verification.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    summary = assemble()
    if summary["status"] != "complete" and not args.allow_partial:
        parser.error(f"Benchmark incomplete: {len(summary['missing'])} selected cells pending")
    path = ng.HERE / "benchmark_summary.json"
    ng.write_json(path, summary)
    if path.stat().st_size >= 2_000_000:
        raise RuntimeError(f"Report exceeds the 2 MB limit: {path}")
    render(summary)
    (ng.HERE / "README.md").write_text(markdown(summary), encoding="utf-8")
    print(f"Published {summary['status']} report with {len(summary['missing'])} pending cells")


if __name__ == "__main__":
    main()
