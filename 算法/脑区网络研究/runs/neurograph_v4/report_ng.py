"""Publish the offline comparison with per-cell evidence, statistics and graphs."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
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
            "checkpoint_sha256", "checkpoint_utc", "checkpoint_initial_cell_sources", "cross_stream", "gpu_identity",
            "execution_recovery")
    output = {key: row[key] for key in keys if key in row}
    output["result"] = dict(path=safe_relative(path), sha256=ng.v3.digest(path))
    if recovery := row.get("execution_recovery"):
        if ng.v3.digest(ng.ROOT / recovery["script"]) != recovery["script_sha256"]:
            raise RuntimeError(f"Recovery program changed after the run at {path}")
        output["attempt_logs"] = [artifact(log) for log in sorted(cell.path.glob("*.log"))]
    if cell.adaptive:
        path = cell.path / "plasticity.json"
        lifecycle = ng.v3.read(path)
        counts = Counter(event["kind"] for event in lifecycle["events"])
        kinds = row["terminal_topology"]["kinds"]
        def compartment(event):
            src, dst = event["src"], event["dst"]
            if event["delay"]:
                return "apical_delayed"
            if row["cross_stream"] and src < dst < len(kinds) and kinds[src] != kinds[dst]:
                return "modulatory_cross_stream"
            return "basal"
        sprouts = Counter(compartment(event) for event in lifecycle["events"] if event["kind"] == "sprout")
        output["plasticity"] = dict(path=safe_relative(path), sha256=ng.v3.digest(path),
                                    growth_stop=lifecycle["growth_stop"], freeze_step=lifecycle["freeze_step"],
                                    events=dict(counts), sprouts=dict(sprouts),
                                    nonfinite_diagnostics=lifecycle.get("nonfinite_diagnostics", []))
    return output


def artifact(path):
    return dict(path=safe_relative(path), sha256=ng.v3.digest(path)) if path.is_file() else None


def assemble():
    versions = ("neurograph_v1", "neurograph_v2", "neurograph_v3", "axiomnet_v3")
    paths = {version: ng.HERE.parent / version / "benchmark_summary.json" for version in versions}
    archives = {version: ng.v3.read(path) for version, path in paths.items()}
    gate = ng.v3.read(ng.GATE) if ng.GATE.is_file() else {"status": "pending"}
    verification_path = ng.HERE / "verification.json"
    initial_verification_path = ng.CACHE / "verification-initial-n1x.json"
    verify = ng.v3.read(verification_path) if verification_path.is_file() else {"status": "pending", "gates": {}}
    locked = ng.decision() if gate["status"] == "complete" else None
    if verify["status"] == "passed" and (
            locked is None or verify["environment"]["source_sha256"] != ng.verification_hashes()
            or verify["environment"].get("gpu_identity") != ng.gpu_identity()
            or len(verify["gates"]) != 15 or any(row["status"] != "passed" for row in verify["gates"].values())):
        verify["status"] = "superseded"
    isolation_scores = {group: {name: {key: arm["primary_score"] for key, arm in pair.items() if key != "effect"}
                                | {"effect": pair.get("effect")} for name, pair in gate.get(group, {}).items()}
                        for group in ("H1", "H2")}
    integration = verify["gates"].get("integration", {}).get("results", {})
    isolation_check = verify["gates"].get("cross_stream_isolation", {}).get("results", {})
    sessions = {}
    for phase in ("seed0", "confirm"):
        path = ng.CACHE / f"{phase}-n1x.json"
        if not path.is_file():
            continue
        payload = ng.v3.read(path)
        if locked and payload.get("source_sha256") == ng.source_hashes():
            sessions[phase] = dict(
                status=payload["status"], start_utc=payload["start_utc"], end_utc=payload.get("end_utc"),
                failures=payload.get("failures", []), evidence=artifact(path),
                telemetry=artifact(path.with_name(f"{path.stem}-telemetry.csv")),
            )
    summary = dict(status="partial", scope="Offline research. RK3588 performance and vehicle acceptance pending.",
                   isolation=dict(status=gate["status"], evidence=artifact(ng.GATE), decision=locked,
                                  candidates=gate.get("allocation_matrix"), criteria=gate.get("criteria"),
                                  scores=isolation_scores, H1=gate.get("H1_decision"), H2=gate.get("H2_decision")),
                   verification=dict(status=verify["status"], evidence=artifact(verification_path),
                                     initial_evidence=artifact(initial_verification_path),
                                     gates={key: row["status"] for key, row in verify["gates"].items()},
                                     static_export=integration.get("static_export"), cross_stream_isolation=isolation_check),
                   archive={name: artifact(path) for name, path in paths.items()},
                   source_sha256=ng.source_hashes() if locked else None,
                   report_source_sha256=ng.v3.digest(Path(__file__)), tasks={}, missing=[],
                   gpu_identity=ng.gpu_identity(), timing_by_host={"n1x": []},
                   sessions=sessions,
                   prior_v3_timing_cell_counts={host: len(cells) for host, cells in
                                                archives["neurograph_v3"]["timing_by_host"].items()})
    intervals = {}
    for group in ("H1", "H2"):
        for pair in gate.get(group, {}).values():
            for arm in ("control", "treatment"):
                row = pair.get(arm, {})
                if all(key in row for key in ("raw_result", "start_utc", "end_utc")):
                    intervals[row["raw_result"]] = (row["start_utc"], row["end_utc"])
    if verify["status"] == "passed":
        environment = verify["environment"]
        intervals["verification"] = (environment["start_utc"], environment["end_utc"])
    if initial_verification_path.is_file():
        initial = ng.v3.read(initial_verification_path)
        environment = initial["environment"]
        intervals["initial_verification"] = (environment["start_utc"], environment["end_utc"])
    for task in ng.TASKS:
        regime, metric = PRIMARY[task]
        choice = ng.selection(task) if locked else None
        arms = dict.fromkeys(ng.FAMILIES)
        seeds = dict.fromkeys(SEEDS)
        trials = []
        if locked:
            for cell in ng.pilot(task):
                row = ng.record(cell)
                if row:
                    trials.append(compact(row, cell))
            if choice:
                for family in arms:
                    cell = ng.cell_for(task, family, choice["lr"])
                    row = ng.record(cell)
                    arms[family] = compact(row, cell) if row else None
                seeds[0] = arms[ng.SELF]
            lr = choice["lr"] if choice else ng.RATES[task][0] if len(ng.RATES[task]) == 1 else None
            if lr is not None:
                for seed in (1, 2):
                    cell = ng.cell_for(task, ng.SELF, lr, seed=seed)
                    row = ng.record(cell)
                    seeds[seed] = compact(row, cell) if row else None
        if all(arms.values()):
            selforg, static, no_feedback = (arms[family] for family in ng.FAMILIES)
            if (selforg["initial_topology"] != static["initial_topology"]
                    or no_feedback["initial_topology"] != static["initial_topology"]
                    or static["initial_topology"] != static["terminal_topology"]
                    or any(edge["delay"] for edge in no_feedback["terminal_topology"]["edges"])):
                raise RuntimeError(f"Seed graph or topology ablation mismatch on {task}")
        summary["missing"].extend(f"{task} {family} s0" for family, row in arms.items() if row is None)
        summary["missing"].extend(f"{task} {ng.SELF} s{seed}" for seed in (1, 2) if seeds[seed] is None)
        preceding = archives["neurograph_v3"]["tasks"][task]["selforg_seeds"]
        axiom = archives["axiomnet_v3"]
        unified = axiom["cells"][task]
        prior = {ver: archives[ver]["tasks"][task]["arms"] for ver in ("neurograph_v1", "neurograph_v2")}
        comparison = []
        for check in axiom["rows"]:
            if check["task"] != task:
                continue
            r, m = check["regime"], check["metric"]
            def per_seed(cells):
                return stat({str(seed): value for seed, row in cells.items() if (value := score(row, r, m)) is not None})
            comparison.append(dict(regime=r, metric=m, higher_is_better=m not in ("mse", "mae"),
                                   selforg=per_seed(seeds), v3_selforg=per_seed(preceding), axiom_unified=per_seed(unified),
                                   seed0={family: score(row, r, m) for family, row in arms.items()},
                                   prior_seed0={ver: {family: score(row, r, m) for family, row in version.items()}
                                                for ver, version in prior.items()}))
        for row in (*trials, *arms.values(), seeds[1], seeds[2]):
            if row is None:
                continue
            intervals[row["result"]["path"]] = (row["start_utc"], row["end_utc"])
        for row in (*arms.values(), seeds[1], seeds[2]):
            if row is not None:
                summary["timing_by_host"]["n1x"].append({key: row[key] for key in
                    ("task", "family", "seed", "elapsed_seconds", "hardware", "gpu_identity",
                     "start_utc", "end_utc", "gpu_before", "gpu_after")})
        summary["tasks"][task] = dict(primary=dict(regime=regime, metric=metric),
            allocation=dict(zip(("width", "inner", "parameters"), ng.configuration(task))) if locked else None,
            selection=choice, lr_trials=trials, seed0=arms, selforg_seeds=seeds, comparison=comparison)
    ordered = sorted((start, end, path) for path, (start, end) in intervals.items())
    for (_, end, first), (start, _, second) in zip(ordered, ordered[1:]):
        if end > start:
            raise RuntimeError(f"N1X recorded windows overlap: {first}, {second}")
    summary["serial_audit"] = dict(recorded_windows=len(ordered), overlaps=0,
                                   scope="Verification and completed cell windows, deduplicated by result path")
    if not summary["missing"] and summary["verification"]["status"] == "passed":
        summary["status"] = "complete"
    return summary


def primary(task):
    return next(row for row in task["comparison"] if (row["regime"], row["metric"]) ==
                (task["primary"]["regime"], task["primary"]["metric"]))


COLORS = {"self": "#155e75", "static": "#9a3412", "no_feedback": "#9362aa",
          "unified": "#1e3a8a", "v3": "#516475", "modulatory": "#087d71", "apical": "#b13a58", "basal": "#516475"}


def draw_scores(ax, task, results, accuracy_limits):
    row = primary(results)
    labels = ("v4 SelfOrg · 3 seeds", "v3 SelfOrg · 3 seeds", "Axiom Unified · 3 seeds", "v4 SelfOrg · s0", "v4 Static · s0", "v4 NoFeedback · s0")
    data = ((row["selforg"]["mean"], row["selforg"]["sd"], "self", "o"),
            (row["v3_selforg"]["mean"], row["v3_selforg"]["sd"], "v3", "o"),
            (row["axiom_unified"]["mean"], row["axiom_unified"]["sd"], "unified", "o"),
            (row["seed0"][ng.SELF], None, "self", "s"), (row["seed0"][ng.STATIC], None, "static", "s"),
            (row["seed0"][ng.NO_FEEDBACK], None, "no_feedback", "s"))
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
    edge_style = {"basal": ("basal", "-"), "modulatory_cross_stream": ("modulatory", "-."),
                  "apical_delayed": ("apical", "--")}
    for edge in graph["edges"]:
        s, d = edge["src"], edge["dst"]
        if edge["admission"] <= 0 or (edge["src"] < n and not graph["alive"][edge["src"]]) or (
                edge["dst"] < n and not graph["alive"][edge["dst"]]):
            continue
        start, end = positions_in[s], positions_out[d]
        delay = bool(edge["delay"])
        color, style = edge_style[edge["compartment"]]
        if s == d:
            sign = 1 if s % 2 == 0 else -1
            start, end = (start[0] - .17, start[1] + sign * .25), (end[0] + .17, end[1] + sign * .25)
            curvature = -1.1 * sign
        else:
            curvature = -.24 if delay else .09 if s < n and d == n else 0
        shrink = 2 if s == d else 8
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", color=COLORS[color], connectionstyle=f"arc3,rad={curvature}",
                                     mutation_scale=8, shrinkA=shrink, shrinkB=shrink, linewidth=1.15,
                                     linestyle=style, alpha=.85, zorder=2))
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
    figure.text(.045, .962, "NeuroGraph v4", fontsize=25, weight="bold", va="top")
    figure.text(.045, .922, "Offline scorecard  |  Same-hardware Seed 0 ablations and three-seed confirmation",
                fontsize=11, color="#4d6278", va="top")
    scores = figure.add_gridspec(2, 3, left=.132, right=.977, bottom=.472, top=.875, hspace=.58, wspace=.64)
    accuracy_intervals = [stats for results in summary["tasks"].values() if primary(results)["metric"] == "accuracy"
                          for stats in (primary(results)["selforg"], primary(results)["v3_selforg"], primary(results)["axiom_unified"]) if stats["n"] == 3]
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
              for key, style, label in (("basal", "-", "Basal · same tick"),
                                        ("modulatory", "-.", "Cross-stream modulatory · same tick"),
                                        ("apical", "--", "Apical · one tick"))]
    figure.legend(handles=legend, loc="lower center", bbox_to_anchor=(.52, .064), ncol=3, frameon=False, fontsize=9)
    note = "Dots show mean ± sample SD where all three seeds are available. Squares show Seed 0."
    if low < 0 or high > 100:
        note += " Symmetric SD bars can extend beyond the accuracy scale of 0–100%."
    if summary["status"] != "complete":
        note += f"  Partial benchmark · {len(summary['missing'])} selected cells pending."
    figure.text(.045, .035, note, fontsize=8.6, color="#4d6278")
    figure.savefig(ng.HERE / "neurograph_v4_results.png", dpi=215, facecolor="white")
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
    isolation = ng.v3.read(ng.GATE) if ng.GATE.is_file() else None
    passed = sum(status == "passed" for status in summary["verification"]["gates"].values())
    available = 30 - len(summary["missing"])
    lines = ["# NeuroGraph v4", "",
             f"Offline benchmark **{summary['status']}**. Selected cells **{available}/30**. N1X gates **{passed}/15**.", "",
             "## Isolated hypotheses", ""]
    if isolation:
        lines.append(f"Gate status **{isolation['status']}**. The arms use the full archived training budgets and N1X.")
        lines.append("Preserved isolation rows carry the recorded N1X device name and WSL2 environment. "
                     "The earlier harness predates GPU UUID logging.")
        lines.append("H1 requires improvement on both MQAR probes and the LunarLander probe, with at most a "
                     "2-point loss on A4 at the v3 width. H2 requires a completed score on all three tasks, "
                     "an A4 gain of at least 5 points with H1, and at most a 2-point MQAR loss when "
                     "the matched H1 control has a score.")
        lines.append("")
        for group in ("H1", "H2"):
            for name, row in isolation[group].items():
                if "effect" in row:
                    m = "return" if row["control"]["task"] == ng.v3.LUNAR else "accuracy"
                    before, after = ("Numerical failure" if row[key].get("status") == "numerical_failure"
                                     else format_score(row[key]["primary_score"], m)
                                     for key in ("control", "treatment"))
                    lines.append(f"- `{name}` · {before} → {after}")
                    for arm in ("control", "treatment"):
                        if row[arm].get("status") == "numerical_failure":
                            lines.append(f"  - The {arm} failed at optimizer step "
                                         f"{row[arm]['first_failed_optimizer_step']:,}. The matched effect is unavailable.")
        lines.append("")
        h1 = isolation.get("H1_decision")
        if h1:
            missed = [name for name, passed in h1["criteria_passed"].items() if not passed]
            if missed:
                lines.extend([f"H1 missed its adoption rule in {', '.join(f'`{name}`' for name in missed)}.", ""])
            else:
                lines.extend(["H1 met its routing adoption rule in all four comparisons.", ""])
        h2 = isolation.get("H2_decision")
        if h2:
            lines.extend(["The table gives the joint H1+H2 effects against the matched legacy Seed 0 controls. "
                          "The ranking prefers improvement on all three tasks, then the largest minimum "
                          "normalized gain. The normalization treats 100 LunarLander return points as one "
                          "accuracy fraction.", "",
                          "| Allocation | A4 gain | MQAR gain | LunarLander gain | Eligible |",
                          "| --- | ---: | ---: | ---: | --- |"])
            for rule, candidate in h2["candidates"].items():
                joint = candidate["joint_effect_vs_legacy"]
                gains = ["Unavailable" if joint[task] is None else f"{100 * joint[task]:+.2f} pp"
                         for task in ("A4", "MQAR-256")]
                lunar = joint[ng.v3.LUNAR]
                returns = "Unavailable" if lunar is None else f"{lunar:+.2f}"
                lines.append(f"| `{rule}` | {' | '.join(gains)} | {returns} | {candidate['eligible']} |")
            lines.append("")
        if isolation["status"] == "failed":
            lines.extend([f"Last error · `{isolation['error']}`", ""])
    selected = summary["isolation"]["decision"]
    if selected:
        lines.extend([f"Locked cross-stream modulation **{selected['cross_stream']}**. Allocation rule **`{selected['allocation_rule']}`**.", ""])
    else:
        lines.extend(["Architecture selection and formal benchmark launch await the complete isolated evidence.", ""])
    if isolation and isolation.get("allocation_matrix"):
        lines.extend(["| Task | v3 control | Minimum 1.5× | Minimum 1.25× | Conditional 1.1× |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for task, rules in isolation["allocation_matrix"].items():
            cells = [f"{width}/{inner} ({count:,})" for width, inner, count in
                     (rules[key] for key in ng.RULES)]
            lines.append("| " + " | ".join([task, *cells]) + " |")
        lines.extend(["", "Entries show width/inner and allocated parameters. The search maximizes feasible width, "
                      "then chooses the closest inner-to-width ratio to 2.0 for H2. The conditional rule relaxes "
                      "the minimum to 1.1 only to recover a feasible width of at least 64.", ""])
    lines.extend(["H1 holds width, inner width, seed, learning rate and recipe fixed. It changes the basal and modulatory",
                 "compartment assignment for forward cross-stream edges and uses the corresponding salience pullback.",
                 "H2 varies the width and FFN allocation together. These probes measure the joint allocation change.",
                 "Selection uses Seed 0 test scores on A4, MQAR and LunarLander and an additional MQAR routing probe",
                 "at Seed 1. The aggregate includes seeds used in architecture selection.", "",
                 "## Verification", ""])
    if summary["verification"]["status"] == "passed":
        proof = summary["verification"]
        cross = proof["cross_stream_isolation"]
        export = proof["static_export"]
        lines.extend([f"Basal interference was **{cross['cpu']['basal_max_abs']:.1f}** on CPU and "
                      f"**{cross['cuda']['basal_max_abs']:.1f}** on CUDA with an admitted cross-stream bridge.",
                      f"`{export['magic']}` verified {export['arrays']} arrays byte for byte at "
                      f"{export['alignment']}-byte alignment.", ""])
    else:
        lines.extend([f"Verification status **{summary['verification']['status']}**.", ""])
    lines.extend(["## Held-out primary metrics", "",
                 "| Task | v4 SelfOrg s0 | v4 Static s0 | v4 NoFeedback s0 | v4 SelfOrg 3 seeds | v3 SelfOrg 3 seeds | AxiomV3-Unified 3 seeds | v1 s0 SelfOrg | v2 s0 SelfOrg |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for task, data in summary["tasks"].items():
        row = primary(data)
        m = row["metric"]
        comparators = [average(row[key], m) for key in ("selforg", "v3_selforg", "axiom_unified")]
        history = [format_score(next((value for family, value in arms.items() if family.endswith("-SelfOrg")), None), m)
                   for arms in row["prior_seed0"].values()]
        values = [f"{task} · {row['regime']}", *(format_score(row["seed0"][key], m) for key in ng.FAMILIES),
                  *comparators, *history]
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(["", "Intervals are mean ± sample SD across three seeds. Completed v4 cells were recorded on one local",
                 "WSL2 RTX Spark N1X. The archived v3 scores include seeds from two hardware platforms.",
                 "Seed 0 ablations share the selected SelfOrg LR, data, initialization and training budget.",
                 "Static fixes the initial graph. NoFeedback",
                 "allows same-tick developmental edges only. The topology grid has one slot for each of the 18 SelfOrg cells.",
                 "Evaluation uses the checkpoint specified by each task recipe.", ""])
    for task, data in summary["tasks"].items():
        choice = data["selection"]
        if choice is None:
            continue
        failed = [f"{trial['lr']:g}" for trial in choice["trials"]
                  if isinstance(trial, dict) and trial.get("status") == "repeated_cuda_assert"]
        if failed:
            lines.extend([f"{task} LR {', '.join(failed)} reproduced a CUDA scatter/gather index assertion. "
                          f"LR {choice['lr']:g} reached the validation accuracy ceiling of 100%. "
                          "The original lower-LR tie-break fixes the selection. The failed trial and retry "
                          "remain linked in the selection evidence.", ""])
        for seed, row in data["selforg_seeds"].items():
            if row and (recovery := row.get("execution_recovery")):
                count = len(recovery.get("recovered_updates", []))
                lines.extend([f"{task} Seed {seed} resumed on the same N1X using {recovery['mode']}. "
                              f"The run recovered {count} backward passes and retained the original "
                              "architecture, learning rate and update budget. The timing includes the recovery.", ""])
    identity = summary["gpu_identity"]
    audit = summary["serial_audit"]
    lines.extend(["## N1X elapsed time", "",
                  f"Local GPU UUID `{identity['uuid']}`. The audit found {audit['overlaps']} overlaps "
                  f"in {audit['recorded_windows']} recorded windows.", "",
                  "| Task | Arm | Seed | Seconds |", "| --- | --- | ---: | ---: |"])
    for row in summary["timing_by_host"]["n1x"]:
        lines.append(f"| {row['task']} | {row['family']} | {row['seed']} | {row['elapsed_seconds']:.1f} |")
    if not summary["timing_by_host"]["n1x"]:
        lines.append("| Pending | | | |")
    lines.append("")
    if summary["sessions"]:
        lines.extend(["Scheduler records and 20-second GPU samples are indexed in the benchmark summary.", ""])
    lines.extend(["## Reproduction and RK3588 scope", "",
                  "The WSL2 entry point is `bash local.sh isolated_gate`. After the gate completes,",
                  "run `bash local.sh verify_ng`, `bash local.sh run_ng seed0`, `bash local.sh run_ng confirm`",
                  "and `bash local.sh report_ng --require-complete`. Use `python orchestrate.py` on the Windows host",
                  "to run the sequence serially in the local WSL2 distribution.", "",
                  "The offline Python harness exercises PyTorch, Triton and CUDA. The `NGV4FP32`",
                  "core export has an 8-byte magic, a little-endian uint32 JSON manifest length, and a",
                  "64-byte-aligned payload with little-endian FP32 weights. Every array starts on a 64-byte",
                  "boundary and its manifest offset is relative to the payload. The manifest records fixed",
                  "slot and SCC schedules, delay and compartment masks, column kinds, widths and tensor shapes.",
                  "Task encoders and heads are outside the core export.", "",
                  "Under AGENTS.md, RK3588 C++20 inference, numerical and interface parity, latency",
                  "and tail-latency budgets, thermals, power, fault recovery and vehicle real-time acceptance",
                  "all remain unverified. Verification timings characterize the WSL2 N1X host.", "",
                  "[Isolated gate](v4_isolated_gate.json) · [Verification](verification.json) · ",
                  "[Benchmark summary](benchmark_summary.json) · [Scorecard](neurograph_v4_results.png)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    summary = assemble()
    path = ng.HERE / "benchmark_summary.json"
    payload = json.dumps(summary, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n"
    if len(payload.encode("utf-8")) >= 2_000_000:
        raise RuntimeError("Compact benchmark summary exceeds the 2 MB limit")
    pending = path.with_suffix(".tmp")
    pending.write_text(payload, encoding="utf-8")
    pending.replace(path)
    render(summary)
    (ng.HERE / "README.md").write_text(markdown(summary), encoding="utf-8")
    print(f"Benchmark {summary['status']}: {30 - len(summary['missing'])}/30 selected cells", flush=True)
    return int(args.require_complete and summary["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
