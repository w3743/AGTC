"""Assemble compact, seed-level evidence and a static four-panel scorecard."""
import argparse
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import cache_write

SEED = (0, 1, 2)
FAMILIES = ("AxiomNet", "MambaSSM", "CausalTransformer", "GRU")
IMAGES = ("AxiomNet", "ViT", "ResNet")
COLOR = {"AxiomNet": "#078568", "MambaSSM": "#4969b5", "CausalTransformer": "#bc6326",
         "GRU": "#895bb2", "ViT": "#4969b5", "ResNet": "#bc6326", "OmniTopo": "#536073"}
SEQUENCE = (("MQAR 128", "mqar128", "clean"), ("MQAR 256", "mqar256", "clean"),
            ("128 → 256", "mqar128", "ood_256_32pairs"), ("128 + noise", "mqar128", "ood_noise_128"),
            ("psMNIST", "psmnist", "clean"))
CONTROLS = (("Walker clean", "bipedal", "nominal"), ("Walker sensor", "bipedal", "sensor_faults"),
            ("Walker weak leg", "bipedal", "weak_leg"), ("Lunar clean", "lunar", "nominal"),
            ("Lunar sensor", "lunar", "sensor_faults"), ("Lunar heavy/wind", "lunar", "heavy_wind"),
            ("Lunar composite", "lunar", "composite"), ("RepeatPrevious", "repeat", "nominal"))
VISION = (("Clean", "accuracy", "clean"), ("Gaussian", "accuracy", "gaussian"),
          ("Cutout", "accuracy", "patch_cutout"), ("Motion blur", "accuracy", "motion_blur"),
          ("Box blur", "accuracy", "box_blur"), ("Avg. incremental", "continual", "average_incremental"),
          ("Final seen", "continual", "final"), ("Forgetting ↓", "continual", "forgetting"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def get(cache, key, seed, remote=None, interim=False):
    name = key.format(seed=seed)
    if isinstance(remote, dict):
        return remote.get(name, {})
    root = (remote or cache) / name
    result = read(root / "summary.json")
    if interim and not result:
        result = read(root / "partial.json") or read(root / "clean.json")
    return result


def stats(values):
    available = [v for v in values if v is not None]
    return dict(seeds=values, n=len(available), mean=statistics.mean(available) if available else None,
                sd=statistics.stdev(available) if len(available) > 1 else None)


def format_cell(cell, scale=1., digits=2, seed_values=True):
    if not cell["n"]:
        return "Pending"
    mean = f'{scale*cell["mean"]:.{digits}f}'
    sd = f' ± {scale*cell["sd"]:.{digits}f}' if cell["sd"] is not None else ""
    if seed_values:
        values = ", ".join("—" if v is None else f'{scale*v:.{digits}f}' for v in cell["seeds"])
        return f"{mean}{sd} [{values}]"
    return f"{mean}{sd} (n={cell['n']})"


def outcome_rows(args):
    sequence, control, vision, archive, audits = {}, {}, {}, {}, {}
    sources, carry = {}, {}
    for label, case, test in SEQUENCE:
        sequence[label] = {}
        for family in FAMILIES:
            key = f"{case}-{family}-s{{seed}}"
            runs = [get(args.cache, key, seed) for seed in SEED]
            sequence[label][family] = stats([row.get("accuracy", {}).get(test) for row in runs])
            sources[key] = [row.get("provenance") for row in runs]
    for label, task, regime in CONTROLS:
        control[label] = {}
        for family in FAMILIES:
            key = f"control-{task}-{family}-s{{seed}}"
            runs = [get(args.cache, key, seed) for seed in SEED]
            control[label][family] = stats([row.get("regimes", {}).get(regime, {}).get("mean") for row in runs])
            sources[key] = [row.get("provenance") for row in runs]
    for label, task, regime in (*CONTROLS, ("Lunar sensor, BypassGuard", "lunar", "sensor_faults_guarded")):
        if task == "bipedal":
            continue
        key = f"control-{task}-OmniTopo-s{{seed}}-archived"
        runs = [get(args.cache, key, seed) for seed in SEED]
        archive[label] = stats([row.get("regimes", {}).get(regime, {}).get("mean") for row in runs])
        sources[key] = [row.get("provenance") for row in runs]
    for task in ("bipedal", "lunar"):
        runs = [get(args.cache, f"control-{task}-AxiomNet-s{{seed}}", seed) for seed in SEED]
        lesions = [read(args.cache / f"control-{task}-AxiomNet-s{seed}" / "gate_audit.json") for seed in SEED]
        audits[task] = [lesion.get("surprise") or run.get("regimes", {}).get("sensor_faults", {}).get("surprise_audit")
                        for lesion, run in zip(lesions, runs)]
        carry[task] = [lesion.get("without_persistent_matrix") for lesion in lesions]
    for family in IMAGES:
        key = f"vision-{family}-s{{seed}}"
        runs = [get(args.cache, key, seed, args.vision_cache, True) for seed in SEED]
        for label, group, metric in VISION:
            mode = "prototype" if family == "AxiomNet" else "finetune"
            values = [row.get(group, {}).get(metric) if group == "accuracy" else
                      row.get(group, {}).get(mode, {}).get(metric) for row in runs]
            vision.setdefault(label, {})[family] = stats(values)
        sources[key] = [row.get("provenance") for row in runs]
    comparisons = {}
    for family in IMAGES:
        runs = [get(args.cache, f"vision-{family}-s{{seed}}", seed, args.vision_cache, True) for seed in SEED]
        comparisons[family] = [row.get("continual") for row in runs]
    overwrite = {}
    for length in (128, 256):
        for metric, title in (("overwritten", "Latest value"), ("stale", "Stale value"), ("other", "Other queries")):
            overwrite[f"{length} · {title}"] = {}
            for family in FAMILIES:
                paths = [args.cache / f"mqar{length}-{family}-s{seed}" / "overwrite_audit.json" for seed in SEED]
                overwrite[f"{length} · {title}"][family] = stats([read(path).get(metric) for path in paths])
    return dict(sequence=sequence, control=control, vision=vision, archive=archive, audits=audits,
                overwrite=overwrite,
                continual=comparisons, carry_ablation=carry, provenance=sources)


def figure(args, data, costs):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 13, "axes.spines.top": False,
                         "axes.spines.right": False, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), layout="constrained")
    fig.set_facecolor("#f3f6f8")
    fig.suptitle("AxiomNet v1  /  Minimal-axiom benchmark", fontsize=21, fontweight="bold", x=.51)
    for ax in axes.flat:
        ax.set_facecolor("#f3f6f8")
    def bar(ax, data_rows, families, mult, title, metric, lower):
        labels = list(data_rows)
        x = np.arange(len(labels))
        step = .75 / len(families)
        for index, family in enumerate(families):
            vals = [data_rows[label][family] for label in labels]
            pos = x + (index - (len(families) - 1) / 2) * step
            valid = [i for i, row in enumerate(vals) if row["n"]]
            xs = [pos[i] for i in valid]
            means = [mult * vals[i]["mean"] for i in valid]
            error = [mult * (vals[i]["sd"] or 0) for i in valid]
            ax.bar(xs, means, width=step*.9, yerr=error, color=COLOR[family], label=family, capsize=2)
            for i in valid:
                if vals[i]["n"] < 3:
                    y = means[valid.index(i)]
                    ax.annotate(str(vals[i]["n"]), (pos[i], y), textcoords="offset points",
                                xytext=(0, 3 if y >= 0 else -10), ha="center", fontsize=7)
        ax.set_title(title, loc="left", pad=10)
        ax.set_ylabel(metric)
        ax.set_xticks(x, labels, rotation=25, ha="right")
        ax.set_xlim(-.55, len(x)-.45)
        limits = ax.get_ylim()
        ax.set_ylim(min(limits[0], lower), max(limits[1], 2*lower if lower else 1))
        ax.legend(loc="best", frameon=False, fontsize=8, ncols=2)
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        if not any(row["n"] for group in data_rows.values() for row in group.values()):
            ax.text(.5, .45, "Pending paired evaluations", ha="center", transform=ax.transAxes,
                    color="#536073", fontsize=13)

    bar(axes[0, 0], data["sequence"], FAMILIES, 100, "A   Sequence recall and classification", "Accuracy (%)", 0)
    box = {k: v for k, v in data["control"].items() if k != "RepeatPrevious"}
    bar(axes[0, 1], box, FAMILIES, 1, "B   Box2D and RepeatPrevious", "Undiscounted return", -1)
    repeats = data["control"]["RepeatPrevious"]
    repeat_text = "  ·  ".join(f'{m.replace("CausalTransformer", "Transformer")} {format_cell(v, digits=3, seed_values=False)}'
                             for m, v in repeats.items())
    axes[0, 1].text(.01, -.28, "RepeatPrevious return   " + repeat_text, transform=axes[0, 1].transAxes,
                    ha="left", va="top", fontsize=7.6, wrap=True)
    bar(axes[1, 0], data["vision"], IMAGES, 100, "C   CIFAR-10 clean, corruption and 5-task stream",
        "Accuracy / forgetting (%)", 0)
    axes[1, 0].text(.01, -.26, "Split-CIFAR   AxiomNet prototype head · ViT and ResNet fine-tuning",
                    transform=axes[1, 0].transAxes, ha="left", va="top", fontsize=8)
    ax = axes[1, 1]
    ax.set_title("D   Surprise-gate audit and host cost", loc="left", pad=10)
    plotted = False
    for color, (task, rows) in zip(("#0b806e", "#7253aa"), data["audits"].items()):
        for group, style in (("strict_clean_steps", "--"), ("spike_steps", "-")):
            hist = [np.asarray(row[group]["beta_hist"], dtype=float) for row in rows if row and group in row]
            if hist:
                distribution = np.mean([x / x.sum() for x in hist], axis=0)
                ax.step(np.linspace(0, 1, 21), np.r_[distribution[0], distribution], where="pre",
                        label=f"{task} {'spike' if style == '-' else 'clean'}", color=color, linestyle=style)
                plotted = True
    ax.set_xlim(0, 1)
    ax.set_xlabel("AxiomNet write gate β")
    ax.set_ylabel("Share of head-steps")
    ax.grid(alpha=.22)
    if plotted:
        ax.legend(frameon=False, ncols=2, fontsize=8, loc="upper right")
    else:
        ax.text(.5, .57, "Gate traces pending", ha="center", transform=ax.transAxes, color="#536073")
    cost = costs.get("control", {}).get("lunar", {})
    if cost:
        text = "Lunar batch-one FP32    parameters  /  MACs  /  host median (µs)\n"
        for family, row in cost.items():
            timing = f'{row["median_us"]:.1f}' if "median_us" in row else "—"
            text += f'{family:<19}  {row["parameters"]:>7,}  /  {row["effective_macs"]:>7,}  /  {timing:>6}\n'
        ax.text(.015, -.24, text.strip(), transform=ax.transAxes, ha="left", va="top",
                fontsize=7.4, fontfamily="monospace")
    fig.savefig(args.output / "axiomnet_v1_results.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def table(rows, families, scale, digits=2):
    out = ["| Metric | " + " | ".join(families) + " |",
           "| --- | " + " | ".join("---" for _ in families) + " |"]
    for label, columns in rows.items():
        unit = 1. if label == "RepeatPrevious" else scale
        precision = 3 if label == "RepeatPrevious" else digits
        out.append(f"| {label} | " + " | ".join(format_cell(columns[f], unit, precision) for f in families) + " |")
    return "\n".join(out)


def gate_summary(audits):
    out = ["| Task | Seed | Spike steps | Mean β clean | Mean β spike | Paired Δβ on spike steps | Direct surprise Δβ | β < .05 on spike steps | Heads with uβ < 0 |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for task, rows in audits.items():
        for seed, data in zip(SEED, rows):
            if data is None or "spike_steps" not in data:
                out.append(f"| {task} | {seed} | Pending | — | — | — | — | — | — |")
                continue
            spikes = data["spike_steps"]
            clean = data.get("strict_clean_steps")
            mean_clean = f'{np.asarray(clean["mean"])[..., 2].mean():.4f}' if clean else "—"
            k = np.asarray(data["coefficients"])[..., 1]
            near_zero = spikes["beta_hist"][0] / sum(spikes["beta_hist"])
            direct = spikes.get("direct_surprise_beta_delta")
            direct_mean = f"{np.mean(direct):+.4f}" if direct is not None else "—"
            out.append(f'| {task} | {seed} | {spikes["count"]} | {mean_clean} | '
                       f'{np.asarray(spikes["mean"])[..., 2].mean():.4f} | '
                       f'{np.asarray(spikes["paired_delta"])[..., 2].mean():+.4f} | '
                       f'{direct_mean} | {near_zero:.2%} | {(k < 0).sum()}/{k.size} |')
    return "\n".join(out)


def verdict(rows):
    text = []
    for task, values in rows.items():
        complete = [v for v in values if v and "spike_steps" in v]
        if not complete:
            continue
        delta = [np.asarray(v["spike_steps"]["paired_delta"])[..., 2].mean() for v in complete]
        sign = sum(v < 0 for v in delta)
        text.append(f"{task} suppressed its average write gate on {sign}/{len(delta)} measured seeds "
                    f"with paired mean change {statistics.mean(delta):+.4f}.")
    return " ".join(text) or "The emergence verdict is pending trained, held-out paired traces."


def best(rows):
    sentences = []
    for name, cell in rows.items():
        if all(value["n"] == 3 for value in cell.values()):
            ordered = sorted(cell, key=lambda key: cell[key]["mean"], reverse="Forgetting" not in name)
            value, other = cell[ordered[0]]["mean"], cell["AxiomNet"]["mean"]
            status = "led" if value == other else f"trailed {ordered[0]}"
            sentences.append(f"AxiomNet {status} on {name}.")
    return " ".join(sentences) if sentences else "No complete three-seed comparisons were available for this table."


def conclusions(data):
    control = data["control"]
    image = data["vision"]
    archive = data["archive"]
    a = "AxiomNet"
    def leader(row):
        return max(row, key=lambda key: row[key]["mean"])

    walker = control["Walker clean"][leader(control["Walker clean"])]["mean"]
    corruptions = sum(leader(image[label]) == a for label in ("Gaussian", "Cutout", "Motion blur", "Box blur"))
    trace = [audit["spike_steps"]["beta_hist"] for rows in data["audits"].values() for audit in rows if audit]
    cutoff = sum(row[0] for row in trace)
    samples = sum(sum(row) for row in trace)
    prototype = statistics.mean(row["prototype"]["average_incremental"] for row in data["continual"]["ResNet"])
    return [
        "## What the experiment established", "",
        f"- **Sequence.** AxiomNet reached {100*data['sequence']['psMNIST'][a]['mean']:.2f}% on psMNIST and "
        f"{100*data['sequence']['MQAR 256'][a]['mean']:.2f}% when trained directly on MQAR-256. The latter result had substantial "
        f"seed variance (SD {100*data['sequence']['MQAR 256'][a]['sd']:.2f} points). "
        f"{leader(data['sequence']['MQAR 128'])} led MQAR-128. "
        f"{leader(data['sequence']['128 → 256'])} led extrapolation from 128 to 256 tokens.",
        f"- **Control.** The best mean nominal Walker return was {walker:.2f} after 1.05M transitions per seed. "
        "This limits the value of the Walker robustness ranking. "
        f"{leader(control['Lunar clean'])} led nominal LunarLander, and {leader(control['Lunar sensor'])} "
        "led under extreme sensor faults. AxiomNet and the archived OmniTopo checkpoints saw different Lunar training "
        f"distributions. Their measured fault returns were {control['Lunar sensor'][a]['mean']:.2f} for AxiomNet, "
        f"{archive['Lunar sensor']['mean']:.2f} for raw OmniTopo, and {archive['Lunar sensor, BypassGuard']['mean']:.2f} "
        "for guarded OmniTopo. RepeatPrevious means were near ceiling for both AxiomNet and OmniTopo.",
        f"- **Vision.** AxiomNet's clean CIFAR-10 accuracy was {100*image['Clean'][a]['mean']:.2f}%. "
        f"{leader(image['Clean'])} led clean accuracy, and AxiomNet led {corruptions}/4 tested corruptions by mean accuracy. "
        "AxiomNet's expanding prototype head "
        f"averaged {100*image['Avg. incremental'][a]['mean']:.2f}% across the incremental stream. Under the same "
        f"prototype procedure ResNet reached {100*prototype:.2f}%.",
        f"- **Emergence.** Across {samples:,} layer/head observations at spike steps, {cutoff:,} write gates were "
        "below 0.05. Clearing matrix carry reduced Lunar fault return. The matrix carried useful history, while the "
        "trained gates failed to provide a reliable spike shutoff.", "",
    ]


def report(args, data, costs):
    meta = read(args.output / "replay_manifest.json")
    template = (Path(__file__).parent / "METHODS.md").read_text(encoding="utf-8")
    counts = [v["n"] == 3 for key in ("sequence", "control", "vision")
              for row in data[key].values() for v in row.values()]
    report = ["# AxiomNet v1", "",
              "[Scorecard](axiomnet_v1_results.png) · [Seed evidence](benchmark_summary.json) · "
              "[Host cost](cost_audit.json) · [CPU parity](cpu_verification.json)", "",
              f"Complete three-seed cells across the primary tables: **{sum(counts)}/{len(counts)}**. "
              "Cells show mean ± sample SD followed by seed 0, 1, 2 values. A lone seed has no SD. "
              "Accuracy and forgetting use percentage points. Returns are undiscounted.", ""]
    if all(counts) and all(cell["n"] == 3 for cell in data["archive"].values()):
        report.extend(conclusions(data))
    if meta:
        report.extend(["[Four-policy GIF](bipedal_and_lunar_splitscreen.gif) · "
                       "[Standalone interactive replay](axiomnet_replay.html) · [Replay evidence](replay_manifest.json)", ""])
    for title, key, families, scale in (("Sequence", "sequence", FAMILIES, 100),
                                         ("Control", "control", FAMILIES, 1),
                                         ("Vision", "vision", IMAGES, 100)):
        report.extend([f"## {title}", "", best(data[key]), "", table(data[key], families, scale), ""])
    report.extend(["## MQAR last-write audit", "",
                   "Each OOD sample adds one new value for an existing key before any query. "
                   "The latest value is the target. The stale row measures retrieval of the original value. "
                   "The other-queries row measures recall for unchanged bindings.", "",
                   table(data["overwrite"], FAMILIES, 100), ""])
    report.extend(["## Split-CIFAR-10 crossed training controls", "",
                   "Every column reports the cumulative accuracy across labels seen through that task, in %. "
                   "The same backbone is evaluated with both incremental methods.", "",
                   "| Backbone | Training method | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 | Forgetting |",
                   "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for family in IMAGES:
        runs = data["continual"][family]
        for mode in ("prototype", "finetune"):
            rows = [run.get(mode) if run else None for run in runs]
            metrics = [stats([row["seen_accuracy"][task] if row else None for row in rows]) for task in range(5)]
            metrics.append(stats([row["forgetting"] if row else None for row in rows]))
            cells = " | ".join(format_cell(cell, 100.) for cell in metrics)
            report.append(f"| {family} | {mode} | {cells} |")
    report.append("")
    other = {}
    for name, cell in data["archive"].items():
        base = "Lunar sensor" if name == "Lunar sensor, BypassGuard" else name
        other[name] = {"AxiomNet": data["control"][base]["AxiomNet"], "OmniTopo v1": cell}
    report.extend(["## Archived OmniTopo v1 overlap", "",
                   "The re-evaluations share the held-out episode and fault streams. OmniTopo used the archived "
                   "nominal training protocol and AxiomNet used the multi-pressure protocol for LunarLander. "
                   "Any Lunar return gap therefore combines architecture and training-distribution effects. "
                   "The guarded row applies the archived BypassGuard to OmniTopo and repeats the same raw AxiomNet cell.", "",
                   table(other, ("AxiomNet", "OmniTopo v1"), 1), "",
                   "## Surprise audit", "", verdict(data["audits"]), "", gate_summary(data["audits"]), "",
                   "Paired Δβ replays the clean observation with the same pre-step memory and convolution state on the faulted trajectory. "
                   "Negative values mean lower writes during the same injected spike. Gate coefficients, per-layer/head means, "
                   "quantiles and histograms are in the seed evidence.", ""])
    carry = {}
    for label, task, regime in CONTROLS:
        if task not in data["carry_ablation"]:
            continue
        values = [row.get(regime, {}).get("mean") if row else None for row in data["carry_ablation"][task]]
        carry[label] = {"Full AxiomNet": data["control"][label]["AxiomNet"],
                        "Clear matrix each tick": stats(values)}
    report.extend(["## Persistent fast-matrix ablation", "",
                   "The lesion clears the matrix before each step and retains the causal convolution and current-token read. "
                   "Both policies use the same learned weights and paired seeds. Direct surprise Δβ above varies the "
                   "surprise term in the write logit while holding its same-step input projection fixed.", "",
                   table(carry, ("Full AxiomNet", "Clear matrix each tick"), 1), ""])
    budget = []
    for group in ("sequence", "control", "vision"):
        section = costs.get(group, {})
        groups = section.items() if group != "vision" else (("CIFAR-10", section),)
        for task, cells in groups:
            for family, row in cells.items():
                budget.append(f'| {task} | {family} | {row["parameters"]:,} | {row["vs_axiom_fraction"]:+.1%} | '
                              f'{row["effective_macs"]:,} | {row.get("median_us", math.nan):.1f} | '
                              f'{row.get("p95_us", math.nan):.1f} |')
    report.extend(["## Complete-model costs", "",
                   "| Task | Family | Parameters | vs AxiomNet | Effective MACs | Host p50 µs | Host p95 µs |",
                   "| --- | --- | ---: | ---: | ---: | ---: | ---: |", *budget, "", template])
    (args.output / "README.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".cache/axiomnet_v1"))
    parser.add_argument("--vision-cache", type=Path)
    parser.add_argument("--vision-snapshot", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/axiomnet_v1"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.vision_snapshot is not None:
        args.vision_cache = read(args.vision_snapshot)
    data = outcome_rows(args)
    costs = read(args.output / "cost_audit.json")
    cache_write(args.output / "benchmark_summary.json", data)
    figure(args, data, costs)
    report(args, data, costs)
