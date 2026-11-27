"""Validate P0 run outputs and render comparison figures and tables."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import statistics
import time


HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl-cache"))
GROUPS = {
    "freetopo_full": ("FreeTopo-Full", "freetopo"),
    "freetopo_taskquery": ("FreeTopo-Full + TaskQuery", "freetopo"),
    "causal_transformer": ("CausalTransformer", "causal_transformer"),
    "mamba_stable": ("MambaSSM Stable", "mamba_ssm"),
}
SEEDS = (0, 1, 2)
COLORS = ("#486581", "#0E877E", "#CA7D2C", "#845C98")
EVAL = (
    ("reached_goal", "Late goal"),
    ("normal_reached_goal", "Normal battery\nlate goal"),
    ("low_battery_charge_rate", "Low battery\ncharged"),
    ("avoided_collision", "Collision-free"),
    ("occluded_reach_rate", "Occluded\nlate goal"),
)
SWAP = (
    ("standard_late_rate", "Standard"),
    ("swap_cues_only_late_rate", "Visual swap"),
    ("swap_decoy_charger_late_rate", "Visual + physical swap"),
    ("drop_cues_only", "Visual drop"),
    ("drop_decoy_charger", "Visual + physical drop"),
)
PANELS = (
    ("evaluation", "Seen layouts", EVAL),
    ("evaluation_unseen", "Unseen permutations and obstacles", EVAL),
    ("swap_invariance_seen", "Seen layouts", SWAP),
    ("swap_invariance_unseen", "Unseen permutations and obstacles", SWAP),
)
COMMON = ("layout_split", "steps", "batch_size", "eval_episodes", "train_horizon", "eval_horizon",
          "curriculum_frac", "loss_weights", "navigation_only", "gradient_clip", "torch_version",
          "device", "cuda_graph")
PAIRED = ("scene_seed", "noise_seed", "evaluation_seed", "evaluation_unseen_seed")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(allow_partial):
    runs, missing = {}, []
    for group, (_, model) in GROUPS.items():
        for seed in SEEDS:
            path = HERE / "formal" / group / f"{model}_seed{seed}" / "meta.json"
            if not path.is_file():
                missing.append(f"{group}/{model}_seed{seed}")
                continue
            meta = read(path)
            if (meta["model"], meta["seed"], meta["layout_split"], meta["navigation_only"]) != (
                    model, seed, "train", False):
                raise ValueError(f"bad model, seed, or task in {path}")
            kwargs = meta["model_kwargs"]
            if bool(kwargs.get("use_task_query_readout")) != (group == "freetopo_taskquery"):
                raise ValueError(f"wrong TaskQuery config in {path}")
            if bool(kwargs.get("stable_discretization")) != (group == "mamba_stable"):
                raise ValueError(f"wrong Mamba config in {path}")
            for section, _, fields in PANELS:
                for field, _ in fields:
                    value = meta[section][field]
                    lower = -1 if field.startswith("drop_") else 0
                    if not math.isfinite(value) or not lower <= value <= 1:
                        raise ValueError(f"bad metric {section}.{field}={value} in {path}")
            history = read(path.with_name("history.json"))
            if [row["step"] for row in history] != list(range(1, meta["steps"] + 1)):
                raise ValueError(f"incomplete training history for {path}")
            if not path.with_name("checkpoint.pt").is_file():
                raise ValueError(f"missing checkpoint for {path}")
            runs[group, seed] = (meta, history, path.relative_to(HERE).as_posix())
    if missing and not allow_partial:
        raise ValueError(f"{len(missing)} runs missing: {', '.join(missing)}")
    first = None
    per_seed = {}
    first_by_group = {}
    for (group, seed), (meta, _, path) in runs.items():
        common = {key: meta[key] for key in COMMON}
        first = common if first is None else first
        if common != first:
            raise ValueError(f"mixed formal protocols at {path}")
        pairing = {key: meta[key] for key in PAIRED}
        for section in ("swap_invariance_seen", "swap_invariance_unseen"):
            pairing[section] = {key: meta[section][key] for key in
                                ("seed", "episodes", "n_high_battery", "layout_split")}
        if pairing != per_seed.setdefault(seed, pairing):
            raise ValueError(f"unpaired evaluation scenes at {path}")
        treatment = {key: meta[key] for key in ("lr", "min_lr", "warmup_steps", "model_kwargs", "parameter_count",
                                                "observation_gradient_scale")}
        if treatment != first_by_group.setdefault(group, treatment):
            raise ValueError(f"mixed configuration within {group}")
    for seed in SEEDS:
        if ("freetopo_full", seed) not in runs or ("freetopo_taskquery", seed) not in runs:
            continue
        full, query = (runs[group, seed][0] for group in ("freetopo_full", "freetopo_taskquery"))
        query_kwargs = {key: value for key, value in query["model_kwargs"].items()
                        if key not in ("use_task_query_readout", "task_query_mode")}
        if full["model_kwargs"] != query_kwargs or any(full[key] != query[key] for key in
                                                      ("lr", "min_lr", "warmup_steps", "observation_gradient_scale")):
            raise ValueError(f"FreeTopo architecture contrast not matched for seed {seed}")
    return runs, missing, first, first_by_group


def aggregate(runs):
    output = defaultdict(dict)
    for group in GROUPS:
        for section, _, fields in PANELS:
            panel = {}
            for field, _ in fields:
                values = {seed: runs[group, seed][0][section][field] for seed in SEEDS if (group, seed) in runs}
                panel[field] = dict(
                    seeds={str(seed): value for seed, value in values.items()},
                    mean=statistics.mean(values.values()) if values else None,
                    sample_sd=statistics.stdev(values.values()) if len(values) > 1 else None,
                )
            output[group][section] = panel
    return dict(output)


def paired_taskquery_deltas(runs):
    deltas = {}
    complete = [seed for seed in SEEDS
                if ("freetopo_full", seed) in runs and ("freetopo_taskquery", seed) in runs]
    for section, _, fields in PANELS:
        deltas[section] = {}
        for field, _ in fields:
            values = {
                str(seed): runs["freetopo_taskquery", seed][0][section][field]
                - runs["freetopo_full", seed][0][section][field] for seed in complete
            }
            deltas[section][field] = {"seeds": values, "mean": statistics.mean(values.values()) if values else None}
    return deltas


def plot_comparison(summary, panels, filename, partial):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    swap = panels[0][0].startswith("swap")
    fig, axes = plt.subplots(2, 2 if swap else 1, figsize=(12, 8), layout="constrained")
    if swap:
        panels = tuple(item for section, title, fields in panels for item in
                       ((section, title, fields[:3]), (section, f"{title} – drop", fields[3:])))
    for ax, (section, title, fields) in zip(axes.flat, panels):
        labels = [label for _, label in fields]
        for i, ((group, (name, _)), color) in enumerate(zip(GROUPS.items(), COLORS)):
            for j, (field, _) in enumerate(fields):
                values = summary[group][section][field]
                x = j + (i - 1.5) * 0.18
                if values["mean"] is None:
                    continue
                ax.bar(x, 100 * values["mean"], 0.16, color=color, label=name if j == 0 else None)
                offsets = {str(seed): 0.043 * (seed - 1) for seed in SEEDS}
                for seed, value in values["seeds"].items():
                    ax.scatter(x + offsets[seed], 100 * value, color="white", edgecolor="#172B4D",
                               s=17, linewidth=0.55, zorder=3)
        ax.set_title(title)
        ax.set_xticks(range(len(fields)), labels)
        drop = fields[0][0].startswith("drop_")
        ax.set_ylabel("Percentage points" if drop else "Episodes (%)")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.22)
        ax.axhline(0, color="#172B4D", lw=0.65)
        if not drop:
            ax.set_ylim(0, 105)
    title = "Micro-AGTC · visually distinct goals in randomized layouts"
    fig.suptitle(f"{title} (partial)" if partial else title)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", fontsize=9, ncols=4)
    fig.savefig(HERE / filename, dpi=160)
    plt.close(fig)


def plot_gradients(runs):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(11, 7), layout="constrained")
    for ax, (group, (name, _)), color in zip(axes.flat, GROUPS.items(), COLORS):
        for seed, linestyle in zip(SEEDS, ("-", "--", ":")):
            if (group, seed) in runs:
                _, history, _ = runs[group, seed]
                ax.plot([row["step"] for row in history], [max(row["grad_norm"], 1e-10) for row in history],
                        color=color, linestyle=linestyle, lw=0.95, label=f"Seed {seed}")
        ax.axhline(1, lw=0.65, color="#172B4D", alpha=0.6)
        ax.set_yscale("log")
        ax.set_title(name)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.18)
    fig.supylabel("Global gradient L2 norm before clipping")
    fig.supxlabel("Training update")
    fig.savefig(HERE / "gradient_norms.png", dpi=160)
    plt.close(fig)


def table_text(summary, runs):
    lines = []
    titles = {"evaluation": "已见布局", "evaluation_unseen": "未见排列与障碍布局",
              "swap_invariance_seen": "已见布局的地标对调", "swap_invariance_unseen": "未见布局的地标对调"}
    aliases = {"reached_goal": "末段到达", "normal_reached_goal": "正常电量到达",
               "low_battery_charge_rate": "低电充电", "avoided_collision": "全程无碰撞",
               "occluded_reach_rate": "遮挡回合到达", "standard_late_rate": "正常视觉",
               "swap_cues_only_late_rate": "仅换视觉", "swap_decoy_charger_late_rate": "视觉及物理对调",
               "drop_cues_only": "仅换视觉掉分", "drop_decoy_charger": "视觉及物理掉分"}
    for section, _, fields in PANELS:
        header = ["模型", "种子", *(aliases[field] for field, _ in fields)]
        lines += [f"### {titles[section]}", "", "| " + " | ".join(header) + " |",
                  "| " + " | ".join("---" for _ in header) + " |"]
        for group, (name, _) in GROUPS.items():
            for seed in (*SEEDS, "均值"):
                row = [name, str(seed)]
                for field, _ in fields:
                    record = summary[group][section][field]
                    value = record["mean"] if seed == "均值" else record["seeds"].get(str(seed))
                    units = " pp" if field.startswith("drop_") else "%"
                    row.append("—" if value is None else f"{100 * value:.2f}{units}")
                lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines += ["### 裁剪前梯度", "", "| 模型 | 种子 | 中位数 | 最大值 | 超过 100 次数 | 超过 1000 次数 |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for (group, seed), (_, history, _) in runs.items():
        norms = [row["grad_norm"] for row in history]
        lines.append(f"| {GROUPS[group][0]} | {seed} | {statistics.median(norms):.3g} | "
                     f"{max(norms):.3g} | {sum(norm > 100 for norm in norms)} | {sum(norm > 1000 for norm in norms)} |")
    return "\n".join(lines) + "\n"


def summarize_diagnostics():
    diagnostic = HERE / "diagnostic"
    data = {}
    for path in sorted(diagnostic.glob("*/*/meta.json")):
        meta = read(path)
        history = read(path.with_name("history.json"))
        norms = [row["grad_norm"] for row in history]
        data[path.parent.relative_to(diagnostic).as_posix()] = {
            "model": meta["model"], "seed": meta["seed"], "steps": meta["steps"],
            "elapsed_s": meta["training_seconds"], "model_kwargs": meta["model_kwargs"],
            "lr": meta["lr"], "min_lr": meta["min_lr"], "warmup_steps": meta["warmup_steps"],
            "curriculum_frac": meta["curriculum_frac"], "loss_weights": meta["loss_weights"],
            "navigation_only": meta["navigation_only"],
            "observation_gradient_scale": meta.get("observation_gradient_scale", 1.0),
            "eval_at": meta.get("intermediate_evaluation", {}),
            "grad_median": statistics.median(norms), "grad_max": max(norms),
            "grad_over_100": sum(value > 100 for value in norms),
            "grad_over_1000": sum(value > 1000 for value in norms),
            **{section: meta[section] for section, _, _ in PANELS},
        }
    (HERE / "diagnostic_summary.json").write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(data)} completed diagnostic training runs")


def append_report(summary, runs, treatment, common):
    path = HERE / "README.md"
    text = path.read_text(encoding="utf-8")
    title = "## 正式对比"
    start = "<!-- p0 formal start -->"
    end = "<!-- p0 formal end -->"
    suffix = ""
    if start in text:
        text, previous = text.split(start, 1)
        _, suffix = previous.split(end, 1)
    text = text.rstrip().replace("**运行中。** ", "")
    rows = [
        f"| {name} | {treatment[group]['parameter_count']:,} | {treatment[group]['lr']:.0e} | "
        f"{treatment[group]['warmup_steps']} | {treatment[group]['observation_gradient_scale']:.2f} |"
        for group, (name, _) in GROUPS.items()
    ]
    lines = [title, "",
             f"四组均训练 {common['steps']} 次更新，种子为 0、1、2。表中的学习率为峰值，余弦终值为峰值的 20%。",
             "",
             "| 模型 | 参数量 | 峰值学习率 | 预热步数 | 观测反馈梯度比例 |",
             "| --- | ---: | ---: | ---: | ---: |", *rows, "",
             "以下为三种子等权均值。每组的逐种子记录、标准差、已见与未见的全部指标及对调掉分可下载。",
             "",
             "| 模型 | 已见到达 | 未见到达 | 未见正常电量到达 | 未见低电充电 | 未见无碰撞 | 未见仅换视觉掉分 | 未见视觉及物理掉分 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    metrics = (("evaluation", "reached_goal"), ("evaluation_unseen", "reached_goal"),
               ("evaluation_unseen", "normal_reached_goal"), ("evaluation_unseen", "low_battery_charge_rate"),
               ("evaluation_unseen", "avoided_collision"), ("swap_invariance_unseen", "drop_cues_only"),
               ("swap_invariance_unseen", "drop_decoy_charger"))
    for group, (name, _) in GROUPS.items():
        cells = [f"{100 * summary[group][section][key]['mean']:.2f}"
                 + (" pp" if key.startswith("drop_") else "%") for section, key in metrics]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    delta = paired_taskquery_deltas(runs)["evaluation_unseen"]
    paired = ", ".join(f"{100 * value:+.2f}" for value in delta["reached_goal"]["seeds"].values())
    lines += [
        "",
        f"相对同日程原版，TaskQuery 的未见末段到达均值变化为 {100 * delta['reached_goal']['mean']:+.2f} 个百分点，"
        f"种子 0、1、2 的变化依次为 {paired} 个百分点。"
        f"未见低电充电变化 {100 * delta['low_battery_charge_rate']['mean']:+.2f} 个百分点，"
        f"未见无碰撞变化 {100 * delta['avoided_collision']['mean']:+.2f} 个百分点。",
        "",
        "图中柱为三种子均值，圆点为逐种子结果。",
        "",
        "- [完整逐种子表和梯度统计](comparison_tables.md)",
        "- [带标准差、配对差值和原始路径的汇总 JSON](summary.json)",
        "- [导航、充电和碰撞](navigation_comparison.png)",
        "- [对调实验](swap_invariance.png)",
        "- [裁剪前梯度曲线](gradient_norms.png)",
    ]
    section = f"{start}\n\n" + "\n".join(lines) + f"\n\n{end}"
    path.write_text(f"{text}\n\n{section}{suffix.rstrip()}\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="write clearly marked interim outputs")
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--wait", action="store_true", help="wait for all formal jobs to write their results")
    parser.add_argument("--write-readme", action="store_true", help="add the complete formal comparison to README")
    args = parser.parse_args()
    if args.wait:
        outputs = [HERE / "formal" / group / f"{model}_seed{seed}" / "meta.json"
                   for group, (_, model) in GROUPS.items() for seed in SEEDS]
        while not all(path.is_file() for path in outputs):
            time.sleep(20)
    summarize_diagnostics()
    if args.diagnostics_only:
        return
    runs, missing, common, treatment = collect(args.partial)
    summary = aggregate(runs)
    result = dict(complete=not missing, missing=missing, protocol=common, model_config=treatment, metrics=summary,
                  taskquery_minus_full=paired_taskquery_deltas(runs),
                  artifacts={f"{group}_seed{seed}": path for (group, seed), (_, _, path) in runs.items()})
    (HERE / "summary.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                       encoding="utf-8")
    tables = table_text(summary, runs)
    if missing:
        tables = f"> 阶段性结果，已完成 {len(runs)}/12 个正式训练。\n\n" + tables
    (HERE / "comparison_tables.md").write_text(tables, encoding="utf-8")
    if runs:
        plot_comparison(summary, PANELS[:2], "navigation_comparison.png", bool(missing))
        plot_comparison(summary, PANELS[2:], "swap_invariance.png", bool(missing))
        plot_gradients(runs)
    if args.write_readme and not missing:
        append_report(summary, runs, treatment, common)
    print(f"{len(runs)}/12 formal jobs verified")


if __name__ == "__main__":
    main()
