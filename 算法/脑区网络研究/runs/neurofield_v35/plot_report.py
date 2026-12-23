"""从已落盘的实验结果生成中文验收报告、汇总及高清四联图。"""
import json
import os
from pathlib import Path

from matplotlib import font_manager, pyplot as plt
import numpy as np

from ortho_bench import build_leaderboard as board
from runs.neurofield_v2 import plot_report as v2

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
CACHE = HERE.parents[3] / ".cache" / HERE.name
STEM = HERE.name
SUMMARY = STEM + "_summary.json"
IMAGE = STEM + "_results.png"
SCOPE = "本次为本地 N1X 离线模型架构验证，RK3588 实板验收待完成"
A4, MQAR, VISION, ETT, LUNAR = TASKS = v2.TASKS
V1, V2, V3, V35, V85 = v2.V1, v2.V2, "NeuroField v3", "NeuroField v3.5", v2.V85
VERSIONS = (V1, V2, V3, V35)
NAMES = (*v2.NAMES, V3, V35)
SHORT = (*v2.NAMES[:5], "NeuroGraph v8.5", "神经场一代", "神经场二代", "神经场三代", "神经场三代半")
COLORS = (*v2.COLORS, "#123a57", "#145a4b")
PARITY_LENGTHS = {"L32", "L64", "L128", "L256"}


def speed(table, name):
    baseline = table.get(name, {}).get("seconds")
    current = table.get(V35, {}).get("seconds")
    return baseline["mean"] / current["mean"] if baseline and current else None


def forecast_rank(table, dimension):
    metrics = dimension["metrics"]
    low = dimension["budget"] * (1 - dimension["budget_tolerance"])
    high = dimension["budget"] * (1 + dimension["budget_tolerance"])
    ranking = {}

    def add(name, row):
        if row["complete"] and low <= row["parameters"] <= high:
            ranking[name] = dict(points=score(row | {"within_budget": True}, metrics), parameters=row["parameters"],
                                 mse={key: row["metrics"][key]["mean"] for key in v2.FIELDS[ETT]},
                                 source=row["source"])

    def archive(name, rows, path, *, tests=None):
        tests = tests if tests is not None else [row["test"] for row in rows]
        if not rows or any(row.get("parameters") is None for row in rows):
            return
        records = [dict(row, test={key: test[key]["mse"] for key in v2.FIELDS[ETT]})
                   for row, test in zip(rows, tests, strict=True)]
        add(name, v2.summarize(records, ETT, v2.origin(path)))

    for name, row in table.items():
        add(name, row)

    for name, folder, _ in board.RECENT:
        if name == V85:
            continue
        path = HERE.parent / f"neurograph_{folder}" / f"{ETT}.json"
        archive(name, v2.read(path)["records"], path)
    path = board.SOURCES["v4"]
    archive(board.V4, board.seed_rows(v2.read(path)["tasks"][ETT]["selforg_seeds"]), path)
    path = board.SOURCES["stage"]
    archive(board.V5, board.seed_rows(v2.read(path)["tasks"].get(ETT, {}).get("records", [])), path)
    path = board.SOURCES["silicon"]
    arm = "SiliconCostSelfOrg"
    pairs = [row for row in v2.read(path)["pairs"] if row["task"] == ETT]
    archive(board.SILICON, [dict(row["arms"][arm], seed=row["seed"]) for row in pairs], path,
            tests=[row["selected"][arm]["scores"] for row in pairs])
    path = board.SOURCES["public"]
    models = v2.read(path)["cells"][ETT]
    for name, family in (("Transformer", "CausalTransformer"), ("DeltaNet", "AxiomNet")):
        if table[name]["source"]["path"] != v2.origin(path)["path"]:
            archive(f"{name}（公开配方）", list(models[family].values()), path)

    return sorted((dict(architecture=name, **row) for name, row in ranking.items()),
                  key=lambda row: (-row["points"], row["architecture"]))


def slot_summary(records, task):
    if not records:
        return None
    audits = [row["audit"][v2.AUDIT_CASE[task]] for row in records]
    result = {}
    for kind in ("read", "write"):
        values = np.asarray([row[kind] for row in audits])
        result[kind] = dict(mean=values.mean(axis=0).tolist(),
                            max_range_by_seed=np.ptp(values, axis=-1).max(axis=-1).tolist(),
                            max_range_of_seed_mean=float(np.ptp(values.mean(axis=0), axis=-1).max()))
    return result


def collect():
    archive_path = HERE.parent / "neurofield_v3/neurofield_v3_summary.json"
    archive = v2.read(archive_path)
    table = archive["comparison"]
    for rows in table.values():
        for row in rows.values():
            if row["source"]["path"] == archive_path.name:
                row["source"] = v2.origin(archive_path)
    path = CACHE / "equivalence.json"
    gate = v2.read(path) if path.exists() else {}
    experiments = {}
    for task in (*TASKS, "Parity"):
        experiments[task] = []
        for path in sorted((CACHE / "full" / task).glob("s*/result.json")):
            row = v2.read(path)
            if row["sources"] != gate.get("sources") or row["runtime"] != gate.get("runtime"):
                raise ValueError(f"{task} 的训练与数值门禁来源不一致")
            experiments[task].append(row)
    parity = experiments["Parity"]
    passed = bool(parity) and set(parity[0]["test"]) == PARITY_LENGTHS and all(
        score == 1 for score in parity[0]["test"].values())
    baseline_match = all(table[task][name]["complete"] and table[task][name]["within_budget"]
                         for task in TASKS for name in NAMES[:6])
    for task in TASKS:
        if experiments[task]:
            table[task][V35] = v2.summarize(experiments[task], task, {"path": SUMMARY})
        for name, records in ((V3, archive["experiments"][task]), (V35, experiments[task])):
            if records:
                field = "transitions" if task == LUNAR else "gradient_steps"
                table[task][name]["work_by_seed"] = [record[field] for record in records]
    complete = all(table[task].get(V35, {}).get("complete") and table[task][V35]["within_budget"] for task in TASKS)
    numerical = set(gate.get("records", [])) == set(TASKS)
    status = ("已完成" if complete and baseline_match and numerical and passed else
              "奇偶校验门禁失败" if parity and not passed else "尚未完成")
    spec_path = RESEARCH / "ortho_bench/spec.json"
    dimensions = {row["id"]: row for row in v2.read(spec_path)["dimensions"]}
    spec = {row["task"]: row["metrics"] for row in list(dimensions.values())[:6]}
    slots = {task: {version: slot_summary(rows[task], task)
                    for version, rows in ((V3, archive["experiments"]), (V35, experiments))}
             for task in TASKS}
    return dict(status=status, rk3588=SCOPE, parity_gate_passed=passed, numerical_gate=gate,
                full_budget_runs_complete=complete, matched_baselines_complete=baseline_match,
                v3_runtime=archive["numerical_gate"]["runtime"], v3_source=v2.origin(archive_path),
                workspace_slot_audit=slots, ettm1_ranking=forecast_rank(table[ETT], dimensions["ett"]),
                comparison=table, experiments=experiments, orthobench_metrics={task: spec[task] for task in TASKS},
                orthobench_spec=v2.origin(spec_path))


def metric(task, row):
    keys = v2.FIELDS[ETT] if task == ETT else (v2.PRIMARY[task],)
    return " / ".join(v2.display_metric(row["metrics"][key], task) for key in keys) if row else "缺测"


def goal(task, table, records, ranking):
    if len(records) < 3:
        return "待完整三种子"
    row = table[V35]["metrics"]
    if task in (A4, MQAR):
        target = 1. if task == A4 else .999
        count = sum(record["test"][v2.PRIMARY[task]] >= target for record in records)
        message = f"{count}/3 种子达到 {target:.1%}"
        if task == A4:
            message += (f"，平均 {table[V35]['seconds']['mean']:.2f} 秒，"
                        f"v8.5 耗时为本次的 {speed(table, V85):.2f} 倍")
        else:
            delta = row["L512"]["mean"] - table[V3]["metrics"]["L512"]["mean"]
            message += f"，L512 较三代变化 {100 * delta:+.2f} 个百分点"
        return message
    if task == VISION:
        count = sum(record["test"]["top1"] >= .78 for record in records)
        return (f"均值{'达到' if row['top1']['mean'] >= .78 else '低于'} 78%，{count}/3 种子达到 78%，"
                f"较三代变化 {(row['top1']['mean'] - table[V3]['metrics']['top1']['mean']) * 100:+.2f} 个百分点")
    if task == ETT:
        current = next(row for row in ranking if row["architecture"] == V35)
        place = 1 + sum(row["points"] > current["points"] for row in ranking)
        first = ranking[0]
        ratio = speed(table, V85)
        lead = f"，榜首 {first['architecture']} {first['points']:.2f} 分" if place > 1 else ""
        previous = table[V3]["metrics"]
        clean_delta, stress_delta = (row[key]["mean"] - previous[key]["mean"] for key in v2.FIELDS[ETT])
        return (f"OrthoBench 时序单项 {current['points']:.2f} 分，存档 {len(ranking)} 项中第 {place}"
                f"{lead}，两工况误差较三代变化 {clean_delta:+.4f} / {stress_delta:+.4f}，"
                f"v8.5 耗时为本次的 {ratio:.2f} 倍")
    count = sum(record["test"]["nominal"] >= 190 for record in records)
    high_count = sum(record["test"]["nominal"] >= 225 for record in records)
    return (f"名义均值{'达到' if row['nominal']['mean'] >= 190 else '低于'} 190，{count}/3 种子达到 190，"
            f"{high_count}/3 种子达到 225，较三代变化 {row['nominal']['mean'] - table[V3]['metrics']['nominal']['mean']:+.2f}")


def vector(values, places=3):
    return "、".join(f"{value:.{places}f}" for value in values)


def markdown(data):
    table, experiments = data["comparison"], data["experiments"]
    finished = sum(len(experiments[task]) for task in TASKS)
    lines = ["# NeuroField v3.5", "", f"五项全预算实验**{data['status']}**，已记录 **{finished}/15** 个正式种子。",
             f"{SCOPE}。", ""]
    if experiments["Parity"]:
        scores = "、".join(f"{k} {v:.2%}" for k, v in experiments["Parity"][0]["test"].items())
        lines.extend((f"奇偶校验种子 0 {'**通过**' if data['parity_gate_passed'] else '**未通过**'}。{scores}。", ""))
    for task in (MQAR, LUNAR, A4, VISION, ETT):
        outcome = goal(task, table[task], experiments[task], data["ettm1_ranking"])
        lines.append(f"- **{task}** {metric(task, table[task].get(V35))}。{outcome}。")
    gate = data["numerical_gate"].get("records", {})
    if set(gate) == set(TASKS):
        minimum = {kind: min(row["initial_slot_range_min"][kind] for row in gate.values())
                   for kind in ("read", "write")}
        lines.append(f"- **槽位分化** 五项配置的空状态首波均已分化，跨配置最小极差为读 "
                     f"{minimum['read']:.4f}、写 {minimum['write']:.4f}。")
    lines.extend(("", "## 架构演进与全预算协议", "",
                  "一代用并行快权重柱验证读、思、写，二代让四柱依次读写活工作空间，三代改为两波，波内同步寻址和批量投影，波间发布残差增量。三代半仍由同一个 `NeuroField` 类处理五项任务。四项监督配置每波两柱，PPO 每波一柱。",
                  "三代半的四头 α 偏置为 0.5、2、3、4，β 偏置为 0。可学习的逐柱、逐通道矩阵读出系数 `mem_scale` 从 0.25 起步。`slot_embed` 从标准差 0.20 的正态分布采样，只加入槽位寻址键。每波下投影标准差为 `1 / sqrt(waves * inner)`，所有配置的 LayerScale 初值为 0.5。三代 PPO 用过 0.707 的初值。",
                  "工作空间接收两波加权增量，所有柱用 softmax 读写，所有拍更新矩阵。残差高速路加半倍槽均值后，在 1024 尺度下逐元素软限幅。四处改动在同一模型中联合验证，任务变化无法归因于其中单个参数。",
                  "A4 与奇偶校验各 1200 步、批量 128。MQAR 训练 20 轮，每轮 250 步、批量 64。视觉使用官方 50,000 张训练图、10,000 张测试图，训练 30 轮、批量 256。ETTm1 按 12/4/4 月切分，96 拍输入预测 96 拍，批量 64，最多 20 轮，验证集早停耐心 4。PPO 每种子 513 次更新、64 环境、32 拍片段，共 1,050,624 次交互，四工况各 32 回合。",
                  "监督任务投影使用 BF16，矩阵状态、工作空间和卷积历史保持 FP32。PPO 更新使用 FP32，环境采样和正式轨迹在 CPU 上执行。矩阵记忆、三拍卷积历史与四槽工作空间维度由模型配置固定。N1X 每拍编译全图，固定形状训练与推理使用 CUDA Graph。", "",
                  "| 任务 | 一代 | 二代 | 三代 | 三代半 | 三代耗时 / 三代半耗时 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"))
    for task in TASKS:
        row = table[task]
        ratio = speed(row, V3)
        elapsed = f"{ratio:.2f} 倍" if ratio else "缺测"
        lines.append(f"| {task} | " + " | ".join(metric(task, row.get(name)) for name in VERSIONS) + f" | {elapsed} |")
    lines.extend(("", "## 数值门禁", "",
                  "FP32 逐拍比较编译实现和独立逐柱投影参考实现，覆盖输出、三类状态、读写权重和衰减门。混合重置行逐项复算。骨干和带任务头的完整模型均验证全参数梯度，绝对容差 1e-5、相对容差 1e-4。BF16 单列可执行性和偏差。", "",
                  "| 任务 | 逐拍最大绝对误差 | 完整模型前向最大误差 | 骨干 / 完整模型梯度最大绝对误差 | BF16 诊断偏差 |",
                  "| --- | ---: | ---: | ---: | ---: |"))
    for task, row in data["numerical_gate"].get("records", {}).items():
        grad = max(row["full_model_gradient_max_abs"].values())
        core_grad = max(row["gradient_max_abs"].values())
        lines.append(f"| {task} | {row['forward_max_abs']:.3g} | {row['full_model_forward_max_abs']:.3g} | "
                     f"{core_grad:.3g} / {grad:.3g} | {row['bf16_diagnostic_max_abs']:.3g} |")
    lines.extend(("", "## 同预算横评与端到端耗时", "",
                  "六个对照架构沿用历史档案。均值及样本标准差按种子等权。三代和三代半监督任务耗时覆盖训练和正式评估，机制审计单列，PPO 耗时包含训练、四工况评估及机制审计。首次形状编译发生在计时窗口内时计入耗时。其他架构保留原硬件、缓存状态和计时口径，标明仅训练的行省略耗时比。ETTm1 的实际更新数随验证集早停而变化。"))
    runtime = data["numerical_gate"].get("runtime")
    if runtime and runtime["gpu_identity"]["uuid"] == data["v3_runtime"]["gpu_identity"]["uuid"]:
        os_name = runtime["hardware"]["os"]
        lines.extend(("", f"三代和三代半的 GPU 标识一致。三代半环境为 {os_name}，PyTorch {runtime['torch']}。"))
    for task in TASKS:
        fields = v2.FIELDS[task]
        metrics = " | ".join(v2.TEST_LABELS.get(key, key) for key in fields)
        target = v2.BUDGET[task]
        lines.extend(("", f"### {task}", "", f"完整参数预算为 {target:,} ± 5%。", "",
                      f"| 架构 | 完整参数 | 种子 | {metrics} | 秒 | 耗时 / 三代半 |",
                      "| --- | ---: | --- | " + " | ".join(("---:",) * (len(fields) + 2)) + " |"))
        for name in NAMES:
            row = table[task].get(name)
            if row is None:
                lines.append("| " + " | ".join((name,) + ("缺测",) * (len(fields) + 4)) + " |")
                continue
            path = row["source"]["path"]
            target = path if path == SUMMARY else f"../../{path}"
            seeds = "、".join(map(str, row["seeds"]))
            results = " | ".join(v2.display_metric(row["metrics"][key], task) for key in fields)
            timing = v2.format_stats(row["seconds"]) if row["seconds"] else "缺测"
            timing += "（仅训练）" if row.get("seconds_scope") == "training" else ""
            ratio = speed(table[task], name)
            ratio_text = f"{ratio:.2f} 倍" if ratio and row.get("seconds_scope") != "training" else "—"
            lines.append(f"| [{name}]({target}) | {row['parameters']:,} | {seeds} | {results} | {timing} | {ratio_text} |")
        if experiments[task]:
            params = [f"种子 {r['seed']} " + " / ".join(v2.display_metric(v2.stats([r['test'][key]]), task)
                                                        for key in fields) for r in experiments[task]]
            lines.extend(("", "三代半各指标按表头顺序逐种子列出。" + "，".join(params) + "。"))
            if task == ETT:
                work = ["、".join(map(str, table[task][version]["work_by_seed"])) for version in (V3, V35)]
                lines.append(f"实际梯度更新次数按种子列出，三代为 {work[0]}，三代半为 {work[1]}。")
                clean = min(data["ettm1_ranking"], key=lambda row: row["mse"]["clean"])
                stress = min(data["ettm1_ranking"], key=lambda row: row["mse"]["sensor_stress"])
                lines.append(f"扩展历史榜按干净与压力均方误差分别归一化后等权评分。干净误差最低为 "
                             f"{clean['architecture']} {clean['mse']['clean']:.4f}，压力误差最低为 "
                             f"{stress['architecture']} {stress['mse']['sensor_stress']:.4f}。")
    lines.extend(("", "## 多时间尺度与槽位审计", "",
                  "监督任务取固定测试流的前四批。PPO 汇总名义工况有效步，四工况明细保留在 JSON。表中先按每种子平均，再等权合并已完成种子。四头 α 的偏置映射初值为 0.622、0.881、0.953、0.982，实测 α 还受输入影响。JSON 保留逐通道 `mem_scale` 学成值。",
                  "", "| 任务 | 波 / 柱 | 学成 `mem_scale` 均值 ± 通道标准差 | 学成 α 偏置映射 | 实测 α | 读槽权重 | 写槽权重 |",
                  "| --- | --- | ---: | --- | --- | --- | --- |"))
    findings = []
    for task in TASKS:
        rows = experiments[task]
        if not rows:
            continue
        selected = [r["mechanism"]["selected"] for r in rows]
        audits = [r["audit"][v2.AUDIT_CASE[task]] for r in rows]
        scales = np.asarray([r["mem_scale"] for r in selected])
        scale_mean = scales.mean(axis=(0, 2))
        scale_std = scales.std(axis=2).mean(axis=0)
        ab = np.mean([r["alpha_from_bias"] for r in selected], axis=0)
        arrays = [np.mean([r[k] for r in audits], axis=0) for k in ("alpha", "read", "write")]
        cols = rows[0]["architecture"]["cols_per_wave"]
        for col, mean in enumerate(scale_mean):
            values = " | ".join(vector(a[col]) for a in (ab, *arrays))
            lines.append(f"| {task} | {1 + col // cols} / {col} | {mean:.3f} ± {scale_std[col]:.3f} | {values} |")
        long_mass = np.mean([np.asarray(r["alpha_hist"])[..., -1] / r["samples"] for r in audits], axis=0)
        slots = data["workspace_slot_audit"][task]
        read, write = (f"{slots[V3][kind]['max_range_of_seed_mean']:.4f} 至 "
                       f"{slots[V35][kind]['max_range_of_seed_mean']:.4f}" for kind in ("read", "write"))
        init = data["numerical_gate"]["records"][task]["initial_slot_range_min"]
        increased = int(np.count_nonzero(scales.mean(axis=-1) > .25))
        findings.append(f"- **{task}** 逐头 α 落入 [0.95, 1] 的比例最高为 {long_mass.max():.1%}。"
                        f"三代到三代半的单柱槽权重最大极差，读 {read}，写 {write}。"
                        f"空状态首波最小槽权重极差，读 {init['read']:.4f}，写 {init['write']:.4f}。"
                        f"按种子逐柱计，{increased}/{scales.shape[0] * scales.shape[1]} 个柱的 `mem_scale` 均值高于初值。")
    if findings:
        lines.extend(("", "三代在空状态首波给各槽均分 0.25，逐槽保留门使后续测试流的均值已有千分位差异。"
                      "三代半通过空状态首波验证直接确认槽位可区分，实际任务中的分化幅度用下列极差衡量。", "", *findings))
    lines.extend(("", "## 复现", "",
                  "基于提交 `d0ddf85b`。在本机 ARM64 WSL2 中从本目录执行 `bash local.sh pipeline`，任务按键值联想、PPO、奇偶校验与 A4、视觉、时序的顺序运行。`geometry` 检查参数预算，`verify` 独立运行数值门禁，`report` 从逐种子证据生成交付件。训练中断后用原命令恢复，完成种子清理权重与恢复文件，保留权重散列、训练曲线、GPU 采样、执行配方和门值直方图。",
                  f"[逐种子证据]({SUMMARY}) · [高清四联图]({IMAGE})", ""))
    return "\n".join(lines)


def matrix(ax, values, rows, cols, title, *, digits=2, lo=0., hi=1., cmap="Blues", labels=None):
    array = np.array(values, dtype=float)
    plot = ax.imshow(array, vmin=lo, vmax=hi, cmap=cmap, aspect="auto", interpolation="nearest")
    ax.set(xticks=range(len(cols)), xticklabels=cols, yticks=range(len(rows)), yticklabels=rows, title=title)
    ax.tick_params(axis="both", length=0, pad=4)
    for (r, c), value in np.ndenumerate(array):
        red, green, blue, opacity = plot.cmap(plot.norm(value))
        luminance = .213 * red + .715 * green + .072 * blue if opacity else 1.
        color = "white" if luminance < .50 else "#172e41"
        label = labels[r][c] if labels is not None else f"{value:.{digits}f}" if np.isfinite(value) else "—"
        ax.text(c, r, label, ha="center", va="center", color=color, fontsize=8)


def score(row, specs):
    if not row or not row["complete"] or not row["within_budget"]:
        return np.nan
    return 100 * sum(spec["weight"] * np.clip((row["metrics"][spec["key"]]["mean"] - spec["low"]) /
                                              (spec["high"] - spec["low"]), 0, 1) for spec in specs)


def comparison(group, data):
    values = [[score(data["comparison"][task].get(name), data["orthobench_metrics"][task])
               for task in TASKS] for name in NAMES]
    matrix(group.subplots(), values, SHORT, [v2.LABELS[task] for task in TASKS],
           "按 OrthoBench 锚点换算的单项分数", hi=100, digits=1)


def evolution(group, data):
    table = data["comparison"]
    values = [[score(table[task].get(name), data["orthobench_metrics"][task]) for name in VERSIONS] for task in TASKS]
    ax, detail = group.subplots(2, 1, gridspec_kw={"height_ratios": (3, 2)})
    for task, points, color, marker in zip(TASKS, values, COLORS[:5], "os^vD", strict=True):
        ax.plot(range(len(VERSIONS)), points, color=color, marker=marker, label=v2.LABELS[task], lw=1.6, alpha=.90)
    ax.set(xticks=range(len(VERSIONS)), xticklabels=SHORT[-4:], ylim=(-4, 104), ylabel="单项分数")
    ax.grid(axis="y", alpha=.20)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=5, fontsize=8, frameon=False)

    def compact(task, name):
        row = table[task].get(name)
        if not row:
            return "—"
        keys = v2.FIELDS[ETT] if task == ETT else (v2.PRIMARY[task],)
        means = [row["metrics"][key]["mean"] for key in keys]
        return " / ".join(f"{mean:.4f}" if task == ETT else f"{mean:.2f}" if task == LUNAR else f"{mean:.2%}"
                          for mean in means)

    notes = [[compact(task, name) for name in VERSIONS] for task in TASKS]
    matrix(detail, values, [v2.LABELS[task] for task in TASKS], SHORT[-4:], "三种子均值", hi=100, labels=notes)


def pareto(group, table):
    axes = group.subplots(2, 1)
    for ax, task in zip(axes, (VISION, MQAR), strict=True):
        points = []
        for name, label, color in zip(NAMES, SHORT, COLORS, strict=True):
            row = table[task].get(name)
            if row and row["complete"] and row["within_budget"] and row["seconds"]:
                x = row["seconds"]["mean"]
                y = row["metrics"][v2.PRIMARY[task]]["mean"] * 100
                points.append((x, y))
                ax.scatter(x, y, label=label, color=color, s=53 if name == V35 else 32,
                           marker="D" if name == V35 else "o", zorder=3)
        frontier = []
        for x, y in sorted(points, key=lambda pt: (pt[0], -pt[1])):
            if not frontier or y > frontier[-1][1]:
                frontier.append((x, y))
        if frontier:
            ax.plot(*zip(*frontier, strict=True), "--", color="#536579", lw=1)
        ax.set(title=task, ylabel="准确率 (%)", xlabel="记录耗时 (秒)", xscale="log")
        ax.grid(alpha=.20)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.16), ncol=4, fontsize=7, frameon=False)


def mechanism(group, experiments):
    alpha, read, write, scales, labels = [], [], [], [], []
    for task in TASKS:
        records = experiments[task]
        audits = [r["audit"][v2.AUDIT_CASE[task]] for r in records]
        if not audits:
            alpha.append([np.nan] * 4)
            read.append([np.nan] * 4)
            write.append([np.nan] * 4)
            scales.append([np.nan])
            labels.append(v2.LABELS[task])
            continue
        for values, key in zip((alpha, read, write), ("alpha", "read", "write"), strict=True):
            values.extend(np.mean([r[key] for r in audits], axis=0))
        scale = np.asarray([r["mechanism"]["selected"]["mem_scale"] for r in records])
        scales.extend(scale.mean(axis=(0, 2))[:, None])
        labels.extend(f"{v2.LABELS[task]} {col}" for col in range(len(audits[0]["alpha"])))
    a, r, w, scale = group.subplots(1, 4, sharey=True, gridspec_kw={"width_ratios": (4, 4, 4, 1.8)})
    # 第一行记录所有柱共享的四头初始化。
    initial = next((row["mechanism"]["initial"] for runs in experiments.values()
                    for row in runs if "mechanism" in row), None)
    initial_alpha = initial["alpha_from_bias"][0] if initial else [np.nan] * 4
    initial_scale = [np.mean(initial["mem_scale"][0])] if initial else [np.nan]
    matrix(a, [initial_alpha, *alpha], ["初值", *labels], list("0123"), "实测 α", cmap="Blues")
    offsets = np.abs(np.asarray([*read, *write]) - .25)
    span = max(.003, float(offsets[np.isfinite(offsets)].max(initial=0)))
    low, high = .25 - span, .25 + span
    for ax, values, title in ((r, read, "读槽"), (w, write, "写槽")):
        matrix(ax, [[np.nan] * 4, *values], ["初值", *labels], list("0123"),
               f"{title}权重", digits=3, lo=low, hi=high, cmap="RdBu_r")
    scale_values = np.asarray([initial_scale, *scales])
    scale_span = max(.03, float(np.abs(scale_values[np.isfinite(scale_values)] - .25).max(initial=0)))
    matrix(scale, scale_values, ["初值", *labels], ["均值"], "矩阵读出系数",
           digits=3, lo=.25 - scale_span, hi=.25 + scale_span, cmap="RdBu_r")
    for ax in (r, w, scale):
        ax.tick_params(labelleft=False)


def check_text(fig, titles):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = list(titles)
    for ax in fig.axes:
        labels.extend((ax.title, ax.xaxis.label, ax.yaxis.label, *ax.texts))
        for bounds, locations, captions in ((ax.get_xlim(), ax.get_xticks(), ax.get_xticklabels()),
                                             (ax.get_ylim(), ax.get_yticks(), ax.get_yticklabels())):
            lower, upper = sorted(bounds)
            labels.extend(label for location, label in zip(locations, captions) if lower <= location <= upper)
        if legend := ax.get_legend():
            labels.extend(legend.get_texts())
    boxes = [(label.get_text(), label.get_window_extent(renderer))
             for label in labels if label.get_visible() and label.get_text()]
    for index, (label, box) in enumerate(boxes):
        if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.x1 or box.y1 > fig.bbox.y1:
            raise ValueError(f"图中文字超出画布：{label}")
        for other, other_box in boxes[index + 1:]:
            if box.overlaps(other_box):
                raise ValueError(f"图中文字重叠：{label}、{other}")


def draw(data):
    fonts = Path(os.environ.get("NEUROFIELD_FONT_DIR", "/mnt/c/Windows/Fonts"))
    regular, bold = (font_manager.FontProperties(fname=str(fonts / name)) for name in ("msyh.ttc", "msyhbd.ttc"))
    for font in (regular, bold):
        font_manager.fontManager.addfont(font.get_file())
    plt.rcParams.update({"font.family": regular.get_name(), "font.size": 9, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(24, 17), layout="constrained")
    headline = fig.suptitle(f"NeuroField v3.5　五项全预算实验 · {data['status']}", fontproperties=bold, fontsize=22)
    groups = fig.subfigures(2, 2, wspace=.05, hspace=.08)
    titles = ("五项正交横评", "一代至三代半指标演进", "视觉与联想速度精度帕累托", "工作空间读写与矩阵记忆")
    headings = [group.suptitle(title, fontproperties=bold, fontsize=15)
                for group, title in zip(groups.flat, titles, strict=True)]
    comparison(groups[0, 0], data)
    evolution(groups[0, 1], data)
    pareto(groups[1, 0], data["comparison"])
    mechanism(groups[1, 1], data["experiments"])
    check_text(fig, (headline, *headings))
    fig.set_layout_engine("none")
    target = (HERE / IMAGE).with_suffix(".tmp")
    fig.savefig(target, format="png", dpi=220, facecolor="white")
    plt.close(fig)
    target.replace(HERE / IMAGE)


def publish():
    data = collect()
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    if len(payload.encode("utf-8")) >= 2_000_000:
        raise ValueError("汇总超过 2 MB")
    draw(data)
    for filename, content in ((SUMMARY, payload), ("README.md", markdown(data))):
        path = HERE / filename
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)


if __name__ == "__main__":
    publish()
