"""从已落盘的实验结果生成中文验收报告、汇总及高清四联图。"""
import json
import os
from pathlib import Path

from matplotlib import font_manager, pyplot as plt
import numpy as np

from runs.neurofield_v2 import plot_report as v2

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
CACHE = HERE.parents[3] / ".cache" / HERE.name
STEM = HERE.name
SUMMARY = STEM + "_summary.json"
IMAGE = STEM + "_results.png"
SCOPE = "本次为本地 N1X 离线模型架构验证，RK3588 实板验收待完成"
A4, MQAR, VISION, ETT, LUNAR = TASKS = v2.TASKS
V1, V2, V3, V85 = v2.V1, v2.V2, "NeuroField v3", v2.V85
NAMES = (*v2.NAMES, V3)
SHORT = (*v2.NAMES[:5], "NeuroGraph v8.5", "神经场一代", "神经场二代", "神经场三代")
COLORS = (*v2.COLORS, "#123a57")


def speed(table, name):
    baseline = table.get(name, {}).get("seconds")
    current = table.get(V3, {}).get("seconds")
    return baseline["mean"] / current["mean"] if baseline and current else None


def collect():
    archive_path = HERE.parent / "neurofield_v2/neurofield_v2_summary.json"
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
    passed = bool(parity) and set(parity[0]["test"]) == {"L32", "L64", "L128", "L256"} and all(
        score == 1 for score in parity[0]["test"].values())
    baseline_match = all(table[task][name]["complete"] and table[task][name]["within_budget"]
                         for task in TASKS for name in NAMES[:6])
    for task in TASKS:
        if experiments[task]:
            table[task][V3] = v2.summarize(experiments[task], task, {"path": SUMMARY})
        for name, records in ((V2, archive["experiments"][task]), (V3, experiments[task])):
            if records:
                field = "transitions" if task == LUNAR else "gradient_steps"
                table[task][name]["work_by_seed"] = [record[field] for record in records]
    complete = all(table[task].get(V3, {}).get("complete") and table[task][V3]["within_budget"] for task in TASKS)
    numerical = set(gate.get("records", [])) == set(TASKS)
    status = ("已完成" if complete and baseline_match and numerical and passed else
              "奇偶校验门禁失败" if parity and not passed else "尚未完成")
    spec_path = RESEARCH / "ortho_bench/spec.json"
    spec = {row["task"]: row["metrics"] for row in v2.read(spec_path)["dimensions"][:6]}
    v2_runtime = archive["numerical_gate"]["runtime"]
    return dict(status=status, rk3588=SCOPE, parity_gate_passed=passed, numerical_gate=gate,
                full_budget_runs_complete=complete, matched_baselines_complete=baseline_match,
                v2_runtime=v2_runtime,
                comparison=table, experiments=experiments, orthobench_metrics={task: spec[task] for task in TASKS},
                orthobench_spec=v2.origin(spec_path))


def metric(task, row):
    keys = v2.FIELDS[ETT] if task == ETT else (v2.PRIMARY[task],)
    return " / ".join(v2.display_metric(row["metrics"][key], task) for key in keys) if row else "缺测"


def goal(task, table, records):
    if len(records) < 3:
        return "待完整三种子"
    row = table[V3]["metrics"]
    if task in (A4, MQAR):
        count = sum(record["test"][v2.PRIMARY[task]] >= .999 for record in records)
        return f"{count}/3 种子达到 99.9%"
    if task == VISION:
        count = sum(record["test"]["top1"] >= .78 for record in records)
        return (f"均值{'达到' if row['top1']['mean'] >= .78 else '低于'} 78%，{count}/3 种子达到 78%，"
                f"较二代耗时比 {speed(table, V2):.2f} 倍")
    if task == ETT:
        flags = tuple(row[key]["mean"] <= limit for key, limit in (("clean", .395), ("sensor_stress", .50)))
        ratio = speed(table, V85)
        return f"干净、压力、两倍提速共命中 {sum((*flags, ratio >= 2))}/3 项，耗时比 {ratio:.2f} 倍"
    count = sum(record["test"]["nominal"] >= 195 for record in records)
    return f"名义均值{'达到' if row['nominal']['mean'] >= 195 else '低于'} 195，{count}/3 种子达到 195"


def vector(values, places=3):
    return "、".join(f"{value:.{places}f}" for value in values)


def markdown(data):
    table, experiments = data["comparison"], data["experiments"]
    finished = sum(len(experiments[task]) for task in TASKS)
    lines = ["# NeuroField v3", "", f"五项全预算实验**{data['status']}**，已记录 **{finished}/15** 个正式种子。",
             f"{SCOPE}。", ""]
    if experiments["Parity"]:
        scores = "、".join(f"{k} {v:.2%}" for k, v in experiments["Parity"][0]["test"].items())
        lines.extend((f"奇偶校验种子 0 {'**通过**' if data['parity_gate_passed'] else '**未通过**'}。{scores}。", ""))
    for task in TASKS:
        lines.append(f"- **{task}** {metric(task, table[task].get(V3))}。{goal(task, table[task], experiments[task])}。")
    lines.extend(("", "## 架构演进与全预算协议", "",
                  "一代用并行快权重柱验证读、思、写，二代让四柱依次读写活工作空间，三代改为两波，波内同步寻址、批量投影，波间发布残差增量。四头偏置从统一的 2.0 改为 −1.0、0.5、2.0、3.5。写门偏置为 −1.5，下投影按指定的小尺度正态初始化。",
                  "工作空间每拍只保留衰减后的旧内容，随后接收两波 LayerScale 加权增量。各柱和各拍都执行矩阵更新。软寻址消除了二代的硬休眠分支。读写权重仍可能在有限精度下饱和。残差高速路加半倍槽均值后逐元素软限幅，幅度尺度为 1024。监督任务旧线性读出前的 RMSNorm 同时移除，ETTm1 仍按协议恢复传感器量纲。",
                  "A4 与奇偶校验各 1200 步、批量 128。MQAR 训练 20 轮，每轮 250 步、批量 64。视觉使用官方 50,000 张训练图、10,000 张测试图，训练 30 轮、批量 256。ETTm1 按 12/4/4 月切分，96 拍输入预测 96 拍，批量 64，最多 20 轮，验证集早停耐心 4。PPO 每种子 513 次更新、64 环境、32 拍片段，共 1,050,624 次交互，四工况各 32 回合。",
                  "监督任务投影使用 BF16，矩阵状态、工作空间和卷积历史保持 FP32。PPO 更新使用 FP32，环境采样和正式轨迹在 CPU 上执行。N1X 每拍以固定形状编译全图，固定形状训练与推理使用 CUDA Graph。", "",
                  "| 任务 | 一代 | 二代 | 三代 | 二代耗时 / 三代耗时 |",
                  "| --- | ---: | ---: | ---: | ---: |"))
    for task in TASKS:
        row = table[task]
        ratio = speed(row, V2)
        elapsed = f"{ratio:.2f} 倍" if ratio else "缺测"
        lines.append(f"| {task} | " + " | ".join(metric(task, row.get(name)) for name in (V1, V2, V3)) + f" | {elapsed} |")
    lines.extend(("", "## 数值门禁", "",
                  "FP32 逐拍比较编译实现和独立逐柱投影参考实现，覆盖输出、三类状态、读写权重和衰减门。混合重置行逐项复算。骨干和带任务头的完整模型均验证全参数梯度，绝对容差 1e-5、相对容差 1e-4。BF16 单列可执行性和偏差。", "",
                  "| 任务 | 逐拍最大绝对误差 | 完整模型最大绝对误差 | 完整模型梯度最大绝对误差 | BF16 诊断偏差 |",
                  "| --- | ---: | ---: | ---: | ---: |"))
    for task, row in data["numerical_gate"].get("records", {}).items():
        grad = max(row["full_model_gradient_max_abs"].values())
        lines.append(f"| {task} | {row['forward_max_abs']:.3g} | {row['full_model_forward_max_abs']:.3g} | "
                     f"{grad:.3g} | {row['bf16_diagnostic_max_abs']:.3g} |")
    lines.extend(("", "## 同预算横评与端到端耗时", "",
                  "均值及样本标准差按种子等权。历史结果沿用原硬件、编译缓存和计时口径。耗时含训练及正式评估时可横向参照，标明仅训练的记录另有计时边界。三代监督任务机制审计单列，PPO 耗时包含评估与机制审计。表中倍数为各存档均值之比。ETTm1 的停止轮数由验证集决定，耗时包含实际完成的轮数。"))
    runtime = data["numerical_gate"].get("runtime")
    if runtime and runtime["gpu_identity"]["uuid"] == data["v2_runtime"]["gpu_identity"]["uuid"]:
        os_name = runtime["hardware"]["os"]
        lines.extend(("", f"二代和三代的 GPU 标识一致。三代环境为 {os_name}，PyTorch {runtime['torch']}。"))
    for task in TASKS:
        fields = v2.FIELDS[task]
        metrics = " | ".join(v2.TEST_LABELS.get(key, key) for key in fields)
        lines.extend(("", f"### {task}", "", f"| 架构 | 完整参数 | 种子 | {metrics} | 秒 | 耗时 / 三代 |",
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
            params = [f"s{r['seed']} {v2.display_metric(v2.stats([r['test'][v2.PRIMARY[task]]]), task)}"
                      for r in experiments[task]]
            lines.extend(("", "三代主指标逐种子为 " + "、".join(params) + "。"))
            if task == ETT:
                work = ["、".join(map(str, table[task][version]["work_by_seed"])) for version in (V2, V3)]
                lines.append(f"早停后的实际梯度更新次数按种子列出，二代为 {work[0]}，三代为 {work[1]}。")
    lines.extend(("", "## 多时间尺度与槽位审计", "",
                  "监督任务取固定测试流的前四批。PPO 汇总名义工况有效步，四工况明细保留在 JSON。初始 α 为偏置的 sigmoid，实测 α 还受输入影响。表中先按每种子平均，再等权合并已完成种子。各列依次展示头或槽 0 至 3。",
                  "", "| 任务 | 波 / 柱 | LayerScale 初值 / 学成 | 学成 α 偏置映射 | 实测 α | 读槽权重 | 写槽权重 |",
                  "| --- | --- | ---: | --- | --- | --- | --- |"))
    findings = []
    for task in TASKS:
        rows = experiments[task]
        if not rows:
            continue
        selected = [r["mechanism"]["selected"] for r in rows]
        audits = [r["audit"][v2.AUDIT_CASE[task]] for r in rows]
        layers = np.mean([r["layer_scale"] for r in selected], axis=0)
        carry = np.mean([r["carry_gate"] for r in selected], axis=0)
        ab = np.mean([r["alpha_from_bias"] for r in selected], axis=0)
        arrays = [np.mean([r[k] for r in audits], axis=0) for k in ("alpha", "read", "write")]
        cols = rows[0]["architecture"]["cols_per_wave"]
        start = rows[0]["mechanism"]["initial"]["layer_scale"][0]
        for col, layer in enumerate(layers):
            values = " | ".join(vector(a[col]) for a in (ab, *arrays))
            lines.append(f"| {task} | {1 + col // cols} / {col} | {start:.3f} / {layer:.3f} | {values} |")
        lines.append(f"| {task} | 跨拍槽保留率 | — | — | — | {vector(carry)} | — |")
        long_mass = np.mean([np.asarray(r["alpha_hist"])[..., -1] / r["samples"] for r in audits], axis=0)
        active = np.max([r["asleep"] for r in audits])
        slot_ranges = (np.ptp(array, axis=-1).max() for array in arrays[1:])
        read_range, write_range = slot_ranges
        findings.append(f"- **{task}** 逐头 α 落入 [0.95, 1] 的比例最高为 {long_mass.max():.1%}。"
                        f"两波 LayerScale 均值分别为 {layers[:cols].mean():.3f}、{layers[cols:].mean():.3f}。"
                        f"单柱槽权重最大极差读 {read_range:.3f}、写 {write_range:.3f}。"
                        f"审计窗口内最高全零读权重率 {active:.1%}。")
    if findings:
        lines.extend(("", *findings))
    lines.extend(("", "## 复现", "",
                  "在 ARM64 WSL2 中从本目录执行 `bash local.sh pipeline`。`geometry` 检查参数预算，`verify` 独立运行数值门禁，`report` 从逐种子证据生成交付件。训练中断后以原命令继续。完成种子写入结果后清理权重与恢复文件，保留权重散列、训练曲线、GPU 采样、执行配方和门值直方图。",
                  f"[逐种子证据]({SUMMARY}) · [高清四联图]({IMAGE})", ""))
    return "\n".join(lines)


def matrix(ax, values, rows, cols, title, *, digits=2, lo=0., hi=1., cmap="Blues", labels=None):
    array = np.array(values, dtype=float)
    ax.imshow(array, vmin=lo, vmax=hi, cmap=cmap, aspect="auto", interpolation="nearest")
    ax.set(xticks=range(len(cols)), xticklabels=cols, yticks=range(len(rows)), yticklabels=rows, title=title)
    ax.tick_params(axis="both", length=0, pad=4)
    for (r, c), value in np.ndenumerate(array):
        color = "white" if value > lo + .66 * (hi - lo) else "#172e41"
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


def evolution(group, table):
    values = [[score(table[task].get(name), (dict(key=v2.PRIMARY[task], low=lo, high=hi, weight=1),))
               for name in (V1, V2, V3)] for task, (lo, hi) in zip(
                   TASKS, ((0, 1), (0, 1), (0, 1), (.70, .35), (-100, 250)), strict=True)]
    notes = [[metric(task, table[task].get(name)) for name in (V1, V2, V3)] for task in TASKS]
    matrix(group.subplots(), values, [v2.LABELS[task] for task in TASKS], SHORT[-3:],
           "准确率、双工况均方误差及名义回报", hi=100, labels=notes)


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
                ax.scatter(x, y, label=label, color=color, s=43, marker="D" if name == V3 else "o", zorder=3)
        frontier = []
        for x, y in sorted(points, key=lambda pt: (pt[0], -pt[1])):
            if not frontier or y > frontier[-1][1]:
                frontier.append((x, y))
        if frontier:
            ax.plot(*zip(*frontier, strict=True), "--", color="#536579", lw=1)
        ax.set(title=task, ylabel="准确率 (%)", xlabel="记录耗时 (秒)", xscale="log")
        ax.grid(alpha=.20)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.13), ncol=3, fontsize=7, frameon=False)


def mechanism(group, experiments):
    alpha, read, write, labels = [], [], [], []
    for task in TASKS:
        records = experiments[task]
        audits = [r["audit"][v2.AUDIT_CASE[task]] for r in records]
        if not audits:
            alpha.append([np.nan] * 4)
            read.append([np.nan] * 4)
            write.append([np.nan] * 4)
            labels.append(v2.LABELS[task])
            continue
        for values, key in zip((alpha, read, write), ("alpha", "read", "write"), strict=True):
            values.extend(np.mean([r[key] for r in audits], axis=0))
        labels.extend(f"{v2.LABELS[task]} {col}" for col in range(len(audits[0]["alpha"])))
    a, r, w = group.subplots(1, 3, sharey=True)
    # 第一行记录所有柱共享的四头初始化。
    initial = next((row["mechanism"]["initial"]["alpha_from_bias"][0]
                    for runs in experiments.values() for row in runs if "mechanism" in row), [np.nan] * 4)
    matrix(a, [initial, *alpha], ["初值", *labels], list("0123"), "头部 α", cmap="Blues")
    offsets = np.abs(np.asarray([*read, *write]) - .25)
    span = max(.003, float(offsets[np.isfinite(offsets)].max(initial=0)))
    low, high = .25 - span, .25 + span
    for ax, values, title in ((r, read, "读槽"), (w, write, "写槽")):
        matrix(ax, [[np.nan] * 4, *values], ["初值", *labels], list("0123"),
               f"{title}\n色阶 {low:.3f} 至 {high:.3f}", digits=3, lo=low, hi=high, cmap="PuBu")
    for ax in (r, w):
        ax.tick_params(labelleft=False)


def draw(data):
    fonts = Path(os.environ.get("NEUROFIELD_FONT_DIR", "/mnt/c/Windows/Fonts"))
    regular, bold = (font_manager.FontProperties(fname=str(fonts / name)) for name in ("msyh.ttc", "msyhbd.ttc"))
    for font in (regular, bold):
        font_manager.fontManager.addfont(font.get_file())
    plt.rcParams.update({"font.family": regular.get_name(), "font.size": 9, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(24, 17), layout="constrained")
    fig.suptitle(f"NeuroField v3　五项全预算实验 · {data['status']}", fontproperties=bold, fontsize=22)
    groups = fig.subfigures(2, 2, wspace=.05, hspace=.08)
    for group, title in zip(groups.flat, ("五项正交横评", "一代至三代指标演进", "视觉与联想速度精度帕累托",
                                         "时间尺度与工作空间寻址"), strict=True):
        group.suptitle(title, fontproperties=bold, fontsize=15)
    comparison(groups[0, 0], data)
    evolution(groups[0, 1], data["comparison"])
    pareto(groups[1, 0], data["comparison"])
    mechanism(groups[1, 1], data["experiments"])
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
