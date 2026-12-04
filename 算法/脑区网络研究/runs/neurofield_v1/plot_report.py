"""从逐种子 JSON 生成中文报告、比较表和四联图。"""
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
CACHE = HERE.parents[3] / ".cache" / HERE.name
FAMILY, V85 = "NeuroField v1", "NeuroGraph v8.5"
A4, MQAR, VISION, LUNAR = "A4", "MQAR-256", "Patch-CIFAR-10", "LunarLander-v3"
TASKS = (A4, MQAR, VISION, LUNAR)
NAMES = ("Transformer", "Mamba", "GRU", "DeltaNet", "AxiomV3", V85, FAMILY)
SHORT = (*NAMES[:5], "八代半", "神经场")
FIELDS = {A4: ("L32", "L64", "L128"), MQAR: ("L256", "L512"), VISION: ("top1",),
          LUNAR: ("nominal", "sensor_faults", "heavy_wind", "composite")}
LABELS = {A4: "群状态跟踪", MQAR: "键值联想", VISION: "图块视觉", LUNAR: "月面着陆"}
PRIMARY = dict(zip(TASKS, ("L128", "L512", "top1", "nominal"), strict=True))
BUDGET = dict(zip(TASKS, (163_000, 300_000, 300_000, 62_500), strict=True))
TEST_LABELS = {"top1": "首选准确率", "nominal": "名义", "sensor_faults": "传感器故障",
               "heavy_wind": "强风", "composite": "复合"}
COLORS = ("#416dbf", "#8c70ba", "#bd6f32", "#658f50", "#288e8e", "#6b7686", "#ba3c57")
AUDIT_CASE = dict(zip(TASKS, ("L128", "L512", "test", "nominal"), strict=True))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def origin(path):
    with path.open("rb") as stream:
        return dict(path=path.relative_to(RESEARCH).as_posix(), sha256=file_digest(stream, "sha256").hexdigest())


def stats(values):
    return dict(by_seed=values, mean=mean(values), sample_sd=stdev(values) if len(values) > 1 else None)


def results(rows, task, source):
    rows = sorted(rows, key=lambda row: row["seed"])
    seeds = [row["seed"] for row in rows]
    count = rows[0]["parameters"]
    if any(row["parameters"] != count for row in rows) or len(seeds) != len(set(seeds)):
        raise ValueError(f"种子或参数量不一致：{task} {source}")
    complete = seeds == [0, 1, 2]
    metrics = {key: stats([r["test"][key] for r in rows]) for key in FIELDS[task]}
    timing = [r.get("elapsed_seconds") for r in rows]
    return dict(seeds=seeds, parameters=count, within_budget=abs(count - BUDGET[task]) <= .05 * BUDGET[task],
                complete=complete, metrics=metrics, seconds=stats(timing) if all(t is not None for t in timing) else None,
                source=source, steps=[r.get("transitions" if task == LUNAR else "gradient_steps") for r in rows])


def historical():
    runs = RESEARCH / "runs"
    v2 = runs / "axiomnet_v2/benchmark_summary.json"
    public = runs / "axiomnet_public_suite_v1/benchmark_summary.json"
    v3 = runs / "axiomnet_v3/benchmark_summary.json"
    lander = runs / "axiomnet_v3/lunar_fair_baselines.json"
    cifar = RESEARCH / "ortho_bench/vision_cifar10.json"
    lander_data = read(lander)
    axiom, vision = read(v3)["cells"], read(cifar)["families"]
    grouped = {A4: read(v2)["cells"][A4], MQAR: read(public)["cells"][MQAR]}
    aliases = ("CausalTransformer", "MambaSSM", "GRU", "AxiomNet")
    visual_alias = dict(zip(NAMES[:5], ("CausalTransformer", "MambaSSM", "Modern GRU",
                                      "DeltaNet (AxiomNet v1)", "AxiomV3-Unified"), strict=True))
    lunar_alias = dict(zip(NAMES[:5], (*aliases, "AxiomV3-Unified"), strict=True))
    out = {}
    for task in TASKS:
        table = out[task] = {}
        sources = {}
        latest = runs / "neurograph_v85" / (task + ".json")
        sources[V85] = (read(latest)["records"], latest)
        if task in grouped:
            path = v2 if task == A4 else public
            sources.update({name: (list(grouped[task][alias].values()), path)
                            for name, alias in zip(NAMES[:4], aliases, strict=True)})
            sources["AxiomV3"] = (list(axiom[task].values()), v3)
        if task == VISION:
            sources.update({name: (vision[alias]["records"], cifar) for name, alias in visual_alias.items()})
        metric = "return" if task == LUNAR else "accuracy"
        for name, (rows, path) in sources.items():
            converted = []
            for row in rows:
                metrics = ({"top1": row["top1"]} if task == VISION else
                           {key: row["test"][key][metric] for key in FIELDS[task]})
                converted.append(dict(row, test=metrics))
            table[name] = results(converted, task, origin(path))
        if task == LUNAR:
            for name, alias in lunar_alias.items():
                entry = lander_data["models"].get(alias)
                if entry is None:
                    continue
                timings = axiom[LUNAR] if name == "AxiomV3" else {}
                rows = [dict(seed=seed, parameters=entry["parameters"],
                             transitions=lander_data["transitions_per_seed"],
                             elapsed_seconds=timings.get(str(seed), {}).get("elapsed_seconds"),
                             test={k: v["seed_means"][i] for k, v in entry["regimes"].items()})
                        for i, seed in enumerate(lander_data["seeds"])]
                table[name] = results(rows, task, origin(lander))
                if timings:
                    table[name]["timing_source"] = origin(v3)
    return out


def collect():
    base = historical()
    reruns = {}
    aliases = {"AxiomNet": "DeltaNet", "MambaSSM": "Mamba", "GRU": "GRU"}
    for task in TASKS:
        for folder in sorted((CACHE / "baselines" / task).glob("*")):
            records = [read(path) for path in sorted(folder.glob("s*/result.json"))]
            if records:
                name = aliases[folder.name]
                reruns.setdefault(task, {})[name] = records
                row = results(records, task, {"path": "neurofield_v1_summary.json"})
                if row["complete"] and row["within_budget"]:
                    base[task][name] = row
    runs = {}
    for task in (*TASKS, "Parity"):
        paths = sorted((CACHE / "full" / task).glob("s*/result.json"))
        runs[task] = [read(p) for p in paths]
        if runs[task] and task in TASKS:
            base[task][FAMILY] = results(runs[task], task, {"path": "neurofield_v1_summary.json"})
    gate = CACHE / "equivalence.json"
    rows = [r for task in TASKS for r in runs[task]]
    parity = bool(runs["Parity"]) and all(v == 1. for v in runs["Parity"][0]["test"].values())
    compatible = len({json.dumps(r["architecture"], sort_keys=True) for r in rows}) <= 1 and len(
        {r["pulses"] for r in rows}) <= 1
    if not compatible:
        raise ValueError("四项任务的统一骨干配置不一致")
    status = "partial"
    if len(rows) == 12 and gate.exists():
        status = "complete" if parity else "parity_gate_failed"
    benchmark_complete = all(name in base[task] and base[task][name]["complete"] and
                             base[task][name]["within_budget"] for task in TASKS for name in NAMES)
    return dict(status=status, matched_comparison_complete=benchmark_complete,
                comparison=base, experiments=runs, parity_gate_passed=parity,
                matched_baseline_reruns=reruns,
                numerical_gate=read(gate) if gate.exists() else None,
                pilots=[read(p) for p in sorted(CACHE.glob("pilot_*/A4/s0/result.json"))],
                rk3588="RK3588 实板验收待完成")


def format_stats(value, scale=1, suffix=""):
    if value is None:
        return "缺记录"
    digits = 3 if suffix else 2
    output = f"{value['mean'] * scale:.{digits}f}{suffix}"
    if value["sample_sd"] is not None:
        output += f" ± {value['sample_sd'] * scale:.{digits}f}{suffix}"
    return output


def audit_tables(text, rows):
    text.extend(("", "## 机制审计", "",
                 "监督任务从固定测试流取前四批，月面着陆使用每种工况全部有效回合步。每个种子先独立汇总，表中完成种子等权。"
                 "衰减和寻址统计覆盖全部柱、头和脉动，包含休眠时计算的门值。"
                 "有效时间常数为逐拍的 −1／ln(α)，仅描述衰减门本身。"
                 "审计计算将 α 限在 [1e-7, 1−1e-7] 以避免对数端点，接近饱和的门值会拉高时间常数均值。"
                 "查询偏置比例是寻址倾向的观测量。"
                 "固定寄存器或键值检索的功能解释仍需干预验证。"))
    for task in TASKS:
        key = AUDIT_CASE[task]
        seeds = [r["audit"][key] for r in rows[task] if key in r.get("audit", {})]
        if not seeds:
            continue
        arrays = {k: np.mean([r[k] for r in seeds], axis=0) for k in ("asleep", "alpha", "bias", "tau")}
        all_heads = np.array([r["bias"] for r in seeds])
        text.extend(("", f"### {task} · {TEST_LABELS.get(key, key)}", "",
                     f"平均衰减门为 {arrays['alpha'].mean():.4f}。"
                     f"柱级零共振率为 {arrays['asleep'].min():.2%} 至 {arrays['asleep'].max():.2%}。"
                     f"按种子、柱及头计算的平均查询偏置占比为 {all_heads.min():.2%} 至 {all_heads.max():.2%}。", "",
                     "| 脉动 | 柱 | 零共振 | 平均衰减门 α | 平均衰减时间常数（拍） | 各头平均查询偏置占比 |",
                     "| --- | --- | ---: | ---: | ---: | --- |"))
        for pulse, column in np.ndindex(arrays["asleep"].shape):
            bias = "、".join(f"{x:.1%}" for x in arrays["bias"][pulse, column])
            text.append(f"| {pulse + 1} | {column + 1} | {arrays['asleep'][pulse, column]:.2%} | "
                        f"{arrays['alpha'][pulse, column].mean():.4f} | {arrays['tau'][pulse, column].mean():.2f} | {bias} |")


def markdown(data):
    rows, comparison = data["experiments"], data["comparison"]
    total = sum(len(rows[t]) for t in TASKS)
    text = ["# NeuroField v1", "",
            ("四项全预算实验均已完成。" if total == 12 else
             f"全预算实验已完成 **{total}／12** 个任务种子。"),
            "本次为本地 N1X 离线模型架构验证，RK3588 实板验收待完成。"]
    if rows["Parity"]:
        values = "、".join(f"{k} {v:.2%}" for k, v in rows["Parity"][0]["test"].items())
        text.append(f"奇偶校验种子 0 门禁{'通过' if data['parity_gate_passed'] else '未通过'}。{values}。")
    if data["matched_comparison_complete"]:
        text.append("四项任务中，六个对照与 NeuroField 都有种子 0、1、2 且满足本次 ±5% 参数预算。")
    for task in TASKS:
        row = comparison[task].get(FAMILY)
        if row:
            metric = PRIMARY[task]
            scale, suffix = (1, "") if task == LUNAR else (100, "%")
            text.append(f"{task} {TEST_LABELS.get(metric, metric)} 为 "
                        f"**{format_stats(row['metrics'][metric], scale, suffix)}**，"
                        f"完成 {len(row['seeds'])}／3 个种子。")
            if row["complete"]:
                rival, opponent = max(((name, base) for name, base in comparison[task].items()
                                       if name != FAMILY and base["within_budget"] and base["complete"]),
                                      key=lambda item: item[1]["metrics"][metric]["mean"])
                gap = (row["metrics"][metric]["mean"] - opponent["metrics"][metric]["mean"]) * scale
                unit = "回报点" if task == LUNAR else "个百分点"
                text.append(f"本项与参数达标的最佳对照 {rival} 相差 {gap:+.2f} {unit}。")
    text.extend(("", "## 骨干与训练协议", "",
                 "每拍将输入注入工作空间第一个槽。槽位通过可学习的携带门传递到下一拍。"
                 "四柱用内容共振读取混合槽位，用同一套读、思、写方程更新各头快权重矩阵。"
                 "零读共振精确冻结该柱的矩阵和卷积尾，并使本拍回写权重为零。批量训练仍计算全部柱。"
                 "写共振由柱输出与写签名相似度及读共振联合决定，四槽的终态以均值和均方根归一化读出。",
                 "输入编码和任务输出头沿用基准约定。骨干使用四柱、四头、四槽，按任务预算调整宽度。"
                 "矩阵、卷积尾和工作空间均是固定形状 FP32 张量。",
                 "A4 和奇偶校验各训练 1,200 步、批量 128，测试以序列末词元判分。"
                 "MQAR 使用官方 20 轮、每轮 250 步、批量 64，每个测试长度各评估 65,536 个查询。"
                 "视觉使用完整 50,000 张训练图和 10,000 张测试图，按 4×4 图块展开为 64 拍，"
                 "以末 16 拍均值分类，训练 30 轮、批量 256。"
                 "PPO 沿用 64 个环境、32 拍片段、513 次更新，合计 1,050,624 次交互，每工况每种子评估 32 回合。"
                 "复合工况沿用基准的强风、重力变化与左侧发动机冲量折半。",
                 "监督训练采用 BF16 投影、FP32 状态、编译单拍算子和固定形状 CUDA 图。PPO 沿用 FP32 更新和 CPU 环境采样。"
                 "本次 A4 以 163,000 参数为目标，月面着陆以 62,500 参数为目标。视觉和联想均以 300,000 为目标，统一采用 ±5% 限值。"))
    if data["numerical_gate"]:
        checks = data["numerical_gate"]["records"]
        mixed_delta = max(r["bf16_diagnostic_max_abs"] for r in checks)
        text.extend(("", "## 数值验收", "",
                     f"FP32 逐拍前向最大绝对误差为 {max(r['forward_max_abs'] for r in checks):.3g}。"
                     f"全参数及输入梯度最大绝对误差为 {max(max(r['gradient_max_abs'].values()) for r in checks):.3g}。"
                     "梯度验收采用绝对容差 1e-5、相对容差 1e-4。测试覆盖混合重置、精确休眠和一、二次脉动。"
                     f"BF16 路径的输出相对 FP32 最大绝对偏差为 {mixed_delta:.3g}，另验了状态数据类型、"
                     "前向有限值和反向可执行性。1e-4 前向等价门限用于相同精度的 FP32 对照。"))
    if data["pilots"]:
        text.extend(("", "A4 验证集脉动预试只使用种子 0。"))
        for row in data["pilots"]:
            text.append(f"- {row['pulses']} 次脉动，{row['gradient_steps']} 步，最佳验证准确率 {row['validation']:.2%}。")
    actual = next((r for t in (*TASKS, "Parity") for r in rows[t]), None)
    if actual:
        text.extend(("", f"统一全预算配置为 **{actual['pulses']} 次脉动**。"))
    text.append("四联图中，空心菱形表示参数超差或种子不足，实心圆表示参数达标且三个种子齐备。")
    for task in TASKS:
        metrics = FIELDS[task]
        titles = ["模型", "完整参数量", "预算", "种子", *(TEST_LABELS.get(k, k) for k in metrics), "端到端秒数"]
        text.extend(("", f"## {task} · {LABELS[task]}", "",
                     "| " + " | ".join(titles) + " |", "| " + " | ".join("---" for _ in titles) + " |"))
        for name in NAMES:
            row = comparison[task].get(name)
            if not row:
                text.append("| " + " | ".join([name] + ["缺测"] * (len(titles) - 1)) + " |")
                continue
            scale, suffix = (1, "") if task == LUNAR else (100, "%")
            path = row["source"]["path"]
            link = path if path == "neurofield_v1_summary.json" else "../../" + path.replace(" ", "%20")
            cells = [f"[{name}]({link})", f"{row['parameters']:,}", "达标" if row["within_budget"] else "超差旁证",
                     "、".join(map(str, row["seeds"])),
                     *(format_stats(row["metrics"][k], scale, suffix) for k in metrics), format_stats(row["seconds"])]
            text.append("| " + " | ".join(cells) + " |")
    text.extend(("", "均值和样本标准差以训练种子为单位。月面着陆先计算每种子的 32 回合平均回报。"
                 "历史结果沿用其存档设备、配方和计时区间。视觉各基线保留自身优化或预热设置。"
                 "新模型的监督计时含本种子训练和正式评分，机制审计独立于该计时。"
                 "串行执行可复用前序任务编译产物，A4 的计时复用了奇偶校验时编译的单拍算子。PPO 端到端秒数含评估及审计。"
                 "月面着陆补测基线的用时取官方训练循环记录。缺测和超出本次 ±5% 的条目仅按其状态显示。"))
    speed = comparison[VISION].get(FAMILY, {}).get("seconds")
    if speed:
        ratios = "、".join(f"相对 {name} {comparison[VISION][name]['seconds']['mean'] / speed['mean']:.2f} 倍"
                         for name in (V85, "Transformer", "GRU"))
        text.append(f"视觉观测时间比（基线秒数／NeuroField 秒数）为 {ratios}。")
    audit_tables(text, rows)
    text.extend(("", "## 复现实验", "",
                 "从本目录在 ARM64 WSL2 运行 `bash local.sh pipeline --pulses 1`。"
                 "流水线校验本机 N1X 和源码签名，读取中途训练进度，并按种子更新证据。"
                 "完成种子的临时权重会清理。"
                 "命令 `bash local.sh baselines` 补测超差及缺测的参数对照，"
                 "`bash local.sh report` 以警告即错误的模式重建中文交付件。"))
    text.append("\n逐种子测量、分布直方图和来源摘要见 [实验结果 JSON](neurofield_v1_summary.json)。"
                "图中空位表示当前缺测。[高清四联图](neurofield_v1_results.png)")
    tmp = HERE / "README.tmp"
    tmp.write_text("\n".join(text) + "\n", encoding="utf-8")
    tmp.replace(HERE / "README.md")


def draw(data):
    fonts = Path("/mnt/c/Windows/Fonts")
    for file in ("msyh.ttc", "msyhbd.ttc"):
        font_manager.fontManager.addfont(str(fonts / file))
    regular = font_manager.FontProperties(fname=str(fonts / "msyh.ttc"))
    bold = font_manager.FontProperties(fname=str(fonts / "msyhbd.ttc"))
    plt.rcParams.update({"font.family": regular.get_name(), "axes.unicode_minus": False, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold"})
    fig = plt.figure(figsize=(19, 13), layout="constrained")
    fig.suptitle("NeuroField v1  ·  四项全预算基准与机制审计", fontproperties=bold, fontsize=24)
    groups = fig.subfigures(2, 2)
    comparisons, speed, mechanisms, workspace = groups.flat
    for group, title in zip(groups.flat, ("正交试金石", "图块视觉的训练用时与精度", "时间衰减与查询寻址",
                                         "自然休眠与工作空间共振"), strict=True):
        group.suptitle(title, fontproperties=bold, fontsize=15)
    for ax, task in zip(comparisons.subplots(2, 2).flat, TASKS, strict=True):
        for i, (name, color) in enumerate(zip(NAMES, COLORS, strict=True)):
            row = data["comparison"][task].get(name)
            if row:
                metric = row["metrics"][PRIMARY[task]]
                scale = 1 if task == LUNAR else 100
                sd = metric["sample_sd"] or 0
                ax.errorbar(metric["mean"] * scale, i, xerr=sd * scale, color=color, capsize=2.5,
                            marker="o" if row["within_budget"] and row["complete"] else "D",
                            markerfacecolor=color if row["within_budget"] and row["complete"] else "white")
        ax.set_yticks(range(len(NAMES)), SHORT)
        ax.invert_yaxis()
        ax.set_title(f"{LABELS[task]} · {TEST_LABELS.get(PRIMARY[task], PRIMARY[task])}")
        ax.set_xlabel("平均回报" if task == LUNAR else "准确率（%）")
        ax.grid(axis="x", color="#e3e6ea")
    ax = speed.subplots()
    handles = []
    for name, short, color in zip(NAMES, SHORT, COLORS, strict=True):
        row = data["comparison"][VISION].get(name)
        if row:
            a, b = row["seconds"], row["metrics"]["top1"]
            ax.errorbar(a["mean"], 100 * b["mean"], xerr=a["sample_sd"] or 0., yerr=100 * (b["sample_sd"] or 0.),
                        fmt="o", capsize=3, color=color)
            handles.append(Line2D([], [], marker="o", linestyle="", color=color, label=short))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.15), ncol=4, frameon=False)
    ax.set(xlabel="端到端耗时（秒，对数轴）", ylabel="首选准确率（%）", xscale="log")
    ax.grid(alpha=.22)
    axes = mechanisms.subplots(2, 1)
    available = []
    for i, task in enumerate(TASKS):
        audits = [row["audit"][AUDIT_CASE[task]] for row in data["experiments"][task]
                  if AUDIT_CASE[task] in row.get("audit", {})]
        if not audits:
            continue
        available.append((task, audits))
        for ax, key in zip(axes, ("alpha_hist", "bias_hist"), strict=True):
            values = np.array([r[key] for r in audits]).sum(axis=(1, 2, 3))
            ax.stairs((values / values.sum(axis=1, keepdims=True)).mean(axis=0) * 100,
                      audits[0]["bin_edges"], color=COLORS[i], label=LABELS[task],
                      linestyle=("-", "--", ":", "-.")[i], linewidth=1.5)
    for ax, xlabel in zip(axes, ("时间衰减门 α", "查询偏置占比"), strict=True):
        ax.set(xlabel=xlabel, ylabel="观测占比（%）", xlim=(0, 1))
        if available:
            ax.legend()
        else:
            ax.text(.5, .5, "等待机制审计", ha="center", va="center", transform=ax.transAxes)
    sparse, resonance = workspace.subplots(1, 2, gridspec_kw={"width_ratios": [1, 2]})
    if available:
        slept = np.stack([np.mean([r["asleep"] for r in audits], axis=(0, 1))
                          for _, audits in available])
        read_rho = np.concatenate([np.mean([r["read"] for r in audits], axis=(0, 1))
                                   for _, audits in available], axis=0)
        image = sparse.imshow(slept * 100, aspect="auto", vmin=0, vmax=100, cmap="magma_r")
        for row, column in np.ndindex(slept.shape):
            value = slept[row, column]
            sparse.text(column, row, f"{100 * value:.1f}", ha="center", va="center",
                        color="#152435" if value < .45 else "white", fontsize=9)
        sparse.set_yticks(range(len(available)), [LABELS[t] for t, _ in available])
        sparse.set_xticks(range(4), [f"柱 {i + 1}" for i in range(4)], rotation=45)
        workspace.colorbar(image, ax=sparse, location="bottom", label="零共振（%）", shrink=.85)
        image = resonance.imshow(read_rho, aspect="auto", vmin=0, cmap="viridis")
        resonance.set_yticks(range(len(read_rho)), [f"{LABELS[t]} · {i + 1}" for t, _ in available for i in range(4)])
        resonance.set_xticks(range(4), [f"槽 {i + 1}" for i in range(4)])
        workspace.colorbar(image, ax=resonance, location="bottom", label="平均读共振", shrink=.85)
    else:
        for ax, title in ((sparse, "等待休眠率实测"), (resonance, "等待共振实测")):
            ax.set_axis_off()
            ax.text(.5, .5, title, ha="center", va="center", transform=ax.transAxes)
    target = HERE / "neurofield_v1_results.tmp"
    fig.savefig(target, format="png", dpi=230, facecolor="white")
    plt.close(fig)
    target.replace(HERE / "neurofield_v1_results.png")


def publish():
    result = collect()
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    if len(payload.encode("utf-8")) >= 2_000_000:
        raise ValueError("汇总超过 2 MB")
    temporary = HERE / "neurofield_v1_summary.tmp"
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(HERE / "neurofield_v1_summary.json")
    markdown(result)
    draw(result)


if __name__ == "__main__":
    publish()
