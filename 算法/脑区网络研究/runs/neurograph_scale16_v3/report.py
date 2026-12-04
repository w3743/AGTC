"""从原始结构化记录生成中文审计报告、结果数据与高清四联图。"""
import argparse
import json
from pathlib import Path
from statistics import fmean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

ARMS = ("四柱稠密", "十六柱整区择一", "十六柱稠密")
MODES = ("Ａ４", "联想回忆", "图像", "时序")
METRICS = (("A4-L32", "Ａ４ 32 拍", True), ("A4-L128", "Ａ４ 128 拍", True),
           ("MQAR-L128", "联想回忆 128 拍", True), ("MQAR-L256", "联想回忆 256 拍", True),
           ("CIFAR", "图像准确率", True), ("ETT-clean", "时序干净均方误差", False),
           ("ETT-stress", "时序压力均方误差", False))
PRIMARY = (1, 3, 4, 5)
COLORS = ("#536d86", "#087d6d", "#b36137")
AREAS = ("#2e6593", "#d38039", "#408b6d", "#865f9f")
HERE = Path(__file__).resolve().parent
MIB = 2 ** 20


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_write(path, obj):
    content = (json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    if len(content) >= 2_000_000:
        raise ValueError("汇总数据达到 2 MB")
    path.write_bytes(content)


def mean_sd(values):
    return dict(n=len(values), mean=fmean(values) if values else None,
                sd=stdev(values) if len(values) >= 2 else None)


def stats_for(trials):
    return [{key: mean_sd([r["metrics"][key]["value"] for r in trials if r["arm"] == arm])
             for key, _, _ in METRICS} for arm in range(3)]


def stream_stats(trial):
    segments = trial["boundary_free_stream"]["segments"]
    result = []
    for j, entry in enumerate(segments):
        switched = entry["switch_latencies"]
        delays = switched if j else [x for x in entry["latencies"] if x is not None]
        attempts = entry["samples"] - entry["already_active"] if j else entry["samples"]
        result.append(dict(segment=entry["modality"], attempts=attempts,
                           successes=len(delays), delay_mean=fmean(delays) if delays else None,
                           confirmation_delay_mean=fmean(delays) + 7 if delays else None,
                           lock_purity=(entry["lock_hits"] / entry["lock_ticks"] if entry["lock_ticks"] else None),
                           all_purity=entry["correct_ticks"] / entry["total_ticks"],
                           arrivals=entry["arrivals"], already_active=entry["already_active"]))
    return result


def assemble(root):
    trials = [json_read(p) for p in sorted(root.glob("arm*-seed*/result.json"))]
    pairs = {(x["arm"], x["seed"]) for x in trials}
    valid = {(arm, seed) for arm in range(3) for seed in range(3)}
    if pairs - valid or len(pairs) != len(trials):
        raise ValueError("存在重复或非法实验单元")
    for trial in trials:
        protocol = trial["protocol"]
        if protocol["steps"] != 3000 or trial["history"][-1]["step"] != 3000:
            raise ValueError("正式成绩只接收已完成的 3,000 步单元")
        if set(trial["metrics"]) != {key for key, _, _ in METRICS}:
            raise ValueError("正式测试指标不完整")
        if any(protocol[k] != trials[0]["protocol"][k]
               for k in ("steps", "batches", "lengths", "datasets", "sources", "canonical_column_sha256", "torch", "cuda")):
            raise ValueError("训练环境、数据或源码协议不一致")
        if trial["arm"] == 1:
            trial["stream_statistics"] = stream_stats(trial)
            route = trial["routing"]
            route["exact_exclusive"] = sum(
                route["area_given_modality"][mode][area] == 1.
                and route["modality_given_area"][mode][area] == 1.
                for mode, area in enumerate(route["matching"]))
    stats = stats_for(trials)
    comparisons = {}
    for arm in (0, 2):
        differences = {}
        for key, _, higher in METRICS:
            first = {r["seed"]: r["metrics"][key]["value"] for r in trials if r["arm"] == 1}
            second = {r["seed"]: r["metrics"][key]["value"] for r in trials if r["arm"] == arm}
            shared = sorted(first.keys() & second.keys())
            differences[key] = dict(per_seed={str(s): (first[s] - second[s]) * (1 if higher else -1)
                                              for s in shared}, n=len(shared))
        comparisons[str(arm)] = differences
    scores = []
    if pairs == valid:
        for arm in range(3):
            ratios = []
            for idx in PRIMARY:
                key, _, larger = METRICS[idx]
                base, own = stats[0][key]["mean"], stats[arm][key]["mean"]
                denominator = base if larger else own
                numerator = own if larger else base
                ratios.append(numerator / denominator if denominator else None)
            scores.append(None if None in ratios else float(np.prod(ratios) ** .25))
    checks = root / "verification.json"
    progress = root / "progress.json"
    recovery = root / "recovery.json"
    return dict(complete=pairs == valid, trials=trials, missing=[list(x) for x in sorted(valid - pairs)],
                verification=json_read(checks) if checks.exists() else None, metrics=stats,
                latest_training_window=json_read(progress) if progress.exists() and pairs != valid else None,
                checkpoint_recovery=json_read(recovery) if recovery.exists() else None,
                comparisons=comparisons, four_task_relative_geometric_mean=scores)


def format_value(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def score_format(cell, percent):
    if not cell["n"]:
        return "—"
    if percent:
        val = f"{100 * cell['mean']:.2f}%"
        sd = "" if cell["sd"] is None else f" ± {100 * cell['sd']:.2f}"
    else:
        val = f"{cell['mean']:.4f}"
        sd = "" if cell["sd"] is None else f" ± {cell['sd']:.4f}"
    return val + sd + f"（{cell['n']}）"


def report(s, out):
    rows = ["# 十六柱整区择一第三版实验", ""]
    trials = s["trials"]
    if s["complete"]:
        primary = {METRICS[i][0] for i in PRIMARY}
        wins = []
        for arm in (0, 2):
            decisions = s["comparisons"][str(arm)]
            count = sum(fmean(entry["per_seed"].values()) > 0 for key, entry in decisions.items()
                        if key in primary)
            wins.append(count)
        exclusive = "、".join(str(r["routing"]["exclusive"]) for r in trials if r["arm"] == 1)
        exact = "、".join(str(r["routing"]["exact_exclusive"]) for r in trials if r["arm"] == 1)
        rows.extend([f"三臂三种子均完成 3,000 步。按四项主指标的三种子均值，整区择一胜过四柱稠密 **{wins[0]}/4** 项，胜过十六柱稠密 **{wins[1]}/4** 项。三个种子达到双向纯度阈值的一对一独占脑区数依次为 **{exclusive}**，每个种子满额为 4。严格双向 100% 的独占区数依次为 **{exact}**。",
                     "", f"九个单元训练累计 **{sum(r['training_seconds'] for r in trials) / 60:.1f} 分钟**，评估累计 **{sum(r['evaluation_seconds'] for r in trials) / 60:.1f} 分钟**。"
                     "整区择一与四柱稠密每个样本均执行 4 根柱，所占十六柱骨干参数与柱更新份额为 25%。路由器、数据搬运和补齐投影块仍有开销。"])
    else:
        pending = "、".join(f"{ARMS[a]}种子 {sd}" for a, sd in s["missing"])
        rows.extend([f"已完成 **{len(trials)}/9** 个 3,000 步训练及全量评估单元，待完成 **{len(s['missing'])}** 个。"
                     f"当前待交付单元为{pending}。全模态反超与三种子独占结论待完整结果。"])
        latest = s["latest_training_window"]
        if latest:
            rows.extend(["", f"同步时的最新窗口为{ARMS[latest['arm']]}种子 {latest['seed']}，"
                         f"第 {latest['step']:,}/3,000 步，近 50 步平均耗时 {latest['seconds_per_step']:.3f} 秒。"])
    rows.extend(["", "**本次为远端 RTX 5070 Ti 离线模型架构验证，RK3588 实板验收待完成。**", "",
                 "## 主结果", "",
                 "主指标为Ａ４ 128 拍末位、联想回忆 256 拍查询、图像准确率与干净时序均方误差。"
                 "表内为均值 ± 样本标准差，准确率的离散度单位为百分点，括号为有效种子数。时序误差越低越好。", "",
                 "| 测试 | 四柱稠密 | 十六柱整区择一 | 十六柱稠密 |",
                 "|---|---:|---:|---:|"])
    for key, label, percent in METRICS:
        vals = [score_format(arm[key], percent) for arm in s["metrics"]]
        rows.append("| " + " | ".join((label, *vals)) + " |")
    rows.extend(["", "| 主指标 | 对四柱胜出种子 | 对十六柱胜出种子 | 整区择一相对四柱改善 | 整区择一相对十六柱改善 |",
                 "|---|---:|---:|---:|---:|"])
    for idx in PRIMARY:
        key, label, percent = METRICS[idx]
        d = [s["comparisons"][str(arm)][key]["per_seed"] for arm in (0, 2)]
        win = [f"{sum(value > 0 for value in x.values())}/{len(x)}" if x else "—" for x in d]
        delta = [(f"{100 * fmean(x.values()):+.2f} 个百分点" if percent else
                  f"{fmean(x.values()):+.4f}") if x else "—" for x in d]
        rows.append("| " + " | ".join((label, *win, *delta)) + " |")
    rows.extend(["", "## 自发分工与反馈", "",
                 "四种模态等权构建联合分布。归一化互信息取两倍互信息除以两边际熵之和。"
                 "按最大总正确分配率求一对一匹配，匹配的模态进入对应区及对应区来自该模态的比例均至少为 95% 时，计为一处近独占。双向均达到 100% 才计为严格独占。"
                 "训练演化来自固定的均衡审计集，终态表来自全量指定测试集。", "",
                 "| 种子 | 归一化互信息 | 给定模态后的区熵（比特） | 给定区后的模态熵（比特） | 严格独占 | 近独占 | 死区 | 区 0 至 3 的反馈绝对值 |",
                 "|---:|---:|---:|---:|---:|---:|---:|---|"])
    sparse = [r for r in trials if r["arm"] == 1]
    for r in sparse:
        v = r["routing"]
        feedback = "、".join(f"{abs(x):.4f}" for x in r["feedback"])
        rows.append(f"| {r['seed']} | {v['nmi']:.4f} | {v['h_area_given_modality_bits']:.4f} | "
                    f"{v['h_modality_given_area_bits']:.4f} | {v['exact_exclusive']}/4 | {v['exclusive']}/4 | {v['dormant']} | {feedback} |")
    if sparse:
        rows.append("")
        for r in sparse:
            trail = r["routing_evolution"]
            peak = max(trail, key=lambda p: p["nmi"])
            min_load = min(min(window["area_load"]) for window in r["history"])
            rows.append(f"- 种子 {r['seed']} 的固定审计集归一化互信息从 {trail[0]['nmi']:.3f} "
                        f"变化至 {trail[-1]['nmi']:.3f}，最高为第 {peak['step']:,} 步的 {peak['nmi']:.3f}。四区的 50 步平均负载最低值为 {min_load:.2%}。")
            for area, area_counts in enumerate(zip(*r["routing"]["raw_counts"], strict=True)):
                if any(area_counts):
                    continue
                trailing_zero = 0
                for window in reversed(r["history"]):
                    if window["area_load"][area] != 0.:
                        break
                    trailing_zero += 50
                rows.append(f"- 种子 {r['seed']} 的区 {area} 在全量测试中零选中，末尾 {trailing_zero} 步"
                            f"按 50 步分窗的训练负载均为零。终态偏置 {r['area_bias'][area]:.3f}，"
                            f"反馈绝对值 {abs(r['feedback'][area]):.3f}。")
    rows.extend(["", "## 无边界因果流", "",
                 "每种子 64 条序列，依次拼接Ａ４、图像、时序和联想回忆。丘脑只接收共同空间内的编码，"
                 "八拍滑窗及平滑分数跨边界连续保留。时序前端用最多 96 拍的因果窗归一化，从首个时序观测冷启动。"
                 "目标脑区取自序列测试集的一对一匹配。八拍连续正确才算锁区，表中延迟记作首个正确拍相对边界的偏移，确认多需七拍。"
                 "切区分母限边界前还在其他区的序列。锁区纯度按成功序列锁区起始拍至该段末尾的全部拍计算。首段为冷启动到达。", "",
                 "| 种子 | 输入段 | 到达或切区成功率 | 平均定位延迟（拍） | 锁区纯度 | 整段纯度 |",
                 "|---:|---|---:|---:|---:|---:|"])
    names = dict(zip(("A4", "MQAR", "CIFAR", "ETT"), MODES, strict=True))
    for r in sparse:
        for entry in r["stream_statistics"]:
            n = entry["attempts"]
            rate = f"{entry['successes']}/{n}（{entry['successes'] / n:.1%}）" if n else "—"
            purity = "—" if entry["lock_purity"] is None else f"{entry['lock_purity']:.2%}"
            rows.append(f"| {r['seed']} | {names[entry['segment']]} | {rate} | "
                        f"{format_value(entry['delay_mean'], 2)} | {purity} | {entry['all_purity']:.2%} |")
    if sparse:
        n_causal = sum(r["boundary_free_stream"]["causal_prefix_checks"] for r in sparse)
        rows.extend(["", f"对每个择一种子改写和截断测试流的后缀，在六处位置比较共享前缀的路由。"
                     f"合计 {n_causal} 组前缀校验全部通过。"])
    rows.extend(["", "## 耗时及显存", "",
                 "训练计时含图捕获、训练中路由审计和周期保存。显存列统计训练期间 PyTorch 峰值。"
                 "GPU 结束采样及评估显存峰值在结构化结果中。", "",
                 "| 实验臂 | 种子 | 训练（分） | 评估（分） | 分配峰值（兆二进制字节） | 保留峰值（兆二进制字节） |",
                 "|---|---:|---:|---:|---:|---:|"])
    for r in trials:
        rows.append(f"| {ARMS[r['arm']]} | {r['seed']} | {r['training_seconds'] / 60:.2f} | "
                    f"{r['evaluation_seconds'] / 60:.2f} | {r['training_allocated_peak_bytes'] / MIB:.0f} | "
                    f"{r['training_reserved_peak_bytes'] / MIB:.0f} |")
    recovery = s["checkpoint_recovery"]
    if recovery:
        rows.extend(["", f"{ARMS[recovery['arm']]}种子 {recovery['seed']} 在第 "
                     f"{recovery['observed_step']:,} 步写断点时中断，测量目录迁至远端 {recovery['measurement_device']} 盘。"
                     f"从第 {recovery['resume_step']:,} 步的完整断点恢复。计时按保留断点的训练段累积，"
                     "停机时间和旧进程在最后完整断点之后作废的训练耗时未计入表值。"])
    rows.extend(["", "## 协议、校验与复现", "",
                 "- 每区四柱完整串联。第 3 柱前一拍输出经均方根归一化及有界反馈加入第 1 柱。训练对反馈绝对值施加 0.001 权重。十六柱稠密平均融合四个分别归一化的区输出。",
                 "- 各模态有独立编码器。路由只接收八拍编码的逐维均值、总体标准差和相邻拍绝对差。序列模式提交整段分区需要先缓冲八拍，前七拍可在分区后回放。连续流使用逐拍更新的因果窗。连续流验证路由轨迹，跨模态连续任务预测成绩尚未测量。",
                 "- 探索噪声标准差从 0.10 退火，前 20% 后归零。真实亲和度温度取 1，熵权重为 0.01，四任务等权平均。动态偏置学习率从 0.010 降至 0.002。偏置只改变硬选择，负载修正没有反向梯度。负载统计汇总四模态，熵项约束单样本置信度，因此负载接近四等分时，仍可能有多种模态混占同一区。",
                 "- 三臂各 3 个种子。同种子四模态批量为 64、32、96、48。每步累积四模态梯度，时序损失权重为 2，统一裁剪梯度范数至 1 并更新一次。AdamW 峰值学习率为 0.0015，预热 5%，随后余弦降至零，权重衰减 0.01。",
                 "- Ａ４训练对全位置监督，补充全位置准确率保存在汇总数据中。联想回忆包含 16 对键值，查询槽沿用幂律抽样，填充使用零。图像按完整 50,000 图循环洗牌，测试覆盖全部 10,000 图，训练用反射裁剪和翻转。时序按每窗、每通道做可逆实例归一化，经七维输出头和时间轴 96 到 96 的线性层预测，再反变换回输入窗尺度。数据按前 12 月训练、中 4 月验证、后 4 月测试，验证与测试的预测目标均落在各自的时间范围内，首个预测窗允许使用前一集合末尾已观测的 96 拍。均方误差在训练段缩放后的尺度报告。压力试验独立按 10% 概率关闭整窗通道并加入标准差 0.25 的高斯噪声。",
                 "- 运行使用 Python 3.11、PyTorch 2.8.0+cu128、BF16 投影、FP32 循环状态及 CUDA 图。择一区对样本排序后以 Triton 变长分组执行，空区不执行微柱矩阵乘，张量核块边缘存在填充。实际训练时间包含系统与路由开销。综合分为四项主指标在有利方向的均值比值的几何均值，以四柱为 1。三个种子的比较仅作描述，三臂比较估计整体架构效果，统计前哨、均衡偏置和归一化各自的贡献仍待消融验证。",
                 "- 训练入口为 `python -X utf8 run.py --data <数据目录> --output <测量目录>`，通过环境变量 `SCALE16_REFERENCE` 指定包含 `runs/neurograph_v8/model.py` 的脑区研究目录。相同参数可从原子断点继续。正式结果仅接收完成全部 3,000 步及完整评估的单元。",
                 "- 汇总入口为 `python -W error -X utf8 report.py <测量目录> --fonts C:/Windows/Fonts --output <输出目录>`。汇总直接读取各实验单元存档和校验记录。动态偏置参考 DeepSeek-V3 技术报告。[技术报告](https://arxiv.org/abs/2412.19437)",
                 ""])
    if s["verification"]:
        v = s["verification"]
        group_err = "、".join(f"{x:.2g}" for x in v["grouped_bf16_max_abs_error"])
        rows.extend([f"规范微柱独立参考与分组整链的 FP32 最大绝对差为 {v['canonical_fp32_max_abs_error']:.2g}。"
                     f"分组 BF16 投影与逐区参考的前向、输入梯度和权重梯度最大绝对差依次为 {group_err}。", ""])
    rows.extend(["![四模态对照、分工、因果切区与计算份额](scale16_v3_results.png)", ""])
    out.write_text("\n".join(rows), encoding="utf-8")


def figure(s, fonts, destination):
    normal = fonts / "msyh.ttc"
    bold = fonts / "msyhbd.ttc"
    for file in (normal, bold):
        font_manager.fontManager.addfont(str(file))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=normal).get_name(),
                         "axes.unicode_minus": False, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "#fafaf8", "figure.facecolor": "#fafaf8"})
    strong = font_manager.FontProperties(fname=bold, size=14)
    title_font = font_manager.FontProperties(fname=bold, size=23)
    fig = plt.figure(figsize=(16.8, 11.5), layout="constrained")
    state = "三臂三种子 · 全预算" if s["complete"] else f"已完成 {len(s['trials'])}/9 个正式实验单元"
    fig.suptitle(f"十六柱整区择一 · 第三版远端验证\n{state}", fontproperties=title_font)
    grid = fig.add_gridspec(2, 2, hspace=.19, wspace=.12)
    comparison = grid[0, 0].subgridspec(2, 2, hspace=.19, wspace=.20)
    comp_labels = ("Ａ４ 128 拍（%）", "联想回忆 256 拍（%）",
                   "图像准确率（%）", "时序干净均方误差")
    for i, idx in enumerate(PRIMARY):
        ax = fig.add_subplot(comparison[i // 2, i % 2])
        ax.set_title(comp_labels[i], loc="left", fontproperties=strong)
        ax.set_xticks(range(3), ("四柱稠密", "整区择一", "十六柱稠密"), fontsize=9)
        ax.set_xlim(-.40, 2.40)
        ax.grid(axis="y", alpha=.18)
        key, _, percent = METRICS[idx]
        factor = 100. if percent else 1.
        centers, bounds = [], []
        for arm in range(3):
            cell = s["metrics"][arm][key]
            if not cell["n"]:
                continue
            center = cell["mean"] * factor
            spread = (cell["sd"] or 0.) * factor
            centers.append(center)
            bounds.extend((center - spread, center + spread))
            ax.errorbar(arm, center, yerr=spread, fmt="o", color=COLORS[arm], capsize=4, ms=6)
            text = f"{center:.1f}" if percent else f"{center:.3f}"
            ax.annotate(text, (arm, center + spread), xytext=(0, 5), textcoords="offset points",
                        color=COLORS[arm], ha="center", va="bottom", fontsize=9)
        if centers:
            padding = max((max(bounds) - min(bounds)) * .20, 1. if percent else .006)
            ax.set_ylim(min(bounds) - padding, max(bounds) + 2 * padding)
        else:
            ax.set_yticks([])
            ax.text(.5, .5, "等待正式成绩", transform=ax.transAxes, ha="center")

    bgrid = grid[0, 1].subgridspec(1, 2, wspace=.24, width_ratios=(1, 1.08))
    heat, evolution = (fig.add_subplot(bgrid[0, i]) for i in range(2))
    sparse = [r for r in s["trials"] if r["arm"] == 1]
    heat.set_title("脑区分工 · 终态分配", loc="left", fontproperties=strong)
    heat.set_xticks(range(4), ["区 0", "区 1", "区 2", "区 3"])
    heat.set_yticks(range(4), MODES)
    if sparse:
        v = sparse[0]
        mat = np.array(v["routing"]["area_given_modality"])
        heat.imshow(mat, cmap="YlGnBu", vmin=0., vmax=1., aspect="auto")
        for (i, j), vv in np.ndenumerate(mat):
            heat.text(j, i, f"{vv:.0%}", ha="center", va="center",
                      color="white" if vv >= .63 else "#172b37", fontsize=10)
        heat.set_xlabel(f"种子 {v['seed']} · 保留物理区号")
    else:
        heat.set_xlim(-.5, 3.5)
        heat.set_ylim(3.5, -.5)
        heat.text(.5, .5, "等待分工结果", transform=heat.transAxes, ha="center")
    evolution.set_title("归一化互信息演化", loc="left", fontproperties=strong)
    for i, r in enumerate(sparse):
        trail = r["routing_evolution"]
        evolution.plot([p["step"] for p in trail], [p["nmi"] for p in trail],
                       color=COLORS[i], marker="o", ms=3, label=f"种子 {r['seed']}")
    evolution.set(xlabel="联合优化步", xlim=(0, 3000), ylim=(0, 1.03))
    evolution.set_xticks((0, 1000, 2000, 3000))
    evolution.grid(alpha=.18)
    if sparse:
        evolution.legend(loc="upper left", frameon=False, fontsize=9)

    c = fig.add_subplot(grid[1, 0])
    c.set_title("连续流 · 因果切区轨迹", loc="left", fontproperties=strong)
    if sparse:
        segs = sparse[0]["boundary_free_stream"]["segments"]
        trace = [r["boundary_free_stream"]["timeline"] for r in sparse]
        c.imshow(trace, cmap=ListedColormap(AREAS), norm=BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], 4),
                 aspect="auto", interpolation="none", extent=(0, len(trace[0]), len(trace) - .5, -.5))
        c.set_yticks(range(len(sparse)), [f"种子 {r['seed']}" for r in sparse])
        order = (0, 2, 3, 1)
        for seg in segs[1:]:
            c.axvline(seg["begin"], color="#192728", linewidth=1., ls="--")
        c.set_xticks([v["begin"] + v["length"] / 2 for v in segs], [MODES[i] for i in order])
        for n, color in enumerate(AREAS):
            c.plot([], [], "s", color=color, label=f"区 {n}")
        c.legend(loc="lower center", bbox_to_anchor=(.5, -0.27), frameon=False, ncols=4)
        c.set_xlabel("每个种子显示相同的第一条测试流")
    else:
        c.set_xticks([])
        c.set_yticks([])
        c.text(.5, .5, "等待正式连续流回放", transform=c.transAxes, ha="center")

    dgrid = grid[1, 1].subgridspec(1, 2, wspace=.20)
    feedback, pareto = (fig.add_subplot(dgrid[0, i]) for i in range(2))
    feedback.set_title("整区择一 · 反馈绝对值", loc="left", fontproperties=strong)
    feedback.axhline(.15, color="#828a85", lw=1, ls="--")
    for i, r in enumerate(sparse):
        feedback.plot(range(4), np.abs(r["feedback"]), "o-", color=COLORS[i], label=f"种子 {r['seed']}")
    feedback.set_xticks(range(4), ["区 0", "区 1", "区 2", "区 3"])
    feedback.set_ylabel("训练反馈系数的绝对值")
    feedback.set_ylim(bottom=0.)
    feedback.grid(axis="y", alpha=.18)
    if sparse:
        feedback.legend(loc="best", frameon=False, fontsize=9)

    pareto.set_title("活跃骨干 · 综合分", loc="left", fontproperties=strong)
    pareto.set(xlabel="活跃骨干参数（万）", ylabel="四项相对得分的几何均值", xlim=(11, 70))
    pareto.grid(alpha=.18)
    pareto.axhline(1., color="#828a85", lw=1, ls="--")
    scores = s["four_task_relative_geometric_mean"]
    if scores and None not in scores:
        costs = [16.0928, 16.0928, 64.3712]
        frontier = [(x, y) for x, y in zip(costs, scores, strict=True)
                    if not any((xx <= x and yy >= y) and (xx < x or yy > y)
                               for xx, yy in zip(costs, scores, strict=True))]
        for i, (x, y) in enumerate(zip(costs, scores, strict=True)):
            pareto.scatter(x, y, color=COLORS[i], label=ARMS[i], zorder=3)
        pareto.plot(*zip(*sorted(set(frontier)), strict=True), color="#566362", alpha=.55)
        pareto.legend(loc="best", frameon=False, fontsize=9)
    else:
        pareto.text(.5, .5, "完整配对后计算", transform=pareto.transAxes, ha="center")
    fig.savefig(destination, dpi=230)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = assemble(args.measurements)
    json_write(args.output / "scale16_v3_summary.json", summary)
    report(summary, args.output / "README.md")
    figure(summary, args.fonts, args.output / "scale16_v3_results.png")


if __name__ == "__main__":
    main()

