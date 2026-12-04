"""从原始结构化记录生成中文审计报告、结果数据与高清四联图。"""
import argparse
import json
import hashlib
import math
from pathlib import Path
from statistics import fmean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ARMS = ("NF-Dense-4", "NeuroField-Scale16", "NF-Dense-16")
MODES = ("Ａ４", "联想回忆", "图像", "时序")
METRICS = (("A4-L32", "Ａ４ 32 拍", True), ("A4-L128", "Ａ４ 128 拍", True),
           ("MQAR-L128", "联想回忆 128 拍", True), ("MQAR-L256", "联想回忆 256 拍", True),
           ("CIFAR", "图像准确率", True), ("ETT-clean", "时序干净均方误差", False),
           ("ETT-stress", "时序压力均方误差", False))
PRIMARY = (1, 3, 4, 5)
COLORS = ("#536d86", "#087d6d", "#b36137")
AREAS = ("#2e6593", "#d38039", "#408b6d", "#865f9f")
HERE = Path(__file__).resolve().parent
V4_SUMMARY = HERE.parent / "neurograph_scale16_v4" / "scale16_v4_summary.json"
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


def pooled_stream_stats(trials):
    sparse = [r["boundary_free_stream"]["segments"] for r in trials if r["arm"] == 1]
    result = []
    for index, segment in enumerate(zip(*sparse, strict=True)):
        delays = [tick for row in segment for tick in
                  (row["switch_latencies"] if index else row["latencies"]) if tick is not None]
        attempts = sum(row["samples"] - (row["already_active"] or 0) for row in segment)
        lock_ticks = sum(row["lock_ticks"] for row in segment)
        result.append(dict(segment=segment[0]["modality"], successes=len(delays), attempts=attempts,
                           delay_mean=fmean(delays) if delays else None,
                           lock_purity=(sum(row["lock_hits"] for row in segment) / lock_ticks
                                        if lock_ticks else None)))
    return result


def routing_curve_stats(trail):
    late = [p["nmi"] for p in trail if p["step"] >= 1000]
    peak = max(trail, key=lambda p: p["nmi"])
    return dict(peak=peak["nmi"], peak_step=peak["step"], at_1000=late[0], terminal=late[-1],
                late_max_drawdown=max(max(late[:i + 1]) - value for i, value in enumerate(late)))




def score_against(stats, reference):
    ratios = []
    for metric_index in PRIMARY:
        key, _, higher = METRICS[metric_index]
        own, base = stats[key]["mean"], reference[key]["mean"]
        ratios.append(own / base if higher else base / own)
    return math.prod(ratios) ** .25


def paired(trials, arm, other_trials, other_arm):
    local = {r["seed"]: r for r in trials if r["arm"] == arm}
    other = {r["seed"]: r for r in other_trials if r["arm"] == other_arm}
    return {key: [((local[s]["metrics"][key]["value"] - other[s]["metrics"][key]["value"])
                   * (1 if higher else -1)) for s in sorted(local.keys() & other.keys())]
            for key, _, higher in METRICS}


def effective_tau(mean_log_alpha):
    return None if mean_log_alpha == 0. else -1. / float(mean_log_alpha)


def alpha_profiles(trial):
    rows = trial["alpha_audit"]
    match = trial["routing"]["matching"]
    result = []
    for mode, area in enumerate(match):
        own = rows[mode]
        alpha = np.asarray(own["alpha"])[area]
        log_alpha = np.asarray(own["log_alpha"])[area]
        result.append(dict(modality=own["modality"], area=area,
                           matched_near_exclusive=(trial["routing"]["area_given_modality"][mode][area] >= .95
                                                   and trial["routing"]["modality_given_area"][mode][area] >= .95),
                           alpha_mean=float(alpha.mean()),
                           alpha_by_head=alpha.mean(0).tolist(),
                           tau_ticks=effective_tau(log_alpha.mean()),
                           tau_by_head_ticks=[effective_tau(value) for value in log_alpha.mean(0)],
                           alpha_by_input=[float(np.asarray(other["alpha"])[area].mean()) for other in rows]))
    return result


def assemble(root, reference_path, allow_partial=False):
    trials = [json_read(p) for p in sorted(root.glob("arm*-seed*/result.json"))]
    if not trials:
        raise ValueError("没有已完成的正式单元")
    expected = {(arm, seed) for arm in range(3) for seed in range(3)}
    pairs = {(r["arm"], r["seed"]) for r in trials}
    complete = pairs == expected
    if pairs - expected or len(pairs) != len(trials) or (not complete and not allow_partial):
        raise ValueError(f"正式单元校验失败，缺少 {sorted(expected - pairs)}")
    keys = {key for key, _, _ in METRICS}
    legacy = json_read(reference_path)
    legacy_trials = legacy["trials"]
    archived_protocol = legacy_trials[0]["protocol"]
    parity_fields = ("datasets", "batches", "lengths", "torch", "cuda", "learning_rate",
                     "scout_learning_rate", "probe_interval", "probe_per_stream", "scout_updates")
    local_protocol = {k: v for k, v in trials[0]["protocol"].items() if k not in ("arm", "seed")}
    for trial in trials:
        protocol = trial["protocol"]
        if ({k: v for k, v in protocol.items() if k not in ("arm", "seed")} != local_protocol
                or protocol["phase"] != "formal" or protocol["steps"] != 3000
                or trial["history"][-1]["step"] != 3000 or set(trial["metrics"]) != keys):
            raise ValueError("训练协议或评估记录不完整")
        if (any(protocol[key] != archived_protocol[key] for key in parity_fields)
                or protocol["sources"]["data.py"] != archived_protocol["sources"]["data.py"]):
            raise ValueError("跨代数据、运行环境或任务协议不一致")
        if trial["arm"] == 1:
            live = trial["boundary_free_stream"]
            if ([p["step"] for p in trial["competition"]] != list(range(16, 3001, 16))
                    or live["causal_prefix_checks"] != 6 or live["ett_frontend_prefix_checks"] != 6
                    or any(trial["area_bias"])):
                raise ValueError("正式路由审计不完整")
            trial["stream_statistics"] = stream_stats(trial)
            trial["routing_curve_statistics"] = routing_curve_stats(trial["routing_evolution"])
            trial["matched_alpha_profiles"] = alpha_profiles(trial)
            probes = trial["competition"][1:]
            task_ms, probe_ms = [median(p[k] for p in probes) for k in ("task_ms", "probe_ms")]
            trial["competition_statistics"] = dict(probes=len(trial["competition"]), task_median_ms=task_ms,
                probe_median_ms=probe_ms, amortized_overhead=probe_ms / (16 * task_ms),
                max_row_error=max(p["stats"][1] for p in trial["competition"]),
                max_column_error=max(p["stats"][2] for p in trial["competition"]))
    stats, previous_stats = stats_for(trials), legacy["metrics"]
    anchored = [score_against(arm, previous_stats[0]) if arm["A4-L128"]["n"] else None for arm in stats]
    within = [score_against(arm, stats[0]) for arm in stats] if complete else []
    reference = dict(commit="45da0fd6", summary_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                     metrics=previous_stats, four_task_relative_geometric_mean=legacy["four_task_relative_geometric_mean"],
                     pooled_stream=legacy["pooled_stream"],
                     trials=[{k: row[k] for k in ("arm", "seed", "training_seconds", "evaluation_seconds",
                            "backbone_total_parameters", "backbone_active_parameters", "routing", "routing_evolution")}
                             for row in legacy_trials])
    comparisons = {f"nf_arm_{arm}": paired(trials, 1, trials, arm) for arm in (0, 2)}
    comparisons["scale16_v4"] = paired(trials, 1, legacy_trials, 1)
    verification = json_read(root / "verification.json")
    smoke = root.parent / "smoke"
    resumed = smoke / "arm1-seed0/result.json"
    if resumed.is_file() and (smoke / "completed.json").is_file():
        sample = json_read(resumed)
        smoke_protocol = sample["protocol"]
        boundaries = [r["step"] for r in sample["history"]]
        if smoke_protocol["sources"] == local_protocol["sources"] and boundaries == [5, 20]:
            verification["checkpoint_smoke"] = dict(replayed_steps=boundaries,
                completed_protocol=json_read(smoke / "completed.json"))
    return dict(complete=complete, missing=[list(x) for x in sorted(expected - pairs)], trials=trials,
                verification=verification, metrics=stats, comparisons=comparisons,
                scale16_v4=reference, four_task_relative_geometric_mean=within,
                four_task_score_vs_v4_dense4=anchored,
                pooled_stream=pooled_stream_stats(trials) if any(r["arm"] == 1 for r in trials) else [])


def format_number(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def metric_text(metric, higher):
    multiplier, digits, unit = (100, 2, "%") if higher else (1, 4, "")
    val, spread = metric["mean"], metric["sd"]
    if val is None:
        return "—"
    spread = "—" if spread is None else f"{spread * multiplier:.{digits}f}"
    return f"{val * multiplier:.{digits}f}{unit} ± {spread}（{metric['n']}）"


def markdown(s):
    trials = s["trials"]
    sparse = [r for r in trials if r["arm"] == 1]
    legacy = s["scale16_v4"]
    lines = ["# NeuroField-Scale16 远端实验", "",
             f"已完成 **{len(trials)}/9** 个 3,000 步单元。"]
    if s["complete"]:
        primary = [METRICS[i][0] for i in PRIMARY]
        for field, label in (("nf_arm_0", ARMS[0]), ("nf_arm_2", ARMS[2]), ("scale16_v4", "Scale-16 v4 整区择一")):
            wins = sum(fmean(s["comparisons"][field][key]) > 0 for key in primary)
            lines.append(f"NeuroField-Scale16 的三种子均值胜过 **{label} {wins}/4 项**主指标。")
        nmis = "、".join(f"{r['routing']['nmi']:.4f}" for r in sparse)
        locks = "、".join(str(r["routing"]["exclusive"]) for r in sparse)
        dead = "、".join(str(r["routing"]["dormant"]) for r in sparse)
        lines.append(f"三个种子的终态归一化互信息为 **{nmis}**，近独占区数为 **{locks}**，死区数为 **{dead}**。")
        scores = s["four_task_relative_geometric_mean"]
        lines.append(f"以 NF-Dense-4 为 1，整区择一综合分 **{scores[1]:.3f}**，NF-Dense-16 综合分 **{scores[2]:.3f}**。")
        mqar = s["metrics"][1]["MQAR-L256"]["mean"]
        v4_mqar = legacy["metrics"][1]["MQAR-L256"]["mean"]
        lines.append(f"整区择一的联想回忆 256 拍查询准确率为 **{mqar:.2%}**，v4 对应成绩为 **{v4_mqar:.2%}**。")
        pending = sum(r["routing"]["nmi"] >= .999 for r in sparse)
        area_speed = fmean(r["training_seconds"] for r in legacy["trials"] if r["arm"] == 1) / fmean(
            r["training_seconds"] for r in sparse)
        lines.append(f"归一化互信息达到 0.999 的种子数为 {pending}/3。相对历史 v4 整区择一，训练用时之比（v4 除以本次）为 **{area_speed:.2f} 倍**。")
    lines += ["", "**本次为远端 RTX 5070 Ti 离线模型架构验证，RK3588 实板验收待完成。**", "",
              "## 同代与跨代成绩", "",
              "各格为三种子均值 ± 样本标准差，括号内为有效种子数。准确率的标准差单位为百分点。时序均方误差越低越好。主指标取 Ａ４ 128 拍、联想回忆 256 拍、CIFAR-10 准确率与干净时序均方误差。", "",
              "| 指标 | NF 四柱 | NF 整区择一 | NF 十六柱 | v4 四柱 | v4 整区择一 | v4 十六柱 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for key, name, higher in METRICS:
        cells = [metric_text(arm[key], higher) for arm in [*s["metrics"], *legacy["metrics"]]]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines += ["", "跨代综合分使用同一个 v4 四柱锚点。对四项主指标的三种子均值求改进比，再取几何平均。准确率比值以锚点作分母，干净时序误差以实验臂作分母。", "",
              "| 实验臂 | 活跃骨干参数 | 总骨干参数 | 按 v4 四柱锚点的综合分 |",
              "|---|---:|---:|---:|"]
    for labels, rows, scores in ((ARMS, trials, s["four_task_score_vs_v4_dense4"]),
            (("v4 四柱", "v4 整区择一", "v4 十六柱"), legacy["trials"], legacy["four_task_relative_geometric_mean"])):
        for arm, (label, score) in enumerate(zip(labels, scores, strict=True)):
            row = next((r for r in rows if r["arm"] == arm), None)
            if row is not None:
                lines.append(f"| {label} | {row['backbone_active_parameters']:,} | "
                             f"{row['backbone_total_parameters']:,} | {format_number(score, 3)} |")
    lines += ["", "| 主指标 | 对 NF 四柱胜出种子数 | 对 NF 十六柱胜出种子数 | 对 v4 整区择一胜出种子数 |",
              "|---|---:|---:|---:|"]
    for index in PRIMARY:
        key, name, _ = METRICS[index]
        cells = []
        for values in s["comparisons"].values():
            ds = values[key]
            cells.append(f"{sum(v > 0 for v in ds)}/{len(ds)}")
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines += ["", "## 脑区分工和快权重时间尺度", "",
              "终态使用全量测试集。四种模态等权计算归一化互信息，按最大总分配率做一对一匹配。双向纯度均至少为 95% 时计为近独占，均为 100% 时计为严格独占。训练曲线使用跨步固定审计集。", "",
              "| 种子 | 本次终态互信息 | v4 终态互信息 | 近独占 | 严格独占 | 死区 | 第 1,000 步 | 第 3,000 步 | 后程最大回落 | 匹配脑区 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in sparse:
        rt, cv = r["routing"], r["routing_curve_statistics"]
        old = next(x["routing"]["nmi"] for x in legacy["trials"] if x["arm"] == 1 and x["seed"] == r["seed"])
        matching = "、".join(str(a) for a in rt["matching"])
        lines.append(f"| {r['seed']} | {rt['nmi']:.4f} | {old:.4f} | {rt['exclusive']}/4 | "
                     f"{rt['strict_exclusive']}/4 | {rt['dormant']} | {cv['at_1000']:.4f} | "
                     f"{cv['terminal']:.4f} | {cv['late_max_drawdown']:.4f} | {matching} |")
    lines += ["", "匹配顺序为 Ａ４、联想回忆、图像、时序。每个输入在四区各执行一次，使用每模态相同的 256 条固定审计样本。匹配表汇总每拍、每柱、每头的衰减门。有效时间常数取负对数平均衰减的倒数，描述乘法衰减包络。带方向的写入可能改变实际记忆保持。", "",
              "| 种子 | 匹配输入 | 脑区 | 近独占 | 平均衰减门 | 四头均值 | 有效时间常数（拍） | 四头时间常数（拍） |",
              "|---:|---|---:|---|---:|---|---:|---|"]
    for r in sparse:
        for label, profile in zip(MODES, r["matched_alpha_profiles"], strict=True):
            heads = "、".join(f"{v:.4f}" for v in profile["alpha_by_head"])
            taus = "、".join(format_number(t, 1) for t in profile["tau_by_head_ticks"])
            exclusive = "是" if profile["matched_near_exclusive"] else "否"
            lines.append(f"| {r['seed']} | {label} | {profile['area']} | {exclusive} | {profile['alpha_mean']:.4f} | "
                         f"{heads} | {format_number(profile['tau_ticks'])} | {taus} |")
    if sparse:
        lines += ["", "同一脑区在四种输入下的平均衰减门。按各自种子的路由角色对齐后，对种子取等权均值。", "",
                  "| 匹配脑区角色 | Ａ４输入 | 联想回忆输入 | 图像输入 | 时序输入 |",
                  "|---|---:|---:|---:|---:|"]
        for mode, label in enumerate(MODES):
            values = [fmean(r["matched_alpha_profiles"][mode]["alpha_by_input"][j] for r in sparse)
                      for j in range(4)]
            lines.append("| " + " | ".join([label, *(f"{v:.4f}" for v in values)]) + " |")
        a4 = [r["matched_alpha_profiles"][0]["alpha_mean"] for r in sparse]
        mqar = [r["matched_alpha_profiles"][1]["alpha_mean"] for r in sparse]
        outside = sum(r["matched_alpha_profiles"][i]["alpha_mean"] < low or
                      r["matched_alpha_profiles"][i]["alpha_mean"] > high
                      for r in sparse for i, low, high in ((0, .4, .6), (1, .97, .99)))
        ordering = sum(min(p["alpha_mean"] for p in row[2:]) > row[0]["alpha_mean"] and
                       max(p["alpha_mean"] for p in row[2:]) < row[1]["alpha_mean"]
                       for row in (r["matched_alpha_profiles"] for r in sparse))
        lines += ["", f"Ａ４和联想回忆对应区的衰减门均值跨种子分别为 **{fmean(a4):.4f}** 和 **{fmean(mqar):.4f}**。"
                  f"在这两项的 {2 * len(sparse)} 次判断中有 **{outside}** 次落在预期区间之外。"
                  f"满足Ａ４最低、联想回忆最高、其余两模态居中的种子数为 **{ordering}/{len(sparse)}**。"]
        examples = []
        for r in sparse:
            own = r["matched_alpha_profiles"][1]
            head = max(range(4), key=own["alpha_by_head"].__getitem__)
            accuracy = r["metrics"]["MQAR-L256"]["value"]
            examples.append(f"种子 {r['seed']} 的 MQAR-256 准确率为 {accuracy:.2%}，"
                            f"联想回忆区最慢头的衰减门均值为 {own['alpha_by_head'][head]:.4f}，"
                            f"对应有效时间常数为 {format_number(own['tau_by_head_ticks'][head], 1)} 拍")
        lines += ["", "。".join(examples) + "。"]
    lines += ["", "## 无边界连续流", "",
              "每种子 64 条序列依次拼接 Ａ４、图像、时序、联想回忆。各段先按既有前端编码到同一空间，时序段使用因果归一化。连续路由仅接收共享空间张量，八拍统计窗跨段持续滑动。八拍连续正确确认锁区，表中延迟为首个正确拍相对段起点的位置，确认拍再加七。到达率使用全部样本，实际切区的分母只计边界前在其他脑区的样本。锁区纯度涵盖从锁区起始拍到段尾的有效拍。", "",
              "| 种子 | 输入段 | 到达 | 冷启动或切区成功率 | 平均定位延迟（拍） | 锁区纯度 |",
              "|---:|---|---:|---:|---:|---:|"]
    modes = dict(zip(("A4", "MQAR", "CIFAR", "ETT"), MODES, strict=True))
    for r in sparse:
        for segment in r["stream_statistics"]:
            rate = segment["successes"] / segment["attempts"] if segment["attempts"] else None
            success = f"{segment['successes']}/{segment['attempts']}" if rate is None else (
                f"{segment['successes']}/{segment['attempts']}（{rate:.1%}）")
            purity = segment["lock_purity"]
            lines.append(f"| {r['seed']} | {modes[segment['segment']]} | {segment['arrivals']}/64 | {success} | "
                         f"{format_number(segment['delay_mean'])} | {'—' if purity is None else f'{purity:.2%}'} |")
    lines += ["", "| 跨种子输入段 | 冷启动或切区成功率 | 平均定位延迟（拍） | 本次锁区纯度 | v4 锁区纯度 |",
              "|---|---:|---:|---:|---:|"]
    for row, old in zip(s["pooled_stream"], legacy["pooled_stream"]):
        purity, old_purity = row["lock_purity"], old["lock_purity"]
        lines.append(f"| {modes[row['segment']]} | {row['successes']}/{row['attempts']} | "
                     f"{format_number(row['delay_mean'])} | {'—' if purity is None else f'{purity:.2%}'} | "
                     f"{'—' if old_purity is None else f'{old_purity:.2%}'} |")
    lines += ["", f"通过 **{sum(r['boundary_free_stream']['causal_prefix_checks'] for r in sparse)}** 组路由前缀与 "
              f"**{sum(r['boundary_free_stream']['ett_frontend_prefix_checks'] for r in sparse)}** 组"
              "时序前端前缀的截断和改写测试。连续流实验覆盖丘脑的路由决策。", "",
              "## 训练开销与复现", "",
              "| 实验臂 | 种子 | 本次训练（分） | v4 训练（分） | 本次评估（分） | 本次分配峰值（MiB） |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in trials:
        old = next(x for x in legacy["trials"] if (x["arm"], x["seed"]) == (r["arm"], r["seed"]))
        lines.append(f"| {ARMS[r['arm']]} | {r['seed']} | {r['training_seconds'] / 60:.2f} | "
                     f"{old['training_seconds'] / 60:.2f} | {r['evaluation_seconds'] / 60:.2f} | "
                     f"{r['training_allocated_peak_bytes'] / MIB:.0f} |")
    total = sum(row["training_seconds"] for row in trials) / 60
    if s["complete"]:
        old_total = sum(row["training_seconds"] for row in legacy["trials"]) / 60
        lines += ["", f"九个单元累计训练 **{total:.1f} 分钟**，历史 v4 为 **{old_total:.1f} 分钟**。"
                  "两代使用同一台远端显卡，跨代时间取各自运行记录，包含图捕获、周期验证与断点保存。"]
    if sparse:
        lines += ["", "| 种子 | 探针次数 | 稳态同训中位耗时（毫秒） | 探针中位耗时（毫秒） | 摊销耗时 | 最大列和偏差 |",
                  "|---:|---:|---:|---:|---:|---:|"]
        for r in sparse:
            comp = r["competition_statistics"]
            lines.append(f"| {r['seed']} | {comp['probes']} | {comp['task_median_ms']:.2f} | "
                         f"{comp['probe_median_ms']:.2f} | {comp['amortized_overhead']:.2%} | "
                         f"{comp['max_column_error']:.2e} |")
        lines += ["", "中位耗时剔除首次探针图捕获，摊销比例按探针与同步更新的中位耗时之比除以 16。"]
    lines += ["", "- 每区含两波微柱，每波两根同时读取四槽工作空间，再同步写回。投影用 BF16，快权重矩阵、卷积历史和工作空间用 FP32。"
              "两根柱的分组投影打包在同一批内。训练的工作空间及快权重逐元素运算使用融合核，四流各自捕获 CUDA Graph。整区择一每条样本执行四柱，十六柱稠密执行十六柱并平均融合区输出。25% 指活跃骨干柱拍比例。",
              "- 每根微柱宽度 48、四个记忆头、非线性中间层 136。查询、思考和写入投影以输入维度平方根的倒数作为正态初始化标准差。"
              "残差投影标准差为 1 除以 2 × 4 × 136 的平方根。四头衰减偏置初始为 −1、0.5、2、3.5，写门偏置为 −1.5。每柱的通道增益初始为 0.5。",
              "- 丘脑沿用 v4 的八拍统计、双优化器、硬路由、线性归零偏置和每 16 步的 64 样本探针。"
              "八轮对数域辛克霍恩和非负边际修正产生每列质量 16 的软目标，每次进行三次 KL 加熵项更新。各流使用对应的编码器、读出头和任务损失，丘脑只接收共享空间统计量，路由审计按模态身份评分。",
              "- 三个实验臂使用同一数据划分、相同种子的取样规则、每步四任务同步更新、2 倍时序损失、1.0 梯度裁剪以及 AdamW。"
              "峰值学习率 0.002，前 5% 预热后余弦退火，权重衰减 0.01，训练沿用 v4 长度，扩展长度用于测试。",
              "- 远端执行 `remote.ps1`，默认运行全部正式单元。每 100 步原子保存模型、优化器和审计进度，续跑校验协议和源码摘要。"
              "PyTorch 2.8.0+cu128、Triton 3.4.0、Windows Python 3.11。训练与评估的原始计数、每 250 步的显卡状态和各探针的设备计时收录在汇总中。",
              "- 汇总入口为 `python -W error -X utf8 report.py --input 路径`。图表使用微软雅黑常规和粗体字库。"]
    check = s["verification"]
    if "checkpoint_smoke" in check:
        lines.extend(["", "独立短跑在第 5 步写入断点。重启后续跑至第 20 步，三臂三种子短跑均完成。"])
    if "fused_train_vs_eager_eval_bf16_max_abs_error" in check:
        delta = check["fused_train_vs_eager_eval_bf16_max_abs_error"]
        lines.append(f"融合训练核和逐元素评估核的同权重 BF16 前向比较，测试张量最大绝对差为 {delta:.6f}。")
    return "\n".join(lines) + "\n"


def figure(s, fonts, destination):
    normal, bold = (fonts / name for name in ("msyh.ttc", "msyhbd.ttc"))
    for font in (normal, bold):
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=normal).get_name(),
                         "axes.unicode_minus": False, "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.major.size": 0, "ytick.major.size": 0})
    strong = font_manager.FontProperties(fname=bold, size=16)
    title = font_manager.FontProperties(fname=bold, size=24)
    fig = plt.figure(figsize=(21, 15), layout="constrained", facecolor="#ffffff")
    groups = fig.add_gridspec(2, 2, height_ratios=(1, .84))
    state = f"{len(s['trials'])}/9 个正式单元 · 远端 RTX 5070 Ti"
    fig.suptitle(f"NeuroField-Scale16 跨脑区架构验证\n{state}", fontproperties=title)
    legacy = s["scale16_v4"]
    sparse = [r for r in s["trials"] if r["arm"] == 1]
    labels = ("NF 四柱", "NF 择一", "NF 十六柱", "四版四柱", "四版择一", "四版十六柱")
    colors = (*COLORS, "#a6b6c5", "#8cc4b8", "#dbb49f")

    grid = groups[0, 0].subgridspec(2, 2)
    for i, index in enumerate(PRIMARY):
        key, label, higher = METRICS[index]
        ax = fig.add_subplot(grid[i // 2, i % 2])
        ax.set_title(label, loc="left", fontproperties=strong, pad=8)
        for j, arm in enumerate([*s["metrics"], *legacy["metrics"]]):
            row = arm[key]
            if row["mean"] is not None:
                scale = 100 if higher else 1
                ax.bar(j, row["mean"] * scale, yerr=(row["sd"] or 0.) * scale,
                       width=.69, capsize=3, color=colors[j], zorder=3)
        ax.set_xticks(range(6), labels, rotation=33, ha="right", fontsize=10)
        ax.set_ylabel("准确率（%）" if higher else "均方误差（越低越好）", fontsize=10)
        if higher:
            observed = [100 * (arm[key]["mean"] + (arm[key]["sd"] or 0.))
                        for arm in [*s["metrics"], *legacy["metrics"]] if arm[key]["mean"] is not None]
            ax.set_ylim(0, max(106, max(observed) + 3))
        ax.grid(axis="y", alpha=.32, zorder=0)

    grid = groups[0, 1].subgridspec(2, 1, height_ratios=(1, .83))
    heat, curve = (fig.add_subplot(grid[i, 0]) for i in range(2))
    heat.set_title("脑区分工", loc="left", fontproperties=strong)
    curve.set_title("训练中的归一化互信息", loc="left", fontproperties=strong)
    if sparse:
        first = sparse[0]
        heat.set_title(f"种子 {first['seed']} · 全量测试", loc="right", fontsize=10)
        matrix = np.asarray(first["routing"]["area_given_modality"]) * 100
        im = heat.imshow(matrix, vmin=0., vmax=100., cmap="Blues", aspect="auto")
        heat.set_xticks(range(4), [f"脑区 {area}" for area in range(4)])
        heat.set_yticks(range(4), MODES)
        for row in range(4):
            for col in range(4):
                value = matrix[row, col]
                heat.text(col, row, f"{value:.2f}", ha="center", va="center",
                          color="white" if value > 60 else "#263546")
        fig.colorbar(im, ax=heat, label="模态样本分配（%）", pad=.024)
        for r in sparse:
            track = r["routing_evolution"]
            curve.plot([p["step"] for p in track], [p["nmi"] for p in track],
                       color=AREAS[r["seed"]], marker=".", label=f"种子 {r['seed']}")
    previous = [r["routing_evolution"] for r in legacy["trials"] if r["arm"] == 1]
    curve.plot([p["step"] for p in previous[0]],
               [fmean(p["nmi"] for p in ps) for ps in zip(*previous, strict=True)],
               color="#4f555b", ls="--", label="四版三种子均值")
    curve.set(xlabel="步数", ylim=(0, 1.045), xlim=(0, 3000))
    curve.legend(frameon=False, fontsize=10, ncols=2, loc="lower right")
    curve.grid(alpha=.25)

    ax = fig.add_subplot(groups[1, 0])
    ax.set_title("连续流因果切区轨迹", loc="left", fontproperties=strong, pad=12)
    if sparse:
        first = sparse[0]
        live = first["boundary_free_stream"]
        lane = live["timeline"]
        plot_labels = dict(zip(("A4", "MQAR", "CIFAR", "ETT"), MODES, strict=True))
        for j, part in enumerate(live["segments"]):
            lo, hi = part["begin"], part["begin"] + part["length"]
            ax.axvspan(lo, hi, color=AREAS[j], alpha=.09)
            ax.text((lo + hi) / 2, 3.68, plot_labels[part["modality"]], ha="center", fontsize=11)
            ax.hlines(part["target"], lo, hi, color="#726666", ls="--", lw=1.7,
                      label="离线参考区" if j == 0 else None)
        ax.step(range(len(lane)), lane, where="post", color="#126d6b", lw=1.6,
                label=f"种子 {first['seed']} · 第 1 条流")
        ax.set(xlim=(0, len(lane)), ylim=(-.72, 4.04), xlabel="输入拍")
        ax.set_yticks(range(4), [f"脑区 {area}" for area in range(4)])
        ax.legend(loc="lower center", frameon=False, fontsize=10, ncols=2)
    else:
        ax.text(.5, .5, "整区择一结果待完成", transform=ax.transAxes, ha="center")

    grid = groups[1, 1].subgridspec(2, 1)
    ax, pareto = (fig.add_subplot(grid[i, 0]) for i in range(2))
    ax.set_title("匹配脑区的衰减与有效时间常数", loc="left", fontproperties=strong)
    for r in sparse:
        alpha = r["matched_alpha_profiles"]
        ax.plot(range(4), [p["alpha_mean"] for p in alpha], color=AREAS[r["seed"]],
                ls=":", marker="o", label=f"种子 {r['seed']}")
    alpha_labels = []
    for i in range(4):
        tau = [r["matched_alpha_profiles"][i]["tau_ticks"] for r in sparse
               if r["matched_alpha_profiles"][i]["tau_ticks"] is not None]
        alpha_labels.append(f"{MODES[i]}\n{fmean(tau):.1f} 拍" if tau else MODES[i])
    ax.set_xticks(range(4), alpha_labels)
    observed_alpha = [p["alpha_mean"] for r in sparse for p in r["matched_alpha_profiles"]]
    lo = min(.25, min(observed_alpha, default=.3) - .04)
    ax.set(xlim=(-.42, 3.42), ylim=(max(0., lo), 1.12), ylabel="平均衰减门")
    ax.grid(axis="y", alpha=.24)
    if sparse:
        ax.legend(frameon=False, fontsize=9, loc="upper center", ncols=3)
    pareto.set_title("活跃骨干与四任务综合分", loc="left", fontproperties=strong)
    scores = [*s["four_task_score_vs_v4_dense4"], *legacy["four_task_relative_geometric_mean"]]
    active = (25, 25, 100, 25, 25, 100)
    points = sorted({(x, y) for x, y in zip(active, scores, strict=True) if y is not None})
    frontier = [(x, y) for x, y in points if not any(xx <= x and yy >= y and (xx, yy) != (x, y)
                                                    for xx, yy in points)]
    if len(frontier) >= 2:
        pareto.step([p[0] for p in frontier], [p[1] for p in frontier], where="post",
                    color="#a7b4b4", lw=1.4, zorder=1)
    markers = ("o", "s", "^", "o", "s", "^")
    for i, (x, y) in enumerate(zip(active, scores, strict=True)):
        if y is not None:
            pareto.scatter(x, y, facecolors=colors[i] if i < 3 else "none",
                           edgecolors=colors[i], s=48 if i < 3 else 90,
                           marker=markers[i], label=labels[i], zorder=3 + i)
    if frontier:
        pareto.scatter([p[0] for p in frontier], [p[1] for p in frontier],
                       facecolors="none", edgecolors="#303636", s=165,
                       linewidths=.9, label="帕累托前沿", zorder=10)
    pareto.set_xticks((25, 50, 75, 100), ("25%", "50%", "75%", "100%"))
    pareto.set(xlim=(17, 108), xlabel="活跃柱拍比例", ylabel="综合分（四版四柱为 1）")
    pareto.grid(axis="y", alpha=.25)
    pareto.legend(loc="center", ncols=2, fontsize=9, frameon=False)
    fig.savefig(destination, dpi=185, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--reference", type=Path, default=V4_SUMMARY)
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = assemble(args.input, args.reference, args.allow_partial)
    json_write(args.output / "neurofield_scale16_summary.json", summary)
    (args.output / "README.md").write_text(markdown(summary), encoding="utf-8")
    figure(summary, args.fonts, args.output / "neurofield_scale16_results.png")


if __name__ == "__main__":
    main()
