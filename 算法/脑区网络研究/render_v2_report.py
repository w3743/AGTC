"""从保存的 Micro-AGTC 实验结果生成 V2 中文报告。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from render_ablation_report import (
    CFR, COLORS, TASKS as V1_TASKS, format_stat, grouped_bars, html_table,
    load_model, plt, read_json, set_font, summarize,
)

TASKS = {key: V1_TASKS[key] for key in (
    "normal_reached_goal", "avoided_collision", "low_bat_charge_rate", "survived_battery")}
VARIANTS = (
    ("FreeTopo-Base", "pilot_v1"),
    ("+Block-FWP", "ablation_v1/fwp"),
    ("+Signed-Graph", "ablation_v2/signed"),
    ("+FWP+Signed", "ablation_v2/fwp_signed"),
    ("FreeTopo-Full", "ablation_v1/full"),
    ("Full+FiLM", "ablation_v2_diag/full_film"),
    ("Full+Col8", "ablation_v2_diag/full_col8"),
    ("Full+V2 (AdaptK+FiLM)", "ablation_v2_5070ti/full_v2_ste"),
    ("Full+AdaptK (K=5)", "ablation_v2_diag/full_adaptk_k5"),
    ("CausalTransformer (lr=5e-4)", "fair_baselines_v1/tf_lr5e4"),
)
MODES = {"adaptation": "普通适应", "protected_adaptation": "保护适应"}
ADAPT = {"new_rule_recovery_gain": "新规则恢复增益（pp）",
         "low_battery_charge_retention": "低电充电保留率（%）",
         "old_skill_retention": "旧技能保留率（%）"}
AUDIT = {"specialization_index": "专精指数 ×100",
         **{key: label + "掉分（pp）" for key, label in CFR.items()}}


def optional_json(path):
    return read_json(path) if path.is_file() else {}


@dataclass
class Timing:
    name: str
    sparse: dict
    dense: dict

    @property
    def speedup(self):
        a, b = median(self.sparse), median(self.dense)
        return b / a if a and b and a > 0 and b > 0 else None


def median(row):
    return row.get("median_ms_per_step", row.get("p50_ms_per_step"))


def short(name):
    return name.split(" (")[0].removeprefix("FreeTopo-")


def load(root):
    models, arm = [], []
    for name, folder in VARIANTS:
        directory = root / "runs" / folder
        pattern = "causal_transformer_seed0" if name.startswith("Causal") else "freetopo_seed*"
        paths = sorted(directory.glob(pattern + "/meta.json"))
        path = directory / "summary.json"
        model = load_model(name, paths, path)
        summary = optional_json(path)
        for mode in MODES:
            rows = [summary.get(mode, {}).get(p.parent.name, {}) for p in paths]
            for key in ADAPT:
                stats = summarize(row.get(key) for row in rows)
                if stats:
                    model.metrics[f"{mode}.{key}"] = stats
        if short(name) in ("Base", "Full", "Full+FiLM", "Full+Col8", "Full+V2"):
            arch = summary.get("benchmark_host", {}).get("architecture", "").lower()
            group = summary.get("native_cpp", {}).get("groups", {}).get("d48", {})
            if arch not in ("arm64", "aarch64"):
                group = {}
            arm.append(Timing(short(name), group.get("freetopo", {}), group.get("dense_gru", {})))
        models.append(model)
    group = optional_json(root / "runs/ablation_v2_5070ti/x86_native_v2.json").get(
        "groups", {}).get("d48", {})
    x86 = [Timing(name, group.get(key, {}), group.get("dense_gru_match_film", {}))
           for name, key in (("Base", "freetopo_base"), ("Full+FiLM", "freetopo_film"),
                             ("Full+V2", "freetopo_v2_ste"))]
    return models, arm, x86


def task_chart(models, path):
    fig, axes = plt.subplots(2, figsize=(13, 8), layout="constrained", sharey=True)
    try:
        for ax, group in zip(axes, (models[:5], models[5:])):
            grouped_bars(ax, group, TASKS, scale=100, show_values=True)
            ax.set_ylim(0, 115)
            ax.set_ylabel("成功率（%）")
        axes[0].set_title("Micro-AGTC 四项任务表现", loc="left", pad=34)
        axes[1].get_legend().remove()
        fig.savefig(path, dpi=180)
    finally:
        plt.close(fig)


def plot_groups(ax, labels, series, title, unit):
    width = .82 / len(series)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="#82909a", lw=.7)
    for i, (label, values) in enumerate(series.items()):
        pairs = [(j + (i - (len(series)-1)/2)*width, v)
                 for j, v in enumerate(values) if v is not None]
        ax.bar([x for x, _ in pairs], [v for _, v in pairs], width*.9, label=label,
               color=COLORS[i])
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlim(-.5, len(labels)-.5)
    ax.set_ylabel(unit)
    ax.set_title(title, loc="left", pad=33, fontweight="bold")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncols=len(series),
              fontsize=8)


def speed_panel(ax, rows, title, awake=False):
    plot_groups(ax, [r.name for r in rows],
                {"FreeTopo": [median(r.sparse) for r in rows],
                 "DenseGRU 对照": [median(r.dense) for r in rows]}, title, "中位数（毫秒/步）")
    ax.margins(y=.32)
    for i, row in enumerate(rows):
        label = "缺少实测" if row.speedup is None else f"{row.speedup:.2f}×"
        if awake and (k := row.sparse.get("mean_awake_k")) is not None:
            label += f"\n平均 K={k}"
        top = max(median(row.sparse) or 0, median(row.dense) or 0)
        ax.annotate(label, (i, top), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=8)


def mechanism_chart(models, arm, x86, path):
    fig, axes = plt.subplots(2, 2, figsize=(15, 8), layout="constrained")
    try:
        groups = [(m, mode) for m in models for mode in MODES]
        labels = [short(m.name) + "\n" + MODES[mode][:2] for m, mode in groups]
        series = {label: [percent(m.mean(f"{mode}.{key}")) for m, mode in groups]
                  for key, label in ADAPT.items()}
        plot_groups(axes[0, 0], labels, series, "（a）持续适应对比", "百分点 / 百分比")
        series = {label: [percent(m.mean(key)) for m in models] for key, label in AUDIT.items()}
        plot_groups(axes[0, 1], [short(m.name) for m in models], series,
                    "（b）脑区专精与反事实因果（CFR-Audit）", "专精指数 ×100 / 掉分（pp）")
        speed_panel(axes[1, 0], arm, "（c）本机 ARM64 单线程 C++ -O3")
        speed_panel(axes[1, 1], x86, "（d）5070 Ti 主机 x86_64 单线程 C++ -O3", True)
        fig.savefig(path, dpi=180)
    finally:
        plt.close(fig)


def percent(value):
    return None if value is None else value * 100


def fmt(value, spec=".5f"):
    return "—" if value is None else format(value, spec)


def findings(models):
    base, fwp, signed, pair, full, film, _, v2, k5, _ = models
    charge, goal = "low_bat_charge_rate", "normal_reached_goal"
    points = []
    if all(m.mean(charge) is not None for m in (fwp, signed, pair)):
        points.append(f"Block-FWP 的短时记忆可保留近期线索，Signed-Graph 允许脑区间传递兴奋和抑制信号。"
                      f"单用两者时充电率分别为 {fwp.mean(charge):.1%}、{signed.mean(charge):.1%}，"
                      f"合用达到 {pair.mean(charge):.1%}，与两种机制互补的解释一致。")
    if all(m.metrics.get(goal, {}).get("n", 0) >= 2 for m in (pair, full)):
        points.append("EMA 平滑近期输入，PredErr 将预测偏差反馈给路由。加入 EMA+PredErr 后，"
                      f"正常到达率从 {format_stat(pair, goal, 100, '%', '.1f')} 变为 "
                      f"{format_stat(full, goal, 100, '%', '.1f')}。种子间波动的判断仅限本次样本和指标。")
    avoid = "avoided_collision"
    if full.mean(avoid) is not None and film.mean(avoid) is not None:
        delta = 100 * (film.mean(avoid) - full.mean(avoid))
        points.append(f"Global-Mod FiLM 让电量、雷达危险程度和速度共同调节脑区活动。"
                      f"无碰撞率从 {full.mean(avoid):.1%} 变为 {film.mean(avoid):.1%}（{delta:+.1f} pp）。")
    key = "low_battery_charge_retention"
    plain, protected = (full.mean(f"{mode}.{key}") for mode in MODES)
    if plain is not None and protected is not None:
        points.append("protected_adapt 减小充电专长脑区的权重更新，并回放低电场景以保留原有动作。"
                      f"学习新规则后，Full 的充电保留率由普通适应的 {plain:.1%} 变为保护适应的 "
                      f"{protected:.1%}。下表同时列出新规则增益，可核对保护旧技能的代价。")
    if all(m.mean(goal) is not None and m.mean(charge) is not None for m in (film, v2, k5)):
        points.append(f"Adaptive-K 随输入改变唤醒的脑区数。在 FiLM 上加入后，充电率从 "
                      f"{film.mean(charge):.1%} 变为 {v2.mean(charge):.1%}，正常到达率从 "
                      f"{film.mean(goal):.1%} 变为 {v2.mean(goal):.1%}。单加 Adaptive-K、"
                      f"目标 K=5 时，两项分别为 {k5.mean(charge):.1%} 和 {k5.mean(goal):.1%}。")
    return "".join(f"<li>{point}</li>" for point in points) or "<li>可比数据不足。</li>"


def report(models, arm, x86):
    tasks = html_table(("模型", "种子数", "参数量", *TASKS.values()), [
        [m.name, str(m.seed_count), format_stat(m, "parameter_count", spec=",.0f"),
         *(format_stat(m, k, 100, "%", ".1f") for k in TASKS)] for m in models])
    audited = models[4:8]
    adaptation = html_table(("模型", "更新方式", *ADAPT.values()), [
        [m.name, label, *(format_stat(m, f"{mode}.{k}", 100, spec=".2f") for k in ADAPT)]
        for m in audited for mode, label in MODES.items()])
    audits = html_table(("模型", *AUDIT.values()), [
        [m.name, *(format_stat(m, k, 100, spec=".2f") for k in AUDIT)] for m in audited])
    timing_rows = []
    for platform, rows in (("ARM64", arm), ("x86_64", x86)):
        for r in rows:
            timing_rows.append([platform, r.name, fmt(median(r.sparse)), fmt(median(r.dense)),
                                fmt(r.sparse.get("p95_ms_per_step")), fmt(r.dense.get("p95_ms_per_step")),
                                "—" if r.speedup is None else f"{r.speedup:.2f}×",
                                fmt(r.sparse.get("mean_awake_k"), ".8g"),
                                *(fmt(row.get("max_abs_diff"), ".3e") for row in (r.sparse, r.dense)),
                                *({True: "通过", False: "失败"}.get(row.get("passed"), "—")
                                  for row in (r.sparse, r.dense))])
    timing = html_table(("平台", "模型", "模型 P50", "GRU P50", "模型 P95", "GRU P95", "提速",
                         "平均唤醒 K", "模型最大绝对差", "GRU 最大绝对差", "模型一致性", "GRU 一致性"), timing_rows)
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>FreeTopo V2 离线实验</title>
<style>body{{max-width:1320px;margin:auto;padding:2vw;color:#21384a;font:16px/1.65 system-ui,sans-serif}}
h2{{margin-top:2em;border-bottom:1px solid #abc}}li{{margin:.6em 0}}img{{width:100%;height:auto}}
.table-scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{padding:.45em .65em;text-align:right;white-space:nowrap;border-bottom:1px solid #dae2e8}}
th:first-child{{text-align:left}}thead{{background:#eaf2f6}}</style></head><body><main>
<h1>FreeTopo V2 离线实验</h1><h2>主要发现</h2><ul>{findings(models)}</ul>
<h2>十组模型的任务表现</h2><p>每个种子等权。双种子以均值 ± 总体标准差表示，误差线为一个标准差；
单种子只列观测值。到达率取正常电量回合，充电率取低电量回合，避障率和存活率取全部回合。破折号表示缺少记录。</p>
<img src="v2_tasks.png" alt="十组模型四项任务的成功率和种子间波动">{tasks}
<h2>持续适应与脑区分工</h2><p>普通适应（adapt）与保护适应（protected_adapt）分别从原模型学习新规则。
恢复增益是适应前后的差值；充电保留率是适应后的充电成功率，旧技能保留率是适应后充电与避障成功率的平均值。</p>
{adaptation}<p>损毁不同脑区可测量其专长。CFR-Audit 在同一探测任务中固定路由，掉分为原始成绩减去固定路由成绩。
两种审计都取汇总文件中的代表模型。pp 表示百分点。</p>{audits}
<img src="v2_protection_and_speed.png" alt="持续适应、脑区专精和两种主机上的单步耗时">
<h2>双平台 C++ 延迟与数值一致性</h2><p>单线程、批量 1、-O3，单位为毫秒/步。提速用同平台 DenseGRU 的中位耗时除以模型中位耗时。
x86_64 数据来自 5070 Ti 主机的 CPU，三组共用按 FiLM 参数量匹配的 DenseGRU。ARM64 取各组本机摘要。
最大绝对差对照 PyTorch 输出，一致性沿用原始记录。</p>{timing}
<h2>AGENTS.md 合规与验证边界</h2><p>任务成绩来自 Micro-AGTC 离线仿真。Python 用于离线分析与制图；
时延来自 ARM64 和 x86_64 主机上的原生 C++。RK3588 实板性能剖析、控制周期预算与车端验收仍待验证。</p>
</main></body></html>"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/ablation_v2_diag"),
                        help="绝对目录或相对于 root-dir 的目录")
    args = parser.parse_args(argv)
    output = args.root_dir / args.output_dir
    models, arm, x86 = load(args.root_dir)
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context():
        set_font()
        task_chart(models, output / "v2_tasks.png")
        mechanism_chart(models[4:8], arm, x86, output / "v2_protection_and_speed.png")
    (output / "v2-report-cn.html").write_text(report(models, arm, x86), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
