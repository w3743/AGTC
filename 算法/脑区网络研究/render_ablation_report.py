"""Render the FreeTopo-RNN ablation report from saved experiment results."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from brain_audit import set_font
from compare_ablations import MetricStats, audit_rows, read_json, summarize


TASKS = {
    "normal_reached_goal": "正常电量到达目标率",
    "low_bat_charge_rate": "低电量主动充电率",
    "survived_battery": "电量存活率",
    "avoided_collision": "无碰撞避障率",
}
VARIANTS = (
    ("", "FreeTopo-RNN-Base"),
    ("ema", "+Input-EMA"),
    ("fwp", "+Block-FWP"),
    ("pred_err", "+PredErr"),
    ("full", "FreeTopo-RNN-Full"),
)
FAIR_BASELINES = (
    ("tf_lr5e4", "causal_transformer_seed0", "CausalTransformer (lr=5e-4)"),
    ("mamba_lr6e4", "mamba_ssm_seed0", "MambaSSM (lr=6e-4)"),
    ("gru_lr6e4", "dense_gru_seed0", "DenseGRU (lr=6e-4)"),
)
SELECTIVITY = {
    "avoidance": "避障",
    "gimbal_scan": "云台扫描",
    "occluded_memory": "遮挡记忆",
    "low_bat_charge": "低电量充电",
}
ADAPTATION = {"new_rule_recovery_gain": "新规则恢复增益（百分点）",
              "old_skill_retention": "旧技能保留率（%）"}
LESION = {"specialization_index": "双分离专精指数", "row_gini": "行基尼系数"}
CFR = {"cfr_low_bat_charge_drop": "低电量充电", "cfr_occluded_memory_drop": "遮挡记忆"}
TIMING = {"freetopo_ms": "FreeTopo-RNN", "dense_gru_ms": "同参数量 DenseGRU"}
COLORS = ("#21628b", "#b45e30", "#287c69", "#725489")


@dataclass
class ModelResult:
    """Hold one model's task statistics and any saved audit measurements."""

    name: str
    seed_count: int
    metrics: dict[str, MetricStats]
    timing_source: str = ""

    def mean(self, key: str) -> float | None:
        stats = self.metrics.get(key)
        return stats["mean"] if stats else None

    def speedup(self) -> float | None:
        sparse, dense = self.mean("freetopo_ms"), self.mean("dense_gru_ms")
        return dense / sparse if sparse and sparse > 0 and dense and dense > 0 else None


def load_model(name: str, paths: Iterable[Path], summary_path: Path | None = None) -> ModelResult:
    """Collect seed statistics plus the representative d48 and routing audits."""
    metadata = [read_json(path) for path in paths if path.is_file()]
    result = ModelResult(name, len(metadata), {})
    for key in (*TASKS, "parameter_count"):
        values = (meta.get("evaluation", {}).get(key, meta.get(key)) for meta in metadata)
        if (stats := summarize(values)) is not None:
            result.metrics[key] = stats

    if summary_path is None or not summary_path.is_file():
        return result

    summary = read_json(summary_path)
    seeds = {f"freetopo_seed{meta['seed']}" for meta in metadata if "seed" in meta}
    rows = audit_rows(summary, "freetopo", seeds)
    for key in ("specialization_index", *CFR, *ADAPTATION):
        if (stats := summarize(row.get(key) for row in rows)) is not None:
            result.metrics[key] = stats

    lesion = summary.get("lesion_audit", {}).get("freetopo", {})
    timing = summary.get("native_cpp", {}).get("groups", {}).get("d48", {})
    extras = {"row_gini": lesion.get("row_gini")}
    selectivity = lesion.get("selectivity_by_capability", {})
    extras.update({f"selectivity_{key}": selectivity.get(key) for key in SELECTIVITY})
    for model in ("freetopo", "dense_gru"):
        measurement = timing.get(model, {})
        extras[f"{model}_ms"] = measurement.get("median_ms_per_step", measurement.get("p50_ms_per_step"))
        extras[f"{model}_diff"] = measurement.get("max_abs_diff")
    for key, value in extras.items():
        if (stats := summarize([value])) is not None:
            result.metrics[key] = stats
    source = summary.get("benchmark_checkpoints", {}).get("d48_dense_gru")
    result.timing_source = {"checkpoint": "训练权重", "synthetic_parameter_match": "合成权重"}.get(source, "—")
    return result


def load_results(pilot: Path, ablations: Path, fair: Path) -> tuple[list[ModelResult], list[ModelResult]]:
    """Load variants and baselines in report order, preserving gaps in input data."""
    variants = []
    for tag, name in VARIANTS:
        directory = ablations / tag if tag else pilot
        paths = sorted(directory.glob("freetopo_seed*/meta.json"))
        if not paths:
            paths = [directory / "meta.json"]
        variants.append(load_model(name, paths, directory / "summary.json"))
    baselines = [load_model("FixedSparse", sorted(pilot.glob("fixed_sparse_seed*/meta.json")))]
    baselines.extend(load_model(name, [fair / tag / run / "meta.json"])
                     for tag, run, name in FAIR_BASELINES)
    return variants, baselines


def grouped_bars(ax: Axes, models: list[ModelResult], series: dict[str, str], *,
                 scale: int = 1, show_values: bool = False) -> None:
    """Draw aligned groups and omit bars for unavailable measurements."""
    width = 0.78 / len(series)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.23)
    ax.axhline(0, color="#7e8e9d", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    labels = [model.name.replace(" (lr=", "\n(lr=") for model in models]
    ax.set_xticks(range(len(models)), labels, fontsize=9)
    ax.set_xlim(-0.55, len(models) - 0.45)
    for index, key in enumerate(series):
        offset = (index - (len(series) - 1) / 2) * width
        color = COLORS[index]
        for model_index, model in enumerate(models):
            stats = model.metrics.get(key)
            if stats is None:
                continue
            x = model_index + offset
            value = stats["mean"] * scale
            error = stats["std"] * scale if stats["n"] > 1 else None
            ax.bar(x, value, width * 0.87, color=color, yerr=error,
                   capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": "#243749"})
            if show_values:
                ax.annotate(f"{value:.1f}%", (x, value + (error or 0)), xytext=(0, 4),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=8, color="#23374b")
    handles = [Patch(facecolor=color, label=label) for color, label in zip(COLORS, series.values())]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01), ncols=len(handles),
              frameon=False, borderaxespad=0)


def render_task_chart(models: list[ModelResult], output: Path) -> None:
    """Save the nine-model task comparison."""
    fig, ax = plt.subplots(figsize=(17, 5.8), layout="constrained")
    try:
        grouped_bars(ax, models, TASKS, scale=100, show_values=True)
        ax.set_title("Micro-AGTC 四项任务表现", loc="left", pad=34, fontsize=17)
        ax.set_ylabel("比例")
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylim(0, max(100, ax.get_ylim()[1]) + 7)
        fig.savefig(output, dpi=180, facecolor="white")
    finally:
        plt.close(fig)


def render_mechanism_chart(variants: list[ModelResult], output: Path) -> None:
    """Save the four-panel mechanism, adaptation and native timing comparison."""
    fig, axs = plt.subplots(2, 2, figsize=(14.5, 8), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.10)
    panels = (
        (LESION, "脑区双分离与专精", "指数 / 系数", 1),
        (CFR, "反事实固定路由掉分（CFR-Audit）", "百分点", 100),
        (ADAPTATION, "持续适应能力", "百分点 / 百分比", 100),
        (TIMING, "本机 ARM64 单线程 C++ -O3", "耗时中位数（毫秒/步）", 1),
    )
    try:
        for ax, (series, title, unit, scale) in zip(axs.flat, panels):
            grouped_bars(ax, variants, series, scale=scale)
            ax.set_title(title, loc="left", pad=29, fontsize=13)
            ax.set_ylabel(unit)
        timing_ax = axs[1, 1]
        timing_ax.margins(y=0.18)
        for index, variant in enumerate(variants):
            if (ratio := variant.speedup()) is not None:
                top = max(variant.mean("freetopo_ms"), variant.mean("dense_gru_ms"))
                timing_ax.annotate(f"{ratio:.2f}×", (index, top), xytext=(0, 5),
                                   textcoords="offset points", ha="center", fontsize=9)
        fig.savefig(output, dpi=180, facecolor="white")
    finally:
        plt.close(fig)


def format_stat(model: ModelResult, key: str, scale: int = 1, suffix: str = "",
                spec: str = ".3f") -> str:
    """Format a value and add population standard deviation when measurable."""
    stats = model.metrics.get(key)
    if stats is None:
        return "—"
    value = format(stats["mean"] * scale, spec)
    if stats["n"] > 1:
        value += f" ± {stats['std'] * scale:{spec}}"
    return value + suffix


def html_table(headers: Iterable[str], rows: Iterable[Iterable[str]]) -> str:
    """Build a scrollable table with accessible row and column headers."""
    headings = "".join(f'<th scope="col">{escape(label)}</th>' for label in headers)
    body = []
    for name, *values in rows:
        cells = "".join(f"<td>{escape(value)}</td>" for value in values)
        body.append(f'<tr><th scope="row">{escape(name)}</th>{cells}</tr>')
    return (f'<div class="table-scroll" tabindex="0"><table><thead><tr>{headings}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def report_highlights(variants: list[ModelResult], models: list[ModelResult]) -> list[str]:
    """Describe the measured task tradeoffs, routing drops and timing."""
    base, full = variants[0], variants[-1]
    points = []
    goal = "normal_reached_goal"
    if base.mean(goal) is not None and full.mean(goal) is not None:
        points.append(f"正常电量到达目标率从 Base 的 {base.mean(goal):.1%} 变为 Full 的 {full.mean(goal):.1%}。")
    measured = [(value, model.name) for model in models
                if (value := model.mean("low_bat_charge_rate")) is not None]
    if measured:
        best = max(value for value, _ in measured)
        names = "、".join(name for value, name in measured if value == best)
        points.append(f"{names} 的低电量主动充电率最高，为 {best:.1%}。")
    charge = full.mean("cfr_low_bat_charge_drop")
    memory = full.mean("cfr_occluded_memory_drop")
    if charge is not None and memory is not None:
        points.append(f"固定 Full 的路由后，低电量充电和遮挡记忆的掉分分别为 "
                      f"{charge * 100:.1f} 和 {memory * 100:.1f} 个百分点。")
    if (ratio := full.speedup()) is not None:
        points.append(f"在 d48 的 ARM64 单步测速中，Full 相对同参数量 DenseGRU 的提速为 {ratio:.2f}×。")
    return points


def render_html(variants: list[ModelResult], baselines: list[ModelResult]) -> str:
    """Render the Chinese report with local chart references and experiment caveats."""
    models = [*variants, *baselines]
    task_rows = ([model.name, str(model.seed_count) if model.seed_count else "—",
                  format_stat(model, "parameter_count", spec=",.0f"),
                  *(format_stat(model, key, 100, "%", ".1f") for key in TASKS)]
                 for model in models)
    tasks = html_table(("模型", "种子数", "参数量", *TASKS.values()), task_rows)
    audit_rows_html = (
        [model.name, *(format_stat(model, key) for key in LESION),
         *(format_stat(model, f"selectivity_{key}") for key in SELECTIVITY),
         *(format_stat(model, key, 100, spec=".1f") for key in CFR),
         format_stat(model, "new_rule_recovery_gain", 100, spec=".1f"),
         format_stat(model, "old_skill_retention", 100, spec=".1f")]
        for model in variants
    )
    audit = html_table(("变体", *LESION.values(), *(f"{label}选择性" for label in SELECTIVITY.values()),
                        *(f"{label}掉分（百分点）" for label in CFR.values()),
                        "新规则恢复增益（百分点）", "旧技能保留率（%）"), audit_rows_html)
    timing_rows = (
        [model.name, model.timing_source or "—",
         *(format_stat(model, key, spec=".5f") for key in TIMING),
         f"{ratio:.2f}×" if (ratio := model.speedup()) is not None else "—",
         format_stat(model, "freetopo_diff", spec=".2e"),
         format_stat(model, "dense_gru_diff", spec=".2e")]
        for model in variants
    )
    timing = html_table(("变体", "DenseGRU 权重来源", "FreeTopo-RNN（毫秒/步）",
                         "DenseGRU（毫秒/步）", "提速", "FreeTopo-RNN 最大绝对差",
                         "DenseGRU 最大绝对差"), timing_rows)
    highlights = "".join(f"<li>{escape(point)}</li>" for point in report_highlights(variants, models))
    summary = f"<ul>{highlights}</ul>" if highlights else "<p>暂无足够数据生成结论。</p>"
    return f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FreeTopo-RNN 消融实验报告</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: #f0f4f8; color: #182d40;
       font: 16px/1.65 system-ui, "Microsoft YaHei", sans-serif; }}
main {{ max-width: 1440px; margin: auto; padding: clamp(16px, 4vw, 48px); }}
h1 {{ font-size: clamp(1.65rem, 4vw, 2.5rem); margin: 0 0 1rem; }}
h2 {{ font-size: 1.3rem; margin: 0 0 .6rem; }}
h3 {{ font-size: 1.05rem; margin: 1.25rem 0 .45rem; }}
p, ul {{ margin: .4rem 0 .8rem; }}
li + li {{ margin-top: .25rem; }}
section {{ background: white; border: 1px solid #dce6ef; border-radius: 12px;
           padding: clamp(12px, 2.5vw, 28px); margin-bottom: 16px; }}
.table-scroll {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: .89rem; }}
th, td {{ padding: .6rem .65rem; border-bottom: 1px solid #dce6ef; text-align: right; white-space: nowrap; }}
th:first-child {{ text-align: left; }}
thead {{ background: #eaf2f8; }}
tbody tr:nth-child(even) {{ background: #f7f9fc; }}
figure {{ margin: 1rem 0 0; }}
img {{ display: block; width: 100%; height: auto; }}
.note {{ color: #42586b; }}
.boundary {{ border-left: 4px solid #21628b; }}
</style></head>
<body><main>
<h1>FreeTopo-RNN 消融实验报告</h1>
<section><h2>核心结论</h2>{summary}</section>
<section><h2>全模型任务表现</h2>
<p class="note">多种子结果用均值 ± 总体标准差表示，图中误差线为 ±1 个标准差。三个调参基线各用种子 0。
「—」表示缺少数据。</p>
{tasks}
<figure><img src="ablation_tasks.png" alt="九种模型的任务表现分组柱状图"></figure>
</section>
<section><h2>脑区机理、反事实路由与持续适应</h2>
<p class="note">损毁审计比较关闭不同脑区后各项能力掉分的差异。专精指数汇总各项能力的选择性，
行基尼系数衡量同一脑区的掉分集中在少数能力上的程度。反事实路由掉分为原路由得分减去固定路由得分。
新规则恢复增益为适应前后的得分差，旧技能保留率取适应后的避障和充电得分平均值。
损毁与路由为摘要中记录的代表模型结果，适应指标按种子汇总。</p>
{audit}
<h3>本机 ARM64 单线程 C++ -O3 单步耗时（d48）</h3>
<p class="note">提速为 DenseGRU 与 FreeTopo-RNN 的单步耗时中位数之比。
最大绝对差为各自 C++ 输出与 PyTorch 参考的最大绝对差。此处 DenseGRU 是测速用的参数量匹配对照。</p>
{timing}
<figure><img src="ablation_mechanism.png" alt="五个 FreeTopo-RNN 变体的机理、适应和单步耗时对比"></figure>
</section>
<section class="boundary"><h2>合规与实验边界</h2>
<p>以上为 Micro-AGTC 离线仿真与本机 ARM64 单线程 C++ 实测结果，不代表 RK3588 实车板端验收通过，板端实测仍待后续验证。</p>
</section>
</main></body></html>
"""


def main(argv: list[str] | None = None) -> int:
    """Read the experiment directories and write both figures and the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=Path("runs/pilot_v1"))
    parser.add_argument("--ablation-dir", type=Path, default=Path("runs/ablation_v1"))
    parser.add_argument("--fair-baselines-dir", type=Path, default=Path("runs/fair_baselines_v1"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/ablation_v1"))
    args = parser.parse_args(argv)
    variants, baselines = load_results(args.pilot_dir, args.ablation_dir, args.fair_baselines_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context():
        set_font()
        render_task_chart([*variants, *baselines], args.output_dir / "ablation_tasks.png")
        render_mechanism_chart(variants, args.output_dir / "ablation_mechanism.png")
    (args.output_dir / "ablation-report-cn.html").write_text(render_html(variants, baselines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
