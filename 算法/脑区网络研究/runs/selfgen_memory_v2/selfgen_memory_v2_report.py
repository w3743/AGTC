"""Validate the full experiment and render CSV, JSON, PNG, and Chinese Markdown."""

import argparse
import csv
import hashlib
import os
from pathlib import Path

import numpy as np

from selfgen_memory_v2_audit import (
    ADAPT_METHODS, ADAPT_RATES, ADAPT_STEPS, EVAL_SIZE, NULL_DRAWS, randomization, read_json,
)
from selfgen_memory_v2_budget import CHECK_ARMS, HARD_MACS
from selfgen_memory_v2_core import ARMS, CLASSES, CONDITIONS, LENGTHS, STREAMS, domain_seed
from selfgen_memory_v2_study import BATCH, SEEDS, write_json

METRICS = ("per_query", "pair", "triple")
NAMES = {
    "devgrow_ondemand": "Grow + demand", "static_ondemand": "Static + demand",
    "devgrow_clock": "Grow + clock", "devgrow_scaled": "Grow + demand M32",
    "mamba_matched": "Mamba", "transformer_matched": "Transformer",
}
METHOD_NAMES = {
    "freetopo_full": "FreeTopo full", "freetopo_protected_growth": "FreeTopo protected + growth",
    "mamba_full": "Mamba full", "transformer_full": "Transformer full",
}
CONDITION_CN = {
    "distributed_1of8": "全程分散，1/8", "distributed_2of8": "全程分散，2/8",
    "late_1of8": "迟到覆盖，1/8", "late_2of8": "迟到覆盖，2/8",
}
FOIL = ("devgrow_clock", "static_ondemand", "mamba_matched", "transformer_matched", "devgrow_scaled")
MAIN = "devgrow_ondemand"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_experiment(root):
    train, stress, correctness = {}, {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}_seed{seed}"
            train[arm, seed] = run = read_json(root / f"{key}_train.json")
            require(run["arm"] == arm and run["seed"] == seed, f"Wrong training identity: {key}")
            require(run["steps"] == 1536 and run["batch_size"] == BATCH, f"Wrong training schedule: {key}")
            require(len(run["curve"]) == 24 and run["curve"][-1]["step"] == 1536, f"Incomplete curve: {key}")
            if arm in (MAIN, "devgrow_clock", "devgrow_scaled"):
                require([s["step"] for s in run["growth"]] == list(range(96, 769, 96)), f"Growth schedule: {key}")
                used = run["initial_edges"].copy()
                for item in run["growth"]:
                    for name in used:
                        require(item["added"][name] > 0, f"Growth must add edges: {key}")
                        used[name] += item["added"][name]
                    require(used == item["budgets"], f"Growth budget mismatch: {key}")
                require(all(used[n] == run["initial_edges"][n] * 4 for n in used), f"Wrong end budget: {key}")
            audit = root / "audit"
            stress[arm, seed] = record = read_json(audit / f"{key}_stress.json")
            require(record["arm"] == arm and record["seed"] == seed, f"Wrong stress identity: {key}")
            with np.load(audit / f"{key}_paired.npz") as arrays:
                for length in LENGTHS:
                    for condition in CONDITIONS:
                        index = f"{length}_{condition}"
                        row = record["stress"][index]
                        bits = arrays[index]
                        require(bits.shape == (EVAL_SIZE, 3) and bits.dtype == bool, f"Incomplete predictions: {key}/{index}")
                        require(np.allclose([bits.mean(), bits[:, :2].all(1).mean(), bits.all(1).mean()],
                                           [row[m] for m in METRICS]), f"Scores differ: {key}/{index}")
                        require(sum(bucket["n"] for bucket in row["age"]) == bits.size, f"Age count mismatch: {key}/{index}")
                        correctness[arm, seed, index] = bits
    batch_hash = {str(seed): {train[arm, seed]["train_sha256"] for arm in ARMS} for seed in SEEDS}
    require(all(len(values) == 1 for values in batch_hash.values()), "Training batch order differs within seed")
    adapt = {}
    for method in ADAPT_METHODS:
        for lr in ADAPT_RATES:
            for seed in SEEDS:
                itempath = root / "audit" / f"{method}_seed{seed}_lr{lr:.4f}.json"
                item = read_json(itempath)
                require([row["step"] for row in item["scores"]] == list(ADAPT_STEPS), "Adaptation incomplete")
                require((method == "freetopo_protected_growth") == item["verified_protected"], "Protection audit failed")
                if item["verified_protected"]:
                    require(len(item["plastic_columns"]) == 8 and len(item["always_frozen_hubs"]) == 4
                            and not set(item["plastic_columns"]).intersection(item["always_frozen_hubs"]),
                            "Plastic and protected sets overlap")
                    require(sum(s["counts"]["internal"] for s in item["growth"]) == 192,
                            "Plastic local growth mismatch")
                with np.load(itempath.with_suffix(".npz")) as bits:
                    for score in item["scores"]:
                        for name in ("old", "new"):
                            b = bits[f"{name}_{score['step']}"]
                            require(b.shape == (EVAL_SIZE, 3) and b.mean() == score[f"{name}512"]["per_query"],
                                    f"Paired adaptation score mismatch: {itempath.name}")
                adapt[method, lr, seed] = item
    adapt_hash = {str(seed): {adapt[method, lr, seed]["train_sha256"]
                              for method in ADAPT_METHODS for lr in ADAPT_RATES} for seed in SEEDS}
    require(all(len(values) == 1 for values in adapt_hash.values()), "Adaptation batch order differs within seed")
    return train, stress, correctness, adapt, {s: next(iter(h)) for s, h in batch_hash.items()}, {
        s: next(iter(h)) for s, h in adapt_hash.items()}


def aggregate_stress(data):
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for condition in CONDITIONS:
            result[arm][condition] = {}
            for length in LENGTHS:
                rows = [data[arm, s]["stress"][f"{length}_{condition}"] for s in SEEDS]
                n_old = sum(row["age"][-1]["n"] for row in rows)
                old_correct = sum(row["age"][-1]["correct"] for row in rows)
                combined = {metric: dict(
                    mean=float(np.mean([row[metric] for row in rows])),
                    seeds=[row[metric] for row in rows],
                ) for metric in METRICS}
                combined["age_ge_512"] = dict(n=n_old, per_query=old_correct / n_old if n_old else None)
                ms = np.asarray([row["logical_macs"]["mean"] for row in rows])
                combined["mean_macs"] = float(ms.mean())
                combined["macs_by_seed"] = ms.tolist()
                result[arm][condition][str(length)] = combined
    return result


def outcomes(bits):
    return np.column_stack((bits.mean(-1), bits[:, :2].all(1), bits.all(1)))


def paired_contrasts(data):
    contrasts = {}
    for foil in FOIL:
        contrasts[foil] = {}
        for condition in CONDITIONS:
            contrasts[foil][condition] = {}
            for length in LENGTHS:
                index = f"{length}_{condition}"
                paired = np.stack([outcomes(data[MAIN, s, index]) - outcomes(data[foil, s, index]) for s in SEEDS])
                rng = np.random.default_rng(domain_seed("contrast_ci", length, CONDITIONS.index(condition)))
                resamples = rng.integers(EVAL_SIZE, size=(len(SEEDS), 1800, EVAL_SIZE))
                bootstrap = np.mean([v[idx].mean(1) for v, idx in zip(paired, resamples)], axis=0)
                ci = np.percentile(bootstrap, [2.5, 97.5], axis=0)
                contrasts[foil][condition][str(length)] = {
                    name: dict(mean=float(paired[:, :, i].mean()), seeds=paired[:, :, i].mean(1).tolist(),
                               conditional_ci95=ci[:, i].tolist())
                    for i, name in enumerate(METRICS)
                }
    return contrasts


def topology(stress):
    nulls = [stress[MAIN, s]["growth_null"] for s in SEEDS]
    require(all(row["draws"] == NULL_DRAWS for row in nulls), "Wrong randomization count")
    combined = {}
    for metric in ("gini", "hub_share"):
        observed = np.mean([row["observed"][metric] for row in nulls])
        draws = np.mean([row["null"][metric] for row in nulls], axis=0)
        combined[metric] = randomization(observed, draws)
    order = sorted(combined, key=lambda key: combined[key]["p_upper"])
    combined[order[0]]["p_holm"] = min(1., 2 * combined[order[0]]["p_upper"])
    combined[order[1]]["p_holm"] = max(combined[order[0]]["p_holm"], combined[order[1]]["p_upper"])
    return dict(by_seed=[{key: v for key, v in row.items() if key != "null"} for row in nulls],
                combined=combined, interventions=[stress[MAIN, s]["interventions"] for s in SEEDS])


def pareto(rows):
    return [a for a in rows if not any(
        b["old512"] >= a["old512"] and b["new512"] >= a["new512"]
        and (b["old512"] > a["old512"] or b["new512"] > a["new512"]) for b in rows)]


def adaptation_summary(records):
    points = []
    for method in ADAPT_METHODS:
        for lr in ADAPT_RATES:
            r = [records[method, lr, seed] for seed in SEEDS]
            old0 = float(np.mean([row["scores"][0]["old512"]["per_query"] for row in r]))
            for index, step in enumerate(ADAPT_STEPS):
                row = dict(method=method, lr=lr, step=step, old512_start=old0)
                for name in ("old512", "new512", "new128"):
                    by_seed = [x["scores"][index][name]["per_query"] for x in r]
                    row[name] = float(np.mean(by_seed))
                    row[f"{name}_seeds"] = by_seed
                row["old_relative"] = row["old512"] / old0 if old0 else None
                points.append(row)
    return dict(points=points, frontier=pareto(points),
                by_method={method: pareto([x for x in points if x["method"] == method]) for method in ADAPT_METHODS},
                branches=list(records.values()))


def efficiency_summary(train, stress):
    output = {}
    for arm in ARMS:
        key = "512_late_1of8"
        rows = [train[arm, seed] for seed in SEEDS]
        evals = [stress[arm, seed] for seed in SEEDS]
        output[arm] = dict(
            train_seconds=[r["cuda_seconds"] for r in rows],
            train_wall_seconds=[r["wall_s"] for r in rows],
            peak_allocated_bytes=[r["peak_allocated_bytes"] for r in rows],
            reference_macs=rows[0]["reference_macs"], parameters=rows[0]["parameters"],
            logical_512=[r["stress"][key]["logical_macs"] for r in evals],
            bench=[r["bench"] for r in evals],
        )
    return output


def budget_summary(root, source, original):
    audit = root / "audit"
    data = read_json(audit / "budget_results.json")
    require(data["source_sha256"] == source, "Budget audit source changed")
    require(data["hard_macs"] == HARD_MACS, "Wrong hard MAC cap")
    grouped, counts = {}, {}
    for length in (512, 1024):
        for condition in CONDITIONS:
            key = f"{length}_{condition}"
            scores, macs = {}, {}
            for arm in CHECK_ARMS:
                records = [data["records"][f"{arm}_seed{s}"][key] for s in SEEDS]
                macs[arm] = [r["logical_macs"] for r in records]
                require(all(r["logical_macs"]["max"] <= HARD_MACS for r in records), f"Cap exceeded: {arm}/{key}")
                for s, row in zip(SEEDS, records):
                    with np.load(audit / f"{arm}_seed{s}_budget_paired.npz") as arrays:
                        bits = arrays[key]
                        require(bits.shape == (EVAL_SIZE, 3) and bits.mean() == row["per_query"],
                                f"Wrong capped accuracy: {arm}/{key}")
                scores[arm] = {metric: [r[metric] for r in records] for metric in METRICS}
            grouped[key] = scores
            counts[key] = macs
    contrasts = {}
    for key, by_arm in grouped.items():
        contrasts[key] = {}
        mamba = [original["mamba_matched", s, key].mean() for s in SEEDS]
        for name, baseline in [(arm, by_arm[arm]["per_query"]) for arm in ("devgrow_clock", "static_ondemand")] + [
            ("mamba_matched", mamba), ("uncapped_devgrow_ondemand", [original[MAIN, s, key].mean() for s in SEEDS]),
        ]:
            diffs = np.asarray(by_arm[MAIN]["per_query"]) - baseline
            contrasts[key][name] = dict(mean=float(diffs.mean()), seeds=diffs.tolist())
    return dict(hard_macs=data["hard_macs"], scores=grouped, realized_macs=counts, contrasts=contrasts,
                gpu=data["gpu"], source_sha256=data["source_sha256"])


def write_curves(path, train, stress, adapt):
    with path.open("w", newline="", encoding="utf-8") as file:
        fields = ("phase", "arm", "seed", "step", "length", "condition", "lr", "split",
                  "episodes", "loss", "per_query", "pair", "triple")
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        for (arm, seed), run in train.items():
            for row in run["curve"]:
                writer.writerow(dict(phase="train", arm=arm, seed=seed, step=row["step"], split="train",
                                     loss=row["loss"], per_query=row["per_query"], triple=row["triple"]))
                for n in (64, 128):
                    writer.writerow(dict(phase="validation", arm=arm, seed=seed, step=row["step"], length=n,
                                         condition="distributed_1of8", split="validation",
                                         episodes=96, per_query=row[f"val_{n}"], triple=row[f"val_triple_{n}"]))
        for (arm, seed), run in stress.items():
            for key, row in run["stress"].items():
                length, condition = key.split("_", 1)
                writer.writerow(dict(phase="stress", arm=arm, seed=seed, length=length, condition=condition,
                                     split="holdout", episodes=row["episodes"], **{k: row[k] for k in METRICS}))
        for (method, lr, seed), run in adapt.items():
            for point in run["scores"]:
                for name, length in (("old512", 512), ("new512", 512), ("new128", 128)):
                    row = point[name]
                    writer.writerow(dict(phase="adaptation", arm=method, seed=seed, step=point["step"], length=length,
                                         lr=lr, condition="distributed_1of8", split=name,
                                         episodes=row["episodes"], **{k: row[k] for k in METRICS}))


def plot(path, data, stress):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().with_name("selfgen_memory_v2_mplcache")))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, grid = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    colors = ("#08766e", "#466fa3", "#bd6253", "#799839", "#6c428b", "#b78025")
    for axis, metric, label in zip(grid[0], ("per_query", "triple"), ("Per-query", "All three correct")):
        for arm, color in zip(ARMS, colors):
            rows = [data["stress"][arm]["distributed_1of8"][str(n)][metric] for n in LENGTHS]
            mean = np.asarray([r["mean"] for r in rows]) * 100
            limits = np.asarray([r["seeds"] for r in rows]) * 100
            axis.fill_between(LENGTHS, limits.min(1), limits.max(1), color=color, alpha=.09)
            axis.plot(LENGTHS, mean, marker="o", lw=1.7, color=color, label=NAMES[arm])
        axis.axhline(100 / CLASSES ** (1 if metric == "per_query" else 3), color="#888888", ls=":", lw=1)
        axis.set(xscale="log", xticks=LENGTHS, xticklabels=LENGTHS, xlabel="Total sequence frames",
                 ylabel=f"{label} (%)", title=f"{label} | distributed 1/8 packets")
        axis.grid(axis="y", alpha=.22)
    grid[0, 0].legend(fontsize=8, ncol=2)
    axis = grid[1, 0]
    samples = [stress[MAIN, s]["growth_null"]["null"]["gini"] for s in SEEDS]
    violin = axis.violinplot(samples, positions=range(3), showextrema=False, showmedians=True)
    for body in violin["bodies"]:
        body.set_facecolor("#839da6")
    for seed in SEEDS:
        row = data["topology"]["by_seed"][seed]
        interval = row["gini_test"]["null_ci95"]
        axis.vlines(seed, *interval, color="#607681", lw=2)
        axis.scatter(seed, row["observed"]["gini"], color=colors[0], marker="D", zorder=5,
                     label="Gradient growth" if seed == 0 else "_nolegend_")
    axis.set(xticks=list(SEEDS), xticklabels=[f"Seed {seed}" for seed in SEEDS],
             ylabel="Joint in-degree Gini", title="Random grow-only null | 4,096 draws per seed")
    axis.legend(fontsize=8)
    axis = grid[1, 1]
    adapt_colors = [colors[i] for i in (1, 0, 4, 5)]
    for (method, label), color in zip(METHOD_NAMES.items(), adapt_colors):
        rows = [r for r in data["adaptation"]["points"] if r["method"] == method]
        axis.scatter([r["old512"] * 100 for r in rows], [r["new512"] * 100 for r in rows], color=color,
                     label=label, alpha=.64, s=22)
    front = sorted(data["adaptation"]["frontier"], key=lambda row: row["old512"])
    axis.step([r["old512"] * 100 for r in front], [r["new512"] * 100 for r in front],
              where="pre", color="#26333a", lw=1.2, ls="--")
    axis.set(xlabel="Old rule at 512 frames (%)", ylabel="New rule at 512 frames (%)",
             title="No-replay adaptation | tested operating points")
    axis.grid(alpha=.22)
    axis.legend(fontsize=8)
    fig.suptitle("Self-generated topology and vehicle event memory v2", fontsize=17, weight="semibold")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def pct(value):
    return f"{100 * value:.2f}%"


def pp(value):
    return f"{100 * value:+.2f}"


def interval(values, formatter):
    return "[" + ", ".join(formatter(x) for x in values) + "]"


def average(items):
    return float(np.mean(items))


def markdown(path, data, raw_stress, root):
    stress, contrast = data["stress"], data["contrast_from_devgrow_ondemand"]
    topo, efficiency, adapt = data["topology"], data["efficiency"], data["adaptation"]
    env = data["environment"]
    lines = [
        "# 自生成拓扑与车辆长时事件记忆 v2",
        "",
        f"在远端 {env['gpu']['name']}（{env['gpu']['memory.total']}）串行完成 6 组 × 3 种子。"
        f"Python {env['python']}，PyTorch {env['torch']}，CUDA {env['cuda']}，驱动 {env['gpu']['driver_version']}。",
        "Python 代码用于离线合成实验。RK3588 的时延、功耗、资源预算、板端基线与验收结论均待实测。",
        "",
        "![长度外推、纯生长零模型及无回放适应](selfgen_memory_v2_results.png)",
        "",
        "## 结论",
        "",
    ]
    focus = [(c, n) for c in CONDITIONS for n in ("512", "1024")]
    for foil in ("devgrow_clock", "mamba_matched", "static_ondemand"):
        cells = [contrast[foil][c][n]["per_query"] for c, n in focus]
        point = contrast[foil]["distributed_1of8"]["1024"]["per_query"]
        wins = sum(r["mean"] > 0 for r in cells)
        robust = sum(min(r["seeds"]) > 0 for r in cells)
        lines.append(f"- 主模型相对 `{foil}` 在 512/1024 步的八项压力条件中领先 {wins}/8 项，"
                     f"其中 {robust}/8 项三个种子均领先。全程分散 1/8、1024 步的差为 {pp(point['mean'])} pp"
                     f"（配对样本区间 {interval(point['conditional_ci95'], pp)}）。")
    capped = data["hard_budget_inference"]
    max_stress = capped["contrasts"]["1024_distributed_1of8"]
    lines.append(f"- 逐帧上限固定为 {capped['hard_macs']:,} 逻辑 MACs 后，1024 步分散单帧的"
                 f"按需组相对时钟组差 {pp(max_stress['devgrow_clock']['mean'])} pp，"
                 f"相对 8,304 MACs 的 Mamba 差 {pp(max_stress['mamba_matched']['mean'])} pp。")
    g, h = (topo["combined"][k] for k in ("gini", "hub_share"))
    extra = average([t["extra_drop"] for t in topo["interventions"]])
    crossing = sum(t["cue_audit"]["directional_crossing"] for t in topo["interventions"])
    both_significant = sum(all(low > 0 for low in t["cue_audit"]["directed_ci95"][0]) and
                           all(low > 0 for low in t["cue_audit"]["within_group_ci95"][0])
                           for t in topo["interventions"])
    lines.append(f"- 纯生长终点联合入度基尼 {g['observed']:.3f}，随机区间 "
                 f"{interval(g['null_ci95'], lambda x: f'{x:.3f}')}（Holm 校正 p={g['p_holm']:.4g}）。自然枢纽占比 "
                 f"{pct(h['observed'])}（校正 p={h['p_holm']:.4g}）。"
                 f"高入度柱相对普通柱额外掉分 {pp(extra)} pp。双分离方向为 {crossing}/3 种子，"
                 f"同时满足预定的配对区间条件为 {both_significant}/3。")
    front = adapt["frontier"]
    protected = [r for r in adapt["points"] if r["method"] == "freetopo_protected_growth" and r["step"] > 0]
    best_protected = max(protected, key=lambda r: r["new512"])
    protected_front = sum(r["method"] == "freetopo_protected_growth" and r["step"] > 0 for r in front)
    lines.append(f"- 保护加生长分支的新规则最高为 {pct(best_protected['new512'])}，当时旧 512 步为 "
                 f"{pct(best_protected['old512'])}，保留其初始水平的 {pct(best_protected['old_relative'])}。"
                 f"全组帕累托前沿有 {protected_front} 个完成更新的保护分支点。")
    plastic_wake = []
    for row in adapt["branches"]:
        if row["method"] == "freetopo_protected_growth" and row["lr"] == .0018:
            counts = row["calibration_valid_wake_count"]
            plastic_wake.append(sum(counts[i] for i in row["plastic_columns"]) / sum(counts))
    lines += [
        "",
        "## 任务与训练协议",
        "",
        "- 8 条独立事件流依次为" + "、".join(STREAMS) + "。每条流从 16 类载荷抽取初值，随机 4 条流发生不同值的覆写。"
        "查询含流 ID 和规则位。答案取最后送达的有效帧。每集无放回抽取 3 个查询，双题用同集的前两题。"
        "独立均匀猜测的单题、双题、三题准确率为 6.25%、0.39%、0.024%。",
        "- 每个逻辑报文有 8 个候选帧，均匀随机无放回保留 1 或 2 个帧。"
        "按报文顺序解决同帧竞争。迟到档让 4 次覆写聚集在末段约 20%。"
        "约 76% 的背景帧带伪流 ID 和伪载荷，另有传感漂移及高斯噪声。有效位对六组可见。"
        "同长度、种子下四种压力条件共享事件值和查询。总序列帧数包含事件与干扰，事件年龄从最后有效帧计到查询。",
        "- 每组每种子 1,536 次 AdamW 更新，每批 24 集，学习率 0.003，梯度裁剪范数 1，权重衰减 0。"
        "前 32 次用 64 步分散双帧，随后混合 64/128 步及四种压力条件。"
        "256/512/1024 步仅用于外推、审计或计时。每个外推格按种子留出 384 集，每集 3 题。"
        "批次 SHA-256 覆盖顺序排列的传感输入、查询、标签与张量形状。适应训练另有独立 SHA-256。",
        "- 正式试验前做了 768 步预跑。写门的初始实现让唤醒柱难以略过同帧的无关有效报文。"
        "正式版用更宽范围的可学习写门，将 Mamba 卷积初始化为近恒等，并给 Transformer 加可训练的有效位注意力偏置。"
        "各组从头训练，最终测试集仅在正式检查点后运行。",
        "- FreeTopo 路由从原始输入、可训练的一步预测残差和上一帧低秩柱间路由信箱产生打分。"
        "信箱由各柱的上一步路由提案经过低秩混合得到，属于独立的路由状态。记忆写入每帧恰选 5 柱。"
        "休眠柱状态逐位保持。唤醒柱使用 Pre-RMSNorm、输入投影旁路及两段仿射扫描，跨柱记忆消息来自上一帧局部状态。"
        "时钟组仅把硬选择切换为固定轮转，训练保留同一套打分与直通梯度。",
        "- 16 柱每柱 20 单元，柱内目标 1,280 个边，柱间目标 64 个边。"
        "32 柱保留每柱宽度，倍增结构预算，路由瓶颈及信箱秩分别从 8/4 调到 7/2 以控制开销。"
        "固定组每个目的行有 4 条入边。生长组每行从 1 边开始，柱间排除自环。"
        "第 96～768 步每隔 96 步分边池做一次全局休眠梯度幅度排序，仅增加掩码，权重与 Adam 矩归零。"
        "第 769～1,536 步冻结拓扑。",
        "- Mamba 为一层带因果深度卷积的 selective SSM 参考实现，使用有界衰减、稳定零阶保持和有效帧写入先验。"
        "Transformer 为一层 Pre-RMSNorm 因果全 KV、SwiGLU、两头可学习相对新近偏置。"
        "两者都使用本实验的 PyTorch 实现。三条查询分别读取同一前缀，各自只能看到自身查询。"
        " [Mamba 原论文](https://arxiv.org/abs/2312.00752) · [Transformer 原论文](https://arxiv.org/abs/1706.03762)",
        "",
        "### 主训练与在线批次标识",
        "",
        "| 种子 | 主训练 SHA-256 | 无回放适应 SHA-256 |",
        "|---|---|---|",
    ]
    for s in map(str, SEEDS):
        lines.append(f"| {s} | `{data['train_sha256'][s]}` | `{data['adapt_sha256'][s]}` |")
    lines += ["", "## 外推与重度丢包", "",
              "表格每格依次给出三种子平均的「逐题 / 双题全对 / 三题全对」。"]
    for c in CONDITIONS:
        lines += ["", f"### {CONDITION_CN[c]}", "",
                  "| 组 | 64 步 | 128 步 | 256 步 | 512 步 | 1,024 步 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for arm in ARMS:
            cells = [" / ".join(pct(stress[arm][c][str(n)][key]["mean"]) for key in METRICS) for n in LENGTHS]
            lines.append(f"| `{arm}` | " + " | ".join(cells) + " |")
    lines += [
        "",
        "### 主模型的配对差",
        "",
        "单位为百分点。CI 在每个种子内以整集为单位配对抽样，再对三个固定种子等权平均。"
        "这些区间覆盖评估样本波动。训练种子的稳定性用每个格子的三个差值判断。",
        "",
        "| 512/1024 压力条件 | 步数 | 相对时钟 | 相对固定接线 | 相对 Mamba（95% CI） | Mamba 差值，种子 0/1/2 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for c, n in focus:
        clock, static, mamba = [contrast[foil][c][n]["per_query"] for foil in FOIL[:3]]
        lines.append(f"| {CONDITION_CN[c]} | {n} | {pp(clock['mean'])} | {pp(static['mean'])} | "
                     f"{pp(mamba['mean'])} {interval(mamba['conditional_ci95'], pp)} | "
                     + " / ".join(map(pp, mamba["seeds"])) + " |")
    lines += ["",
              "v1 的 54.21% 与 80.21% 来自四流、八类压力集。当前八流、十六类协议的绝对值具有不同难度，"
              "本轮的按需收益以同数据的时钟组与 Mamba 组为参照。",
              "", "### 1,024 步内真实事件年龄 ≥512 的逐题准确率", "",
              "| 组 | 分散 1/8 | 分散 2/8 | 迟到 1/8 | 迟到 2/8 |", "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        ages = [stress[arm][c]["1024"]["age_ge_512"] for c in CONDITIONS]
        lines.append(f"| `{arm}` | " + " | ".join(f"{pct(r['per_query'])}（n={r['n']}）" for r in ages) + " |")

    lines += [
        "", "## 活跃预算与 5070 Ti 串行计时", "",
        "参考 MACs 为 512 步的架构等效传感帧成本，包含 FreeTopo 的预测与路由、5 柱投影和平均活边。"
        "实选均值按各帧被唤醒柱的入边重新计数。Transformer 的满 KV 架构按 512 步平均上下文匹配；"
        "全长度成本随上下文变化，实际批量前缀前向省去无后继的传感输出注意力与 FFN。"
        "FreeTopo 前向以 K 个目的列的稠密掩码张量实现，表内逻辑 MACs 与实跑稠密 kernel 开销分别记录。"
        "训练秒为每步 CUDA 事件之和，包含前向、反向、更新和计划内生长。"
        "512 帧推理测 batch=1、三查询、5 次预热与 20 次重复，耗时为同步墙钟。"
        "CUDA 原时延、温度、频率、分配峰值及桌面驱动环境见 JSON。",
        "",
        "| 组 | 参数 | 名义 MACs | 512 实选均值 | 训练 CUDA 秒/种子 | 512 推理 p50 / p95 ms | 训练峰值 MiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        r = efficiency[arm]
        bench = r["bench"]
        p50, p95 = [average([row[f"wall_p{p}_ms"] for row in bench]) for p in (50, 95)]
        count = average([x["mean"] for x in r["logical_512"]])
        lines.append(f"| `{arm}` | {r['parameters']:,} | {r['reference_macs']:,} | {count:,.1f} | "
                     f"{average(r['train_seconds']):.2f} | {p50:.3f} / {p95:.3f} | "
                     f"{max(r['peak_allocated_bytes']) / 2**20:.1f} |")
    p = efficiency["transformer_matched"]["bench"][0]
    was = " / ".join(f"{p['architecture_macs'][str(n)]:,}" for n in LENGTHS)
    deltas = [abs(average([x["mean"] for x in efficiency[a]["logical_512"]]) - efficiency[MAIN]["reference_macs"])
              / efficiency[MAIN]["reference_macs"] for a in ARMS]
    lines += ["",
              f"512 步时各组实选或等效均值距主模型名义预算最远为 {pct(max(deltas))}。"
              f"Transformer 在五个长度的架构平均 MACs 为 {was}，优化后的传感前缀投影为 "
              f"{p['forward_prefix_weighted_macs']:,} MACs/帧，三查询另计全 KV 读取。"
              "主试验按名义预算对齐。按需组优先选择入度较高的柱，实选开销超出名义预算。",
              "", "### 逐帧硬活边预算复评", "",
              f"在冻结检查点上给四个微柱组统一加 {capped['hard_macs']:,} 逻辑 MACs/帧的硬上限。"
              "同一帧保留原 Top-5 与写门。超预算时，从选中柱的跨柱连接及柱内标量边分别保留绝对权重较大的边，"
              "跨柱边计 20 MACs，余量给柱内。静态组预测逐项相同。Mamba 本身为 8,304 MACs/帧。"
              "该复评改动推理使用的边集合，主训练、拓扑干预和持续学习沿用原始检查点。"
              "上限对应逻辑工作量，代码额外执行掩码选择。Transformer 随上下文增加的 MACs 仍单独列示。",
              "",
              "| 条件 | 步数 | 按需逐题 | 时钟逐题 | 固定逐题 | 按需相对时钟 pp | 按需相对 Mamba pp | 按需平均 MACs |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c, n in focus:
        key = f"{n}_{c}"
        cells = capped["scores"][key]
        compare = capped["contrasts"][key]
        avg = average([row["mean"] for row in capped["realized_macs"][key][MAIN]])
        lines.append(f"| {CONDITION_CN[c]} | {n} | {pct(average(cells[MAIN]['per_query']))} | "
                     f"{pct(average(cells['devgrow_clock']['per_query']))} | "
                     f"{pct(average(cells['static_ondemand']['per_query']))} | "
                     f"{pp(compare['devgrow_clock']['mean'])} | {pp(compare['mamba_matched']['mean'])} | {avg:,.1f} |")
    lines += ["", "## 异质入度与因果干预", "",
              "联合入度 = 每柱柱内边数 ÷ 20 + 该柱跨柱入边数。自然枢纽门槛为平均联合入度的 1.5 倍。"
              "每个种子用完全相同的起始掩码、合法候选和 8 次实际加边数，均匀随机纯生长 4,096 次。"
              "95% 区间取随机终点的中央分位数，p 为单侧随机化概率。三种子均值的零模型按独立模拟逐次取均值，"
              "基尼与自然枢纽占比做 Holm 校正。这一零模型检验结构偏离随机生长的程度。",
              "",
              "| 种子 | 基尼 | 随机基尼均值及 95% 区间 | p | 自然枢纽比例 | 随机比例 95% 区间 | p |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for s, row in zip(SEEDS, topo["by_seed"]):
        g0, h0 = row["gini_test"], row["hub_share_test"]
        lines.append(f"| {s} | {g0['observed']:.3f} | {g0['null_mean']:.3f} "
                     f"{interval(g0['null_ci95'], lambda x: f'{x:.3f}')} | {g0['p_upper']:.4g} | "
                     f"{pct(h0['observed'])} | {interval(h0['null_ci95'], pct)} | {h0['p_upper']:.4g} |")
    lines += [
        "",
        "消融冻结路由选择，屏蔽目标柱写入、读出和跨柱状态发送。按入度排名取前四柱，普通组从其余柱中取 6 组同数量对照。"
        "保度打乱对柱内神经元与跨柱分别做双边交换，保持每个节点的入度和出度及每个目的行的已连权重多重集，共 3 次。"
        "逐题掉分在配对的 512 步迟到单帧测试集上计算，正值表示完整模型分数更高。",
        "",
        "| 种子 | 高入度掉分 pp | 普通掉分 pp | 额外掉分及 95% CI | 保度打乱掉分 pp | 改换边比例，柱内 / 跨柱 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s, row in zip(SEEDS, topo["interventions"]):
        switched = row["shuffled"]
        changed = [average([x["changes"][k]["replaced_fraction"] for x in switched]) for k in ("internal", "cross")]
        lines.append(f"| {s} | {pp(row['hub_drop'])} | {pp(row['ordinary_drop'])} | "
                     f"{pp(row['extra_drop'])} {interval(row['extra_ci95'], pp)} | "
                     f"{pp(average([x['drop'] for x in switched]))} | " + " / ".join(map(pct, changed)) + " |")
    lines += [
        "",
        "双分离用主作业区和充电位作为两个线索。先在独立校准集（192 集）按单柱消融的相对损失将高入度四柱分为 2+2，"
        "再用独立留出集（384 集）检查两个定向组间效应与各组自身线索选择性。"
        "成立需两个方向都正，两组都对自身线索更敏感，且各自主要线索有正掉分。"
        "区间标准还要求四个配对 95% 区间下界均大于 0。",
        "",
        "| 种子 | A 组掉分（主作业区 / 充电位） | B 组掉分（主作业区 / 充电位） | 定向组间差及区间 | 交互 95% CI |",
        "|---|---|---|---|---|",
    ]
    route_exp = []
    for s, row in zip(SEEDS, topo["interventions"]):
        cue = row["cue_audit"]
        lo, hi = cue["directed_ci95"]
        cells = [f"{pp(value)} {interval((a,b), pp)}" for value, a, b in zip(cue["directed"], lo, hi)]
        lines.append(f"| {s} | " + " / ".join(map(pp, cue["drop_a"])) + " | " +
                     " / ".join(map(pp, cue["drop_b"])) + " | " + " / ".join(cells) +
                     f" | {interval(cue['interaction_ci95'], pp)} |")
        valid_count = np.asarray(raw_stress[MAIN, s]["stress"]["512_late_1of8"]["route_counts_invalid_valid"][1])
        intersects = len(set(row["hubs"]) & set(np.argsort(-valid_count, kind="stable")[:4]))
        share = valid_count[row["hubs"]].sum() / valid_count.sum()
        route_exp.append((intersects, share))
    lines += [
        "",
        "入度排名前四与有效帧唤醒次数前四的交集为 " + " / ".join(str(r[0]) for r in route_exp) +
        "。入度前四占有效帧唤醒次数的份额为 " + " / ".join(pct(r[1]) for r in route_exp) +
        "（种子 0/1/2）。消融效应可能同时反映频繁使用、读出权重和接线，普通对照匹配柱数。",
        "",
        "## 无回放新规则与旧记忆保留",
        "",
        "规则位切换流 ID 相关的 16 类仿射置换。在线更新只输入新规则标签。旧规则集和新规则集共享 512 步的观测及查询流，"
        "各有独立标签，且与在线训练域分开。另评估 128 步新规则。每分支测试 3 个学习率，"
        "每个分支重置到同一预训练检查点与新 AdamW，最多更新 128 次。帕累托前沿基于三个种子的平均绝对准确率。",
        "",
        "保护分支冻结入度前四柱、路由以及所有与冻结柱相连的跨柱权重。"
        "从其余柱选校准有效报文中最少活跃的 8 柱，开放其状态与读出参数。"
        "第 24、48、72、96 步在可塑柱内部及彼此之间按休眠边梯度纯生长，共加 192 条柱内边和最多 12 条跨柱边。"
        "保护张量在每次完整适应后进行逐位校验。FreeTopo 的读头有规则位控制的可训练残差；"
        "两个序列基线使用输入中的同一规则位。",
        "校准有效帧中可塑柱仅占全部唤醒次数的 "
        + " / ".join(pct(x) for x in plastic_wake) + "（种子 0/1/2）。"
        "冻结的路由让这些柱很少接收有效报文。保护分支的新规则最高分仍低于 6.25% 的均匀猜测水平，"
        "表明这次增加的可塑边没有转化成可用的适应能力。",
        "",
        "| 分支 | 128 步更新、lr=0.0018 的旧 512 | 保留比例 | 新 512 | 新 128 | 新规则最佳点，旧 512 / 新 512 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for method in ADAPT_METHODS:
        points = [r for r in adapt["points"] if r["method"] == method and r["step"] > 0]
        mid = next(r for r in points if r["step"] == 128 and r["lr"] == .0018)
        best = max(points, key=lambda x: x["new512"])
        lines.append(f"| `{method}` | {pct(mid['old512'])} | {pct(mid['old_relative'])} | "
                     f"{pct(mid['new512'])} | {pct(mid['new128'])} | "
                     f"{pct(best['old512'])} / {pct(best['new512'])}（{best['step']} 步，lr={best['lr']:.4f}） |")
    lines += [
        "", "### 全组经验前沿", "",
        "| 分支 | 在线更新步 | 学习率 | 旧 512 | 旧规则相对保留 | 新 512 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for point in sorted(front, key=lambda x: (x["old512"], x["new512"]), reverse=True):
        lines.append(f"| `{point['method']}` | {point['step']} | {point['lr']:.4f} | "
                     f"{pct(point['old512'])} | {pct(point['old_relative'])} | {pct(point['new512'])} |")
    lines += [
        "",
        "## 复现与证据",
        "",
        "- 远端目录 `E:/pioneerd/freetopo/selfgen_memory_v2_20261127`。"
        "使用指定虚拟环境运行以下命令。训练与审计共用文件锁且检查独占 CUDA 训练进程。",
        "",
        "```powershell",
        "$v2python = 'E:/pioneerd/freetopo/.venv/Scripts/python.exe'",
        "& $v2python -m unittest -v test_selfgen_memory_v2.py",
        "& $v2python -u selfgen_memory_v2_study.py --root formal --steps 1536",
        "& $v2python -u selfgen_memory_v2_audit.py --root formal",
        "& $v2python -u selfgen_memory_v2_budget.py",
        "& $v2python -u selfgen_memory_v2_report.py --root formal --out .",
        "```",
        "",
        "- [汇总数据](summary.json) · [学习与评估曲线](curves.csv) · [单测日志](selfgen_memory_v2_tests_final.log) · "
        "[正式训练日志](selfgen_memory_v2_formal.log) · [评估日志](selfgen_memory_v2_audit.log) · "
        "[硬预算复评日志](selfgen_memory_v2_budget.log)。",
        f"- 检查点、每个种子的度统计与配对正确性数组位于 `{root.name}/`。"
        "预跑结果与源快照单独归档。主汇总校验了 18 个训练结果、360 个压力格及 36 条适应轨迹。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("formal"))
    p.add_argument("--out", type=Path, default=Path("."))
    args = p.parse_args()
    train, stress, paired, adapt, train_sha, adapt_sha = read_experiment(args.root)
    tests = Path(__file__).resolve().with_name("selfgen_memory_v2_tests_final.log")
    require(tests.exists() and "Ran 8 tests" in tests.read_text(encoding="utf-8")
            and tests.read_text(encoding="utf-8").rstrip().endswith("OK"), "Unit-test log missing or failed")
    environment = read_json(args.root / "environment.json")
    audit_env = read_json(args.root / "audit" / "audit_environment.json")
    home = Path(__file__).resolve().parent
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(home.glob("selfgen_memory_v2_*.py"))}
    sources["test_selfgen_memory_v2.py"] = hashlib.sha256((home / "test_selfgen_memory_v2.py").read_bytes()).hexdigest()
    for name in ("selfgen_memory_v2_core.py", "selfgen_memory_v2_study.py"):
        require(sources[name] == environment["scripts"][name], f"Training source changed: {name}")
    require(sources["selfgen_memory_v2_audit.py"] == audit_env["source_sha256"], "Audit source changed")
    summary = dict(protocol=dict(
        arms=ARMS, seeds=SEEDS, lengths=LENGTHS, conditions=CONDITIONS, held_out_episodes=EVAL_SIZE,
        training_steps=1536, training_batch=BATCH, null_draws_per_seed=NULL_DRAWS, unit_tests_passed=8,
    ), environment=environment, audit_environment=audit_env, sources_sha256=sources,
        train_sha256=train_sha, adapt_sha256=adapt_sha, stress=aggregate_stress(stress),
        contrast_from_devgrow_ondemand=paired_contrasts(paired), topology=topology(stress),
        efficiency=efficiency_summary(train, stress), adaptation=adaptation_summary(adapt),
        hard_budget_inference=budget_summary(args.root, sources["selfgen_memory_v2_budget.py"], paired))
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "summary.json", summary)
    write_curves(args.out / "curves.csv", train, stress, adapt)
    plot(args.out / "selfgen_memory_v2_results.png", summary, stress)
    markdown(args.out / "README.md", summary, stress, args.root)
    print(f"validated {len(train)} training runs and {len(adapt)} adaptation branches")


if __name__ == "__main__":
    main()
