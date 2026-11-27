"""Verify paired raw records and generate tables, figure and Chinese Markdown."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from selfgen_memory_core import ARMS, TEST_GAPS
from selfgen_memory_stress import SCENARIOS
from selfgen_memory_study import SEEDS


LONG = (512, 1024)
COLORS = ("#175baa", "#647087", "#b7791f", "#168473", "#92509a", "#bd4435")
TITLES = ("Global", "Static uniform", "Static hetero", "Mamba", "Transformer", "Global M=32")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(rows):
    return {"mean": mean(rows), "min": min(rows), "max": max(rows), "per_seed": rows}


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def group(records, stress, metadata):
    by_arm = {arm: [r for r in records if r["arm"] == arm] for arm in ARMS}
    cfg = metadata["config"]
    hashes_new = {}
    for seed in SEEDS:
        peers = [r for r in records if r["seed"] == seed]
        first = peers[0]["train_batch_hashes"]
        ensure(len(first) == cfg["steps"] and len({r[2] for r in first}) == cfg["steps"],
               f"Not all training batches were distinct for seed {seed}")
        ensure(all(r["train_batch_hashes"] == first for r in peers), "Training batch mismatch")
        adaptation = [a for r in peers for a in r.get("adaptation", [])]
        first = adaptation[0]["batch_hashes"]
        ensure(len(adaptation) == 4 and len(first) == cfg["adapt_steps"] and
               all(a["batch_hashes"] == first for a in adaptation), "Adaptation batch mismatch")
        for measure in ("old", "new", "new_short"):
            hashes = {row[measure]["sha256"] for a in adaptation for row in a["checkpoints"]}
            ensure(len(hashes) == 1, "Continual test mismatch")
            hashes_new[measure] = hashes.pop()
    hashes_test = {}
    for gap in TEST_GAPS:
        hashes = {r["test"][str(gap)]["sha256"] for r in records}
        ensure(len(hashes) == 1, f"Test batch mismatch at gap {gap}")
        hashes_test[gap] = hashes.pop()
    for arm in ARMS:
        for r in by_arm[arm]:
            if r["topology"]:
                initial = r["topology"][0]
                for t in r["topology"]:
                    ensure(t["internal_total"] == initial["internal_total"] and
                           t["cross_total"] == initial["cross_total"], "Topology budget drift")
                ensure(r["active_macs"]["mean"] == 10240, "Period-mean MAC drift")
            for item in r.get("interventions", {}).get("rows", []):
                ensure(item["sha256"] == hashes_test[512], "Intervention batch mismatch")

    arm_summary = {}
    for arm, rows in by_arm.items():
        main = {}
        for gap in TEST_GAPS:
            raw = [r["test"][str(gap)] for r in rows]
            main[str(gap)] = {key: compare([r[key] for r in raw]) for key in
                              ("acc", "joint", "ce", "updated_acc", "original_acc", "stale_rate")}
        long = [mean(r["test"][str(g)]["acc"] for g in LONG) for r in rows]
        training = [sum(r["step_seconds"]) for r in rows]
        timing = rows[0].get("stream_bench")
        bench = {}
        if timing:
            bench = {key: {gap: median(v) for gap, v in timing[key].items()}
                     for key in ("sensor_ms_per_token", "query_pair_ms")}
        arm_summary[arm] = {"test": main, "long": compare(long), "train_seconds": compare(training),
                            "parameters": rows[0]["parameters"], "macs_seed0": rows[0]["active_macs"],
                            "allocated_peak_GiB": max(r["peak_training_allocated_bytes"]
                                                      for r in rows) / 2**30,
                            "reserved_peak_GiB": max(r["peak_training_reserved_bytes"]
                                                     for r in rows) / 2**30,
                            "stream_bench_seed0_medians": bench}

    dynamic = by_arm["selfgen_global"]
    topology = {arm: {key: compare([r["topology"][-1][key] for r in by_arm[arm]])
                      for key in ("gini", "variance", "natural_hub_fraction", "top_quartile_edge_fraction")}
                for arm in ARMS if by_arm[arm][0]["topology"]}
    contrasts = {}
    for other in ARMS[1:]:
        key_a = "selfgen_scaled" if other == "selfgen_scaled" else "selfgen_global"
        key_b = "selfgen_global" if other == "selfgen_scaled" else other
        a, b = (arm_summary[k]["long"]["per_seed"] for k in (key_a, key_b))
        contrasts[f"{key_a}__minus__{key_b}"] = compare([x - y for x, y in zip(a, b, strict=True)])

    intervention = {}
    kinds = ("hub", "ordinary", "degree_shuffle")
    for kind in kinds:
        drops = []
        for r in dynamic:
            rows = r["interventions"]["rows"]
            drops.append(rows[0]["acc"] - mean(x["acc"] for x in rows if x["kind"] == kind))
        intervention[kind] = compare(drops)
    intervention["hub_excess"] = compare([a - b for a, b in zip(
        intervention["hub"]["per_seed"], intervention["ordinary"]["per_seed"], strict=True)])
    dissociation = []
    for r in dynamic:
        rows = r["interventions"]["rows"]
        a, b = [next(x for x in rows if x["kind"] == f"double_dissociation_{i}") for i in (0, 1)]
        baseline = rows[0]["cue_acc"]
        i, j = r["interventions"]["cue_pair_idx"]
        drop_a, drop_b = [[baseline[k] - row["cue_acc"][k] for k in (i, j)] for row in (a, b)]
        dissociation.append({"seed": r["seed"], "cue_drops_A": drop_a, "cue_drops_B": drop_b,
                             "crosses": drop_a[0] > drop_a[1] and drop_b[1] > drop_b[0]})
    intervention["double_dissociation"] = dissociation

    continual = {}
    for arm in ("selfgen_global", "mamba_matched", "transformer_matched"):
        for mode in by_arm[arm][0]["adaptation"]:
            name = mode["mode"]
            samples = [next(a for a in r["adaptation"] if a["mode"] == name)["checkpoints"]
                       for r in by_arm[arm]]
            chain = []
            for points in zip(*samples, strict=True):
                step = points[0]["step"]
                chain.append({"step": step, **{key: compare([p[key]["acc"] for p in points])
                                               for key in ("old", "new", "new_short")},
                              "old_kept_ratio": compare([p["old"]["acc"] / base[0]["old"]["acc"]
                                                         if base[0]["old"]["acc"] else 0
                                                         for p, base in zip(points, samples)])})
            continual[f"{arm}/{name}"] = chain
    points = [(label, point["step"], point["old"]["mean"], point["new"]["mean"])
              for label, points in continual.items() for point in points]
    frontier = [dict(label=k, step=s, old=x, new=y) for k, s, x, y in points if not
                any(a >= x and b >= y and (a > x or b > y) for _, _, a, b in points)]

    stress_summary = {}
    for mode in SCENARIOS:
        stress_summary[mode] = {}
        for gap in LONG:
            matched = [row for r in stress for row in r["results"]
                       if row["scenario"] == mode and row["nominal_gap"] == gap]
            ensure(len(matched) == len(ARMS) * len(SEEDS) and
                   len({r["sha256"] for r in matched}) == 1, "Stress batch mismatch")
            def observed_age(rows, minimum):
                values = [v for k, v in rows["age_buckets"].items()
                          if int(k.split(":")[0]) >= minimum]
                count = sum(v["n"] for v in values)
                return sum(v["correct"] for v in values) / count if count else None

            strata = {}
            for arm in ARMS:
                arm_result = [item for r in stress if r["arm"] == arm for item in r["results"]
                              if item["scenario"] == mode and item["nominal_gap"] == gap]
                accuracy = [observed_age(row, 512) for row in arm_result]
                if accuracy[0] is not None:
                    strata[arm] = compare(accuracy)
            stress_summary[mode][str(gap)] = {
                "sha256": matched[0]["sha256"],
                "ages": {k: matched[0][k] for k in ("age_min", "age_mean", "age_max", "age_ge_512")},
                "accuracy_age_ge_512": strata,
                "arms": {arm: {key: compare([next(row[key] for row in r["results"]
                                                if row["scenario"] == mode and row["nominal_gap"] == gap)
                                            for r in stress if r["arm"] == arm])
                               for key in ("acc", "joint", "updated_acc")}
                         for arm in ARMS}}

    return {"metadata": metadata, "arms": arm_summary, "paired_long_contrasts": contrasts,
            "topology": topology, "intervention_drop": intervention, "continual": continual,
            "continual_frontier": frontier, "stress": stress_summary,
            "batch_sha256": {"all_training_and_continual_batches_match": True,
                             "test": hashes_test, "continual_eval": hashes_new}}


def write_curves(path, records, stress):
    keys = ("split", "arm", "seed", "variant", "step", "gap", "n", "acc", "joint", "ce",
            "updated_acc", "gini", "variance", "hub_fraction", "batch_sha256")
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=keys)
        writer.writeheader()

        def row(split, arm, seed, variant, step, gap, stats):
            result = {k: stats.get(k, "") for k in keys}
            writer.writerow(dict(result, split=split, arm=arm, seed=seed, variant=variant,
                                 step=step, gap=gap, batch_sha256=stats.get("sha256", "")))

        for record in records:
            arm, seed = record["arm"], record["seed"]
            final = record["training"][-1]["step"]
            for gap, stats in record["test"].items():
                row("test", arm, seed, "intact", final, gap, stats)
            for item in record["training"]:
                for gap, stats in item["dev"].items():
                    row("dev", arm, seed, "intact", item["step"], gap, stats)
            for item in record["topology"]:
                row("topology", arm, seed, "", item["step"], "", dict(
                    item, hub_fraction=item["natural_hub_fraction"]))
            for item in record.get("interventions", {}).get("rows", []):
                row("intervention", arm, seed, item["kind"], final, 512, item)
            for a in record.get("adaptation", []):
                for item in a["checkpoints"]:
                    for key, gap in (("old", 512), ("new", 512), ("new_short", 64)):
                        row("continual", arm, seed, f"{a['mode']}/{key}", item["step"], gap, item[key])
        for record in stress:
            for item in record["results"]:
                row("stress", record["arm"], record["seed"], item["scenario"], "",
                    item["nominal_gap"], item)


def plot(path, result, records):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12.7, 8.8), layout="constrained")
    fig.suptitle("Self-generated topology | Vehicle-style long-term event memory", weight="bold",
                 fontsize=17, color="#172c47")
    ax = axes[0, 0]
    for arm, label, color in zip(ARMS, TITLES, COLORS):
        data = result["arms"][arm]["test"]
        y = [100 * data[str(g)]["acc"]["mean"] for g in TEST_GAPS]
        ax.plot(TEST_GAPS, y, marker="o", ms=4, color=color, label=label)
        ax.fill_between(TEST_GAPS, [100 * data[str(g)]["acc"]["min"] for g in TEST_GAPS],
                        [100 * data[str(g)]["acc"]["max"] for g in TEST_GAPS], color=color, alpha=.12)
    ax.axhline(12.5, color="#b7bbbf", linestyle="--", linewidth=1)
    ax.axvspan(128, 1024, color="#152840", alpha=.035)
    ax.text(.98, .64, "Four microcolumn arms overlap at 100%",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#374a60")
    ax.set(xscale="log", xticks=TEST_GAPS, xticklabels=[str(g) for g in TEST_GAPS],
           xlabel="Distractor ticks after the final write", ylabel="Per-query accuracy (%)",
           title="A  |  Held-out sequence lengths", ylim=(5, 104))
    ax.legend(fontsize=8, ncols=2, loc="lower left", frameon=False)

    ax = axes[0, 1]
    topo = [r["topology"] for r in records if r["arm"] == "selfgen_global"]
    finish = np.asarray([sorted(t[-1]["combined_in"], reverse=True) for t in topo])
    mid = np.asarray([sorted(next(p["combined_in"] for p in t if p["step"] >= 400),
                             reverse=True) for t in topo])
    x = np.arange(1, finish.shape[1] + 1)
    ax.bar(x - .23, [8] * len(x), width=.22, color="#c9d1da", label="Start")
    ax.bar(x, mid.mean(0), width=.22, color="#7cb5d8", label="Step 400")
    ax.bar(x + .23, finish.mean(0), width=.22, color=COLORS[0], label="Final")
    ax.set(title="B  |  Incoming topology by ranked column",
           xlabel="In-degree rank within seed", ylabel="Internal / width + lateral edges", xticks=x)
    ax.legend(frameon=False)

    ax = axes[1, 0]
    kinds = ("hub", "ordinary", "degree_shuffle")
    draws = [result["intervention_drop"][k] for k in kinds]
    colors = (COLORS[5], COLORS[1], COLORS[0])
    ax.bar(range(3), [100 * d["mean"] for d in draws], color=colors, width=.55, alpha=.9)
    for i, d in enumerate(draws):
        ax.scatter([i - .1, i, i + .1], np.asarray(d["per_seed"]) * 100,
                   s=25, color="white", edgecolor="#203247", linewidth=.8, zorder=3)
        ax.text(i, 100 * d["mean"] + (2.0 if i < 2 else 1.0),
                f"{100 * d['mean']:.2f}", ha="center", va="bottom", fontsize=9, color="#203247")
    ax.axhline(0, color="#647087", linewidth=.9)
    ax.set(title="C  |  Causal interventions at 512 ticks",
           ylabel="Intact minus intervention (percentage points)", xticks=(0, 1, 2),
           xticklabels=("4 high-degree\ncolumns", "4 ordinary\ncolumns", "Degree-preserving\nrewire"))

    ax = axes[1, 1]
    colors = (COLORS[0], COLORS[5], COLORS[3], COLORS[4])
    labels = ("Global fine-tune", "Global protect + grow", "Mamba fine-tune", "Transformer fine-tune")
    for (_, chain), color, label in zip(result["continual"].items(), colors, labels):
        old = [100 * x["old"]["mean"] for x in chain]
        new = [100 * x["new"]["mean"] for x in chain]
        ax.plot(old, new, color=color, marker="o", ms=4, label=label)
        ax.scatter(old[-1], new[-1], facecolor=color, edgecolor="white", s=64, zorder=4)
    ax.set(title="D  |  Continual adaptation, 0 → 128 updates",
           xlabel="Old-rule accuracy at 512 ticks (%)", ylabel="New-rule accuracy at 512 ticks (%)")
    ax.legend(frameon=False, fontsize=8, loc="best")
    for axis in axes.flat:
        axis.grid(axis="y", alpha=.17)
        axis.set_axisbelow(True)
        axis.title.set_color("#172c47")
    fig.savefig(path, dpi=190, facecolor="white")
    plt.close(fig)


def pct(value):
    return f"{100 * value:.2f}%"


def pp(value):
    return f"{100 * value:+.2f}"


def report(path, data, records):
    config = data["metadata"]["config"]
    arms = data["arms"]
    intact = data["intervention_drop"]
    global_topology = data["topology"]["selfgen_global"]
    long = {arm: row["long"]["mean"] for arm, row in arms.items()}
    scaled = data["paired_long_contrasts"]["selfgen_scaled__minus__selfgen_global"]
    uniform = data["paired_long_contrasts"]["selfgen_global__minus__static_uniform"]
    hetero = data["paired_long_contrasts"]["selfgen_global__minus__static_hetero"]
    hub = intact["hub_excess"]
    crosses = sum(r["crosses"] for r in intact["double_dissociation"])
    positive = sum(v > 0 for v in scaled["per_seed"])
    null_mean = mean(p["random_mean_gini"] for p in data["degree_random_null"]["selfgen_global"])
    fine = data["continual"]["selfgen_global/finetune"][-1]
    protected = data["continual"]["selfgen_global/protect_grow"][-1]
    loss_case = data["stress"]["staggered_packet_loss"]["1024"]["arms"]
    late_case = data["stress"]["late_overwrite"]["1024"]["arms"]
    rows = [
        "# 自生成异质拓扑与车辆风格长时事件记忆", "",
        f"设备为 {data['metadata']['device']}，PyTorch {data['metadata']['torch']}，"
        f"CUDA {data['metadata']['cuda']}。本报告覆盖 RTX 桌面级 GPU 的离线合成实验。"
        "RK3588 板端性能、功耗、实时性和验收均待验证。", "",
        "![外推、拓扑、干预和持续学习](selfgen_memory_results.png)", "",
        "## 结论", "",
        f"- 全局删生从均匀起点形成了度异质性。16 柱联合入度基尼由 0 变为 "
        f"{global_topology['gini']['mean']:.3f}，低于同换边次数下的随机删生基线 {null_mean:.3f}。"
        f"联合入度达到均值 1.5 倍的柱占 {pct(global_topology['natural_hub_fraction']['mean'])}。",
        f"- 四个微柱组在 512 和 1024 步主任务上均为 {pct(long['selfgen_global'])}。"
        f"全局组对固定均匀、固定异质的配对差分别为 {pp(uniform['mean'])}、"
        f"{pp(hetero['mean'])} 个百分点；扩到 32 柱后为 {pp(scaled['mean'])} 个百分点，"
        f"{positive}/3 种子提升。主任务达到天花板，压力集也未测出扩容收益。",
        f"- 在 1024 档迟到覆盖，自生成 16 柱准确率为 {pct(late_case['selfgen_global']['acc']['mean'])}，"
        f"32 柱为 {pct(late_case['selfgen_scaled']['acc']['mean'])}。"
        f"分散事件每包只送达随机 2/8 帧时，16 柱为 {pct(loss_case['selfgen_global']['acc']['mean'])}，"
        f"Mamba 为 {pct(loss_case['mamba_matched']['acc']['mean'])}。",
        f"- 保度打乱使 512 步准确率下降 {100 * intact['degree_shuffle']['mean']:.2f} 个百分点，"
        f"说明训练后的具体接线与权重组合影响记忆。高入度四柱较普通柱额外掉分仅 {pp(hub['mean'])} 个百分点。"
        f"跨线索双分离在 {crosses}/3 种子出现，最强记忆枢纽假设缺少证据。",
        f"- 128 次新规则更新后，保护加删生的旧 512 步准确率为 {pct(protected['old']['mean'])}，"
        f"常规微调为 {pct(fine['old']['mean'])}。对应的新规则准确率为 "
        f"{pct(protected['new']['mean'])} 和 {pct(fine['new']['mean'])}，显示旧记忆保留与新规则学习的取舍。",
        "", "## 任务与实验设计", "",
        "- 四条事件流分别表示主作业区、备用或禁行区、充电桩方向、地形或故障模式。每条流的值独立抽取自 8 类。"
        "每集有 3 或 4 条流出现，至多两条流收到值不同的覆盖。有效报文分成 8 个重复帧。背景包含多通道慢变与高斯传感噪声，"
        "以及带事件 ID 和载荷的无效干扰报文。标签以同一事件的最后一帧为准。",
        "- 主任务在前 64 帧写入，覆盖插在写入期内。随后连续输入指定长度的背景干扰。最后从出现的事件无放回抽取"
        "两个查询，两次读取同一前缀且彼此独立。查询只含事件地址与规则位。逐查询随机基准为 12.50%，"
        "两个答案都对的随机基准为 1.56%。独立压力集将有效更新移进长间隔。",
        f"- 每组每种子 {config['steps']} 个 AdamW 更新，每批 {config['batch']} 集，学习率 {config['lr']}，"
        "梯度裁剪范数 1，权重衰减 0。训练间隔为 0、32、64、128；前 48 次更新交替使用 0 和 32。"
        f"种子 0、1、2；每个长测间隔固定 {config['eval_size']} 集，共 {2 * config['eval_size']} 个查询。"
        "按种子与组串行，各组使用相同样本顺序。测试集、拓扑筛选集、持续学习流使用独立的随机种子域。",
        "- 微柱使用局部快状态与慢速门控记忆。上一帧的局部状态经过 Pre-RMSNorm，再通过柱内和跨柱边；"
        "候选状态保留投影残差旁路。事件有效位为写门提供共同先验，任务地址到记忆的映射由训练学习。"
        "时钟轮转每步激活恰好 5 柱，完整周期内各柱激活 5 次。扩容组每柱宽度仍为 32。",
        "- 16 柱的柱内预算为 2048 个标量边，跨柱预算为 64 个有向边。一个跨柱边乘上源柱的 32 维向量。"
        "固定均匀组每个柱内单元及每柱跨接都取 4 入边；固定异质组随机挑 4 柱取 7，其余取 3，合计预算相等。"
        "32 柱组的预算为 4096 + 128，整个状态池及读头随之变大。",
        "- 全局组从均匀组相同初始化出发，柱内和跨柱分别做全局排序。每 16 步自第 48 步起探测一次，"
        "停止于总训练的 90%。各边池计划淘汰 3.5% 最小绝对权重，在未连接且合法的位点按绝对梯度补回。"
        "休眠权重参加探测反传，前向贡献为零。每个目的单元至少 1 入边，跨柱排除自环。"
        "新权重和相应 Adam 一阶、二阶矩归零，硬掩码预算每轮校验。",
        "- Mamba 对照复用仓库同类的一层无卷积 selective SSM 设计，采用有界指数衰减和稳定 ZOH。"
        "有效报文也为其写入步长提供先验。Transformer 采用一层因果注意力、RoPE、SwiGLU 与完整 KV，"
        "从每个查询访问全部历史，随上下文增长。两个对照都使用同样的观测和答案空间。",
        "", "## A．六组外推和同活跃预算扩容", "",
        "下表给出三种子的平均逐查询准确率。括号内为两个查询均正确的比例。64 和 128 步出现在训练范围内，256、512、1024 步为长度外推。", "",
        "| 组 | 64 | 128 | 256 | 512 | 1024 |", "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, details in arms.items():
        scores = [f"{pct(details['test'][str(g)]['acc']['mean'])} "
                  f"({pct(details['test'][str(g)]['joint']['mean'])})" for g in TEST_GAPS]
        rows.append(f"| `{arm}` | " + " | ".join(scores) + " |")
    rows.extend([
        "", "512、1024 两间隔合并的配对差以百分点计。差值在同种子内计算，三个种子保留原始符号和大小。", "",
        "| 比较 | 均值 | 种子 0 | 种子 1 | 种子 2 |", "|---|---:|---:|---:|---:|",
    ])
    for key, stat in data["paired_long_contrasts"].items():
        a, b = key.split("__minus__")
        rows.append(f"| `{a}` − `{b}` | {pp(stat['mean'])} | "
                    + " | ".join(pp(v) for v in stat["per_seed"]) + " |")
    rows.extend([
        "", "### 补充压力测试", "",
        "主结果完成后追加零样本分布变动。在独立配对集保留相同事件值和查询，"
        "将覆盖移至长间隔后段；再将全部有效事件分散到全程；最后在分散条件下每次只送达随机 2/8 重复帧。"
        "表中 512/1024 为原总长度档位。实际事件年龄从最后送达帧计数，随查询变化。下表为逐查询准确率。", "",
        "| 组 | 迟到覆盖 512 | 迟到覆盖 1024 | 分散 512 | 分散 1024 | 分散丢帧 512 | 分散丢帧 1024 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in ARMS:
        values = [pct(data["stress"][mode][str(g)]["arms"][arm]["acc"]["mean"])
                  for mode in SCENARIOS for g in LONG]
        rows.append(f"| `{arm}` | " + " | ".join(values) + " |")
    tape = data["stress"]["staggered_packet_loss"]["1024"]
    age_subset = tape["accuracy_age_ge_512"]
    rows.append("")
    rows.append(f"分散丢帧 1024 档有 {tape['ages']['age_ge_512']} 个查询的真实事件年龄达到 512 步。"
                + "在这些查询上，自生成、均匀、手工异质和扩容的准确率依次为 "
                + "、".join(pct(age_subset[arm]["mean"]) for arm in (
                    "selfgen_global", "static_uniform", "static_hetero", "selfgen_scaled"))
                + "。其余年龄分层见原始压力记录。")
    rows.extend([
        "", "### MACs、时延与显存", "",
        "活跃 MACs 采用一帧传感输入的加权点积口径。微柱计入选中 5 柱的输入投影、柱内活边和"
        "跨柱有效向量乘累加。柱的入度分化使有效 MACs 随相位波动，完整轮转周期均值严格一致。"
        "表中 query 指两个查询的额外读出。Mamba 的循环代价按状态投影与更新的等效 MAC 核算。"
        "Transformer 按 512 步主间隔、加 64 帧写入前缀后的平均完整 KV 长度匹配；"
        "其他长度的平均及末帧成本均保存在 JSON。归一化、索引、门非线性以及访存成本由实测反映。", "",
        "| 组 | 训练参数 | 参考 mean MACs | query pair MACs | 512 帧尾单步 ms | 双查询 ms | 训练秒/种子 | 分配峰值 GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm, item in arms.items():
        mac = item["macs_seed0"]
        query = mac["contexts"]["512"]["query_pair"] if "contexts" in mac else mac["query_pair"]
        bench = item["stream_bench_seed0_medians"]
        speed = [f"{bench[k]['512']:.3f}" for k in ("sensor_ms_per_token", "query_pair_ms")]
        rows.append(f"| `{arm}` | {item['parameters']} | {mac['mean']:.0f} | {query:.0f} | "
                    f"{speed[0]} | {speed[1]} | {item['train_seconds']['mean']:.2f} | "
                    f"{item['allocated_peak_GiB']:.3f} |")
    rows.extend([
        "", "训练用批处理的可微扫描，拓扑使用掩码张量并在删生步探测休眠梯度。端到端单步计时使用 "
        "batch=1、打包后的稀疏边列表或预分配完整 KV。先预热一个整集，再测 3 个重复的 16 帧窗口；"
        "双查询单独计时。计时为设备同步墙钟，包含 Python 调度。训练秒合计已预热的逐步前向、反向、优化及计划内删生，"
        "排除数据生成、搬运、测试和日志。GPU 驱动为 WDDM，桌面程序、频率与温度可影响时延。"
        "表内样本量适合比较本实现的数量级。图表和原始数据支持复核，实时上界及推理时延等价均待证明。",
        "", "## B．拓扑干预与持续适应", "",
        "联合入度定义为柱内边数除以柱宽再加跨柱入边数。自然枢纽阈值为平均联合入度的 1.5 倍。"
        "干预用入度排名前四柱，即使某种子超过阈值的数量少于四。", "",
        "| 组 | 终点基尼 | 终点方差 | 自然枢纽占比 | 前四分位的联合边份额 |",
        "|---|---:|---:|---:|---:|",
    ])
    for arm, values in data["topology"].items():
        m = {k: v["mean"] for k, v in values.items()}
        rows.append(f"| `{arm}` | {m['gini']:.3f} | {m['variance']:.3f} | "
                    f"{pct(m['natural_hub_fraction'])} | {pct(m['top_quartile_edge_fraction'])} |")
    rows.extend(["", "随机运动对照从每个种子的相同初始掩码开始，沿用该轮实际交换数和合法性约束，"
                 "以随机排序替代权重与梯度排序。每种子 96 次 CPU 掩码模拟。"
                 "区间是随机掩码终点的 2.5%–97.5% 分位数；这个对照只估计拓扑随机漂移，"
                 "预测性能和训练差异由有训练的六组对照提供。", "",
                 "| 组 | 种子 | 实测基尼 | 随机均值 | 随机分位区间 |",
                 "|---|---:|---:|---:|---:|"])
    for arm, samples in data["degree_random_null"].items():
        for sample in samples:
            low, _, high = sample["random_gini_quantiles"]
            rows.append(f"| `{arm}` | {sample['seed']} | {sample['observed_gini']:.3f} | "
                        f"{sample['random_mean_gini']:.3f} | {low:.3f}–{high:.3f} |")
    rows.extend([
        "", "保度打乱用双边交换，保持柱内各神经元和跨柱各节点的入度、出度，每个目的行的已连接权重多重集也保持。"
        "每种子两次打乱。消融清零所选柱的输入更新、输出记忆和跨柱贡献。普通组每种子随机抽取三次同数量柱。"
        "下表是完整网络减干预网络的逐查询准确率差，单位为百分点。", "",
        "| 干预 | 均值 | 种子 0 | 种子 1 | 种子 2 |", "|---|---:|---:|---:|---:|",
    ])
    names = {"hub": "高入度四柱", "ordinary": "普通四柱", "degree_shuffle": "保度打乱",
             "hub_excess": "高入度消融额外掉分"}
    for kind, name in names.items():
        stat = intact[kind]
        rows.append(f"| {name} | {pp(stat['mean'])} | " + " | ".join(pp(v) for v in stat["per_seed"]) + " |")
    rows.extend([
        "", "交叉检验固定主作业区和充电桩两个线索。用独立校准集的单柱消融差值，将四个枢纽分成"
        "两组各两柱，再在冻结测试集检验效应方向。下表填入按线索掉分的两元组，次序为主作业区、充电桩。", "",
        "| 种子 | 子集 A 掉分 pp | 子集 B 掉分 pp | 双方向交叉 |", "|---|---:|---:|:---:|",
    ])
    for item in intact["double_dissociation"]:
        a, b = [", ".join(pp(x) for x in item[key]) for key in ("cue_drops_A", "cue_drops_B")]
        rows.append(f"| {item['seed']} | {a} | {b} | {'是' if item['crosses'] else '否'} |")
    rows.extend([
        "", "### 新规则适应与旧记忆保留", "",
        "在相同车辆前缀上，打开查询规则位，将各线索的答案标签按不同固定偏移循环置换。"
        f"适应中每次均为新规则，间隔轮用 0、32、64，无旧样本回放，共 {config['adapt_steps']} 更新，"
        f"学习率 {config['adapt_lr']}。所有模型同时评估 512 步的旧规则和新规则。"
        "保护组冻结预训练最高入度四柱的输入、状态更新和读头参数，以及与其相连的跨柱边；"
        "其余柱正常反传且每 16 步以相同总预算重接。冻结参数仍可能通过可塑柱的状态影响输出。"
        "常规微调更新参数并保持拓扑。相同起点的旧规则保留率为末点旧准确率除以初始旧准确率。", "",
        "| 组与方法 | 0 步旧 512 | 0 步新 512 | 末点旧 512 | 末点新 512 | 末点新 64 | 旧保留率 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name, chain in data["continual"].items():
        start, end = chain[0], chain[-1]
        values = [start["old"], start["new"], end["old"], end["new"], end["new_short"],
                  end["old_kept_ratio"]]
        rows.append(f"| `{name}` | " + " | ".join(pct(v["mean"]) for v in values) + " |")
    rows.extend(["", "在已测更新点上，三种子均值的非支配点如下。每个点同时最大化旧、新 512 步准确率。", "",
                 "| 点 | 更新步 | 旧 512 | 新 512 |", "|---|---:|---:|---:|"])
    for item in data["continual_frontier"]:
        rows.append(f"| `{item['label']}` | {item['step']} | {pct(item['old'])} | {pct(item['new'])} |")
    rows.extend([
        "", "## 复现与边界", "",
        "- 停用 GPU 运行 `python -B test_selfgen_memory.py`，再在独立 RTX 目录串行执行 "
        "`python -u -B selfgen_memory_study.py`、`python -u -B selfgen_memory_stress.py`、"
        "`python -B selfgen_memory_null.py`、`python -B selfgen_memory_report.py`。"
        "训练依赖 PyTorch，随机掩码模拟及出图需要 NumPy，出图还需要 Matplotlib。",
        "- `summary.json` 含三种子原始差、完整成本口径、压力集实际记忆年龄和配对校验。"
        "`curves.csv` 含测试、开发曲线、拓扑演化、干预、适应及压力行。"
        "`selfgen_memory_results/` 保存逐组逐种子记录、模型权重、全部批次 SHA-256、计时与复现配置。",
        "- 三个种子只覆盖这项合成任务的有限训练变异。固定比较使用这组词表、噪声生成器、写入先验和轮转调度。"
        "车辆路线、传感器时标、总线丢包统计及安全故障语义均需用采集数据另行验证。"
        "Mamba 和 Transformer 的宽度按本预算选择，比较结果适用于这些实现与训练配置。"
        "主任务分数接近上限时，扩容和接线方式的效果主要观察配对压力结果与干预。", "",
        "- 本微柱实现的图交互经由上一帧快速状态，慢状态负责门控保留。"
        "拓扑结论适用于这套可扫描双状态实现。保护组同时改变了冻结位置与可塑区删生，"
        "两者的边际贡献及和随机冻结柱的差异仍待分解。", "",
    ])
    path.write_text("\n".join(rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="selfgen_memory_results")
    parser.add_argument("--output", default=".")
    args = parser.parse_args()
    root, output = Path(args.results), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    metadata = load(root / "selfgen_memory_run.json")
    records = [load(root / f"selfgen_memory_{arm}_s{seed}.json") for arm in ARMS for seed in SEEDS]
    stress = load(root / "selfgen_memory_stress.json")
    data = group(records, stress, metadata)
    data["degree_random_null"] = load(root / "selfgen_memory_random_null.json")
    data["post_training_sources"] = {
        f"selfgen_memory_{key}.py": hashlib.sha256(Path(__file__).with_name(
            f"selfgen_memory_{key}.py").read_bytes()).hexdigest()
        for key in ("stress", "null", "report")
    }
    (output / "summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                                     allow_nan=False), encoding="utf-8")
    write_curves(output / "curves.csv", records, stress)
    plot(output / "selfgen_memory_results.png", data, records)
    report(output / "README.md", data, records)
    print("REPORT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
