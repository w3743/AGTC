"""Validate the complete v3 evidence and render JSON, CSV, PNG and Chinese README."""

import argparse
import csv
import hashlib
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).with_name("selfgen_memory_v3_mplcache")))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from selfgen_memory_v3_core import (
    ADAPT_HASHES, BASELINES, FORMAL_ARMS, MAX_MACS, TRAIN_HASHES, V2, route_statistics,
)
from selfgen_memory_v2_core import CONDITIONS, LENGTHS, STREAMS, domain_seed
from selfgen_memory_v2_audit import ADAPT_RATES, ADAPT_STEPS, EVAL_SIZE
from selfgen_memory_v3_audit import METHODS, read_json
from selfgen_memory_v3_study import BATCH, SEEDS, STEPS, write_json

ARMS = FORMAL_ARMS
COL_ARMS = tuple(arm for arm in ARMS if arm != "mamba_matched")
CASES = tuple(f"{length}_{cond}" for length in LENGTHS for cond in CONDITIONS)
LONG = tuple(key for key in CASES if key.startswith(("512_", "1024_")))
ACCURACY = ("per_query", "pair", "triple")
ROUTE = ("marginal_bits", "conditional_stream_bits", "mi_stream_bits", "top4_share", "effective_columns")
LABELS = {
    "v2_collapse_base": "v2 塌缩", "naive_balance": "朴素均衡", "mi_homeo_k5": "MI + 稳态 K=5",
    "mi_homeo_k2_wide": "MI + 稳态 K=2 d=40", "mamba_matched": "Mamba",
    "shared_unbalanced_k5": "共用底座无均衡 K=5",
}
COND_LABELS = dict(zip(CONDITIONS, ("分散 1/8", "分散 2/8", "迟到 1/8", "迟到 2/8")))
ADAPT_LABELS = {
    "v2_frozen_route": "v2 冻结路由", "mi_k5_rule_route": "K5 预知规则路由",
    "mi_k2_rule_route": "K2 预知规则路由", "mi_k2_frozen_route": "K2 冻结路由",
    "mamba_full": "Mamba 全量", "mamba_rule_context": "Mamba 预知规则",
    "mi_k2_late_map": "K2 查询时重映射", "mamba_late_map": "Mamba 查询时重映射",
}
COLORS = dict(zip(ARMS, ("#9c748e", "#d58c44", "#287e8c", "#07834e", "#405cb0", "#838d9e")))


def mean(values):
    return float(np.mean(list(values)))


def require(check, message):
    if not check:
        raise RuntimeError(message)


def outcomes(bits):
    return np.column_stack((bits.mean(1), bits[:, :2].all(1), bits.all(1))).astype(float)


def paired_by_seed(left, right, key, draw=2000):
    diff = [outcomes(a) - outcomes(b) for a, b in zip(left, right)]
    draws = []
    for seed, d in zip(SEEDS, diff):
        rng = np.random.default_rng(domain_seed("v3_paired_ci", seed, key))
        draws.append(d[rng.integers(len(d), size=(draw, len(d)))].mean(1))
    return dict(seed=[d.mean(0).tolist() for d in diff],
                mean=np.stack(diff).mean((0, 1)).tolist(),
                episode_ci95=np.percentile(np.mean(draws, axis=0), [2.5, 97.5], axis=0).tolist())


def holm(tests):
    largest = 0.
    ranked = sorted(tests, key=lambda entry: entry["p_upper"])
    for place, entry in enumerate(ranked):
        largest = max(largest, (len(ranked) - place) * entry["p_upper"])
        entry["p_holm"] = min(1., largest)


def nondominated(points):
    return [p for p in points if not any(
        q["old512"] >= p["old512"] and q["new512"] >= p["new512"]
        and (q["old512"] > p["old512"] or q["new512"] > p["new512"]) for q in points
    )]


def read_all(run):
    root = run / "formal"
    audit = root / "audit"
    train, stress, bits = {}, {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}_seed{seed}"
            tr = train[arm, seed] = read_json(root / f"{key}_train.json")
            st = stress[arm, seed] = read_json(audit / f"{key}_stress.json")
            require((tr["steps"], tr["batch_size"], tr["train_sha256"]) == (STEPS, BATCH, TRAIN_HASHES[seed]),
                    f"Train protocol mismatch: {key}")
            require((st["arm"], st["seed"]) == (arm, seed), f"Incorrect stress record key: {key}")
            if arm in COL_ARMS:
                require(len(tr["growth"]) == 8 and tr["growth"][-1]["step"] == STEPS // 2 and
                        tr["growth"][-1]["budgets"] == {name: 4*n for name, n in tr["initial_edges"].items()},
                        f"Growth schedule mismatch: {key}")
            with np.load(audit / f"{key}_paired.npz") as archive:
                bits[arm, seed] = {case: archive[case] for case in archive.files}
            for case in CASES:
                row = st["stress"][case]
                array = bits[arm, seed][case]
                require(array.shape == (EVAL_SIZE, 3) and int(array.sum()) == row["correct"],
                        f"Incorrect paired outcomes: {key}/{case}")
                require(row["sha256"] == stress[ARMS[0], seed]["stress"][case]["sha256"],
                        f"Stress samples differ: {key}/{case}")
                if arm not in BASELINES:
                    require(row["logical_macs"]["max"] <= tr["upper_macs"] <= MAX_MACS,
                            f"MAC cap violated: {key}/{case}")
    adaptations = {}
    for method in METHODS:
        for seed in SEEDS:
            for lr in ADAPT_RATES:
                name = f"{method}_seed{seed}_lr{lr:.4f}"
                record = read_json(audit / f"{name}.json")
                require(record["train_sha256"] == ADAPT_HASHES[seed], f"Adapt protocol mismatch: {name}")
                require([r["step"] for r in record["scores"]] == list(ADAPT_STEPS), f"Adapt steps missing: {name}")
                with np.load(audit / f"{name}.npz") as archive:
                    for row in record["scores"]:
                        for prefix in ("old", "new"):
                            data = archive[f"{prefix}_{row['step']}"]
                            require(data.shape == (EVAL_SIZE, 3) and data.sum() == row[prefix + "512"]["correct"],
                                    f"Incorrect adaptation paired outcomes: {name}")
                adaptations[method, seed, lr] = record
    training_env = read_json(root / "environment.json")
    audit_env = read_json(audit / "audit_environment.json")
    for name in ("selfgen_memory_v3_core.py", "selfgen_memory_v3_study.py"):
        require(training_env["scripts"][name] == hashlib.sha256((run / name).read_bytes()).hexdigest(),
                f"Training source hash mismatch: {name}")
    require(audit_env["scripts"]["selfgen_memory_v3_audit.py"] ==
            hashlib.sha256((run / "selfgen_memory_v3_audit.py").read_bytes()).hexdigest(), "Audit source hash mismatch")
    return train, stress, bits, adaptations, training_env, audit_env


def aggregate(train, stress, bits, adaptations):
    scores, routes, comparisons, topology, cost, legacy = {}, {}, {}, {}, {}, {}
    tests = []
    for arm in ARMS:
        scores[arm] = {}
        for case in CASES:
            cells = [stress[arm, s]["stress"][case] for s in SEEDS]
            scores[arm][case] = {
                **{m: mean(r[m] for r in cells) for m in ACCURACY},
                "seed": [[r[m] for m in ACCURACY] for r in cells],
                "per_stream": [
                    dict(n=sum(r["per_stream"][i]["n"] for r in cells),
                         correct=sum(r["per_stream"][i]["correct"] for r in cells))
                    for i in range(len(STREAMS))],
                "age": [
                    dict(low=cells[0]["age"][i]["low"], high_exclusive=cells[0]["age"][i]["high_exclusive"],
                         n=sum(r["age"][i]["n"] for r in cells), correct=sum(r["age"][i]["correct"] for r in cells))
                    for i in range(len(cells[0]["age"]))],
            }
        rows = [stress[arm, s]["stress"][case]["logical_macs"] for s in SEEDS for case in LONG]
        cost[arm] = dict(nominal=train[arm, 0]["reference_macs"], upper_proven=train[arm, 0].get("upper_macs"),
                         long_mean=mean(r["mean"] for r in rows), max=max(r["max"] for r in rows),
                         parameters=train[arm, 0]["parameters"],
                         training_cuda_s=mean(train[arm, s]["cuda_seconds"] for s in SEEDS),
                         peak_training_mib=max(train[arm, s]["peak_allocated_bytes"] for s in SEEDS) / 2**20,
                         bench_512_p50_ms=mean(stress[arm, s]["bench"]["wall_p50_ms"] for s in SEEDS),
                         bench_512_p95_ms=mean(stress[arm, s]["bench"]["wall_p95_ms"] for s in SEEDS))
        if arm in COL_ARMS:
            seed_rows = []
            for s in SEEDS:
                rows = [stress[arm, s]["stress"][case]["routing"] for case in LONG]
                counts = np.sum([r["counts"] for r in rows], axis=0)
                rec = dict(**route_statistics(counts), wake_count=counts.tolist(), seed=s,
                           cond_input_bits=mean(r["cond_input_bits"] for r in rows),
                           soft_mi_stream_bits=mean(r["soft"]["mi_stream_bits"] for r in rows))
                seed_rows.append(rec)
            routes[arm] = dict(seed=seed_rows, **{m: mean(r[m] for r in seed_rows) for m in
                              (*ROUTE, "cond_input_bits", "soft_mi_stream_bits")})
            topology[arm] = []
            for s in SEEDS:
                st = stress[arm, s]
                null = {name: value for name, value in st["growth_null"].items() if name != "null"}
                tests.extend((null["gini_test"], null["hub_share_test"]))
                topology[arm].append(dict(seed=s, null=null, causal=st["causal"]))
        if arm in BASELINES:
            legacy[arm] = {}
            for s in SEEDS:
                with np.load(V2 / "formal" / "audit" / f"{BASELINES[arm]}_seed{s}_paired.npz") as old:
                    legacy[arm][str(s)] = dict(
                        exact_cells=sum(np.array_equal(old[c], bits[arm, s][c]) for c in CASES),
                        agreement=mean((old[c] == bits[arm, s][c]).mean() for c in CASES),
                        delta_per_query=mean(bits[arm, s][c].mean() - old[c].mean() for c in CASES))
    holm(tests)
    for a, b in (
        ("mi_homeo_k2_wide", "mamba_matched"), ("mi_homeo_k5", "mamba_matched"),
        ("mi_homeo_k2_wide", "v2_collapse_base"), ("mi_homeo_k5", "naive_balance"),
        ("mi_homeo_k5", "shared_unbalanced_k5"), ("mi_homeo_k2_wide", "mi_homeo_k5"),
    ):
        comparisons[f"{a}__vs__{b}"] = {
            case: paired_by_seed([bits[a, s][case] for s in SEEDS], [bits[b, s][case] for s in SEEDS], i)
            for i, case in enumerate(CASES)}
    adaptation = {}
    for method in METHODS:
        points = []
        for lr in ADAPT_RATES:
            for index, step in enumerate(ADAPT_STEPS):
                rows = [adaptations[method, s, lr]["scores"][index] for s in SEEDS]
                points.append(dict(method=method, lr=lr, step=step,
                                   **{k: mean(r[k]["per_query"] for r in rows) for k in ("old512", "new512", "new128")},
                                   seeds=[[r["old512"]["per_query"], r["new512"]["per_query"]] for r in rows]))
        adaptation[method] = dict(points=points, frontier=nondominated([p for p in points if p["step"]]))
    adaptation["joint_frontier"] = nondominated([
        p for method in METHODS for p in adaptation[method]["points"] if p["step"]
    ])
    adaptation["frontier_by_rule_visibility"] = {}
    for context, early in (("query_only", False), ("sequence_start", True)):
        adaptation["frontier_by_rule_visibility"][context] = nondominated([
            p for method, (_, mode) in METHODS.items()
            if mode.startswith("early_") == early
            for p in adaptation[method]["points"] if p["step"]
        ])
    return dict(scores=scores, routes=routes, comparisons=comparisons, topology=topology, macs=cost,
                adaptation=adaptation, v2_reproduction=legacy,
                legacy_8434_cap={case: mean(stress["v2_collapse_base", s]["legacy_8434_cap"][case]["per_query"]
                                            for s in SEEDS) for case in LONG})


def curves_csv(path, train, stress, adaptations):
    fields = ("phase", "arm", "seed", "step", "length", "condition", "lr", "per_query", "pair", "triple",
              "val_64", "val_128", "loss", "mean_macs", "max_macs", "h_column", "h_column_given_stream",
              "mi_column_stream", "old512", "new512", "new128")
    with path.open("w", encoding="utf-8", newline="") as file:
        out = csv.DictWriter(file, fieldnames=fields)
        out.writeheader()
        for (arm, seed), rec in train.items():
            for point in rec["curve"]:
                out.writerow(dict(phase="train", arm=arm, seed=seed,
                                  **{k: point[k] for k in ("step", "per_query", "triple", "val_64", "val_128", "loss")}))
        for (arm, seed), rec in stress.items():
            for case, pt in rec["stress"].items():
                length, cond = case.split("_", 1)
                route = pt.get("routing", {})
                out.writerow(dict(phase="stress", arm=arm, seed=seed, length=length, condition=cond,
                                  mean_macs=pt["logical_macs"]["mean"], max_macs=pt["logical_macs"]["max"],
                                  h_column=route.get("marginal_bits"),
                                  h_column_given_stream=route.get("conditional_stream_bits"),
                                  mi_column_stream=route.get("mi_stream_bits"),
                                  **{k: pt[k] for k in ACCURACY}))
        for (method, seed, lr), rec in adaptations.items():
            for pt in rec["scores"]:
                out.writerow(dict(phase="adapt", arm=method, seed=seed, step=pt["step"], lr=lr,
                                  **{k: pt[k]["per_query"] for k in ("old512", "new512", "new128")}))


def plot(path, data):
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig = plt.figure(figsize=(18, 10.7), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=(1, 1.55))
    fig.suptitle("车辆事件记忆 v3  ·  路由专精、长序列外推和无回放适应", fontsize=20, fontweight="bold")
    heatmap_arms = ARMS[:4]
    heat_axes = []
    for index, arm in enumerate(heatmap_arms):
        ax = fig.add_subplot(grid[0, index])
        heat_axes.append(ax)
        counts = np.array(data["routes"][arm]["seed"][0]["wake_count"])
        k = 2 if arm == "mi_homeo_k2_wide" else 5
        im = ax.imshow(100 * k * counts / counts.sum(1, keepdims=True), vmin=0, vmax=100,
                       cmap="magma", aspect="auto", interpolation="nearest")
        info = data["routes"][arm]["seed"][0]
        ax.set_title(f"{LABELS[arm]}\nseed 0 · I(柱; 流)={info['mi_stream_bits']:.2f} bit", fontsize=11)
        ax.set(xlabel="微柱编号", xticks=range(0, 16, 2), yticks=range(8))
        ax.set_yticklabels([f"S{s} {name}" for s, name in enumerate(STREAMS)] if index == 0 else [])
    fig.colorbar(im, ax=heat_axes, fraction=.02, pad=.01, label="该流有效帧的选中率 (%)")
    for index, length in enumerate((512, 1024)):
        ax = fig.add_subplot(grid[1, index])
        x = np.arange(len(CONDITIONS))
        for arm in ARMS:
            rows = [data["scores"][arm][f"{length}_{c}"] for c in CONDITIONS]
            ax.plot(x, [100*r["per_query"] for r in rows], marker="o", ms=4, label=LABELS[arm], color=COLORS[arm])
        ax.set(xlim=(-.2, 3.2), ylim=(0, 102), ylabel="逐题准确率 (%)", xticks=x, title=f"{length} 帧外推 · 三种子均值")
        ax.set_xticklabels(COND_LABELS.values(), rotation=25, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=.2)
        if index == 0:
            ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax = fig.add_subplot(grid[1, 2:])
    palette = ("#9c748e", "#287e8c", "#07834e", "#7da44d", "#405cb0", "#7470a9", "#215638", "#25367c")
    for (method, label), color in zip(ADAPT_LABELS.items(), palette):
        row = data["adaptation"][method]
        all_points = [p for p in row["points"] if p["step"]]
        front = sorted(row["frontier"], key=lambda p: p["old512"])
        ax.scatter([100*p["old512"] for p in all_points], [100*p["new512"] for p in all_points],
                   color=color, alpha=.25, s=12)
        ax.plot([100*p["old512"] for p in front], [100*p["new512"] for p in front], "o-",
                color=color, ms=4, label=label)
    ax.set(xlabel="旧规则 512 帧准确率 (%)", ylabel="新规则 512 帧准确率 (%)",
           title="无回放适应 · 每组非支配点和全部候选点")
    ax.legend(loc="upper left", fontsize=8, ncol=2, frameon=False)
    ax.grid(alpha=.2)
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


def pct(x):
    return f"{100*x:.2f}%"


def pp(x):
    return f"{100*x:+.2f}"


def long_score(scores, arm, length=None):
    return mean(scores[arm][c]["per_query"] for c in LONG if length is None or c.startswith(f"{length}_"))


def best_adaptation(adapt, method):
    return max(adapt[method]["frontier"], key=lambda p: (p["new512"], p["old512"]))


def write_markdown(path, data):
    scores, routes, adapt = (data[k] for k in ("scores", "routes", "adaptation"))
    baseline, naive, k5, k2, mamba, shared = ARMS
    main_comp = data["comparisons"][f"{k2}__vs__{mamba}"]
    total_wins = sum(main_comp[c]["mean"][0] > 0 for c in LONG)
    stable_wins = sum(all(ds[0] > 0 for ds in main_comp[c]["seed"]) for c in LONG)
    k5_vs_naive = long_score(scores, k5) - long_score(scores, naive)
    k5_vs_shared = long_score(scores, k5) - long_score(scores, shared)
    marginal_gap = routes[k5]["marginal_bits"] - routes[naive]["marginal_bits"]
    conditional_gap = routes[k5]["conditional_stream_bits"] - routes[naive]["conditional_stream_bits"]
    best_early = best_adaptation(adapt, "mi_k2_rule_route")
    best_late = best_adaptation(adapt, "mi_k2_late_map")
    best_frozen = best_adaptation(adapt, "mi_k2_frozen_route")
    best_mamba = best_adaptation(adapt, "mamba_full")
    best_early_mamba = best_adaptation(adapt, "mamba_rule_context")
    lines = [
        "# 自生成拓扑 × 车辆长时事件记忆 v3", "",
        "![路由专精热力图、512/1024 帧准确率和无回放适应](selfgen_memory_v3_results.png)", "",
        "## 结果", "",
        f"- **K=2 宽柱与 Mamba。** 512 和 1024 帧各取四种压力条件等权平均，"
        f"K=2、d=40 分别为 **{pct(long_score(scores, k2, 512))}** 和 **{pct(long_score(scores, k2, 1024))}**，"
        f"Mamba 分别为 **{pct(long_score(scores, mamba, 512))}** 和 **{pct(long_score(scores, mamba, 1024))}**。"
        f"K=2 在 {total_wins}/8 个长程条件中三种子平均领先，{stable_wins}/8 个条件中每个种子均领先。"
        f"相对 v2 塌缩组的长程平均差为 {pp(long_score(scores, k2) - long_score(scores, baseline))} 个百分点。",
        f"- **负载均衡与专精。** 同底座、同 K=5、同 d=20，MI + 稳态相对朴素均衡的边际熵差为 "
        f"{marginal_gap:+.3f} bit，流内条件熵差为 {conditional_gap:+.3f} bit，"
        f"流—柱互信息分别为 **{routes[k5]['mi_stream_bits']:.3f}** 和 **{routes[naive]['mi_stream_bits']:.3f} bit**，"
        f"长程准确率差为 {pp(k5_vs_naive)} 个百分点。共用底座无均衡组的互信息为 "
        f"{routes[shared]['mi_stream_bits']:.3f} bit，MI + 稳态相对该组的长程准确率差为 {pp(k5_vs_shared)} 个百分点。",
        f"- **无回放适应。** 预知规则的 K=2 路由分支在新规则最高点达到旧 **{pct(best_early['old512'])}** / "
        f"新 **{pct(best_early['new512'])}**。同底座冻结路由的最高新规则点为旧 {pct(best_frozen['old512'])} / "
        f"新 {pct(best_frozen['new512'])}。Mamba 全量更新对应为旧 {pct(best_mamba['old512'])} / "
        f"新 {pct(best_mamba['new512'])}。把同一提前规则信号交给 Mamba 后对应为旧 {pct(best_early_mamba['old512'])} / "
        f"新 {pct(best_early_mamba['new512'])}。严格保留原始规则可见时机时，K=2 查询时重映射达到旧 "
        f"{pct(best_late['old512'])} / 新 {pct(best_late['new512'])}。",
        f"- **适应效果的边界。** 提前路由相对 K=2 冻结路由的新规则收益为 "
        f"{pp(best_early['new512'] - best_frozen['new512'])} 个百分点，绝对准确率仍有较大余量。"
        "本任务的新规则只改变逐流标签语义，查询时可复用已有事件记忆。写入语义和传感分布改变时的适应能力仍待评估。",
        "",
        "## 配对协议与路由设计", "",
        "- 原样调用 v2 的生成器、训练课程、主训练和持续学习种子域。8 条独立事件流各 16 类，"
        "每集 8 条初值和 4 条覆盖，每次传输从 8 个候选帧保留 1 或 2。迟到条件把 4 次覆盖集中在末段。",
        f"- 每组每种子 {STEPS:,} 次 AdamW 更新，批量 {BATCH}，学习率 0.003。每个正式长度 × 压力 × 种子"
        f"留出 {EVAL_SIZE} 集，每集三条查询。主训练和适应哈希逐种子与 v2 相等，正式评估输入哈希逐格跨组相等。",
        "- v2_collapse_base 与 mamba_matched 原样调用 v2 架构和更新，均从头训练。"
        "Mamba 标尺是 v2 的单层、带因果卷积的 selective SSM。"
        "shared_unbalanced_k5、naive_balance、mi_homeo_k5 使用相同初始化、输入编码、写门、增长预算和学习率。",
        "- v3 路由读取传感输入的 8 个带噪流通道，使用观测 ID 的可训练行和残差线性项打分。"
        "该结构替换了 v2 的全特征预测残差与路由邮箱。"
        "生成器的真实流 ID 元数据用于审计，查询流 ID 用于读出。写门只在有效帧打开，采用较强的可学习覆盖门，"
        "睡眠时逐位保持。v3 相对原 v2 同时改变了流输入先验和写门，路由正则的贡献由共用底座 K=5 三组比较估计。",
        "- 首轮桥接组出现非有限梯度后，v3 前缀扫描采用四帧分块，降低强覆盖门饱和时的中间值动态范围。"
        "重新运行预跑与所有 v3 正式组，两组原始 v2 基线保留原扫描与完成检查点。未采用初次 v3 产物计算正式结果。",
        "- 朴素均衡组最大化有效帧上的局部 softmax 熵。MI 组用温度 0.22 的 K 次软选择均值"
        "近似选中分布，每次排除早一步的硬赢家。正则为 0.65 × [H(柱 | 输入) − H(柱)]，"
        "预测路径始终硬 Top-K。EMA 仅依赖有效帧硬选中率，从 K/16 初始化，更新率为 0.05。"
        "训练打分减去 γ × (EMA − K/16)。前 25% 更新 γ 为 0.8，此后线性降到第 50% 的零，评估时关闭。",
        "- 起始为目标边数的 25%。前半程每隔 96 次更新读取休眠边的梯度绝对值，只加边，共 8 次。"
        "新边权重和 Adam 矩归零，第 768 次更新结束增长，然后冻结拓扑。"
        "v3 在梯度排序时约束各柱的柱内和柱间入边上限，保证所有 Top-K 组合满足预算。",
        "- K=2 与 K=5 同时改变激活数、柱宽和柱内边数，所以宽柱比较回答的是配方效果。"
        "本设计估计 MI 与稳态阈值的联合效应。",
        "",
        "### 批次 SHA-256", "",
        "| 种子 | 主训练 | 无回放适应 |", "|---|---|---|",
    ]
    for seed in SEEDS:
        lines.append(f"| {seed} | {TRAIN_HASHES[seed]} | {ADAPT_HASHES[seed]} |")
    lines += ["", "### Seed 0 预跑和形状选择", "",
              "256 次更新，采用单独种子域留出评估。表中准确率和流—柱互信息取 512/1024 帧四种条件的等权均值。", "",
              "| 组 | 长程逐题 | I(柱; 流)，bit | 名义 MACs | 实测逻辑峰值 |",
              "|---|---:|---:|---:|---:|"]
    for arm, rec in data["pilot"].items():
        rows = [v for key, v in rec["evaluations"].items() if key in LONG]
        route_mi = f"{mean(r['routing']['mi_stream_bits'] for r in rows):.3f}" if "routing" in rows[0] else "—"
        lines.append(f"| {arm} | {pct(mean(r['per_query'] for r in rows))} | {route_mi} | "
                     f"{rec['nominal_macs']:,} | {max(r['logical_macs']['max'] for r in rows):,} |")
    lines += ["", "d=40 在独立预跑长程平均略高于 d=48，保留为正式 K=2 组。预跑结果独立保存。", "",
              "## 路由专精和使用分布", "",
              "在有效到达帧上使用生成器交付元数据审计真实事件流。每个硬 Top-K 选中项计一次，"
              "先在种子内合并八个长程条件，再平均三个种子的统计量。熵用 bit。"
              "H(柱｜流) 的解释需考虑硬选中数，稳定 K=2 下限为 1 bit，稳定 K=5 下限约为 2.322 bit。"
              "图用 seed 0 的柱编号，每行是同一流有效帧的选择比例。", "",
              "| 组 | H(柱) | H(柱｜流) | I(柱; 流) | 前四柱份额 | 有效柱数 | 软 H(柱｜输入) | 软 I(柱; 流) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in COL_ARMS:
        r = routes[arm]
        lines.append(f"| {arm} | {r['marginal_bits']:.3f} | {r['conditional_stream_bits']:.3f} | "
                     f"{r['mi_stream_bits']:.3f} | {pct(r['top4_share'])} | {r['effective_columns']:.2f} | "
                     f"{r['cond_input_bits']:.3f} | {r['soft_mi_stream_bits']:.3f} |")
    lines += ["", "有效柱数为 2^H(柱)。软指标对各组应用同一温度和 K 次软选择定义。"
              "因果专精由后文的单柱干预衡量。", "",
              "K=5 互信息组相对朴素组的硬路由互信息差，按 seed 0、1、2 依次为 "
              + " / ".join(f"{a['mi_stream_bits'] - b['mi_stream_bits']:+.3f}"
                           for a, b in zip(routes[k5]["seed"], routes[naive]["seed"])) + " bit。", "",
              "## 各长度和丢包条件", "",
              "各格顺序为逐题准确率 / 双题全对 / 三题全对，种子等权。"
              "逐题随机水平为 6.25%。逐流统计、实际事件年龄分箱、每种子结果见 summary.json。", ""]
    for cond in CONDITIONS:
        lines += [f"### {COND_LABELS[cond]}", "",
                  "| 组 | 64 | 128 | 256 | 512 | 1,024 |", "|---|---:|---:|---:|---:|---:|"]
        for arm in ARMS:
            cells = [" / ".join(pct(scores[arm][f"{n}_{cond}"][m]) for m in ACCURACY) for n in LENGTHS]
            lines.append(f"| {arm} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["### K=2 宽柱与 Mamba 配对差", "",
              "数值为逐题准确率的百分点差。区间在每个固定训练种子内按整集成对自举，"
              "使用 2,000 次抽样并等权平均。种子差单独列出，以便判断训练结果的稳定性。", "",
              "| 帧数 | 压力 | K=2 − Mamba | 95% 评估样本区间 | seed 0 / 1 / 2 |",
              "|---:|---|---:|---:|---:|"]
    for case in LONG:
        length, cond = case.split("_", 1)
        d = main_comp[case]
        ci = f"[{pp(d['episode_ci95'][0][0])}, {pp(d['episode_ci95'][1][0])}]"
        lines.append(f"| {length} | {COND_LABELS[cond]} | {pp(d['mean'][0])} | {ci} | "
                     + " / ".join(pp(s[0]) for s in d["seed"]) + " |")
    lines += ["", "### 1,024 帧序列中事件年龄至少 512 帧", "",
              "年龄从最后实际到达的有效帧到查询时刻计。以下按三种子合并同一年龄桶中的逐题计数。", "",
              "| 压力 | 逐题数量 | K=2 宽柱 | Mamba |", "|---|---:|---:|---:|"]
    for cond in CONDITIONS:
        a, b = (scores[arm][f"1024_{cond}"]["age"][-1] for arm in (k2, mamba))
        require(a["n"] == b["n"] > 0, f"Old event age samples differ for {cond}")
        lines.append(f"| {COND_LABELS[cond]} | {a['n']:,} | {pct(a['correct']/a['n'])} | {pct(b['correct']/b['n'])} |")
    macs_markdown(lines, data)
    adaptation_markdown(lines, data)
    topology_markdown(lines, data)
    path.write_text("\n".join(lines), encoding="utf-8")


def macs_markdown(lines, data):
    lines += ["", "## MACs 和桌面 GPU 实测", "",
              "逻辑 MACs 沿用 v2 传感前缀的核算范围，包含路由投影、每帧 K 个柱内输入投影、"
              "被选目标柱的柱内标量边及每条柱间边的 d 个 MACs。K=2 d=40 名义成本 "
              f"128 + 2 × 40 × (2 × 34 + 24 + 4) = 7,808，实际边数按选中组合计。"
              f"各 v3 组的独立硬上限不高于 Mamba 的 {MAX_MACS:,}，并保守地对无效帧也计投影。"
              "查询解码、索引、非线性、归一化和扫描的部分开销沿用 v2 的记账边界。", "",
              "| 组 | 参数 | 名义 MACs | 长程实际均值 / 峰值 | 证明上限 | 训练 CUDA 秒/种子 | "
              "512 推理 p50 / p95 ms | 峰值训练 MiB |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        v = data["macs"][arm]
        upper = f"{v['upper_proven']:,}" if v["upper_proven"] is not None else "—"
        lines.append(f"| {arm} | {v['parameters']:,} | {v['nominal']:,} | "
                     f"{v['long_mean']:,.1f} / {v['max']:,} | {upper} | {v['training_cuda_s']:.2f} | "
                     f"{v['bench_512_p50_ms']:.3f} / {v['bench_512_p95_ms']:.3f} | {v['peak_training_mib']:.1f} |")
    lines += [
        "", "v2 塌缩组保留正式无裁剪复现结果。补充用 v2 的 8,434 MACs 冻结检查点裁剪协议，"
        f"八个长程条件平均准确率为 {pct(mean(data['legacy_8434_cap'].values()))}。"
        "实测计时采用 RTX 5070 Ti 单 CUDA 进程串行、batch=1、3 查询、5 次预热、20 次重复的同步墙钟。"
        "上表取三个种子的 p50/p95 均值。原始样本、温度、频率、驱动和峰值显存记录在各 JSON 中。",
        "", "PyTorch 以稠密张量实现掩码、索引和扫描。逻辑 MACs 上限用于架构对齐，"
        "实测时延同时受稠密核和内存流量影响。该交付是桌面离线合成实验。"
        "RK3588 的原生实现、控制截止时间、性能、温度功耗、故障工况和板端验收仍待实测。",
        "",
        "### v2 复现核对", "",
        "| 组 | 各种子逐题正确位完全一致的格数（每种子 20） | 逐题正确位一致率 | 相对 v2 原始逐题差（pp） |",
        "|---|---:|---:|---:|",
    ]
    for arm, seed_data in data["v2_reproduction"].items():
        vals = list(seed_data.values())
        lines.append(f"| {arm} | " + " / ".join(str(v["exact_cells"]) for v in vals) + " | "
                     + " / ".join(pct(v["agreement"]) for v in vals) + " | "
                     + " / ".join(pp(v["delta_per_query"]) for v in vals) + " |")
    lines += ["", "两组均复用 v2 原始初始化、训练批次和更新路径。塌缩组的逐题正确位存在复跑差异，"
              "因此保留原始哈希、复跑逐集正确位和三种子差异。"]


def adaptation_markdown(lines, data):
    adapt = data["adaptation"]
    lines += ["", "## 无回放规则适应", "",
              "标签变换按流固定，传感序列不变。每个方法从对应预训练检查点开始，"
              "只训练新规则数据，学习率为 0.0006、0.0018、0.0040，检查更新 0、8、16、32、64、96、128 次。"
              "每个旧/新 512 点使用相同传感序列，按三种子同一学习率和同一步数平均。"
              "表列完成更新后每个方法新规则准确率最高的点，图和 JSON 给出完整前沿。", "",
              "| 方法 | 学习率 / 更新 | 旧 512 | 新 512 | 新 128 | 个别非支配点数 |",
              "|---|---:|---:|---:|---:|---:|"]
    for method, label in ADAPT_LABELS.items():
        p = best_adaptation(adapt, method)
        lines.append(f"| {label} | {p['lr']:.4f} / {p['step']} | {pct(p['old512'])} | {pct(p['new512'])} | "
                     f"{pct(p['new128'])} | {len(adapt[method]['frontier'])} |")
    front = adapt["joint_frontier"]
    lines += [
        "", "全组联合前沿包含 " + "、".join(dict.fromkeys(ADAPT_LABELS[p["method"]] for p in front))
        + f"，共有 {len(front)} 个设置。",
        "", "- **规则在序列开始时可见。** 新规则仅允许选八个低载可塑柱，保护另外八柱"
        "（含四个结构高入度柱），新规则偏置可训练，旧路由张量固定。跨柱更新限制在可塑柱之间。"
        "每个适应运行对保护区的权重和掩码做逐位核对。旧规则仍会用到其中部分低载柱，"
        "因此旧准确率可能变化。Mamba 提前感知组接收同一信息量的规则位。",
        "- **规则只在查询时可见。** 原 v2 的规则位在传感序列处理结束后才出现。"
        "预知规则路由属于单列的时序假设。冻结路由组和查询时重映射组保留 v2 可见时机。"
        "查询时重映射为两个架构使用同样的逐流 16×16 线性头，冻结前序模型，运行中逐集核对旧规则正确位不变。",
    ]
    for key, name in (("query_only", "查询时可见"), ("sequence_start", "序列开始时可见")):
        same_visibility = adapt["frontier_by_rule_visibility"][key]
        methods = "、".join(dict.fromkeys(ADAPT_LABELS[p["method"]] for p in same_visibility))
        lines.append(f"- **{name}的同时间点信息对照前沿。** {methods}，共 {len(same_visibility)} 个设置。")


def topology_markdown(lines, data):
    lines += [
        "", "## 纯生长零模型和单柱双分离", "",
        "零模型与观察组共用初始边、合法候选集合、增长次数和各次新增边数。v3 零模型也使用同样的每柱边上限。"
        "每个模型种子抽 4,096 次，报告 Gini 和高入度柱占比的单尾随机化检验，30 项比较用 Holm 校正。"
        "因果审计在 512 帧迟到 1/8 上屏蔽微柱写入和输出，保留原路由。"
        "四高入度柱的额外损失用 6 组普通柱估计，另做 3 次保留度数及行权重多重集的重连。"
        "高入度柱和普通柱的掉分对比也受两组唤醒率影响。", "",
        "| 组 | 联合入度 Gini（均值） | Gini 显著种子 | 枢纽比例显著种子 | 高入度柱额外掉分 pp | 单柱严格双分离 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, records in data["topology"].items():
        obs = mean(r["null"]["observed"]["gini"] for r in records)
        gini_sig = sum(r["null"]["gini_test"]["p_holm"] < .05 for r in records)
        hub_sig = sum(r["null"]["hub_share_test"]["p_holm"] < .05 for r in records)
        extra = mean(r["causal"]["extra_drop"] for r in records)
        crossing = sum(r["causal"]["single_column_double_dissociation"]["strict"] for r in records)
        lines.append(f"| {arm} | {obs:.3f} | {gini_sig}/3 | {hub_sig}/3 | {pp(extra)} | {crossing}/3 |")
    lines += ["", f"固定检验流为 S0（{STREAMS[0]}）与 S2（{STREAMS[2]}）。"
              "先在独立的 192 集校准各柱的流间损失差，再选两个相反方向的单柱。"
              "在 384 集留出上要求两个定向对比和两项柱内偏好对比的配对 95% 区间下界均大于零，"
              "并要求两条目标流均出现正向损失。", "",
              "| K=2 种子 | S0 优先柱 / S2 优先柱 | 消融第一柱后 S0 / S2 掉分 pp | 消融第二柱后 S0 / S2 掉分 pp | 严格通过 |",
              "|---:|---:|---:|---:|---:|"]
    for row in data["topology"]["mi_homeo_k2_wide"]:
        d = row["causal"]["single_column_double_dissociation"]
        lines.append(f"| {row['seed']} | " + " / ".join(str(c) for c in d["columns"]) + " | "
                     + " / ".join(pp(x) for x in d["drop_a"]) + " | " + " / ".join(pp(x) for x in d["drop_b"])
                     + f" | {'是' if d['strict'] else '否'} |")
    env = data["environment"]["training"]
    lines += ["", "## 复现入口与产物", "",
              f"远端环境为 {env['gpu']['name']}（{env['gpu']['memory.total']}），"
              f"Python {env['python']}，PyTorch {env['torch']}，CUDA {env['cuda']}，"
              f"驱动 {env['gpu']['driver_version']}。CPU 单测 8 项通过。", "",
              "- selfgen_memory_v3_study.py pilot 和 selfgen_memory_v3_study.py formal 运行预跑与正式训练。"
              "初次正式训练检测到外部 CUDA 进程后退出，保留 seed 0 的完成检查点，再从 seed 1 的首组恢复。"
              "恢复时仅修改 GPU 守卫释放路径，避免初始检查失败时创建 CUDA 上下文。",
              "- selfgen_memory_v3_audit.py 运行评估和适应。selfgen_memory_v3_report.py 复核完整产物并生成本报告。"
              "pilot/、formal/ 保存检查点，formal/audit/ 保存逐模型与逐分支原始结果。",
              "- summary.json 含三种子明细、配对区间、路由统计、前沿和环境指纹。"
              "curves.csv 含逐种子训练、所有压力格和无回放曲线。",
              "- 测试、预跑、正式训练与审计日志一并保留。所有 Python 均用于离线研究。",
              ""]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    run = args.run
    test_log = (run / "selfgen_memory_v3_tests.log").read_text(encoding="utf-8")
    require("Ran 8 tests" in test_log and test_log.rstrip().endswith("OK"), "CPU unit tests incomplete")
    train, stress, bits, adaptations, training_env, audit_env = read_all(run)
    data = aggregate(train, stress, bits, adaptations)
    data["protocol"] = dict(seeds=SEEDS, lengths=LENGTHS, conditions=CONDITIONS,
                            train_steps=STEPS, train_batch=BATCH, held_out_episodes=EVAL_SIZE,
                            query_count=3, streams=STREAMS, classes=16, v3_hard_macs=MAX_MACS,
                            train_sha256=TRAIN_HASHES, adapt_sha256=ADAPT_HASHES,
                            stress_sha256={str(s): {c: stress[ARMS[0], s]["stress"][c]["sha256"] for c in CASES}
                                           for s in SEEDS})
    data["environment"] = dict(training=training_env, audit=audit_env)
    data["environment"]["report_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    initial = run / "selfgen_memory_v3_formal_initial_environment.json"
    if initial.exists():
        data["environment"]["training_before_resume"] = read_json(initial)
    data["pilot"] = read_json(run / "pilot" / "selfgen_memory_v3_pilot_metrics.json")
    data["cpu_tests"] = dict(passed=8, log="selfgen_memory_v3_tests.log")
    curves_csv(run / "curves.csv", train, stress, adaptations)
    plot(run / "selfgen_memory_v3_results.png", data)
    write_markdown(run / "README.md", data)
    write_json(run / "summary.json", data)
    print(f"Validated {len(train)} trainings, {len(stress) * len(CASES)} stress cells, "
          f"{len(adaptations)} adaptation runs and 8 CPU tests.", flush=True)


if __name__ == "__main__":
    main()
