"""Export the paired score table, compact provenance and four-panel scorecard."""

import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

import public_benchmark as public
from public_benchmark_tour import TOUR_UPDATES
from public_benchmark_visuals import axes_style
from tbnet_audit import SENSOR_CHANNELS
from tbnet_run import EPISODES, HERE, RAW, SEEDS, case_path


FAMILIES = ("TBNet", "FreeTopo", "MambaSSM", "CausalTransformer", "GRU")
NAMES = dict(zip(FAMILIES, ("TBNet", "FreeTopo v1.1", "MambaSSM", "CausalTransformer", "GRU")))
COLORS = dict(zip(FAMILIES, ("#207782", "#ca6748", "#465ca6", "#a27b30", "#718398")))
METRICS = (
    ("cards", "nominal", "Concentration"),
    ("repeat", "nominal", "RepeatPrevious"),
    ("cart", "nominal", "CartPole"),
    ("cart", "ood", "CartPole faults"),
    ("lunar", "nominal", "LunarLander"),
    ("lunar", "ood", "LunarLander faults"),
    ("lunar", "returned0", "Tour return R0"),
    ("lunar", "returned1", "Tour return R1"),
    ("lunar", "returned2", "Tour return R2"),
    ("lunar", "returned3", "Tour return R3"),
    ("lunar", "macro", "Tour return macro"),
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_score(result, seed):
    assert result["seeds"] == [90_000_000 + 10_000 * seed + ep for ep in range(EPISODES)]
    assert len(result["returns"]) == EPISODES
    assert np.isclose(result["mean"], np.mean(result["returns"]), atol=1e-10)


def collect():
    baseline_path = public.ROOT / "benchmark_summary.json"
    base = read(baseline_path)
    assert base["trainer"] == public.TRAIN and base["seeds"] == list(SEEDS)
    tasks, curves = {}, {}
    for task in public.TASKS:
        trials, curves[task] = [], []
        for seed in SEEDS:
            dest = case_path(task, seed, "TBNet")
            result = read(dest / "evaluation.json")
            assert result["updates"] == base["budgets"][task] and result["seed"] == seed
            assert result["checkpoint_sha256"] == sha(dest / "checkpoint.pt")
            check_score(result["nominal"], seed)
            if result["ood"] is not None:
                check_score(result["ood"], seed)
            if task == "lunar":
                tour = read(dest / "tour.json")
                assert tour["updates"] == TOUR_UPDATES and len(tour["curves"]) == 4 * TOUR_UPDATES
                for stage in ("before", "after", "returned"):
                    for score in tour[stage]:
                        check_score(score, seed)
                tour["checkpoint_sha256"] = sha(dest / "tour.pt")
                tour["regime_last_update"] = [tour["curves"][u * TOUR_UPDATES - 1] for u in range(1, 5)]
                tour["regime_costs"] = [
                    dict(regime=r, min_trainable=min(x["trainable_parameters"] for x in part),
                         max_trainable=max(x["trainable_parameters"] for x in part),
                         max_frozen=max(x["frozen_parameters"] for x in part),
                         max_active=max(x["active_parameters"] for x in part))
                    for r in range(4)
                    for part in [tour["curves"][r * TOUR_UPDATES:(r + 1) * TOUR_UPDATES]]
                ]
                changes = tour.pop("structure")
                tour["edge_operations"] = {
                    kind: sum(event.get(kind, 0) for event in changes)
                    for kind in ("pruned", "regrown")
                }
                tour.pop("curves")
                result["tour"] = tour
            trial_progress = read(dest / "progress.json")
            assert len(trial_progress["curves"]) == result["updates"]
            curves[task].append(trial_progress["curves"])
            trials.append(result)
        tasks[task] = trials
    ablations = {}
    for task, name in (("repeat", "NoEdgeMem"), ("lunar", "RandomWire")):
        trials = []
        for seed in SEEDS:
            dest = case_path(task, seed, name)
            result = read(dest / "evaluation.json")
            assert result["checkpoint_sha256"] == sha(dest / "checkpoint.pt")
            assert result["updates"] == base["budgets"][task]
            check_score(result["nominal"], seed)
            if result["ood"] is not None:
                check_score(result["ood"], seed)
            trials.append(result)
        ablations[name] = trials
    return base, tasks, curves, ablations


def trial_scores(trials, field):
    if field == "macro":
        return np.array([np.mean([r["mean"] for r in t["tour"]["returned"]]) for t in trials])
    if field.startswith("returned"):
        return np.array([t["tour"]["returned"][int(field[-1])]["mean"] for t in trials])
    return np.array([t[field]["mean"] for t in trials])


def scores(base, tasks):
    return {
        label: {name: trial_scores(tasks[task] if name == "TBNet"
                                   else base["tasks"][task]["models"][name]["trials"], metric)
                for name in FAMILIES}
        for task, metric, label in METRICS
    }


def bars(ax, labels, stats, ytick=None):
    x = np.arange(len(labels))
    for i, name in enumerate(FAMILIES):
        ys = np.asarray([stats[label][name] for label in labels])
        ax.bar(x + (i - 2) * .158, ys.mean(1), .144, color=COLORS[name], label=NAMES[name],
               yerr=ys.std(1, ddof=1), capsize=2, error_kw={"elinewidth": .85, "alpha": .75})
    ax.set_xticks(x, labels if ytick is None else ytick)
    axes_style(ax)


def draw_metric(ax, title, labels, stats, tick_labels=None, target=None):
    bars(ax, labels, stats, ytick=tick_labels)
    ax.set_title(title, loc="left")
    if target is not None:
        ax.axhline(target, color="#617276", linestyle="--", linewidth=.9)


def figure(base, tasks, curves, ablations, metrics, audit):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
                         "axes.titleweight": "bold", "axes.labelcolor": "#263142",
                         "text.color": "#253142", "axes.edgecolor": "#9ca8b4",
                         "xtick.color": "#4b5867", "ytick.color": "#4b5867"})
    fig = plt.figure(figsize=(13, 13.8), layout="constrained", facecolor="#f7f9fb")
    fig.suptitle("TBNet · Edge memory on paired public benchmarks", fontsize=20, fontweight="bold")
    fig.legend(handles=[Patch(color=COLORS[f], label=NAMES[f]) for f in FAMILIES],
               ncols=5, loc="outside upper center", frameon=False, fontsize=9)
    grid = fig.add_gridspec(4, 1, height_ratios=[1.65, 1.05, 1.06, .83])

    section = fig.add_subfigure(grid[0])
    section.suptitle("A   Held-out episodic return · 3 policy seeds × 32 episodes", x=.018, ha="left",
                     fontsize=13, fontweight="bold")
    rows = section.add_gridspec(2, 12)
    ax = section.add_subplot(rows[0, :4])
    draw_metric(ax, "Concentration", ["Concentration"], metrics, ["Nominal"],
                np.mean([s["mean"] for s in base["tasks"]["cards"]["random"]]))
    ax = section.add_subplot(rows[0, 4:8])
    draw_metric(ax, "RepeatPrevious", ["RepeatPrevious"], metrics, ["Nominal"],
                np.mean([s["mean"] for s in base["tasks"]["repeat"]["random"]]))
    ax = section.add_subplot(rows[0, 8:])
    draw_metric(ax, "PositionOnlyCartPole", ["CartPole", "CartPole faults"], metrics,
                ["Nominal", "Faults"])
    ax = section.add_subplot(rows[1, :4])
    draw_metric(ax, "LunarLander", ["LunarLander", "LunarLander faults"], metrics,
                ["Nominal", "Faults"], 200)
    ax = section.add_subplot(rows[1, 4:])
    draw_metric(ax, "Frozen continual return", [m[2] for m in METRICS[6:]], metrics,
                ["R0", "R1", "R2", "R3", "Macro"], 200)

    section = fig.add_subfigure(grid[1])
    section.suptitle("B   Structural plasticity and learned retention", x=.018, ha="left",
                     fontsize=13, fontweight="bold")
    axes = section.subplots(1, 4)
    task_color = dict(cards="#77649b", repeat="#bf7854", cart="#568750", lunar="#207782")
    for ax, field, label in zip(axes[:2], ["columns", "edge_fraction"], ["Live columns", "Live recurrent slots (%)"]):
        for task, trials in curves.items():
            x = np.array([row["steps"] for row in trials[0]]) / 1e6
            ys = np.array([[r[field] for r in curve] for curve in trials])
            if field == "edge_fraction":
                ys *= 100
            color = task_color[task]
            ax.plot(x, ys.mean(0), color=color, lw=1.5, label=task)
            for y in ys:
                ax.plot(x, y, color=color, alpha=.20, lw=.7)
        ax.set(xlabel="Train transitions (M)", ylabel=label)
        axes_style(ax)
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    for task in public.TASKS:
        spec = [r["spectral"] for r in audit["tasks"][f"{task}/TBNet"]["trials"]]
        h = np.array([s["edge_gamma_hist"] for s in spec], float)
        h /= h.sum(1, keepdims=True)
        z = np.asarray(spec[0]["edge_gamma_bins"])
        axes[2].stairs(100 * h.mean(0), z, color=task_color[task], lw=1.5)
    axes[2].set(xlabel="Recurrent edge γ", ylabel="Live edges per bin (%)")
    axes_style(axes[2])
    lunar = audit["tasks"]["lunar/TBNet"]["trials"]
    conn = np.concatenate([trial["spectral"]["input_base"] for trial in lunar])
    gm = np.array([trial["sensor"]["clean_effective_gamma_mean"] for trial in lunar]).mean(0)
    ax = axes[3]
    xx = np.arange(len(SENSOR_CHANNELS))
    ax.boxplot(conn, positions=xx, widths=.55, showfliers=False, tick_labels=xx)
    ax.scatter(xx, gm, color=COLORS["TBNet"], marker="D", s=17, label="Clean effective mean")
    ax.set(xticks=xx, xticklabels=["x", "y", "vx", "vy", "θ", "ω", "L", "R"],
           ylabel="Lunar input γ", yscale="log")
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    axes_style(ax)

    section = fig.add_subfigure(grid[2])
    section.suptitle("C   Degree-matched wiring null and full-budget ablations", x=.018, ha="left",
                     fontsize=13, fontweight="bold")
    axes = section.subplots(1, 4)
    for j, ax in enumerate(axes[:2]):
        for i, variant in enumerate(("TBNet", "RandomWire")):
            entry = audit["tasks"][f"lunar/{variant}"]["null"]
            obs = np.array(entry["observed"])[:, j]
            low, mid, high = np.array(entry["aggregate_null_quantiles"])[:, j]
            ax.errorbar(i - .12, mid, yerr=[[mid - low], [high - mid]], fmt="s", color="#8692a0",
                        capsize=3, label="Degree null (95%)" if i == 0 else None)
            ax.scatter(np.array([-.02, .05, .12]) + i, obs, color=COLORS["TBNet"], s=18,
                       label="Observed seed" if i == 0 else None)
        ax.set(xticks=[0, 1], xticklabels=["TBNet", "Random wire"],
               ylabel=["Directed clustering", "Directed modularity"][j])
        axes_style(ax)
    axes[0].legend(frameon=False, fontsize=7)
    for ax, task, variant, fields, names in (
        (axes[2], "repeat", "NoEdgeMem", ["nominal"], ["RepeatPrevious"]),
        (axes[3], "lunar", "RandomWire", ["nominal", "ood"], ["Lunar nominal", "Lunar faults"]),
    ):
        x = np.arange(len(fields))
        for j, (arr, name, color) in enumerate(((tasks[task], "TBNet", COLORS["TBNet"]),
                                                  (ablations[variant], variant, "#a6789b"))):
            ys = np.array([trial_scores(arr, field) for field in fields])
            xj = x + (j - .5) * .34
            ax.bar(xj, ys.mean(1), .3, yerr=ys.std(1, ddof=1), color=color, capsize=3, label=name)
            ax.scatter(xj[:, None] + np.array([-.06, 0., .06]), ys,
                       color="#293843", s=9, alpha=.80)
        ax.set(xticks=x, xticklabels=names)
        ax.axhline(0., color="#617276", linewidth=.7)
        ax.legend(frameon=False, fontsize=8)
        axes_style(ax)

    section = fig.add_subfigure(grid[3])
    section.suptitle("D   LunarLander offline model size and single-stream cost", x=.018, ha="left",
                     fontsize=13, fontweight="bold")
    axes = section.subplots(1, 3)
    trial_costs = [t["sensor"]["cost"] for t in lunar]
    baseline_cost = base["tasks"]["lunar"]["models"]
    names = [NAMES[m] for m in FAMILIES]
    p = [tasks["lunar"][0]["cost"]["parameters"]] + [baseline_cost[m]["cost"]["parameters"] for m in FAMILIES[1:]]
    values = [np.mean([row["effective_macs"] for row in trial_costs])] + [baseline_cost[m]["cost"]["macs"] for m in FAMILIES[1:]]
    latency = [np.median([t["sparse_batch1_latency"]["p50_us"] for t in lunar])]
    latency += [np.median([r["latency"]["p50_us"] for r in baseline_cost[m]["trials"]]) for m in FAMILIES[1:]]
    for i, (ax, values_, title) in enumerate(zip(axes, [np.array(p)/1000, np.array(values)/1000, latency],
                                                ["Capacity params (k)", "MAC estimates per step (k)",
                                                 "WSL batch-1 p50 (µs)"])):
        rects = ax.barh(names, values_, color=[COLORS[m] for m in FAMILIES])
        ax.bar_label(rects, fmt="%.1f", padding=3, fontsize=8)
        ax.set_xlim(right=max(values_) * 1.22)
        ax.invert_yaxis()
        ax.set_title(title, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        if i == 1:
            ax.axvline(trial_costs[0]["dense_macs"] / 1000, color="#385960", ls="--", lw=1.,
                       label="TBNet dense equivalent")
            ax.legend(frameon=False, fontsize=7, loc="lower right")
    path = HERE / "thousand_brains_v1_results.png"
    fig.savefig(path, dpi=155)
    plt.close(fig)


def fmt(val, digits=3):
    return f"{float(val):.{digits}f}"


def cell(v, digits):
    return f"{fmt(np.mean(v), digits)} ({' / '.join(fmt(a, digits) for a in v)})"


def table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * len(head)) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def counts_text(values):
    return " / ".join(str(v) for v in values)


def ablation_rows(tasks, ablations):
    for title, task, variant, field in (
        ("RepeatPrevious", "repeat", "NoEdgeMem", "nominal"),
        ("Lunar nominal", "lunar", "RandomWire", "nominal"),
        ("Lunar faults", "lunar", "RandomWire", "ood"),
    ):
        a = trial_scores(tasks[task], field)
        b = trial_scores(ablations[variant], field)
        digits = 3 if task == "repeat" else 2
        yield title, variant, cell(a, digits), cell(b, digits), cell(a - b, digits)


def report(base, tasks, curves, ablations, metrics, audit):
    experiment_rows = []
    for idx, (_, _, label) in enumerate(METRICS):
        experiment_rows.append([label] + [cell(metrics[label][m], 3 if idx < 2 else 2) for m in FAMILIES])
    transitions = [public.CARDS_EXTENDED_UPDATES, public.UPDATES["repeat"], public.UPDATES["cart"],
                   public.UPDATES["lunar"], TOUR_UPDATES]
    budgets = np.asarray(transitions) * public.TRAIN["envs"] * public.TRAIN["horizon"]
    deltas = []
    for label, scores_ in metrics.items():
        d = scores_["TBNet"] - scores_["FreeTopo"]
        winner = max(scores_, key=lambda key: scores_[key].mean())
        deltas.append((label, fmt(d.mean(), 3 if label in ("Concentration", "RepeatPrevious") else 2),
                       f"{np.sum(d > 0)}/3", NAMES[winner]))
    structure_rows = []
    for task, trials in curves.items():
        last = [t[-1] for t in trials]
        cases = audit["tasks"][f"{task}/TBNet"]["trials"]
        structure_rows.append([task, counts_text(x["columns"] for x in last),
                               counts_text(fmt(100 * x["edge_fraction"], 1) for x in last),
                               counts_text(x["births"] for x in cases),
                               counts_text(x["retirements"] for x in cases),
                               counts_text(x["pruned"] for x in cases),
                               counts_text(x["regrown"] for x in cases)])
    lunar = audit["tasks"]["lunar/TBNet"]["trials"]
    clean_omega = [x["sensor"]["channel_rmse"][0][5] for x in lunar]
    raw_omega = lunar[0]["sensor"]["channel_rmse"][1][5]
    noisy_omega = [x["sensor"]["channel_rmse"][2][5] for x in lunar]
    base_omega = base["sensor_audit"]["lunar"]["channel_rmse"]
    sensor_rows = []
    for i, name in enumerate(SENSOR_CHANNELS):
        sensor_rows.append([name, fmt(base_omega[0][i], 5)] +
                           [fmt(t["sensor"]["channel_rmse"][0][i], 5) for t in lunar] +
                           [fmt(t["sensor"]["channel_rmse"][2][i], 5) for t in lunar])
    null_rows = []
    for k, case in audit["tasks"].items():
        null = case["null"]
        for i, label in enumerate(null["labels"]):
            obs = np.array(null["observed"])[:, i]
            null_mean = np.array(null["null_means"])[:, i].mean()
            null_rows.append([k, label, fmt(obs.mean(), 4), fmt(null_mean, 4),
                              fmt(null["p_upper_conditional"][i], 3),
                              fmt(null["p_upper_seed_sign_flip"][i], 3)])
    costs = []
    for task in public.TASKS:
        summaries = [t["cost"] for t in tasks[task]]
        costs.append([task, summaries[0]["parameters"], counts_text(t["trainable_parameters"] for t in summaries),
                      counts_text(t["unused_parameters"] for t in summaries),
                      counts_text(base["tasks"][task]["models"][n]["cost"]["parameters"] for n in FAMILIES[1:])])
    pmax = tasks["lunar"][0]["tour"]["cost"]["parameters"]
    tour_rows = []
    for t in tasks["lunar"]:
        tour = t["tour"]
        c = tour["cost"]
        entries = counts_text(f"R{(e[0] - 1) // (TOUR_UPDATES * public.TRAIN['horizon'])}"
                              for e in tour["events"] if e[1] == "recruit") or "none"
        tour_rows.append([t["seed"], entries, c["columns"], c["frozen_parameters"],
                          c["unused_parameters"], counts_text(r["max_trainable"] for r in tour["regime_costs"]),
                          counts_text(fmt(s["mean"], 1) for s in tour["after"]),
                          counts_text(fmt(s["mean"], 1) for s in tour["returned"])])
    latency_rows = []
    for i, t in enumerate(lunar):
        cost = t["sensor"]["cost"]
        latency_rows.append([i, fmt(cost["routed_columns"], 2), fmt(cost["routed_edges"], 1),
                             fmt(cost["effective_macs"], 0), cost["all_live_slot_macs"], cost["dense_macs"],
                             counts_text(fmt(t["packed_batch1_latency"][f"p{k}_us"], 1) for k in (50,95,99)),
                             counts_text(fmt(t["sparse_batch1_latency"][f"p{k}_us"], 1) for k in (50,95,99))])
    latency_ratio = np.median([t["sparse_batch1_latency"]["p50_us"] for t in lunar]) / np.median(
        [t["packed_batch1_latency"]["p50_us"] for t in lunar])
    sparse_macs = np.mean([t["sensor"]["cost"]["effective_macs"] for t in lunar])
    dense_macs = lunar[0]["sensor"]["cost"]["dense_macs"]
    parity = max(t["sparse_packed_max_diff"] for t in audit["verification"].values())
    chance = np.mean([r["mean"] for r in base["tasks"]["repeat"]["random"]])
    repeat = metrics["RepeatPrevious"]["TBNet"].mean()
    repeat_ref = metrics["RepeatPrevious"]["MambaSSM"].mean()
    ret = np.array([s["spectral"]["edge_gamma_quantiles"] for s in lunar]).mean(0)
    input_base = np.concatenate([s["spectral"]["input_base"] for s in lunar])
    input_effective = np.array([s["sensor"]["clean_effective_gamma_mean"] for s in lunar]).mean(0)
    mat = audit["tasks"]["lunar/TBNet"]["null"]
    null_observed, null_avg = np.array(mat["observed"]).mean(0), np.array(mat["null_means"]).mean(0)
    header = [
        "# TBNet v1 public benchmark",
        "",
        "TBNet is an offline PyTorch actor-critic built from identical columns. Each column owns its input traces, sparse recurrent traces and a nonlinear local actor/critic. Exact entmax-1.5 combines the signed logit and value votes.",
        "",
        "- TBNet led none of the public metrics. It beat FreeTopo on RepeatPrevious in all three seeds and improved the mean four-regime return, driven mainly by R2. The tour macro improved in one of three seeds. TBNet finished last on Concentration, nominal and faulted LunarLander, and R3 return.",
        f"- RepeatPrevious scored {repeat:.3f} against {chance:.3f} random and {repeat_ref:.3f} MambaSSM. This run {'did not solve the task' if repeat < .8 else 'learned short-delay recall'}.",
        f"- Clean Lunar angular-velocity RMSE was {np.mean(clean_omega):.3f} versus {base_omega[0][5]:.3f} for FreeTopo v1.1. The new sensor rule {'missed the clean-distortion target' if np.mean(clean_omega) >= base_omega[0][5] else 'lowered distortion'} and reduced raw fault angular RMSE from {raw_omega:.3f} to {np.mean(noisy_omega):.3f}. FreeTopo filtered fault angular RMSE was {base_omega[2][5]:.3f}.",
        "- [Scorecard](thousand_brains_v1_results.png) · [Standalone replay](thousand_brains_replay.html) · [Split-screen GIF](tbnet_lunarlander_splitscreen.gif) · [Audit](mechanism_audit.json) · [Scores and provenance](benchmark_summary.json)",
        "",
        "## Held-out scores",
        "",
        "Each cell is the three-seed mean followed by scores for policy seeds 0 / 1 / 2. Each score averages the same 32 held-out episodes. The return-time macro equally weights R0–R3.",
        "",
        table(["Task", *[NAMES[m] for m in FAMILIES]], experiment_rows),
        "",
        table(["Task", "TBNet − FreeTopo", "Seeds ahead", "Highest mean"], deltas),
        "",
        "## What the mechanisms did",
        "",
        table(["Ablation task", "Ablation", "TBNet", "Ablation return", "TBNet − ablation"], list(ablation_rows(tasks, ablations))),
        "",
        "Removing learned edge retention improved RepeatPrevious in all three seeds. RandomWire also beat full TBNet on Lunar nominal and under faults in two of three seeds. The largest Lunar ablation difference came from seed 2.",
        "",
        "NoEdgeMem replaces each recurrent trace with the latest source activation while retaining the recurrence, slot budget and structural policy. RandomWire replaces the Hebbian candidate ranking with random ranking at the same regrowth checkpoints. The runs used the full paired training budgets. Mitosis and pruning were observed directly and had no independent ablation. Their contribution to return is unresolved.",
        "",
        table(["Task", "Final columns", "Live slots (%)", "Births", "Retirements", "Pruned", "Regrown"], structure_rows),
        "",
        "Each nominal run starts with four columns. Birth, retirement and reused slots can change the denominator of live slot fraction. Edge events count operations, including repeated changes at the same location. Retention begins with a symmetric uniform logit prior (γ 5/50/95th percentiles 0.027 / 0.500 / 0.973).",
        "",
        "Energy uses exponentially averaged routing-weighted local vote magnitude, a base tax and a live-edge tax. The first structural checkpoint is update 32. Later checkpoints prune weak weights and regrow at zero with an 80% co-activity / 20% exploratory target. Splits require sufficient energy, routing usage, column age and unfinished critic learning. Starvation shrinks a column's edges before retirement.",
        "",
        f"Lunar recurrent γ finished at {counts_text(fmt(v, 3) for v in ret)} (mean of seed 5/50/95th percentiles), close to the initialization quantiles. Mean base input γ was {float(input_base.mean()):.5f}. Clean effective means were {input_effective[5]:.3f} for angular velocity and {input_effective[6]:.3f} / {input_effective[7]:.3f} for the contacts. The gap between base and effective retention comes from surprise and repeated values.",
        "",
        table(["Lunar channel", "FreeTopo clean", "TBNet clean s0", "s1", "s2", "TBNet fault s0", "s1", "s2"], sensor_rows),
        "",
        "The sensor probe used the original benchmark's 1,549 clean observations and matching corruptions. The TBNet estimate is the current entmax-weighted sum of input traces. Surprise can reject genuine discontinuities. The causal, bounded scale estimator sees the observation stream itself and can absorb contamination. A four-step exact hold can occur on legitimate constant channels such as the contact flags. The router scores clipped raw observations, so faults can also change the voting set.",
        "",
        f"Lunar TBNet clustering was {null_observed[0]:.4f} against {null_avg[0]:.4f} under the null. Modularity was {null_observed[1]:.4f} against {null_avg[1]:.4f}, with signed co-activity alignment {null_observed[2]:.4f} against {null_avg[2]:.4f}. Each null rewires off-diagonal directed edges and preserves every node's in- and out-degree. Clustering is directed. Modularity uses a greedy community partition. The alignment metric is signed H normalized by the diagonal of H. Tests are descriptive and uncorrected.",
        "",
        table(["Task / variant", "Statistic", "Observed", "Null", "Conditional p↑", "Seed sign-flip p↑"], null_rows),
        "",
        "Lunar co-activity aligned with the learned graph relative to the conditional null (p = 0.01). Clustering (p = 0.07) and modularity (p = 0.13) had weak evidence. The seed-level sign-flip test has resolution 1/8, with co-activity p = 0.125. Treat the effect as a structural signal from these trained graphs.",
        "",
        "## Continual flight",
        "",
        "R0 is nominal, R1 increases gravity with wind, R2 lowers gravity with wind, and R3 adds intermittent side-engine authority. The original causal signature and MemoryCurve v2 handle novelty, age, spacing and eviction. A new bank recruits a full column cloned from a nominal donor. The nominal voters remain available in each bank. Each newborn enters with zero route mass and receives a 12-update admission ramp. PPO freezes the complete weights of consolidated columns. Simulator regime IDs select environments only.",
        "",
        "MemoryCurve recruited during R0 in two seeds. Recruitment timing therefore did not cleanly track the regime boundaries. All three seeds scored below −90 on frozen R3 return.",
        "",
        f"The tour reserves {pmax:,} scalar model parameters, including unused slots. MemoryCurve fingerprints are persistent routing state and appear in the summary. The tour starts with the nominal checkpoint and runs {budgets[-1]:,} transitions per regime. Return evaluation freezes all resident columns. The table gives the peak updated column slices per regime, including the initial nominal cohort.",
        "",
        table(["Seed", "Recruitment regimes", "Final columns", "Frozen params", "Unused params",
               "Peak trainable R0 / R1 / R2 / R3", "Post-acquisition return", "Frozen return"], tour_rows),
        "",
        "## Cost and verification",
        "",
        table(["Task", "TBNet capacity", "Final trainable column slices", "Inactive slot params",
               "FreeTopo / Mamba / Transformer / GRU capacity"], costs),
        "",
        "Capacity counts every allocated scalar, including inactive slots and masked recurrent weights. Trainable slices count available columns in the packed optimizer. The categorical tasks use base input retention and leave the two surprise parameters per input connection unused.",
        "",
        table(["Lunar seed", "Route cols", "Route edges", "Sparse MAC", "All live slots", "Dense graph MAC",
               "Packed p50 / p95 / p99 µs", "Sparse p50 / p95 / p99 µs"], latency_rows),
        "",
        f"TBNet used {sparse_macs:,.0f} effective MACs per Lunar step, {1-sparse_macs/dense_macs:.1%} below the dense directed graph. This convention counts dot products, weighted consensus and one multiply-add per scalar trace update. It excludes the standalone multiply in each trace update, route sorting and other scalar operations. The sparse batch-one path visits only the active entmax support and live edges. PPO and batched evaluation execute padded slots and dormant columns in masked tensors. Sparse streaming took {latency_ratio:.2f}× as long as packed streaming at median p50. Timings use one Torch thread, 200 warm-up and 1,000 calls per seed.",
        "",
        f"Packed stream/sequence parity, dormant-state preservation and isolated zero-jump tests passed. Actor and critic maximum differences for mitosis and zero-weight edge addition were exactly 0.0 in both runtimes. Sparse vs packed max absolute difference was {parity:.2g}. Pruning nonzero connections can change the policy.",
        "",
        "## Protocol and reproduction",
        "",
        f"Reference commit `f46575f7`. Training uses the original simulator, observation encoders, paired environment seeds, rollout / GAE and PPO settings, 64 environments × 32 steps × 4 epochs, 32 environments per minibatch. Per-seed transitions were {budgets[0]:,} Concentration, {budgets[1]:,} RepeatPrevious, {budgets[2]:,} CartPole, and {budgets[3]:,} Lunar nominal. Concentration resets simulator streams and the learning-rate schedule after 393,216 transitions, retaining parameters and Adam. The additional TBNet objectives are a warmed mean active-edge L1 and route concentration penalty, both scaled to 0.0005.",
        "",
        "Evaluation uses common categorical sampling uniforms. Lunar corruption starts with the first observation after reset and uses 25% zero dropout, 5% additive ±5 spikes, and 8-step holds. CartPole uses 20% dropout and 5% additive ±4 spikes. The four-regime return reuses the same paired episodes after sequential training. Graph readouts, probe seeds and replays did not select checkpoints.",
        "",
        "The six replay scenes share policy seed 0 and environment seed 90000000. Each pane shows the corresponding held-out episode. The scene picker covers nominal, faults and all four frozen return regimes.",
        "",
        "Run these commands from the research directory in WSL2. Raw checkpoints, per-update logs and structural events are in `.cache/thousand_brains_v1`.",
        "",
        "```bash",
        "bash runs/thousand_brains_v1/run.sh",
        "export PYTHONPATH=.:runs/thousand_brains_v1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        ".cache/public_bench_venv/bin/python runs/thousand_brains_v1/tbnet_audit.py",
        ".cache/public_bench_venv/bin/python runs/thousand_brains_v1/tbnet_report.py",
        ".cache/public_bench_venv/bin/python runs/thousand_brains_v1/tbnet_replay.py",
        "```",
        "",
        "This is offline PyTorch/Gymnasium/POPGym research. Onboard delivery must be compiled C++20. RK3588 real-board numeric parity, latency and jitter, sustained thermal/power behavior, sensor fault and safe recovery validation remain pending. Target control deadlines and board budgets are unset. [Project requirements](../../../../AGENTS.md)",
        "",
    ]
    if audit.get("cuda_verification"):
        gpu_max = max(v["sequence_stream_logit_value_max_diff"] for v in audit["cuda_verification"].values())
        cpu_index = header.index("## Protocol and reproduction")
        header[cpu_index:cpu_index] = [
            f"CUDA high-precision-setting tests also had exact zero jumps for births and edge additions. The maximum sequence/stream logit or value difference was {gpu_max:.2g}. A separate PPO step updated an admitted child while the frozen columns changed by exactly 0.",
            "",
        ]
    (HERE / "README.md").write_text("\n".join(header), encoding="utf-8")


def main():
    base, tasks, curves, ablations = collect()
    audit = read(HERE / "mechanism_audit.json")
    assert all(len(case["trials"]) == len(SEEDS) for case in audit["tasks"].values())
    assert len(audit["tasks"]) == 6
    metrics = scores(base, tasks)
    reference = public.ROOT / "benchmark_summary.json"
    structure = {
        task: [[{k: row[k] for k in ("update", "steps", "columns", "edges", "edge_fraction",
                                    "effective_macs", "dense_macs", "routed_columns")}
                for row in curve if row["update"] == 1 or row["update"] % 16 == 0] for curve in trials]
        for task, trials in curves.items()
    }
    compact = dict(reference_commit="f46575f7ce13046b17be7cf898fa359c9a48299d",
                   reference_summary_sha256=sha(reference), train=public.TRAIN,
                   budgets=base["budgets"], platform=base["platform"], seeds=list(SEEDS),
                   episodes=EPISODES, provenance=(RAW / "provenance.log").read_text().splitlines(),
                   cases=tasks, ablations=ablations, structure=structure,
                   scores={label: {name: v.tolist() for name, v in row.items()} for label, row in metrics.items()})
    public.write_json(HERE / "benchmark_summary.json", compact)
    figure(base, tasks, curves, ablations, metrics, audit)
    report(base, tasks, curves, ablations, metrics, audit)


if __name__ == "__main__":
    main()
