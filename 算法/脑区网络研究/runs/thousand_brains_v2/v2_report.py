"""Publish paired results, pilot selection, and a four-panel scorecard."""

import importlib.metadata
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

import public_benchmark as public
from clean_evaluate import check_scores
from clean_run import CLEAN
from public_benchmark_tour import TOUR_UPDATES
from v2_evaluate import GUARDED, MAMBA, SENSORS, TRANSFORMER
from v2_run import BUDGETS, EPISODES, FIXED, HERE, RAW, SEEDS, TRAIN, V2, case_path, read, require_pilots, sha, verify_reference


FAMILIES = ("FreeTopo v1.1", "TBNet v1", CLEAN, V2, MAMBA, TRANSFORMER, "GRU")
SHORT = dict(zip(FAMILIES, ("FreeTopo", "TBNet v1", "Clean", "v2", "Mamba", "Transformer", "GRU")))
COLORS = dict(zip((*FAMILIES, FIXED), ("#a46a56", "#7b6aad", "#169084", "#005cba",
                                      "#89586a", "#b66512", "#8292a3", "#ad4d7a")))
METRICS = (("cards", "nominal", "Concentration", 4), ("repeat", "nominal", "RepeatPrevious", 4),
           ("cart", "nominal", "CartPole nominal", 4), ("cart", "fault", "CartPole raw faults", 4),
           ("cart", "guard_fault", "CartPole guarded", 4), ("lunar", "nominal", "Lunar nominal", 2),
           ("lunar", "fault", "Lunar raw faults", 2), ("lunar", "guard_fault", "Lunar guarded", 2))
TASK_TRAINING = ("Concentration 1,572,864. RepeatPrevious and CartPole 393,216 each. "
                 "Lunar nominal 786,432. Continual flight 262,144 per regime.")


def pilot_records():
    trials = {}
    for key in "abcdefg":
        group = RAW / f"pilot-{key}"
        trials[key.upper()] = {task: read(group / f"{task}-{V2}-s0" / "pilot.json")
                               for task in ("lunar", "repeat")}
    return trials


def compact_training(trial):
    trace = trial.pop("training")
    trial["training"] = [
        dict(steps=row["steps"], columns=row["columns"], edges=row["edges"])
        for i, row in enumerate(trace)
        if i == 0 or i == len(trace) - 1 or row["columns"] != trace[i - 1]["columns"]
    ]
    changes = trial.pop("events")
    trial["mitosis"] = [e for e in changes if e["kind"] == "mitosis"]
    trial["rigl"] = {k: sum(e.get(k, 0) for e in changes) for k in ("pruned", "regrown")}


def collect():
    _, saved, _ = verify_reference()
    require_pilots()
    tasks, tours = saved["tasks"], saved["tours"]
    for task, group in tasks.items():
        group[V2] = [read(case_path(task, seed) / "evaluation.json") for seed in SEEDS]
        for seed, row in zip(SEEDS, group[V2]):
            compact_training(row)
            assert row["updates"] == BUDGETS[task] and row["checkpoint_sha256"] == sha(case_path(task, seed) / "checkpoint.pt")
            assert all(.9 <= row["cost"]["parameters"] / cases[seed]["cost"]["parameters"] <= 1.1
                       for name, cases in group.items() if name != V2)
        if task in SENSORS:
            for family in GUARDED[1:]:
                for seed in SEEDS:
                    new = read(case_path(task, seed, family) / "evaluation.json")
                    row = group[family][seed]
                    assert row["checkpoint_sha256"] == new["checkpoint_sha256"]
                    for key in ("guard_nominal", "guard_fault"):
                        if key in row:
                            row[key + "_v1"] = row[key]
                        row[key] = new[key]
        for cases in group.values():
            for trial in cases:
                for key in ("nominal", "fault", "guard_nominal", "guard_fault"):
                    if key in trial:
                        check_scores(trial[key], trial["seed"])
    fixed = [read(case_path("lunar", seed, FIXED) / "evaluation.json") for seed in SEEDS]
    for row in fixed:
        compact_training(row)
    tours[V2] = []
    for seed in SEEDS:
        dest = case_path("lunar", seed)
        tour = read(dest / "tour.json")
        assert tour["updates"] == TOUR_UPDATES and len(tour["curves"]) == 4 * TOUR_UPDATES
        assert sha(dest / "tour.pt") == tour["checkpoint_sha256"]
        for scores in ("before", "after", "returned"):
            for result in tour[scores]:
                check_scores(result, seed)
        tour["forward_trace"] = [{k: row[k] for k in ("update", "regime", "bank", "winner", "forward_scores", "matched_samples")}
                                 for row in tour.pop("curves")]
        tours[V2].append(tour)
    sensor = {task: dict(old=saved["sensor"][task]["reference_probe"],
                         new=read(RAW / f"sensor-{task}.json"),
                         calibration=read(RAW / f"guard-{task}.json")) for task in SENSORS}
    return dict(reference_commit="8a4dd7cb", trainer=TRAIN, updates=BUDGETS, seeds=SEEDS, episodes=EPISODES,
                versions={k: importlib.metadata.version(k) for k in ("torch", "gymnasium", "popgym", "numpy")},
                baseline_summary_sha256={p: sha(HERE.parent / p / "benchmark_summary.json") for p in
                                         ("public_benchmarks_v1", "thousand_brains_v1", "thousand_brains_clean_v1")},
                pilots=pilot_records(), tasks=tasks, tours=tours, fixed=fixed, sensor=sensor,
                verification=read(HERE / "verification.json"), replay=read(HERE / "replay_manifest.json"))


def values(data, task, key, family):
    rows = data["fixed"] if family == FIXED else data["tasks"][task][family]
    return np.array([row[key]["mean"] for row in rows if key in row])


def tour_values(data, family, key="returned"):
    return np.array([[r["mean"] for r in t[key]] for t in data["tours"][family]])


def events(tour, kind):
    return [e for e in tour["events"] if e["event"][1] == kind]


def summary(x, places=2):
    return f"{x.mean():.{places}f} ± {x.std(ddof=1):.{places}f}"


def cells(x, n):
    return " | ".join([*(f"{u:.{n}f}" for u in x), summary(x, n)])


def results(data):
    lunar = values(data, "lunar", "nominal", V2)
    repeat = values(data, "repeat", "nominal", V2)
    frozen = tour_values(data, V2)
    reference = tour_values(data, TRANSFORMER)
    recruitment = [Counter(e["regime"] for e in events(t, "recruit")) for t in data["tours"][V2]]
    detection = [sum(r.get(i, 0) > 0 for r in recruitment) for i in range(4)]
    costs = data["verification"]["cost_cases"]
    net_macs = np.array([row["macs"]["effective_macs"] for row in costs[V2]])
    dense_macs = np.array([row["macs"]["effective_macs"] for row in costs[FIXED]])
    clean = data["sensor"]["lunar"]["new"]
    random_rmse = clean["reference_probe"]["overall_rmse"][0]
    held = max(r["overall_rmse"][0] for rows in clean["held_out_nominal"].values() for r in rows)
    nominal_ok = lunar.mean() >= 180 and repeat.mean() >= .82
    tour_ok = frozen.mean() > reference.mean() and detection == [0, 3, 3, 3]
    guard_ok = random_rmse < .03 and held < .01 and all(
        values(data, "lunar", "guard_fault", f).mean() >= 150 for f in (V2, MAMBA, TRANSFORMER))
    dense = values(data, "lunar", "nominal", FIXED)
    ablation_ok = lunar.mean() >= dense.mean() and net_macs.mean() < dense_macs.mean()
    return dict(go=bool(nominal_ok and tour_ok and guard_ok and ablation_ok), detection=detection,
                nominal_ok=bool(nominal_ok), tour_ok=bool(tour_ok), guard_ok=bool(guard_ok),
                ablation_ok=bool(ablation_ok), lunar=float(lunar.mean()), repeat=float(repeat.mean()),
                tour=float(frozen.mean()), random_rmse=random_rmse, held_rmse=held,
                mean_paired_ablation=float((lunar - dense).mean()),
                fewer_effective_macs=float(1 - net_macs.mean() / dense_macs.mean()))


def readme(data, outcome):
    verdict = "GO" if outcome["go"] else "NO-GO"
    lines = ["# TBNet-v2 sensorimotor benchmark", "",
             f"**{verdict} for introducing `M_κ³`.** "
             f"TBNet-v2 averaged {outcome['lunar']:.2f} on nominal LunarLander, "
             f"{outcome['repeat']:.4f} on RepeatPrevious and {outcome['tour']:.2f} on the frozen flight tour. "
             f"R0/R1/R2/R3 recruitment was {' / '.join(str(n) for n in outcome['detection'])} of 3 seeds. "
             f"The independent clean random-action Lunar probe measured {outcome['random_rmse']:.4f} RMSE.", "",
             "| Gate | Result |", "| --- | --- |",
             f"| Nominal Lunar ≥180 and RepeatPrevious ≥0.82 | {'Pass' if outcome['nominal_ok'] else 'Miss'} |",
             f"| No R0 recruitment, all three shifts detected and frozen macro above Transformer | {'Pass' if outcome['tour_ok'] else 'Miss'} |",
             f"| Clean RMSE limits and ≥150 guarded Lunar return for v2, Mamba and Transformer | {'Pass' if outcome['guard_ok'] else 'Miss'} |",
             f"| Match or beat FixedDense at lower effective MACs | {'Pass' if outcome['ablation_ok'] else 'Miss'} |", "",
             "**Offline evidence.** PyTorch, Gymnasium and POPGym research on WSL2. Onboard delivery must be "
             "compiled C++20. RK3588 latency, temperature, determinism, fault behavior and vehicle acceptance remain pending.", "",
             "[Scorecard](thousand_brains_v2_results.png) · [Split-screen GIF](tbnet_v2_splitscreen.gif) · "
             "[Standalone replay](thousand_brains_v2_replay.html) · [Episode-level results](benchmark_summary.json) · "
             "[Numerical verification](verification.json)", "",
             "## Protocol and pilot", "",
             f"{TASK_TRAINING} Every formal seed cell averages 32 held-out episodes. Seeds 0, 1 and 2, paired environment "
             "resets, action draws, fault streams and PPO budgets match the archived benchmark. CartPole returns retain "
             "the upstream normalized scale. Mean ± SD is across the three trained seeds.", "",
             "The nominal model starts with two homogeneous 40-unit pre-normalized GRU-like columns, admits up to six "
             "by metabolic mitosis and keeps eight live recurrent inputs per gate unit through RigL. Entmax-1.5 "
             "weights the column states into an RMS-normalized consensus. Each supported column votes using its "
             "state and the lateral difference from consensus. A two-layer observation anchor and bounded routed "
             "critic residual smooth critic changes. FixedDense keeps the same shared path and resident capacity with "
             "all six columns and dense recurrence from the start.", "",
             "Pilot training used seed 0 with full paired transition budgets. Pilot evaluation used 32 distinct "
             "episodes beginning at 95,000,000. The formal episode stream starts at 90,000,000. "
             "Pilot targets were 170 Lunar and 0.80 RepeatPrevious.", "",
             "| Pilot | Design | Lunar | RepeatPrevious |", "| --- | --- | ---: | ---: |"]
    notes = ("Three columns, SiLU observation anchor", "Consensus added to a wider shared anchor",
             "Three columns, tanh anchor", "Two columns, stronger update gate",
             "Wider tanh anchor and tanh votes", "Two columns, reduced critic residual and tapered RigL",
             "Two columns, larger recurrent RMS floor")
    for (key, record), note in zip(data["pilots"].items(), notes):
        lines.append(f"| {key} | {note} | {record['lunar']['score']['mean']:.2f} | {record['repeat']['score']['mean']:.4f} |")
    lines += ["", "The presweep selection uses D for one-hot observations and G for continuous observations. "
              "The recurrent RMS floor is the only difference between D (0.10) and G (0.20). No uniform pilot "
              "cleared both targets. This input-type setting was selected from the pilots. The Lunar and Repeat seed-0 "
              "checkpoints are reused in the formal score with a fresh held-out episode stream.", "",
              "## Public tasks and zero-curriculum sensor faults", "",
              "| Task | Policy | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for task, condition, label, n in METRICS:
        for family in FAMILIES:
            v = values(data, task, condition, family)
            if len(v):
                lines.append(f"| {label} | {family} | {cells(v, n)} |")
    lines += ["", "The same upgraded guard is applied to v2, Clean, Mamba and Transformer. The saved nominal and raw "
              "baseline returns are reused. The reference probe uses the original 16 random-action flights. The "
              "Lunar guard calibrates a widened innovation envelope and separate airborne/contact continuity "
              "tolerances on 256 disjoint clean exploratory flights. Gyroscope spikes retain the original "
              "innovation threshold and must pass the continuity test to be rescued. CartPole uses the original calibrated position guard.", "",
              "| Probe | Clean input RMSE, old → new | Raw fault RMSE | Guarded fault RMSE, old → new |",
              "| --- | ---: | ---: | ---: |"]
    for task in SENSORS:
        old = data["sensor"][task]["old"]["overall_rmse"]
        new = data["sensor"][task]["new"]["reference_probe"]["overall_rmse"]
        lines.append(f"| {task} random action | {old[0]:.4f} → {new[0]:.4f} | {new[1]:.4f} | {old[2]:.4f} → {new[2]:.4f} |")
    lines += ["", "| Nominal guard probe | Episodes | Changed channels across all steps | Max seed RMSE |",
              "| --- | ---: | ---: | ---: |"]
    for task in SENSORS:
        for family, probes in data["sensor"][task]["new"]["held_out_nominal"].items():
            count = sum(sum(r["bit_changes"]) for r in probes)
            lines.append(f"| {task} · {family} | {sum(r['episodes'] for r in probes)} | {count} | "
                         f"{max(r['overall_rmse'][0] for r in probes):.5f} |")
    lines += ["", "## Continual flight and MemoryCurve v2", "",
              "| Policy | Frozen R0 | Frozen R1 | Frozen R2 | Frozen R3 | Macro | Retention Δ |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for family in FAMILIES:
        f = tour_values(data, family)
        delta = (f - tour_values(data, family, "after")).mean(1)
        line = " | ".join(summary(v) for v in (*f.T, f.mean(1), delta))
        lines.append(f"| {family} | {line} |")
    lines += ["", "Retention Δ is frozen return minus immediate post-acquisition return. Each forward model has "
              "343 parameters. It estimates velocity deltas from observations and the commanded action via online MSE, "
              "and reconstructs position deltas via the simulator's kinematic units. Airborne transitions supply "
              "residuals. The detector tracks action-wise residual bias and MSE, calibrates nominal p99 with a 15% "
              "margin and confirms the anomaly before recruitment. The initial calibration window is a fixed causal "
              "clock. Regime IDs are used by the simulator driver and audit log. Frozen routing uses independent "
              "per-episode EMA, with Bank 0 as the warm-up fallback. Frozen bank predictors and weights stayed bitwise fixed.", "",
              "A seed-0 detector diagnostic recruited a duplicate immediately after settling R2. The final detector uses "
              "the existing 256-tick MemoryCurve gap as a cooldown after any non-nominal consolidation. This change "
              "used the training event trace. The final return episodes use the paired archive stream.", "",
              "| Seed | Recruitment | Frozen R0/R1/R2/R3 | Macro | Retention Δ R0/R1/R2/R3 | Consolidate / spacing / death / eviction / unfinished | Resident forward / total params |",
              "| --- | --- | --- | ---: | --- | --- | ---: |"]
    for seed, t in zip(SEEDS, data["tours"][V2]):
        route = ", ".join(f"R{e['regime']}→B{e['event'][2]} @ {e['update']}" for e in events(t, "recruit")) or "None"
        spans = " / ".join(str(len(events(t, k))) for k in
                           ("consolidate", "spacing", "natural_death", "pressure_eviction", "unfinished_retired"))
        returned = [r["mean"] for r in t["returned"]]
        delta = [r - a["mean"] for r, a in zip(returned, t["after"])]
        fmt = lambda a: " / ".join(f"{x:+.2f}" for x in a)
        lines.append(f"| {seed} | {route} | {fmt(returned)} | {np.mean(returned):.2f} | {fmt(delta)} | {spans} | "
                     f"{t['cost']['resident_forward_parameters']:,} / {t['cost']['total_parameters']:,} |")
    lines += ["", "Seed 1 recruited in R3 at update 471 and retired the unconsolidated bank at the end of the tour. "
              "The other two seeds retained an R3 bank. Recruitment counts are distinct from consolidation and from "
              "control quality. Full-capacity tour storage is "
              f"{data['tours'][V2][0]['cost']['full_capacity_parameters']:,} parameters, including five 343-parameter predictors.", "",
              "| Seed | Frozen R0 Bank 0 share | Frozen R1 Bank 1 share | Frozen R2 Bank 2 share | Frozen R3 Bank 3 share |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for seed, rows in zip(SEEDS, data["verification"]["frozen_return_bank_ticks"]):
        shares = " | ".join(f"{x[i] / sum(x):.1%}" for i, x in enumerate(rows))
        lines.append(f"| {seed} | {shares} |")
    lines += ["", "## Mitosis, RigL and host execution", "",
              "| Policy | Lunar seed 0 | Seed 1 | Seed 2 | Mean ± SD | Resident params | Live edges | Effective MACs/step | Packed MACs/step | CPU sparse p50 / p99 (µs) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    costs = data["verification"]["cost_cases"]
    for family in (V2, FIXED):
        rows = costs[family]
        stat = lambda f: np.mean([f(r) for r in rows])
        lines.append(f"| {family} | {cells(values(data, 'lunar', 'nominal', family), 2)} | {rows[0]['cost']['parameters']:,} | "
                     f"{stat(lambda r: r['cost']['edge_fraction']):.0%} | {stat(lambda r: r['macs']['effective_macs']):,.0f} | "
                     f"{stat(lambda r: r['macs']['packed_macs']):,.0f} | "
                     f"{stat(lambda r: r['cpu_us']['numpy_sparse']['p50']):.1f} / {stat(lambda r: r['cpu_us']['numpy_sparse']['p99']):.1f} |")
    lines += ["", f"The joint ablation changed Lunar return by **{outcome['mean_paired_ablation']:+.2f}** and "
              f"effective MACs by **{-outcome['fewer_effective_macs']:+.1%}**. It compares mitosis and RigL jointly. "
              "The host input stream is common to both policies. Effective MACs count routed linear maps, live recurrent edges "
              "and weighted reductions. Packed PyTorch computes through masked dense tensors. Host timing includes RMS, "
              "gates, Entmax, masking and framework overhead. Host timing used one pinned WSL2 CPU and one PyTorch thread. "
              "The JSON reports per-seed samples and p50/p95/p99.", "",
              "CPU and CUDA checks measured exact 0.0 jumps for zero-mass mitosis and zero-weight regrowth in actor, critic "
              "and recurrent state. RigL pruning is a separate weight removal. Sequence/stream and sparse/packed "
              "differences are reported in the verification JSON.", "",
              "## Reproduction", "",
              "Run from the research directory in WSL2. The script uses the existing public benchmark environment. "
              "Training requires both seed-0 pilot gates and verifies the pilot checkpoint hashes. Checkpoints, "
              "working logs and full traces live in the ignored research `.cache/thousand_brains_v2` directory.", "",
              "```bash",
              "bash runs/thousand_brains_v2/run.sh pilot",
              "bash runs/thousand_brains_v2/run.sh train",
              "for seed in 0 1 2; do bash runs/thousand_brains_v2/run.sh tour \"$seed\"; done",
              "bash runs/thousand_brains_v2/run.sh evaluate",
              "taskset -c 3 bash runs/thousand_brains_v2/run.sh verify",
              "bash runs/thousand_brains_v2/run.sh replay",
              "bash runs/thousand_brains_v2/run.sh report",
              "```", "",
              "Set `V2_PROFILE=a` through `V2_PROFILE=g` when running the pilot to regenerate a candidate in its "
              "own cache. The charts use archived records for the six original policies. Replay renders simulator states "
              "schematically and checks all replayed returns against the paired data.", ""]
    (HERE / "README.md").write_text("\n".join(lines), encoding="utf-8")


def scorecard(data, outcome):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#a8b2bd", "text.color": "#172b3d", "axes.labelcolor": "#172b3d"})
    fig = plt.figure(figsize=(17, 16), layout="constrained", facecolor="#f7f9fc")
    sections = fig.subfigures(4, 1, height_ratios=(2., 1.35, 1.05, .92))
    fig.suptitle("TBNet-v2  |  Paired sensorimotor benchmark", fontsize=23, fontweight="bold")
    a = sections[0]
    a.suptitle("A  ·  Public benchmark and zero-curriculum sensor faults", x=.03, ha="left", fontsize=14, fontweight="bold")
    for axis, (task, key, title, _) in zip(a.subplots(2, 4).flat, METRICS):
        for i, family in enumerate(FAMILIES):
            y = values(data, task, key, family)
            if len(y):
                axis.errorbar(y.mean(), i, xerr=y.std(ddof=1), fmt="o", color=COLORS[family], capsize=3)
                axis.scatter(y, np.full(len(y), i), s=8, color=COLORS[family], alpha=.38)
        axis.set_title(title, loc="left")
        axis.set_yticks(range(len(FAMILIES)), [SHORT[x] for x in FAMILIES], fontsize=8)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=.22)
    b = sections[1]
    b.suptitle("B  ·  Frozen return and causal detection", x=.03, ha="left", fontsize=14, fontweight="bold")
    left, right = b.subplots(1, 2)
    for family in (V2, CLEAN, MAMBA, TRANSFORMER, "GRU"):
        t = tour_values(data, family)
        t = np.column_stack((t, t.mean(1)))
        left.errorbar(np.arange(5), t.mean(0), yerr=t.std(0, ddof=1), label=SHORT[family],
                      color=COLORS[family], marker="o", alpha=.95, capsize=3)
    left.set_xticks(range(5), ["R0", "R1", "R2", "R3", "Macro"])
    left.set_ylabel("Frozen return")
    left.axhline(0, color="#8292a3", linewidth=.7)
    left.legend(ncol=3, frameon=False)
    for i, tour in enumerate(data["tours"][V2]):
        trace = tour["forward_trace"]
        x = np.array([r["update"] for r in trace])
        y = np.array([min([s for s in r["forward_scores"] if s is not None] or [0.]) / 1.12 for r in trace])
        y = np.where(np.array([r["bank"] is None for r in trace]), y, np.nan)
        p = right.plot(x, y, label=f"seed {i}", linewidth=1.)[0]
        for event in events(tour, "recruit"):
            j = event["update"] - 1
            right.scatter(x[j], y[j], marker="^", s=38, color=p.get_color(), edgecolor="white", zorder=5)
    for boundary in (128, 256, 384):
        right.axvline(boundary, color="#8292a3", linewidth=.8)
    right.axhline(1, color="#b66512", linestyle="--", linewidth=.8)
    right.set_yscale("symlog", linthresh=1)
    right.set_ylabel("Lowest calibrated residual / cutoff")
    right.set_xlabel("Tour PPO update · triangles mark recruitment")
    right.legend(frameon=False)
    c = sections[2]
    c.suptitle("C  ·  Joint mitosis and RigL ablation", x=.03, ha="left", fontsize=14, fontweight="bold")
    ax_return, ax_growth, ax_edges, ax_macs = c.subplots(1, 4)
    for index, family in enumerate((V2, FIXED)):
        color = COLORS[family]
        raw = values(data, "lunar", "nominal", family)
        ax_return.errorbar(index, raw.mean(), yerr=raw.std(ddof=1), color=color, fmt="o", capsize=4)
        ax_return.scatter([index] * len(raw), raw, color=color, s=12, alpha=.35)
        rows = (data["tasks"]["lunar"][V2] if family == V2 else data["fixed"])
        for row in rows:
            ax_growth.step([r["steps"] / 1000 for r in row["training"]], [r["columns"] for r in row["training"]],
                           color=color, alpha=.7, linewidth=1.)
        cost = data["verification"]["cost_cases"][family]
        ax_edges.bar(index, np.mean([r["cost"]["edge_fraction"] for r in cost]) * 100, color=color, alpha=.85)
        ax_macs.bar(index, np.mean([r["macs"]["effective_macs"] for r in cost]) / 1000, color=color, alpha=.85)
    for axis, title in ((ax_return, "Lunar return"), (ax_edges, "Live recurrence (%)"), (ax_macs, "Effective kMAC / step")):
        axis.set_title(title, loc="left")
        axis.set_xticks([0, 1], ["v2", "FixedDense"])
        axis.grid(axis="y", alpha=.2)
    ax_growth.set(title="Column count", xlabel="Training transitions (thousands)", ylim=(1, 7))
    d = sections[3]
    d.suptitle("D  ·  Guard reconstruction on the shared random-action probe", x=.03, ha="left", fontsize=14, fontweight="bold")
    for axis, task in zip(d.subplots(1, 2), SENSORS):
        old = data["sensor"][task]["old"]["overall_rmse"]
        new = data["sensor"][task]["new"]["reference_probe"]["overall_rmse"]
        ids = np.arange(3)
        axis.bar(ids - .17, old, width=.34, label="Clean guard", color=COLORS[CLEAN])
        axis.bar(ids + .17, new, width=.34, label="v2 guard", color=COLORS[V2])
        axis.set_yscale("symlog", linthresh=.03)
        axis.set_xticks(ids, ["Clean input", "Fault input", "Guarded fault input"])
        axis.set_ylabel("Observation RMSE")
        axis.set_title(task.capitalize(), loc="left")
        axis.legend(frameon=False)
    fig.savefig(HERE / "thousand_brains_v2_results.png", dpi=160)
    plt.close(fig)


def main():
    data = collect()
    outcome = results(data)
    data["outcome"] = outcome
    readme(data, outcome)
    scorecard(data, outcome)
    public.write_json(HERE / "benchmark_summary.json", data)
    print(outcome)


if __name__ == "__main__":
    main()
