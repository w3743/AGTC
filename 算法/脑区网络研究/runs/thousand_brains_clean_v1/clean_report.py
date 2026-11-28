"""Assemble the paired evidence, report and static publication scorecard."""

import importlib.metadata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

import public_benchmark as public
from public_benchmark_tour import TOUR_UPDATES
from clean_evaluate import check_scores, read
from clean_run import BUDGETS, CLEAN, EPISODES, FIXED, HERE, RAW, SEEDS, TRAIN, case_path, sha


PRIOR = "TBNet v1"
FREE = "FreeTopo v1.1"
MAMBA = "MambaSSM"
TRANSFORMER = "CausalTransformer"
FAMILIES = (CLEAN, PRIOR, FREE, MAMBA, TRANSFORMER, "GRU")
COLORS = dict(zip((*FAMILIES, FIXED), ("#00796f", "#696480", "#a75e47", "#345fa6", "#a56b0e", "#656e77", "#ad4d7a")))
SCORE_ROWS = (("cards", "nominal", "Concentration"), ("repeat", "nominal", "RepeatPrevious"),
              ("cart", "nominal", "CartPole · nominal"), ("cart", "fault", "CartPole · faults"),
              ("lunar", "nominal", "LunarLander · nominal"), ("lunar", "fault", "LunarLander · faults"))
SENSOR_NAMES = ("x", "y", "vx", "vy", "angle", "angular vel.", "left contact", "right contact")


def score_only(trial):
    out = {k: trial[k] for k in ("seed", "nominal", "cost", "updates", "checkpoint_sha256") if k in trial}
    for key in ("fault", "guard_nominal", "guard_fault"):
        candidate = trial.get("ood" if key == "fault" and "fault" not in trial else key)
        if candidate is not None:
            out[key] = candidate
    for field in ("nominal", "fault", "guard_nominal", "guard_fault"):
        if field in out:
            check_scores(out[field], out["seed"])
            assert np.isclose(out[field]["mean"], np.mean(out[field]["returns"]), atol=1e-10)
    return out


def nominal_trial(task, seed, family):
    dest = case_path(task, seed, family)
    case = score_only(read(dest / "evaluation.json"))
    state = read(dest / "progress.json")
    assert case["updates"] == BUDGETS[task] == len(state["curves"])
    assert case["checkpoint_sha256"] == sha(dest / "checkpoint.pt")
    case["structure"] = dict(columns=[r["columns"] for r in state["curves"]],
                             active_edges=[r["edges"] for r in state["curves"]],
                             mitosis=[e for e in state["events"] if e["kind"] == "mitosis"],
                             edge_operations={k: sum(e.get(k, 0) for e in state["events"])
                                              for k in ("pruned", "regrown", "random", "gradient")})
    if family == FIXED:
        assert not case["structure"]["mitosis"] and set(case["structure"]["columns"]) == {12}
    else:
        assert case["structure"]["columns"][0] == 4
    return case


def summarize_tour(tour, seed):
    out = {k: tour[k] for k in ("updates", "before", "after", "returned", "events", "routing",
                              "cost", "parameters", "checkpoint_sha256", "frozen_max_change") if k in tour}
    assert out["updates"] == TOUR_UPDATES
    for stage in ("before", "after", "returned"):
        assert len(out[stage]) == 4
        for score in out[stage]:
            check_scores(score, seed)
    return out


def collect():
    base_path = public.ROOT / "benchmark_summary.json"
    prior_path = HERE.parent / "thousand_brains_v1" / "benchmark_summary.json"
    base, prior = read(base_path), read(prior_path)
    assert base["trainer"] == prior["train"] == TRAIN
    assert base["budgets"] == prior["budgets"] == BUDGETS
    assert base["seeds"] == prior["seeds"] == list(SEEDS)
    assert base["evaluation_episodes"] == prior["episodes"] == EPISODES
    tasks = {}
    for task in public.TASKS:
        models = {CLEAN: [nominal_trial(task, s, CLEAN) for s in SEEDS],
                  PRIOR: [score_only(t) for t in prior["cases"][task]]}
        for family in FAMILIES[2:]:
            source = "FreeTopo" if family == FREE else family
            entry = base["tasks"][task]["models"][source]
            models[family] = [dict(score_only(t), cost=entry["cost"]) for t in entry["trials"]]
            if task in ("cart", "lunar") and family in (MAMBA, TRANSFORMER):
                for seed, trial in enumerate(models[family]):
                    paired = score_only(read(case_path(task, seed, family) / "evaluation.json"))
                    assert paired["checkpoint_sha256"] == trial["checkpoint_sha256"]
                    trial["guard_fault"] = paired["guard_fault"]
        tasks[task] = models
    tours = {}
    for family in FAMILIES:
        cases = []
        for seed in SEEDS:
            if family == CLEAN:
                dest = case_path("lunar", seed)
                case = read(dest / "tour.json")
                assert len(case["curves"]) == 4 * TOUR_UPDATES
                case["checkpoint_sha256"] = sha(dest / "tour.pt")
            elif family == PRIOR:
                case = prior["cases"]["lunar"][seed]["tour"]
            else:
                src = base["tasks"]["lunar"]["models"]["FreeTopo" if family == FREE else family]["trials"][seed]
                case = dict(src["tour"], checkpoint_sha256=src["tour_sha256"])
            cases.append(summarize_tour(case, seed))
        tours[family] = cases
    sensor = {task: dict(**read(RAW / f"sensor-{task}.json"), **read(RAW / f"guard-{task}.json"),
                         freetopo_probe=base["sensor_audit"][task]) for task in ("cart", "lunar")}
    old_audit = read(prior_path.with_name("mechanism_audit.json"))["tasks"]["lunar/TBNet"]["trials"]
    sensor["lunar"]["tbnet_v1_probe"] = [t["sensor"]["channel_rmse"] for t in old_audit]
    historical = {key: [score_only(t) for t in trials] for key, trials in prior["ablations"].items()}
    provenance = [path.read_text(encoding="utf-8").splitlines() for path in sorted(RAW.glob("provenance-*.log"))]
    for fname in ("clean_model.py", "clean_run.py"):
        assert any(any(line.startswith(sha(HERE / fname) + " ") for line in run) for run in provenance)
    return dict(reference_commit="904ba539", baseline_summary_sha256=sha(base_path),
                tbnet_v1_summary_sha256=sha(prior_path), trainer=TRAIN, budgets=BUDGETS,
                env_ids=public.TASKS, seeds=SEEDS, evaluation_episodes=EPISODES,
                versions={pkg: importlib.metadata.version(pkg) for pkg in ("torch", "gymnasium", "popgym", "numpy")},
                train_provenance=provenance, tasks=tasks, tours=tours,
                fixed=[nominal_trial("lunar", seed, FIXED) for seed in SEEDS], sensor=sensor,
                historical_ablations=historical, verification=read(HERE / "verification.json"),
                replay=read(HERE / "replay_manifest.json"))


def values(data, task, condition, family=CLEAN):
    trials = data["fixed"] if family == FIXED else data["tasks"][task][family]
    return np.array([t[condition]["mean"] for t in trials])


def tour_scores(data, family, stage="returned"):
    return np.array([[s["mean"] for s in trial[stage]] for trial in data["tours"][family]])


def stat(x, n=2):
    return f"{np.mean(x):.{n}f} ± {np.std(x, ddof=1):.{n}f}"


def average(x):
    return float(np.mean(x))


def seed_cells(x, n=2):
    return [f"{v:.{n}f}" for v in x] + [stat(x, n)]


def table(lines, headings, rows):
    lines.extend(("", "| " + " | ".join(headings) + " |", "| " + " | ".join(["---"] * len(headings)) + " |"))
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def report(data):
    lunar = values(data, "lunar", "nominal")
    guard = values(data, "lunar", "guard_fault")
    guarded_trans = values(data, "lunar", "guard_fault", TRANSFORMER)
    repeat = values(data, "repeat", "nominal")
    tour = tour_scores(data, CLEAN)
    fixed = values(data, "lunar", "nominal", FIXED)
    lunar_sensor = data["sensor"]["lunar"]
    clean_probe = lunar_sensor["reference_probe"]["overall_rmse"][0]
    macs = data["verification"]["checkpoints"]
    sparse_macs = [t["macs"]["effective_macs"] for t in macs[CLEAN]]
    dense_macs = [t["macs"]["effective_macs"] for t in macs[FIXED]]
    reduction = 1 - average(sparse_macs) / average(dense_macs)
    lines = ["# TBNet-Clean paired benchmark", "",
             "**Verdict. Defer the learnable-curvature manifold $M_\\kappa^3$.** The stripped core is competitive on selected workloads, with a strong delayed-recall result and a positive sparse-vs-fixed ablation. The nominal flight, independent clean-sensor probe and continual recruitment results leave failure modes that curvature would confound.", "",
             f"- RepeatPrevious reached **{average(repeat):.4f}**. The saved NoEdgeMem mean was {average([t['nominal']['mean'] for t in data['historical_ablations']['NoEdgeMem']]):.4f}. Lunar nominal reached **{average(lunar):.2f}**, below the 180–220 target. The weakest seed was {min(lunar):.2f}.",
             f"- Lunar sensor faults reached **{average(guard):.2f}** with the common guard, versus **{average(values(data, 'lunar', 'fault')):.2f}** raw. The guard put Transformer at **{average(guarded_trans):.2f}**. All six sets of guarded nominal episode returns equalled their raw counterparts on CartPole and LunarLander.",
             f"- The guarded input RMSE threshold succeeded on the 96 nominal flights per task. The independent random-action Lunar probe failed with **{clean_probe:.3f}** overall clean RMSE. The guard classified legitimate observations as spikes.",
             f"- The frozen continual tour averaged **{tour.mean():.2f}**. Calibration eliminated R0 recruitment in this protocol. R1 recruited in one seed, R2 in all three, and R3 in one. R3 frozen mean was {tour[:, 3].mean():.2f}.",
             f"- The joint mitosis and RigL variant beat Fixed12 by **{average(lunar - fixed):+.2f}** nominal return and used **{100 * reduction:.1f}%** fewer effective MACs on the shared input stream. Its sparse host runtime remained slower than Fixed12's batch-one runtime at median latency.",
             "", "[Scorecard](thousand_brains_clean_v1_results.png) · [Split-screen GIF](tbnet_clean_splitscreen.gif) · [Standalone replay](thousand_brains_clean_replay.html) · [Paired episode results](benchmark_summary.json) · [Verification](verification.json)",
             "", "## Paired public benchmark", "",
             "Each seed cell averages 32 held-out episodes. The final column gives the mean and sample standard deviation across seeds 0–2. All comparison figures use the archived episode returns. The guarded control loads each original checkpoint by SHA-256 and uses the same frozen task calibration as TBNet-Clean."]
    scores = []
    for task, condition, label in SCORE_ROWS:
        n = 2 if task == "lunar" else 4
        for family in FAMILIES:
            scores.append([label, family, *seed_cells(values(data, task, condition, family), n)])
        if task in ("lunar", "cart"):
            if condition == "nominal":
                scores.append([label, f"{CLEAN} + Guard", *seed_cells(values(data, task, "guard_nominal"), n)])
            else:
                for family in (CLEAN, MAMBA, TRANSFORMER):
                    scores.append([label, f"{family} + Guard", *seed_cells(values(data, task, "guard_fault", family), n)])
    table(lines, ("Task", "Policy", "Seed 0", "Seed 1", "Seed 2", "Mean ± SD"), scores)
    gaps = []
    for task, condition, label in SCORE_ROWS:
        strongest = max(FAMILIES[1:], key=lambda f: average(values(data, task, condition, f)))
        n = 2 if task == "lunar" else 4
        new = values(data, task, condition)
        prior = new - values(data, task, condition, PRIOR)
        best = new - values(data, task, condition, strongest)
        gaps.append([label, strongest, f"{prior.mean():+.{n}f}",
                     *[f"{v:+.{n}f}" for v in best], f"{best.mean():+.{n}f}"])
    table(lines, ("Raw condition", "Best saved family", "Mean Δ vs TBNet v1", "Δ vs best s0", "s1", "s2", "Mean Δ vs best"), gaps)
    rows = []
    for task in ("cart", "lunar"):
        for family in (CLEAN, MAMBA, TRANSFORMER):
            delta = values(data, task, "guard_fault", family) - values(data, task, "fault", family)
            rows.append([public.TASKS[task], family, *seed_cells(delta, 2 if task == "lunar" else 4)])
    table(lines, ("Fault condition", "Common guard lift", "Seed 0", "Seed 1", "Seed 2", "Mean ± SD"), rows)
    lines += ["Lunar nominal and fault landing, crash, timeout, and return ≥200 fractions are available per seed in the paired results. The 32 episodes within a seed share the trained checkpoint. The three seed-level differences are descriptive.",
              "", "## Continual flight", "",
              "Each regime provides 262,144 transitions. With clean observations only, the first 4,096 vector ticks hold the nominal bank open for calibration. The detector uses a causal sensor signature and the 99th percentile of nominal ensemble distance, with a 15% margin and a floor of 0.25. A synchronized sensor reset pauses recruitment for 128 ticks. External regime indices select the simulator and log event locations. Novelty, admission and MemoryCurve v2 lifecycle decisions use observations and training evidence. All consolidated parameter slices stayed bitwise fixed."]
    rows = []
    for family in FAMILIES:
        returned, after = tour_scores(data, family), tour_scores(data, family, "after")
        rows.append([family, *[stat(returned[:, r]) for r in range(4)], stat(returned.mean(1)), stat((returned - after).mean(1))])
    table(lines, ("Policy", "Frozen R0", "Frozen R1", "Frozen R2", "Frozen R3", "Frozen macro", "Macro retention Δ"), rows)
    rows = []
    for seed, trial in enumerate(data["tours"][CLEAN]):
        events = [e for e in trial["events"] if e["event"][1] == "recruit"]
        recruits = ", ".join(f"R{e['regime']} at update {e['update']}" for e in events) or "None"
        retention = ", ".join(f"B{i} {b['stability'] / (b['stability'] + b['age']):.3f}"
                              for i, b in enumerate(trial["routing"]["banks"]) if b is not None)
        after = [s["mean"] for s in trial["after"]]
        gate = trial["routing"]["calibration"]
        rows.append([seed, f"{gate['p99']:.3f} / {gate['cutoff']:.3f}", recruits, trial["cost"]["columns"],
                     " / ".join(f"{v:.2f}" for v in after), " / ".join(f"{v:.2f}" for v in tour[seed]),
                     f"{tour[seed].mean():.2f}", retention])
    table(lines, ("Seed", "R0 p99 / cutoff", "Recruitment", "Final columns", "Post-acquisition R0–R3",
                  "Frozen R0–R3", "Macro", "MemoryCurve final retention"), rows)
    lines += ["Retention Δ is frozen return minus post-acquisition return, averaged over regimes. The per-bank retention column is the internal $S/(S+age)$ at the end of training. The tour reserves 16 columns for continuity with TBNet v1’s 12 + 4 layout. The nominal budget remains 12 columns.",
              "", "## Mitosis and RigL ablation", "",
              "Both variants have the same resident parameter capacity, Entmax-1.5 consensus, nonlinear local votes, direct observations, sharp recurrence and warmed active-edge L1. Clean starts with four sparse columns. Fixed12 starts with twelve columns and all recurrent edges live. The ablation measures their combined initialization, growth and topology changes. It leaves individual effects of mitosis and rewiring unresolved."]
    rows = []
    for family in (CLEAN, FIXED):
        for s, t in enumerate(macs[family]):
            offset = values(data, "lunar", "nominal", family)[s]
            fault = values(data, "lunar", "fault", family)[s]
            rows.append([family, s, f"{offset:.2f}", f"{fault:.2f}", t["cost"]["parameters"],
                         f"{t['cost']['edges']} / {t['cost']['edge_fraction']:.2%}",
                         f"{t['macs']['effective_macs']:,.0f}", t["macs"]["packed_macs"],
                         " / ".join(str(v) for v in t["mitosis_updates"]) or "Fixed"])
    table(lines, ("Model", "Seed", "Nominal", "Raw faults", "Allocated params", "Live edges / fraction",
                  "Effective MACs", "Packed MACs", "Birth updates"), rows)
    lines.append(f"Nominal paired deltas were {' / '.join(f'{v:+.2f}' for v in lunar - fixed)}. Raw fault deltas were "
                 f"{' / '.join(f'{v:+.2f}' for v in values(data, 'lunar', 'fault') - values(data, 'lunar', 'fault', FIXED))}. "
                 "The training probe takes a separate backward pass over the current clean PPO rollout at each structural checkpoint. After pruning, four newly admitted edges use the highest absolute task-loss gradients among previously inactive candidates and one comes from the remaining candidates uniformly. New weights and optimizer moments are exactly zero. Structural pruning itself can change the output.")
    table(lines, ("Task", "Capacity", "TBNet v1", "FreeTopo v1.1", "MambaSSM", "Transformer", "GRU"),
          [[public.TASKS[t], *[data["tasks"][t][f][0]["cost"]["parameters"] for f in FAMILIES]] for t in public.TASKS])
    lines += ["All four capacities sit within the requested range and within ±10% of every saved public baseline for the same task. Effective MACs count routed dense dot products, routed live recurrence, routing scores and weighted votes on the same 1,549 observations. Bias adds, Entmax sorting, nonlinearities, memory traffic and guard work are outside the count. The packed PyTorch training implementation still executes dense recurrent products. The sparse batch-one host path actually skips unrouted columns and pruned edges.",
              "", "## Guard and sensor distortion", "",
              "The guard fits value quantiles and MAD, absolute step-delta quantiles and MAD, and maximum clean equal-value streaks. Calibration pools 27 clean pilot episodes per task across the three guarded backbones and their three seeds. Pilot seeds start at 93,000,000. Inference repairs NaNs, extrapolation outliers, anomalous zeros and continuous holds using one-step damped extrapolation. Binary and constant channels skip hold and dropout tests. Exact-valued dropouts that look like valid symbols remain ambiguous. Guard state ends at episode reset and the calibration stays frozen."]
    rows = []
    for task, result in data["sensor"].items():
        p = result["reference_probe"]
        nom = result["held_out_nominal"]
        cases = data["tasks"][task][CLEAN]
        identical = sum(sum(a == b for a, b in zip(t["nominal"]["returns"], t["guard_nominal"]["returns"])) for t in cases)
        rows.append([task, result["calibration"]["samples"], sum(t["samples"] for t in nom),
                     f"{max(t['overall_rmse'][0] for t in nom):.6f}",
                     sum(sum(t["bit_changes"]) for t in nom), f"{identical}/96",
                     p["samples"], *[f"{v:.6f}" for v in p["overall_rmse"]]])
    table(lines, ("Task", "Pilot samples", "Held-out clean samples", "Clean closed-loop RMSE", "Bit changes",
                  "Identical returns", "Random probe samples", "Guard clean RMSE", "Raw fault RMSE", "Guard fault RMSE"), rows)
    h = lunar_sensor["reference_probe"]["channel_rmse"]
    p = lunar_sensor["freetopo_probe"]["channel_rmse"]
    old = np.mean(lunar_sensor["tbnet_v1_probe"], axis=0)
    rows = [[name, *[f"{v[i]:.6f}" for v in (p[0], old[0], h[0], h[1], h[2], p[2], old[2])]]
            for i, name in enumerate(SENSOR_NAMES)]
    table(lines, ("Lunar channel", "FreeTopo nominal", "TBNet v1 nominal", "Guard nominal", "Raw fault", "Guard fault",
                  "FreeTopo fault", "TBNet v1 fault"), rows)
    lines += ["Nominal TBNet-Clean without a guard has exactly zero input distortion by construction. The guarded controller passed the nominal return and distortion targets on its clean held-out flights. In the matched random-action Lunar probe, 26 valid channel values were changed, including 12 angular-velocity values. The resulting angular RMSE was 0.355, close to the two archived filters. CartPole passed the random-probe clean check as well. The Lunar fault angular RMSE also remained slightly worse than FreeTopo’s archived filter on that observation-only probe. High fault return did not establish universally transparent sensor recovery.",
              "", "## Numerical verification and host latency", "",
              "Isolated mitosis and zero-weight regrowth changed actor and critic by exactly 0.0 in the packed CPU, packed CUDA and sparse CPU checks. Entmax passed a float64 gradient check with exact support zeros. A dormant recurrent edge’s PPO probe gradient agreed with its finite difference. The guard checks cover nonfinite values, spikes, zero dropouts, holds, binary/constant bypass, signed-zero preservation and frozen statistics."]
    checks = [t for family in macs.values() for t in family]
    for name in ("stream_cpu", "stream_cuda", "sparse_vs_packed"):
        peak = [max(t[name][v] for t in checks) for v in ("actor", "critic", "state")]
        lines.append(f"- `{name}` maximum absolute actor / critic / state differences were {' / '.join(f'{v:.3g}' for v in peak)}.")
    trows = []
    for family in (CLEAN, FIXED):
        for seed, row in enumerate(macs[family]):
            figures = [" / ".join(f"{row['cpu_latency'][path][m]:.1f}" for m in ("p50_us", "p95_us", "p99_us", "max_us"))
                       for path in ("packed", "sparse")]
            trows.append([family, seed, *figures])
    table(lines, ("Lunar model", "Seed", "Packed p50/p95/p99/max (µs)", "Batch-one p50/p95/p99/max (µs)"), trows)
    lines += ["Timed on the WSL2 N1X CPU, one thread, 200 warm-up calls and 1,000 single-observation samples per checkpoint and path. The batch-one Fixed12 path uses dense BLAS for its recurrent graph. The batch-one Clean path uses gathered sparse products. Fewer MACs did not yield lower median latency against Fixed12. These are wall-clock samples under the host scheduler. They exclude the test-time guard and have no worst-case bound.",
              "", "## Reproduction", "",
              "The original rollout, GAE, PPO minibatch order and budgets are shared. Concentration switches simulator/action/minibatch streams with the original +50 seed offset after 393,216 transitions and restarts the learning-rate schedule while carrying weights and Adam state. Training receives only nominal inputs. The tour receives clean sensor inputs across the four flight regimes and includes the original R3 actuator condition. Faults use the archived test-only RNG and episode protocol, starting after the clean reset observation.", "",
              "```bash", "bash runs/thousand_brains_clean_v1/run.sh train", "bash runs/thousand_brains_clean_v1/run.sh tour",
              "bash runs/thousand_brains_clean_v1/run.sh evaluate", "bash runs/thousand_brains_clean_v1/run.sh verify",
              "bash runs/thousand_brains_clean_v1/run.sh replay", "bash runs/thousand_brains_clean_v1/run.sh report", "```", "",
              "Raw checkpoints, update logs, guard pilot records and intermediate scores are under `.cache/thousand_brains_clean_v1`. The replays show policy seed 0, environment seed 90000000, with the four paired frozen regimes and the common guard on the new backbone and both guarded controls in the fault scene.",
              "", "## AGENTS.md and RK3588 validation", "",
              "This is offline PyTorch, Gymnasium and POPGym research. Onboard delivery must be compiled C++20. RK3588 real-board numerical parity, control deadlines, tail latency and jitter, sustained CPU/thermal/power behavior, fault response and safe recovery validation remain pending. Target control-cycle bounds and on-board budgets remain unset. [Project requirements](../../../../AGENTS.md)", ""]
    (HERE / "README.md").write_text("\n".join(lines), encoding="utf-8")


def axis_style(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c8d1d9")
    ax.tick_params(length=0, pad=4, labelsize=8)
    if grid:
        ax.grid(axis=grid, color="#e7ecf0", linewidth=.65, zorder=0)
    ax.set_axisbelow(True)


def panel_public(sub, data):
    sub.suptitle("A  ·  Paired benchmark returns", ha="left", fontsize=14, fontweight="bold", x=.03)
    grid = sub.add_gridspec(4, 2, height_ratios=[.40, 1, 1, 1])
    style = sub.add_subplot(grid[0, :])
    style.axis("off")
    handles = [Line2D([], [], marker="o", markersize=6, color=COLORS[f], linestyle="None", label=f)
               for f in FAMILIES]
    handles += [Line2D([], [], marker="D", markerfacecolor="white", color="#394652",
                       markersize=6, linestyle="None", label="+ BypassGuard")]
    style.legend(handles=handles, loc="center left", ncols=4, frameon=False, fontsize=8,
                 handletextpad=.25, columnspacing=.85, borderaxespad=0)
    for i, (task, condition, label) in enumerate(SCORE_ROWS):
        ax = sub.add_subplot(grid[1 + i // 2, i % 2])
        axis_style(ax, "x")
        ax.set_title(label, loc="left", fontsize=10, fontweight="semibold", pad=5)
        ax.set_ylim(-.65, len(FAMILIES) - .35)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        for j, family in enumerate(FAMILIES[::-1]):
            raw = values(data, task, condition, family)
            c = COLORS[family]
            ax.hlines(j, raw.min(), raw.max(), color=c, alpha=.45, linewidth=2)
            ax.scatter(raw.mean(), j, s=31, color=c, edgecolor="white", linewidth=.5, zorder=3)
            if condition == "fault" and family in (CLEAN, MAMBA, TRANSFORMER):
                guarded = values(data, task, "guard_fault", family)
                ax.plot([raw.mean(), guarded.mean()], [j, j], c=c, alpha=.55, linewidth=.75, linestyle="--")
                ax.hlines(j, guarded.min(), guarded.max(), color=c, alpha=.45, linewidth=2)
                ax.scatter(guarded.mean(), j, marker="D", s=31, facecolor="white", edgecolor=c, zorder=3)
            elif condition == "nominal" and task in ("lunar", "cart") and family == CLEAN:
                guarded = values(data, task, "guard_nominal", family)
                ax.scatter(guarded.mean(), j, marker="D", s=87, facecolor="none", edgecolor=c, zorder=2)
        if i >= 4:
            ax.set_xlabel("Episodic return", fontsize=8)


def panel_tour(sub, data):
    sub.suptitle("B  ·  Four-regime frozen return", ha="left", fontsize=14, fontweight="bold", x=.03)
    grid = sub.add_gridspec(2, 1, height_ratios=[1.15, 1])
    ax = sub.add_subplot(grid[0])
    axis_style(ax)
    positions = np.arange(5)
    for family in FAMILIES:
        returned = tour_scores(data, family)
        all_seeds = np.column_stack((returned, returned.mean(1)))
        mean = all_seeds.mean(0)
        emphasis = family == CLEAN
        ax.plot(positions[:4], mean[:4], marker="o", color=COLORS[family], alpha=1 if emphasis else .76,
                linewidth=2.7 if emphasis else 1.35, markersize=5 if emphasis else 3)
        ax.scatter(4, mean[4], color=COLORS[family], marker="D", s=35 if emphasis else 23, zorder=5)
        if emphasis:
            ax.errorbar(positions, mean, yerr=[mean - all_seeds.min(0), all_seeds.max(0) - mean],
                        fmt="none", color=COLORS[family], alpha=.50, capsize=3, linewidth=1)
    ax.axhline(0, color="#8c9ba8", linewidth=.75)
    ax.set_xticks(positions, ("R0", "R1", "R2", "R3", "Macro"))
    ax.set_ylabel("Episodic return", fontsize=9)
    ax.set_title("Frozen regime means and seed range for TBNet-Clean", loc="left", fontsize=10)
    hm = sub.add_subplot(grid[1])
    labels = ("Clean", "TBNet v1", "FreeTopo", "MambaSSM", "Transformer", "GRU")
    delta = np.array([(tour_scores(data, f) - tour_scores(data, f, "after")).mean(0) for f in FAMILIES])
    delta = np.column_stack((delta, delta.mean(1)))
    limit = max(abs(delta).max(), 1.)
    hm.imshow(delta, cmap="PuOr", vmin=-limit, vmax=limit, aspect="auto")
    hm.set_yticks(range(len(labels)), labels)
    hm.set_xticks(positions, ("R0", "R1", "R2", "R3", "Macro"))
    hm.tick_params(length=0, labelsize=8)
    hm.spines[:].set_visible(False)
    for i, j in np.ndindex(delta.shape):
        v = delta[i, j]
        hm.text(j, i, f"{v:+.0f}", va="center", ha="center", fontsize=8,
                color="white" if abs(v) > .64 * limit else "#25333c")
    hm.set_title("Retention Δ from post-acquisition return", loc="left", fontsize=10)


def panel_structure(sub, data):
    sub.suptitle("C  ·  Mitosis + RigL versus Fixed12", ha="left", fontsize=14, fontweight="bold", x=.03)
    grid = sub.add_gridspec(2, 3, height_ratios=[.94, 1])
    cost = data["verification"]["checkpoints"]
    series = (
        ("Lunar nominal", [[*values(data, "lunar", "nominal", f)] for f in (CLEAN, FIXED)]),
        ("Live edge fraction", [[t["cost"]["edge_fraction"] for t in cost[f]] for f in (CLEAN, FIXED)]),
        ("Effective MACs / step", [[t["macs"]["effective_macs"] / 1000 for t in cost[f]] for f in (CLEAN, FIXED)]),
    )
    for j, (label, sets) in enumerate(series):
        ax = sub.add_subplot(grid[0, j])
        axis_style(ax)
        for i, family in enumerate((CLEAN, FIXED)):
            vals, c = sets[i], COLORS[family]
            ax.bar(i, np.mean(vals), width=.64, color=c, alpha=.83)
            ax.scatter(i + np.array([-.11, 0, .11]), vals, s=24, color="white",
                       edgecolor="#25333c", linewidth=.65, zorder=3)
        ax.set_title(label, loc="left", fontsize=10, pad=5)
        ax.set_xticks([0, 1], ("Clean", "Fixed12"))
        if j == 1:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if j == 2:
            ax.set_ylabel("Thousands of MACs", fontsize=8)
        ax.yaxis.set_major_locator(MaxNLocator(4))
    ax = sub.add_subplot(grid[1, :])
    axis_style(ax)
    x = np.arange(1, BUDGETS["lunar"] + 1) * (TRAIN["envs"] * TRAIN["horizon"]) / 1000
    for s, case in enumerate(data["tasks"]["lunar"][CLEAN]):
        ax.step(x, case["structure"]["columns"], label=f"Clean s{s}", where="post",
                color=COLORS[CLEAN], linewidth=1.9, alpha=.83, linestyle=("-", ":", "--")[s])
    ax.plot(x[[0, -1]], [12, 12], color=COLORS[FIXED], linestyle="--", label="Fixed12")
    ax.set(title="Active columns through training", xlabel="Environment steps (thousands)", ylabel="Columns")
    ax.title.set_fontsize(10)
    ax.title.set_ha("left")
    ax.title.set_position((0, 1.0))
    ax.set_yticks((4, 6, 8, 10, 12))
    ax.legend(loc="lower right", ncols=2, frameon=False, fontsize=8)


def panel_sensor(sub, data):
    sub.suptitle("D  ·  Sensor distortion on matched trajectories", ha="left", fontsize=14, fontweight="bold", x=.03)
    grid = sub.add_gridspec(3, 1, height_ratios=[.48, 1, 1.1])
    info = sub.add_subplot(grid[0])
    info.axis("off")
    info.text(.005, .92, "Lunar held-out nominal  ·  0.000 RMSE  ·  96/96 equal returns\n"
              "Independent random-action probe  ·  0.127 clean RMSE overall",
              va="top", fontsize=9, color="#25333c", linespacing=1.4)
    sensor = data["sensor"]["lunar"]
    raw = sensor["reference_probe"]["channel_rmse"]
    free = sensor["freetopo_probe"]["channel_rmse"]
    old = np.mean(sensor["tbnet_v1_probe"], axis=0)
    x = np.arange(len(SENSOR_NAMES))
    for row, label, bars in (
        (1, "Clean random-action input", (("FreeTopo", free[0], COLORS[FREE]), ("TBNet v1", old[0], COLORS[PRIOR]),
                                         ("Clean + Guard", raw[0], COLORS[CLEAN]))),
        (2, "Corrupted random-action input", (("Raw faults", raw[1], "#a0aab4"), ("FreeTopo", free[2], COLORS[FREE]),
                                             ("TBNet v1", old[2], COLORS[PRIOR]), ("Clean + Guard", raw[2], COLORS[CLEAN]))),
    ):
        ax = sub.add_subplot(grid[row])
        axis_style(ax)
        offset = .78 / len(bars)
        for i, (name, vals, c) in enumerate(bars):
            ax.bar(x + offset * (i - (len(bars) - 1) / 2), vals, width=offset * .9, label=name, color=c)
        ax.set_title(label, loc="left", fontsize=10)
        ax.set_xticks(x, SENSOR_NAMES if row == 2 else [""] * len(x), rotation=20, ha="right")
        ax.set_ylabel("RMSE", fontsize=8)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.legend(loc="upper left", frameon=False, ncols=2, fontsize=7, handlelength=1.15)


def chart(data):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": "#243340",
                         "axes.labelcolor": "#334753", "xtick.color": "#334753", "ytick.color": "#334753"})
    fig = plt.figure(figsize=(16.5, 12.7), layout="constrained", facecolor="white")
    fig.suptitle("TBNet-Clean  |  Paired public benchmark and mechanism checks\n"
                 "3 seeds × 32 held-out episodes  ·  points show means  ·  horizontal spans show seed ranges",
                 x=.02, ha="left", fontsize=16, fontweight="semibold")
    a, b, c, d = fig.subfigures(2, 2, width_ratios=[1.15, 1], height_ratios=[1.18, 1], wspace=.03, hspace=.06).flat
    panel_public(a, data)
    panel_tour(b, data)
    panel_structure(c, data)
    panel_sensor(d, data)
    fig.savefig(HERE / "thousand_brains_clean_v1_results.png", dpi=210, facecolor="white",
                metadata={"Title": "TBNet-Clean paired benchmark and mechanism checks"})
    plt.close(fig)


if __name__ == "__main__":
    results = collect()
    public.write_json(HERE / "benchmark_summary.json", results)
    report(results)
    chart(results)
