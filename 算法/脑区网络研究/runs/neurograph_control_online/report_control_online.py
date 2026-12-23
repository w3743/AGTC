"""Aggregate measured returns and native evidence, and render publication panels."""
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ROOT = HERE.parents[3]
CACHE = ROOT / ".cache" / HERE.name
SEEDS = (0, 1, 2)
RAW = ("nominal", "sensor_faults", "heavy_wind", "composite")
FAIR = RUNS / "axiomnet_v3" / "lunar_fair_baselines.json"
V4 = RUNS / "neurograph_v4" / "benchmark_summary.json"
OMNI = RUNS / "omnitopo_v1" / "benchmark_summary.json"
PARITY = HERE / "rk3588_v4_closure.json"
PROBE = HERE / "motor_core_probe.json"
TOUR_FAMILIES = ("OmniTopo", "CausalTransformer", "MambaSSM", "GRU")
MODES = ("nnls", "argmax", "nnls_guarded", "argmax_guarded")
KEYS = ("R0", "R1", "R2", "R3", "Macro")
MOTOR, ANCESTOR = "NeuroGraphMotorCore", "NeuroGraphV4-SelfOrg"
LABEL = {MOTOR: "MotorCore", ANCESTOR: "NeuroGraph v4", "AxiomV3-Unified": "AxiomV3-Unified",
         "CausalTransformer": "Transformer", "MambaSSM": "MambaSSM", "GRU": "GRU", "OmniTopo": "OmniTopo v1"}
COLOR = dict(zip(LABEL, ("#007A70", "#677284", "#33386D", "#CB7A39", "#9B6387", "#8E9270", "#315D95")))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source(path):
    with path.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=digest)


def metric(values, seeds=SEEDS):
    values = list(values)
    return dict(mean=mean(values), sample_sd=stdev(values) if len(values) > 1 else None,
                seed_means=values, seeds=list(seeds))


def records(path_for):
    return {i: load(p) for i in SEEDS if (p := path_for(i)).is_file()}


def rollup(rows, getter):
    return metric((getter(row) for row in rows.values()), rows) if rows else None


def tour_metrics(rows, mode):
    output = {f"R{i}": rollup(rows, lambda row: row["returned"][mode][i]["mean"]) for i in range(4)}
    output["Macro"] = rollup(rows, lambda row: mean(x["mean"] for x in row["returned"][mode]))
    return output


def collect():
    probe = load(PROBE)
    arm = probe["winner"]
    raw = records(lambda i: CACHE / "motor" / arm / f"s{i}" / "summary.json")

    def guards(family):
        return records(lambda i: CACHE / "guarded" / family / f"s{i}" / "guarded.json")

    guarded = guards(arm)
    if any(row["parameters"] != probe["geometry"]["parameters"] or
           row["transitions"] != probe["transitions_per_arm"] for row in raw.values()):
        raise ValueError("MotorCore score budget differs from the probe")
    control = {MOTOR: dict(parameters=probe["geometry"]["parameters"],
                           raw={r: rollup(raw, lambda row: row["regimes"][r]["mean"]) for r in RAW},
                           guarded={r: rollup(guarded, lambda row: row["regimes"][r]["mean"]) for r in RAW},
                           raw_trials=raw, guard_trials=guarded)}
    fair, v4, omni = (load(path) for path in (FAIR, V4, OMNI))

    def compare_control(family, parameters, scores):
        measured = guards(family)
        control[family] = dict(parameters=parameters, raw=scores,
                               guarded={r: rollup(measured, lambda x: x["regimes"][r]["mean"])
                                        for r in RAW[:2]}, guard_trials=measured)

    for family, row in fair["models"].items():
        compare_control(family, row["parameters"], row["regimes"])
    task = v4["tasks"]["LunarLander-v3"]
    compare_control(ANCESTOR, task["allocation"]["parameters"], {
        x["regime"]: metric(x["selforg"]["values"][str(i)] for i in SEEDS) for x in task["comparison"]
    })

    suites = {}
    for suite, reference in (("standard", omni["standard"]["1"]), ("composition", omni["composition"])):
        trials = records(lambda i: CACHE / "tour" / suite / f"s{i}" / "tour.json")
        result = {MOTOR: {mode: tour_metrics(trials, mode) for mode in MODES}}
        for family in TOUR_FAMILIES:
            cases = dict(zip(SEEDS, reference[family], strict=True))
            result[family] = {
                mode: tour_metrics(cases, archived_mode)
                for mode, archived_mode in (("nnls", "nnls" if family == "OmniTopo" else "raw"),
                                            ("argmax", "argmax"), ("nnls_guarded", "guarded"))
                if archived_mode in cases[0]["returned"]
            }
        suite_data = dict(comparison=result, motor_trials=trials)
        if suite == "composition":
            suite_data["paired_nnls_minus_argmax"] = {
                mode: rollup(trials, lambda row: row["returned"][mode][3]["mean"]
                             - row["returned"][opposite][3]["mean"])
                for mode, opposite in (("nnls", "argmax"), ("nnls_guarded", "argmax_guarded"))
            }
            suite_data["omnitopo_paired_nnls_minus_argmax"] = rollup(
                dict(zip(SEEDS, reference["OmniTopo"], strict=True)),
                lambda row: row["returned"]["nnls"][3]["mean"] - row["returned"]["argmax"][3]["mean"])
        suites[suite] = suite_data
    parity = load(PARITY) if PARITY.is_file() else {}
    complete = (set(raw) == set(guarded) == set(SEEDS)
                and all(len(s["motor_trials"]) == 3 for s in suites.values())
                and all(len(x["guard_trials"]) == 3 for x in control.values())
                and "MotorCore" in parity.get("cases", {}) and parity.get("legacy_ngv3") is not None)
    protocols = dict(
        matched_control={key: fair[key] for key in ("train_envs", "horizon", "updates", "transitions_per_seed",
                                                  "evaluation_episodes_per_seed_and_regime", "evaluation_seed_rule",
                                                  "initial_learning_rate", "ppo_epochs", "minibatches_per_epoch",
                                                  "reward_scale")},
        tours={key: omni["protocol"][key] for key in
               ("standard", "standard_r3_side_thruster_duty", "composition", "composition_training_regimes",
                "tour_updates", "episodes", "seeds", "trainer", "lunar_guard_calibration_sha256")},
    )
    return dict(status="complete" if complete else "in_progress", rk3588_real_board_acceptance="pending",
                selected_readout=arm,
                sources={key: source(path) for key, path in
                         (("motor_probe", PROBE), ("fair_lunar", FAIR), ("neurograph_v4", V4), ("omnitopo_v1", OMNI))},
                probe_geometry=probe["geometry"], protocols=protocols, control=control, tours=suites,
                parity_source=source(PARITY) if parity else None), probe, parity


def fmt(row):
    if row is None:
        return "—"
    if row["sample_sd"] is None:
        return f"{row['mean']:.2f} (n={len(row['seed_means'])})"
    return f"{row['mean']:.2f} ± {row['sample_sd']:.2f}"


def value(row):
    return row["mean"] if row else float("nan")


def table(lines, headers, rows):
    lines.extend(["| " + " | ".join(headers) + " |",
                  "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |"])
    lines.extend("| " + " | ".join(str(x) for x in row) + " |" for row in rows)
    lines.append("")


def native_rows(parity):
    for name, item in parity.get("cases", {}).items():
        yield name, item, item["parity"]["max_abs_diff"]
        if "full_policy" in item:
            full = item["full_policy"]
            yield "MotorCore full policy", full, max(full[key]["max_abs_diff"]
                                                     for key in ("box2d_parity", "synthetic_parity"))


def mode_label(family, mode):
    if family in TOUR_FAMILIES[1:]:
        return {"nnls": "raw", "nnls_guarded": "guarded"}.get(mode, mode)
    return mode


def write_readme(data, probe, parity):
    g = probe["geometry"]
    platform = probe["arms"][probe["winner"]]["provenance"]
    lines = ["# NeuroGraphMotorCore online control", "", f"Evidence status **{data['status']}**.", "",
             "## Matched LunarLander-v3 PPO", "",
             f"The fixed graph uses two active columns at width {g['width']} with a {g['inner']}-unit "
             f"SwiGLU FFN and {g['parameters']:,} policy parameters. Both columns use a four-tap causal convolution. "
             "D0 feeds G1 through a same-tick modulatory bridge. G1 feeds D0's apical compartment on the next tick. "
             "Both receive basal input from the encoder. D0 has no self-loop. The graph has no halting gate or "
             "dormant column slots. The fixed-size router still allocates entries for masked edges.", "",
             f"The local learner used {platform['gpu']} with CUDA {platform['cuda']}, PyTorch "
             f"{platform['torch']} and Python {platform['python']}. The evaluation uses CPU Box2D.", "",
             "Both seed-0 arms used the archived pressure PPO trainer with 513 updates, 64 environments, horizon 32, "
             "four epochs and two minibatches per update. Each arm saw 1,050,624 transitions. ResidualReadout adds "
             "the tanh encoder output to the normalized graph readout before the actor and critic. The critic trains "
             "on reward scaled by 0.01. The selection metric uses unscaled episode returns.", ""]
    table(lines, ("Seed-0 arm", "Nominal", "Faults", "Heavy wind", "Composite"),
          [(arm, *(f"{row['regimes'][r]['mean']:.2f}" for r in RAW)) for arm, row in probe["arms"].items()])
    lines += [f"Selected **{probe['winner']}** by mean nominal return. The full comparison reuses its seed-0 trial. "
              "Seed 0 participates in selection. Seeds 1 and 2 evaluate the locked arm. "
              "[Per-episode returns and match details](motor_core_probe.json)", "",
              "Mean ± sample SD over training-seed means. Each seed mean uses 32 matched held-out episodes. "
              "The archived NeuroGraph v4 and fair baseline tables supply raw reference scores. Guarded reference "
              "scores are local checkpoint replays. The raw composite here adds reduced left-thruster authority "
              "to the heavy-wind gravity and wind setting. The tour's unseen composite uses a different protocol.", ""]
    rows = []
    for family, row in data["control"].items():
        columns = [fmt(series.get(regime)) for regime in RAW for series in (row["raw"], row["guarded"])]
        rows.append((LABEL[family], f"{row['parameters']:,}", *columns))
    table(lines, ("Policy", "Parameters", "Nominal", "Nominal guarded", "Faults", "Faults guarded",
                  "Heavy wind", "Heavy wind guarded", "Composite", "Composite guarded"), rows)
    control = data["control"][MOTOR]
    if control["raw"]["nominal"]:
        nominal = value(control["raw"]["nominal"])
        axiom = value(data["control"]["AxiomV3-Unified"]["raw"]["nominal"])
        old = value(data["control"][ANCESTOR]["raw"]["nominal"])
        lines += [f"MotorCore's nominal mean of {nominal:.2f} is {nominal - axiom:+.2f} versus AxiomV3-Unified "
                  f"and {nominal - old:+.2f} versus NeuroGraph v4. The comparison with v4 changes both "
                  "backbone allocation and readout.", ""]
    lines += ["Sensor error uses ground truth from the same visited frames as the injected and repaired observations. "
              "Closed-loop return comparisons pair episode seeds and policy sampling draws. Each policy generates its "
              "own trajectory. The guard uses the archived calibration and kinematic veto.", ""]
    rows = []
    for seed, case in control["guard_trials"].items():
        nom, fault = [case["regimes"][r]["sensor_audit"] for r in RAW[:2]]
        rows.append((seed, f"{nom['guarded_rmse']:.4f}", nom["guarded_changed_values"], nom["channel_values"],
                     f"{fault['raw_rmse']:.6f}", f"{fault['guarded_rmse']:.6f}"))
    table(lines, ("Seed", "Nominal guarded RMSE", "Nominal values changed", "Nominal values checked",
                  "Injected fault RMSE", "Repaired fault RMSE"), rows)
    lines += ["## Frozen-return tour and zero-shot composition", "",
              "Both tours use the archived simulator, PPO recipe and held-out streams. Each visited regime has "
              "128 updates at 64 × 32 transitions per update. Standard visits R0 to R3. Composition visits R0, "
              "gravity-only R1 and crosswind-only R2, then scores their joint perturbation in R3 after freezing. "
              "The MotorCore base is frozen throughout, so R0 fits the nominal forward predictor. The archived "
              "OmniTopo protocol also updates its base in R0. Standard R3 reduces left-side thruster duty. "
              "The composition test combines gravity −11.8 with wind power 19 and zero turbulence.", "",
              "The 343-parameter causal forward model uses the preceding observation and commanded action. "
              "Action-stratified residuals and the known residual span drive novelty without regime input. "
              "MemoryCurve v2 manages acquisition, consolidation and spacing. NNLS mixes residuals with nonnegative "
              "coefficients. Argmax applies a unit coefficient to the strongest positive expert.", ""]
    standard = data["tours"]["standard"]["comparison"]
    table(lines, ("Standard frozen return", "Mode", *KEYS),
          [(LABEL[f], mode_label(f, m), *(fmt(values[r]) for r in KEYS)) for f, modes in standard.items()
           for m, values in modes.items()])
    comp = data["tours"]["composition"]
    table(lines, ("Unseen composite R3", "NNLS / baseline raw", "Argmax", "NNLS / baseline guarded", "Argmax guarded"),
          [(LABEL[f], *(fmt(modes.get(m, {}).get("R3")) for m in MODES))
           for f, modes in comp["comparison"].items()])
    pairs = [("MotorCore", mode, result) for mode, result in comp["paired_nnls_minus_argmax"].items()]
    pairs.append(("OmniTopo v1", "raw", comp["omnitopo_paired_nnls_minus_argmax"]))
    table(lines, ("Paired NNLS minus argmax", "Input", "Return difference", "Per-seed differences"),
          [(f, m, fmt(r), ", ".join(f"{x:+.2f}" for x in r["seed_means"]) if r else "—") for f, m, r in pairs])
    lines += ["The birth check applies coefficient 0.73 to the new bank and compares actor logits, critic and "
              "recurrent tensors bitwise over all 64 rollout rows. Frozen weights are checked after each PPO update "
              "and after each optimizer minibatch. Consolidated forward predictors are checked around each update. "
              "Base-only R0 replays match the initial episode returns exactly in every completed tour. Routed R0 "
              "can differ when a specialist receives weight during a nominal flight.", ""]
    rows = []
    for suite, result in data["tours"].items():
        for seed, case in result["motor_trials"].items():
            births = [e for e in case["events"] if e["event"][1] == "recruit"]
            kinds = [e["event"][1] for e in case["events"] if e["event"][2] > 0]
            size = births[0]["new_parameters"] if births else 0
            rows.append((suite, seed, ", ".join(f"R{e['phase']}" for e in births) or "—",
                         max((e["birth_max_abs"] for e in births), default="—"),
                         all(e["birth_bitwise"] for e in births) if births else "—",
                         f"{size:,} ({size / g['parameters']:.2%})" if size else "—",
                         kinds.count("consolidate"), kinds.count("spacing"),
                         sum(k in ("natural_death", "pressure_eviction", "unfinished_retired") for k in kinds),
                         case["ppo_update_freeze_checks"], case["optimizer_step_freeze_checks"],
                         f"{case['base_only_r0']['mean']:.2f}"))
    table(lines, ("Tour", "Seed", "Birth phases", "Max birth delta", "Birth bits", "Params per birth", "Consolidated",
                  "Spacing", "Retired", "Update checks", "Minibatch checks", "Base-only R0"), rows)
    composition_trials = comp["motor_trials"]
    if len(composition_trials) == 3:
        incomplete = [str(seed) for seed, case in composition_trials.items()
                      if sum(e["event"][1] == "recruit" for e in case["events"]) < 2]
        if incomplete:
            lines += ["The composition detector made fewer than two specialist births in seed "
                      + ", ".join(incomplete) + ". The zero-shot result includes that checkpoint.", ""]
    standard_trials = data["tours"]["standard"]["motor_trials"]
    for seed, case in standard_trials.items():
        phases = [e["phase"] for e in case["events"] if e["event"][1] == "recruit"]
        if phases != [1, 2, 3]:
            lines += [f"Standard seed {seed} recruited in " + ", ".join(f"R{n}" for n in phases)
                      + ". Birth phases are assigned from the simulator log after the detector acts.", ""]
    lines += ["## Native ARM64 C++20 verification", "",
              "**RK3588 real-board acceptance is pending.** The C++20 NEON tests used a pinned local ARM64 WSL2 "
              "vCPU with Cortex-A76 build flags. The tests exercise batch-one streaming. Board deadlines, latency "
              "limits, resource contention, thermals, power, long-duration fault and recovery tests, and worst-case "
              "execution bounds remain pending. The nominal 512 KiB L2 comparison uses runtime object size and "
              "excludes other code, stacks and cache occupancy. Python serves offline training, replay and reporting.", "",
              "The FP32 maximum-absolute-error gate is strictly below 1e-5. The archived v4 task exports exercise "
              "backbone features. MotorCore also replays encoder-through-heads on synthetic input and clean Box2D "
              "observations. Time includes timer overhead. Heap counts use direct allocation hooks with positive "
              "controls. Raw timing and replay artifacts are indexed by hash in the closure JSON.", ""]
    table(lines, ("Export", "Max FP32 error", "Parity", "p50 / p95 / p99 (µs)", "Static KiB", "C++ / C allocations"),
          [(label, f"{peak:.3g}", "pass" if peak < parity["parity_limit_strict"] else "fail",
            " / ".join(f"{entry['latency'][p + '_us']:.3f}" for p in ("p50", "p95", "p99")),
            f"{entry['latency']['static_kib']:.2f}", f"{entry['allocation']['step_new']} / {entry['allocation']['step_c']}")
           for label, entry, peak in native_rows(parity)])
    a4 = parity.get("cases", {}).get("A4", {})
    if diagnostic := a4.get("drift_diagnostic"):
        embedded = diagnostic["token_embedding_replay"]
        lines += [f"A4 exceeded the streaming stress gate at tick {diagnostic['free_running_peak_tick']}. "
                  "With native carry supplied to PyTorch before each tick, the maximum error was "
                  f"{diagnostic['same_state_max_abs_diff']:.3g}. The replay of {embedded['ticks']} actual "
                  f"A4 token embeddings had a maximum error of {embedded['max_abs_diff']:.3g}. "
                  "This localizes the failed stress gate to accumulated recurrent disagreement and leaves "
                  "full NGV4FP32 stress closure open for this checkpoint.", ""]
    if legacy := parity.get("legacy_ngv3"):
        lines += [f"The NGV3FP32 regression ran {len(legacy['parity'])} cases and "
                  f"{'passed' if legacy['passes'] else 'failed'} the regression gates, including allocation and lifecycle. "
                  "[Native runtime closure evidence](rk3588_v4_closure.json)", ""]
    fence = chr(96) * 3
    lines += ["## Reproduction", "", "Run from this worktree in WSL2.", "", fence + "bash",
              'run="算法/脑区网络研究/runs/neurograph_control_online/local.sh"',
              'bash "$run" motor_core all', 'bash "$run" run_control_tour --include-guarded-baselines',
              'bash "$run" ngv4_rk3588_verify', 'bash "$run" report_control_online', fence, "",
              "[Benchmark data and archived source hashes](benchmark_summary.json)", "",
              "![Control returns, online adaptation, and ARM64 streaming verification](control_online_results.png)", ""]
    (HERE / "README.md").write_text("\n".join(lines), encoding="utf-8")


def grouped(ax, labels, series):
    x = np.arange(len(labels))
    stride = .76 / len(series)
    for j, (label, color, items) in enumerate(series):
        means = [value(cell) for cell in items]
        errors = [(cell["sample_sd"] or 0) if cell else 0 for cell in items]
        ax.bar(x + (j - (len(series) - 1) / 2) * stride, means, stride * .91, yerr=errors,
               capsize=2.2, color=color, label=label, error_kw={"elinewidth": .85})
    ax.set_xticks(x, labels)
    ax.axhline(0, lw=.8, color="#546575")
    ax.set_ylabel("单局平均回报")


def legend(ax, columns, anchor=-.12):
    ax.legend(ncol=columns, loc="upper center", bbox_to_anchor=(.5, anchor), frameon=False, fontsize=9)


def figure(data, parity):
    import matplotlib.font_manager as fm
    for fp in ("/mnt/c/Windows/Fonts/msyh.ttc", "/mnt/c/Windows/Fonts/msyhbd.ttc"):
        if Path(fp).is_file():
            fm.fontManager.addfont(fp)
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                         "grid.alpha": .18, "axes.titlesize": 13})
    fig = plt.figure(figsize=(15.5, 12.8), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=(1.03, 1.15, 1), width_ratios=(1.2, 1))

    ax = fig.add_subplot(grid[0, :])
    ax.set_title("同预算 LunarLander-v3 闭环 PPO 对比（62K 参数）", loc="left", weight="bold")
    grouped(ax, ("名义工况", "传感故障（裸测）", "传感故障（+守卫）", "强风工况"), [
        (LABEL[f], COLOR[f], [row["raw"]["nominal"], row["raw"]["sensor_faults"],
                              row["guarded"].get("sensor_faults"), row["raw"]["heavy_wind"]])
        for f, row in data["control"].items()])
    legend(ax, 6)

    ax = fig.add_subplot(grid[1, 0])
    ax.set_title("标准四工况巡游 · 冻结测试回报", loc="left", weight="bold")
    modes = data["tours"]["standard"]["comparison"]
    series = [("MotorCore NNLS", COLOR[MOTOR], [modes[MOTOR]["nnls"][r] for r in KEYS]),
              ("MotorCore 硬切换", "#83B1A7", [modes[MOTOR]["argmax"][r] for r in KEYS])]
    series.extend((LABEL[f], COLOR[f], [modes[f]["nnls"][r] for r in KEYS]) for f in TOUR_FAMILIES)
    grouped(ax, ("R0 标称", "R1", "R2", "R3 故障", "宏平均"), series)
    legend(ax, 3)

    ax = fig.add_subplot(grid[1, 1])
    ax.set_title("未见复合工况（重力 + 侧风）零样本叠加", loc="left", weight="bold")
    modes = data["tours"]["composition"]["comparison"]
    families = (MOTOR, *TOUR_FAMILIES)
    grouped(ax, [LABEL[f] for f in families], [
        ("NNLS / 基线裸测", "#26776E", [modes[f]["nnls"]["R3"] for f in families]),
        ("硬切换 Argmax", "#B28350", [modes[f].get("argmax", {}).get("R3") for f in families]),
    ])
    legend(ax, 2)

    speed, error = [fig.add_subplot(grid[2, i]) for i in range(2)]
    speed.set_title("ARM64 C++20 NEON 单核流式延迟", loc="left", weight="bold")
    error.set_title("PyTorch 对 C++20 FP32 逐拍回放误差", loc="left", weight="bold")
    entries = list(native_rows(parity))
    y = np.arange(len(entries))
    zh_map = {"MotorCore": "MotorCore 骨干", "MotorCore full policy": "MotorCore 全链路策略"}
    labels = [zh_map.get(label, label) for label, _, _ in entries]
    if entries:
        for q, color, marker in (("p50", "#007A70", "o"), ("p95", "#495AAC", "s"), ("p99", "#BD7339", "^")):
            speed.scatter([entry["latency"][q + "_us"] for _, entry, _ in entries], y,
                          marker=marker, color=color, label=q)
        legend(speed, 3, -.14)
        peaks = [peak for _, _, peak in entries]
        limit = parity["parity_limit_strict"]
        error.scatter(peaks, y, c=["#007A70" if peak < limit else "#AA3C36" for peak in peaks])
        diagnostic = parity["cases"].get("A4", {}).get("drift_diagnostic")
        if diagnostic:
            error.scatter(diagnostic["token_embedding_replay"]["max_abs_diff"], labels.index("A4"),
                          marker="D", facecolors="none", edgecolors="#007A70", label="A4 真实词元回放")
        error.axvline(limit, ls="--", lw=1, color="#AA3C36", label="严格门限 1e-5")
        error.set_xscale("log")
        legend(error, 2 if diagnostic else 1, -.14)
    for ax in (speed, error):
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
    speed.set_xlabel("单拍延迟（µs/拍，越低越好）")
    error.set_xlabel("最大绝对误差（对数坐标）")
    fig.suptitle("NeuroGraph 满宽运动控制、四工况在线持续学习与 ARM64 C++20 端侧实测\n"
                 "柱高为 3 训练种子均值 ± 样本标准差 · 本地 ARM64 零堆分配原生回放",
                 x=.02, ha="left", fontsize=15.5, weight="bold")
    fig.savefig(HERE / "control_online_results.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    data, probe, parity = collect()
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    if len(text.encode("utf-8")) >= 2_000_000:
        raise ValueError("Benchmark summary exceeded 2 MB")
    (HERE / "benchmark_summary.json").write_text(text, encoding="utf-8")
    write_readme(data, probe, parity)
    figure(data, parity)


if __name__ == "__main__":
    main()
