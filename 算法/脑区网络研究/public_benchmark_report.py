"""Write the benchmark report directly from the complete evaluated cohort."""

import json
from pathlib import Path

import numpy as np

from public_benchmark import ROOT, TASKS, UPDATES
from public_benchmark_models import MODELS


def statistic(values, decimals=2):
    x = np.asarray(values)
    return f"{x.mean():.{decimals}f} ± {x.std(ddof=1):.{decimals}f}"


def cell(values, decimals=2):
    seeds = " / ".join(f"{x:.{decimals}f}" for x in values)
    return f"{seeds}<br>**{statistic(values, decimals)}**"


def table(lines, columns, data):
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join(["---"] + ["---:"] * (len(columns) - 1)) + " |")
    for r in data:
        lines.append("| " + " | ".join(r) + " |")
    lines.append("")


def trial_metric(trials, field, metric="mean"):
    return np.array([trial[field][metric] for trial in trials])


def verdict_line(label, vals, decimals):
    ordered = sorted(MODELS, key=lambda family: vals[family].mean(), reverse=True)
    beats = [family for family in ordered if vals[family].mean() > vals["FreeTopo"].mean()]
    if beats:
        best = beats[0]
        diff = vals[best] - vals["FreeTopo"]
        seed_count = int((diff > 0).sum())
        rivals = (beats[0] if len(beats) == 1 else
                  ", ".join(beats[:-1]) + (", and " if len(beats) > 2 else " and ") + beats[-1])
        return (f"- **{label}.** {rivals} beat FreeTopo by three-seed mean. {best} led "
                f"with {vals[best].mean():.{decimals}f} versus {vals['FreeTopo'].mean():.{decimals}f} "
                f"and scored higher in {seed_count}/3 paired seeds.")
    if ordered[0] == "FreeTopo" and all(vals["FreeTopo"].mean() > vals[p].mean() for p in ordered[1:]):
        best = ordered[1]
        diff = vals["FreeTopo"] - vals[best]
        return (f"- **{label}.** FreeTopo led by mean at {vals['FreeTopo'].mean():.{decimals}f}, "
                f"ahead of {best} at {vals[best].mean():.{decimals}f} in "
                f"{int((diff > 0).sum())}/3 paired seeds.")
    return f"- **{label}.** FreeTopo shared the highest three-seed mean."


def describe_training(data):
    lines = []
    directory = Path(".cache/public_logs")
    for title, filename in (
        ("Initial PPO", "train"), ("Continual tour", "tour"), ("Concentration continuation", "extend-cards")
    ):
        path = directory / f"provenance-{filename}.log"
        if path.exists():
            sha = path.read_text(encoding="utf-8").splitlines()[0]
            lines.append(f"| {title} | `{sha}` | `bash public_benchmark_run.sh {filename}` |")
    repair = directory / "provenance-sensor-fix.log"
    if repair.exists():
        sha = repair.read_text(encoding="utf-8").strip()
        lines.append(f"| FreeTopo LunarLander reruns after buffer fix | `{sha}` | "
                     "`public_benchmark.py train --task lunar --family FreeTopo`, then tour per seed |")
    return lines


def report(data):
    lunar = data["tasks"]["lunar"]["models"]
    lines = [
        "# FreeTopo on public PPO benchmarks", "",
        "Three paired training seeds per model, with 32 held-out episodes per seed and condition. "
        "The training task, transition count, PPO schedule and scoring code were shared within each cohort.",
        "", "## Results and replay", "",
        "![Public benchmark results](public_benchmarks_v1_results.png)", "",
        "- [Interactive replay](public_benchmarks_replay.html) · four LunarLander views and a step-by-step game of Concentration.",
        "- [LunarLander split-screen GIF](lunarlander_splitscreen.gif) · one fixed held-out episode per condition.",
        "- [Machine-readable results](benchmark_summary.json) · all held-out returns, exact seeds, training curves, "
        "checkpoint SHA-256 digests and bank events.",
        "- [Numerical verification](verification.json) · streaming and sequence parity, Entmax gradient check "
        "and lifecycle boundary checks.",
        "",
        "The replay uses environment seed **90000000**, policy seed **0** and fixed paired action-sampling "
        "uniforms. Each quadrant shows the upstream RGB render and actual rewards. The sensor-fault replay "
        "switches on after 25 actions to show onset. The fault tables start corrupting at the first observation "
        "after reset. The replay keeps terminal frames visible while the other flights finish. Concentration "
        "shows the two public card colors and the observed flips and matches. Landed refers to the Box2D terminal "
        "state. The 200-point success metric is separate.", "",
        "## What transferred from the synthetic results?", "",
    ]
    for task in ("cards", "repeat", "cart", "lunar"):
        td = data["tasks"][task]
        tmodels = td["models"]
        conditions = ("nominal", "ood") if tmodels[MODELS[0]]["trials"][0]["ood"] else ("nominal",)
        for condition in conditions:
            label = TASKS[task].removeprefix("popgym-").removesuffix("-v0")
            label += " nominal" if condition == "nominal" else " sensor faults"
            vals = {f: trial_metric(tmodels[f]["trials"], condition) for f in MODELS}
            lines.append(verdict_line(label, vals, 2 if task == "lunar" else 3))
    returned = {f: np.array([[x["mean"] for x in t["tour"]["returned"]]
                             for t in lunar[f]["trials"]]) for f in MODELS}
    for regime in range(4):
        lines.append(verdict_line(f"Flight tour return R{regime}",
                                  {f: v[:, regime] for f, v in returned.items()}, 2))
    lines.append(verdict_line("Flight tour return macro mean",
                              {f: v.mean(1) for f, v in returned.items()}, 2))
    lines.append("")
    ft_tour = lunar["FreeTopo"]["trials"]
    ft_after = np.array([[row["mean"] for row in t["tour"]["after"]] for t in ft_tour])
    ft_retention = (returned["FreeTopo"] - ft_after).mean(1).mean()
    leads_retention = all(
        ft_retention > (returned[f] - np.array([[row["mean"] for row in t["tour"]["after"]]
                                              for t in lunar[f]["trials"]])).mean()
        for f in MODELS if f != "FreeTopo"
    )
    if leads_retention:
        lines.append(f"FreeTopo had the smallest average deterioration across the flight tour "
                     f"({ft_retention:+.2f} points from end-of-acquisition scores). Its acquisition scores "
                     f"averaged {ft_after.mean():.2f} and its final return averaged "
                     f"{returned['FreeTopo'].mean():.2f}. Preserving low scores offers limited evidence "
                     "of useful continual control.")
    ft = trial_metric(lunar["FreeTopo"]["trials"], "nominal")
    random = np.asarray([t["mean"] for t in data["tasks"]["lunar"]["random"]])
    if ft.mean() < random.mean():
        lines.append(f"**FreeTopo also trailed uniform random in nominal LunarLander** "
                     f"({ft.mean():.2f} versus {random.mean():.2f}).")
    card = data["tasks"]["cards"]
    chance = np.asarray([t["mean"] for t in card["random"]])
    card_best = max(MODELS, key=lambda f: trial_metric(card["models"][f]["trials"], "nominal").mean())
    difference = trial_metric(card["models"][card_best]["trials"], "nominal") - chance
    qualified = difference.mean() >= .05 and (difference > 0).all()
    card_status = ("met" if qualified else "missed")
    lines.extend([
        f"Concentration {card_status} the descriptive learning gate of at least +0.050 over random on average "
        f"with improvement in all three paired seeds. The highest mean belonged to {card_best}, "
        f"with paired gains of {cell(difference, 3).replace('<br>', ' and mean ')}. "
        "A return advantage can come from avoiding repeated flips. This experiment did not isolate a "
        "learned card-matching strategy.",
        "",
        "These runs test task-specific memory and control under the stated PPO setup. Three seeds leave "
        "close ranks uncertain. The benchmark cannot tell us whether the earlier synthetic gains would "
        "recur with different public tasks, a different RL interface or a longer training curriculum.",
        "In RepeatPreviousEasy, the requested suit is the fourth entry from the end of the hand. "
        "The general four-tap input convolution in MambaSSM can directly access the corresponding lag. "
        "Success on this task is evidence of short-delay recall.",
        "",
        "## Suite 1 · POPGym", "",
        "Entries list **seed 0 / seed 1 / seed 2**, followed by **mean ± sample SD** across seed means. "
        "Nominal environments use upstream defaults and raw episodic rewards. PositionOnlyCartPoleEasy "
        "was selected as the third task because it adds a fast, continuous-observation POMDP and leaves "
        "a meaningful public sensor-fault test alongside two categorical memory games.",
        "",
    ])
    rows = []
    for family in ("Uniform random", *MODELS):
        row = [family]
        for task, field in (("cards", "nominal"), ("repeat", "nominal"), ("cart", "nominal"), ("cart", "ood")):
            td = data["tasks"][task]
            if family == "Uniform random":
                row.append(cell([r["mean"] for r in td["random"]], 3) if field == "nominal" else "—")
            else:
                row.append(cell(trial_metric(td["models"][family]["trials"], field), 3))
        rows.append(row)
    table(lines, ["Model", "Concentration", "RepeatPrevious", "PositionOnlyCartPole", "CartPole faults"], rows)
    lines.extend([
        "Concentration and RepeatPrevious expose categorical observations. The continuous fault protocol "
        "is inapplicable to both games. CartPole uses independent 20% zero dropout and additive ±4 impulses "
        "with 5% probability per channel per step. CartPole corruption is eval-only.",
        "", "### Concentration budget check", "",
    ])
    table(lines, ["Model", "393,216 steps", "1,572,864 steps", "Extended − initial"], [
        [f, cell(a, 3), cell(b, 3), cell(b - a, 3)]
        for f in MODELS
        for a, b in [(trial_metric(card["models"][f]["trials"], "initial"),
                      trial_metric(card["models"][f]["trials"], "nominal"))]
    ])
    lines.extend([
        "After the initial training curves tracked random, all twelve Concentration runs continued from "
        "their own policy and Adam checkpoint using the original PPO settings with a fresh, paired training "
        "seed block and a shared reset of the learning-rate schedule. Both checkpoints are reported. "
        "The extended budget remains below the published 15-million-step scale. "
        "[POPGym paper](https://arxiv.org/abs/2303.01859) · "
        "[Published PPO comparison](https://openreview.net/pdf?id=It4KL6XnPq)",
        "",
        "## Suite 2A and 2B · LunarLander-v3", "",
        "Stage 2A uses default discrete LunarLander-v3 physics. The success threshold is **episodic "
        "reward ≥200**. Crash is a terminal hull contact or leaving the horizontal bounds. Time-limit "
        "truncations are separate. Frozen policies receive the same episode seeds and action-sampling uniforms "
        "in both conditions. Stage 2B injects 25% zero dropout and 5% ±5 impulses independently per "
        "channel, plus 8-step freezes initiated with 3% probability per non-frozen channel. Freeze takes "
        "precedence and uses the last clean value before onset. Observations inside Box2D remain unchanged. "
        "[Gymnasium LunarLander](https://gymnasium.farama.org/v1.2.2/environments/box2d/lunar_lander/)",
        "",
    ])
    rows = []
    for family in MODELS:
        tr = lunar[family]["trials"]
        for name, field in (("Nominal", "nominal"), ("Faults", "ood")):
            rows.append([family, name, cell(trial_metric(tr, field)),
                         *(cell(100 * trial_metric(tr, field, metric), 1)
                           for metric in ("success", "crash", "timeout"))])
    table(lines, ["Model", "Condition", "Return", "≥200 (%)", "Crash (%)", "Timeout (%)"], rows)
    table(lines, ["Model", "Fault minus nominal return", "Paired seed wins over uniform random in nominal"],
          [[family, cell(trial_metric(lunar[family]["trials"], "ood") -
                         trial_metric(lunar[family]["trials"], "nominal")),
              str(int((trial_metric(lunar[family]["trials"], "nominal") > random).sum())) + "/3"]
           for family in MODELS])
    lines.extend(["Uniform random nominal return was " + cell(random).replace("<br>", " and mean ") + ".", ""])
    audit = data["sensor_audit"]
    lines.extend([
        "### Sensor filter diagnostic", "",
        "On independent random-action trajectories, we compared the filter's output with the original "
        "observations under matched inputs. RMSE pools channels in native observation units and therefore "
        "weights larger-scale channels more heavily.", "",
    ])
    table(lines, ["Task", "Paired observations", "Clean after PredCode", "Corrupted input", "Corrupted after PredCode"],
          [[TASKS[t], str(audit[t]["samples"]), *(f"{x:.4f}" for x in audit[t]["overall_rmse"])]
           for t in ("cart", "lunar")])
    clean_error = audit["lunar"]["channel_rmse"][0][5]
    lines.extend([
        "A filter can reduce impulse error while discarding valid discontinuities or flattening repeated "
        "measurements. The public observations contain genuine zero values and abrupt dynamics, so the filter's "
        f"assumptions are imperfect. On clean LunarLander, angular velocity had {clean_error:.3f} RMSE "
        "under the filter, the largest clean error of the eight channels. The full models also differ in "
        "their recurrent representation and "
        "optimization landscape. These data establish which policies fail the tasks and quantify the signal "
        "distortion. Attribution of the return gap to PredCode requires a retrained ablation.",
        "",
        "## Suite 2C · Sequential online flight tour", "",
        "All four start from their frozen Stage 2A snapshots and consume **262,144 new simulator "
        "transitions per regime** with the same PPO minibatch and LR schedule. Each update uses the current "
        "rollout only. The frozen return pass runs 32 episodes per seed in each regime with fresh recurrent "
        "state and no updates or lifecycle changes. Regime identifiers select simulator settings and are "
        "excluded from the policies' inputs.",
        "",
        "| Regime | Gravity | Wind power | Turbulence | Side-thruster intervention |",
        "| --- | ---: | ---: | ---: | --- |",
        "| R0 Nominal | −10 | off | off | — |",
        "| R1 Heavy + Crosswind | −11.5 | 19 | 1.0 | — |",
        "| R2 Low g + Turbulence | −6 | 5 | 2.0 | — |",
        "| R3 Side fault + Wind | −10 | 17 | 1.5 | Each side-engine command becomes no-op on 50% of steps in expectation |",
        "",
        "The R3 action wrapper models intermittent authority at the command boundary. The upstream engine "
        "impulse and Box2D dynamics remain intact.",
        "", "### Frozen return tour", "",
    ])
    table(lines, ["Model", "R0", "R1", "R2", "R3", "Macro mean"],
          [[f, *(cell(v[:, r]) for r in range(4)), cell(v.mean(1))] for f, v in returned.items()])
    for key, title in (
        ("before", "Pre-adaptation scores on first arrival"),
        ("after", "Scores immediately after the regime budget"),
        ("retention", "Frozen return minus immediately after acquisition")
    ):
        lines.extend([f"### {title}", ""])
        rows = []
        for family in MODELS:
            trials = lunar[family]["trials"]
            field = "after" if key == "retention" else key
            scores = np.array([[s["mean"] for s in t["tour"][field]] for t in trials])
            if key == "retention":
                scores = returned[family] - scores
            rows.append([family, *(cell(scores[:, r]) for r in range(4)), cell(scores.mean(1))])
        table(lines, ["Model", "R0", "R1", "R2", "R3", "Macro mean"], rows)
    lines.extend(["### FreeTopo bank activity", ""])
    rows = []
    for seed, t in enumerate(lunar["FreeTopo"]["trials"]):
        tour = t["tour"]
        events = [e[1] for e in tour["events"]]
        rows.append([str(seed), *(str(events.count(e)) for e in
                                  ("recruit", "consolidate", "spacing", "natural_death", "pressure_eviction")),
                     str(sum(b is not None for b in tour["routing"]["banks"]))])
    table(lines, ["Seed", "Recruits", "Consolidations", "Spaced boosts", "Deaths", "Pressure evictions",
                  "Final banks"], rows)
    if not any(event[1] in ("spacing", "natural_death", "pressure_eviction")
               for t in ft_tour for event in t["tour"]["events"]):
        lines.extend([
            "The tours exercised recruitment and consolidation. All three had zero spaced boosts, "
            "natural deaths and pressure evictions. Evidence for spacing and apoptosis comes from the "
            "scripted boundary tests. The public tour measured the full strategy's returns.",
            "",
        ])
    lines.extend([
        "Bank 0 counts toward consolidation and is pinned. Other slots use the v2 retrievability "
        "formula `R = S / (S + d)`, probation/consolidation stability 800/12,000, thresholds 0.15/0.10, "
        "16 consecutive matches after a 256-tick gap and the quadratic boost capped at 128,000. "
        "Pressure eviction minimizes `R * (S / 12000)²`. A detector tick is one position in the vectorized "
        "rollout with pooled causal innovation features. Training uses the pool only to estimate novelty "
        "and bank prototypes. Each policy action and frozen evaluation route uses its own flight's observation "
        "history. A PPO transition count substitutes for the native labeled-feedback coverage gate. These "
        "four regimes are short relative to the consolidated death horizon of 108,001 idle detector ticks. "
        "The report records the events actually exercised. "
        "[Native v2 reference](../memory_curve_apoptosis_v2/README.md)",
        "",
        "## Model size and forward cost", "",
        "Entries are exact trainable parameter counts for the nominal policies and steady-state dense forward "
        "MACs per step. MACs cover linear maps, weighted reductions and recurrence updates. They exclude "
        "nonlinearities, normalization, sorting, copies and simulator work. Transformer uses 64 cached tokens "
        "at steady state. FreeTopo executes dense tensor kernels even when the mathematical route is sparse.",
        "",
    ])
    table(lines, ["Model", "Concentration params / MAC", "RepeatPrevious params / MAC",
                  "CartPole params / MAC", "LunarLander params / MAC"], [
        [f, *[f"{c['parameters']:,} / {c['macs']:,}" for c in
              [data["tasks"][k]["models"][f]["cost"] for k in ("cards", "repeat", "cart", "lunar")]]]
        for f in MODELS
    ])
    table(lines, ["Model", "Tour resident parameters", "WSL CPU p50 µs", "WSL CPU p95 µs", "WSL CPU p99 µs"],
          [[f, f"{lunar[f]['trials'][0]['tour']['parameters']:,}",
            *(f"{np.median([t['latency'][f'p{q}_us'] for t in lunar[f]['trials']]):.2f}"
              for q in (50, 95, 99))] for f in MODELS])
    lines.extend([
        "CPU latency is the median of the three seed-specific quantiles, batch one, one Torch CPU thread, "
        "200 warm-up and 1,000 measured calls per seed using nominal LunarLander observations. This measures "
        "the offline Python policy path. It excludes environment stepping and does not establish a worst-case "
        "deadline. The tour FreeTopo reserves five residual actor-critic heads (2,425 parameters). Only the "
        "open head is adapted online, with 485 parameters and immutable snapshots of consolidated heads. "
        "Baselines keep all policy weights and optimizer moments available for PPO across the tour. "
        "This is a comparison of two continual-learning strategies under equal experience and resident model-size budgets.",
        "",
        "## Protocol and reproducibility", "",
        "- **FreeTopo public adaptation.** Sixteen columns use bounded softsign MGU, a slow lane, the "
        "original 0.45 gain floor and exact pre-cap 15-way Entmax-1.5. Full Entmax support is used, as "
        "requested. The original C++ runtime caps it to two fast columns after projection. Three sparse "
        "recurrent neighbors per unit are fixed and their weights trained. Box observations use independent "
        "adaptive innovation clamping. Categorical inputs bypass the continuous filter. Both memory games "
        "use an eight-row Delta-Rule memory with learned soft read/write addresses from observations. The "
        "native reference uses explicit event keys and a different sensor schema. The tour changes the "
        "native context cue, coverage and online learner to observation-only signatures and PPO residual heads. "
        "Its event results apply to this adaptation of the v1.1 mechanisms. "
        "[Native architecture](../../ARCHITECTURE_DECISION.md)",
        "- **Baselines.** MambaSSM is a one-layer Mamba-style selective diagonal SSM with a causal depthwise "
        "convolution and input-dependent step size and B/C. It uses a PyTorch scan. CausalTransformer uses "
        "one four-head relative-bias causal block with a 64-token KV window. GRU uses the standard "
        "reset/update formulation. All four use the same observation encoder, current-observation skip, "
        "actor-critic head layout and sampling rule.",
        "- **Training.** 64 independent public env instances, 32 steps per rollout, 32 sequences per "
        "minibatch, four PPO epochs, Adam with LR 0.0003 decaying to about 0.000045, γ 0.99, GAE λ 0.95, "
        "ratio clip 0.2, entropy 0.01, value coefficient 0.5, gradient norm clip 0.5. Advantage normalization "
        "is shared. Training uses a scale of 0.01 for LunarLander rewards and 1 for POPGym. Every result "
        "reports the original reward units. Final checkpoints are selected by transition count. The test "
        "seeds were fixed before training. No OOD observation was used in training.",
        "- **Budgets.** 393,216 transitions per seed for RepeatPrevious and CartPole, 1,572,864 for "
        "Concentration including its extension, and 786,432 for nominal LunarLander. The tour adds "
        "1,048,576 transitions per seed. All three stage-one POPGym tasks and LunarLander start from scratch. "
        "The retained comparison uses 50,331,648 training transitions.",
        "- **Observation interface.** Discrete observations are one-hot, MultiDiscrete values are scaled "
        "per component, and Box features use upstream values. No task identity, hidden deck state, heuristic "
        "demonstrations or action masks enter PPO. Rendering reads match state for the replay alone.",
        "- **Sensor buffer correction.** An initial FreeTopo run could retain a view of a simulator input "
        "that was overwritten after inference, falsely triggering hold rejection. PredCode now owns its "
        "previous observation. All three FreeTopo LunarLander policies were retrained from their initial "
        "seeds, then reran the flight tour. The CartPole trainer already passed independent observation "
        "snapshots. Its frozen evaluation was repeated with the ownership fix. Pre-fix results were excluded "
        "from the final tables and archived in the ignored raw directory.",
        "",
        "| Phase | Launch HEAD | Command |",
        "| --- | --- | --- |",
        *describe_training(data),
        "",
        f"WSL2 ARM64, Python {data['platform']['python']}, torch {data['platform']['torch']}, "
        f"CUDA {data['platform']['cuda']}, {data['platform']['gpu']}. "
        "Upstream packages and checkpoints are listed in the machine-readable summary.",
        "",
        "```bash",
        "# From the research directory in WSL2. Install SWIG first if it is unavailable.",
        "/opt/agtc-brain-cuda/bin/python -m venv --without-pip .cache/public_bench_venv",
        "echo /opt/agtc-brain-cuda/lib/python3.12/site-packages > .cache/public_bench_venv/lib/python3.12/site-packages/base-torch.pth",
        "uv pip install --python .cache/public_bench_venv/bin/python 'gymnasium[box2d]==1.2.2' 'popgym==1.0.7' 'pygame==2.6.1' 'imageio==2.38.2' 'matplotlib==3.11.2' 'pillow==13.0.0' 'numpy==2.5.5'",
        ".cache/public_bench_venv/bin/python public_benchmark.py smoke",
        ".cache/public_bench_venv/bin/python public_benchmark_verify.py",
        "bash public_benchmark_run.sh train",
        "bash public_benchmark_run.sh extend-cards",
        "bash public_benchmark_run.sh tour",
        ".cache/public_bench_venv/bin/python public_benchmark_metrics.py",
        ".cache/public_bench_venv/bin/python public_benchmark_visuals.py",
        ".cache/public_bench_venv/bin/python public_benchmark_report.py",
        "```",
        "",
        "## AGENTS.md · RK3588 validation pending",
        "",
        "This is offline WSL2 research. The onboard implementation must be compiled C++20 for the "
        "RK3588 deployment. Real-board numeric parity, sustained latency, jitter, power, thermal limits, "
        "sensor-fault behavior and safe-stop/recovery validation remain pending. The target control period, "
        "deadlines and resource limits have yet to be set for this public policy. The board baseline and "
        "board acceptance remain open. "
        "[Project requirements](../../../../AGENTS.md) · [Native acceptance checklist](../../freetopo_v1/README.md#rk3588-acceptance)",
        "",
    ])
    (ROOT / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    data = json.loads((ROOT / "benchmark_summary.json").read_text(encoding="utf-8"))
    report(data)
