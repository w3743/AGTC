"""Build the archival comparison and publish only fully verified runs."""
import argparse
import json
import math
from statistics import mean, stdev

import torch

from models_v3 import CANDIDATES
from protocol_v3 import (
    BONUS, CACHE, FINAL_TASKS, FORECAST, HERE, LUNAR, PILOT_TASKS, VISION, digest, read,
)
from common import cache_write
from run_v3 import SEEDS, confirmation, confirmation_decision, decision, pilot_final, pilots, sources
from selection_v3 import ARCHIVES, LOWER_IS_BETTER, archived_values
from tracking import LENGTHS, SAMPLES, STEPS

OUTCOMES = {
    **{task: {f"L{length}": ("accuracy",) for length in lengths} for task, lengths in LENGTHS.items()},
    **{task: {"clean": ("return",), "velocity_dropout": ("return",)}
       for task in ("Hopper-v5", "Walker2d-v5")},
    FORECAST: {"clean": ("mse", "mae"), "sensor_stress": ("mse", "mae")},
    LUNAR: {k: ("return",) for k in ("nominal", "sensor_faults", "heavy_wind", "composite")},
    **{task: {"clean": ("return",)} for task in ("RepeatPrevious", "RepeatFirst")},
    "MQAR-256": {k: ("accuracy",) for k in ("L256", "L512")},
    "SpeechCommands-v2": {k: ("accuracy",) for k in ("clean", "noise_5db", "time_dropout")},
    "WikiText-2": {k: ("bpb",) for k in ("L256", "L512", "L1024")},
    **{task: {k: ("accuracy",) for k in ("clean", "gaussian", "cutout", "motion", "box")} for task in VISION},
}
PRIMARY = {
    "Parity": ("L256", "accuracy"), "A4": ("L128", "accuracy"),
    "Hopper-v5": ("clean", "return"), "Walker2d-v5": ("clean", "return"),
    FORECAST: ("clean", "mse"), LUNAR: ("sensor_faults", "return"),
    "RepeatPrevious": ("clean", "return"), "RepeatFirst": ("clean", "return"),
    "MQAR-256": ("L512", "accuracy"), "SpeechCommands-v2": ("noise_5db", "accuracy"),
    "WikiText-2": ("L1024", "bpb"), "CIFAR-10": ("clean", "accuracy"), "CIFAR-100": ("clean", "accuracy"),
    BONUS: ("L256", "accuracy"),
}


def measure(seeds):
    if len(seeds) != 3 or not all(math.isfinite(v) for v in seeds):
        raise ValueError(f"Invalid three-seed record: {seeds}")
    return dict(seeds=seeds, mean=mean(seeds), sd=stdev(seeds))


def checked_archive(record):
    if record is None:
        return None
    measured = measure(record["seeds"])
    for key in ("mean", "sd"):
        if not math.isclose(record[key], measured[key], rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"Archived {key} does not match seed values: {record}")
    return measured


def learned_tracking_ceilings(cell):
    checkpoint = torch.load(cell.path / "best.pt", map_location="cpu", weights_only=True)
    logits = [tensor for key, tensor in checkpoint.items() if key.endswith(".max_beta_logit")]
    if not logits:
        raise RuntimeError(f"Missing learned beta ceilings for {cell}")
    return [(1 + logit.sigmoid()).tolist() for logit in logits]


def collect():
    audit = read(CACHE / "cost_audit.json")
    if audit["status"] != "passed" or audit["source_sha256"] != sources():
        raise RuntimeError("The cost and parity audit must match the training source")
    archived = {name: read(path) for name, path in ARCHIVES.items()}
    if (archived["v2"]["status"] != "complete"
            or archived["public"]["status"] != "complete"
            or archived["public"]["completed_final_cells"] != archived["public"]["expected_final_cells"]):
        raise RuntimeError("Expected complete published archives")
    v2 = {(r["task"], r["regime"], r["metric"]): r for r in archived["v2"]["rows"]}
    selected = confirmation_decision(decision())
    first = {name: {} for name in PILOT_TASKS}
    ceilings = {name: {} for name in LENGTHS if name in PILOT_TASKS}
    for cell in pilot_final():
        first[cell.task][cell.family] = cell.completed()
        if cell.task in ceilings:
            ceilings[cell.task][cell.family] = learned_tracking_ceilings(cell)
    cells = confirmation(selected)
    final = {}
    for cell in cells:
        record = cell.completed()
        if record["parameters"] != audit["tasks"][cell.task][cell.family]["parameters"]:
            raise RuntimeError(f"Parameter count differs from audit: {cell}")
        final.setdefault(cell.task, {})[cell.seed] = record
    rows = []
    for task, records in final.items():
        for regime, metrics in OUTCOMES[task].items():
            for metric in metrics:
                v1, v2_record, baseline = archived_values(archived, v2, task, regime, metric)
                baselines = {key: checked_archive(value) for key, value in baseline.items()}
                order = min if metric in LOWER_IS_BETTER else max
                best = order(baselines, key=lambda family: baselines[family]["mean"]) if baselines else None
                rows.append(dict(
                    task=task, regime=regime, metric=metric, v1=checked_archive(v1),
                    v2=checked_archive(v2_record),
                    v3=measure([records[seed]["test"][regime][metric] for seed in SEEDS]),
                    best_baseline={"family": best, **baselines[best]} if best else None, baselines=baselines,
                ))
    return dict(
        status="complete", source_sha256=sources(), selection=selected,
        phase1={"candidate_ablation": first, "initial_trials": [cell.completed() for cell in pilots()],
                "tracking_beta_ceilings_by_layer_head": ceilings},
        cells=final, rows=rows, confirmation_cells=len(cells),
        total_new_cells=len(set(pilots() + pilot_final() + cells)),
        archived_summary_sha256={name: digest(path) for name, path in ARCHIVES.items()},
        data=read(CACHE / "data_audit.json"),
    ), audit


def fmt(metric, value):
    digits = {"accuracy": 4, "return": 7, "mse": 6, "mae": 6, "bpb": 6}
    scale = 100 if metric == "accuracy" else 1
    return f"{value * scale:,.{digits[metric]}f}"


def display(metric, record):
    if record is None:
        return "—"
    seeds = ", ".join(fmt(metric, x) for x in record["seeds"])
    return f"{fmt(metric, record['mean'])} ± {fmt(metric, record['sd'])} [{seeds}]"


def concise_verdict(task, rows):
    primary, metric = PRIMARY[task]
    ordered = [r for r in rows if r["task"] == task and r["metric"] == metric]
    r = next(r for r in ordered if r["regime"] == primary)
    unit = "%" if metric == "accuracy" else f" {metric}"
    value = fmt(metric, r["v3"]["mean"]) + unit
    text = f"- **{task}.** {primary} averaged {value}."
    for label, old in (("v1", r["v1"]), ("v2", r["v2"]), ("best baseline", r["best_baseline"])):
        if old is not None:
            text += f" {label} measured {fmt(metric, old['mean'])}{unit}."
    if task == "Parity":
        text += f" {'All seeds reached' if min(r['v3']['seeds']) >= .99 else 'The minimum seed accuracy fell below'} 99% at L256."
    if task == "A4":
        text += f" {'All seeds reached' if min(r['v3']['seeds']) >= .90 else 'The minimum seed accuracy fell below'} 90% at L128."
    for label in ("v1", "v2", "best_baseline"):
        comparable = [entry for entry in ordered if entry[label] is not None]
        direction = -1 if metric in LOWER_IS_BETTER else 1
        above = sum(direction * (entry["v3"]["mean"] - entry[label]["mean"]) > 0 for entry in comparable)
        tied = sum(entry["v3"]["mean"] == entry[label]["mean"] for entry in comparable)
        if len(comparable) > 1:
            text += f" Across {len(comparable)} {metric} regimes, v3 led {label.replace('_', ' ')} on {above} and tied on {tied}."
    return text


def target_table(data):
    rows = {(r["task"], r["regime"], r["metric"]): r for r in data["rows"]}
    criteria = (
        ("Hopper-v5", "clean", "return", 1500),
        ("Walker2d-v5", "clean", "return", 900),
        (FORECAST, "clean", "mse", .39),
        (FORECAST, "sensor_stress", "mse", rows[FORECAST, "sensor_stress", "mse"]["v1"]["mean"]),
        (LUNAR, "sensor_faults", "return", rows[LUNAR, "sensor_faults", "return"]["v1"]["mean"]),
        ("MQAR-256", "L256", "accuracy", .999),
        ("MQAR-256", "L512", "accuracy", .999),
        ("SpeechCommands-v2", "clean", "accuracy", .95),
        ("SpeechCommands-v2", "noise_5db", "accuracy", .57),
        ("WikiText-2", "L1024", "bpb", 1.76),
        *((task, "clean", "accuracy", rows[task, "clean", "accuracy"]["v1"]["mean"]) for task in VISION),
    )
    result = ["| Task | Regime / metric | Reference | v3 mean | Reached |", "|---|---|---:|---:|---|"]
    for task, regime, metric, reference in criteria:
        value = rows[task, regime, metric]["v3"]["mean"]
        lower = metric in LOWER_IS_BETTER
        passed = value <= reference if lower else value >= reference
        result.append(f"| {task} | {regime} / {metric} | {'≤' if lower else '≥'} {fmt(metric, reference)} | "
                      f"{fmt(metric, value)} | {'Yes' if passed else 'No'} |")
    return result


def lunar_gate_table(data):
    result = ["| Seed | Spike steps | Spike heads with β < 0.05 (%) | Mean spike β | Paired Δβ | Mean clean β |",
              "|---:|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        audit = data["cells"][LUNAR][seed]["test"]["sensor_faults"]["surprise_audit"]
        spike, clean = audit["spike"], audit["strict_clean"]
        if not spike["layer_head_observations"] or not clean["layer_head_observations"]:
            raise RuntimeError(f"LunarLander audit lacks spike or clean samples for seed {seed}")
        pct = 100 * spike["beta_lt_005"] / spike["layer_head_observations"]
        result.append(f"| {seed} | {spike['steps']:,} | {pct:.4f} | {spike['mean']['beta']:.5f} | "
                      f"{spike['paired_mean']['beta']:+.5f} | {clean['mean']['beta']:.5f} |")
    return result


def readme(data, audit):
    selected = data["selection"]
    lines = [
        "# AxiomNet v3 on local N1X", "",
        f"**Selected candidate · {selected['winner']}.** {selected['reason']}",
        f"The confirmation includes {data['confirmation_cells']} cells. The complete experiment includes "
        f"{data['total_new_cells']} new cells with validation sweeps. Each archive comparison uses the published seeds.",
        "", "## Results by benchmark", "",
        *(concise_verdict(task, data["rows"]) for task in data["cells"]), "",
        *target_table(data), "",
        "## Architecture and v2 forensics", "",
        "Both candidates apply a four-tap causal depthwise convolution to RMS-normalized inputs, then project signed "
        "Q/K/V. L2-normalized queries and keys can point anywhere on the sphere. Negative values survive the value projection. "
        "v2 applied SiLU before the split, compressing the negative tails above about −0.278. Its reported speech and "
        "recall degradation coincided with that design and several other changes, so the archive cannot isolate the SiLU effect. "
        "[v2 implementation](../axiomnet_v2/models_v2.py) · [v2 benchmark](../axiomnet_v2/benchmark_summary.json)",
        "",
        "The gates add a learned multiple of detached log1p surprise, measured as the norm of the difference between "
        "the value and the pre-retention prediction. Each head has maximum beta 1 + sigmoid(s), initialized at s = −3. "
        "The actual beta multiplies that maximum by sigmoid of the beta gate. The update is "
        "`M′ = αM + β(v − αMk)kᵀ`, and the read is `M′q`. For a fixed gate pair and unit key k, "
        "the matrix transition has eigenvalue α(1 − β) along k and α orthogonal to k. Its magnitude stays at most α. "
        "The bound also holds for shorter keys, and describes the frozen coefficients only. Reflection is reachable "
        "as a limit when alpha tends to one and beta tends to two. v2's brake and innovation damping prevented that "
        "limit at finite surprise and its spike audit measured zero gates below 0.05.",
        "",
        "The read uses read × rsqrt(1 + mean(read²)) before a SiLU amplitude gate. The normalization stage preserves "
        "zero and has gain at most one. CleanGate uses a 2× SwiGLU expansion. Unified adds a full-width nn.GRU before "
        "the matrix, with previous state in both gates and the proposal. Its memory residual has a learned per-channel "
        "scale initialized at 0.25. Each Unified block keeps a 1.5× or 2× SwiGLU expansion. The GRU uses FP32 under "
        "outer BF16 autocast, fused on contiguous spans, and masks each row's state before an explicit reset. The "
        "inference carry per layer is fixed by width and heads. Training saves activations proportional to sequence length.",
        "The comparison measures each parameter-matched block as a whole. Width and block structure both vary.",
        "",
        "## Phase 1 · Nine tasks at seed 0", "",
        "Accuracy is percent. The table shows the complete held-out results at each selected learning rate.", "",
        "| Task | Regime / metric | CleanGate | Unified |", "|---|---|---:|---:|",
    ]
    for task in PILOT_TASKS:
        pair = [data["phase1"]["candidate_ablation"][task][family] for family in CANDIDATES]
        for regime, metrics in OUTCOMES[task].items():
            for metric in metrics:
                a, b = [fmt(metric, r["test"][regime][metric]) for r in pair]
                lines.append(f"| {task} | {regime} / {metric} | {a} | {b} |")
    lines.extend([
        "", "The selection first minimizes the number of missed strength domains. The cross-domain ranking averages "
        "equal-weight task scores measured against v1 seed 0, using predeclared practical scales and clipping each "
        "scaled improvement to ±3. Longest tracking lengths and LunarLander sensor faults have higher weights within "
        "their task. Remaining ties use cumulative shortfall, then the simpler model. The JSON records the scoring "
        "weights and all validation and held-out trials.", "",
        "| Candidate | Cross-domain score | Strength domains missed |", "|---|---:|---|",
    ])
    for family, score in selected["candidates"].items():
        missed = ", ".join(score["strength_domains_missed"]) or "None"
        lines.append(f"| {family} | {score['cross_domain_score']:.5f} | {missed} |")
    lines.extend(["", "| Task | LR · CleanGate | LR · Unified |", "|---|---:|---:|"])
    for task, records in data["phase1"]["candidate_ablation"].items():
        a, b = (records[family]["lr"] for family in CANDIDATES)
        lines.append(f"| {task} | {a:g} | {b:g} |")
    lines.extend(["", "The learned beta ceilings at the selected tracking checkpoints constrain the "
                  "maximum possible write gain. Actual token-level gain also depends on the beta gate.", "",
                  "| Task | CleanGate head range | Unified head range |", "|---|---:|---:|"])
    for task, families in data["phase1"]["tracking_beta_ceilings_by_layer_head"].items():
        ranges = []
        for family in CANDIDATES:
            heads = [v for layer in families[family] for v in layer]
            ranges.append(f"{min(heads):.6f}–{max(heads):.6f}")
        lines.append(f"| {task} | {' | '.join(ranges)} |")
    parity = data["phase1"]["tracking_beta_ceilings_by_layer_head"]["Parity"]
    for family in CANDIDATES:
        ceiling = max(v for layer in parity[family] for v in layer)
        if ceiling < 1.5:
            lines.extend(["", f"The largest {family} parity ceiling was {ceiling:.6f}. "
                          f"For a unit key this bounds the magnitude of any negative frozen key eigenvalue by "
                          f"{ceiling - 1:.6f}, far from a reflection."])
    gate = selected["s5_condition"]
    lines.extend(["", f"The winner reached {100*gate['seed0_a4_l128']:.4f}% in seed 0 and "
                  f"{100*gate['confirmation_mean']:.4f}% across three seeds on A4 L128. "
                  f"The 90% confirmation gate {'triggered three S5 runs' if gate['run'] else 'kept S5 out of Phase 2'}.", "",
                  "## Phase 2 · Three seeds", "",
                  "Values show mean ± sample SD [seed 0, seed 1, seed 2]. Accuracy is in percent. Each baseline "
                  "represents the strongest published three-seed mean for that row. Dashes mark absent comparable "
                  "archives. v2 published no POPGym or CIFAR confirmation. The archived S5 pilot used a different budget.",
                  "", "| Task | Regime / metric | v1 | v2 | v3 | Best published baseline |", "|---|---|---|---|---|---|"])
    for r in data["rows"]:
        metric = r["metric"]
        fmt_row = [display(metric, r[k]) for k in ("v1", "v2", "v3", "best_baseline")]
        if r["best_baseline"]:
            fmt_row[-1] = r["best_baseline"]["family"] + " " + fmt_row[-1]
        lines.append(f"| {r['task']} | {r['regime']} / {metric} | " + " | ".join(fmt_row) + " |")
    lines.extend(["", "### LunarLander gate response", "",
                  "The paired delta compares the corrupted observation with its clean counterpart at the same "
                  "pre-step recurrent state. Strict clean excludes every injected fault. Each count pools layers "
                  "and heads. The audit records the response of the learned gates to the archived fault protocol.",
                  "", *lunar_gate_table(data), "", "## FP32 parity and host cost", "",
                  "The Triton recurrence was bitwise identical on N1X across the tested CUDA stream splits and reset schedules "
                  "given the same projections. Full blocks allow 1e-5 absolute error across batch and chunk shapes. "
                  "The JSON includes forward, gradient and state errors, graph replay and raw CPU latency samples.",
                  "", audit["host_latency_method"], audit["mac_method"], "",
                  "| Task | Candidate | Params | Width / FFN | MACs per task input | Carry scalars | CPU p50 / p95 µs |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for task, records in audit["tasks"].items():
        for family, r in records.items():
            host = r["host_cpu"]
            lines.append(f"| {task} | {family} | {r['parameters']:,} | {r['width']} / {r['ffn_inner']} | "
                         f"{r['macs_batch1']:,} | {r['carry_scalars']:,} | {host['p50_us']:.1f} / {host['p95_us']:.1f} |")
    lines.extend([
        "", "## Protocol and reproduction", "",
        f"- Parity and A4 reuse the v2 prefix-product protocol and test streams, {STEPS:,} updates and {SAMPLES:,} "
        "held-out examples per length. The highest validation L32 accuracy selects each candidate's learning rate. "
        "ETTm1 chooses the lowest validation MSE from 0.0001, 0.0005 and 0.001 before full training.",
        "- PPO, the RevIN forecast protocol, train/test inputs, corruption seeds, and CIFAR's 200-epoch recipe "
        "come from the public suite. Reset-aware single-step CUDA graph replay applies to public RL policies. "
        "LunarLander reuses the archived 513-update multi-pressure PPO and 32 test episodes per regime with Guard disabled.",
        "- MQAR and Speech use 0.001, WikiText uses 0.003, and the public recipe supplies the RL and vision learning "
        "rates. The winner reuses all nine full Phase 1 seed-0 cells. The eleven benchmark groups cover thirteen task names "
        "because POPGym and CIFAR each contain two tasks. Selection used seed 0, so the three-seed aggregate "
        "includes the selection seed.",
        "- Small budgets use widths divisible by the published head count when an eight-aligned width misses the "
        "preferred 5% band. Exact budgets and deviations are recorded in the audit.",
        "", "Run in the WSL checkout with the existing verified public suite cache and environment.", "",
        "```bash", 'suite="算法/脑区网络研究/runs/axiomnet_v3"',
        'bash "$suite/local.sh" run_v3 drive --workers 3',
        'bash "$suite/local.sh" report_v3 --validate-only', "```", "",
        "**RK3588 C++20 target-compiled runtime and real-board validation remain pending.** "
        "This experiment runs offline PyTorch on local N1X. RK3588 control deadlines, worst-case latency, "
        "thermal behavior, power and resource limits require target measurements.", "",
        "[Benchmark records](benchmark_summary.json) · [Cost and parity audit](cost_audit.json) · "
        "[Comparison figure](axiomnet_v3_results.png)", "",
    ])
    fairness = HERE / "lunar_fair_baselines.json"
    if fairness.is_file():
        from lunar_fair_baselines import readme_section

        index = lines.index("## Results by benchmark")
        lines[index:index] = readme_section(read(fairness), (HERE / "videos" / "video_manifest.json").is_file())
    return "\n".join(lines)


def publish(validate_only=False):
    from figure_v3 import plot

    data, audit = collect()
    chart = CACHE / "axiomnet_v3_results.png"
    plot(data, chart)
    for name, record in (("benchmark_summary.json", data), ("cost_audit.json", audit)):
        path = CACHE / ("publish_" + name)
        cache_write(path, record)
    (CACHE / "publish_README.md").write_text(readme(data, audit), encoding="utf-8")
    for name in ("README.md", "benchmark_summary.json", "cost_audit.json", chart.name):
        source = chart if name == chart.name else CACHE / ("publish_" + name)
        target = HERE / name
        if validate_only:
            if target.read_bytes() != source.read_bytes():
                raise RuntimeError(f"Published content differs from regenerated {name}")
        else:
            source.replace(target)
    print(f"Verified report for {data['confirmation_cells']} confirmation cells and {len(data['rows'])} metric rows.",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    publish(parser.parse_args().validate_only)
