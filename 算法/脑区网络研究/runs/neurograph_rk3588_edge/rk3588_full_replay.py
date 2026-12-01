"""Measure complete GPU pairs with the audited ARM64 runtime and plot their Pareto points."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import platform
import struct
import sys

import numpy as np

sys.dont_write_bytecode = True

from rk3588_verify import (BIN, CACHE, COMPILER, HERE, ROOT, WRAPS, cmd, cpu_environment,
                           digest, import_graph, raw_header, replay, run, torch, write)
from silicon_cost_experiment import DeltaColumn, LAMBDA_DEPTH, LAMBDA_EDGE, LAMBDA_SCC, macro_metrics
from silicon_cost_full import ARMS, CELLS, MODE

SNAPSHOTS = ("selected", "terminal")
CASES = {
    "Parity": ("L32", "L64", "L128", "L256"),
    "A4": ("L32", "L64", "L128"),
    "MQAR-256": ("L256", "L512"),
    "ETTm1-H96": ("clean", "sensor_stress"),
    "SpeechCommands-v2": ("clean", "noise_5db", "time_dropout"),
}
TARGETS = {"Parity": 1., "A4": .95, "MQAR-256": .98}
SPEECH_BIN = CACHE / "rk3588_speech_bench"


def speech_benchmark():
    sources = ("rk3588_speech_bench.cpp", "rk3588_bench.cpp", "rk3588_runtime.hpp", "rk3588_verify.py")
    executable_tmp = SPEECH_BIN.with_suffix(".building")
    args = [*COMPILER, str(HERE / sources[0]), WRAPS, "-o", str(executable_tmp)]
    build = dict(compiler=run("g++", "--version").splitlines()[0], argv=args,
                 flags=COMPILER[1:] + [WRAPS], source_sha256={n: digest(HERE / n) for n in sources})
    stamp = SPEECH_BIN.with_suffix(".json")
    if stamp.is_file() and SPEECH_BIN.is_file():
        previous = json.loads(stamp.read_text(encoding="utf-8"))
        if previous == dict(build, executable_sha256=digest(SPEECH_BIN)):
            return previous
    run(*args)
    executable_tmp.replace(SPEECH_BIN)
    build["executable_sha256"] = digest(SPEECH_BIN)
    write(stamp, build)
    return build


def verified_export(trial, version, path):
    manifest = raw_header(path)
    expected = (trial["width"], trial["inner"], trial["heads"], trial[version]["capacity"])
    actual = tuple(manifest[k] for k in ("width", "inner", "heads", "capacity"))
    if not manifest.get("modulatory_cross_stream") or actual != expected:
        raise ValueError(f"Export has the wrong geometry or modulation: {path}")
    if bool(manifest.get("no_delta_self_loop")) != trial.get("no_delta_self_loop", False):
        raise ValueError(f"Export has the wrong Delta edge restriction: {path}")
    if digest(path) != trial["export_sha256"][version]:
        raise ValueError(f"Export hash differs from the remote result: {path}")
    return (actual[3], actual[0], actual[1])


def uint64_timing(path):
    raw = path.read_bytes()
    if len(raw) != 8 * 10_000:
        raise ValueError(f"Expected 10,000 uint64 samples in {path}")
    return struct.unpack("<10000Q", raw)


@torch.inference_mode()
def probe_delta_slot4(graph, tape_path, cpu):
    """Replay every one-ULP direction in D4's previous output at the original probe windows."""
    width, slot = graph.width, 4
    record_type = [("cut", "u1"), ("features", "<f4", (width,))]
    tape = np.frombuffer(tape_path.read_bytes()[4:], dtype=record_type)
    inputs = torch.from_numpy(tape["features"].copy())
    resets = torch.from_numpy(tape["cut"].astype(bool))
    windows = ((71, 103), (154, 186))
    where = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {cpu})
    try:
        state = None
        prior = {}
        for tick in range(windows[-1][0] + 1):
            _, state = graph.step(inputs[tick:tick + 1], state, resets[tick:tick + 1])
            if tick in {a for a, _ in windows}:
                prior[tick] = state
        batch = 2 * width + 2
        results = []
        for start, end in windows:
            state = tuple(part.repeat((batch,) + (1,) * (part.ndim - 1)) for part in prior[start])
            previous = state[-2][1:-1, slot]
            rows, features = torch.arange(2 * width), torch.arange(width).repeat(2)
            original = previous[rows, features]
            directions = torch.tensor([-1, 1]).repeat_interleave(width)
            changed = torch.nextafter(original, directions * torch.inf)
            previous[rows, features] = changed
            ulps = (changed.double() - original.double()).abs()
            peak = torch.zeros(2 * width, dtype=torch.float64)
            for tick in range(start + 1, end + 1):
                output, state = graph.step(inputs[tick:tick + 1].expand(batch, -1), state,
                                           resets[tick:tick + 1].expand(batch))
                if not torch.equal(output[0], output[-1]) or not torch.isfinite(output).all():
                    raise RuntimeError("Invalid control output in Speech D4 perturbation probe")
                delta = (output[1:-1].double() - output[0].double()).abs().amax(dim=1)
                peak = torch.maximum(peak, delta)
            gains = peak / ulps
            i = int(gains.argmax())
            results.append(dict(inject_after_tick=start, end_tick=end, directions_tested=len(gains),
                                peak_directional_gain=float(gains[i]), feature=int(features[i]),
                                direction=int(directions[i]), input_ulp=float(ulps[i]),
                                peak_output_abs_diff=float(peak.max()),
                                final_output_abs_diff=float(delta.max())))
    finally:
        os.sched_setaffinity(0, where)
    return dict(previous_output_slot=slot, self_loop=bool(graph.edges[slot][slot]),
                scheduled=slot in graph.export_topology()["scheduled"], windows=results)


def measure_pair(trials, folders, cpu, first, benchmark, binary_hash):
    snapshots = {}
    for version in SNAPSHOTS:
        paths = {arm: folders[arm] / f"{version}.bin" for arm in ARMS}
        geo = {arm: verified_export(trials[arm], version, paths[arm]) for arm in ARMS}
        graphs = {}
        for arm in ARMS:
            if geo[arm] != geo[ARMS[0]]:
                raise ValueError(f"Mismatched pair geometry for {paths[arm]}")
            graph, loaded = import_graph(paths[arm])
            if loaded != geo[arm]:
                raise ValueError(f"Reference geometry mismatch for {paths[arm]}")
            if trials[arm].get("no_delta_self_loop") and any(
                    isinstance(column, DeltaColumn) and graph.edges[d][d] for d, column in enumerate(graph.columns)):
                raise ValueError(f"Found a forbidden Delta self-loop in {paths[arm]}")
            local = macro_metrics(graph)
            for field in ("active_macs", "active_columns", "critical_path", "cyclic_scc_columns", "layer_widths"):
                if local[field] != trials[arm][version][field]:
                    raise ValueError(f"Recomputed {field} differs from the remote result: {paths[arm]}")
            if [list(e) for e in local["edges"]] != trials[arm][version]["edges"]:
                raise ValueError(f"Recomputed execution edges differ from the remote result: {paths[arm]}")
            graphs[arm] = graph
        order = (first, ARMS[1 - ARMS.index(first)])
        order += order[::-1]
        artifact = folders[ARMS[0]].parent / f"{version}-balanced-arm64.json"
        identity = dict(order=order, binary=binary_hash, cpu=cpu,
                        model={a: trials[a]["export_sha256"][version] for a in ARMS})
        if artifact.exists():
            prior = json.loads(artifact.read_text(encoding="utf-8"))
            if prior["identity"] == dict(identity, order=list(order)):
                snapshots[version] = prior["arm64"]
                continue
        samples, sweeps = defaultdict(list), defaultdict(list)
        for turn, arm in enumerate(order, 1):
            raw = folders[arm] / f"{version}-{binary_hash[:12]}-sweep-{turn}.timing-ns"
            evidence = json.loads(cmd("timing", paths[arm], geo[arm], cpu, raw, benchmark=benchmark))
            samples[arm].extend(uint64_timing(raw))
            evidence.update(raw_sha256=digest(raw), raw_file=raw.relative_to(ROOT).as_posix())
            sweeps[arm].append(evidence)
        values = {}
        for arm in ARMS:
            parity = replay(graphs[arm], f"{version}-{binary_hash[:12]}-stress", folders[arm], geo[arm],
                            cpu, 5123, paths[arm], benchmark=benchmark)
            ordered = sorted(samples[arm])
            stats = {name + "_us": ordered[index] / 1000 for name, index in
                     (("p50", 9999), ("p95", 18_999), ("p99", 19_799), ("max", 19_999))}
            first_sweep, second_sweep = sweeps[arm]
            for key in ("static_macs_per_tick", "avg_executed_macs_per_tick", "active_columns", "sizeof_bytes"):
                if first_sweep[key] != second_sweep[key]:
                    raise ValueError(f"Execution counters changed across timing sweeps for {paths[arm]}")
            if first_sweep["active_columns"] != trials[arm][version]["active_columns"]:
                raise ValueError(f"Execution and export disagree on the active columns for {paths[arm]}")
            if first_sweep["static_macs_per_tick"] != trials[arm][version]["active_macs"]:
                raise ValueError(f"Execution and export disagree on the structural MACs for {paths[arm]}")
            parity.pop("topology")
            values[arm] = dict(**stats, order=order, samples=len(ordered), sweeps=sweeps[arm], parity=parity,
                               active_columns=first_sweep["active_columns"],
                               static_macs=first_sweep["static_macs_per_tick"],
                               executed_macs=first_sweep["avg_executed_macs_per_tick"],
                               static_ram_kib=first_sweep["sizeof_bytes"] / 1024)
            if trials[arm]["task"] == "SpeechCommands-v2":
                tape = folders[arm] / f'{parity["name"]}.input'
                values[arm]["delta_slot4_stability"] = probe_delta_slot4(graphs[arm], tape, cpu)
        write(artifact, dict(identity=identity, arm64=values))
        snapshots[version] = values
    return snapshots


def validate_pair(task, seed, trials):
    uniform, silicon = (trials[arm] for arm in ARMS)
    names = ("task", "mode", "seed", "width", "inner", "heads", "max_steps", "lr", "batch", "recipe",
             "plasticity", "initial_sha256", "initial_topology", "hardware", "source_hashes")
    if any(uniform[name] != silicon[name] for name in names):
        raise ValueError(f"Mismatched training configuration {task} seed {seed}")
    width, inner, _, lr, _ = CELLS[task]
    hardware = uniform["hardware"]
    if hardware["host"].casefold() != "c3743" or "RTX 5070 Ti" not in hardware["gpu"]:
        raise ValueError(f"Unexpected training hardware in {task} seed {seed}")
    if (uniform["task"], uniform["seed"], uniform["mode"], uniform["width"], uniform["inner"],
            uniform["lr"]) != (task, seed, MODE, width, inner, lr):
        raise ValueError(f"Unexpected recipe in {task} seed {seed}")
    early_stop = task == "ETTm1-H96"
    if not early_stop and any(t["steps"] != t["max_steps"] for t in trials.values()):
        raise ValueError(f"Incomplete fixed budget in {task} seed {seed}")
    if task == "SpeechCommands-v2":
        if (uniform["no_delta_self_loop"], silicon["no_delta_self_loop"]) != (False, True):
            raise ValueError("Speech requires the Delta self-loop restriction on the SiliconCost arm")
        if uniform["max_steps"] != 16575 or uniform["batch"] != 128 or uniform["recipe"]["epochs"] != 25:
            raise ValueError("Unexpected full-budget Speech recipe")
        if any(len(t["validation"]) != 25 or
               any(s["targets"] != 11005 for v in SNAPSHOTS for s in t[f"{v}_scores"].values())
               for t in trials.values()):
            raise ValueError("Incomplete Speech validation or held-out evaluation")
    if early_stop:
        for t in trials.values():
            patience = t["recipe"]["patience"]
            if t["steps"] != t["max_steps"] and t["steps"] - t["selected_step"] != (
                    t["max_steps"] // t["recipe"]["epochs"]) * patience:
                raise ValueError(f"Unexpected ETT stop in {task} seed {seed}")
    last_shared = min(t["steps"] for t in trials.values())
    witnesses = [{i: h for i, h in t["data_order_witnesses"].items() if int(i) <= last_shared}
                 for t in (uniform, silicon)]
    if not witnesses[0] or witnesses[0] != witnesses[1]:
        raise ValueError(f"Training data witnesses differ in {task} seed {seed}")
    for t in trials.values():
        for snapshot in SNAPSHOTS:
            if set(t[f"{snapshot}_scores"]) != set(CASES[task]):
                raise ValueError(f"Evaluation cases differ in {task} seed {seed}")
    return last_shared, len(witnesses[0])


def collect(remote, cpu, audit):
    binary_hash = audit["build"]["executable_sha256"]
    if digest(BIN) != binary_hash or "-mcpu=cortex-a76" not in audit["build"]["flags"]:
        raise RuntimeError("Expected the audited Cortex-A76-targeted binary")
    pairs, waiting = [], []
    speech_build = None
    ordinal = 0
    for task, (_, _, _, _, seeds) in CELLS.items():
        for seed in seeds:
            folders = {a: remote / task / MODE / str(seed) / a for a in ARMS}
            trials = {a: json.loads((p / "result.json").read_text(encoding="utf-8"))
                      for a, p in folders.items() if (p / "result.json").is_file()}
            first = ARMS[ordinal % len(ARMS)]
            ordinal += 1
            if len(trials) != len(ARMS):
                waiting.append(dict(task=task, seed=seed, available=list(trials),
                                    errors={a: json.loads((p / "error.json").read_text(encoding="utf-8"))
                                            for a, p in folders.items() if (p / "error.json").exists()}))
                continue
            shared, witnesses = validate_pair(task, seed, trials)
            benchmark, benchmark_hash = BIN, binary_hash
            if task == "SpeechCommands-v2":
                speech_build = speech_benchmark()
                benchmark, benchmark_hash = SPEECH_BIN, speech_build["executable_sha256"]
            arm64 = measure_pair(trials, folders, cpu, first, benchmark, benchmark_hash)
            snapshots = {}
            for v in SNAPSHOTS:
                cases = {}
                for a in ARMS:
                    t = trials[a]
                    m = t[v]
                    scores = t[f"{v}_scores"]
                    target = TARGETS.get(task)
                    numeric = arm64[v][a]
                    cases[a] = dict(scores=scores, accuracy_target=target,
                                    accuracy_target_met=(all(s["accuracy"] >= target for s in scores.values())
                                                         if target is not None else None),
                                    critical_path=m["critical_path"], cyclic_scc_columns=m["cyclic_scc_columns"],
                                    layer_widths=m["layer_widths"], executed_edges=m["edges"],
                                    topology=m["topology"], **numeric)
                snapshots[v] = cases
            pair = dict(task=task, seed=seed, mode=MODE, shared_training_steps=shared,
                        matched_batch_witnesses=witnesses, hardware=trials[ARMS[0]]["hardware"],
                        source_hashes=trials[ARMS[0]]["source_hashes"],
                        arm64_executable_sha256=benchmark_hash, arms={}, **snapshots)
            for a, t in trials.items():
                pair["arms"][a] = {k: t[k] for k in (
                    "steps", "max_steps", "width", "inner", "batch", "lr", "recipe", "plasticity", "selected_step",
                    "training_wall_s", "wall_s", "peak_cuda_allocated_mib", "cuda_steps", "initial_sha256",
                    "data_order_witnesses", "validation", "telemetry_before", "telemetry_after", "export_sha256")}
                if task == "SpeechCommands-v2":
                    pair["arms"][a]["no_delta_self_loop"] = t["no_delta_self_loop"]
            pairs.append(pair)
            print(task, seed, {v: {a: (snapshots[v][a]["p50_us"], snapshots[v][a]["parity"]["max_abs_diff"])
                                  for a in ARMS} for v in SNAPSHOTS}, flush=True)
    replays = [x["parity"] for p in pairs for v in SNAPSHOTS for x in p[v].values()]
    result = dict(status="partial" if waiting else
                  "full_budget_measured" if all(x["passes"] for x in replays) else "full_budget_measured_parity_failures",
                  expected_pairs=ordinal, measured_pairs=len(pairs), completed_export_replays=len(replays),
                  export_replays_passing=sum(x["passes"] for x in replays),
                  fp32_parity_limit_strict=1e-5,
                  silicon_cost=dict(lambda_depth=LAMBDA_DEPTH, lambda_scc=LAMBDA_SCC, lambda_edge=LAMBDA_EDGE,
                                    instantaneous_edge_bytes_per_feature=12, delayed_edge_bytes_per_feature=16,
                                    retirement="utility per relative column MACs plus incident bytes, or edge bytes"),
                  rk3588_board_acceptance="pending", arm64_environment=cpu_environment(cpu),
                  audited_binary_sha256=binary_hash, build=audit["build"],
                  timing="Pooled nearest rank from two 10,000-tick sweeps per export. ABBA or BAAB.",
                  timing_input="Single-stream synthetic backbone features, fixed by export width.",
                  pairs=pairs, waiting=waiting)
    if speech_build is not None:
        result["speech_arm64_build"] = speech_build
    size = len(json.dumps(result, allow_nan=False, indent=2).encode()) + 1
    if size >= 2_000_000:
        raise RuntimeError(f"Summary exceeds the compact deliverable size: {size} bytes")
    write(HERE / "silicon_cost_full_summary.json", result)
    return result


def plot(result, complete_required=True):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.ticker import MaxNLocator

    if complete_required and result["waiting"]:
        return
    colors = dict(zip(ARMS, ("#345887", "#bd4f2c"), strict=True))
    marks = {"selected": "o", "terminal": "D"}
    ink = "#17283a"
    fig = plt.figure(figsize=(16, 13.5), facecolor="white")
    grid = fig.add_gridspec(len(CELLS), 4,
                           width_ratios=(1.1, 1.1, 1.0, 1.0), wspace=.37, hspace=.70)
    fig.suptitle("Silicon-cost self-organization at full training budgets", x=.055, ha="left",
                 y=.98, fontsize=23, fontweight="bold", color=ink)
    fig.text(.055, .939, "RTX 5070 Ti scores  /  ARM64 WSL2 C++20 streaming measurements",
             color="#4e6070", fontsize=11)
    fig.subplots_adjust(left=.07, right=.98, top=.87, bottom=.095)
    for column, title in enumerate(("Score vs p50 latency", "Score vs executed MACs",
                                   "Uniform topology", "Silicon-cost topology")):
        fig.text((.07, .322, .57, .804)[column], .893, title, color=ink, fontsize=12, fontweight="bold")
    for row, task in enumerate(CELLS):
        pairs = [p for p in result["pairs"] if p["task"] == task]
        metric = "mse" if task == "ETTm1-H96" else "accuracy"
        primary = "clean" if metric == "mse" else CASES[task][-1]
        for c, (xkey, xlabel, scale) in enumerate((
                ("p50_us", "µs per tick", 1), ("executed_macs", "kMACs per tick", 1000))):
            ax = fig.add_subplot(grid[row, c])
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#a4b0ba")
            ax.set_axisbelow(True)
            ax.grid(alpha=.18)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_xlabel(xlabel, fontsize=8, color=ink, labelpad=2)
            if c == 0:
                ax.set_title(task, loc="left", fontsize=10, color=ink, fontweight="bold")
                ax.set_ylabel(f"{primary} " + ("MSE" if metric == "mse" else "accuracy (%)"), fontsize=8)
            points = []
            for p in pairs:
                for v in SNAPSHOTS:
                    xy = [(p[v][a][xkey] / scale, p[v][a]["scores"][primary][metric] *
                           (100 if metric == "accuracy" else 1)) for a in ARMS]
                    ax.plot(*zip(*xy), color="#71828c", lw=1, alpha=.52, zorder=2)
                    for a, point in zip(ARMS, xy, strict=True):
                        ax.scatter(*point, s=57, marker=marks[v], edgecolors=colors[a],
                                   facecolors="white" if v == "selected" else colors[a],
                                   linewidths=1.45, zorder=5 if v == "selected" else 4)
                        points.append(point)
            if points:
                extrema = sorted(set(points), key=lambda point: (point[0], -point[1] if metric == "accuracy" else point[1]))
                frontier, best = [], None
                for x, y in extrema:
                    value = -y if metric == "accuracy" else y
                    if best is None or value < best:
                        frontier.append((x, y))
                        best = value
                if len(frontier) > 1:
                    ax.step(*zip(*frontier), where="post", color="#70897e", ls=":", lw=1.3, zorder=1)
                if metric == "accuracy" and len({y for _, y in points}) == 1:
                    y = points[0][1]
                    ax.set_ylim(y - .8, min(100.12, y + .8))
            else:
                ax.text(.5, .5, "Pair pending", transform=ax.transAxes, ha="center", color="#4e6070")
        for c, a in enumerate(ARMS, 2):
            ax = fig.add_subplot(grid[row, c])
            ax.set_axis_off()
            if not pairs:
                continue
            model = next((p for p in pairs if p["seed"] == 0), pairs[0])["terminal"][a]
            topo = model["topology"]
            n = topo["capacity"]
            active = set(topo["scheduled"])
            pos = {"IN": (0, 0), "OUT": (4, 0)}
            pos.update({i: (1 + i // 2, .54 if i % 2 == 0 else -.54) for i in range(n)})
            for source, dest in model["executed_edges"]:
                s, d = "IN" if source == n else source, "OUT" if dest == n else dest
                delay = source < n and dest < n and (source >= dest or source % 2 != dest % 2)
                style = "arc3,rad=0.15" if delay else "arc3,rad=0"
                end = pos[d] if s != d else (pos[d][0] + .001, pos[d][1] + .001)
                start = pos[s]
                if s == d:
                    start, end = (start[0] - .13, start[1]), (end[0] + .13, end[1])
                    style = "arc3,rad=-1.9"
                ax.add_patch(FancyArrowPatch(start, end, connectionstyle=style, arrowstyle="-|>",
                                             color=colors[a], alpha=.62, lw=1.1,
                                             linestyle="--" if delay else "-", mutation_scale=8,
                                             shrinkA=0 if s == d else 11, shrinkB=0 if s == d else 11))
            for label, (x, y) in pos.items():
                on = isinstance(label, str) or label in active
                ax.scatter(x, y, s=275 if isinstance(label, str) else 240, color=colors[a] if on else "#e6ebee", zorder=4)
                text = label if isinstance(label, str) else ("D" if label % 2 == 0 else "G") + str(label)
                ax.text(x, y, text, ha="center", va="center", fontsize=7, color="white" if on else "#4e6070", zorder=5)
            ax.set(xlim=(-.35, 4.35), ylim=(-.99, .98))
            ax.text(0., -.12, f'{model["active_columns"]} active   ·   depth {model["critical_path"]}   ·   '
                    f'{model["cyclic_scc_columns"]} cyclic', transform=ax.transAxes, fontsize=8, color=ink)
    handles = [Line2D([], [], color=colors[a], marker="o", lw=0, label=label) for a, label in
               zip(ARMS, ("UniformSelfOrg", "SiliconCostSelfOrg"), strict=True)]
    handles += [Line2D([], [], marker=m, markerfacecolor="white" if v == "selected" else ink, color=ink,
                       lw=0, label=v.capitalize()) for v, m in marks.items()]
    handles += [Line2D([], [], color="#70897e", ls=":", label="Measured frontier")]
    fig.legend(handles=handles, ncol=5, loc="lower left", bbox_to_anchor=(.066, .038), frameon=False, fontsize=9)
    fig.text(.07, .025, "Seed 0 terminal topologies. Dashed edges read the preceding tick. "
             "The full JSON records FP32 gate results. RK3588 hardware acceptance pending.", color="#4e6070", fontsize=9)
    fig.savefig(HERE / "rk3588_full_pareto.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path)
    parser.add_argument("--plot-partial", action="store_true")
    args = parser.parse_args()
    if platform.machine() != "aarch64" or "microsoft" not in platform.release().lower():
        raise SystemExit("This audit requires a native ARM64 WSL2 CPU")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    audit = json.loads((HERE / "rk3588_audit.json").read_text(encoding="utf-8"))
    cpu = audit["environment"]["pinned_cpu"]
    previous = os.sched_getaffinity(0)
    if cpu not in previous:
        raise RuntimeError(f"Audited CPU {cpu} is unavailable")
    exports = args.exports.resolve()
    if not exports.is_relative_to(CACHE):
        raise ValueError("Stage all exports and raw measurements inside the run cache")
    result = collect(exports, cpu, audit)
    plot(result, complete_required=not args.plot_partial)
    return int(bool(result["waiting"]))


if __name__ == "__main__":
    sys.exit(main())
