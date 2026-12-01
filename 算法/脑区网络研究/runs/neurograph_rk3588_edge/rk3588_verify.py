"""CPU-only build, FP32 replay, systems audit and ARM64 timing of GPU exports."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = ROOT / ".cache" / "neurograph_rk3588_edge"
BIN = CACHE / "rk3588_bench"
os.environ.update(CUDA_VISIBLE_DEVICES="-1", MPLBACKEND="Agg", OMP_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
os.environ["MPLCONFIGDIR"] = str(CACHE / "mpl")
os.environ["XDG_CACHE_HOME"] = str(CACHE / "xdg")
sys.dont_write_bytecode = True

import numpy as np
import torch

from silicon_cost_experiment import ARMS, MODES, TASKS, ModeGraph, NeuroGraphBackbone, write

GEOMETRIES = {
    "LunarLander": (4, 40, 48),
    "A4": (6, 56, 56),
    "MQAR": (6, 72, 80),
    "Speech": (6, 96, 96),
}
REPLAY_TICKS = 256
PARITY_LIMIT = 1e-5
COMPILER = ["g++", "-std=c++20", "-O3", "-mcpu=cortex-a76", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror"]
WRAPS = "-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=aligned_alloc,--wrap=posix_memalign"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(*args, **kwargs):
    return subprocess.run([str(a) for a in args], check=True, text=True, capture_output=True, **kwargs).stdout.strip()


def cpu_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def cpu_environment(cpu):
    freq = f"/sys/devices/system/cpu/cpu{cpu}/cpufreq"
    return dict(uname=" ".join(platform.uname()), lscpu=run("lscpu"), pinned_cpu=cpu,
                available_vcpus=sorted(os.sched_getaffinity(0)),
                scaling_governor=cpu_text(freq + "/scaling_governor"),
                scaling_cur_freq_khz=cpu_text(freq + "/scaling_cur_freq"),
                thermal_sensors={str(z.parent): cpu_text(z) for z in Path("/sys/class/thermal").glob("thermal_zone*/temp")},
                cpu_only=True, cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                torch_version=str(torch.__version__), numpy_version=np.__version__)


def build():
    args = [*COMPILER, str(HERE / "rk3588_bench.cpp"), WRAPS, "-o", str(BIN)]
    first = subprocess.run(args, text=True, capture_output=True)
    fallback = None
    if first.returncode:
        if "-mcpu" not in first.stderr or not any(s in first.stderr for s in
                                                   ("unrecognized", "invalid", "unknown", "bad value")):
            raise SystemExit(first.stderr)
        fallback = first.stderr.strip()
        args[3] = "-march=armv8.2-a"
        run(*args)
    return dict(compiler=run("g++", "--version").splitlines()[0], flags=args[1:8] + [WRAPS],
                argv=args, fallback_reason=fallback, executable_sha256=digest(BIN),
                git_head=run("git", "-C", ROOT, "rev-parse", "HEAD"),
                source_sha256={p.name: digest(p) for p in (HERE / "rk3588_runtime.hpp",
                                                          HERE / "rk3588_bench.cpp", Path(__file__))})


def cmd(action, model, geometry, cpu, *rest, benchmark=BIN):
    try:
        return run(benchmark, action, model, *geometry, cpu, *rest)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{action} {model}: {exc.stderr}") from exc


def encode(tape, x, reset):
    with tape.open("wb") as f:
        f.write(struct.pack("<I", len(x)))
        for row, cut in zip(x, reset, strict=True):
            f.write(bytes([int(cut)]))
            f.write(row.numpy().astype("<f4").tobytes())


def raw_header(path):
    with path.open("rb") as f:
        magic, length = struct.unpack("<8sI", f.read(12))
        if magic != b"NGV3FP32":
            raise ValueError(f"Bad model header {path}")
        return json.loads(f.read(length))


def replay(graph, name, location, geometry, cpu, seed, path=None, *, benchmark=BIN):
    n, w, _ = geometry
    path = path or location / f"{name}.bin"
    tape = location / f"{name}.input"
    cpp = location / f"{name}.cpp-f32"
    expected = location / f"{name}.torch-f32"
    if not path.exists():
        graph.export_static_binary(path)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((REPLAY_TICKS, w), generator=rng)
    x[18:22] = 0
    x[74:77] *= 0.05
    x[146] *= 20
    reset = torch.zeros(len(x), dtype=torch.bool)
    reset[[0, 1, 19, 57, 105, 146, 147, 228]] = True
    encode(tape, x, reset)
    out = []
    graph.eval()
    graph.freeze_sparse_inference()
    with torch.inference_mode():
        state = None
        for t in range(len(x)):
            y, state = graph.step(x[t:t + 1], state, reset[t:t + 1])
            out.append(y[0].numpy())
        torch_ref = np.stack(out).astype("<f4")
        batched = graph(x[None], reset=reset[None])[0][0].numpy()
    torch_ref.tofile(expected)
    cmd("replay", path, geometry, cpu, tape, cpp, benchmark=benchmark)
    result = np.fromfile(cpp, dtype="<f4").reshape(len(x), w)
    delta = np.abs(result - torch_ref)
    max_abs_diff = float(delta.max())
    where = [int(i) for i in np.unravel_index(delta.argmax(), delta.shape)]
    source = raw_header(path)
    return dict(name=name, geometry=dict(cols=n, width=w, inner=geometry[2], heads=graph.heads),
                ticks=len(x), reset_ticks=reset.nonzero().flatten().tolist(),
                max_abs_diff=max_abs_diff, max_abs_diff_location=where,
                pytorch_value=float(torch_ref[tuple(where)]), cpp_value=float(result[tuple(where)]),
                rms_diff=float(np.sqrt(np.mean(delta.astype("f8") ** 2))),
                pytorch_sequence_vs_step_max_abs_diff=float(np.max(np.abs(batched - torch_ref))),
                passes=bool(np.isfinite(delta).all() and max_abs_diff < PARITY_LIMIT),
                modulatory_cross_stream=bool(source.get("modulatory_cross_stream", False)),
                model_sha256=digest(path), input_sha256=digest(tape), pytorch_sha256=digest(expected),
                cpp_sha256=digest(cpp), artifact_dir=location.relative_to(ROOT).as_posix(),
                topology=source["topology"])


def reset_graph(graph, alive):
    n = graph.n_max
    graph.alive = [i in alive for i in range(n)]
    graph.admission = [float(on) for on in graph.alive]
    graph.edges = [[False] * (n + 1) for _ in range(n + 1)]
    graph.edge_admission = [[0.] * (n + 1) for _ in range(n + 1)]
    graph.gain.zero_()
    graph.invalidate()


@torch.no_grad()
def fixture(geometry, mode, arm, seed):
    n, w, inner = geometry
    torch.manual_seed(seed)
    cls = NeuroGraphBackbone if mode == "v3" else ModeGraph
    mode_args = {} if mode == "v3" else dict(modulatory=True)
    graph = cls(w, 4, inner, n, n, **mode_args).eval()
    if arm == "dense":
        active = list(range(n))
    elif w == 96:
        active = [0, 2, 4]
    elif n == 6:
        active = [0, 1, 2]
    else:
        active = [0, 1]
    disconnected = n - 1
    reset_graph(graph, active if arm == "dense" else [*active, disconnected])
    for d in active:
        graph.set_edge(n, d, .94, .64 if d % 2 == 0 else -.71)
        graph.set_edge(d, n, .86, 1.1 if d % 2 == 0 else -.88)
    for s, d, adm, gain in ((0, 1, .71, -.65), (1, 0, .84, .59), (0, 2, .91, .47),
                            (2, 0, .77, -.52), (1, 2, .72, .53), (1, 3, .8, .41),
                            (2, 4, .91, .47), (4, 0, .67, .50), (1, 5, .72, -.34),
                            (5, 3, .80, .41), (0, 4, .49, .27), (2, 2, .65, -.48)):
        if s in active and d in active:
            graph.set_edge(s, d, adm, gain)
    if arm == "sparse":
        # A zero-gain competitor still modifies entmax. An exact zero admission
        # removes the edge from both the simplex and the work list.
        graph.set_edge(disconnected, n, 1., 0.)
        graph.set_edge(disconnected, active[0], 0., -.98)
        graph.set_edge(n, disconnected, .89, 1.)
        graph.set_edge(disconnected, disconnected, 1., .9)
    rng = torch.Generator(device="cpu").manual_seed(seed + 999)
    for column in graph.columns:
        column.conv[:, :3].copy_(.21 * torch.randn(w, 3, generator=rng))
        column.conv[:, -1].add_(.11 * torch.randn(w, generator=rng))
    graph.keys.mul_(2.5)
    return graph


@torch.no_grad()
def lifecycle_model():
    torch.manual_seed(3817)
    graph = NeuroGraphBackbone(40, 4, 48, 4, 3).eval()
    n = graph.n_max
    reset_graph(graph, [0, 1, 2])
    graph.query.weight.zero_()
    graph.query.weight[0, 0] = 1.
    graph.query.weight[1, 1] = 1.
    graph.keys.zero_()
    for slot in range(3):
        graph.set_edge(n, slot, 1., 1.)
        graph.set_edge(slot, n, 1., 1.)
    graph.keys[n, 1, 0] = 2.
    graph.keys[n, 2, 1] = -2.
    graph.set_edge(0, 1, 1., .7)
    graph.keys[1, 0, 1] = -2.
    return graph


def archived_models():
    names = {"LunarLander": ("LunarLander-v3", ".0003", "checkpoint.pt"),
             "A4": ("A4", ".003", "best.pt"),
             "MQAR": ("MQAR-256", ".001", "best.pt"),
             "Speech": ("SpeechCommands-v2", ".001", "best.pt")}
    for short, (task, lr, file) in names.items():
        path = ROOT / ".cache" / "neurograph_v3" / "pilot" / task / "NeuroGraphV3-SelfOrg" / "full"
        path = path / f"s0-0{lr}" / file
        if not path.is_file():
            yield short, None, None, {"checkpoint_missing": path.relative_to(ROOT).as_posix()}
            continue
        raw = torch.load(path, map_location="cpu", weights_only=True)
        while isinstance(raw, dict) and not any(k.endswith("query.weight") for k in raw):
            entry = next((k for k in ("model", "state_dict", "model_state_dict", "policy", "weights")
                          if isinstance(raw.get(k), dict)), None)
            if entry is None:
                raise ValueError(f"No model weights in {path}. Outer keys: {list(raw)}")
            raw = raw[entry]
        prefix = next(k.removesuffix("query.weight") for k in raw if k.endswith("query.weight"))
        params = {k.removeprefix(prefix): v for k, v in raw.items() if k.startswith(prefix)}
        w = params["query.weight"].shape[1]
        n = params["apical_scale"].numel()
        inner = params["columns.0.ff.up.weight"].shape[0] // 2
        heads = params["columns.0.gates.bias"].numel() // 2
        model = NeuroGraphBackbone(w, heads, inner, n, n)
        model.load_state_dict(params)
        yield short, model.eval(), (n, w, inner), dict(checkpoint=path.relative_to(ROOT).as_posix(),
                                                       checkpoint_sha256=digest(path))


def time_arm(export, output, geometry, cpu):
    result = json.loads(cmd("timing", export, geometry, cpu, output))
    result["sizeof_kib"] = result["sizeof_bytes"] / 1024
    result["storage_below_l2_capacity"] = result["sizeof_bytes"] <= 512 * 1024
    result["storage_below_l3_capacity"] = result["sizeof_bytes"] <= 3 * 1024 * 1024
    result["raw_ns_le_u64"] = output.relative_to(ROOT).as_posix()
    result["raw_sha256"] = digest(output)
    result["model_sha256"] = digest(export)
    return result


def invalid_inputs(graph_file, location, geometry, cpu):
    blob = graph_file.read_bytes()
    checks = {}
    variants = {
        "wrong_magic": b"AAAAAAAA" + blob[8:],
        "truncated_payload": blob[:-40],
        "unknown_version": blob.replace(b'"version":1,', b'"version":2,', 1),
        "bad_alignment": blob.replace(b'"offset":0,', b'"offset":1,', 1),
    }
    for name, value in variants.items():
        assert value != blob
        path = location / f"invalid-{name}.bin"
        path.write_bytes(value)
        cmd("reject", path, geometry, cpu)
        checks[name] = True
    return checks


def local_audit(cpu, stress_exports=None, speech_diagnostic=None):
    build_info = build()
    env = cpu_environment(cpu)
    location = CACHE / "fixtures"
    location.mkdir(parents=True, exist_ok=True)
    parity, latency = [], {}
    for task, geometry in GEOMETRIES.items():
        for mode in MODES:
            for arm in ("dense", "sparse"):
                name = f"{task}-{mode}-{arm}"
                graph = fixture(geometry, mode, arm, 5203)
                path = location / f"{name}.bin"
                graph.export_static_binary(path)
                evidence = replay(graph, name, location, geometry, cpu, 3812, path)
                parity.append(evidence)
                latency[name] = time_arm(path, location / f"{name}.timing-ns", geometry, cpu)
                print(name, "parity", evidence["max_abs_diff"], "p50", latency[name]["p50_us"], flush=True)
    archived_gaps = []
    for name, graph, geo, record in archived_models():
        if graph is None:
            archived_gaps.append(dict(name=name, **record))
            continue
        file = location / f"{name}-trained.bin"
        graph.export_static_binary(file)
        evidence = replay(graph, f"{name}-trained", location, geo, cpu, 543, file)
        parity.append(dict(**evidence, **record))
        print(name, "trained parity", evidence["max_abs_diff"], flush=True)

    max_geometry = (8, 96, 224)
    max_path = location / "max-capacity.bin"
    max_graph = fixture(max_geometry, "modulatory_cross_stream", "dense", 712)
    max_graph.export_static_binary(max_path)
    max_replay = replay(max_graph, "max-capacity", location, max_geometry, cpu, 5113, max_path)
    parity.append(max_replay)
    print("max-capacity parity", max_replay["max_abs_diff"], flush=True)

    lifecycle_path = location / "lifecycle.bin"
    lifecycle_model().export_static_binary(lifecycle_path)
    life = json.loads(cmd("lifecycle", lifecycle_path, GEOMETRIES["LunarLander"], cpu))
    print("lifecycle", life, flush=True)
    heap = json.loads(cmd("heap", location / "LunarLander-modulatory_cross_stream-sparse.bin",
                          GEOMETRIES["LunarLander"], cpu))
    print("heap", heap, flush=True)
    bad_data = invalid_inputs(lifecycle_path, location, GEOMETRIES["LunarLander"], cpu)
    max_runtime = time_arm(max_path, location / "max-capacity.timing-ns", max_geometry, cpu)
    speedups = {}
    for task in GEOMETRIES:
        for mode in MODES:
            dense = latency[f"{task}-{mode}-dense"]
            sparse = latency[f"{task}-{mode}-sparse"]
            speedups[f"{task}-{mode}"] = {
                "p50_speedup": dense["p50_us"] / sparse["p50_us"],
                "p95_speedup": dense["p95_us"] / sparse["p95_us"],
                "p99_speedup": dense["p99_us"] / sparse["p99_us"],
                "p50_delta_us": dense["p50_us"] - sparse["p50_us"],
                "active_mac_reduction": 1 - sparse["avg_executed_macs_per_tick"] / dense["avg_executed_macs_per_tick"],
            }
    gates = {
        "fp32_parity": all(result["passes"] for result in parity),
        "heap": all(heap[key] == 0 for key in ("step_new", "step_c", "step_and_learn_new", "step_and_learn_c")),
        "zero_jumps": all(life[k] == 0 for k in ("birth_jump", "automatic_birth_jump", "automatic_next_jump",
                         "edge_death_jump", "edge_next_jump", "column_death_jump", "column_next_jump"))
        and all(life[k] > 0 for k in ("edge_deaths", "column_deaths", "automatic_births")),
        "drift_adaptation": life["online_mse"] < life["fixed_mse"] and life["out_gain_multiplier"] != 1,
        "rare_regime_survival": life["rare_present"] and not life["rare_without_spacing_present"]
        and life["rare_out_edge_present"] and not life["rare_out_edge_without_spacing_present"],
        "malformed_export_rejection": all(bad_data.values()),
    }
    report = dict(
        status="passed" if all(gates.values()) else "gate_failures", environment=env,
        build=build_info, gates=gates, parity_limit_strict=PARITY_LIMIT, parity=parity,
        checkpoint_gaps=archived_gaps, heap=heap, lifecycle=life, invalid_exports=bad_data,
        latency=latency, speedups=speedups, max_capacity_runtime=max_runtime,
        rk3588_board_acceptance="pending", timing_statistic="nearest rank, no timer overhead subtraction",
        system_limitations=["WSL wall-clock timings and CPU usage for a single vCPU",
                            "Control period, deadlines, target power/thermal budgets and WCET time pending"])
    if stress_exports is not None:
        report["evolved_screen_stress"] = verify_evolved_screen(stress_exports, cpu)
    if speech_diagnostic is not None:
        details = json.loads(speech_diagnostic.read_text(encoding="utf-8"))
        if details["runtime_sha256"] != build_info["source_sha256"]["rk3588_runtime.hpp"]:
            raise ValueError("The Speech diagnostic used different runtime arithmetic")
        report["speech_stress_diagnostic"] = details
    write(HERE / "rk3588_audit.json", report)
    return gates


def import_graph(path):
    raw = path.read_bytes()
    data = raw_header(path)
    base = (12 + struct.unpack_from("<I", raw, 8)[0] + 31) & ~31
    width, inner, heads, n = (data[key] for key in ("width", "inner", "heads", "capacity"))
    model = ModeGraph(width, heads, inner, n, n, modulatory=data.get("modulatory_cross_stream", False))
    def array(key):
        item = data["arrays"][key]
        array = np.frombuffer(raw, dtype=item["dtype"], count=item["nbytes"] // np.dtype(item["dtype"]).itemsize,
                              offset=base + item["offset"])
        return array.reshape(item["shape"]).copy()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.copy_(torch.from_numpy(array(name)))
    model.macro_residual = data["macro_residual"]
    model.allow_feedback = data["allows_feedback"]
    model.set_extra_state(dict(alive=array("alive").astype(bool).tolist(), generation=array("generation").tolist(),
                               admission=array("column_admission").tolist(), edges=array("edge_mask").astype(bool).tolist(),
                               edge_admission=array("edge_admission").tolist(), lifecycle=None))
    return model.eval(), (n, width, inner)


def verify_evolved_screen(exports, cpu):
    report = json.loads((HERE / "silicon_cost_summary.json").read_text(encoding="utf-8"))
    cases = []
    for trial in report["trials"]:
        task, mode, seed, arm = (trial[name] for name in ("task", "mode", "seed", "arm"))
        relative = Path(task) / mode / str(seed) / arm
        target = CACHE / "screen-audit-replay" / relative
        target.mkdir(parents=True, exist_ok=True)
        for snapshot in ("selected", "terminal"):
            model = exports / relative / f"{snapshot}.bin"
            prior = trial[snapshot]["arm64_fp32_parity"]
            if digest(model) != prior["model_sha256"]:
                raise ValueError(f"Screen export differs from the original verification: {model}")
            graph, geo = import_graph(model)
            result = replay(graph, f"{snapshot}-parity", target, geo, cpu, 5123, model)
            if prior["input_sha256"] != result["input_sha256"]:
                raise ValueError(f"Original stress tape changed for {model}")
            cases.append(dict(task=task, mode=mode, seed=seed, arm=arm, snapshot=snapshot, **result))
    passed = sum(c["passes"] for c in cases)
    failures = {c["model_sha256"] for c in cases if not c["passes"]}
    print(f"Evolved screen stress: {passed}/{len(cases)} passed, {len(failures)} unique failing exports",
          flush=True)
    return dict(passed=passed, total=len(cases), unique_failing_exports=len(failures),
                max_abs_diff=max(c["max_abs_diff"] for c in cases), cases=cases)


def collect(remote, cpu):
    if not BIN.is_file():
        raise FileNotFoundError("Run local verification to build the pinned ARM64 benchmark first")
    audit = json.loads((HERE / "rk3588_audit.json").read_text(encoding="utf-8"))
    if digest(BIN) != audit["build"]["executable_sha256"]:
        raise RuntimeError("The local benchmark differs from the audited binary")
    records, failures = [], []
    for folder in remote.glob("*/*/*/*"):
        result = folder / "result.json"
        if not result.is_file():
            error = folder / "error.json"
            if error.is_file():
                failures.append(json.loads(error.read_text(encoding="utf-8")))
            continue
        trial = json.loads(result.read_text(encoding="utf-8"))
        if trial["hardware"]["host"].casefold() != "c3743" or "RTX 5070 Ti" not in trial["hardware"]["gpu"]:
            raise RuntimeError(f"Unexpected GPU provenance in {result}")
        for version in ("terminal", "selected"):
            file = folder / f"{version}.bin"
            graph, geometry = import_graph(file)
            value = trial[version]
            timing_file = folder / f"{version}.timing-ns"
            cached = folder / f"{version}.arm64.json"
            identity = dict(binary=audit["build"]["executable_sha256"], model=digest(file), cpu=cpu)
            prior = json.loads(cached.read_text(encoding="utf-8")) if cached.is_file() else {}
            if prior.get("identity") == identity:
                timing, parity = prior["timing"], prior["parity"]
            else:
                timing = time_arm(file, timing_file, geometry, cpu)
                parity = replay(graph, f"{version}-parity", folder, geometry, cpu, 5123, file)
                write(cached, dict(identity=identity, timing=timing, parity=parity))
            if timing["active_columns"] != value["active_columns"]:
                raise RuntimeError(f"Structural sparsity differs in {file}")
            value["gpu_export_structural_macs"] = value["active_macs"]
            value["active_macs"] = timing["static_macs_per_tick"]
            value["arm64"] = timing
            value["arm64_fp32_parity"] = parity
        print(trial["task"], trial["mode"], trial["seed"], trial["arm"], "terminal",
              trial["terminal"]["arm64"]["p50_us"], flush=True)
        records.append(trial)
    pairs = []
    expected_confirm = {"Parity", "A4"}
    keys = {(t, m, s) for t in TASKS for m in MODES for s in [0, 1] if s == 0 or t in expected_confirm}
    def key(r):
        return r["task"], r["mode"], r["seed"]
    matched = {}
    for task, mode, seed in sorted(keys | {key(r) for r in records}):
        arms = {r["arm"]: r for r in records if key(r) == (task, mode, seed)}
        if set(arms) != set(ARMS):
            pairs.append(dict(task=task, mode=mode, seed=seed, status="missing_arm", available=sorted(arms)))
            continue
        a, b = (arms[name] for name in ARMS)
        fields = ("initial_sha256", "training_sample_sha256", "initial_topology", "steps", "batch", "lr",
                  "hardware", "source_sha256")
        same = all(a[k] == b[k] for k in fields)
        parity = all(r[v]["arm64_fp32_parity"]["passes"] for r in (a, b) for v in ("terminal", "selected"))
        status = "complete" if same and parity else "evolved_export_parity_failure" if same else "unmatched"
        entry = dict(task=task, mode=mode, seed=seed, status=status,
                     same_init_and_training_budget=same, arm64_parity_gate=parity)
        for version in ("terminal", "selected"):
            u, v = (r[version] for r in (a, b))
            key_scores = version + "_scores"
            score_delta = {name: {metric: b[key_scores][name][metric] - val for metric, val in values.items()
                                  if metric in ("accuracy", "mse")} for name, values in a[key_scores].items()}
            entry[version] = dict(silicon_minus_uniform_score=score_delta,
                                  mac_ratio=v["active_macs"] / u["active_macs"],
                                  measured_mac_ratio=v["arm64"]["avg_executed_macs_per_tick"] /
                                  u["arm64"]["avg_executed_macs_per_tick"],
                                  arm64_p50_speedup=u["arm64"]["p50_us"] / v["arm64"]["p50_us"],
                                  arm64_p99_speedup=u["arm64"]["p99_us"] / v["arm64"]["p99_us"],
                                  depth_delta=v["critical_path"] - u["critical_path"],
                                  cyclic_columns_delta=v["cyclic_scc_columns"] - u["cyclic_scc_columns"])
        pairs.append(entry)
        matched[task, mode, seed] = arms
    measured = all(p.get("same_init_and_training_budget") for p in pairs) and not failures
    all_parity = all(p.get("arm64_parity_gate") for p in pairs)
    status = "complete" if all_parity and measured else "measured_with_parity_failures" if measured else "partial"
    write(HERE / "silicon_cost_summary.json", dict(
        status=status, all_pairs_measured=measured, all_evolved_exports_pass_parity=all_parity,
        expected_seed0_pairs=len(TASKS) * len(MODES), requested_seed1_fast_tasks=sorted(expected_confirm),
        offline=True, observed_remote_failures=failures, pair_results=pairs,
        trials=sorted(records, key=lambda r: (*key(r), ARMS.index(r["arm"]))),
        terminal_technology="WSL2 aarch64 Cortex-A76-targeted native C++20 NEON",
        rk3588_board_acceptance="pending"))
    figure(audit, matched)
    return pairs


def figure(audit, pairs):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch

    fig = plt.figure(figsize=(21, 13), layout="constrained")
    fig.patch.set_facecolor("white")
    grid = fig.add_gridspec(3, 5, height_ratios=[1.35, 1.2, 1.0])
    blue, red, charcoal = "#1c5b82", "#b73d2e", "#202733"
    fig.suptitle("NeuroGraph edge runtime and compute-cost self-organization",
                 color=charcoal, fontsize=22, weight="bold")
    ax = fig.add_subplot(grid[0, :3])
    labels = list(GEOMETRIES)
    for i, name in enumerate(labels):
        dense = audit["latency"][f"{name}-v3-dense"]
        sparse = audit["latency"][f"{name}-v3-sparse"]
        for j, (row, color) in enumerate(((dense, blue), (sparse, red))):
            y = i + (j - .5) * .28
            ax.barh(y, row["p50_us"], height=.24, color=color)
            ax.plot([row["p50_us"], row["p99_us"]], [y, y], color=color, linewidth=2)
            ax.scatter(row["p99_us"], y, color=color, s=18)
            ax.text(row["p99_us"] + 1.5, y, f'{row["p50_us"]:.1f} / {row["p99_us"]:.1f}',
                    va="center", fontsize=8.5)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.17 * max(audit["latency"][f"{n}-v3-{arm}"]["p99_us"]
                             for n in labels for arm in ("dense", "sparse")))
    ax.set_xlabel("Microseconds per tick (bars p50, dots p99)")
    ax.set_title("Pinned WSL2 ARM64 streaming, 10,000 ticks per topology", loc="left", weight="bold")
    ax.legend(handles=[Line2D([0], [0], color=blue, lw=5, label="Dense"),
                       Line2D([0], [0], color=red, lw=5, label="Macro-sparse")], loc="lower right")

    ax = fig.add_subplot(grid[0, 3:])
    reductions = [100 * audit["speedups"][f"{n}-v3"]["active_mac_reduction"] for n in labels]
    speedup = [audit["speedups"][f"{n}-v3"]["p50_speedup"] for n in labels]
    ax.bar(labels, reductions, color=blue, width=.6)
    ax.set_ylabel("Executed MAC reduction (%)", color=blue)
    ax.set_ylim(0, max(reductions) * 1.3)
    speed_axis = ax.twinx()
    speed_axis.plot(labels, speedup, color=red, marker="o", linewidth=2)
    speed_axis.set_ylabel("Dense / sparse p50", color=red)
    speed_axis.set_ylim(min(1, min(speedup) * .9), max(1.1, max(speedup) * 1.24))
    ax.set_title("Block-skip savings on v3 fixtures", loc="left", weight="bold")

    markers = {"v3": "o", "modulatory_cross_stream": "s"}
    outcome = {"Parity": "L256", "A4": "L128", "MQAR-256": "L256",
               "SpeechCommands-v2": "clean", "ETTm1-H96": "clean"}
    for col, task in enumerate(TASKS):
        ax = fig.add_subplot(grid[1, col])
        ax.set_title(task, loc="left", weight="bold")
        ax.set_xlabel("Executed MAC/tick (thousands)")
        mse = task == "ETTm1-H96"
        metric = "mse" if mse else "accuracy"
        ax.set_ylabel("MSE ↓" if mse else "Accuracy (%) ↑")
        candidates = []
        for (name, mode, seed), arms in sorted(pairs.items()):
            if name != task:
                continue
            x, y = [], []
            for arm, color in zip(ARMS, (blue, red), strict=True):
                record = arms[arm]
                x.append(record["terminal"]["arm64"]["avg_executed_macs_per_tick"] / 1000)
                score = record["terminal_scores"][outcome[task]][metric]
                y.append(score if mse else 100 * score)
                ax.scatter(x[-1], y[-1], marker=markers[mode], facecolors=color if seed == 0 else "white",
                           edgecolors=color, s=64, zorder=4)
                if seed == 0:
                    candidates.append((x[-1], y[-1]))
            ax.plot(x, y, color="#83909c", linewidth=1, alpha=.7)
        # Pareto front pooled descriptively over seed-0 modes for this task.
        best = float("inf") if mse else -float("inf")
        front = []
        for x, y in sorted(candidates, key=lambda point: (point[0], point[1] if mse else -point[1])):
            if (y < best if mse else y > best):
                best = y
                front.append((x, y))
        if len(front) > 1:
            ax.plot(*zip(*front), ls="--", lw=1, color="#303d48", zorder=2)
        if candidates and not mse:
            bottom, top = ax.get_ylim()
            ax.set_ylim(max(0, bottom), min(100.5, top))
            ax.set_yticks([y for y in ax.get_yticks() if 0 <= y <= 100])
        if not candidates:
            ax.text(.5, .5, "Paired export pending", transform=ax.transAxes, ha="center")
        if col == 0:
            ax.legend(handles=[
                Line2D([0], [0], marker="o", color=blue, ls="", label="Uniform"),
                Line2D([0], [0], marker="o", color=red, ls="", label="Silicon cost"),
                Line2D([0], [0], marker="o", color=charcoal, ls="", label="v3"),
                Line2D([0], [0], marker="s", color=charcoal, ls="", label="Modulatory"),
                Line2D([0], [0], marker="o", mfc="white", color=charcoal, ls="", label="Seed 1")],
                fontsize=8, loc="best")

        subgrid = grid[2, col].subgridspec(2, 1)
        for j, (arm, color) in enumerate(zip(ARMS, (blue, red), strict=True)):
            ax = fig.add_subplot(subgrid[j, 0])
            ax.set_axis_off()
            records = pairs.get((task, "modulatory_cross_stream", 0)) or pairs.get((task, "v3", 0))
            if not records:
                continue
            topology = records[arm]["terminal"]
            n = topology["capacity"]
            active = set(topology["topology"]["scheduled"])
            node = {i: (1 + i // 2, .65 if i % 2 == 0 else -.65) for i in range(n)}
            node |= {"IN": (0, 0), "OUT": (1 + (n + 1) // 2, 0)}
            for s, d in topology["edges"]:
                p, q = node["IN" if s == n else s], node["OUT" if d == n else d]
                delayed = next(e["delay"] for e in topology["topology"]["edges"] if (e["src"], e["dst"]) == (s, d))
                if s == d:
                    p, q = (p[0] - .15, p[1] + .1), (p[0] + .15, p[1] + .1)
                patch = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8,
                                        shrinkA=10 if s != d else 1, shrinkB=10 if s != d else 1,
                                        connectionstyle=f"arc3,rad={-.30 if delayed else .06}",
                                        color=color if not delayed else "#696284",
                                        linestyle="--" if delayed else "-", linewidth=1.1, alpha=.83)
                ax.add_patch(patch)
            for slot, (x, y) in node.items():
                on = slot in active or isinstance(slot, str)
                label = slot if isinstance(slot, str) else f'{"D" if slot % 2 == 0 else "G"}{slot}'
                ax.scatter(x, y, s=340, color=color if on else "#e3e7eb", zorder=4)
                ax.text(x, y, label, color="white" if on else charcoal, ha="center", va="center", fontsize=8, zorder=5)
            ax.set_xlim(-.35, 1 + (n + 1) // 2 + .35)
            ax.set_ylim(-1.0, 1.04)
            ax.set_title(("Uniform" if j == 0 else "Silicon cost") + f'  ·  {len(active)}/{n} active',
                         loc="left", fontsize=9)
    fig.supxlabel("Seed-0 terminal modulatory topologies · dashed edges read the preceding tick", fontsize=11)
    fig.savefig(HERE / "rk3588_edge_results.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--collect", type=Path, help="Local directory containing downloaded GPU arms and exports")
    parser.add_argument("--plot-local", action="store_true")
    parser.add_argument("--stress-exports", type=Path, help="Recheck the original evolved screening exports")
    parser.add_argument("--speech-diagnostic", type=Path, help="Attach the targeted Speech stress trace evidence")
    args = parser.parse_args()
    if platform.machine() != "aarch64" or "microsoft" not in platform.release().lower():
        raise SystemExit("Native aarch64 WSL2 host required for this audit")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    affinity = os.sched_getaffinity(0)
    cpu = args.cpu if args.cpu is not None else 5 if 5 in affinity else min(affinity)
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.collect:
        pairs = collect(args.collect.resolve(), cpu)
        return int(any(p["status"] != "complete" for p in pairs))
    if args.plot_local:
        figure(json.loads((HERE / "rk3588_audit.json").read_text(encoding="utf-8")), {})
        return 0
    gates = local_audit(cpu, args.stress_exports, args.speech_diagnostic)
    return int(not all(gates.values()))


if __name__ == "__main__":
    sys.exit(main())

