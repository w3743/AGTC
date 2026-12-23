"""用各任务种子 0 的测试流审计 ARM64 单拍执行。"""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import struct

import numpy as np
import torch

from runs.neurograph_v55.run_full import (A4, ETT, MOTOR, MQAR, SPEECH, VISION, REGIMES,
                                           CACHE, HERE, ROOT, RUNS, checkpoint, get_cell,
                                           load, previous, recipe, vision)
from neurograph_v5.native import FLAGS, LIMIT, WRAPS, command, digest, stress_tape
from neurograph_v4.protocol_ng import gpu_sample, hardware
from common import trial_lock

TASKS = (A4, ETT, MOTOR, VISION, MQAR, SPEECH)
EDGE = RUNS / "neurograph_rk3588_edge"
SAMPLES = 8


@lru_cache(maxsize=1)
def cpu_info(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    files = (path / "regs/identification/midr_el1", path / "cpufreq/scaling_cur_freq",
             path / "cpufreq/scaling_governor")
    return {p.name: p.read_text().strip() if p.is_file() else None for p in files}


@lru_cache(maxsize=None)
def build(capacity, width, inner):
    folder = CACHE / "native" / "build"
    folder.mkdir(parents=True, exist_ok=True)
    executable = folder / f"audit-{capacity}-{width}-{inner}"
    command("g++", *FLAGS, f"-DNG_CAPACITY={capacity}", f"-DNG_WIDTH={width}", f"-DNG_INNER={inner}",
            HERE / "native.cpp", WRAPS, "-o", executable)
    return executable


def export(target, graph, motor):
    graph.export_static_binary(target)
    if motor is None:
        return
    original = target.read_bytes()
    _, length = struct.unpack_from("<8sI", original)
    manifest = json.loads(original[12:12 + length])
    payload = bytearray(original[(12 + length + 63) & ~63:])
    manifest["motor_encoder_skip"] = True
    for name, tensor in motor.named_parameters():
        if name.startswith("core."):
            continue
        array = tensor.detach().numpy().astype("<f4")
        payload.extend(bytes(-len(payload) % 64))
        manifest["arrays"][f"motor.{name}"] = dict(dtype="<f4", shape=list(array.shape),
                                                       offset=len(payload), nbytes=array.nbytes)
        payload.extend(array.tobytes())
    header = json.dumps(manifest, separators=(",", ":"), allow_nan=False).encode()
    prefix = struct.pack("<8sI", b"NGV4FP32", len(header)) + header
    target.write_bytes(prefix + bytes(-len(prefix) % 64) + payload)


def sequences(features):
    count, steps, width = features.shape
    reset = torch.zeros((count, steps), dtype=torch.bool)
    reset[:, 0] = True
    return features.reshape(-1, width).contiguous(), reset.flatten()


@torch.inference_mode()
def flight_tape(model, regime):
    import control

    arena = control.Arena("lunar", regime=regime)
    values, cuts = [], []
    try:
        for seed in (78_000_000, 78_000_001):
            obs, _, _ = arena.reset(seed)
            state, first = None, True
            for _ in range(1000):
                x = torch.as_tensor(obs, dtype=torch.float32)
                reset = torch.tensor([first])
                values.append(x.clone())
                cuts.append(first)
                logits, _, state = model.step(x[None], state, reset)
                (obs, _, _), _, terminal, truncated, _ = arena.step(int(logits.argmax(-1)))
                first = False
                if terminal or truncated:
                    break
    finally:
        arena.close()
    return torch.stack(values), torch.tensor(cuts, dtype=torch.bool)


@torch.inference_mode()
def task_tapes(task, model):
    import train

    if task == MOTOR:
        return {name: flight_tape(model, name) for name in REGIMES}
    if task == A4:
        tracking = recipe.v3.tracking
        table = tracking.multiplication(task, "cuda")
        return {f"tokens_L{steps}": sequences(model.input(tracking.heldout(
            table, steps, 47_000_013 + steps, count=SAMPLES)[0].cpu())) for steps in tracking.LENGTHS[task]}
    if task == VISION:
        test = vision.Data().test
        indices = torch.linspace(0, len(test) - 1, 32, device="cuda").long()
        return {"test_patches": sequences(model.embed(test[indices].cpu()))}
    data = train.open_data(task, "cuda")

    def inputs(split, **options):
        return next(data.batches(split, SAMPLES, train.generator(43981), **options))[0]

    if task == MQAR:
        return {f"queries_L{steps}": sequences(model.input(inputs("test", length=steps).cpu()))
                for steps in (256, 512)}
    perturb = train.generator(43982)
    if task == SPEECH:
        indices = torch.linspace(0, len(data.x["test"]) - 1, SAMPLES, device="cuda").long()
        return {name: sequences(model.input(data.corrupt(data.x[split][indices].float(), name, perturb).cpu()))
                for name, split in (("clean", "test"), ("noise_5db", "test-noise"), ("time_dropout", "test"))}
    lo, hi = data.bounds["test"]
    lookback = len(data.offset) - data.horizon
    start = max(0, lo - lookback)
    indices = torch.linspace(start, hi - len(data.offset), SAMPLES, device="cuda").long()
    clean = data.values[indices[:, None] + data.offset[:lookback]]
    keep = torch.rand((len(clean), 1, clean.shape[-1]), device=clean.device, generator=perturb) >= .10
    noise = torch.randn(clean.shape, device=clean.device, generator=perturb) * .25
    stressed = (clean + noise).masked_fill(~keep, 0)
    return {name: sequences(model.input(model.revin.normalize(x.cpu())[0]))
            for name, x in (("clean", clean), ("sensor_stress", stressed))}


def artifact(path):
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=digest(path))


@torch.inference_mode()
def replay(folder, name, fn, values, resets, run):
    tape, expected, observed = (folder / f"{name}.{suffix}" for suffix in ("input", "torch-f32", "cpp-f32"))
    width = values.shape[-1]
    frames = np.empty(len(values), dtype=[("reset", "u1"), ("input", "<f4", width)])
    frames["reset"], frames["input"] = resets.numpy(), values.numpy()
    # Both streams start from zero state and consume identical frame/reset bytes.
    tape.write_bytes(struct.pack("<I", len(values)) + frames.tobytes())
    state, rows = None, []
    for x, cut in zip(values, resets, strict=True):
        out, state = fn(x[None], state, cut[None])
        rows.append(out[0])
    ref = torch.stack(rows).numpy().astype("<f4")
    ref.tofile(expected)
    run("replay", tape, observed)
    actual = np.fromfile(observed, dtype="<f4").reshape(ref.shape)
    diff = np.abs(ref - actual)
    finite = bool(np.isfinite(diff).all())
    peak = float(diff.max()) if finite else None
    return tape, dict(ticks=len(frames), resets=int(resets.sum()), max_abs_diff=peak,
                      rms_diff=float(np.sqrt(np.mean(diff.astype("f8") ** 2))) if finite else None,
                      passes=finite and peak < LIMIT, artifacts={p.suffix[1:]: artifact(p)
                                                                   for p in (tape, expected, observed)})


def run_task(task, cpu):
    cell = get_cell(task, 0)
    source = checkpoint(cell)
    finished = previous.read(cell.path / "result.json")
    checkpoint_hash = digest(source)
    if checkpoint_hash != finished["checkpoint_sha256"]:
        raise ValueError(f"种子 0 检查点与实测证据不一致：{task}")
    model = load(cell).eval().float()
    graph = recipe.graph_of(model)
    motor = model if task == MOTOR else None
    folder = CACHE / "native" / task
    folder.mkdir(parents=True, exist_ok=True)
    blob = folder / "model.ngv4"
    native = build(graph.n_max, graph.width, graph.inner)
    export(blob, graph, motor)
    graph.freeze_sparse_inference()

    def run(mode, tape, out):
        return command(native, mode, blob, cpu, tape, out)

    def policy(x, state, reset):
        logits, value, state = motor.step(x, state, reset)
        return torch.cat((logits, value[:, None]), dim=-1), state

    fn = policy if motor is not None else graph.step
    tapes = task_tapes(task, model)
    thermal_before = telemetry(cpu)
    input_files, rows = {}, {}
    for name, data in tapes.items():
        input_files[name], rows[name] = replay(folder, name, fn, *data, run)
    _, stress = replay(folder, "gaussian_stress", fn, *stress_tape(8 if motor is not None else graph.width), run)
    timing_input = next(iter(input_files.values()))
    allocation = json.loads(run("heap", timing_input, "-"))
    zero = (allocation["ticks_per_api"] == 200_000 and allocation["positive_new"] == allocation["positive_c"] == 1
            and allocation["step_new"] == allocation["step_c"] == 0)
    raw = folder / "timing-ns.u64"
    latency = json.loads(run("timing", timing_input, raw))
    if latency["cpu"] != cpu or latency["ticks"] != 10_000 or raw.stat().st_size != 80_000:
        raise ValueError("单核采样记录无效")
    return dict(seed=0, scope="policy" if motor is not None else "backbone", limit=LIMIT, replays=rows,
                stress_diagnostic=stress, allocation=allocation, zero_heap_allocation=zero,
                passes=zero and all(r["passes"] for r in rows.values()), latency=latency,
                timing_input=artifact(timing_input), timing_raw=artifact(raw),
                export=dict(format="NGV4FP32", **artifact(blob), bytes=blob.stat().st_size),
                environment=dict(cpu=cpu, cpu_detail=cpu_info(cpu), machine=platform.machine(), kernel=platform.release(),
                                 compiler=command("g++", "--version").splitlines()[0], flags=FLAGS,
                                 executable_sha256=digest(native), runtime_sha256=digest(EDGE / "rk3588_runtime.hpp"),
                                 torch=str(torch.__version__), before=thermal_before, after=telemetry(cpu)),
                checkpoint_sha256=checkpoint_hash, topology=graph.export_topology())


def telemetry(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
    return dict(cpu_frequency_khz=path.read_text().strip() if path.is_file() else None,
                thermal_millicelsius={p.parent.name: p.read_text().strip()
                                      for p in Path("/sys/class/thermal").glob("thermal_zone*/temp")})


@torch.inference_mode()
def vision_forward():
    old_folder = vision.CACHE / vision.V5 / "s0"
    old_file = old_folder / "checkpoint.pt"
    if not old_file.is_file():
        return {"status": "baseline_checkpoint_missing"}
    old_row = vision.read(old_folder / "result.json")
    if digest(old_file) != old_row["checkpoint_sha256"]:
        raise ValueError("视觉五代检查点与存档不一致")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    cell = get_cell(VISION, 0)
    old = vision.Classifier(vision.V5, old_row["width"], old_row["inner"]).eval()
    old.load_state_dict(torch.load(old_file, map_location="cpu", weights_only=True))
    models = {"v5": old.cuda(), "v55": load(cell).cuda()}
    data = vision.Data()
    x = data.test[:vision.BATCH].contiguous()
    before = gpu_sample()
    captures = {}
    for tag, model in models.items():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for _ in range(8):
                model(x)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = model(x)
        captures[tag] = graph, out
    order = ("v5", "v55", "v55", "v5")
    samples = {tag: [] for tag in models}
    for tag in order:
        graph, _ = captures[tag]
        events = [torch.cuda.Event(enable_timing=True) for _ in range(65)]
        for _ in range(8):
            graph.replay()
        for event in events[:-1]:
            event.record()
            graph.replay()
        events[-1].record()
        events[-1].synchronize()
        samples[tag].extend(a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True))
    shapes = {tag: model.backbone.graph.cost() for tag, model in models.items()}
    stats = {tag: dict(p50_ms=float(np.percentile(values, 50)), p95_ms=float(np.percentile(values, 95)),
                       p99_ms=float(np.percentile(values, 99)), samples_ms=values,
                       active_columns=shapes[tag]["active_blocks"], cyclic_columns=shapes[tag]["feedback_scc_blocks"])
             for tag, values in samples.items()}
    return dict(status="complete", batch=len(x), order=order, precision="bfloat16", seed=0,
                hardware=hardware(), before=before, after=gpu_sample(), dataset_sha256=data.sha256,
                checkpoint_sha256={"v5": digest(old_file), "v55": digest(checkpoint(cell))}, results=stats,
                median_speedup=stats["v5"]["p50_ms"] / stats["v55"]["p50_ms"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", metavar="任务")
    args = parser.parse_args()
    if invalid := set(args.tasks) - set(TASKS):
        parser.error(f"未知任务 {sorted(invalid)}")
    if platform.machine() != "aarch64" or "wsl2" not in platform.release().lower():
        raise RuntimeError("需要 ARM64 WSL2")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cpu = max(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    path = HERE / "arm64.json"
    result = previous.read(path) if path.exists() else dict(status="partial", cases={}, rk3588_board_acceptance="pending")
    selected = args.tasks or TASKS
    with trial_lock(ROOT / ".cache" / "ortho_bench" / "gpu"):
        identity = {p.name: digest(p) for p in (HERE / "run_native.py", HERE / "native.cpp", EDGE / "rk3588_runtime.hpp")}
        for task in selected:
            row = result["cases"].get(task)
            if (row is None or row.get("sources") != identity or row["environment"]["cpu"] != cpu
                    or row["checkpoint_sha256"] != digest(checkpoint(get_cell(task, 0)))):
                row = dict(run_task(task, cpu), sources=identity)
                result["cases"][task] = row
            result["status"] = "complete" if all(t in result["cases"] for t in TASKS) else "partial"
            previous.write(path, result)
            print(f"{task} 实测门禁 {row['passes']}，延迟 {row['latency']['p50_us']} 微秒", flush=True)
        if VISION in selected:
            result["vision_forward_comparison"] = vision_forward()
            previous.write(path, result)


if __name__ == "__main__":
    main()
