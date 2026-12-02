"""用各任务种子 0 的测试流审计 ARM64 单拍执行。"""
import argparse
from functools import lru_cache
import json
import os
import platform
import struct

import torch

from runs.neurograph_v6.run_full import (
    A4, ETT, MOTOR, MQAR, SPEECH, VISION, CACHE, HERE, ROOT, RUNS,
    checkpoint, get_cell, load, previous, recipe,
)
from runs.neurograph_v55 import run_native as replay_harness
from runs.neurograph_v55.run_native import artifact, cpu_info, replay, task_tapes, telemetry
from neurograph_v5.native import FLAGS, LIMIT, WRAPS, command, digest, stress_tape
from neurograph_v4.protocol_ng import hardware
from common import trial_lock

TASKS = (A4, ETT, MOTOR, VISION, MQAR, SPEECH)
EDGE = RUNS / "neurograph_rk3588_edge"
HARNESS = RUNS / "neurograph_v55" / "native.cpp"


@lru_cache(maxsize=None)
def build(capacity, width, inner):
    folder = CACHE / "native" / "build"
    folder.mkdir(parents=True, exist_ok=True)
    executable = folder / f"audit-{capacity}-{width}-{inner}"
    command("g++", *FLAGS, f"-DNG_CAPACITY={capacity}", f"-DNG_WIDTH={width}", f"-DNG_INNER={inner}",
            HARNESS, WRAPS, "-o", executable)
    return executable


def export(target, graph, motor):
    replay_harness.export(target, graph, motor)
    if motor is None:
        return {}
    original = target.read_bytes()
    magic, length = struct.unpack_from("<8sI", original)
    manifest = json.loads(original[12:12 + length])
    payload_start = (12 + length + 63) & ~63
    array = manifest["arrays"]["apical_scale"]
    raw = struct.unpack_from("<2f", original, payload_start + array["offset"])
    topo = graph.export_topology()["edges"]
    if (magic != b"NGV4FP32" or array["shape"] != [2] or array["dtype"] != "<f4"
            or raw[0] != .25 or not manifest["motor_encoder_skip"]
            or not any(e["src"] == 1 and e["dst"] == 0 and e["delay"] == 1 for e in topo)):
        raise ValueError("运动核心 NGV4FP32 缺少原始系数 0.25、跨拍反馈或编码残差")
    return dict(apical_scale=list(raw), delayed_edge={"src": 1, "dst": 0, "delay": 1},
                scale_activation="tanh", motor_encoder_skip=True)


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
    export_details = export(blob, graph, motor)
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
                export=dict(format="NGV4FP32", **artifact(blob), bytes=blob.stat().st_size, **export_details),
                environment=dict(cpu=cpu, cpu_detail=cpu_info(cpu), machine=platform.machine(), kernel=platform.release(),
                                 compiler=command("g++", "--version").splitlines()[0], flags=FLAGS,
                                 executable_sha256=digest(native), runtime_sha256=digest(EDGE / "rk3588_runtime.hpp"),
                                 torch=str(torch.__version__), before=thermal_before, after=telemetry(cpu)),
                checkpoint_sha256=checkpoint_hash, topology=graph.export_topology())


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
    selected = args.tasks or TASKS
    with trial_lock(ROOT / ".cache" / "ortho_bench" / "gpu"):
        hardware()
        result = (previous.read(path) if path.exists()
                  else dict(status="partial", cases={}, rk3588_board_acceptance="pending"))
        paths = (HERE / "run_native.py", HARNESS, HARNESS.with_name("run_native.py"),
                 EDGE / "rk3588_runtime.hpp", EDGE / "rk3588_bench.cpp")
        identity = {p.relative_to(RUNS).as_posix(): digest(p) for p in paths}
        for task in selected:
            row = result["cases"].get(task)
            if (row is None or row.get("sources") != identity or row["environment"]["cpu"] != cpu
                    or row["checkpoint_sha256"] != digest(checkpoint(get_cell(task, 0)))):
                row = dict(run_task(task, cpu), sources=identity)
                result["cases"][task] = row
            result["status"] = "complete" if all(t in result["cases"] for t in TASKS) else "partial"
            previous.write(path, result)
            print(f"{task} 实测门禁 {row['passes']}，延迟 {row['latency']['p50_us']} 微秒", flush=True)


if __name__ == "__main__":
    main()
