"""用各任务种子 0 的测试流审计 ARM64 单拍执行。"""
import argparse
import json
import platform
import struct

import torch

from runs.neurograph_v7.run_full import (
    A4, ETT, MOTOR, MQAR, SPEECH, VISION, CACHE, HERE, ROOT, RUNS,
    checkpoint, get_cell, load, previous, recipe,
)
from runs.neurograph_v55.run_native import artifact, cpu_info, export, replay, task_tapes, telemetry
from runs.neurograph_v7.verify_runtime import EDGE, HARNESS, build, pin, policy_step
from neurograph_v5.native import FLAGS, LIMIT, command, digest, stress_tape
from neurograph_v4.protocol_ng import hardware
from common import trial_lock

TASKS = (A4, ETT, MOTOR, VISION, MQAR, SPEECH)


def export_details(path, graph, motor):
    blob = path.read_bytes()
    magic, length = struct.unpack_from("<8sI", blob)
    manifest = json.loads(blob[12:12 + length])
    if magic != b"NGV4FP32" or manifest.get("basal_prenorm_highway") is not True:
        raise ValueError("NGV4FP32 清单缺少基底残差高速路")
    details = dict(basal_prenorm_highway=True)
    if motor is not None:
        topology = graph.export_topology()
        if (not manifest.get("motor_encoder_skip") or manifest["allows_feedback"]
                or topology["kinds"] != ["GRUColumn", "DeltaColumn"]
                or {(e["src"], e["dst"], e["compartment"]) for e in topology["edges"]}
                != {(2, 0, "basal"), (0, 1, "basal"), (1, 2, "basal")}):
            raise ValueError("运动策略导出拓扑与基底链不一致")
        details["motor_encoder_skip"] = True
    return details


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
    details = export_details(blob, graph, motor)
    graph.freeze_sparse_inference()

    def run(mode, tape, out):
        return command(native, mode, blob, cpu, tape, out)

    fn = policy_step(motor) if motor is not None else graph.step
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
                export=dict(format="NGV4FP32", **artifact(blob), bytes=blob.stat().st_size, **details),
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
    cpu = pin()
    path = HERE / "arm64.json"
    selected = args.tasks or TASKS
    with trial_lock(ROOT / ".cache" / "ortho_bench" / "gpu"):
        hardware()
        result = (previous.read(path) if path.exists()
                  else dict(status="partial", cases={}, rk3588_board_acceptance="pending"))
        paths = (HERE / "run_native.py", HERE / "verify_runtime.py", HERE / "model.py",
                 HARNESS, HARNESS.with_name("run_native.py"),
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
