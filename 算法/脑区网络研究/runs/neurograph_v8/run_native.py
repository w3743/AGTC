"""用各任务种子 0 的测试流审计 ARM64 单拍执行。"""
import argparse
import json
import platform
import struct
from contextlib import ExitStack
from unittest.mock import patch

import torch

from runs.neurograph_v8.run_full import (
    A4, ETT, MOTOR, MQAR, SPEECH, VISION, CACHE, HERE, ROOT, RUNS,
    checkpoint, get_cell, load, previous, recipe,
)
from runs.neurograph_v8.model import BRANCHES, export_native
from runs.neurograph_v55.run_native import artifact, cpu_info, replay, task_tapes, telemetry
from runs.neurograph_v8.verify_runtime import EDGE, HARNESS, build, pin, policy_step
from neurograph_v5.native import FLAGS, LIMIT, command, digest, stress_tape
from neurograph_v4.protocol_ng import hardware
from common import trial_lock

TASKS = (A4, ETT, MOTOR, VISION, MQAR, SPEECH)


def export_details(path, graph, motor):
    blob = path.read_bytes()
    magic, length = struct.unpack_from("<8sI", blob)
    manifest = json.loads(blob[12:12 + length])
    if (magic != b"NGV4FP32" or manifest.get("basal_prenorm_highway") is not True
            or manifest.get("canonical_column") is not True or manifest.get("final_out_norm") != (motor is None)):
        raise ValueError("规范柱导出清单与骨干不一致")
    details = dict(basal_prenorm_highway=True, canonical_column=True, final_out_norm=motor is None)
    if motor is not None:
        topology = graph.export_topology()
        if (manifest.get("motor_encoder_skip") is not False or manifest["allows_feedback"]
                or topology["kinds"] != ["CanonicalColumn"] * 2
                or {(e["src"], e["dst"], e["compartment"]) for e in topology["edges"]}
                != {(2, 0, "basal"), (0, 1, "basal"), (1, 2, "basal")}):
            raise ValueError("运动策略导出拓扑与基底链不一致")
        details["motor_encoder_skip"] = False
    return details


def measure_timing(native, blob, cpu, tape, raw):
    row = json.loads(command(native, "timing", blob, cpu, tape, raw))
    if row["cpu"] != cpu or row["ticks"] != 10_000 or raw.stat().st_size != 80_000:
        raise ValueError("单核采样记录无效")
    return row


def pruning_timing(native, graph, motor, cpu, tape, folder):
    skipped = [(d, name) for d in graph.export_topology()["scheduled"] for name in BRANCHES
               if not getattr(graph.columns[d], f"{name}_active")]
    if not skipped:
        return dict(skipped_branches=[], measured=False)
    dense_blob = folder / "zero-gates-with-execution.ngv4"
    raw = folder / "zero-gates-with-execution-ns.u64"
    with ExitStack() as contexts:
        for d, name in skipped:
            contexts.enter_context(patch.object(graph.columns[d], f"{name}_active", True))
        export_native(dense_blob, graph, motor)
    latency = measure_timing(native, dense_blob, cpu, tape, raw)
    return dict(skipped_branches=skipped, measured=True, baseline_latency=latency,
                baseline_export=artifact(dense_blob), baseline_timing_raw=artifact(raw))


def branch_skip_probe(native, graph, cpu, tape, folder):
    """用真实图块隔离同一规范柱的两个零门支路停算。"""
    folder.mkdir(parents=True, exist_ok=True)
    disabled = folder / "zero-gates-without-execution.ngv4"
    raw = folder / "zero-gates-without-execution-ns.u64"
    with ExitStack() as contexts:
        column = graph.columns[1]
        for name in BRANCHES:
            gate = f"{name}_gate"
            contexts.enter_context(patch.object(column, gate, torch.zeros_like(getattr(column, gate))))
            contexts.enter_context(patch.object(column, f"{name}_active", False))
        export_native(disabled, graph)
        baseline = pruning_timing(native, graph, None, cpu, tape, folder)
    latency = measure_timing(native, disabled, cpu, tape, raw)
    dense = folder / "zero-gates-with-execution.ngv4"
    outputs = [folder / f"{path.stem}.cpp-f32" for path in (dense, disabled)]
    for blob, out in zip((dense, disabled), outputs, strict=True):
        command(native, "replay", blob, cpu, tape, out)
    if digest(outputs[0]) != digest(outputs[1]):
        raise ValueError("两个零门支路的停算对照出现逐位输出差异")
    return dict(**baseline, skipped_latency=latency, skipped_export=artifact(disabled),
                skipped_timing_raw=artifact(raw), exact_outputs=[artifact(out) for out in outputs])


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
    export_native(blob, graph, motor)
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
    comparison = pruning_timing(native, graph, motor, cpu, timing_input, folder)
    latency = measure_timing(native, blob, cpu, timing_input, raw)
    probe = (branch_skip_probe(native, graph, cpu, timing_input, folder / "branch_skip")
             if task == VISION and not comparison["measured"] else None)
    return dict(seed=0, scope="policy" if motor is not None else "backbone", limit=LIMIT, replays=rows,
                stress_diagnostic=stress, allocation=allocation, zero_heap_allocation=zero,
                passes=zero and all(r["passes"] for r in rows.values()), latency=latency, pruning_timing=comparison,
                branch_skip_probe=probe,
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
