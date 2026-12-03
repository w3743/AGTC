"""对真实的种子 0 检查点运行 ARM64 单核门禁和 v8 配对计时。"""
import argparse
from functools import lru_cache
from unittest.mock import patch

import numpy as np

from runs.neurograph_v8 import run_full as v8
from runs.neurograph_v8 import run_native as audit
from runs.neurograph_v8.model import export_native
from runs.neurograph_v8.verify_runtime import EDGE, HARNESS, pin
from runs.neurograph_v85.run_full import (
    CACHE, HERE, MOTOR, PARITY, ROOT, RUNS, SEEDS, TASKS, checkpoint, get_cell, load, previous, recipe,
)
from neurograph_v4.protocol_ng import hardware
from neurograph_v5.native import FLAGS, LIMIT, WRAPS, command, digest
from common import trial_lock


@lru_cache(maxsize=None)
def build(capacity, width, inner):
    folder = CACHE / "native" / "build"
    folder.mkdir(parents=True, exist_ok=True)
    executable = folder / f"audit-{capacity}-{width}-{inner}"
    command("env", "TMPDIR=/tmp", "g++", *FLAGS, f"-DNG_CAPACITY={capacity}", f"-DNG_WIDTH={width}",
            f"-DNG_INNER={inner}", HARNESS, WRAPS, "-o", executable)
    return executable


def baseline(task, cpu, tape):
    cell = v8.get_cell(task, 0)
    source = v8.checkpoint(cell)
    if not source.is_file():
        return dict(measured=False, reason="missing_local_v8_checkpoint")
    fingerprint = digest(source)
    if fingerprint != previous.read(v8.HERE / f"{task}.json")["records"][0]["checkpoint_sha256"]:
        raise ValueError(f"v8 种子 0 检查点与存档不一致：{task}")
    folder = CACHE / "native" / task
    original = v8.load(cell).eval().float()
    graph = recipe.graph_of(original)
    binary = build(graph.n_max, graph.width, graph.inner)
    blob = folder / "v8-paired.ngv4"
    raw = folder / "v8-paired-timing-ns.u64"
    export_native(blob, graph, original if task == MOTOR else None)
    latency = audit.measure_timing(binary, blob, cpu, tape, raw)
    return dict(measured=True, checkpoint_sha256=fingerprint, topology=graph.export_topology(),
                export=audit.artifact(blob), timing_raw=audit.artifact(raw),
                latency=latency, after=audit.telemetry(cpu))


def run_task(task, cpu):
    with patch.multiple(audit, CACHE=CACHE, build=build, get_cell=get_cell, load=load,
                        branch_skip_probe=lambda *_: None):
        result = audit.run_task(task, cpu)
    # 原存档的同任务模型使用本次相同的真实输入流、核心和可执行文件。
    tape = ROOT / result["timing_input"]["path"]
    result["v8_paired"] = baseline(task, cpu, tape)
    if result["pruning_timing"]["measured"]:
        comparison = result["pruning_timing"]
        graph = recipe.graph_of(load(get_cell(task, 0)))
        binary = build(graph.n_max, graph.width, graph.inner)
        with_execution = ROOT / comparison["baseline_export"]["path"]
        output = with_execution.with_suffix(".cpp-f32")
        command(binary, "replay", with_execution, cpu, tape, output)
        reference = next(iter(result["replays"].values()))["artifacts"]["cpp-f32"]
        if digest(output) != reference["sha256"]:
            delta = np.fromfile(output, dtype="<f4") - np.fromfile(ROOT / reference["path"], dtype="<f4")
            error = float(abs(delta).max()) if np.isfinite(delta).all() else None
        else:
            error = 0.
        comparison.update(output_max_abs_diff=error, output_comparison_passes=error is not None and error < LIMIT)
        comparison["comparison_output"] = audit.artifact(output)
    return result


def publish_pruning():
    cases = {}
    for task in TASKS:
        if task == MOTOR:
            continue
        cases[task] = {}
        for seed in (0,) if task == PARITY else SEEDS:
            folder = get_cell(task, seed).path
            path = folder / "plasticity.json"
            if not (folder / "result.json").exists():
                continue
            record = previous.read(folder / "result.json")
            events = previous.read(path)["events"]
            branches = [e for e in events if e["kind"] == "branch_death"]
            capacity = record["selected_topology"]["capacity"]
            feedback = [e for e in events if e["kind"] == "edge_apoptosis" and e["dst"] < e["src"] < capacity]
            if len(branches) != record["plasticity_events"].get("branch_death", 0):
                raise ValueError(f"支路退役证据与训练记录不一致：{task} 种子 {seed}")
            cases[task][str(seed)] = dict(branch_deaths=branches, delayed_edge_deaths=feedback,
                                          lifecycle=audit.artifact(path), checkpoint_sha256=record["checkpoint_sha256"])
    complete = all(len(rows) == (1 if task == PARITY else len(SEEDS)) for task, rows in cases.items())
    previous.write(HERE / "pruning.json", dict(status="complete" if complete else "partial", cases=cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", metavar="任务")
    args = parser.parse_args()
    tasks = audit.TASKS
    if invalid := set(args.tasks) - set(tasks):
        parser.error(f"未知任务 {sorted(invalid)}")
    cpu = pin()
    path = HERE / "arm64.json"
    sources = (HERE / "run_native.py", HERE / "model.py", v8.HERE / "run_native.py", v8.HERE / "model.py",
               HARNESS, RUNS / "neurograph_v55" / "run_native.py", EDGE / "rk3588_runtime.hpp",
               EDGE / "rk3588_bench.cpp")
    identity = {p.relative_to(RUNS).as_posix(): digest(p) for p in sources}
    with trial_lock(ROOT / ".cache" / "ortho_bench" / "gpu"):
        hardware()
        publish_pruning()
        result = (previous.read(path) if path.exists()
                  else dict(status="partial", cases={}, rk3588_board_acceptance="pending"))
        for task in args.tasks or tasks:
            row = result["cases"].get(task)
            old = v8.checkpoint(v8.get_cell(task, 0))
            old_hash = digest(old) if old.is_file() else None
            if (row is None or row.get("sources") != identity or row["environment"]["cpu"] != cpu
                    or row["checkpoint_sha256"] != digest(checkpoint(get_cell(task, 0)))
                    or row["v8_paired"].get("checkpoint_sha256") != old_hash):
                row = dict(run_task(task, cpu), sources=identity)
                result["cases"][task] = row
            result["status"] = "complete" if set(result["cases"]) == set(tasks) else "partial"
            previous.write(path, result)
            print(f"{task} 实测门禁 {row['passes']}，中位延迟 {row['latency']['p50_us']} 微秒", flush=True)


if __name__ == "__main__":
    main()
