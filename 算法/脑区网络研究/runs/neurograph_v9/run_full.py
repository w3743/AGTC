"""在单张本地 N1X 上运行八维全预算评测。"""
import argparse
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
import platform
from unittest.mock import patch

import torch

from .model import APICAL_L1, APICAL_PRUNE_FLOOR, BRANCH_FLOOR, CACHE, CRITICAL_PERCENT, HERE, MotorCoreV9
from .model import NeuroGraphV9, ROOT, RUNS, SiliconCostV9
from runs.neurograph_v85 import run_full as v85, supervised
from runs.neurograph_v85.run_full import (
    A4, ETT, MOTOR, MQAR, PARITY, SEEDS, SETTINGS, SPEECH, VISION, checkpoint,
    geometry, gpu_identity, gpu_sample, hardware, load, previous, recipe, task_data, trial_lock,
)

FAMILY = "NeuroGraph v9"
TASKS = (MQAR, VISION, PARITY, A4, ETT, SPEECH, MOTOR)
FASTCORE = (MQAR, SPEECH)
V85_HERE = v85.HERE
# 此版只给公开任务移除验证早停。旧版已启动的键值联想配方原本就没有早停。
INITIAL_RUNNER_SHA256 = "5442260b4dec24555ca424529135c5db287f15857a288f5c41a894665a1bdeb2"


def get_cell(task, seed):
    return v85.Cell(task, FAMILY, seed, SETTINGS[task][2], "full", CACHE / task / f"s{seed}")


@contextmanager
def bindings(task):
    backbone = partial(NeuroGraphV9, fastcore=task in FASTCORE)
    with patch.multiple(v85, FAMILY=FAMILY, HERE=HERE, CACHE=CACHE, get_cell=get_cell,
                        NeuroGraphV85=backbone, MotorCoreV85=MotorCoreV9, SiliconCostV85=SiliconCostV9):
        yield


def require_n1x():
    if platform.machine() != "aarch64":
        raise RuntimeError("正式评测要求本地 WSL2 ARM64")
    return hardware()


def write_evidence(path, value):
    import json

    if len(json.dumps(value, ensure_ascii=True, indent=2).encode()) >= 2_000_000:
        raise ValueError(f"JSON 超过交付限制：{path}")
    previous.write(path, value)


def sources(task):
    files = [HERE / "model.py", HERE / "run_full.py", V85_HERE / "model.py", V85_HERE / "run_full.py",
             RUNS / "neurograph_v8" / "model.py", RUNS / "neurograph_v2" / "protocol_ng.py"]
    if task != MOTOR:
        files += [V85_HERE / "supervised.py", v85.vision.HERE / "run_vision_cifar.py"]
        files += [RUNS / "neurograph_v1" / "plasticity.py", RUNS / "neurograph_v2" / "plasticity.py"]
    if task in FASTCORE:
        files += [RUNS / "neurograph_fastcore" / name for name in ("graph_runner.py", "fused_core.py")]
    return {p.relative_to(ROOT).as_posix(): recipe.v3.digest(p) for p in files}


def public_full_budget(cell):
    import train

    archived_schedule = train.schedule

    def full_schedule(task, stage):
        return replace(archived_schedule(task, stage), patience=None)

    with patch.object(train, "schedule", full_schedule):
        return recipe.run_public(cell)


def execute(task, seed):
    cell = get_cell(task, seed)
    read, write, digest = previous.read, previous.write, recipe.v3.digest
    with trial_lock(cell.path):
        data = v85.vision_data() if task == VISION else None
        width, inner, count = geometry(task)
        common = dict(task=task, seed=seed, family=FAMILY, lr=cell.lr, width=width, inner=inner,
                      parameters=count, gpu_identity=gpu_identity(), hardware=require_n1x(),
                      data={"archive_sha256": data.sha256} if data else task_data(task), sources=sources(task))
        stamp, destination = (cell.path / name for name in ("protocol.json", "result.json"))
        resumed_from = None
        if stamp.exists():
            archived = read(stamp)
            runner = (HERE / "run_full.py").relative_to(ROOT).as_posix()
            compatible = common | {"sources": common["sources"] | {runner: INITIAL_RUNNER_SHA256}}
            if archived != common:
                if task != MQAR or archived != compatible:
                    raise ValueError(f"训练配方变化，无法继续使用 {cell.path}")
                resumed_from = INITIAL_RUNNER_SHA256
        if resumed_from is None:
            write(stamp, common)
        if destination.exists():
            return
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        before = gpu_sample()
        if task == MOTOR:
            row = recipe.run_lunar(cell)
            gain = load(cell).core.gain
            if gain.requires_grad or any(not gain[d, s].eq(1.).all() for s, d in ((2, 0), (0, 1), (1, 2))):
                raise ValueError("固定运动基底链增益发生变化")
            row["fixed_basal_gain"] = 1.
        else:
            with patch.object(supervised, "APICAL_L1", APICAL_L1), supervised.training(cell.lr, SiliconCostV9) as schedule:
                if task == VISION:
                    row = v85.run_vision(cell, data)
                else:
                    run = recipe.run_tracking if task in (A4, PARITY) else public_full_budget
                    row = run(cell)
                row["supervised_schedule"] = schedule.evidence() | dict(
                    critical_percent=CRITICAL_PERCENT, branch_floor=BRANCH_FLOOR, apical_prune_floor=APICAL_PRUNE_FLOOR,
                    fastcore="initial_cyclic_batch64" if task in FASTCORE else "off")
            lifecycle = read(cell.path / "plasticity.json")
            if any(100 * e["update"] < CRITICAL_PERCENT * lifecycle["total_steps"]
                   for e in lifecycle["events"] if e["kind"] in ("branch_fade", "edge_fade", "column_fade")):
                raise ValueError("发育关键期出现提前淡出")
            events = lifecycle["events"]
            row["plasticity_events"] = {kind: sum(event["kind"] == kind for event in events)
                                        for kind in sorted({event["kind"] for event in events})}
            if row["gradient_steps"] != row["supervised_schedule"]["planned_updates"]:
                raise ValueError("监督任务未达到计划优化器步数")
        if row["parameters"] != count:
            raise ValueError("实训参数量与预算统计不一致")
        if resumed_from is not None:
            row["resumed_from_runner_sha256"] = resumed_from
        write(destination, dict(row, **common, checkpoint_sha256=digest(checkpoint(cell)),
                                gpu_before=before, gpu_after=gpu_sample()))
        print(f"{task} 种子 {seed} 已落盘", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", metavar="任务")
    parser.add_argument("--geometry", action="store_true", help="核验完整模型参数预算")
    args = parser.parse_args()
    if invalid := set(args.tasks) - set(TASKS):
        parser.error(f"未知任务 {sorted(invalid)}")
    tasks = args.tasks or TASKS
    if args.geometry:
        for task in tasks:
            with bindings(task):
                print(f"{task} 柱宽／前馈宽／参数 {geometry(task)}", flush=True)
        return
    with trial_lock(ROOT / ".cache" / "ortho_bench" / "gpu"):
        require_n1x()
        for task in tasks:
            with bindings(task):
                print(f"{task} 全预算，柱宽／前馈宽／参数 {geometry(task)}", flush=True)
                for seed in (0,) if task == PARITY else SEEDS:
                    print(f"{task} 种子 {seed}", flush=True)
                    execute(task, seed)
                    v85.publish(task)
                    if task == MOTOR:
                        v85.guard(seed)
                        v85.publish(task)
                if task == MOTOR:
                    v85.run_tours()
                if task == VISION:
                    v85.vision_data.cache_clear()
                if task == PARITY and not previous.read(HERE / f"{PARITY}.json")["gate_passes"]:
                    print("奇偶门禁未通过，继续完成其他任务，计分交付须披露。", flush=True)


if __name__ == "__main__":
    main()
