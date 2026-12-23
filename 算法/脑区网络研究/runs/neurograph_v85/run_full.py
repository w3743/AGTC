"""在 ARM64 WSL2 的单张 N1X 上运行全预算基准。"""
import argparse
from dataclasses import dataclass
from functools import lru_cache
from statistics import mean, stdev
from unittest.mock import patch

import torch

from runs.neurograph_v85.model import (
    CACHE, HERE, ROOT, RUNS, SEEDS, MOTOR_WIDTH, MOTOR_INNER, MotorCoreV85, NeuroGraphV85, SiliconCostV85,
)
from neurograph_v2 import protocol_ng as recipe
from neurograph_v4.protocol_ng import gpu_identity, gpu_sample, hardware, task_data
from ortho_bench import run_vision_cifar as vision
from neurograph_v5 import run_stage1 as previous
from common import trial_lock

FAMILY = "NeuroGraph v8.5"
A4, PARITY, ETT, MOTOR = "A4", "Parity", recipe.v3.FORECAST, recipe.v3.LUNAR
VISION, MQAR, SPEECH = "Patch-CIFAR-10", "MQAR-256", "SpeechCommands-v2"
TASKS = (MOTOR, A4, PARITY, ETT, VISION, MQAR, SPEECH)
SETTINGS = {A4: (48, 96, .003), PARITY: (48, 96, .003), ETT: (56, 88, .0001),
            MOTOR: (MOTOR_WIDTH, MOTOR_INNER, .0003), VISION: (64, 152, vision.LR), MQAR: (64, 128, .001),
            SPEECH: (80, 176, .001)}
BUDGETS = {A4: 168_000, ETT: 205_000, MOTOR: 62_500,
           VISION: 300_000, MQAR: 300_000, SPEECH: 460_000}
REGIMES = previous.REGIMES


def make_supervised(task, width, inner):
    if task == VISION:
        with patch.multiple(vision, V5=FAMILY, Backbone=NeuroGraphV85):
            return vision.Classifier(FAMILY, width, inner)
    model = recipe.v3.public.make_model(recipe.v3.TASKS[task], "AxiomNet", width)
    model.backbone = recipe.SuiteBackbone(NeuroGraphV85(width, inner))
    return model


@lru_cache
def geometry(task):
    width, inner, _ = SETTINGS[task]
    with torch.device("meta"):
        model = MotorCoreV85() if task == MOTOR else make_supervised(task, width, inner)
        total = sum(p.numel() for p in model.parameters())
    if task in BUDGETS and abs(total / BUDGETS[task] - 1) > .05:
        raise ValueError(f"{task} 实际参数量 {total:,} 超出标称 {BUDGETS[task]:,} 的 ±5%")
    return width, inner, total


@dataclass(frozen=True)
class Cell(recipe.Cell):
    @property
    def adaptive(self):
        return self.task != MOTOR

    def make(self, width=None):
        selected, inner, _ = geometry(self.task)
        if self.task == MOTOR:
            return MotorCoreV85()
        return make_supervised(self.task, selected if width is None else width, inner)


def get_cell(task, seed):
    return Cell(task, FAMILY, seed, SETTINGS[task][2], "full", CACHE / task / f"s{seed}")


def checkpoint(cell):
    return cell.path / ("checkpoint.pt" if cell.task in (MOTOR, VISION) else "best.pt")


def load(cell):
    with torch.random.fork_rng(devices=[]):
        model = cell.make().eval()
    saved = torch.load(checkpoint(cell), map_location="cpu", weights_only=True)
    model.load_state_dict(saved["weights"] if cell.task == MOTOR else saved)
    return model


@lru_cache(maxsize=1)
def vision_data():
    return vision.Data()


def run_vision(cell, data):
    with patch.multiple(vision, V5=FAMILY, Backbone=NeuroGraphV85,
                        geometry=lambda _: geometry(VISION), SiliconController=SiliconCostV85):
        row = vision.train_one(FAMILY, cell.seed, data, cell.path, {})
    model = load(cell)
    graph = recipe.graph_of(model)
    return dict(row, test={"clean": {"accuracy": row["top1"]}},
                selected_topology=row["topology"], selected_backbone_cost=row["backbone_cost"],
                initial_topology=NeuroGraphV85(row["width"], row["inner"]).export_topology(),
                terminal_topology=graph.export_topology())


def execute(task, seed):
    cell = get_cell(task, seed)
    read, write, digest = previous.read, previous.write, recipe.v3.digest
    with trial_lock(cell.path):
        destination = cell.path / "result.json"
        data = vision_data() if task == VISION else None
        width, inner, count = geometry(task)
        sources = [HERE / "model.py", HERE / "run_full.py", HERE.with_name("neurograph_v8") / "model.py",
                   RUNS / "neurograph_v2" / "protocol_ng.py"]
        if task != MOTOR:
            sources.extend((HERE / "supervised.py", vision.HERE / "run_vision_cifar.py"))
        common = dict(task=task, seed=seed, family=FAMILY, lr=cell.lr, width=width, inner=inner,
                      parameters=count, gpu_identity=gpu_identity(), hardware=hardware(),
                      data={"archive_sha256": data.sha256} if data else task_data(task),
                      sources={p.relative_to(ROOT).as_posix(): digest(p) for p in sources})
        stamp = cell.path / "protocol.json"
        if stamp.exists() and read(stamp) != common:
            raise ValueError(f"训练配方变化，无法继续使用 {cell.path}")
        write(stamp, common)
        if destination.exists():
            return
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        before = gpu_sample()
        run = {A4: recipe.run_tracking, PARITY: recipe.run_tracking, MOTOR: recipe.run_lunar}.get(task, recipe.run_public)
        if task == MOTOR:
            row = run(cell)
            fixed = load(cell).core
            gains = fixed.gain.detach()
            if fixed.gain.requires_grad or any(not gains[d, s].eq(1.).all() for s, d in ((2, 0), (0, 1), (1, 2))):
                raise ValueError("运动策略的固定基底增益发生变化")
            row["fixed_basal_gain"] = 1.
        else:
            from runs.neurograph_v85.supervised import training

            with training(cell.lr, SiliconCostV85) as schedule:
                row = run_vision(cell, data) if task == VISION else run(cell)
            row["supervised_schedule"] = schedule.evidence()
        if row["parameters"] != count:
            raise ValueError("实训参数量与预算统计不一致")
        lifecycle = cell.path / "plasticity.json"
        if lifecycle.exists():
            events = read(lifecycle)["events"]
            row["plasticity_events"] = {kind: sum(event["kind"] == kind for event in events)
                                        for kind in sorted({event["kind"] for event in events})}
        write(destination, dict(row, **common, checkpoint_sha256=digest(checkpoint(cell)),
                                gpu_before=before, gpu_after=gpu_sample()))
        print(f"{task} 种子 {seed} 已落盘", flush=True)


def statistics(values):
    return dict(mean=mean(values), sample_sd=stdev(values) if len(values) > 1 else None, by_seed=values)


def guard(seed):
    cell = get_cell(MOTOR, seed)
    destination = cell.path / "guard.json"
    if not destination.exists():
        tour = previous.controller_modules()
        args = argparse.Namespace(task="lunar", seed=seed, episodes=32)
        model = load(cell)
        previous.write(destination, dict(calibration=tour.calibration_info(),
                                        regimes={r: tour.guarded(model, args, r) for r in REGIMES}))


def publish(task):
    rows = []
    metric = {ETT: "mse", MOTOR: "return"}.get(task, "accuracy")
    expected = (0,) if task == PARITY else SEEDS
    for seed in expected:
        folder = get_cell(task, seed).path
        if (folder / "result.json").exists():
            row = previous.read(folder / "result.json")
            if (folder / "guard.json").exists():
                row["guard"] = previous.read(folder / "guard.json")
            rows.append(row)
    complete = len(rows) == len(expected) and (task != MOTOR or all("guard" in row for row in rows))
    result = dict(task=task, status="complete" if complete else "partial", seeds=expected, records=rows)
    if complete:
        result["metrics"] = {key: statistics([r["test"][key][metric] for r in rows]) for key in rows[0]["test"]}
        if task == PARITY:
            result["gate_passes"] = all(v["mean"] == 1 for v in result["metrics"].values())
        if task == MOTOR:
            result["guarded"] = {key: statistics([r["guard"]["regimes"][key]["mean"] for r in rows]) for key in REGIMES}
    previous.write(HERE / f"{task}.json", result)
    return result


def run_tours():
    result = dict(status="partial")
    path = HERE / "tour.json"
    tour = previous.controller_modules()
    with patch.multiple(tour, CACHE=CACHE, load_core=lambda arm, seed: load(get_cell(MOTOR, seed)),
                        trial=lambda arm, seed: get_cell(MOTOR, seed).path):
        for suite in tour.SUITES:
            rows = []
            for seed in SEEDS:
                tour.run_tour(FAMILY, seed, suite)
                rows.append(previous.read(CACHE / "tour" / suite / f"s{seed}" / "tour.json"))
                result[suite] = dict(records=rows)
                previous.write(path, result)
    result["status"] = "complete"
    previous.write(path, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", metavar="任务", default=None)
    parser.add_argument("--geometry", action="store_true", help="仅核验完整模型参数预算")
    args = parser.parse_args()
    if args.geometry:
        for task in TASKS:
            print(f"{task} 柱宽／前馈宽／实际参数量 {geometry(task)}", flush=True)
        return
    if invalid := set(args.tasks) - {*TASKS, "tour"}:
        parser.error(f"未知任务 {sorted(invalid)}")
    with trial_lock(ROOT / ".cache" / "ortho_bench" / "gpu"):
        hardware()
        for task in args.tasks or TASKS:
            if task == "tour":
                run_tours()
                continue
            print(f"{task} 全预算，柱宽／前馈宽／参数 {geometry(task)}", flush=True)
            for seed in (0,) if task == PARITY else SEEDS:
                print(f"{task} 种子 {seed}", flush=True)
                execute(task, seed)
                publish(task)
                if task == MOTOR:
                    guard(seed)
                    publish(task)
            if task == MOTOR:
                run_tours()
            if task == VISION:
                vision_data.cache_clear()


if __name__ == "__main__":
    main()
