"""Run the archived full-budget recipes with a single v5 model factory."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
import sys
from unittest.mock import patch

import torch

from model import Backbone, CACHE, HERE, MotorCore, ROOT, RUNS, SEEDS, SiliconController
from neurograph_v2 import protocol_ng as recipe
from neurograph_v4.protocol_ng import hardware, gpu_identity, gpu_sample, task_data
from common import trial_lock

FAMILY = "NeuroGraph v5"
A4, ETT, MOTOR = "A4", recipe.v3.FORECAST, recipe.v3.LUNAR
TASKS = (A4, ETT, MOTOR)
SETTINGS = {A4: (48, 96, .003), ETT: (56, 80, .0001), MOTOR: (48, 120, .0003)}
REPORT = HERE / "v5_stage1_summary.json"
REGIMES = ("nominal", "sensor_faults", "heavy_wind", "composite")


@dataclass(frozen=True)
class Cell(recipe.Cell):
    def make(self, width=None):
        selected, inner, _ = SETTINGS[self.task]
        if self.task == MOTOR:
            return MotorCore()
        width = selected if width is None else width
        config = recipe.v3.TASKS[self.task]
        model = recipe.v3.public.make_model(config, "AxiomNet", width)
        model.backbone = recipe.SuiteBackbone(Backbone(width, inner, feedback=self.task != ETT))
        return model


def get_cell(task, seed):
    return Cell(task, FAMILY, seed, SETTINGS[task][2], "full", CACHE / task / f"s{seed}")


def controller_modules():
    sys.path.insert(0, str(RUNS / "neurograph_control_online"))
    import run_control_tour as tour
    return tour


def read(path):
    return recipe.v3.read(path)


def write(path, result):
    recipe.write_json(path, result)
    if path.stat().st_size >= 2_000_000:
        raise ValueError(f"Oversize evidence: {path}")


def checkpoint(cell):
    return cell.path / ("checkpoint.pt" if cell.task == MOTOR else "best.pt")


def load(cell):
    with torch.random.fork_rng(devices=[]):
        model = cell.make().eval()
    saved = torch.load(checkpoint(cell), map_location="cpu", weights_only=True)
    model.load_state_dict(saved["weights"] if cell.task == MOTOR else saved)
    return model


def execute(task, seed):
    cell = get_cell(task, seed)
    with trial_lock(cell.path):
        destination = cell.path / "result.json"
        common = dict(task=task, seed=seed, family=FAMILY, lr=cell.lr, inner=SETTINGS[task][1],
                      gpu_identity=gpu_identity(), hardware=hardware(), data=task_data(task),
                      sources={filename: recipe.v3.digest(HERE / filename)
                               for filename in ("model.py", "run_stage1.py")})
        stamp = cell.path / "protocol.json"
        if stamp.exists() and read(stamp) != common:
            raise ValueError(f"Protocol changed at {cell.path}")
        write(stamp, common)
        if destination.exists():
            return
        torch.backends.cudnn.allow_tf32 = True
        run = {A4: recipe.run_tracking, ETT: recipe.run_public, MOTOR: recipe.run_lunar}[task]
        before = gpu_sample()
        with patch.object(recipe, "SelfOrganizationController", SiliconController):
            row = run(cell)
        digest = recipe.v3.digest(checkpoint(cell))
        write(destination, dict(row, **common, checkpoint_sha256=digest, gpu_before=before, gpu_after=gpu_sample()))


def evaluate_extra(task, seed):
    cell = get_cell(task, seed)
    destination = cell.path / "verification.json"
    if destination.exists():
        return
    model = load(cell)
    if task == A4:
        from native import verify, stress_tape
        tapes = {"stress": stress_tape(48)}
        with torch.inference_mode():
            for length in recipe.v3.tracking.LENGTHS[A4]:
                torch.random.manual_seed(47_000_013 + length)
                # Use the archived CUDA generator for the exact published holdout.
                rng = torch.Generator(device="cuda").manual_seed(47_000_013 + length)
                words = torch.randint(12, (16, length), generator=rng, device="cuda").cpu()
                values = model.input(words).reshape(-1, 48)
                cut = torch.arange(len(values)) % length == 0
                tapes[f"tokens_L{length}"] = values, cut
        row = verify(cell.path / "native", recipe.graph_of(model), tapes)
    elif task == ETT:
        graph = recipe.graph_of(model)
        depth, cycles = graph.graph_geometry()
        topology = graph.export_topology()
        delayed = sum(edge["delay"] for edge in topology["edges"])
        row = dict(critical_path=depth, cyclic_scc_count=len(cycles), delayed_edges=delayed,
                   passes=not cycles and delayed == 0)
    else:
        tour = controller_modules()
        args = argparse.Namespace(task="lunar", seed=seed, episodes=32)
        row = dict(guard_calibration=tour.calibration_info(),
                   guarded={regime: tour.guarded(model, args, regime) for regime in REGIMES},
                   alpha=float(model.alpha.detach()))
    write(destination, dict(row, checkpoint_sha256=recipe.v3.digest(checkpoint(cell))))


def statistics(values):
    return dict(mean=mean(values), sample_sd=stdev(values), by_seed=list(values))


def publish():
    results = {}
    for task in TASKS:
        records = []
        for seed in SEEDS:
            cell = get_cell(task, seed)
            path, native = cell.path / "result.json", cell.path / "verification.json"
            if path.exists():
                row = read(path)
                if native.exists():
                    row["verification"] = read(native)
                records.append(row)
        results[task] = {"records": records}
        if len(records) != 3:
            continue
        metric = {A4: "accuracy", ETT: "mse", MOTOR: "return"}[task]
        results[task]["metrics"] = {name: statistics([r["test"][name][metric] for r in records])
                                    for name in records[0]["test"]}
        if task == MOTOR and all("verification" in r for r in records):
            results[task]["guarded"] = {name: statistics([r["verification"]["guarded"][name]["mean"]
                                                         for r in records]) for name in REGIMES}
    nominal = results[MOTOR].get("metrics", {}).get("nominal")
    tours = {"status": "awaiting_nominal"}
    if nominal is not None:
        tours = {"status": "eligible" if nominal["mean"] >= 165 else "below_threshold", "threshold": 165}
        for suite in ("standard", "composition"):
            paths = [CACHE / "tour" / suite / f"s{seed}" / "tour.json" for seed in SEEDS]
            if all(path.exists() for path in paths):
                rows = [read(path) for path in paths]
                tours[suite] = dict(returned={
                    mode: [statistics([r["returned"][mode][i]["mean"] for r in rows]) for i in range(4)]
                    for mode in rows[0]["returned"]
                }, training_phases=rows[0]["training_phases"], parameters=[r["final_policy_parameters"] for r in rows],
                    frozen_base_verified=all(r["exact_base_r0_return_replay"] and r["all_freeze_checks_passed"]
                                             for r in rows))
        if all(suite in tours for suite in ("standard", "composition")):
            tours["status"] = "complete"
    complete = all(len(group["records"]) == 3 and all("verification" in r for r in group["records"])
                   for group in results.values()) and tours["status"] in ("complete", "below_threshold")
    write(REPORT, dict(status="complete" if complete else "partial", seeds=SEEDS,
                       rk3588_board_acceptance="pending", tasks=results, tours=tours))
    return tours["status"]


def run_tours():
    tour = controller_modules()
    with patch.multiple(tour, CACHE=CACHE, load_core=lambda arm, seed: load(get_cell(MOTOR, seed)),
                        trial=lambda arm, seed: get_cell(MOTOR, seed).path):
        for suite in tour.SUITES:
            for seed in SEEDS:
                tour.run_tour(FAMILY, seed, suite)
            publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", choices=(*TASKS, "汇总"), default=None)
    args = parser.parse_args()
    if args.tasks == ["汇总"]:
        publish()
        return
    with trial_lock(ROOT / ".cache" / "ortho_bench" / "gpu"):
        hardware()
        for task in args.tasks or TASKS:
            for seed in SEEDS:
                print(f"{task} 种子 {seed} 开始", flush=True)
                execute(task, seed)
                publish()
                evaluate_extra(task, seed)
                publish()
        if publish() == "eligible":
            run_tours()


if __name__ == "__main__":
    main()
