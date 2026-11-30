#!/usr/bin/env python3
"""Foreground, resumable N1X driver for the v3 ablation and confirmation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
from functools import lru_cache
from statistics import mean
import subprocess
import sys
import traceback

import torch

from protocol_v3 import (
    BONUS, CACHE, FINAL_TASKS, FORECAST, GUARDRAILS, HERE, LUNAR, PILOT_TASKS,
    PPO, PUBLIC, TRACKING, VISION, configuration, digest, read, require_n1x,
    run_lunar, run_public, run_tracking, verify_data,
)
from models_v3 import CANDIDATES, CLEAN
from common import cache_write, trial_lock
from train import VISION_LR
from run_v2 import Tee

SEEDS = (0, 1, 2)
FIXED_LR = dict(zip(GUARDRAILS, (.001, .001, .003)))
SWEEPS = {"Parity": (.001, .003), "A4": (.001, .003), FORECAST: (.0001, .0005, .001)}
SOURCE_FILES = ("models_v3.py", "delta_v3_cuda.py", "protocol_v3.py")
# Floors use the requested round-number targets. Earlier seed-0 reference values
# retain their role in the task scores and are also reported as deltas.
STRENGTH_FLOORS = {
    "MQAR-256": {"L256": .999, "L512": .999},
    "SpeechCommands-v2": {"clean": .95, "noise_5db": .57},
    "WikiText-2": {"L1024": 1.76},
}


@lru_cache
def sources():
    return {name: digest(HERE / name) for name in SOURCE_FILES}


@dataclass(frozen=True)
class Cell:
    task: str
    family: str
    seed: int
    lr: float
    stage: str = "full"

    @property
    def path(self):
        return CACHE / "cells" / self.task / self.family / self.stage / f"s{self.seed}-{self.lr:g}"

    def record(self):
        path = self.path / "result.json"
        if not path.is_file():
            return None
        data = read(path)
        expected = dict(asdict(self), source_sha256=sources())
        if any(data.get(key) != value for key, value in expected.items()):
            raise RuntimeError(f"Stale cell record in {self.path}")
        return data

    def completed(self):
        result = self.record()
        if result is None:
            raise RuntimeError(f"Missing {self}")
        return result


def rates(task):
    if task in SWEEPS:
        return SWEEPS[task]
    if task in FIXED_LR:
        return (FIXED_LR[task],)
    return (VISION_LR if task in VISION else .0003,)


def pilots():
    return [Cell(task, family, 0, lr, "sweep" if task == FORECAST else "full")
            for task in PILOT_TASKS for family in CANDIDATES for lr in rates(task)]


def selected_lr(task, family):
    if task not in SWEEPS:
        return rates(task)[0]
    cells = [cell for cell in pilots() if (cell.task, cell.family) == (task, family)]
    metric, sign = ("mse", 1) if task == FORECAST else ("accuracy", -1)
    return min(cells, key=lambda cell: (sign * cell.completed()["validation"][metric], cell.lr)).lr


def pilot_final():
    return [Cell(task, family, 0, selected_lr(task, family)) for task in PILOT_TASKS for family in CANDIDATES]


def decision():
    from selection_v3 import compare

    records = {task: {} for task in PILOT_TASKS}
    for cell in pilot_final():
        records[cell.task][cell.family] = cell.completed()
    result = compare(records)
    a4 = records["A4"][result["winner"]]["test"]["L128"]["accuracy"]
    result["s5_condition"] = {"threshold": .90, "seed0_a4_l128": a4, "run": False}
    return result


def confirmation_decision(selected):
    winner = selected["winner"]
    cells = [Cell("A4", winner, seed, selected_lr("A4", winner)) for seed in SEEDS]
    values = [cell.completed()["test"]["L128"]["accuracy"] for cell in cells]
    gate = selected["s5_condition"]
    return dict(selected, s5_condition=dict(gate, confirmation_seeds=values, confirmation_mean=mean(values),
                                            run=mean(values) >= gate["threshold"]))


def confirmation(selected):
    winner = selected["winner"]
    cells = [Cell(task, winner, seed, selected_lr(task, winner)) for task in FINAL_TASKS for seed in SEEDS]
    if selected["s5_condition"]["run"]:
        cells.extend(Cell(BONUS, winner, seed, selected_lr("A4", winner)) for seed in SEEDS)
    return cells


def work(cell):
    with trial_lock(cell.path):
        if cell.record() is not None:
            return
        stamp = cell.path / "sources.json"
        if stamp.is_file() and read(stamp) != sources():
            raise RuntimeError(f"Preserved checkpoints have different source digests in {cell.path}")
        cache_write(stamp, sources())
        with (cell.path / "terminal.log").open("a", encoding="utf-8", buffering=1) as log:
            with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                try:
                    require_n1x()
                    torch.backends.cudnn.allow_tf32 = True
                    recipe = run_tracking if cell.task in (*TRACKING, BONUS) else run_lunar if cell.task == LUNAR else run_public
                    result = recipe(cell)
                    _, inner, total = configuration(cell.task, cell.family)
                    if result["parameters"] != total:
                        raise RuntimeError(f"Parameter count drift for {cell}")
                    if ("test" if cell.stage == "full" else "validation") not in result:
                        raise RuntimeError(f"Missing requested metrics for {cell}")
                    result.update(asdict(cell), inner=inner, source_sha256=sources())
                    cache_write(cell.path / "result.json", result)
                except Exception:
                    traceback.print_exc()
                    raise
                finally:
                    torch.cuda.empty_cache()
        print(f"COMPLETED {cell.task} {cell.family} s{cell.seed} {cell.stage} lr={cell.lr:g}", flush=True)


def dispatch(cells, workers):
    pending = [cell for cell in cells if cell.record() is None]
    print(f"Dispatching {len(pending)} cells in attached local workers", flush=True)
    if not pending:
        return
    failed = []

    def launch(cell):
        if cell.record() is None:
            subprocess.run([sys.executable, "-u", __file__, "cell", cell.task, cell.family,
                            str(cell.seed), str(cell.lr), cell.stage], check=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        worklist = {pool.submit(launch, cell): cell for cell in pending}
        for future in as_completed(worklist):
            try:
                future.result()
            except Exception as exc:
                failed.append((worklist[future], str(exc)))
    if failed:
        raise RuntimeError(f"Failed cells: {failed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    drive = sub.add_parser("drive")
    drive.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    drive.add_argument("--phase", choices=("all", "pilot", "confirm"), default="all")
    sub.add_parser("budget")
    single = sub.add_parser("cell")
    single.add_argument("task", choices=(*FINAL_TASKS, BONUS))
    single.add_argument("family", choices=CANDIDATES)
    single.add_argument("seed", type=int, choices=SEEDS)
    single.add_argument("lr", type=float)
    single.add_argument("stage", choices=("full", "sweep"))
    args = parser.parse_args()
    if args.command == "budget":
        for task in (*FINAL_TASKS, BONUS):
            print(task, [configuration(task, family) for family in CANDIDATES])
        return
    if args.command == "cell":
        work(Cell(args.task, args.family, args.seed, args.lr, args.stage))
        return
    require_n1x()
    with trial_lock(CACHE / "scheduler"):
        from verify_v3 import verify

        data_audit = CACHE / "data_audit.json"
        if not data_audit.exists():
            cache_write(data_audit, verify_data())
        cost_audit = CACHE / "cost_audit.json"
        cached = read(cost_audit) if cost_audit.is_file() else {}
        if cached.get("status") != "passed" or cached.get("source_sha256") != sources():
            verify()
        if args.phase != "confirm":
            priority = dict.fromkeys((*PPO, LUNAR, "WikiText-2"), 0)
            dispatch(sorted(pilots(), key=lambda cell: priority.get(cell.task, 1)), args.workers)
            dispatch([cell for cell in pilot_final() if cell.task == FORECAST], args.workers)
        selected = decision()
        cache_write(CACHE / "selection.json", selected)
        print(f"SELECTED {selected['winner']}: {selected['reason']}", flush=True)
        if args.phase != "pilot":
            priority = dict.fromkeys((*VISION, *PPO, LUNAR, "WikiText-2"), 0)
            dispatch(sorted(confirmation(selected), key=lambda cell: priority.get(cell.task, 1)), args.workers)
            selected = confirmation_decision(selected)
            cache_write(CACHE / "selection.json", selected)
            if selected["s5_condition"]["run"]:
                dispatch([cell for cell in confirmation(selected) if cell.task == BONUS], args.workers)
            from report_v3 import publish
            publish()


if __name__ == "__main__":
    main()
