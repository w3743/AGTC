"""Foreground, resumable AxiomNet v2 experiment runner for local WSL/N1X."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, redirect_stdout, redirect_stderr
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import multiprocessing
import subprocess
import sys
import traceback
import torch

from protocol import CACHE, HERE, PUBLIC, ROOT, make_model, require_n1x, run_lunar, run_public
from tracking import LENGTHS, run_tracking
from common import cache_write, trial_lock
from models_v2 import GATED, DUAL, CANDIDATES

TRACKING = ("Parity", "A4")
FAMILIES = ("AxiomNet", GATED, DUAL, "MambaSSM", "CausalTransformer", "GRU")
PPO = ("Hopper-v5", "Walker2d-v5")
FORECAST = "ETTm1-H96"
LUNAR = "LunarLander-v3"
GUARDRAILS = ("MQAR-256", "SpeechCommands-v2", "WikiText-2")
ETT_LRS = (0.0001, 0.0005, 0.001)
TRACK_LRS = (0.001, 0.003)
SEEDS = (0, 1, 2)
LARGE_CELLS = (*PPO, *GUARDRAILS)
ARCHIVED_LR = json.loads((PUBLIC / "lr_sweep.json").read_text(encoding="utf-8"))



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
        record = self.path / "result.json"
        return json.loads(record.read_text(encoding="utf-8")) if record.is_file() else None


def lr_for(task):
    return 0.0003 if task in (LUNAR, *PPO) else ARCHIVED_LR[task]["AxiomNet"]["selected_lr"]


def trial(task, family, seed=0):
    return Cell(task, family, seed, lr_for(task))


def first_cells():
    return (
        [trial(task, family) for task in (LUNAR, *PPO) for family in CANDIDATES]
        + [Cell(FORECAST, family, 0, lr, "sweep") for lr in ETT_LRS for family in CANDIDATES]
        + [Cell(task, family, 0, lr) for task in TRACKING for lr in TRACK_LRS for family in FAMILIES]
    )


def select_lr(cells, metric, minimize=False):
    if any(cell.record() is None for cell in cells):
        raise RuntimeError(f"Learning-rate trials incomplete for {cells[0].task} {cells[0].family}")
    key = lambda cell: ((1 if minimize else -1) * cell.record()["validation"][metric], cell.lr)
    return min(cells, key=key).lr


def forecast_lr(family):
    return select_lr([c for c in first_cells() if c.task == FORECAST and c.family == family], "mse", True)


def tracking_lr(task, family):
    return select_lr([c for c in first_cells() if c.task == task and c.family == family], "accuracy")


def pilot_priority(cell):
    if (cell.task, cell.family) in ((LUNAR, GATED), (PPO[0], DUAL), (PPO[0], GATED), ("Parity", GATED)):
        if cell.task != "Parity" or cell.lr == min(TRACK_LRS):
            return 0
    if cell.task in TRACKING:
        return 2
    return 1


def second_cells():
    return [Cell(FORECAST, family, 0, forecast_lr(family)) for family in CANDIDATES]


def decision():
    records = {c.family: {} for c in second_cells()}
    for c in first_cells()[:6] + second_cells():
        record = c.record()
        if not record:
            raise RuntimeError(f"Decision requires {c}")
        clean = "nominal" if c.task == LUNAR else "clean"
        key = "mse" if c.task == FORECAST else "return"
        records[c.family][c.task] = record["test"][clean][key]
    gated, dual = records[GATED], records[DUAL]
    targets = {"Hopper-v5": 1500., "Walker2d-v5": 900., FORECAST: .39}

    def closes(values):
        return values[FORECAST] <= targets[FORECAST] and all(values[t] >= targets[t] for t in PPO)

    # Predeclared practical margins, not a claim of causality from one seed.
    improvement = {t: dual[t] - gated[t] for t in PPO}
    improvement[FORECAST] = gated[FORECAST] - dual[FORECAST]
    margins = {"Hopper-v5": 500., "Walker2d-v5": 250., FORECAST: .02}
    count = sum(improvement[t] >= value for t, value in margins.items())
    substantial_regressions = [t for t, value in margins.items() if improvement[t] <= -value]
    if closes(gated):
        winner, reason = GATED, "Gated reached all three clean targets in seed 0."
    elif closes(dual) or (not substantial_regressions and count >= 1):
        winner, reason = DUAL, "DualState reached all clean targets or showed a practical gain without a practical loss."
    else:
        winner, reason = GATED, "Seed 0 showed insufficient evidence to justify the extra state."
    a4 = Cell("A4", winner, 0, tracking_lr("A4", winner)).record()
    v1 = Cell("A4", "AxiomNet", 0, tracking_lr("A4", "AxiomNet")).record()
    a4_ood = a4["test"]["L128"]["accuracy"]
    a4_v1 = v1["test"]["L128"]["accuracy"]
    return dict(winner=winner, reason=reason, clean_seed0=records, clean_targets=targets,
                dual_improvement=improvement, practical_margins=margins,
                s5_condition={"minimum_a4_l128": .90,
                              "winner_a4_l128": a4_ood, "v1_a4_l128": a4_v1,
                              "run": a4_ood >= .90})


def final_cells(selection):
    winner = selection["winner"]
    tracking_families = tuple(f for f in FAMILIES if f not in CANDIDATES or f == winner)
    rows = [Cell(task, family, seed, tracking_lr(task, family))
            for task in TRACKING for family in tracking_families for seed in SEEDS]
    rows += [trial(task, winner, seed) for seed in SEEDS for task in (*PPO, LUNAR, *GUARDRAILS)]
    rows += [Cell(FORECAST, winner, seed, forecast_lr(winner)) for seed in SEEDS]
    if selection["s5_condition"]["run"]:
        rows += [Cell("S5-v2", winner, 0, tracking_lr("A4", winner))]
    return rows


def confirmation_priority(cell):
    if cell.task in PPO:
        return 0
    if cell.task in (LUNAR, FORECAST, "S5-v2"):
        return 1
    return 2


def work(cell):
    require_n1x()
    with trial_lock(cell.path):
        if cell.record() is not None:
            return
        training_files = ("models_v2.py", "delta_v2_cuda.py", "vector_v2_cuda.py",
                          "stream_v2.py", "protocol.py", "tracking.py")
        hashes = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in training_files}
        if cell.task in LENGTHS:
            result = run_tracking(cell.task, cell.family, cell.seed, cell.lr, cell.path, make_model)
        elif cell.task == LUNAR:
            result = run_lunar(cell.family, cell.seed, cell.path)
        else:
            result = run_public(cell.task, cell.family, cell.seed, cell.lr, cell.stage, cell.path)
        result.update(asdict(cell))
        result["v2_source_sha256"] = hashes
        cache_write(cell.path / "result.json", result)


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, line):
        self.console.write(line)
        self.log.write(line)

    def flush(self):
        self.console.flush()
        self.log.flush()


def launch(cell):
    if cell.record() is not None:
        return
    cell.path.mkdir(parents=True, exist_ok=True)
    with (cell.path / "terminal.log").open("a", encoding="utf-8") as log:
        out, err = Tee(sys.stdout, log), Tee(sys.stderr, log)
        with redirect_stdout(out), redirect_stderr(err):
            try:
                work(cell)
            except Exception:
                traceback.print_exc()
                raise
            finally:
                out.flush()
                gc.collect()
                torch.cuda.empty_cache()
    if cell.record() is None:
        raise RuntimeError(f"Missing result for {cell}")
    print(f"COMPLETED {cell.task} {cell.family} s{cell.seed} {cell.stage} lr={cell.lr:g}", flush=True)


def dispatch(cells, workers, serialize_large=False):
    pending = [cell for cell in cells if cell.record() is None]
    print(f"Dispatching {len(pending)} cells with {workers} foreground workers", flush=True)
    failures = []
    if serialize_large and workers > 1:
        groups = [([c for c in pending if c.task in LARGE_CELLS], 1),
                  ([c for c in pending if c.task not in LARGE_CELLS], workers - 1)]
    else:
        groups = [(pending, workers)]
    with ExitStack() as stack:
        futures = []
        for group, slots in groups:
            if not group:
                continue
            pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=slots, mp_context=multiprocessing.get_context("spawn")
            ))
            futures.extend(pool.submit(launch, cell) for cell in group)
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                print(exc, file=sys.stderr, flush=True)
                failures.append(str(exc))
    if failures:
        raise RuntimeError(f"{len(failures)} cells failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    job = sub.add_parser("cell")
    job.add_argument("task")
    job.add_argument("family")
    job.add_argument("seed", type=int)
    job.add_argument("lr", type=float)
    job.add_argument("stage", choices=("sweep", "full"))
    drive = sub.add_parser("drive")
    drive.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    drive.add_argument("--phase", choices=("all", "pilot", "confirm"), default="all")
    args = parser.parse_args()
    if args.command == "cell":
        work(Cell(args.task, args.family, args.seed, args.lr, args.stage))
        return
    require_n1x()
    with trial_lock(CACHE / "scheduler"):
        if args.phase != "confirm":
            dispatch(sorted(first_cells(), key=pilot_priority), args.workers)
            dispatch(second_cells(), args.workers)
        selected = decision()
        cache_write(CACHE / "selection.json", selected)
        print(json.dumps(selected, indent=2), flush=True)
        if args.phase != "pilot":
            dispatch(sorted(final_cells(selected), key=confirmation_priority), args.workers, serialize_large=True)
            subprocess.run([sys.executable, "-u", str(HERE / "report_v2.py")], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
