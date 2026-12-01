"""Schedule serial N1X cells and carry Seed 0 LR selections to confirmation."""
import argparse
import json
import os
import subprocess
import sys

import protocol_ng as ng
from common import trial_lock


SELECTIONS = ng.CACHE / "seed0_selection.json"


def verified():
    proof = ng.v3.read(ng.HERE / "verification.json")
    if (proof["status"] != "passed" or len(proof["gates"]) != 15 or "cross_stream_isolation" not in proof["gates"]
            or proof["environment"]["hardware"] != ng.hardware()
            or proof["environment"].get("gpu_identity") != ng.gpu_identity()
            or any(gate["status"] != "passed" for gate in proof["gates"].values())
            or proof["environment"]["source_sha256"] != ng.verification_hashes()):
        raise RuntimeError("All 15 N1X verification gates must pass on the current sources")


def dispatch(cell):
    if ng.record(cell) is not None:
        return
    command = [sys.executable, "-u", str(ng.HERE / "protocol_ng.py"), "--task", cell.task,
               "--family", cell.family, "--seed", str(cell.seed), "--stage", cell.stage, "--lr", str(cell.lr)]
    cell.path.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="0")
    with (cell.path / "terminal.log").open("a", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace", bufsize=1) as worker:
            for line in worker.stdout:
                log.write(line)
                print(line, end="", flush=True)
            returncode = worker.wait()
    if returncode or ng.record(cell) is None:
        raise RuntimeError(f"Cell failed ({returncode}) at {cell.path}")


def seed0(tasks):
    verified()
    selected = dict(source_sha256=ng.source_hashes(), selections={})
    if SELECTIONS.exists():
        selected = ng.v3.read(SELECTIONS)
        if not ng.compatible_sources(selected["source_sha256"]):
            raise RuntimeError("Preserved LR selections use different sources")
        selected["source_sha256"] = ng.source_hashes()
    failures = []
    for task in tasks:
        try:
            for cell in ng.pilot(task):
                if ng.failed_lr_trial(cell) is None:
                    dispatch(cell)
            choice = ng.selection(task)
            if choice is None:
                raise RuntimeError(f"No validation-based LR selection for {task}")
            selected["selections"][task] = choice
            ng.write_json(SELECTIONS, selected)
            print(f"Selected {task} LR={choice['lr']:g} ({choice['criterion']})", flush=True)
            for family in ng.FAMILIES:
                dispatch(ng.cell_for(task, family, choice["lr"]))
        except (OSError, RuntimeError, ValueError) as exc:
            failures.append(dict(task=task, error=str(exc)))
            print(exc, file=sys.stderr, flush=True)
    return failures


def confirmations(tasks, seeds):
    verified()
    selected = ng.v3.read(SELECTIONS)
    if not ng.compatible_sources(selected["source_sha256"]):
        raise RuntimeError("LR selection file has different source digests")
    choices = selected["selections"]
    for task in ng.TASKS:
        choice = ng.selection(task)
        if not choice or choices.get(task) != choice or not all(
                ng.record(ng.cell_for(task, family, choice["lr"])) for family in ng.FAMILIES):
            raise RuntimeError(f"Finish the verified N1X Seed 0 comparisons for {task} before confirmation")
    failures = []
    for task in tasks:
        lr = choices[task]["lr"]
        for seed in seeds:
            try:
                dispatch(ng.cell_for(task, ng.SELF, lr, seed=seed))
            except (OSError, RuntimeError, ValueError) as exc:
                failures.append(dict(task=task, seed=seed, error=str(exc)))
                print(exc, file=sys.stderr, flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("seed0", "confirm"))
    parser.add_argument("--tasks", nargs="+", choices=ng.TASKS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=(1, 2), default=(1, 2))
    args = parser.parse_args()
    if args.tasks is None:
        args.tasks = ng.TASKS
    ng.environment()
    host = ng.hardware()
    with trial_lock(ng.CACHE / "scheduler"):
        status = ng.CACHE / f"{args.phase}-n1x.json"
        session = dict(status="running", phase=args.phase, tasks=args.tasks, hardware=host,
                       gpu_identity=ng.gpu_identity(),
                       source_sha256=ng.source_hashes(), start_utc=ng.utc(), gpu_before=ng.gpu_sample())
        ng.write_json(status, session)
        keys = "timestamp,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.sm,power.draw"
        with (ng.CACHE / f"{status.stem}-telemetry.csv").open("a", encoding="utf-8") as log:
            monitor = subprocess.Popen(["nvidia-smi", "-i", "0", f"--query-gpu={keys}",
                                        "--format=csv,noheader", "-l", "20"], stdout=log, stderr=subprocess.STDOUT)
            try:
                tasks = list(dict.fromkeys(args.tasks))
                failures = (seed0(tasks) if args.phase == "seed0" else
                            confirmations(tasks, dict.fromkeys(args.seeds)))
            except Exception as exc:
                failures = [dict(error=str(exc))]
            finally:
                monitor.terminate()
                monitor.wait()
        session.update(status="failed" if failures else "complete", failures=failures,
                       end_utc=ng.utc(), gpu_after=ng.gpu_sample())
        ng.write_json(status, session)
    if failures:
        print(json.dumps(failures), file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
