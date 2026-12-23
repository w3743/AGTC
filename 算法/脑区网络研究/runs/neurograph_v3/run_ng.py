"""Schedule serial matched cells and carry Seed 0 LR selections to confirmation hosts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import protocol_ng as ng
from common import trial_lock


SELECTIONS = ng.CACHE / "seed0_selection.json"


def verified():
    proof = ng.v3.read(ng.HERE / "verification.json")
    if (proof["status"] != "passed" or len(proof["gates"]) != 14
            or any(gate["status"] != "passed" for gate in proof["gates"].values())
            or proof["environment"]["source_sha256"] != ng.verification_hashes()):
        raise RuntimeError("All 14 N1X verification gates must pass on the current sources")


def dispatch(cell, remote):
    if ng.record(cell) is not None:
        return
    command = [sys.executable, "-u", str(ng.HERE / "protocol_ng.py"), "--task", cell.task,
               "--family", cell.family, "--seed", str(cell.seed), "--stage", cell.stage, "--lr", str(cell.lr)]
    if remote:
        command.append("--allow-remote-gpu")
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
    failures = []
    for task in tasks:
        try:
            for cell in ng.pilot(task):
                dispatch(cell, False)
            choice = ng.selection(task)
            if choice is None:
                raise RuntimeError(f"No validation-based LR selection for {task}")
            selected["selections"][task] = choice
            ng.write_json(SELECTIONS, selected)
            print(f"Selected {task} LR={choice['lr']:g} ({choice['criterion']})", flush=True)
            for family in ng.FAMILIES:
                dispatch(ng.cell_for(task, family, choice["lr"]), False)
        except (OSError, RuntimeError, ValueError) as exc:
            failures.append(dict(task=task, error=str(exc)))
            print(exc, file=sys.stderr, flush=True)
    return failures


def confirmations(tasks, remote, rates_file, seeds):
    choices = ng.v3.read(rates_file).get("selections", {}) if rates_file.exists() else {}
    if rates_file.exists() and not ng.compatible_sources(ng.v3.read(rates_file)["source_sha256"]):
        raise RuntimeError("LR selection file has different source digests")
    if not remote:
        verified()
        for task in ng.TASKS:
            if task not in choices or not all(ng.record(ng.cell_for(task, family, choices[task]["lr"]))
                                              for family in ng.FAMILIES):
                raise RuntimeError("Finish all N1X Seed-0 comparisons before using the N1X for confirmation")
    failures = []
    for task in tasks:
        # Fixed published rates are independent of Seed 0 and can run remotely while it trains.
        lr = choices[task]["lr"] if task in choices else ng.RATES[task][0] if len(ng.RATES[task]) == 1 else None
        if lr is None or lr not in ng.RATES[task]:
            failures.append(dict(task=task, error="Current Seed 0 validation LR is required"))
            continue
        for seed in seeds:
            try:
                dispatch(ng.cell_for(task, ng.SELF, lr, seed=seed), remote)
            except (OSError, RuntimeError, ValueError) as exc:
                failures.append(dict(task=task, seed=seed, error=str(exc)))
                print(exc, file=sys.stderr, flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("seed0", "confirm"))
    parser.add_argument("--tasks", nargs="+", choices=ng.TASKS, default=ng.TASKS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=(1, 2), default=(1, 2))
    parser.add_argument("--allow-remote-gpu", action="store_true")
    parser.add_argument("--rates-file", type=Path, default=SELECTIONS)
    args = parser.parse_args()
    if args.allow_remote_gpu and args.phase != "confirm":
        parser.error("Seed 0 must run on the local N1X")
    ng.environment()
    host = ng.hardware(args.allow_remote_gpu)
    with trial_lock(ng.CACHE / "scheduler"):
        status = ng.CACHE / f"{args.phase}-{'5070ti' if args.allow_remote_gpu else 'n1x'}.json"
        session = dict(status="running", phase=args.phase, tasks=args.tasks, hardware=host,
                       source_sha256=ng.source_hashes(), start_utc=ng.utc(), gpu_before=ng.gpu_sample())
        ng.write_json(status, session)
        keys = "timestamp,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.sm,power.draw"
        with (ng.CACHE / f"{status.stem}-telemetry.csv").open("a", encoding="utf-8") as log:
            monitor = subprocess.Popen(["nvidia-smi", "-i", "0", f"--query-gpu={keys}",
                                        "--format=csv,noheader", "-l", "20"], stdout=log, stderr=subprocess.STDOUT)
            try:
                tasks = list(dict.fromkeys(args.tasks))
                failures = (seed0(tasks) if args.phase == "seed0" else
                            confirmations(tasks, args.allow_remote_gpu, args.rates_file, dict.fromkeys(args.seeds)))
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
