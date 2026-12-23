#!/usr/bin/env python3
"""Run the resumable seed-0, matched NeuroGraph pilot on the local RTX Spark N1X."""
import argparse
from functools import lru_cache
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time

import torch

import protocol_ng as ng
from common import trial_lock
from protocol_ng import v3

SELF, STATIC, DAG = ng.FAMILIES[1:]
ARMS = (SELF, STATIC, DAG)
MARKER = ng.CACHE / "suite.json"


@lru_cache
def sources():
    local = {key: value for key, value in ng.source_hashes().items() if not key.endswith("/neurograph_v2/verify_ng.py")}
    indirect = (v3.V1 / "common.py", v3.V1 / "delta_cuda.py", v3.V2 / "run_v2.py",
                v3.PUBLIC / "data.py", ng.HERE.parents[1] / "public_benchmark.py", ng.HERE / "run_ng.py")
    return dict(local, **{str(path.relative_to(ng.HERE.parents[1])): v3.digest(path) for path in indirect})


def cell_for(task, family, lr, stage="full"):
    return ng.Cell(task, family, 0, lr, stage, ng.CACHE / "pilot" / task / family / stage / f"s0-{lr:g}")


def record(cell):
    file = cell.path / "result.json"
    if not file.is_file():
        return None
    row = v3.read(file)
    expected = dict(task=cell.task, family=cell.family, seed=0, lr=cell.lr, stage=cell.stage, source_sha256=sources())
    if any(row.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Stale cell record at {file}")
    return row


def pilot(task):
    return [cell_for(task, SELF, lr, "sweep" if task == v3.FORECAST else "full") for lr in ng.RATES[task]]


def selection(task):
    candidates = [record(cell) for cell in pilot(task)]
    if not all(candidates):
        return None
    key, direction = ("mse", 1) if task == v3.FORECAST else ("accuracy", -1)
    if len(candidates) == 1:
        return dict(lr=candidates[0]["lr"], criterion="fixed published LR", trials=[candidates[0]["lr"]])
    winner = min(candidates, key=lambda row: (direction * row["validation"][key], row["lr"]))
    return dict(lr=winner["lr"], criterion=f"{'minimize' if direction == 1 else 'maximize'} validation {key}",
                trials=[dict(lr=r["lr"], validation=r["validation"], stage=r["stage"]) for r in candidates])


def gpu_sample():
    keys = "timestamp,name,driver_version,memory.used,memory.total,utilization.gpu,temperature.gpu,clocks.sm,power.draw"
    return subprocess.check_output(["nvidia-smi", "-i", "0", f"--query-gpu={keys}", "--format=csv"],
                                   text=True, encoding="utf-8").strip().splitlines()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def work(cell):
    from run_v2 import Tee
    from contextlib import redirect_stderr, redirect_stdout
    import traceback

    with trial_lock(cell.path):
        if record(cell) is not None:
            return
        stamp = cell.path / "sources.json"
        if stamp.exists() and v3.read(stamp) != sources():
            raise RuntimeError(f"Preserved checkpoints have different source digests in {cell.path}")
        ng.write_json(stamp, sources())
        log = cell.path / "terminal.log"
        with log.open("a", encoding="utf-8", buffering=1) as stream:
            with redirect_stdout(Tee(sys.stdout, stream)), redirect_stderr(Tee(sys.stderr, stream)):
                try:
                    before = gpu_sample()
                    started = utc()
                    print(f"{started} START {cell.task} {cell.family} {cell.stage} lr={cell.lr:g}", flush=True)
                    v3.require_n1x()
                    torch.backends.cudnn.allow_tf32 = True
                    recipe = (ng.run_tracking if cell.task in v3.TRACKING else
                              ng.run_lunar if cell.task == v3.LUNAR else ng.run_public)
                    out = recipe(cell)
                    _, inner, total = ng.configuration(cell.task)
                    if out["parameters"] != total or (cell.stage == "full" and "test" not in out):
                        raise RuntimeError(f"Parameter or metric mismatch for {cell}")
                    ng.write_json(cell.path / "result.json", dict(out, task=cell.task, family=cell.family, seed=0,
                                                                 stage=cell.stage, lr=cell.lr, inner=inner,
                                                                 source_sha256=sources(), start_utc=started,
                                                                 end_utc=utc(), gpu_before=before, gpu_after=gpu_sample()))
                except Exception:
                    traceback.print_exc()
                    raise
        print(f"{utc()} COMPLETED {cell.task} {cell.family} {cell.stage} lr={cell.lr:g}", flush=True)


def dispatch(cells):
    failures = []
    for cell in cells:
        if record(cell) is not None:
            continue
        command = [sys.executable, "-u", __file__, "--cell", cell.task, cell.family, str(cell.lr), cell.stage]
        completed = subprocess.run(command, check=False)
        if completed.returncode:
            failures.append((str(cell), completed.returncode))
    return failures


def telemetry():
    keys = "timestamp,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.sm,power.draw"
    log = ng.CACHE / "gpu_telemetry.csv"
    with log.open("a", encoding="utf-8") as stream:
        return subprocess.Popen(["nvidia-smi", "-i", "0", f"--query-gpu={keys}", "--format=csv,noheader",
                                 "-l", "20"], stdout=stream, stderr=subprocess.STDOUT)


def provenance(verified, workers):
    props = torch.cuda.get_device_properties(0)
    return dict(seed=0, head=verified["environment"]["head"], branch=verified["environment"]["branch"],
                source_sha256=sources(), driver_sha256=v3.digest(ng.HERE / "run_ng.py"),
                verification_sha256=v3.digest(ng.HERE / "verification.json"),
                data_sha256=verified["gates"]["integration"]["results"]["archived_inputs"],
                python=sys.version, platform=platform.platform(), torch=str(torch.__version__),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                dependencies={name: importlib.metadata.version(name)
                              for name in ("triton", "numpy", "pandas", "gymnasium", "matplotlib")},
                gpu=dict(name=props.name, memory_bytes=props.total_memory, compute_capability=[props.major, props.minor]),
                workers=workers, argv=sys.argv, start_utc=utc(), gpu_before=gpu_sample(),
                environment={k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "PYTHONHASHSEED")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1,), default=1)
    parser.add_argument("--tasks", nargs="+", choices=ng.TASKS, default=ng.TASKS)
    parser.add_argument("--cell", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cell:
        task, family, lr, stage = args.cell
        lr = float(lr)
        if task not in ng.TASKS or family not in ARMS or lr not in ng.RATES[task] or stage not in ("full", "sweep"):
            parser.error("Unknown cell")
        with trial_lock(ng.CACHE / "gpu_cell"):
            return work(cell_for(task, family, lr, stage))
    v3.require_n1x()
    with trial_lock(ng.CACHE / "pilot_scheduler"):
        verified = v3.read(ng.HERE / "verification.json")
        if verified["status"] != "passed" or len(verified["gates"]) != 14 or (
                verified["environment"]["source_sha256"] != ng.source_hashes()):
            raise RuntimeError("Run local.sh verify_ng successfully for the current sources before the pilot")
        session = provenance(verified, args.workers)
        previous = v3.read(MARKER) if MARKER.exists() else {"sessions": []}
        sessions = [*previous["sessions"], session]
        state = dict(status="running", sessions=sessions)
        ng.write_json(MARKER, state)
        failures = []
        monitor = telemetry()
        try:
            for task in dict.fromkeys(args.tasks):
                failures.extend(dispatch(pilot(task)))
                chosen = selection(task)
                if chosen is not None:
                    print(f"{task}: {chosen['criterion']}, selected LR {chosen['lr']:g}", flush=True)
                    failures.extend(dispatch([cell_for(task, arm, chosen["lr"]) for arm in ARMS]))
                state["failures"] = failures
                ng.write_json(MARKER, state)
        finally:
            monitor.terminate()
            monitor.wait()
        all_done = all((chosen := selection(task)) is not None and
                       all(record(cell_for(task, arm, chosen["lr"])) for arm in ARMS) for task in ng.TASKS)
        state.update(status="failed" if failures else "complete" if all_done else "partial", failures=failures)
        session.update(end_utc=utc(), gpu_after=gpu_sample())
        ng.write_json(MARKER, state)
        from report_ng import publish

        publish(allow_partial=not all_done)
        if failures:
            raise RuntimeError(json.dumps(failures))


if __name__ == "__main__":
    main()
