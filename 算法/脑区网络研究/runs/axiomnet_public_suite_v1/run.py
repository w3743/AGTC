"""Resumable N1X benchmark driver with mandatory preflight and sanity gates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time

from data import DATA, HERE, SPEECH, WIKI, atomic_json
from task_models import CACHE, FLAGSHIP_TASKS, MUJOCO, TASKS, families
from train import FORECAST_LRS, SEQUENCE_LRS, VISION_LR, VISION_RECIPE, cell_path, metric_key, require_n1x

GATE_RULES = (
    ("MQAR-256", "CausalTransformer", "accuracy", 0.90, False),
    ("RepeatPrevious", "GRU", "return", 0.85, False),
    ("RepeatPrevious", "CausalTransformer", "return", 0.85, False),
    ("HalfCheetah-v5", "GRU", "return", 1500, True),
    ("Hopper-v5", "GRU", "return", 1000, True),
    ("Walker2d-v5", "GRU", "return", 1000, True),
    ("CIFAR-10", "ViT", "accuracy", 0.87, False),
)


@dataclass(frozen=True)
class Job:
    stage: str
    task: str
    family: str
    seed: int
    lr: float

    @property
    def directory(self):
        return cell_path(self.stage, self.task, self.family, self.seed, self.lr)

    def result(self):
        result = read(self.directory / "summary.json")
        if result and self.stage == "full":
            expected = (self.task, self.family, self.seed, self.lr, self.stage)
            fields = ("task", "family", "seed", "lr", "stage")
            if tuple(result.get(key) for key in fields) != expected or not result.get("test"):
                raise ValueError(f"Invalid final cell at {self.directory}")
        if result and TASKS[self.task].group == "vision":
            if (result.get("vision_recipe"), result.get("lr")) != (VISION_RECIPE, self.lr):
                raise ValueError(f"Vision recipe mismatch at {self.directory}")
        return result


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def sweep_plan():
    for name in (*FLAGSHIP_TASKS, "S5"):
        task = TASKS[name]
        if task.group in ("vision", "rl"):
            continue
        lrs = FORECAST_LRS if task.group == "forecast" else SEQUENCE_LRS
        for family in families(task):
            for lr in lrs:
                yield Job("sweep", name, family, 0, lr)


def sweep_results():
    result, choices = {}, {}
    for job in sweep_plan():
        attempts = result.setdefault(job.task, {}).setdefault(job.family, {"trials": []})
        record = job.result()
        failure = read(job.directory / "failed.json")
        status = "complete" if record else "failed" if failure else "pending"
        attempts["trials"].append({"lr": job.lr, "status": status,
                                   **({k: record[k] for k in ("validation", "gradient_steps", "selected_epoch")}
                                      if record else failure)})
    for name, table in result.items():
        choices[name] = {}
        key = metric_key(name)
        for family, record in table.items():
            if all(attempt["status"] == "complete" for attempt in record["trials"]):
                best = min(record["trials"], key=lambda t: (t["validation"][key] *
                           (1 if key in ("mse", "bpb") else -1), t["lr"]))
                choices[name][family] = record["selected_lr"] = best["lr"]
            else:
                record["selected_lr"] = None
    atomic_json(HERE / "lr_sweep.json", result)
    return choices


def sanity_plan(choices):
    for name, family, *_ in GATE_RULES:
        if name == "MQAR-256":
            lr = choices.get(name, {}).get(family)
            if lr is None:
                continue
        elif name == "CIFAR-10":
            lr = VISION_LR
        elif name in MUJOCO:
            lr = 0.0003
        else:
            lr = 0.0005
        yield Job("sanity", name, family, 0, lr)


def gates():
    records = []
    for task, family, key, threshold, strict in GATE_RULES:
        path = cell_path("sanity", task, family, 0)
        result = (Job("sanity", task, family, 0, VISION_LR).result() if task == "CIFAR-10"
                  else read(path / "summary.json"))
        value = result.get("validation") or {}
        score = value.get("clean", value).get(key)
        passed = score is not None and (score > threshold if strict else score >= threshold)
        records.append({"task": task, "family": family, "metric": key, "value": score,
                        "threshold": threshold, "strict": strict,
                        "status": "passed" if passed else "failed" if score is not None else "pending"})
    return records


def full_plan(choices):
    for name in FLAGSHIP_TASKS:
        task = TASKS[name]
        for family in families(task):
            for seed in (0, 1, 2):
                if task.group == "vision":
                    lr = VISION_LR
                elif task.group == "rl":
                    lr = 0.0003 if task.continuous else 0.0005
                else:
                    lr = choices.get(name, {}).get(family)
                yield Job("full", name, family, seed, lr)


def missing_preflight():
    items = read(HERE / "data_provenance.json")
    archives = (WIKI, SPEECH, "ETTm1.csv", "cifar-10-python.tar.gz", "cifar-100-python.tar.gz")
    missing = [name for name in (*archives, "Time-Series-Library reference code")
               if name not in items or items[name].get("status") == "pending"]
    missing.extend(f"local {name}" for name in archives if not (DATA / name).is_file())
    if read(HERE / "cost_audit.json").get("status") != "passed":
        missing.append("passing cost/parity audit")
    if not (CACHE / "data" / "speech_v2_logmel" / "labels.txt").is_file():
        missing.append("Speech Commands log-Mel features")
    return missing


def resources():
    with open("/proc/meminfo", encoding="ascii") as stream:
        host_mib = next(int(line.split()[1]) // 1024 for line in stream if line.startswith("MemAvailable:"))
    cards = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
    return host_mib, int(cards.splitlines()[0])


def configuration_env():
    env = dict(os.environ)
    for name, path in (("TRITON_CACHE_DIR", CACHE / "triton"), ("CUDA_CACHE_PATH", CACHE / "cuda"),
                       ("MPLCONFIGDIR", CACHE / "mpl"), ("XDG_CACHE_HOME", CACHE / "xdg")):
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", MPLBACKEND="Agg", MUJOCO_GL="disable")
    return env


def promote(job):
    if not (job.stage == "full" and job.seed == 0 and TASKS[job.task].group != "vision"):
        return
    pilot = Job("sanity", job.task, job.family, 0, job.lr)
    result = pilot.result()
    if not result or result["lr"] != job.lr or (job.directory / "resume.pt").exists():
        return
    job.directory.mkdir(parents=True, exist_ok=True)
    for artifact in ("best.pt", "resume.pt"):
        path = pilot.directory / artifact
        if path.is_file():
            tmp = job.directory / f"{artifact}.promote"
            shutil.copyfile(path, tmp)
            tmp.replace(job.directory / artifact)
    if (job.directory / "resume.pt").is_file():
        atomic_json(job.directory / "training_source.json", {
            "stage": "sanity", "seed": 0, "training_elapsed_seconds": result["elapsed_seconds"],
        })


def execute(job, env):
    if job.result():
        return
    job.directory.mkdir(parents=True, exist_ok=True)
    promote(job)
    with (job.directory / "worker.log").open("a", buffering=1, encoding="utf-8") as stream:
        print(f"{job.stage} {job.task} {job.family} s{job.seed} lr={job.lr}", flush=True)
        args = [sys.executable, str(HERE / "train.py"), "--stage", job.stage, "--task", job.task,
                "--family", job.family, "--seed", str(job.seed), "--lr", str(job.lr)]
        code = subprocess.run(args, cwd=job.directory, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
    failure = job.directory / "failed.json"
    if code or not job.result():
        atomic_json(failure, {"exit_code": code})
        raise RuntimeError(f"Worker exit {code}. See {job.directory / 'worker.log'}")
    failure.unlink(missing_ok=True)


def dispatch(jobs, workers, env):
    from concurrent.futures import FIRST_COMPLETED, wait

    pending = iter(job for job in jobs if not job.result())
    queue = next(pending, None)
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = set()
        while active or queue is not None:
            if len(active) < workers and queue is not None:
                host, gpu = resources()
                if host >= (6400 if active else 3200) and gpu >= (18000 if active else 9000):
                    active.add(pool.submit(execute, queue, env))
                    queue = next(pending, None)
                    time.sleep(8)  # Allow each process to acquire memory before starting the next.
                    continue
            if active:
                done, active = wait(active, timeout=15, return_when=FIRST_COMPLETED)
                for future in done:
                    error = future.exception()
                    if error:
                        print(error, file=sys.stderr, flush=True)
                        failures.append(str(error))
            else:
                print("Waiting for local memory headroom", flush=True)
                time.sleep(20)
    return failures


def drive(stage, workers):
    pending = missing_preflight()
    if pending:
        raise RuntimeError("Preflight pending: " + ", ".join(pending))
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=HERE, text=True).strip()
    if branch != "brain/exp-axiomnet-public-suite":
        raise RuntimeError(f"Expected the local public-suite branch, got {branch!r}")
    require_n1x()
    env = configuration_env()
    choices = sweep_results()
    failed = []
    if stage in ("all", "pilot", "nonvision"):
        # The three historical sweeps must be reused. S5 is a pilot only.
        past = ("WikiText-2", "MQAR-256", "S5")
        absent = [job for job in sweep_plan() if job.task in past and not job.result()]
        if absent:
            raise RuntimeError(f"Missing {len(absent)} historical LR trials")
        pilots = [job for job in sanity_plan(choices)
                  if stage != "nonvision" or TASKS[job.task].group != "vision"]
        sweeps = [job for job in sweep_plan() if job.task not in past]
        failed += dispatch([*pilots, *sweeps], workers, env)
        choices = sweep_results()
    if stage != "pilot":
        use_vision = stage != "nonvision"
        use_nonvision = stage != "vision"
        status = [row for row in gates() if
                  (use_vision if TASKS[row["task"]].group == "vision" else use_nonvision)]
        blocked = [row for row in status if row["status"] != "passed"]
        plan = [job for job in full_plan(choices)
                if (use_vision if TASKS[job.task].group == "vision" else use_nonvision)]
        if blocked:
            print(f"Final cells held in affected domains: {blocked}", flush=True)
            failed.extend(str(row) for row in blocked)
            hold_vision = any(TASKS[row["task"]].group == "vision" for row in blocked)
            hold_nonvision = any(TASKS[row["task"]].group != "vision" for row in blocked)
            plan = [job for job in plan if
                    not (hold_vision if TASKS[job.task].group == "vision" else hold_nonvision)]
        missing_lrs = [job for job in plan if job.lr is None]
        if missing_lrs:
            failed.append(f"{len(missing_lrs)} cells are missing an LR")
        # Score completed seed-0 checkpoints first, then spread early starts across families.
        passed = {(row["task"], row["family"]) for row in status if row["status"] == "passed"}
        ready = [job for job in plan if job.lr is not None]
        ready.sort(key=lambda job: (not (job.seed == 0 and (job.task, job.family) in passed),
                                    job.seed, families(TASKS[job.task]).index(job.family)))
        failed += dispatch(ready, workers, env)
    if failed:
        raise RuntimeError(f"{len(failed)} worker failures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pilot", "full", "all", "nonvision", "vision"), default="all")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        queues = ("nonvision", "vision") if args.stage in ("all", "full", "pilot") else (args.stage,)
        for queue in queues:
            lock = stack.enter_context((CACHE / f"scheduler-{queue}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            drive(args.stage, args.workers)
        finally:
            from report import write_report
            with (CACHE / "report.lock").open("a") as report_lock:
                fcntl.flock(report_lock, fcntl.LOCK_EX)
                write_report()


if __name__ == "__main__":
    main()
