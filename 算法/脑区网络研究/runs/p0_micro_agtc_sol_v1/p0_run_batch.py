"""Run fixed Micro-AGTC jobs with bounded GPU concurrency and per-run logs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
MODEL_FLAGS = {
    "freetopo": ("--input-ema", "--block-fwp", "--pred-err", "--signed-graph"),
    "causal_transformer": (),
    "mamba_ssm": (),
}
OPTIMIZERS = {
    "freetopo": (0.001, 0.0002, 20),
    "causal_transformer": (0.0005, 0.0001, 20),
    "mamba_ssm": (0.0003, 0.00006, 40),
}


@dataclass(frozen=True)
class Job:
    name: str
    directory: str
    model: str
    seed: int
    steps: int
    flags: tuple[str, ...] = ()

    def command(self):
        lr, floor, warmup = OPTIMIZERS[self.model]
        return [
            sys.executable, "-u", str(HERE / "p0_micro_agtc_study.py"),
            "--cuda-graph", "--device", "cuda", "--batch-size", "512", "--eval-episodes", "512",
            "--layout-split", "train", "--output", str(HERE / self.directory),
            "--models", self.model, "--seeds", str(self.seed), "--steps", str(self.steps),
            "--lr", str(lr), "--min-lr", str(floor), "--warmup-steps", str(warmup),
            *MODEL_FLAGS[self.model], *self.flags,
        ]

    @property
    def result(self):
        return HERE / self.directory / f"{self.model}_seed{self.seed}" / "meta.json"


def jobs(phase, task_query_mode, formal_steps, goal_weight, mamba_feedback):
    if phase == "long":
        return tuple(Job(f"long_{model}", "diagnostic/long", model, 0, 800,
                         ("--eval-at", "160", "320", "560"))
                     for model in ("freetopo", "causal_transformer"))
    if phase == "mamba":
        return (
            Job("mamba_stable", "diagnostic/mamba_stable", "mamba_ssm", 0, 320,
                ("--stable-mamba", "--eval-at", "160")),
            Job("mamba_lr_only", "diagnostic/mamba_lr_only", "mamba_ssm", 0, 320,
                ("--eval-at", "160")),
            Job("mamba_feedback", "diagnostic/mamba_feedback", "mamba_ssm", 0, 320,
                ("--stable-mamba", "--observation-gradient-scale", "0.25", "--eval-at", "160")),
        )
    if phase == "navigation":
        return (
            Job("nav_only_freetopo", "diagnostic/navigation_only", "freetopo", 0, 192,
                ("--navigation-only", "--eval-at", "96")),
            Job("nav_joint_freetopo", "diagnostic/navigation_joint", "freetopo", 0, 192),
            Job("nav_only_ct", "diagnostic/navigation_only", "causal_transformer", 0, 192,
                ("--navigation-only", "--eval-at", "96")),
            Job("nav_joint_ct", "diagnostic/navigation_joint", "causal_transformer", 0, 192),
        )
    if phase == "schedule":
        return (
            Job("curriculum_slow", "diagnostic/curriculum_slow", "freetopo", 0, 192,
                ("--curriculum-frac", "0.80")),
            Job("goal_weight_double", "diagnostic/goal_weight_double", "freetopo", 0, 192,
                ("--goal-weight", "2")),
        )
    if phase == "query":
        return tuple(
            Job(f"query_{mode}", f"diagnostic/query_{mode}", "freetopo", 3, 320,
                ("--task-query-readout", "--task-query-mode", mode, "--eval-at", "160"))
            for mode in ("binding", "route", "readout")
        ) + (Job("query_control", "diagnostic/query_control", "freetopo", 3, 320),)
    if phase == "weight":
        return (
            Job("goal_weight_control", "diagnostic/goal_weight_control", "freetopo", 3, 320,
                ("--goal-weight", "2")),
            Job("goal_weight_query", "diagnostic/goal_weight_query", "freetopo", 3, 320,
                ("--goal-weight", "2", "--task-query-readout", "--task-query-mode", task_query_mode)),
        )
    weights = ("--goal-weight", str(goal_weight))
    return tuple(
        Job(f"{name}_seed{seed}", f"formal/{name}", model, seed, formal_steps, flags + weights)
        for seed in (0, 1, 2)
        for name, model, flags in (
            ("freetopo_full", "freetopo", ()),
            ("freetopo_taskquery", "freetopo",
             ("--task-query-readout", "--task-query-mode", task_query_mode)),
            ("causal_transformer", "causal_transformer", ()),
            ("mamba_stable", "mamba_ssm",
             ("--stable-mamba", "--observation-gradient-scale", str(mamba_feedback))),
        )
    )


def source_hashes():
    paths = [RESEARCH / name for name in ("freetopo_can.py", "micro_agtc.py", "baselines.py", "train_compare.py")]
    paths.extend((HERE / "p0_micro_agtc_study.py", Path(__file__)))
    return {str(path.relative_to(RESEARCH)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def verify_recipe(job, meta):
    lr, floor, warmup = OPTIMIZERS[job.model]
    flags = job.flags

    def value(flag, default):
        return flags[flags.index(flag) + 1] if flag in flags else default

    expected = {
        "seed": job.seed, "model": job.model, "steps": job.steps, "layout_split": "train",
        "batch_size": 512, "eval_episodes": 512, "train_horizon": 96, "eval_horizon": 160,
        "lr": lr, "min_lr": floor, "warmup_steps": warmup,
        "curriculum_frac": float(value("--curriculum-frac", 0.45)),
        "navigation_only": "--navigation-only" in flags, "cuda_graph": True,
    }
    if any(meta[key] != expected[key] for key in expected):
        raise ValueError(f"result conflicts with recipe: {job.result}")
    kwargs = meta["model_kwargs"]
    if (bool(kwargs.get("use_task_query_readout")) != ("--task-query-readout" in flags)
            or kwargs.get("task_query_mode") != value("--task-query-mode", None)
            or bool(kwargs.get("stable_discretization")) != ("--stable-mamba" in flags)
            or meta["loss_weights"]["goal_loss"] != float(value("--goal-weight", 1.0))
            or meta.get("observation_gradient_scale", 1.0) != float(value("--observation-gradient-scale", 1.0))):
        raise ValueError(f"wrong treatment at {job.result}")


def import_long_control(job):
    if (job.name not in ("freetopo_full_seed0", "causal_transformer_seed0")
            or job.steps != 800 or job.flags != ("--goal-weight", "1.0")):
        return False
    source = HERE / "diagnostic/long" / f"{job.model}_seed0"
    if not (source / "meta.json").is_file():
        return False
    meta = json.loads((source / "meta.json").read_text(encoding="utf-8"))
    verify_recipe(job, meta)
    job.result.parent.mkdir(parents=True, exist_ok=True)
    for name in ("history.json", "checkpoint.pt", "intermediate.json"):
        shutil.copy2(source / name, job.result.with_name(name))
    meta["reused_from"] = (source / "meta.json").relative_to(HERE).as_posix()
    meta["observation_gradient_scale"] = 1.0
    job.result.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"archived matching 800-update diagnostic control {job.name}", flush=True)
    return True


def run(job):
    if job.result.is_file():
        meta = json.loads(job.result.read_text(encoding="utf-8"))
        verify_recipe(job, meta)
        print(f"verified existing result {job.name}", flush=True)
        return 0
    if import_long_control(job):
        return 0
    logs = HERE / "logs"
    logs.mkdir(exist_ok=True)
    command = job.command()
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUDA_CACHE_DISABLE": "1"}
    stem = job.name
    log = logs / f"{stem}.log"
    if log.exists():
        stem = f"{stem}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
        log = logs / f"{stem}.log"
    manifest = {"job": job.name, "command": command, "result": str(job.result),
                "source_sha256": source_hashes(), "started_utc": datetime.now(timezone.utc).isoformat()}
    info = logs / f"{stem}.json"
    info.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"start {job.name}", flush=True)
    with log.open("x", encoding="utf-8") as stream:
        proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, cwd=RESEARCH, env=env)
    manifest.update(exit_code=proc.returncode, finished_utc=datetime.now(timezone.utc).isoformat())
    info.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"end {job.name} status={proc.returncode}", flush=True)
    return proc.returncode or int(not job.result.is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("long", "mamba", "navigation", "schedule", "query", "weight", "formal"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--task-query-mode", choices=("readout", "route", "binding"), default="binding")
    parser.add_argument("--formal-steps", type=int, choices=(320, 800), default=800)
    parser.add_argument("--goal-weight", type=float, choices=(1.0, 2.0), default=1.0)
    parser.add_argument("--mamba-feedback", type=float, choices=(0.25, 1.0), default=1.0)
    parser.add_argument("--only", nargs="+", help="optional specific recipe names")
    parser.add_argument("--after", nargs="+", help="wait for these formal recipe names to finish first")
    args = parser.parse_args()
    selected = jobs(args.phase, args.task_query_mode, args.formal_steps, args.goal_weight, args.mamba_feedback)
    if args.after:
        formal = {job.name: job for job in jobs(
            "formal", args.task_query_mode, args.formal_steps, args.goal_weight, args.mamba_feedback)}
        if set(args.after) - formal.keys():
            parser.error("--after must use formal recipe names")
        pending = [formal[name] for name in args.after]
        print("wait for " + ", ".join(args.after), flush=True)
        while pending:
            waiting = []
            for job in pending:
                if job.result.is_file():
                    try:
                        meta = json.loads(job.result.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        waiting.append(job)
                        continue
                    verify_recipe(job, meta)
                    continue
                manifest = HERE / "logs" / f"{job.name}.json"
                if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")).get("exit_code", 0):
                    raise SystemExit(f"dependent recipe failed: {job.name}")
                waiting.append(job)
            pending = waiting
            if pending:
                time.sleep(20)
    if args.only:
        if set(args.only) - {job.name for job in selected}:
            parser.error("--only must contain names in the selected phase")
        selected = [job for job in selected if job.name in args.only]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        exits = list(pool.map(run, selected))
    raise SystemExit(int(any(exits)))


if __name__ == "__main__":
    main()
