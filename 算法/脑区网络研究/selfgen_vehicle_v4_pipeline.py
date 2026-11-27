"""Run at most three registered pilot recipes, then enforce the formal gate."""

import argparse
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

from selfgen_vehicle_study import json_read
from selfgen_vehicle_v4_model import MODELS
from selfgen_vehicle_v4_study import (
    ROOT, RUN, Protocol, select_shape, write,
)


RECIPES = {
    "joint1": replace(Protocol(), updates=520, eval_every=65),
    "joint2": replace(Protocol(), updates=720, eval_every=80, assisted=0.375, mix_end=0.67,
                      phase_assist=0.65, entry_boost=5.0, entry_safety=0.65, near_boost=3.0,
                      dock_boost=4.0, dock_loss=0.55, pose_aux=0.30, paired_turn=0.85, auxiliary=0.72,
                      late_boost=0.8, physics_carry=0.66, ema=0.981, teacher_floor=0.72, safety=0.30, lr=0.00074),
    "joint3": replace(Protocol(), updates=640, eval_every=80, batch=40, assisted=0.35, mix_end=0.68,
                      phase_assist=0.56, entry_boost=6.5, entry_safety=0.95, near_boost=2.6,
                      dock_boost=3.6, dock_loss=0.45, pose_aux=0.35, paired_turn=1.45, auxiliary=0.69,
                      late_boost=0.72, cue_boost=1.2, physics_carry=0.93, ema=0.973, teacher_floor=0.64,
                      safety=0.48, lr=0.00065, anchor_fraction=0.65, turn_scale=0.23, sensor_grad=0.33),
}


def flags(cfg):
    fields = asdict(cfg)
    graph = fields.pop("graph")
    compiled = fields.pop("compile_physics")
    return [word for key, value in fields.items() for word in ("--" + key.replace("_", "-"), str(value))] + (
        [] if graph else ["--eager"]) + (["--compile-physics"] if compiled else [])


def external_pilots(label):
    for command_line in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = command_line.read_bytes().decode(errors="replace").split("\0")
        except (OSError, PermissionError):
            continue
        if not args or "python" not in Path(args[0]).name:
            continue
        if "selfgen_vehicle_v4_study.py" in args and "pilot" in args and label in args:
            yield int(command_line.parent.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-joint3", action="store_true")
    parser.add_argument("--start", choices=RECIPES, default="joint1")
    options = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    status = {"recipes": {label: asdict(cfg) for label, cfg in RECIPES.items()}, "steps": [],
              "current": None, "passed_label": None}
    if options.compile_joint3:
        cfg = replace(RECIPES["joint3"], compile_physics=True)
        status["recipes"]["joint3"] = asdict(cfg)
    manifest = RUN / "selfgen_vehicle_v4_pipeline.json"

    def execute(stage, tool, args=(), accept=(0,), log=True):
        status["current"] = stage
        write(manifest, status)
        command = [sys.executable, "-u", f"selfgen_vehicle_v4_{tool}.py", *args]
        print(stage, flush=True)
        if log:
            with (RUN / f"selfgen_vehicle_v4_pipeline_{stage}.log").open("ab") as output:
                result = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=False)
        else:
            result = subprocess.run(command, cwd=ROOT, check=False)
        status["steps"].append({"name": stage, "command": command, "exit_code": result.returncode})
        write(manifest, status)
        if result.returncode not in accept:
            raise RuntimeError(f"{stage} exited {result.returncode}")
        return result.returncode

    def render():
        execute("report", "report", log=False)

    for i, (label, _) in enumerate(RECIPES.items()):
        if i < tuple(RECIPES).index(options.start):
            continue
        cfg = Protocol(**status["recipes"][label])
        args = ["--label", label, *flags(cfg)]
        active = list(external_pilots(label))
        while active:
            status["current"] = f"waiting for {label} pilots {active}"
            write(manifest, status)
            time.sleep(15)
            active = list(external_pilots(label))
        cohort = ["--shape", select_shape("joint1")] if i else []
        if i:
            baseline = MODELS[2]
            execute(f"{label}_baseline", "study", ["pilot", *args, "--model", baseline])
            execute(f"{label}_screen", "study", ["screen", *args, "--round", str(i)])
            screen = json_read(RUN / f"selfgen_vehicle_v4_{label}_{baseline}_screen.json")
            if not all(batch["passed"] for batch in screen["models"][baseline]["batches"].values()):
                status["steps"].append({"name": f"{label}_baseline_below_gate",
                                        "reason": "At least one holdout batch failed its predeclared thresholds."})
                write(manifest, status)
                render()
                continue
        execute(f"{label}_pilot", "study", ["pilot", *args, *cohort])
        if i == 0:
            for shape in ("A", "B"):
                execute(f"{label}_{shape}_native_pilot", "native", ["--label", label, "--pilot-shape", shape],
                        accept=(0, 1))
        validation = ["--shape-selection", "joint1"] if i else []
        exit_code = execute(f"{label}_gate", "study",
                            ["gate", *args, "--round", str(i), *validation], accept=(0, 2))
        render()
        if exit_code == 0:
            status["passed_label"] = label
            execute("formal", "study", ["formal", "--label", label])
            render()
            execute("causal_and_adaptation", "audit", ["--label", label])
            execute("arm64", "native", ["--label", label], accept=(0, 1))
            break
    status["current"] = "complete" if status["passed_label"] else "three recipes evaluated, gate below target"
    write(manifest, status)
    # Render after writing the final state, without replacing it with "report".
    subprocess.run([sys.executable, "-u", "selfgen_vehicle_v4_report.py"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
