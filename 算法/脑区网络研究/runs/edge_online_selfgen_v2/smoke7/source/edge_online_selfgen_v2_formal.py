"""Continue serial RTX pretraining from the full-length seed-0 smoke checkpoint."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--bench", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = args.pilot / "stage0_seed0_model0.json"
    smoke_gate = args.pilot / "smoke_gate.json"
    smoke = json.loads(smoke_gate.read_text(encoding="utf-8"))
    if not smoke["passed"]:
        raise RuntimeError("formal Stage 0 requires a passed seed-0 smoke")
    study = json.loads(checkpoint.read_text(encoding="utf-8"))
    args.work.mkdir(exist_ok=True)
    for pattern in ("stage0_seed0_model0.*", "growth_seed0*.ftbin", "growth_seed0.bin"):
        for path in args.pilot.glob(pattern):
            shutil.copyfile(path, args.work / path.name)
    shutil.copyfile(smoke_gate, args.work / smoke_gate.name)
    shutil.copyfile(args.gate, args.work / "gate_pass.json")

    command = [sys.executable, "-B", "edge_online_selfgen_v2_train.py",
               "--work", str(args.work), "--bench", str(args.bench),
               "--gate", str(args.gate), "--smoke-gate", str(smoke_gate), "--progress", "1000"]
    for field, value in study["hyperparameters"].items():
        command.extend(("--" + field.replace("_", "-"), str(value)))
    for selection in (("--seeds", "0", "--kinds", "1", "2", "3"),
                      ("--seeds", "1", "2", "--kinds", "0", "1", "2", "3")):
        subprocess.run([*command, *selection], check=True)
    subprocess.run([sys.executable, "-B", "edge_online_selfgen_v2_audit.py",
                    "training-distribution", str(args.work)], check=True)


if __name__ == "__main__":
    main()
