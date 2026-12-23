"""Run one complete matched CIFAR-10 battery on the assigned Windows GPU."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("."))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--task-epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    logs = args.cache / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    failed = []
    for seed in args.seeds:
        for family in ("AxiomNet", "ViT", "ResNet"):
            run = f"vision-{family}-s{seed}"
            dest = args.cache / run
            if (dest / "summary.json").is_file():
                continue
            command = [sys.executable, str(root / "vision.py"), "--family", family,
                       "--seed", str(seed), "--cache", str(args.cache), "--batch", str(args.batch),
                       "--epochs", str(args.epochs), "--task-epochs", str(args.task_epochs)]
            with (logs / (run + ".log")).open("w", encoding="utf-8") as output:
                code = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT).returncode
            if code:
                failed.append((run, code))
    if failed:
        raise SystemExit(f"Vision cases failed: {failed}")


if __name__ == "__main__":
    main()
