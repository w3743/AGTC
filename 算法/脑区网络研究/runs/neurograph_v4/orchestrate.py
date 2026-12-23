"""Run the complete NeuroGraph v4 study serially in local WSL2."""
import argparse
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
LOCAL = ["wsl.exe", "--distribution", "Ubuntu-26.04", "--exec", "bash",
         (HERE / "local.sh").relative_to(ROOT).as_posix()]


def local(*args):
    print(f"N1X {' '.join(args)}", flush=True)
    return subprocess.run([*LOCAL, *args], cwd=ROOT).returncode


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    for stage in (("isolated_gate",), ("verify_ng",), ("run_ng", "seed0"), ("run_ng", "confirm")):
        code = local(*stage)
        if code:
            local("report_ng")
            return code
    return local("report_ng", "--require-complete")


if __name__ == "__main__":
    raise SystemExit(main())
