"""Record the offline training host and executable provenance."""

from datetime import datetime, timezone
import json
import platform
import subprocess
import sys

import torch

from p0_run_batch import HERE, RESEARCH, source_hashes


def output(*args):
    return subprocess.check_output(args, text=True, cwd=RESEARCH).strip()


def main():
    gpu = torch.cuda.get_device_properties(0)
    evidence = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.executable,
        "python_version": platform.python_version(),
        "pytorch": str(torch.__version__),
        "compiled_cuda": torch.version.cuda,
        "gpu_name": gpu.name,
        "pytorch_reported_memory_bytes": gpu.total_memory,
        "nvidia_smi": output("nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                             "--format=csv"),
        "repository_head": output("git", "rev-parse", "HEAD"),
        "research_source_sha256": source_hashes(),
        "scope": "desktop WSL2 offline simulation; RK3588 validation pending",
    }
    (HERE / "environment.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")


if __name__ == "__main__":
    main()
