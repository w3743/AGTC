"""Common utilities for NeuroField audit experiments."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from typing import Any

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
REPO_ROOT = RESEARCH.parents[1]
PUBLIC_DIR = RESEARCH / "runs" / "axiomnet_public_suite_v1"

for _p in (str(RESEARCH), str(PUBLIC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import triton  # noqa: E402

PROTECTED_DIRS = (
    "runs/neurofield_v5",
    "runs/neurofield_v6",
    "runs/neurofield_v7",
    "runs/neurofield_v8",
    "ortho_bench",
    "runs/axiomnet_public_suite_v1",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def protected_snapshot() -> tuple[int, str]:
    """Compute (file_count, manifest_sha256) over all protected directories excluding __pycache__."""
    files = []
    for folder in PROTECTED_DIRS:
        base = RESEARCH / folder
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                files.append(p)
    files.sort(key=lambda p: p.relative_to(RESEARCH).as_posix())
    lines = [f"{_sha256_file(p)}  {p.relative_to(RESEARCH).as_posix()}\n" for p in files]
    digest = hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()
    return len(files), digest


def atomic_write_json(path: Path, obj: Any) -> None:
    """Atomically write JSON with fsync and allow_nan=False."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.stem}_", suffix=".tmp", delete=False, mode="w", encoding="utf-8"
        ) as f:
            tmp = Path(f.name)
            json.dump(obj, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def setup_gpu(expected_substr: str | None = None) -> dict[str, Any]:
    """Verify CUDA GPU, disable TF32, and return runtime metadata."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    name = torch.cuda.get_device_name(0)
    if expected_substr and expected_substr.lower() not in name.lower():
        raise RuntimeError(f"Expected GPU matching '{expected_substr}', got: {name}")
    cap = torch.cuda.get_device_capability(0)
    return {
        "gpu_name": name,
        "capability": list(cap),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "platform": platform.platform(),
    }


def setup_n1x() -> dict[str, Any]:
    """Verify NVIDIA RTX Spark N1X GPU, disable TF32, and return runtime metadata."""
    return setup_gpu("N1X")
