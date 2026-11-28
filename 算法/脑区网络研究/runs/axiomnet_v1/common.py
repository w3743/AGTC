"""Reproducible run metadata and atomic cache outputs."""
import hashlib
import json
import os
import platform
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


def configure(seed, device, threads=2):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("highest")
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = True


@contextmanager
def trial_lock(path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / "trial.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            while True:
                lock.seek(0)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except PermissionError:
                    time.sleep(10)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield

def cache_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def checkpoint(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def provenance(args):
    folder = Path(__file__).parent
    sources = {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in folder.glob("*.py")}
    return dict(command=sys.argv, config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, source_sha256=sources, python=platform.python_version(),
                platform=platform.platform(), torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def accuracy(logits, target):
    return (logits.argmax(dim=-1) == target).sum().item()
