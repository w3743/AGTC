"""Run a single matched NeuroGraph v3 cell on its assigned accelerator."""
import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
import triton

from neurograph_model import NeuroGraphBackbone, NeuroGraphPolicy, macro_residual_decision
from neurograph_v2 import protocol_ng as archived_recipe
from neurograph_v2.protocol_ng import (
    Cell as V2Cell, CudaTrainingStep, PublicEvaluation, SuiteBackbone, graph_of,
    install_controller, run_lunar, run_public, run_tracking, v3, write_json,
)
from common import trial_lock
from models_v3 import CLEAN, UNIFIED


HERE = Path(__file__).resolve().parent
ROOT = v3.ROOT
CACHE = ROOT / ".cache" / "neurograph_v3"
TASKS = ("Parity", "A4", "MQAR-256", "SpeechCommands-v2", v3.LUNAR, v3.FORECAST)
SELF, STATIC, NO_FEEDBACK = FAMILIES = tuple(f"NeuroGraphV3-{arm}" for arm in ("SelfOrg", "Static", "NoFeedback"))
RATES = {"Parity": (.001, .003), "A4": (.001, .003), "MQAR-256": (.001,),
         "SpeechCommands-v2": (.001,), v3.LUNAR: (.0003,), v3.FORECAST: (.0001, .0005, .001)}
AXIOM_SUMMARY = v3.HERE / "benchmark_summary.json"
# The sealed first snapshot used the archived strict JSON writer unchanged.
# This revision only adds artifact compatibility and a JSON encoding for
# nonfinite plasticity diagnostics. We retain each cell's actual source hashes.
PREVIOUS_ARTIFACT_SOURCES = {
    "protocol_ng.py": "bda0fc1ad002d3e60b4eb89d4e94966de6a66e126066a1fb6dc8907a9b6b14e8",
    "run_ng.py": "8ff9e797fa4a75d741b2281c77596340e5a553979291c4aa8606213e69152199",
}


def make_model(task, family, width, inner, homogeneous=False):
    if family not in FAMILIES or task not in TASKS:
        raise ValueError(f"Unknown NeuroGraph v3 cell {task}/{family}")
    config = v3.TASKS[task]
    slots = (4, 3) if config.target <= 80_000 else (6, 3) if config.target <= 250_000 else (6, 4)
    core = NeuroGraphBackbone(width, config.heads, inner, *slots,
                              feedback=family != NO_FEEDBACK, homogeneous=homogeneous)
    if task == v3.LUNAR:
        return NeuroGraphPolicy(config.inputs, config.outputs, core)
    model = v3.public.make_model(config, "AxiomNet", width)
    model.backbone = SuiteBackbone(core)
    return model


@lru_cache
def configuration(task, homogeneous=False):
    config = v3.TASKS[task]
    counts = (config.target, *(v3.configuration(task, family)[-1] for family in (CLEAN, UNIFIED)))
    lower = math.ceil(max(counts) / 1.10)
    upper = math.floor(min(counts) * 1.10)
    stride = math.lcm(config.heads, 8)
    with torch.device("meta"):
        for width in range(192 // stride * stride, 31, -stride):
            base = sum(p.numel() for p in make_model(task, SELF, width, width, homogeneous).parameters())
            if base > upper:
                continue
            second = sum(p.numel() for p in make_model(task, SELF, width, width + 8, homogeneous).parameters())
            increment = second - base
            first = max(0, math.ceil((lower - base) / increment))
            last = min(3 * width // 8, (upper - base) // increment)
            if first <= last:
                index = min(range(first, last + 1), key=lambda i: (abs(base + i * increment - config.target), i))
                return width, width + 8 * index, base + index * increment
    raise ValueError(f"No 8-aligned NeuroGraph v3 configuration matches {task}: {counts}")


@dataclass(frozen=True)
class Cell(V2Cell):
    @property
    def adaptive(self):
        return self.family != STATIC

    def make(self, width=None):
        selected, inner, _ = configuration(self.task, self.homogeneous)
        return make_model(self.task, self.family, selected if width is None else width, inner, self.homogeneous)


def cell_for(task, family, lr, stage="full", seed=0):
    path = CACHE / "pilot" / task / family / stage / f"s{seed}-{lr:g}"
    return Cell(task, family, seed, lr, stage, path)


def pilot(task):
    stage = "sweep" if task == v3.FORECAST else "full"
    return [cell_for(task, SELF, rate, stage) for rate in RATES[task]]


def selection(task):
    candidates = [record(cell) for cell in pilot(task)]
    if any(row is None for row in candidates):
        return None
    if len(candidates) == 1:
        return dict(lr=candidates[0]["lr"], criterion="fixed published LR", trials=[candidates[0]["lr"]])
    metric, sign = ("mse", 1) if task == v3.FORECAST else ("accuracy", -1)
    best = min(candidates, key=lambda row: (sign * row["validation"][metric], row["lr"]))
    return dict(lr=best["lr"], criterion=f"{'minimize' if sign == 1 else 'maximize'} validation {metric}",
                trials=[dict(lr=row["lr"], validation=row["validation"], stage=row["stage"]) for row in candidates])


def source_paths():
    runs = HERE.parent
    groups = {
        "neurograph_v1": ("neurograph_model.py", "plasticity.py"),
        "neurograph_v2": ("neurograph_model.py", "plasticity.py", "protocol_ng.py"),
        "axiomnet_v1": ("common.py", "models.py", "control.py", "sequence.py", "delta_cuda.py"),
        "axiomnet_v2": ("models_v2.py", "tracking.py"),
        "axiomnet_v3": ("models_v3.py", "protocol_v3.py", "delta_v3_cuda.py", "benchmark_summary.json"),
        "axiomnet_public_suite_v1": ("anchors.py", "data.py", "fair_models.py", "media.py",
                                    "sequence_data.py", "task_models.py", "train.py"),
        "neurograph_v3": ("neurograph_model.py", "plasticity.py", "protocol_ng.py", "run_ng.py",
                          "diagnostic_probe.json", "diagnose_v2_factors.py", "macro_residual_probe.py",
                          "benchmark_local.sh", "local.sh"),
    }
    return [runs / folder / name for folder, files in groups.items() for name in files] + [
        runs.parent / name for name in ("public_benchmark.py", "public_benchmark_models.py")]


@lru_cache(maxsize=1)
def source_hashes():
    return {path.relative_to(ROOT).as_posix(): v3.digest(path) for path in source_paths()}


def compatible_sources(hashes):
    current = source_hashes()
    previous = {(HERE / name).relative_to(ROOT).as_posix(): digest
                for name, digest in PREVIOUS_ARTIFACT_SOURCES.items()}
    return hashes == current or hashes == current | previous


def verification_hashes():
    paths = (HERE / "verify_ng.py", HERE.parent / "neurograph_v2" / "verify_ng.py",
             v3.PUBLIC / "data_provenance.json")
    return source_hashes() | {path.relative_to(ROOT).as_posix(): v3.digest(path) for path in paths}


def hardware(allow_remote_gpu=False):
    if not allow_remote_gpu:
        v3.require_n1x()
        if platform.system() != "Linux" or platform.machine() not in ("aarch64", "arm64"):
            raise RuntimeError("Seed-0 N1X results require Linux ARM64")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    props = torch.cuda.get_device_properties(0)
    if allow_remote_gpu and (platform.system() != "Windows" or "RTX 5070 Ti" not in props.name):
        raise RuntimeError(f"The remote flag requires the authorized Windows RTX 5070 Ti, found {props.name}")
    packages = {}
    for name in ("numpy", "pandas", "torchvision", "gymnasium"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(gpu_name=props.name, os=platform.platform(), torch=str(torch.__version__),
                triton=triton.__version__, python=platform.python_version(), arch=platform.machine(),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), gpu_memory_bytes=props.total_memory,
                compute_capability=[props.major, props.minor], remote_gpu=allow_remote_gpu, packages=packages)


def gpu_sample():
    keys = "timestamp,name,driver_version,memory.used,memory.total,utilization.gpu,temperature.gpu,clocks.sm,power.draw"
    return subprocess.check_output(["nvidia-smi", "-i", "0", f"--query-gpu={keys}", "--format=csv"],
                                   encoding="utf-8", errors="replace").strip().splitlines()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@lru_cache
def task_data(task):
    if task == v3.LUNAR:
        from Box2D import __version__ as box2d_version
        import control

        arena = control.Arena("lunar")
        try:
            arena.reset(41)
        finally:
            arena.close()
        return dict(gymnasium=version("gymnasium"), box2d=box2d_version)
    archive = v3.read(AXIOM_SUMMARY)["data"]
    names = ([name for name in archive if name.startswith("speech_v2_logmel/")]
             if task == "SpeechCommands-v2" else ["ETTm1.csv"] if task == v3.FORECAST else [])
    digests = {name: v3.digest(v3.DATA / name) for name in names}
    for name, value in digests.items():
        if archive[name]["sha256"] != value:
            raise RuntimeError(f"Archived input mismatch for {name}")
    return digests


def spec(cell):
    return dict(task=cell.task, family=cell.family, seed=cell.seed, lr=cell.lr, stage=cell.stage,
                source_sha256=source_hashes(), macro_residual=macro_residual_decision())


def record(cell):
    path = cell.path / "result.json"
    if not path.exists():
        return None
    row = v3.read(path)
    expected = spec(cell)
    expected.pop("source_sha256")
    if not compatible_sources(row.get("source_sha256")) or any(row.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Stale cell record at {path}")
    hardware_row = row["hardware"]
    if not all(hardware_row.get(key) for key in ("gpu_name", "os", "torch", "triton")):
        raise RuntimeError(f"Missing hardware provenance at {path}")
    if cell.seed == 0 and (hardware_row["remote_gpu"] or "N1X" not in hardware_row["gpu_name"]):
        raise RuntimeError(f"Non-N1X seed-0 result at {path}")
    if cell.adaptive and not (cell.path / "plasticity.json").is_file():
        raise RuntimeError(f"Missing plasticity evidence at {path}")
    return row


def write_archived_artifact(path, payload):
    if path.name != "plasticity.json":
        write_json(path, payload)
        return
    nonfinite = []

    def encode(value, keys):
        if isinstance(value, dict):
            return {key: encode(item, [*keys, key]) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [encode(item, [*keys, index]) for index, item in enumerate(value)]
        if isinstance(value, float) and not math.isfinite(value):
            nonfinite.append(dict(path=keys, value=str(value)))
            return None
        return value

    serializable = encode(payload, [])
    if nonfinite:
        serializable["nonfinite_diagnostics"] = nonfinite
    write_json(path, serializable)


def run(cell, allow_remote_gpu=False):
    if allow_remote_gpu and (cell.seed not in (1, 2) or cell.family != SELF or cell.stage != "full"):
        raise ValueError("The remote GPU may run only seed 1/2 SelfOrg confirmation cells")
    host = hardware(allow_remote_gpu)
    with trial_lock(CACHE / "gpu_cell"), trial_lock(cell.path):
        if record(cell) is not None:
            return
        expected = dict(spec(cell), hardware=host, data=task_data(cell.task))
        stamp = cell.path / "sources.json"
        resumed = {}
        if stamp.exists():
            stamped = v3.read(stamp)
            if not compatible_sources(stamped.get("source_sha256")) or any(
                    stamped.get(key) != value for key, value in expected.items() if key != "source_sha256"):
                raise RuntimeError(f"Checkpoint sources or hardware changed at {cell.path}")
            checkpoint = cell.path / "resume.pt"
            if checkpoint.is_file():
                resumed = dict(checkpoint_sha256=v3.digest(checkpoint),
                               checkpoint_utc=datetime.fromtimestamp(checkpoint.stat().st_mtime, timezone.utc).isoformat(),
                               checkpoint_initial_cell_sources=stamped["source_sha256"])
        else:
            write_json(stamp, expected)
        torch.backends.cudnn.allow_tf32 = True
        before = gpu_sample()
        started = utc()
        print(f"{started} START {cell.task} {cell.family} s{cell.seed} {cell.stage} lr={cell.lr:g}", flush=True)
        # The archived recipes reference this guard through their shared v3 module.
        # The explicit remote flag has already checked the only authorized GPU.
        recipe = run_tracking if cell.task in v3.TRACKING else run_lunar if cell.task == v3.LUNAR else run_public
        device_policy = patch.object(v3, "require_n1x", lambda: hardware(True)) if allow_remote_gpu else nullcontext()
        with device_policy, patch.object(archived_recipe, "write_json", write_archived_artifact):
            result = recipe(cell)
        width, inner, total = configuration(cell.task)
        if result["parameters"] != total or result["width"] != width or (cell.stage == "full" and "test" not in result):
            raise RuntimeError(f"Cell produced incomplete metrics or changed parameter allocation: {cell}")
        write_json(cell.path / "result.json", dict(result, **expected, **resumed, inner=inner,
                                                   start_utc=started, end_utc=utc(),
                                                   gpu_before=before, gpu_after=gpu_sample()))
        print(f"{utc()} COMPLETED {cell.task} {cell.family} s{cell.seed} {cell.stage} lr={cell.lr:g}", flush=True)


def preflight(tasks, remote):
    from train import open_data
    host = hardware(remote)
    print(host, flush=True)
    torch.manual_seed(0)
    graph = NeuroGraphBackbone(24, 4, 32).cuda()
    optimizer = torch.optim.AdamW(graph.parameters(), fused=True, capturable=True)

    def update(x):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = graph(x)[0].float().square().mean()
        loss.backward()
        optimizer.step()
        return loss.detach()

    stepper = CudaTrainingStep(graph, update)
    x = torch.randn(2, 32, 24, device="cuda")
    for _ in range(4):
        loss = stepper(x)
    if not torch.isfinite(loss).item() or stepper.counts["replays"] != 2:
        raise RuntimeError("Preflight's Triton/CUDA graph optimizer pass failed")
    print(f"Triton/CUDA graph optimizer smoke: {stepper.counts}", flush=True)
    failures = {}
    for task in tasks:
        try:
            data = task_data(task)
            if task in ("SpeechCommands-v2", v3.FORECAST):
                inputs = open_data(task, "cpu")
                del inputs
            print(f"{task}: {data or 'synthetic inputs'}", flush=True)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            failures[task] = f"{type(exc).__name__}: {exc}"
    return dict(hardware=host, source_sha256=source_hashes(), cuda_training_steps=stepper.counts, failures=failures)


def environment():
    for key, value in dict(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1",
                           HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", MPLBACKEND="Agg").items():
        os.environ.setdefault(key, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--family", choices=FAMILIES, default=SELF)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--stage", choices=("sweep", "full"), default="full")
    parser.add_argument("--allow-remote-gpu", action="store_true")
    parser.add_argument("--preflight", nargs="+", choices=TASKS)
    args = parser.parse_args()
    environment()
    if args.preflight:
        check = preflight(args.preflight, args.allow_remote_gpu)
        write_json(CACHE / ("preflight-5070ti.json" if args.allow_remote_gpu else "preflight-n1x.json"), check)
        return int(bool(check["failures"]))
    if args.task is None:
        parser.error("--task is required to run a cell")
    rates = RATES[args.task]
    rate = args.lr if args.lr is not None else rates[0] if len(rates) == 1 else None
    if rate not in rates:
        parser.error(f"Specify one of the published learning rates {rates}")
    run(cell_for(args.task, args.family, rate, args.stage, args.seed), args.allow_remote_gpu)
    return 0


if __name__ == "__main__":
    sys.exit(main())
