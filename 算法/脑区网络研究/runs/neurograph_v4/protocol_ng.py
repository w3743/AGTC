"""Run a single matched NeuroGraph v4 cell on local WSL2 N1X."""
import argparse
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

from neurograph_model import NeuroGraphBackbone, NeuroGraphPolicy, V3Backbone, macro_residual_decision
from plasticity import SelfOrganizationController
from neurograph_v3 import protocol_ng as ng3
from neurograph_v2 import protocol_ng as archived_recipe
from neurograph_v2.protocol_ng import (
    Cell as V2Cell, CudaTrainingStep, PublicEvaluation, SuiteBackbone, graph_of,
    install_controller, run_lunar, run_public, run_tracking, v3, write_json,
)
from common import trial_lock
from models_v3 import CLEAN, UNIFIED


HERE = Path(__file__).resolve().parent
ROOT = v3.ROOT
CACHE = ROOT / ".cache" / "neurograph_v4"
GATE = HERE / "v4_isolated_gate.json"
TASKS = ("Parity", "A4", "MQAR-256", "SpeechCommands-v2", v3.LUNAR, v3.FORECAST)
SELF, STATIC, NO_FEEDBACK = FAMILIES = tuple(f"NeuroGraphV4-{arm}" for arm in ("SelfOrg", "Static", "NoFeedback"))
RATES = {"Parity": (.001, .003), "A4": (.001, .003), "MQAR-256": (.001,),
         "SpeechCommands-v2": (.001,), v3.LUNAR: (.0003,), v3.FORECAST: (.0001, .0005, .001)}
AXIOM_SUMMARY = v3.HERE / "benchmark_summary.json"
RULES = {"v3": (1, 1), "min_1p5": (3, 2), "min_1p25": (5, 4), "fallback_1p1": (3, 2)}
PREVIOUS_ISOLATION_HARNESSES = (
    {"protocol_ng.py": "bf1e29e06aff6303f07b8117f6f9f8aa80b75e31b54e8fa340aa20a79c72ed0b",
     "isolated_gate.py": "f7e5ca461194beacd596f915567d17ca44b635fedf4b09d46fffaeb692bcc9a7"},
    {"protocol_ng.py": "476b928d3923ded9fa7a0b3cc359b908347853276ccafac0ea3850212c2a34c8",
     "isolated_gate.py": "210a2c38757ee72f37b7529a2cc482074c7e66422c03f5b79ba9026bd0df2986"},
    {"protocol_ng.py": "bc5a50a66886c6c64cda5f11c172a93f50333deaf78c8eda67eb47fac2d697d0",
     "isolated_gate.py": "3d48d17126aa2e45b71ffc533df5609f44f2c7516cd893b55bab4835885d30f3"},
    {"protocol_ng.py": "3fba0cb1a669f51e0ef0e1feda7c1b7aa779b09f24d066a3967b61a26ba0303d",
     "isolated_gate.py": "9d59c5f1c725107d137846a3fa38951e1caf8d6af03a9ab15352e25e38a9713e"},
)
PREVIOUS_BENCHMARK_HARNESS = PREVIOUS_ISOLATION_HARNESSES[-1] | {
    "run_ng.py": "185bc7d6e05bac205bd390a8ab11d42d175e72370198aed1b43092867c043dbc",
}


def make_model(task, family, width, inner, homogeneous=False, *, cross_stream=None, legacy=False):
    if family not in FAMILIES or task not in TASKS:
        raise ValueError(f"Unknown NeuroGraph v4 cell {task}/{family}")
    config = v3.TASKS[task]
    slots = (4, 3) if config.target <= 80_000 else (6, 3) if config.target <= 250_000 else (6, 4)
    options = dict(feedback=family != NO_FEEDBACK, homogeneous=homogeneous)
    if legacy:
        core = V3Backbone(width, config.heads, inner, *slots, **options)
    else:
        if cross_stream is None:
            cross_stream = decision()["cross_stream"]
        core = NeuroGraphBackbone(width, config.heads, inner, *slots, **options, cross_stream=cross_stream)
    if task == v3.LUNAR:
        return NeuroGraphPolicy(config.inputs, config.outputs, core)
    model = v3.public.make_model(config, "AxiomNet", width)
    model.backbone = SuiteBackbone(core)
    return model


@lru_cache(maxsize=1)
def decision():
    if not GATE.is_file():
        raise RuntimeError("Run the N1X isolated hypotheses before choosing v4 settings")
    evidence = v3.read(GATE)
    if (evidence["status"] != "complete" or not compatible_isolation_sources(evidence["source_sha256"])
            or evidence.get("gpu_identity") != gpu_identity()):
        raise RuntimeError("The N1X isolated gate has not completed on these sources")
    selected = evidence["decision"]
    if selected["allocation_rule"] not in RULES or selected["cross_stream"] is not True:
        raise RuntimeError("Invalid isolated decision")
    if any(tuple(selected["allocations"][task]) != allocation(task, selected["allocation_rule"]) for task in TASKS):
        raise RuntimeError("Locked allocations disagree with the universal rule")
    return selected


@lru_cache
def allocation(task, rule, homogeneous=False):
    config = v3.TASKS[task]
    counts = (config.target, *(v3.configuration(task, family)[-1] for family in (CLEAN, UNIFIED)))
    lower = (max(counts) * 10 + 10) // 11
    upper = min(counts) * 11 // 10
    stride = math.lcm(config.heads, 8)
    numerator, denominator = RULES[rule]

    def candidates(minimum, maximum, ratio):
        choices = []
        with torch.device("meta"):
            for width in range(maximum // stride * stride, minimum - 1, -stride):
                base, second = (
                    sum(p.numel() for p in make_model(task, SELF, width, inner, homogeneous,
                                                       cross_stream=True).parameters())
                    for inner in (width, width + 8)
                )
                increment = second - base
                num, den = ratio
                first = max(0, (lower - base + increment - 1) // increment,
                            (width * (num - den) + 8 * den - 1) // (8 * den))
                last = min(3 * width // 8, (upper - base) // increment)
                choices.extend((width, width + 8 * i, base + i * increment) for i in range(first, last + 1))
        return choices

    choices = candidates(32, 192, (numerator, denominator))
    if rule == "fallback_1p1" and not any(w >= 64 for w, _, _ in choices):
        choices = candidates(64, 192, (11, 10)) or choices
    if not choices:
        raise ValueError(f"No 8-aligned NeuroGraph v4 configuration matches {task}: {counts}")
    if rule == "v3":
        result = min(choices, key=lambda row: (-row[0], abs(row[2] - config.target), row[1]))
        if result != ng3.configuration(task, homogeneous):
            raise RuntimeError(f"Control allocation differs from v3 for {task}")
        return result
    # Width dominates. For a fixed width, absolute distance to 2*width
    # also orders the ratio by closeness to 2.0.
    return min(choices, key=lambda row: (-row[0], abs(row[1] - 2 * row[0]), abs(row[2] - config.target), row[1]))


def configuration(task, homogeneous=False):
    return allocation(task, decision()["allocation_rule"], homogeneous)


@dataclass(frozen=True)
class Cell(V2Cell):
    override: tuple[int, int, int] | None = None
    cross_stream: bool | None = None
    probe: str | None = None
    legacy: bool = False

    @property
    def adaptive(self):
        return self.family != STATIC

    def shape(self):
        return self.override if self.override is not None else configuration(self.task, self.homogeneous)

    def make(self, width=None):
        selected, inner, _ = self.shape()
        return make_model(self.task, self.family, selected if width is None else width, inner, self.homogeneous,
                          cross_stream=self.cross_stream, legacy=self.legacy)


def cell_for(task, family, lr, stage="full", seed=0):
    path = CACHE / "pilot" / task / family / stage / f"s{seed}-{lr:g}"
    return Cell(task, family, seed, lr, stage, path)


def pilot(task):
    stage = "sweep" if task == v3.FORECAST else "full"
    return [cell_for(task, SELF, rate, stage) for rate in RATES[task]]


def selection(task):
    cells = pilot(task)
    candidates = [record(cell) for cell in cells]
    failures = [failed_lr_trial(cell) for cell, row in zip(cells, candidates, strict=True) if row is None]
    if any(failure is None for failure in failures):
        return None
    candidates = [row for row in candidates if row is not None]
    if not candidates:
        return None
    if len(cells) == 1:
        return dict(lr=candidates[0]["lr"], criterion="fixed published LR", trials=[candidates[0]["lr"]])
    metric, sign = ("mse", 1) if task == v3.FORECAST else ("accuracy", -1)
    best = min(candidates, key=lambda row: (sign * row["validation"][metric], row["lr"]))
    # A missing score can be resolved only if a completed candidate already
    # attains the metric bound and wins every possible tie with a failed LR.
    if failures and (metric != "accuracy" or best["validation"][metric] != 1.
                     or any(row["lr"] < best["lr"] for row in failures)):
        return None
    trials = [dict(lr=row["lr"], validation=row["validation"], stage=row["stage"]) for row in candidates]
    return dict(lr=best["lr"], criterion=f"{'minimize' if sign == 1 else 'maximize'} validation {metric}",
                trials=sorted(trials + failures, key=lambda row: row["lr"]))


def isolation_paths():
    return ng3.source_paths() + [HERE / name for name in ("neurograph_model.py", "plasticity.py", "protocol_ng.py",
                                                         "isolated_gate.py", "local.sh")]


def source_paths():
    return isolation_paths() + [HERE / "run_ng.py", GATE]


def hashes(paths):
    return {path.relative_to(ROOT).as_posix(): v3.digest(path) for path in paths}


@lru_cache(maxsize=1)
def isolation_hashes():
    return hashes(isolation_paths())


def compatible_isolation_sources(sources):
    current = isolation_hashes()
    # Earlier harnesses used the same models, training recipes and lifecycle.
    return sources == current or any(sources == current | {
        (HERE / name).relative_to(ROOT).as_posix(): sha for name, sha in previous.items()
    } for previous in PREVIOUS_ISOLATION_HARNESSES)


@lru_cache(maxsize=1)
def source_hashes():
    decision()
    return hashes(source_paths())


def compatible_sources(sources):
    current = source_hashes()
    previous = {(HERE / name).relative_to(ROOT).as_posix(): sha
                for name, sha in PREVIOUS_BENCHMARK_HARNESS.items()}
    # Only scheduling and audit handling changed. All training and model
    # dependencies and the locked gate artifact must still match byte for byte.
    return sources == current or sources == current | previous


def verification_hashes():
    paths = (HERE / "verify_ng.py", HERE.parent / "neurograph_v3" / "verify_ng.py",
             HERE.parent / "neurograph_v2" / "verify_ng.py", v3.PUBLIC / "data_provenance.json")
    return source_hashes() | hashes(paths)


gpu_sample = ng3.gpu_sample
utc = ng3.utc
task_data = ng3.task_data


@lru_cache(maxsize=1)
def gpu_identity():
    if platform.system() != "Linux" or "microsoft-standard-wsl2" not in platform.release().lower():
        raise RuntimeError("NeuroGraph v4 requires local WSL2")
    query = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,pci.bus_id", "--format=csv,noheader"],
        encoding="utf-8",
    ).splitlines()
    if len(query) != 1:
        raise RuntimeError("NeuroGraph v4 requires exactly one local GPU")
    name, uuid, bus = (part.strip() for part in query[0].split(","))
    if not name.startswith("NVIDIA RTX Spark N1X") or not uuid.startswith("GPU-") or not bus:
        raise RuntimeError(f"Unexpected local GPU identity: {query[0]}")
    return dict(name=name, uuid=uuid, pci_bus_id=bus)


@lru_cache(maxsize=1)
def hardware():
    identity = gpu_identity()
    host = ng3.hardware()
    if torch.cuda.device_count() != 1 or host["gpu_name"] != identity["name"]:
        raise RuntimeError("The CUDA device does not match the local N1X")
    return host


def spec(cell):
    width, inner, total = cell.shape()
    cross = decision()["cross_stream"] if cell.cross_stream is None else cell.cross_stream
    return dict(task=cell.task, family=cell.family, seed=cell.seed, lr=cell.lr, stage=cell.stage,
                source_sha256=isolation_hashes() if cell.probe else source_hashes(),
                probe=cell.probe, legacy=cell.legacy, macro_residual=macro_residual_decision(),
                cross_stream=cross, width=width, inner=inner, parameters=total)


def record(cell):
    path = cell.path / "result.json"
    if not path.exists():
        return None
    row = v3.read(path)
    expected = spec(cell)
    expected.pop("source_sha256")
    valid_sources = (compatible_isolation_sources(row.get("source_sha256")) if cell.probe
                     else compatible_sources(row.get("source_sha256")))
    if not valid_sources or any(row.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Stale cell record at {path}")
    identity = row.get("gpu_identity")
    if row["hardware"] != hardware() or ((identity is not None or cell.probe is None) and identity != gpu_identity()):
        raise RuntimeError(f"Cell hardware or environment differs from local N1X at {path}")
    if cell.adaptive and not (cell.path / "plasticity.json").is_file():
        raise RuntimeError(f"Missing plasticity evidence at {path}")
    return row


def failed_lr_trial(cell):
    path = cell.path / "trial_failure.json"
    if not path.is_file():
        return None
    row = v3.read(path)
    expected = spec(cell)
    expected.pop("source_sha256")
    if (row["status"] != "repeated_cuda_assert" or not compatible_sources(row["source_sha256"])
            or any(row.get(key) != value for key, value in expected.items())
            or row["hardware"] != hardware() or row["gpu_identity"] != gpu_identity()
            or row["checkpoint_sha256"] != v3.digest(cell.path / "resume.pt")):
        raise RuntimeError(f"Invalid failed LR trial evidence at {path}")
    for log in row["logs"]:
        if log["sha256"] != v3.digest(ROOT / log["path"]):
            raise RuntimeError(f"Failed LR trial log changed at {path}")
    return dict(lr=cell.lr, stage=cell.stage, status=row["status"], validation=None,
                evidence=dict(path=path.relative_to(ROOT).as_posix(), sha256=v3.digest(path)))


write_archived_artifact = ng3.write_archived_artifact


def run(cell):
    confirmation = cell.probe is None and cell.seed in (1, 2)
    if confirmation and (cell.family != SELF or cell.stage != "full"):
        raise ValueError("Confirmation cells require SelfOrg and the full training budget")
    if cell.probe is None:
        from run_ng import verified
        verified()
    with trial_lock(CACHE / "gpu_cell"), trial_lock(cell.path):
        host = hardware()
        if record(cell) is not None:
            return
        expected = dict(spec(cell), hardware=host, data=task_data(cell.task))
        if cell.probe is None:
            expected["gpu_identity"] = gpu_identity()
        stamp = cell.path / "sources.json"
        resumed = {}
        if stamp.exists():
            stamped = v3.read(stamp)
            same_sources = (compatible_isolation_sources(stamped.get("source_sha256")) if cell.probe
                            else compatible_sources(stamped.get("source_sha256")))
            if not same_sources or any(stamped.get(key) != value for key, value in expected.items()
                                       if key != "source_sha256"):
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
        recipe = run_tracking if cell.task in v3.TRACKING else run_lunar if cell.task == v3.LUNAR else run_public
        with (patch.object(archived_recipe, "write_json", write_archived_artifact),
              patch.object(archived_recipe, "SelfOrganizationController", SelfOrganizationController)):
            result = recipe(cell)
        width, inner, total = cell.shape()
        if result["parameters"] != total or result["width"] != width or (cell.stage == "full" and "test" not in result):
            raise RuntimeError(f"Cell produced incomplete metrics or changed parameter allocation: {cell}")
        write_json(cell.path / "result.json", dict(result | expected, **resumed, gpu_identity=gpu_identity(),
                                                   start_utc=started, end_utc=utc(),
                                                   gpu_before=before, gpu_after=gpu_sample()))
        print(f"{utc()} COMPLETED {cell.task} {cell.family} s{cell.seed} {cell.stage} lr={cell.lr:g}", flush=True)


def preflight(tasks):
    from train import open_data
    host = hardware()
    print(host, flush=True)
    torch.manual_seed(0)
    graph = NeuroGraphBackbone(24, 4, 32, cross_stream=decision()["cross_stream"]).cuda()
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
    parser.add_argument("--preflight", nargs="+", choices=TASKS)
    args = parser.parse_args()
    environment()
    if args.preflight:
        with trial_lock(CACHE / "gpu_cell"):
            check = preflight(args.preflight)
        write_json(CACHE / "preflight-n1x.json", check)
        return int(bool(check["failures"]))
    if args.task is None:
        parser.error("--task is required to run a cell")
    rates = RATES[args.task]
    rate = args.lr if args.lr is not None else rates[0] if len(rates) == 1 else None
    if rate not in rates:
        parser.error(f"Specify one of the published learning rates {rates}")
    run(cell_for(args.task, args.family, rate, args.stage, args.seed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
