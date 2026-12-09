"""Benchmark the actual NeuroField v6 and OrthoBench backbones on the local N1X.

Run from 算法/脑区网络研究 in WSL2:
  /root/.cache/agtc-neurofield-v2/venv/bin/python -B -u -m runs.neurofield_v6.bench_scale
"""

import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from itertools import cycle
from pathlib import Path

import torch
import triton

from ortho_bench import sota_baselines_v2 as sota
from runs.neurofield_v6.model import NeuroFieldV6


ROOT = Path(__file__).resolve().parents[4]
OUTPUT = ROOT / ".cache" / "neurofield_v6" / "scale_bench.json"
NEUROFIELD = "NeuroField v6"
FAMILIES = (NEUROFIELD, *sota.BLOCKS)
# At each tier all families get the same width, depth, head count and input.
TIERS = ((300_000, 80, 4), (3_000_000, 256, 8), (15_000_000, 576, 18), (30_000_000, 768, 24))
LENGTHS = (256, 512, 1024, 2048, 4096)
SHARED_TIER = 3_000_000
SHARED_LENGTH = 512
DEPTH = 4
COLUMNS = 4
BATCH = 1
WARMUPS = 2
REPEATS = 5
DECODE_TICKS = 64
SEED = 20261205
DEVICE = torch.device("cuda", 0)
GPU_FIELDS = (
    "name", "uuid", "pci.bus_id", "driver_version", "temperature.gpu",
    "clocks.current.graphics", "clocks.current.sm", "clocks.current.memory",
    "pstate", "power.draw", "utilization.gpu", "memory.used",
)


def build(family, config, context):
    if family == NEUROFIELD:
        return NeuroFieldV6(config.width, config.inner, config.depth, COLUMNS, config.heads)
    # SequenceAdapter constructs the real sota.BLOCKS and handles their state layouts.
    return sota.SequenceAdapter(family, config, context)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def fit_config(family, tier):
    target, width, heads = tier
    # Mamba2 partitions its inner width into heads. Other inner widths can use 8-alignment.
    alignment = math.lcm(8, heads) if family == "Mamba2" else 8
    config = sota.Config(width, DEPTH, alignment, heads)
    with torch.device("meta"):
        first = count_parameters(build(family, config, 1))
        second = count_parameters(build(family, config._replace(inner=2 * alignment), 1))
        # With width, heads and depth fixed, parameter count is affine in inner width.
        units = max(1, 1 + round((target - first) / (second - first)))
        config = config._replace(inner=units * alignment)
        count = count_parameters(build(family, config, 1))
    if abs(count - target) > target / 10:
        raise ValueError(f"{family} at {target:,}: {count:,} lies outside the ±10% budget")
    return config, count


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def gpu_sample(uuid):
    output = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-gpu=" + ",".join(GPU_FIELDS),
         "--format=csv,noheader,nounits"],
        encoding="utf-8", timeout=10,
    )
    values, = csv.reader(output.splitlines(), skipinitialspace=True)
    row = dict(zip(GPU_FIELDS, values, strict=True))
    for key in GPU_FIELDS[4:]:
        if key != "pstate":
            row[key] = None if row[key] in {"[N/A]", "[Not Supported]"} else float(row[key])
    return {"utc": utc_now(), **row}


def runtime():
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Expected one visible CUDA GPU with native BF16 support")
    gpu = torch.cuda.get_device_properties(DEVICE)
    if "N1X" not in gpu.name:
        raise RuntimeError(f"Expected the local N1X, got {gpu.name}")
    uuid = f"GPU-{gpu.uuid}"
    before = gpu_sample(uuid)
    return {
        "started_utc": before["utc"], "hostname": platform.node(), "platform": platform.platform(),
        "python": sys.version, "torch": torch.__version__, "triton": triton.__version__,
        "cuda": torch.version.cuda, "cuda_capability": [gpu.major, gpu.minor],
        "cuda_multiprocessors": gpu.multi_processor_count, "cuda_total_memory_bytes": gpu.total_memory,
        "cpu_threads": torch.get_num_threads(), "cpu_interop_threads": torch.get_num_interop_threads(),
        "cpu_affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "pytorch_matmul_fp32_precision": torch.get_float32_matmul_precision(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "git_head": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], encoding="utf-8", timeout=10
        ).strip(),
        "sources_sha256": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(__file__).with_name("model.py"),
                         Path(__file__).with_name("triton_scan.py"), Path(sota.__file__))
        },
    }, uuid, before


def clean_cuda():
    torch.cuda.synchronize(DEVICE)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(DEVICE)


def timed(work, tokens, prepare):
    samples = []
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(REPEATS):
        prepare()
        torch.cuda.synchronize(DEVICE)
        torch.cuda.reset_peak_memory_stats(DEVICE)
        started = time.perf_counter()
        begin.record()
        result = work()
        end.record()
        end.synchronize()
        wall_ms = (time.perf_counter() - started) * 1000
        samples.append({
            "cuda_ms": begin.elapsed_time(end),
            "wall_ms": wall_ms,
            "peak_mib": torch.cuda.max_memory_allocated(DEVICE) / 2**20,
        })
        del result
    median_ms = statistics.median(sample["cuda_ms"] for sample in samples)
    return {
        "oom": False, "tokens_per_sample": tokens, "tokens_per_second": tokens * 1000 / median_ms,
        "cuda_median_ms": median_ms,
        "wall_median_ms": statistics.median(sample["wall_ms"] for sample in samples),
        "peak_allocated_mib": max(sample["peak_mib"] for sample in samples), "samples": samples,
    }


def train(model, inputs, target):
    model.train()

    def prepare():
        model.zero_grad(set_to_none=True)

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(inputs)[0]
            loss = (output.float() - target).square().mean()
        loss.backward()
        return loss.detach()

    for _ in range(WARMUPS):
        prepare()
        loss = step()
    if not torch.isfinite(loss).item():
        raise ValueError("Nonfinite training loss")
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all().item():
            raise ValueError(f"Missing or nonfinite gradient in {name}")
    return timed(step, inputs.shape[0] * inputs.shape[1], prepare)


@torch.inference_mode()
def decode(model, prompt, ticks):
    model.eval()
    state = None

    def prepare():
        nonlocal state
        state = model(prompt)[1]

    def step():
        nonlocal state
        for tick in ticks:
            output, state = model(tick, state)[:2]
        # Drop the decode state before the next prefill or trial.
        state = None
        return output

    # Keep mixed-precision weight casts warm across prefill and decode.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(WARMUPS):
            prepare()
            output = step()
        if not torch.isfinite(output).all().item():
            raise ValueError("Nonfinite decode output")
        del output
        return timed(step, prompt.shape[0] * len(ticks), prepare)


def run_phase(work, *args):
    clean_cuda()
    try:
        return work(*args)
    except torch.cuda.OutOfMemoryError as error:
        return {"oom": True, "error": str(error),
                "peak_allocated_mib": torch.cuda.max_memory_allocated(DEVICE) / 2**20}


def measure(family, config, count, steps):
    clean_cuda()
    torch.manual_seed(SEED)
    model = build(family, config, steps + DECODE_TICKS).to(DEVICE)
    actual = count_parameters(model)
    if actual != count:
        raise ValueError(f"{family}: CUDA parameter count {actual} differs from meta count {count}")
    generator = torch.Generator(device=DEVICE).manual_seed(SEED)
    inputs = torch.randn((BATCH, steps + DECODE_TICKS, config.width),
                         device=DEVICE, generator=generator)
    prompt = inputs[:, :steps]
    target = torch.randn(prompt.shape, device=DEVICE, generator=generator)
    train_result = run_phase(train, model, prompt, target)
    model.zero_grad(set_to_none=True)
    del target
    decode_result = run_phase(decode, model, prompt, inputs[:, steps:].unbind(1))
    return {
        "params": actual, "train": train_result, "decode": decode_result,
        "oom": train_result["oom"] or decode_result["oom"],
    }


def write_report(report):
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if len(encoded.encode("utf-8")) >= 500_000:
        raise ValueError("Scale report must be smaller than 500 KB")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=OUTPUT.parent,
            prefix="scale_bench.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(encoded)
        temporary.replace(OUTPUT)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def display(phase):
    peak = phase["peak_allocated_mib"]
    if phase["oom"]:
        return f"OOM at {peak:,.1f} MiB allocated"
    return f'{phase["tokens_per_second"]:,.1f} tok/s, {peak:,.1f} MiB'


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    started = time.perf_counter()
    host, uuid, before = runtime()
    report = {
        "complete": False, "runtime": host, "gpu_before": before, "gpu_after": None,
        "protocol": {
            "families": FAMILIES, "batch": BATCH, "seed": SEED,
            "lengths": LENGTHS, "length_axis_target_params": SHARED_TIER,
            "target_parameter_tiers": [tier[0] for tier in TIERS],
            "parameter_axis_length": SHARED_LENGTH, "warmups": WARMUPS, "repeats": REPEATS,
            "decode_ticks": DECODE_TICKS, "input_dtype": "float32",
            "precision": "BF16 CUDA autocast, FP32 parameters",
            "inputs": "Seeded synthetic backbone activations, identical across families for each tier/length",
            "training": "Fresh state, mean square loss to the same seeded targets, forward and parameter "
                        "backward without optimizer; peak includes model, inputs, activations and gradients",
            "decode": "Single-token stateful backbone calls after prefill of T tokens, context T+64, "
                      "no vocab head or sampling; prefill excluded from timing, cached state included in peak",
            "timing": "CUDA event median; raw CUDA and synchronized wall samples; peak is maximum "
                      "torch.cuda.max_memory_allocated over measured repeats, in MiB",
            "execution": "Eager model calls, native NeuroField Triton and native OrthoBench PyTorch "
                         "implementations (RoPE uses PyTorch SDPA dispatcher); no CUDA Graph or torch.compile",
            "gpu_sample_units": {"temperature.gpu": "C", "clocks.current.*": "MHz",
                                 "power.draw": "W", "utilization.gpu": "%", "memory.used": "MiB"},
        },
        "expected_rows": len(FAMILIES) * (len(LENGTHS) + len(TIERS) - 1), "rows": [],
    }
    # Rotate family order across cases to limit consistent position effects from GPU warming.
    family_order = cycle(FAMILIES)
    cases = [(tier, steps) for tier in TIERS
             for steps in (LENGTHS if tier[0] == SHARED_TIER else (SHARED_LENGTH,))]
    for tier, steps in cases:
        first = FAMILIES.index(next(family_order))
        for family in FAMILIES[first:] + FAMILIES[:first]:
            target, _, _ = tier
            config, count = fit_config(family, tier)
            print(f"{family:16} budget={target:>10,} T={steps:>4} params={count:>10,} "
                  f"width={config.width} inner={config.inner} heads={config.heads}", flush=True)
            row = {"family": family, "target_params": target, "sequence_length": steps,
                   "axes": [axis for axis, included in (("A", target == SHARED_TIER),
                                                        ("B", steps == SHARED_LENGTH)) if included],
                   "config": {**config._asdict(), "columns": COLUMNS if family == NEUROFIELD else None},
                   "gpu_before": gpu_sample(uuid)}
            trial_start = time.perf_counter()
            row.update(measure(family, config, count, steps))
            row.update(elapsed_seconds=time.perf_counter() - trial_start, gpu_after=gpu_sample(uuid))
            report["rows"].append(row)
            write_report(report)
            print(f'  train {display(row["train"])} | decode {display(row["decode"])} '
                  f'({row["elapsed_seconds"]:.1f}s)', flush=True)
    clean_cuda()
    report["gpu_after"] = gpu_sample(uuid)
    host.update(finished_utc=report["gpu_after"]["utc"], seconds=time.perf_counter() - started)
    report["complete"] = len(report["rows"]) == report["expected_rows"]
    write_report(report)
    print(f"Saved {len(report['rows'])} cases to {OUTPUT} ({OUTPUT.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
