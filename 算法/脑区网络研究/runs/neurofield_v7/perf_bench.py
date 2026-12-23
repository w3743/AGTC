"""Single-device latency, throughput, state-size, and peak-VRAM benchmark.

Compares NeuroField v7.20, NeuroField v6, GatedDeltaNet, and RoPE-Transformer at matched
4-layer, ~300k-parameter W=64 configurations on whichever single GPU runs this script.
Never mix results across different physical GPUs.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
from statistics import mean, median
import subprocess
import sys

import torch

HERE = Path(__file__).resolve().parent
RESEARCH_ROOT = HERE.parents[1]
if str(RESEARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(RESEARCH_ROOT))

if platform.system() == "Windows":
    try:
        torch._inductor.config.use_static_cuda_launcher = False
    except Exception:
        pass

from ortho_bench.sota_baselines_v2 import Config, SequenceAdapter as SotaAdapter  # noqa: E402
from runs.neurofield_v6.model import NeuroFieldV6  # noqa: E402
from runs.neurofield_v7.backbone import NeuroFieldV7Backbone  # noqa: E402


WIDTH = 64
LAYERS = 4
HEADS = 4
TARGET_PARAMS = 300_000
CONTEXT_MAX = 2048
FAMILIES = ("NeuroField v7.30", "NeuroField v7.20", "NeuroField v6", "GatedDeltaNet", "RoPE-Transformer")


def gpu_snapshot() -> dict:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,pci.bus_id,driver_version,temperature.gpu,clocks.current.sm,power.draw",
            "--format=csv,noheader",
        ],
        encoding="utf-8",
    ).splitlines()[0]
    parts = [p.strip() for p in raw.split(",")]
    return dict(
        name=parts[0],
        uuid=parts[1],
        pci_bus_id=parts[2],
        driver_version=parts[3],
        temperature_c=parts[4],
        sm_clock=parts[5],
        power_draw=parts[6],
    )


def _make_raw(family: str, inner: int, context: int) -> torch.nn.Module:
    if family in ("NeuroField v7.30", "NeuroField v7.20"):
        return NeuroFieldV7Backbone(
            width=WIDTH,
            inner=inner,
            layers=LAYERS,
            heads=1,
            assoc_heads=4,
            d_h=16,
            a_lanes=2,
            b_a=4 if family == "NeuroField v7.30" else 2,
            m_a=4,
            k_props=1,
            route="K",
            mode="S",
            tau=0.25,
            c_a=4.0,
            tau_route=0.75,
            tau_gate=1.0,
            sinkhorn_iters=6,
            eta_init_bias=-1.5,
        )
    if family == "NeuroField v6":
        return NeuroFieldV6(WIDTH, inner, layers=LAYERS, columns=4, heads=HEADS)
    if family in ("GatedDeltaNet", "RoPE-Transformer"):
        return SotaAdapter(family, Config(WIDTH, LAYERS, inner, HEADS), context=context)
    raise ValueError(f"Unknown family: {family}")


def choose_inner(family: str) -> tuple[int, int]:
    best = None
    with torch.device("meta"):
        for inner in range(16, 420):
            m = _make_raw(family, inner, CONTEXT_MAX)
            n = sum(p.numel() for p in m.parameters())
            err = abs(n - TARGET_PARAMS)
            if best is None or err < best[0]:
                best = (err, inner, n)
    _, inner, n = best
    return inner, n


def state_bytes_per_sample(model: torch.nn.Module, family: str) -> tuple[int, dict]:
    st = model.initial(1, "cuda")
    if family in ("NeuroField v7.30", "NeuroField v7.20"):
        names = ("C", "E", "G", "M_assoc", "conv_tail")
    elif family == "NeuroField v6":
        names = ("memory", "hidden", "spin", "conv_tail", "slow_memory")
    else:
        names = tuple(f"state_{i}" for i in range(len(st)))
    breakdown = {name: int(t.numel() * t.element_size()) for name, t in zip(names, st)}
    return sum(breakdown.values()), breakdown


def percentile(sorted_vals: list[float], q: float) -> float:
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals)) - 1)))
    return sorted_vals[idx]


import math  # noqa: E402


@torch.inference_mode()
def bench_forward(fn, warmup: int, iters: int) -> dict[str, float]:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
        for beg, end in events:
            beg.record()
            fn()
            end.record()
    torch.cuda.synchronize()
    times_ms = sorted(beg.elapsed_time(end) for beg, end in events)
    return dict(
        mean_ms=float(mean(times_ms)),
        median_ms=float(median(times_ms)),
        p95_ms=float(percentile(times_ms, 0.95)),
        p99_ms=float(percentile(times_ms, 0.99)),
        min_ms=float(times_ms[0]),
        max_ms=float(times_ms[-1]),
        peak_cuda_allocated_mib=float(torch.cuda.max_memory_allocated() / (1024.0 ** 2)),
    )


def profile_family(family: str) -> dict:
    inner, n_params = choose_inner(family)
    model = _make_raw(family, inner, CONTEXT_MAX).cuda().eval()
    total_state_b, state_breakdown = state_bytes_per_sample(model, family)

    # 1. Single-tick streaming (B=1, T=1)
    x_tick = torch.randn((1, 1, WIDTH), device="cuda", dtype=torch.bfloat16)
    st_tick = model.initial(1, "cuda")
    if family in ("NeuroField v7.30", "NeuroField v7.20", "NeuroField v6"):
        rst_tick = torch.zeros((1, 1), device="cuda", dtype=torch.bool)
        def step_tick():
            return model(x_tick, st_tick, rst_tick)
    elif family == "RoPE-Transformer":
        st_tick = tuple(t.bfloat16() if t.is_floating_point() else t for t in st_tick)
        def step_tick():
            return model(x_tick, st_tick)
    else:
        st_tick = tuple(t.bfloat16() if t.is_floating_point() else t for t in st_tick)
        def step_tick():
            return model(x_tick, st_tick)

    tick_res = bench_forward(step_tick, warmup=40, iters=250)
    tick_res["ticks_per_sec"] = 1000.0 / tick_res["median_ms"]

    # 1b. Single-tick streaming with CUDA Graph capture/replay (B=1, T=1)
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(10):
                step_tick()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _cg_out = step_tick()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            cg_events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(250)]
            for beg, end in cg_events:
                beg.record()
                graph.replay()
                end.record()
            torch.cuda.synchronize()
        cg_ms = sorted(beg.elapsed_time(end) for beg, end in cg_events)
        tick_cg_res = dict(
            mean_ms=float(mean(cg_ms)),
            median_ms=float(median(cg_ms)),
            p95_ms=float(percentile(cg_ms, 0.95)),
            p99_ms=float(percentile(cg_ms, 0.99)),
            min_ms=float(cg_ms[0]),
            max_ms=float(cg_ms[-1]),
            peak_cuda_allocated_mib=float(torch.cuda.max_memory_allocated() / (1024.0 ** 2)),
            ticks_per_sec=1000.0 / float(median(cg_ms)),
        )
    except Exception as exc:
        tick_cg_res = dict(cudagraph_error=str(exc))

    # 2. Streaming training/prefill chunk (B=16, T=256)
    x_chunk = torch.randn((16, 256, WIDTH), device="cuda", dtype=torch.bfloat16)
    rst_chunk = torch.zeros((16, 256), device="cuda", dtype=torch.bool)
    if family in ("NeuroField v7.30", "NeuroField v7.20", "NeuroField v6"):
        st_chunk = model.initial(16, "cuda")
        def step_chunk():
            return model(x_chunk, st_chunk, rst_chunk)
    elif family == "RoPE-Transformer":
        def step_chunk():
            return model(x_chunk, None, None)
    else:
        st_chunk = tuple(t.bfloat16() if t.is_floating_point() else t for t in model.initial(16, "cuda"))
        def step_chunk():
            return model(x_chunk, st_chunk, rst_chunk)

    chunk_res = bench_forward(step_chunk, warmup=20, iters=100)
    chunk_res["tokens_per_sec"] = (16 * 256) * 1000.0 / chunk_res["median_ms"]

    # 3. Context-length scaling (B=1, T in {64, 256, 1024, 2048})
    scaling = {}
    for T in (64, 256, 1024, 2048):
        xs = torch.randn((1, T, WIDTH), device="cuda", dtype=torch.bfloat16)
        rs = torch.zeros((1, T), device="cuda", dtype=torch.bool)
        if family in ("NeuroField v7.30", "NeuroField v7.20", "NeuroField v6"):
            st_s = model.initial(1, "cuda")
            def step_s(xs=xs, st_s=st_s, rs=rs):
                return model(xs, st_s, rs)
        elif family == "RoPE-Transformer":
            def step_s(xs=xs):
                return model(xs, None, None)
        else:
            st_s = tuple(t.bfloat16() if t.is_floating_point() else t for t in model.initial(1, "cuda"))
            def step_s(xs=xs, st_s=st_s, rs=rs):
                return model(xs, st_s, rs)
        s_res = bench_forward(step_s, warmup=8, iters=30)
        s_res["tokens_per_sec"] = T * 1000.0 / s_res["median_ms"]
        scaling[str(T)] = s_res

    cg_str = f" | cg_tick={tick_cg_res['median_ms']:.3f}ms ({tick_cg_res['ticks_per_sec']:.0f}/s)" if "median_ms" in tick_cg_res else ""
    print(
        f"{family:<18} | params={n_params:,} | state={total_state_b:,}B | "
        f"tick={tick_res['median_ms']:.3f}ms ({tick_res['ticks_per_sec']:.0f}/s){cg_str} | "
        f"chunk(16x256)={chunk_res['median_ms']:.2f}ms ({chunk_res['tokens_per_sec']:,.0f} tok/s)",
        flush=True,
    )
    return dict(
        family=family,
        width=WIDTH,
        layers=LAYERS,
        inner=inner,
        parameters=n_params,
        state_bytes_total=total_state_b,
        state_bytes_per_layer=total_state_b // LAYERS,
        state_breakdown_bytes=state_breakdown,
        tick_b1_t1=tick_res,
        tick_b1_t1_cudagraph=tick_cg_res,
        chunk_b16_t256=chunk_res,
        context_scaling_b1=scaling,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    torch.set_float32_matmul_precision("highest")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    before = gpu_snapshot()
    env = dict(
        os=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(0),
    )
    results = [profile_family(fam) for fam in FAMILIES]
    after = gpu_snapshot()

    payload = dict(
        environment=env,
        gpu_before=before,
        gpu_after=after,
        target_params=TARGET_PARAMS,
        models=results,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WROTE:", args.out, flush=True)


if __name__ == "__main__":
    main()
