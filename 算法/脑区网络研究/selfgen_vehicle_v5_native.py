"""Export v5 checkpoints and verify native ARM64 model steps against Torch FP32."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import torch

import selfgen_vehicle_v5_env as env
from selfgen_vehicle_native import (
    EPS, FLAGS, hardware_sensors, numpy_flat, parity_check, tensor_tree_bytes, write_tensors,
)
from selfgen_vehicle_v5_models import Columns, MODELS, Mamba, Transformer
from selfgen_vehicle_v5_study import ROOT, RUN, checkpoint_path, load, require_gate, save_json, sha256


LENGTHS = (160, 256, 384)


@torch.inference_mode()
def trace(seed, split, duration):
    scene = env.sample(1, seed, split=split, duration=duration)
    q = env.reset(scene)
    frames = []
    # Captures the whole physical episode, including the final task choice.
    for t in range(round(1.65 * duration) + 95):
        frames.append(env.observe(q, scene, t)[0])
        q = env.advance(q, env.teacher(q, scene), scene, t)
    return torch.stack(frames), {"low_battery": bool(scene.low[0]), "drag": scene.drag,
                                 "fault": bool(scene.fault[0]), "blackout": duration}


@torch.inference_mode()
def reference(model, frames):
    state = model.initial(frames[:1])
    params = model.prepare()
    result = []
    for x in frames:
        out, state = model(x[None], state, params)
        row = {name: numpy_flat(getattr(out, name)) for name in ("goal", "residual", "aux", "predict")}
        if isinstance(model, Columns):
            row.update(route=numpy_flat(out.route), h=numpy_flat(state[0]))
        elif isinstance(model, Mamba):
            row.update(ssm=numpy_flat(state[1]), conv=numpy_flat(state[0]))
        else:
            row["position"] = numpy_flat(state[0])
            for i, (key, value) in enumerate(state[1:]):
                row[f"key_{i}"] = numpy_flat(key[:, :, -1])
                row[f"value_{i}"] = numpy_flat(value[:, :, -1])
        result.append(row)
    final = {}
    if isinstance(model, Transformer):
        for i, (key, value) in enumerate(state[1:]):
            final[f"key_{i}"] = numpy_flat(key[:, :, -min(len(frames), model.context):])
            final[f"value_{i}"] = numpy_flat(value[:, :, -min(len(frames), model.context):])
    return result, final


def benchmark(label, repeats, cpu=None, pilot=False):
    if platform.machine().lower() not in {"aarch64", "arm64"}:
        raise RuntimeError("Native AArch64 CPU required")
    if not pilot:
        require_gate(label)
    torch.set_num_threads(1)
    cpu = min(os.sched_getaffinity(0)) if cpu is None else cpu
    source = ROOT / "selfgen_vehicle_v5_bench.cpp"
    report = {"platform": platform.platform(), "cpu": cpu, "flags": FLAGS,
              "source_sha256": {name: sha256(ROOT / name) for name in
                                (source.name, "selfgen_vehicle_bench.cpp")},
              "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
              "cpu_info": subprocess.check_output(["lscpu"], text=True),
              "torch": str(torch.__version__), "fp32_limit": EPS,
              "scope": "Offline ARM64 B=1 model recurrence and outputs, without the common servo",
              "hardware_before": hardware_sensors(cpu), "pilot": pilot, "models": {}}
    with tempfile.TemporaryDirectory(prefix="selfgen_vehicle_v5_native_", dir=RUN) as workspace:
        folder = Path(workspace)
        binary = folder / "selfgen_vehicle_v5_bench"
        subprocess.run(["g++", *FLAGS, str(source), "-o", str(binary)], check=True)
        weights, observations, parity = (folder / name for name in ("weights.bin", "obs.bin", "parity.f32"))
        jobs = [(name, seed) for seed in range(1 if pilot else 3) for name in MODELS
                if checkpoint_path(name, seed, label).exists()]
        if not jobs:
            raise RuntimeError(f"No trained checkpoints for {label!r}")
        timing = [(split, duration, seed, *trace(21_313_651 + seed * 67669 + duration, split, duration))
                  for seed in sorted({i for _, i in jobs})
                  for split, duration in (("seen", 160), ("unseen", 256), ("unseen", 384))]
        for name, seed in jobs:
            path = checkpoint_path(name, seed, label)
            model, _ = load(path, "cpu")
            kind = "columns" if isinstance(model, Columns) else "mamba" if isinstance(model, Mamba) else "transformer"
            params = dict(model.state_dict())
            if isinstance(model, Transformer):
                params.update(_heads=model.heads, _context=model.context)
            write_tensors(weights, params)
            rows = []
            for split, duration, trace_seed, frames, metadata in timing:
                if trace_seed != seed:
                    continue
                write_tensors(observations, {"observations": frames})
                expected, final = reference(model, frames)
                cmd = ["taskset", "-c", str(cpu), str(binary), kind, str(weights), str(len(frames)),
                       "6", str(repeats), str(parity), str(observations)]
                result = json.loads(subprocess.check_output(cmd, text=True))
                error = parity_check(parity, expected, final)
                row = {**result, "split": split, "blackout": duration, "parity": error,
                       "max_error": max(error.values()), "metadata": metadata, "sample_n": repeats * len(frames),
                       "trace_sha256": sha256(observations)}
                rows.append(row)
                print(f"{name} s{seed} {split}/{duration}: {row['p50_step_us']:.2f} us; "
                      f"max error {row['max_error']:.2g}", flush=True)
            report["models"][f"{name}_s{seed}"] = {"rows": rows, "checkpoint_sha256": sha256(path),
                "mac_bound": model.macs(), "memory_bytes": tensor_tree_bytes(model.initial(frames[:1]))}
        report["hardware_after"] = hardware_sensors(cpu)
    suffix = "native_pilot" if pilot else "native"
    save_json(RUN / f"selfgen_vehicle_v5_{label}_{suffix}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--label", default="final")
    p.add_argument("--cpu", type=int)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    benchmark(args.label, args.repeats, args.cpu, args.pilot)
