"""C++20 tick equivalence, zero-allocation, and local single-core timing."""
from functools import lru_cache
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
LIMIT = 1e-5
FLAGS = ("-std=c++20", "-O3", "-mcpu=cortex-a76", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror")
WRAPS = "-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=aligned_alloc,--wrap=posix_memalign"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def command(*args):
    return subprocess.check_output([str(arg) for arg in args], text=True).strip()


@lru_cache
def build(cache, width, inner):
    cache.mkdir(parents=True, exist_ok=True)
    exe = cache / f"native-{width}-{inner}"
    command("g++", *FLAGS, f"-DNG_WIDTH={width}", f"-DNG_INNER={inner}", HERE / "native.cpp", WRAPS, "-o", exe)
    return exe


def stress_tape(width):
    x = torch.randn(4096, width, generator=torch.Generator().manual_seed(543))
    x[18:22] = 0
    x[74:77] *= .05
    x[146] *= 20
    x[512:545] = 0
    x[908:925] *= 8
    x[1500:1900] = x[1499]
    cuts = torch.zeros(len(x), dtype=torch.bool)
    cuts[[0, 1, 19, 57, 105, 146, 147, 228, 3072]] = True
    return x, cuts


@torch.inference_mode()
def verify(folder, graph, tapes):
    if platform.machine() != "aarch64" or "wsl2" not in platform.release().lower():
        raise RuntimeError("ARM64 WSL2 is required")
    folder.mkdir(parents=True, exist_ok=True)
    binary = build(folder.parent.parent / "build", graph.width, graph.inner)
    model_path = graph.export_static_binary(folder / "model.ngv4")
    graph.eval().float()
    graph.freeze_sparse_inference()
    cpu = max(os.sched_getaffinity(0))

    def run(mode, *args):
        return command(binary, mode, model_path, cpu, *args)

    measurements = {}
    for name, (values, cuts) in tapes.items():
        tape = folder / f"{name}.input"
        actual = folder / f"{name}.cpp-f32"
        reference = folder / f"{name}.torch-f32"
        encoded = np.empty(len(values), dtype=[("reset", "u1"), ("value", "<f4", graph.width)])
        encoded["reset"] = cuts.numpy()
        encoded["value"] = values.detach().float().cpu().numpy()
        with tape.open("wb") as stream:
            stream.write(len(values).to_bytes(4, "little"))
            stream.write(encoded.tobytes())
        state, expected = None, []
        for x, cut in zip(values.float(), cuts, strict=True):
            y, state = graph.step(x[None], state, cut[None])
            expected.append(y[0])
        expected = torch.stack(expected).numpy().astype("<f4")
        expected.tofile(reference)
        run("replay", tape, actual)
        observed = np.fromfile(actual, dtype="<f4").reshape(expected.shape)
        diff = np.abs(expected - observed)
        finite = bool(np.isfinite(diff).all())
        peak = float(diff.max()) if finite else None
        measurements[name] = dict(ticks=len(values), max_abs_diff=peak, passes=finite and peak < LIMIT,
                                  rms_diff=float(np.sqrt(np.mean(diff.astype("f8") ** 2))) if finite else None,
                                  sha256={p.name: digest(p) for p in (tape, actual, reference)})
    heap = json.loads(run("heap"))
    zero = (heap["positive_new"] == 3 and heap["positive_c"] == 5 and
            heap["ticks_per_api"] == 200_000 and heap["step_new"] == heap["step_c"] == 0)
    samples = folder / "timing-ns.u64"
    latency = json.loads(run("timing", samples))
    if latency["cpu"] != cpu or latency["ticks"] != 10_000 or samples.stat().st_size != 80_000:
        raise ValueError("Inconsistent timing sample count or CPU affinity")
    return dict(passes=zero and all(row["passes"] for row in measurements.values()), limit=LIMIT,
                replays=measurements, allocation=heap, zero_heap_allocation=zero, latency=latency,
                environment=dict(machine=platform.machine(), kernel=platform.release(), compiler=
                                 command("g++", "--version").splitlines()[0], flags=FLAGS, cpu=cpu,
                                 executable_sha256=digest(binary), torch=str(torch.__version__),
                                 runtime_sha256=digest(HERE.parent / "neurograph_rk3588_edge" / "rk3588_runtime.hpp")),
                export=dict(format="NGV4FP32", bytes=model_path.stat().st_size, sha256=digest(model_path),
                            path=model_path.relative_to(ROOT).as_posix()),
                timing_raw=dict(path=samples.relative_to(ROOT).as_posix(), sha256=digest(samples)))
