"""Serial CUDA training and checkpointing for the six predefined arms."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from selfgen_memory_v2_core import (
    ARMS, CONDITIONS, GROW_EVENTS, Microcolumns, build, domain_seed, episode, grow_count,
)

SEEDS = (0, 1, 2)
STEPS = 768
BATCH = 24
RATE = .003
CURVE_EVERY = 64
DEVICE = "cuda"


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
    temp.replace(path)


def smi(*args):
    run = subprocess.run(["nvidia-smi", *args], capture_output=True, check=True)
    return run.stdout.decode("utf-8", errors="replace").strip()


def guard_gpu():
    # WDDM includes desktop C+G entries. Flag C-only clients and any other Python CUDA context.
    processes = smi()
    contenders = [
        line.strip() for line in processes.splitlines()
        if (match := re.search(r"\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+(C|C\+G)\s+(.+)", line))
        and int(match[1]) != os.getpid()
        and (match[2] == "C" or "python" in match[3].lower())
    ]
    if contenders:
        raise RuntimeError(f"Other GPU compute processes detected: {contenders}")


def telemetry():
    fields = "name,driver_version,memory.total,memory.used,temperature.gpu,clocks.sm,clocks.mem,power.draw"
    return dict(zip(fields.split(","), smi("--query-gpu=" + fields, "--format=csv,noheader").split(", ")))


@contextmanager
def exclusive_cuda():
    import msvcrt

    lockpath = Path(__file__).resolve().with_name("selfgen_memory_v2_cuda.lock")
    with lockpath.open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            guard_gpu()
            torch.set_num_threads(1)
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.allow_tf32 = True
            if torch.cuda.device_count() != 1 or "5070 Ti" not in torch.cuda.get_device_name(0):
                raise RuntimeError("Expected one visible 5070 Ti GPU")
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def update(model, optimizer, tensors, probe=False, plastic=None):
    sensor, query, answer = tensors
    optimizer.zero_grad(set_to_none=True)
    if isinstance(model, Microcolumns):
        logits, route, aux = model(sensor, query, probe=probe, details=True)
    else:
        logits, route, aux = model(sensor, query), None, 0.
    ce = F.cross_entropy(logits.flatten(0, 1), answer.flatten())
    (ce + .04 * aux).backward()
    gradients = None
    if isinstance(model, Microcolumns):
        if probe:
            gradients = {key: weight.grad.detach().clone() for key, weight, _, _ in model.pools()}
        model.grad_mask(plastic)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
    return ce.detach(), logits.detach().argmax(-1).eq(answer), route, gradients


@torch.inference_mode()
def validation(model, step, size=96):
    results = {}
    for length in (64, 128):
        batch = episode(length, size, domain_seed("val", 0, length), "distributed_1of8")
        correct = torch.cat([
            model(x, q).argmax(-1).eq(y)
            for i in range(0, size, BATCH)
            for x, q, y in [batch.tensors(DEVICE, i, i + BATCH)]
        ]).float()
        results[f"val_{length}"] = correct.mean().item()
        results[f"val_triple_{length}"] = correct.all(1).float().mean().item()
    return results


def batch_at(seed, step, size):
    if step <= 32:
        length, condition = 64, "distributed_2of8"
    else:
        length = (64, 128, 128, 64)[(step - 1) % 4]
        condition = CONDITIONS[((step - 1) // 4 + (step - 1) % 4) % 4]
    return episode(length, size, domain_seed("train", seed, step), condition)


def run_arm(root, arm, seed, steps, batch_size):
    key = f"{arm}_seed{seed}"
    record_path = root / f"{key}_train.json"
    checkpoint = root / f"{key}.pt"
    if record_path.exists() and checkpoint.exists():
        prior = json.loads(record_path.read_text(encoding="utf-8"))
        if prior["steps"] != steps or prior["batch_size"] != batch_size:
            raise RuntimeError(f"Training configuration mismatch at {key}")
        print(f"skip completed {key}", flush=True)
        return prior
    guard_gpu()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before_gpu = telemetry()
    model = build(arm, seed).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0., fused=True)
    grower = isinstance(model, Microcolumns) and arm != "static_ondemand"
    first = {key: int(mask.sum()) for key, _, mask, _ in model.pools()} if grower else {}
    schedule = {steps // 2 * j // GROW_EVENTS: j for j in range(1, GROW_EVENTS + 1)} if grower else {}
    if grower and (len(schedule) != GROW_EVENTS or min(schedule) < 1):
        raise ValueError("Too few updates for eight growth probes")
    curve, additions, observations, events = [], [], [], []
    train_hash = hashlib.sha256()
    started = time.perf_counter()
    print(f"start {key} steps={steps} batch={batch_size} refMAC={model.cost()}", flush=True)
    for step in range(1, steps + 1):
        batch = batch_at(seed, step, batch_size)
        batch.update_hash(train_hash)
        data = batch.tensors(DEVICE)
        op_start, op_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        op_start.record()
        loss, correct, _, grads = update(model, optimizer, data, probe=step in schedule)
        if step in schedule:
            goals = {key: grow_count(v, 4 * v, schedule[step]) for key, v in first.items()}
            added = model.grow(goals, grads, optimizer)
            additions.append(dict(step=step, added=added, budgets=goals,
                                  gini=float(gini(model.rank_score().detach().cpu().numpy()))))
        op_end.record()
        events.append((op_start, op_end))
        observations.append(torch.stack((loss, correct.float().mean(), correct.all(1).float().mean())))
        if step % CURVE_EVERY == 0 or step == steps:
            values = torch.stack(observations).mean(0).cpu().tolist()
            curve.append(dict(step=step, loss=values[0], per_query=values[1], triple=values[2],
                              **validation(model, step, 96 if steps >= 64 else 12)))
            observations.clear()
            print(f"train {key} {step}/{steps} CE={values[0]:.3f} train={values[1]:.3f} "
                  f"val={curve[-1]['val_128']:.3f} wall_s={time.perf_counter()-started:.1f}", flush=True)
    torch.cuda.synchronize()
    times = [start.elapsed_time(end) for start, end in events]
    peak = torch.cuda.max_memory_allocated()
    after_gpu = telemetry()
    record = dict(arm=arm, seed=seed, train_sha256=train_hash.hexdigest(), steps=steps,
                  batch_size=batch_size, learning_rate=RATE, growth=additions, initial_edges=first,
                  curve=curve, reference_macs=model.cost(),
                  parameters=sum(p.numel() for p in model.parameters()), wall_s=time.perf_counter()-started,
                  cuda_seconds=sum(times) / 1000, cuda_median_ms=float(np.median(times)),
                  cuda_p95_ms=float(np.percentile(times, 95)), peak_allocated_bytes=peak,
                  before_gpu=before_gpu, after_gpu=after_gpu)
    tmp = checkpoint.with_suffix(".tmp")
    torch.save(model.state_dict(), tmp)
    tmp.replace(checkpoint)
    write_json(record_path, record)
    print(f"done {key} sha={train_hash.hexdigest()[:16]} cuda_s={sum(times)/1000:.2f}", flush=True)
    return record


def gini(numbers):
    x = np.asarray(numbers, dtype=np.float64)
    return np.abs(x[..., :, None] - x[..., None, :]).mean(axis=(-1, -2)) / (2 * x.mean(axis=-1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--arm", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with exclusive_cuda():
        write_json(args.root / "environment.json", dict(
            python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
            cuda=torch.version.cuda, numpy=np.__version__, gpu=telemetry(),
            scripts={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(Path(__file__).parent.glob("selfgen_memory_v2_*.py"))},
        ))
        for seed in args.seed:
            rows = [run_arm(args.root, arm, seed, args.steps, args.batch) for arm in args.arm]
            if len({row["train_sha256"] for row in rows}) != 1:
                raise RuntimeError(f"Training data differs for seed {seed}")


if __name__ == "__main__":
    main()
