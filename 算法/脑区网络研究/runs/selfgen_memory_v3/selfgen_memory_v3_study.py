"""Paired v2 training protocol, seed-zero pilot, and serial GPU guard."""

import argparse
import hashlib
import json
import platform
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from selfgen_memory_v3_core import (
    BASELINES, FORMAL_ARMS, MAX_MACS, PILOT_ARMS, TRAIN_HASHES, EventColumns, build, verify_v2,
)
from selfgen_memory_v2_core import CONDITIONS, GROW_EVENTS, domain_seed, episode, grow_count
from selfgen_memory_v2_study import (
    BATCH, CURVE_EVERY, DEVICE, RATE, SEEDS, batch_at, gini, guard_gpu, telemetry,
    update as update_v2, validation, write_json,
)

STEPS = 1536
PILOT_STEPS = 256


@contextmanager
def exclusive_cuda():
    import msvcrt

    lockpath = Path(__file__).with_name("selfgen_memory_v3_cuda.lock")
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
                raise RuntimeError("Expected one visible RTX 5070 Ti")
            yield
        finally:
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def update(model, optimizer, tensors, probe=False, plastic=None):
    if not isinstance(model, EventColumns):
        return update_v2(model, optimizer, tensors, probe=probe, plastic=plastic)
    sensor, query, answer = tensors
    optimizer.zero_grad(set_to_none=True)
    logits, route, aux = model(sensor, query, probe=probe, details=True)
    ce = F.cross_entropy(logits.flatten(0, 1), answer.flatten())
    (ce + aux).backward()
    grads = None
    if probe:
        grads = {name: weight.grad.detach().clone() for name, weight, _, _ in model.pools()}
    if plastic is None:
        model.grad_mask()
    else:
        bias_grad = model.rule_bias.grad
        model.rule_bias.grad = None
        model.grad_mask(plastic)
        if bias_grad is not None:
            model.rule_bias.grad = bias_grad * plastic
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
    return ce.detach(), logits.detach().argmax(-1).eq(answer), route, grads


def load(root, arm, seed):
    model = build(arm, seed)
    state = torch.load(root / f"{arm}_seed{seed}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


def train(root, arm, seed, steps):
    key = f"{arm}_seed{seed}"
    checkpoint, record_path = root / f"{key}.pt", root / f"{key}_train.json"
    if checkpoint.exists() and record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["steps"] != steps or record["batch_size"] != BATCH:
            raise RuntimeError(f"Training configuration mismatch at {key}")
        print(f"resume {key}", flush=True)
        return record
    guard_gpu()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before_gpu = telemetry()
    model = build(arm, seed).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0., fused=True)
    first = {name: int(mask.sum()) for name, _, mask, _ in model.pools()} if hasattr(model, "pools") else {}
    schedule = {steps // 2 * j // GROW_EVENTS: j for j in range(1, GROW_EVENTS + 1)} if first else {}
    curve, growth, observations, timing = [], [], [], []
    digest = hashlib.sha256()
    started = time.perf_counter()
    print(f"start {key} steps={steps} batch={BATCH} nominal={model.cost()}", flush=True)
    for step in range(1, steps + 1):
        data = batch_at(seed, step, BATCH)
        data.update_hash(digest)
        tensors = data.tensors(DEVICE)
        op_start, op_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        if isinstance(model, EventColumns):
            model.set_progress(step, steps)
        op_start.record()
        loss, correct, _, grads = update(model, opt, tensors, probe=step in schedule)
        if step in schedule:
            goals = {name: grow_count(n, 4 * n, schedule[step]) for name, n in first.items()}
            added = model.grow(goals, grads, opt)
            growth.append(dict(step=step, added=added, budgets=goals,
                               gini=float(gini(model.rank_score().detach().cpu().numpy()))))
        op_end.record()
        timing.append((op_start, op_end))
        observations.append(torch.stack((loss, correct.float().mean(), correct.all(1).float().mean())))
        if step % CURVE_EVERY == 0 or step == steps:
            means = torch.stack(observations).mean(0).cpu().tolist()
            observations.clear()
            if not np.isfinite(means).all():
                raise FloatingPointError(f"Nonfinite training measurements at {key}/{step}: {means}")
            model.eval()
            curve.append(dict(step=step, loss=means[0], per_query=means[1], triple=means[2],
                              **validation(model, step)))
            model.train()
            print(f"{key} {step}/{steps} CE={means[0]:.3f} val128={curve[-1]['val_128']:.3f} "
                  f"wall={time.perf_counter()-started:.1f}s", flush=True)
            guard_gpu()
    sha = digest.hexdigest()
    if steps == STEPS and sha != TRAIN_HASHES[seed]:
        raise RuntimeError(f"Unpaired v2 training data for seed {seed}: {sha}")
    torch.cuda.synchronize()
    times = [begin.elapsed_time(end) for begin, end in timing]
    record = dict(arm=arm, v2_arm=BASELINES.get(arm), seed=seed, steps=steps, batch_size=BATCH,
                  learning_rate=RATE, train_sha256=sha, initial_edges=first, growth=growth, curve=curve,
                  reference_macs=model.cost(), parameters=sum(p.numel() for p in model.parameters()),
                  wall_s=time.perf_counter()-started, cuda_seconds=sum(times) / 1000,
                  cuda_median_ms=float(np.median(times)), cuda_p95_ms=float(np.percentile(times, 95)),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(), before_gpu=before_gpu,
                  after_gpu=telemetry())
    if isinstance(model, EventColumns):
        record.update(shape=model.shape.__dict__, edge_caps=model.caps, upper_macs=model.upper_bound(),
                      ema_usage=model.ema_usage.cpu().tolist(), router_temperature=.22)
    if any(not torch.isfinite(param).all().item() for param in model.parameters()):
        raise FloatingPointError(f"Nonfinite checkpoint parameters at {key}")
    tmp = checkpoint.with_suffix(".tmp")
    torch.save(model.state_dict(), tmp)
    tmp.replace(checkpoint)
    write_json(record_path, record)
    print(f"done {key} SHA={sha} CUDA={record['cuda_seconds']:.2f}s", flush=True)
    return record


def pilot_eval(root, arms):
    from selfgen_memory_v3_audit import evaluate

    result = {}
    for arm in arms:
        model = load(root, arm, 0)
        rows = {}
        for length in (128, 512, 1024):
            for condition in CONDITIONS:
                index = 4 * length + CONDITIONS.index(condition)
                item = episode(length, 96, domain_seed("v3_pilot_holdout", 0, index), condition)
                _, rows[f"{length}_{condition}"] = evaluate(model, item, diagnostics=True)
        result[arm] = dict(nominal_macs=model.cost(), evaluations=rows)
        if isinstance(model, EventColumns):
            if max(row["logical_macs"]["max"] for row in rows.values()) > MAX_MACS:
                raise RuntimeError(f"Pilot MAC cap violated by {arm}")
        keys = [key for key in rows if not key.startswith("128_")]
        score = np.mean([rows[key]["per_query"] for key in keys])
        extra = ""
        if "routing" in rows[keys[0]]:
            extra = f" MI={np.mean([rows[key]['routing']['mi_stream_bits'] for key in keys]):.3f}"
        print(f"pilot {arm} long={score:.4f}{extra}", flush=True)
    write_json(root / "selfgen_memory_v3_pilot_metrics.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "formal"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--arms", nargs="+", choices=PILOT_ARMS)
    parser.add_argument("--seed", nargs="+", type=int, choices=SEEDS)
    args = parser.parse_args()
    pilot = args.stage == "pilot"
    root = args.root or Path(args.stage)
    arms = args.arms or (PILOT_ARMS if pilot else FORMAL_ARMS)
    seeds = args.seed or ((0,) if pilot else SEEDS)
    root.mkdir(parents=True, exist_ok=True)
    with exclusive_cuda():
        write_json(root / "environment.json", dict(
            python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
            cuda=torch.version.cuda, numpy=np.__version__, gpu=telemetry(), v2_files=verify_v2(),
            scripts={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(Path(__file__).parent.glob("selfgen_memory_v3_*.py"))},
        ))
        for seed in seeds:
            records = [train(root, arm, seed, PILOT_STEPS if pilot else STEPS) for arm in arms]
            if len({row["train_sha256"] for row in records}) != 1:
                raise RuntimeError(f"Unpaired arms for seed {seed}")
        if pilot:
            pilot_eval(root, arms)


if __name__ == "__main__":
    main()
