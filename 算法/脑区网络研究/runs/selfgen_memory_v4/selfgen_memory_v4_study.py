"""Serial CUDA experiment entry point. CPU audit and report code is separate."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch
from torch.nn import functional as F

from selfgen_memory_v4_data import ALL, CONDITIONS, NEW, OLD, SensorWorld, seed_for, training_batch
from selfgen_memory_v4_models import ARMS, K, M, MACS, MAMBA_GATED, Columns, build, route_penalty

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "selfgen_memory_v4_artifacts"
SEEDS = (0, 1, 2)
BATCH, LR = 24, .003
STEPS, PILOT_STEPS = 1536, 256
LENGTHS = (64, 128, 256, 512, 1024)
DEVICE = "cuda"


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args], text=True, errors="replace").strip()


def guard_gpu():
    import re
    others = [line.strip() for line in smi().splitlines()
              if (m := re.search(r"\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+(C|C\+G)\s+(.+)", line))
              and int(m[1]) != os.getpid() and (m[2] == "C" or "python" in m[3].lower())]
    if others:
        raise RuntimeError(f"Other GPU compute contexts: {others}")


def telemetry():
    fields = "name,driver_version,memory.total,memory.used,temperature.gpu,clocks.sm,clocks.mem,power.draw"
    return dict(zip(fields.split(","), smi("--query-gpu=" + fields, "--format=csv,noheader").split(", ")))


@contextmanager
def serial_cuda():
    import msvcrt
    with (ROOT / "selfgen_memory_v4_cuda.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            guard_gpu()
            torch.set_num_threads(1)
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            if torch.cuda.device_count() != 1 or "5070 Ti" not in torch.cuda.get_device_name(0):
                raise RuntimeError("Expected one visible RTX 5070 Ti")
            yield
        finally:
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def update(model, optimizer, tensors, probe=False, protect=None):
    x, asks, y = tensors
    optimizer.zero_grad(set_to_none=True)
    if isinstance(model, Columns):
        logits, route, gate, scores, error = model(x, asks, probe=probe, details=True)
        aux = route_penalty(scores, route, gate) + .08 * error.square().mean()
    else:
        logits = model(x, asks)
        aux = 0.
    ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    (ce + aux).backward()
    if protect is not None:
        for name, p in model.named_parameters():
            p.grad.masked_fill_(~protect[name], 0)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
    return ce.detach(), logits.detach().argmax(-1).eq(y)


def case(world, seed, domain, length, condition, size, streams=ALL, asks_from=None):
    index = length * 4 + CONDITIONS.index(condition)
    return world.episode(length, size, seed_for(domain, seed, index), condition, streams, asks_from)


def hash_episode(data):
    digest = hashlib.sha256()
    data.update_hash(digest)
    return digest.hexdigest()


def same_hash(records, key):
    if len({r[key] for r in records}) != 1:
        raise RuntimeError(f"Paired digest mismatch for {key}")


def mutual_information(counts):
    joint = counts / max(1, counts.sum())
    expected = joint.sum(0)[None, :] * joint.sum(1)[:, None]
    use = joint > 0
    return float((joint[use] * np.log2(joint[use] / expected[use])).sum())


@torch.inference_mode()
def evaluate(model, data, device=DEVICE, diagnostics=False):
    model.eval()
    right = []
    routes, gate = [], []
    for start in range(0, len(data.sensor), 12):
        x, asks, y = data.tensors(device, start, start + 12)
        if diagnostics and isinstance(model, Columns):
            logits, choices, write, _, _ = model(x, asks, details=True)
            routes.append(choices.cpu().numpy())
            gate.append(write.cpu().numpy())
        else:
            logits = model(x, asks)
        if not logits.isfinite().all().item():
            raise FloatingPointError("Nonfinite eval logits")
        right.append(logits.argmax(-1).eq(y).cpu().numpy())
    right = np.concatenate(right)
    per_stream = {}
    for stream in np.unique(data.query):
        hit = right[data.query == stream]
        per_stream[str(stream)] = [int(hit.sum()), int(hit.size)]
    aged = right[data.ages >= 512]
    summary = dict(accuracy=float(right.mean()), triple=float(right.all(1).mean()),
                   questions=int(right.size), per_stream=per_stream,
                   aged_512=[int(aged.sum()), int(aged.size)],
                   correct_packed=np.packbits(right).tobytes().hex())
    if routes:
        route, gate = np.concatenate(routes), np.concatenate(gate)
        alive = data.event >= 0
        open_ = gate > 0
        effective = gate >= .1
        raw = np.zeros((8, M), dtype=np.int64)
        counts = np.zeros_like(raw)
        for stream in range(8):
            idx = data.event == stream
            raw[stream] = np.bincount(route[idx].flatten(), minlength=M)
            counts[stream] = np.bincount(route[idx & effective].flatten(), minlength=M)
        costs = model.realized_macs(torch.arange(M, device=device).view(M, 1).expand(M, K))
        summary.update(routes=raw.tolist(), writing_routes=counts.tolist(), mi=mutual_information(raw),
                       write_mi=mutual_information(counts),
                       gate_counts=[int(alive.sum()), int((~alive).sum()), int(open_[alive].sum()),
                                    int(open_[~alive].sum()), int(effective[alive].sum()),
                                    int(effective[~alive].sum())],
                       two_column_costs=costs.cpu().tolist())
    return summary


def train(path, arm, seed, domain, steps, old_only=False):
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = path / f"{arm}_seed{seed}.pt"
    target = checkpoint.with_suffix(".json")
    if target.is_file() and checkpoint.is_file():
        record = read_json(target)
        if (record["steps"], record["domain"]) != (steps, domain):
            raise RuntimeError(f"Stale checkpoint {checkpoint}")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != record["weights_sha256"]:
            raise RuntimeError(f"Checkpoint digest mismatch {checkpoint}")
        print(f"resume {domain} {arm} seed={seed}", flush=True)
        return record
    guard_gpu()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = telemetry()
    world = SensorWorld(seed)
    model = build(arm, seed, old_only).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0., fused=True)
    growth = {steps // 2 * stage // 8: stage for stage in range(1, 9)} if arm == ARMS[0] else {}
    train_hash, results, trends, topology = hashlib.sha256(), [], [], []
    started = time.perf_counter()
    streams = OLD if old_only else ALL
    print(f"start {domain} {arm} seed={seed} steps={steps}", flush=True)
    for step in range(1, steps + 1):
        data = training_batch(world, seed, step, domain, streams, BATCH)
        data.update_hash(train_hash)
        if isinstance(model, Columns):
            model.homeo = .9 * min(1., max(0., 2. - 4. * step / steps))
        loss, right = update(model, optimizer, data.tensors(DEVICE), probe=step in growth)
        if step in growth:
            added = model.grow(growth[step], optimizer, model.eligible)
            topology.append(dict(step=step, added=added, costs=model.macs().cpu().tolist()))
        results.append(torch.stack((loss, right.float().mean(), right.all(1).float().mean())))
        if step % 64 == 0 or step == steps:
            ce, acc, triple = torch.stack(results).mean(0).cpu().tolist()
            results.clear()
            if not np.isfinite(ce):
                raise FloatingPointError(f"Nonfinite CE at {step}")
            item = case(world, seed, domain + "_val", 128, CONDITIONS[0], 96, streams)
            val = evaluate(model, item)["accuracy"]
            model.train()
            trends.append(dict(step=step, ce=ce, accuracy=acc, triple=triple, val128=val))
            print(f"{step}/{steps} CE={ce:.3f} train={acc:.3f} val128={val:.3f} "
                  f"wall={time.perf_counter()-started:.1f}s", flush=True)
            guard_gpu()
    exact = model.realized_macs(torch.where(model.eligible)[0].view(-1, 1).expand(-1, K)).tolist() \
        if isinstance(model, Columns) else [model.cost()]
    if any(cost != MACS for cost in exact):
        raise RuntimeError(f"Final active cost mismatch: {exact}")
    tmp = checkpoint.with_suffix(".tmp")
    torch.save(model.state_dict(), tmp)
    tmp.replace(checkpoint)
    record = dict(arm=arm, seed=seed, domain=domain, steps=steps, batch=BATCH, lr=LR,
                  train_sha256=train_hash.hexdigest(), trends=trends, growth=topology,
                  weights_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  seconds=time.perf_counter() - started, prefix_macs=MACS,
                  params=sum(p.numel() for p in model.parameters()),
                  peak_bytes=torch.cuda.max_memory_allocated(), gpu_before=before, gpu_after=telemetry())
    save_json(target, record)
    print(f"done {domain} {arm} seed={seed} SHA={record['train_sha256']}", flush=True)
    return record


def load(path, arm, seed, old_only=False, device=DEVICE):
    model = build(arm, seed, old_only)
    checkpoint = path / f"{arm}_seed{seed}.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def main_eval(path, arm, seed, pilot=False):
    result = path / f"{arm}_seed{seed}_eval.json"
    if result.exists():
        return read_json(result)
    model = load(path, arm, seed)
    world = SensorWorld(seed)
    table = []
    for length in ((512, 1024) if pilot else LENGTHS):
        for condition in CONDITIONS:
            data = case(world, seed, "pilot_eval" if pilot else "main_eval", length, condition,
                        144 if pilot else 384)
            stat = evaluate(model, data, diagnostics=True)
            table.append(dict(length=length, condition=condition, sha256=hash_episode(data), **stat))
        print(f"eval {arm} seed={seed} length={length}: "
              f"{np.mean([t['accuracy'] for t in table[-4:]]):.2%}", flush=True)
    save_json(result, table)
    return table


def run_mode(mode):
    path = ARTIFACTS / mode
    path.mkdir(parents=True, exist_ok=True)
    save_json(path / "selfgen_memory_v4_environment.json", dict(
        torch=torch.__version__, cuda=torch.version.cuda, cuda_device=torch.cuda.get_device_name(0),
        python=platform.python_version(), numpy=np.__version__, system=platform.platform(),
        fp32=True, gpu=telemetry(), matmul_precision=torch.get_float32_matmul_precision()))
    if mode == "pilot":
        record = train(path, ARMS[0], 0, "pilot", PILOT_STEPS)
        table = main_eval(path, ARMS[0], 0, pilot=True)
        score = float(np.mean([row["accuracy"] for row in table]))
        mi = float(np.mean([row["mi"] for row in table]))
        save_json(path / "selfgen_memory_v4_pilot_result.json", dict(
            cross_long_accuracy=score, mean_mi=mi, chance=1/16,
            batch_sha256=record["train_sha256"], passed=score >= .30 and mi >= .5))
        if score < .30 or mi < .5:
            raise RuntimeError(f"Pilot evidence threshold missed: accuracy={score:.3f}, MI={mi:.3f}")
        print(f"pilot PASS accuracy={score:.3f} MI={mi:.3f}", flush=True)
    elif mode == "formal":
        pilot = read_json(ARTIFACTS / "pilot" / "selfgen_memory_v4_pilot_result.json")
        if not pilot["passed"]:
            raise RuntimeError("A passing, completed pilot is required")
        for seed in SEEDS:
            records = [train(path, arm, seed, "formal", STEPS) for arm in ARMS]
            same_hash(records, "train_sha256")
            tables = [main_eval(path, arm, seed) for arm in ARMS]
            for paired in zip(*tables, strict=True):
                same_hash(paired, "sha256")
    elif mode == "continual":
        from selfgen_memory_v4_continual import run_continual
        run_continual(path)
    elif mode in ("continual_gate", "continual_gate_pilot"):
        from selfgen_memory_v4_continual_gate import run_gate_control
        if mode == "continual_gate_pilot":
            run_gate_control(path, seeds=(0,), rates=(.006,))
        else:
            run_gate_control(path)
    elif mode == "continual_confirmation":
        from selfgen_memory_v4_continual_gate import confirm
        confirm(path)
    elif mode == "mamba_control":
        formal = ARTIFACTS / "formal"
        for seed in SEEDS:
            control = train(path, MAMBA_GATED, seed, "formal", STEPS)
            same_hash([control, read_json(formal / f"{ARMS[0]}_seed{seed}.json")], "train_sha256")
            tables = (main_eval(path, MAMBA_GATED, seed),
                      read_json(formal / f"{ARMS[0]}_seed{seed}_eval.json"))
            for paired in zip(*tables, strict=True):
                same_hash(paired, "sha256")
    elif mode == "lesion":
        from selfgen_memory_v4_audit import run_lesions
        run_lesions(ARTIFACTS / "formal", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "formal", "continual", "lesion", "mamba_control",
                                         "continual_gate", "continual_gate_pilot", "continual_confirmation"))
    args = parser.parse_args()
    with serial_cuda():
        run_mode(args.mode)


if __name__ == "__main__":
    main()
