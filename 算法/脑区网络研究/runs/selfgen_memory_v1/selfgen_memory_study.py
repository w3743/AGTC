"""Serial RTX study. Uses one CUDA context with per-arm disjoint checkpoints."""

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.nn import functional as F

from selfgen_memory_core import (
    ARMS, CUES, EVENT_PREFIX, REF_GAP, TEST_GAPS, TRAIN_GAPS, CausalTransformer,
    FreeTopoMemory, MambaSSM, make_model, mamba_cost, transformer_cost, vehicle_batch,
)


DEVICE = torch.device("cuda")
SEEDS = (0, 1, 2)
STAGES = {"dev": 11000000, "test": 21000000, "continual_eval": 31000000,
          "probe_calibration": 41000000, "train": 51000000, "continual_train": 61000000}
ADAPT_CHECKPOINTS = (0, 8, 24, 64, 128)


def write_json(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def nvidia(*args):
    run = subprocess.run(["nvidia-smi", *args], check=True, capture_output=True,
                         text=True, errors="replace")
    return run.stdout.strip()


def guard_gpu():
    rows = nvidia("--query-compute-apps=pid,name", "--format=csv,noheader").splitlines()
    other = [row for row in rows if "python" in row.lower() and
             row.split(",", 1)[0].strip() != str(os.getpid())]
    if other:
        raise RuntimeError(f"Another Python CUDA context is present: {other}")


@contextmanager
def exclusive(root):
    import msvcrt

    with (root.parent / "selfgen_memory_cuda.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            guard_gpu()
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def episode_seed(stage, seed, index):
    return STAGES[stage] + 100000 * seed + index


def episode_at(step, size, seed, stage="train"):
    if stage == "continual_train":
        gap = (0, 32, 64)[(step - 1) % 3]
        rule = 1
    else:
        # First 48 steps establish writes. All models get the identical curriculum.
        gaps = (0, 32) if step <= 48 else TRAIN_GAPS
        gap = gaps[(step - 1) % len(gaps)]
        rule = 0
    return gap, vehicle_batch(gap, size, episode_seed(stage, seed, step), rule)


def fixed_set(stage, gap, size, rule=0):
    return vehicle_batch(gap, size, episode_seed(stage, 0, gap), rule)


@torch.inference_mode()
def evaluate(model, episode, chunk=16):
    model.eval()
    answers = []
    for sensor, query in zip(episode.sensor.split(chunk), episode.query.split(chunk), strict=True):
        answers.append(model(sensor.to(DEVICE), query.to(DEVICE)).float().cpu())
    logits = torch.cat(answers)
    if not logits.isfinite().all():
        raise RuntimeError("Non-finite evaluation logits")
    prediction = logits.argmax(-1)
    hit = prediction == episode.answer
    cue = episode.query[..., 12:16].argmax(-1)
    updated = episode.overwritten.gather(1, cue)
    stale = episode.initial_value.gather(1, cue)
    cue_n = torch.bincount(cue.flatten(), minlength=4)
    cue_correct = torch.bincount(cue[hit], minlength=4)
    return {
        "n": len(hit), "correct": int(hit.sum()), "joint_correct": int(hit.all(1).sum()),
        "acc": float(hit.float().mean()), "joint": float(hit.all(1).float().mean()),
        "ce": F.cross_entropy(logits.flatten(0, 1), episode.answer.flatten()).item(),
        "cue_n": cue_n.tolist(), "cue_acc": (cue_correct / cue_n.clamp_min(1)).tolist(),
        "updated_n": int(updated.sum()),
        "updated_acc": float(hit[updated].float().mean()) if updated.any() else None,
        "original_acc": float(hit[~updated].float().mean()) if (~updated).any() else None,
        "stale_rate": float((prediction[updated] == stale[updated]).float().mean())
        if updated.any() and not episode.query[..., 18].any() else None,
        "sha256": episode.digest(),
    }


def topology(model, step, grown=None):
    with torch.no_grad():
        intra = model.mask_internal.sum((1, 2)).float().cpu()
        cross = model.mask_cross.sum(1).float().cpu()
        score = model.score().cpu()
        mean = score.mean()
        hubs = model.hubs().cpu()
        gini = (score[:, None] - score).abs().mean() / (2 * mean)
        return {
            "step": step, "internal_in": intra.int().tolist(), "cross_in": cross.int().tolist(),
            "cross_out": model.mask_cross.sum(0).cpu().tolist(), "combined_in": score.tolist(),
            "gini": float(gini), "variance": float(score.var(unbiased=False)),
            "hub_threshold": float(1.5 * mean), "natural_hub_fraction": float((score >= 1.5 * mean).float().mean()),
            "ranked_hubs": hubs.tolist(), "top_quartile_edge_fraction": float(score[hubs].sum() / score.sum()),
            "internal_total": int(intra.sum()), "cross_total": int(cross.sum()),
            "moved": grown,
        }


def optimizer_for(model, lr):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0, fused=True)


def train_step(model, optimizer, tensors, probe=False, fraction=.035):
    x, q, y = tensors
    optimizer.zero_grad(set_to_none=True)
    if isinstance(model, FreeTopoMemory):
        logits = model(x, q, probe)
    else:
        logits = model(x, q)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    loss.backward()
    gradients = None
    if isinstance(model, FreeTopoMemory):
        if probe:
            gradients = [p.grad.detach().clone() for p, _, _ in model.masks()]
        model.mask_gradients()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    optimizer.step()
    grown = model.rewire(optimizer, gradients, fraction) if probe else None
    return loss.detach(), norm.detach(), grown


def proxy_cost(model):
    if isinstance(model, FreeTopoMemory):
        phase = model.active_macs().cpu().tolist()
        return {"phase_macs": phase, "mean": statistics.mean(phase), "min": min(phase),
                "max": max(phase), "query_pair": model.decode_macs(),
                "persistent_state_floats": 3 * model.modules_count * model.width}
    if isinstance(model, MambaSSM):
        return {"mean": mamba_cost(model.width, model.states, model.rank), "width": model.width,
                "d_state": model.states, "dt_rank": model.rank,
                "query_pair": 2 * (mamba_cost(model.width, model.states, model.rank) + 8 * model.width),
                "persistent_state_floats": 2 * model.width * model.states}
    contexts = {}
    for gap in TEST_GAPS:
        length = EVENT_PREFIX + gap
        contexts[str(gap)] = {"mean": transformer_cost(model.width, model.ff, (length + 1) / 2),
                              "last": transformer_cost(model.width, model.ff, length),
                              "query_pair": 2 * (transformer_cost(model.width, model.ff, length + 1)
                                                 + 8 * model.width),
                              "cache_floats": 2 * model.width * (length + 1)}
    return {"mean": contexts[str(REF_GAP)]["mean"], "width": model.width,
            "ff": model.ff, "heads": model.heads, "contexts": contexts}


@torch.inference_mode()
def stream_bench(model):
    model.eval()
    sensor, query, _ = vehicle_batch(1024, 1, 83311, 1).tensors(DEVICE)
    length = sensor.shape[1]
    packed = model.pack_stream() if isinstance(model, FreeTopoMemory) else None
    windows = {EVENT_PREFIX + gap - 16: gap for gap in TEST_GAPS}
    samples = {gap: [] for gap in TEST_GAPS}
    query_samples = {gap: [] for gap in TEST_GAPS}
    for trial in range(4):
        if packed is not None:
            state = tuple(sensor.new_zeros(model.modules_count, model.width) for _ in range(3))
        elif isinstance(model, MambaSSM):
            state = sensor.new_zeros(1, 2 * model.width, model.states)
        else:
            state = tuple(sensor.new_empty(1, model.heads, length + 1, model.dim)
                          for _ in range(2))
        start = 0.
        for tick, token in enumerate(sensor.split(1, 1)):
            if tick in windows:
                start = clock()
            if packed is not None:
                model.stream_step(token[0, 0], state, packed[tick % len(packed)])
            elif isinstance(model, MambaSSM):
                state = model.stream_step(token[:, 0], state)
            else:
                model.stream_step(token, *state, tick)
            gap = windows.get(tick - 15)
            if gap is not None:
                end = clock()
                if packed is not None:
                    model.read_stream(state[-1], query)
                elif isinstance(model, MambaSSM):
                    model.stream_query(query, state[:, None])
                else:
                    model.stream_query(query, *state, tick + 1)
                elapsed = clock() - end
                if trial:
                    samples[gap].append((end - start) * 1000 / 16)
                    query_samples[gap].append(elapsed * 1000)
    return {"sensor_ms_per_token": samples, "query_pair_ms": query_samples,
            "batch": 1, "window_ticks": 16, "warmup_episodes": 1}


def shuffle_edges(mask, weight, allowed, generator):
    """Bipartite swaps preserve each destination×source degree and row weight multiset."""
    original = mask.clone()
    edges = [tuple(x) for x in mask.nonzero().tolist()]
    attempts = len(edges) * 25
    pairs = torch.randint(len(edges), (attempts, 2), generator=generator).tolist()
    for i, j in pairs:
        a, b = edges[i]
        c, d = edges[j]
        if a == c or b == d or not allowed[a, d] or not allowed[c, b] or mask[a, d] or mask[c, b]:
            continue
        w1, w2 = weight[a, b].item(), weight[c, d].item()
        mask[a, b] = mask[c, d] = False
        weight[a, b] = weight[c, d] = 0.
        mask[a, d] = mask[c, b] = True
        weight[a, d], weight[c, b] = w1, w2
        edges[i], edges[j] = (a, d), (c, b)
    return int((original & ~mask).sum())


@torch.no_grad()
def shuffled(model, seed):
    generator = torch.Generator().manual_seed(seed)
    original = model
    model = copy.deepcopy(model).cpu()
    moved = sum(shuffle_edges(mask, weight, torch.ones_like(mask), generator)
                for mask, weight in zip(model.mask_internal, model.internal, strict=True))
    cross = shuffle_edges(model.mask_cross, model.cross, model.off_diagonal, generator)
    for name in ("mask_internal", "mask_cross"):
        before = getattr(original, name).cpu()
        after = getattr(model, name)
        if not (torch.equal(before.sum(-1), after.sum(-1)) and
                torch.equal(before.sum(-2), after.sum(-2))):
            raise RuntimeError("Shuffle failed degree preservation")
    return model.to(DEVICE), {"internal": moved, "cross": cross}


def lesion(model, episode, indices):
    try:
        model.dropped[indices] = True
        return evaluate(model, episode)
    finally:
        model.dropped.zero_()


def interventions(model, seed, size):
    episode = fixed_set("test", 512, size)
    intact = evaluate(model, episode)
    hubs = model.hubs().cpu().tolist()
    others = [i for i in range(model.modules_count) if i not in hubs]
    rng = torch.Generator().manual_seed(81138 + seed)
    rows = [{"kind": "intact", "indices": [], **intact},
            {"kind": "hub", "indices": hubs, **lesion(model, episode, hubs)}]
    for _ in range(3):
        ordinary = [others[i] for i in torch.randperm(len(others), generator=rng)[:len(hubs)]]
        rows.append({"kind": "ordinary", "indices": ordinary, **lesion(model, episode, ordinary)})
    for replica in range(2):
        alternative, changed = shuffled(model, 90000 + seed * 10 + replica)
        rows.append({"kind": "degree_shuffle", "indices": [], "changed": changed,
                     **evaluate(alternative, episode)})
        del alternative
    calibration = fixed_set("probe_calibration", 512, size)
    before = evaluate(model, calibration)
    cues = (0, 2)
    relative = {}
    for hub in hubs:
        result = lesion(model, calibration, [hub])
        relative[hub] = ((before["cue_acc"][cues[0]] - result["cue_acc"][cues[0]]) -
                         (before["cue_acc"][cues[1]] - result["cue_acc"][cues[1]]))
    ranked = sorted(hubs, key=lambda hub: -relative[hub])
    half = len(ranked) // 2
    for group, indices in enumerate((ranked[:half], ranked[half:])):
        rows.append({"kind": f"double_dissociation_{group}", "indices": indices,
                     **lesion(model, episode, indices)})
    return {"gap": 512, "rows": rows, "cue_pair": [CUES[c] for c in cues],
            "cue_pair_idx": list(cues), "calibration_scores": relative,
            "calibration_sha256": before["sha256"]}


def adapt(model, arm, seed, args):
    episodes = {"old": fixed_set("continual_eval", 512, args.eval_size),
                "new": fixed_set("continual_eval", 512, args.eval_size, rule=1),
                "new_short": fixed_set("continual_eval", 64, args.eval_size, rule=1)}
    modes = ("finetune", "protect_grow") if arm == "selfgen_global" else ("finetune",)
    rows = []
    for mode in modes:
        work = copy.deepcopy(model)
        protected = []
        if mode == "protect_grow":
            protected = work.hubs().tolist()
            work.protected[protected] = True
        optimizer = optimizer_for(work, args.adapt_lr)
        trace, hashes, degrees = [], [], []
        checkpoints = [step for step in ADAPT_CHECKPOINTS if step <= args.adapt_steps]
        if args.adapt_steps not in checkpoints:
            checkpoints.append(args.adapt_steps)
        for step in range(args.adapt_steps + 1):
            if step:
                gap, episode = episode_at(step, args.batch, seed, "continual_train")
                hashes.append([step, gap, episode.digest()])
                work.train()
                _, _, grown = train_step(work, optimizer, episode.tensors(DEVICE),
                                         mode == "protect_grow" and step % 16 == 0, .025)
                if grown:
                    degrees.append(topology(work, step, grown))
            if step in checkpoints:
                trace.append({"step": step, **{name: evaluate(work, episode)
                                               for name, episode in episodes.items()}})
        rows.append({"mode": mode, "lr": args.adapt_lr, "checkpoints": trace,
                     "batch_hashes": hashes, "topology": degrees,
                     "protected": protected})
        del work, optimizer
    return rows


def telemetry():
    return nvidia("--query-gpu=timestamp,name,driver_version,temperature.gpu,power.draw,"
                  "clocks.sm,clocks.mem,memory.used,memory.total,utilization.gpu",
                  "--format=csv,noheader,nounits")


def run_arm(root, arm, seed, args, training_only):
    guard_gpu()
    model = make_model(arm, seed).to(DEVICE)
    out = root / f"selfgen_memory_{arm}_s{seed}.json"
    print(f"START {arm} seed={seed} telemetry={telemetry()}", flush=True)
    optimizer = optimizer_for(model, args.lr)
    curves, degrees, hashes, durations = [], [], [], []
    dynamic = arm in ("selfgen_global", "selfgen_scaled")
    if isinstance(model, FreeTopoMemory):
        degrees.append(topology(model, 0))
    dev_size = min(args.eval_size, 128)
    dev = {gap: fixed_set("dev", gap, dev_size) for gap in (64, 256)}
    warm = copy.deepcopy(model)
    warm_optimizer = optimizer_for(warm, args.lr)
    for gap in TRAIN_GAPS:
        warm_batch = vehicle_batch(gap, args.batch, 737739 + gap).tensors(DEVICE)
        for _ in range(2):
            train_step(warm, warm_optimizer, warm_batch)
    del warm, warm_optimizer, warm_batch
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start_telemetry = telemetry()
    for step in range(1, args.steps + 1):
        gap, episode = episode_at(step, args.batch, seed)
        hashes.append([step, gap, episode.digest()])
        tensors = episode.tensors(DEVICE)
        probe = dynamic and 48 <= step <= args.steps * .9 and step % args.rewire_every == 0
        model.train()
        begin = clock()
        loss, norm, grown = train_step(model, optimizer, tensors, probe)
        seconds = clock() - begin
        durations.append(seconds)
        if grown is not None:
            degrees.append(topology(model, step, grown))
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            row = {"step": step, "gap": gap, "loss": float(loss), "unclipped_grad": float(norm),
                   "train_seconds": sum(durations), "telemetry": telemetry(),
                   "dev": {str(d): evaluate(model, e) for d, e in dev.items()}}
            curves.append(row)
            print(f"TRAIN {arm} s{seed} step={step} loss={row['loss']:.4f} "
                  f"dev64={row['dev']['64']['acc']:.4f} dev256={row['dev']['256']['acc']:.4f} "
                  f"train_s={row['train_seconds']:.2f}", flush=True)
    if isinstance(model, FreeTopoMemory):
        degrees.append(topology(model, args.steps))
    data = {"arm": arm, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
            "start_telemetry": start_telemetry, "training": curves, "topology": degrees,
            "train_batch_hashes": hashes, "step_seconds": durations, "active_macs": proxy_cost(model),
            "peak_training_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_training_reserved_bytes": torch.cuda.max_memory_reserved(),
            "test": {str(gap): evaluate(model, fixed_set("test", gap, args.eval_size))
                     for gap in TEST_GAPS}}
    print(f"TEST {arm} s{seed} {[(g, round(v['acc'], 4)) for g, v in data['test'].items()]}",
          flush=True)
    if not training_only:
        checkpoint = root / f"selfgen_memory_{arm}_s{seed}.pt"
        torch.save(model.state_dict(), checkpoint)
        data["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if seed == 0 and not args.skip_bench:
            data["stream_bench"] = stream_bench(model)
        if arm == "selfgen_global":
            data["interventions"] = interventions(model, seed, args.eval_size)
        if arm in ("selfgen_global", "mamba_matched", "transformer_matched"):
            data["adaptation"] = adapt(model, arm, seed, args)
    data["end_telemetry"] = telemetry()
    write_json(out, data)
    print(f"DONE {arm} seed={seed}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="selfgen_memory_results")
    parser.add_argument("--steps", type=int, default=960)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--eval-size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=.002)
    parser.add_argument("--adapt-lr", type=float, default=.0012)
    parser.add_argument("--adapt-steps", type=int, default=128)
    parser.add_argument("--rewire-every", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=80)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--training-only", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with exclusive(root):
        torch.backends.cuda.matmul.allow_tf32 = False
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA device is required")
        name = torch.cuda.get_device_name()
        if "5070 Ti" not in name:
            raise RuntimeError(f"Unexpected device: {name}")
        print(f"GPU {name}, torch={torch.__version__}, CUDA={torch.version.cuda}", flush=True)
        metadata = {"config": vars(args), "device": name, "torch": torch.__version__,
                    "cuda": torch.version.cuda, "telemetry_columns": [
                        "timestamp", "name", "driver", "temp_C", "power_W", "SM_MHz",
                        "VRAM_MHz", "memory_used_MiB", "memory_total_MiB", "gpu_util_percent"],
                    "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(Path(__file__).parent.glob("*.py"))},
                    "scope": "desktop-class RTX laptop GPU; offline synthetic vehicle-style study",
                    "stages": STAGES}
        run_info = root / "selfgen_memory_run.json"
        if run_info.exists() and json.loads(run_info.read_text(encoding="utf-8")) != json.loads(
                json.dumps(metadata)):
            raise RuntimeError("Output already belongs to a different run configuration")
        write_json(run_info, metadata)
        for seed in args.seeds:
            for arm in args.arms:
                out = root / f"selfgen_memory_{arm}_s{seed}.json"
                if out.exists():
                    print(f"RESUME skip {arm} seed={seed}", flush=True)
                    continue
                run_arm(root, arm, seed, args, args.training_only)
                gc.collect()
                torch.cuda.empty_cache()
        print("STUDY_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
