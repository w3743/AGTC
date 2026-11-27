"""Paired checkpoint audit: long-span valid events, overwrite timing, packet loss."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from selfgen_memory_core import ARMS, EVENT_PREFIX, VALID, make_model, vehicle_batch
from selfgen_memory_study import DEVICE, SEEDS, evaluate, exclusive, write_json


SCENARIOS = ("late_overwrite", "staggered", "staggered_packet_loss")
GAPS = (512, 1024)


def schedule(base, gap, mode, seed):
    """Move whole observed packets without changing queried targets or sample pairing."""
    generator = torch.Generator().manual_seed(seed)
    packet = base.sensor[:, :EVENT_PREFIX, :12].clone()
    valid = base.sensor[:, :EVENT_PREFIX, VALID].bool().clone()
    if mode == "late_overwrite":
        base.sensor[:, 30:50, :12] = 0
        base.sensor[:, 30:50, VALID] = 0
    else:
        base.sensor[:, :EVENT_PREFIX, :12] = 0
        base.sensor[:, :EVENT_PREFIX, VALID] = 0
    size = len(base.answer)
    rows = torch.arange(size)
    length = EVENT_PREFIX + gap
    delivered_fraction = torch.zeros(size)
    ages = torch.full((size, 4), -1, dtype=torch.long)
    jitter = torch.randint(0, 8, (6, size, 1), generator=generator)
    if mode == "late_overwrite":
        starts = {3: EVENT_PREFIX + gap * 2 // 3, 4: EVENT_PREFIX + gap * 5 // 6}
    else:
        starts = {slot: round((length - 18) * f)
                  for slot, f in enumerate((.02, .18, .39, .58, .73, .87))}
    for slot in range(6):
        low, high = (10 * slot, 10 * slot + 10) if slot < 5 else (56, 64)
        accepted = valid[:, low:high]
        use = accepted.any(1)
        source = low + accepted.long().argmax(1)
        cue = packet[rows, source, :4].argmax(-1)
        width = 2 if mode == "staggered_packet_loss" else 8
        if slot in starts:
            delivered = torch.zeros(size, width, dtype=torch.long)
            if width == 2:
                delivered = torch.rand(size, 8, generator=generator).argsort(1)[:, :2].sort(1).values
            else:
                delivered = torch.arange(width).expand(size, -1)
            target = starts[slot] + jitter[slot] + delivered
            chosen = rows[use, None]
            base.sensor[chosen, target[use], :12] = packet[chosen,
                                                            source[use, None] + delivered[use]]
            base.sensor[chosen, target[use], VALID] = 1
            last = target.max(1).values
        else:
            last = source + 7
        ages[rows[use], cue[use]] = length - 1 - last[use]
        delivered_fraction += use * width
    if not (base.last_value.gather(1, base.query[..., 12:16].argmax(-1)) == base.answer).all():
        raise RuntimeError("Scheduling changed the query target")
    # Decode the scheduled stream directly and validate each present event.
    recovered = torch.full_like(base.last_value, -1)
    for times in (base.sensor[..., VALID] == 1).nonzero().split(64):
        for i, t in times.tolist():
            token = base.sensor[i, t]
            recovered[i, token[:4].argmax()] = token[4:12].argmax()
    if not torch.equal(recovered, base.last_value):
        raise RuntimeError("Observed scheduled events disagree with labels")
    counts = (base.sensor[..., VALID] == 1).sum(1)
    if not torch.equal(counts.float(), delivered_fraction):
        raise RuntimeError("Scheduled packet count disagrees with delivered count")
    return base, ages.gather(1, base.query[..., 12:16].argmax(-1))


def evaluate_ages(model, episode, age):
    predictions = []

    def collect(_model, _args, logits):
        predictions.append(logits.argmax(-1).cpu())

    with model.register_forward_hook(collect):
        metrics = evaluate(model, episode)
    hit = torch.cat(predictions) == episode.answer
    buckets = {}
    for low, high in ((0, 128), (128, 256), (256, 512), (512, 1024), (1024, 8192)):
        selected = (low <= age) & (age < high)
        n = int(selected.sum())
        correct = int((selected & hit).sum())
        buckets[f"{low}:{high}"] = {"n": n, "correct": correct,
                                    "acc": correct / n if n else None}
    return dict(metrics, age_buckets=buckets)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="selfgen_memory_results")
    p.add_argument("--size", type=int, default=384)
    args = p.parse_args()
    root = Path(args.results).resolve()
    torch.set_num_threads(2)
    sets = {}
    for mode in SCENARIOS:
        for gap in GAPS:
            base = vehicle_batch(gap, args.size, 71000000 + gap)
            sets[(mode, gap)] = schedule(base, gap, mode, 72000000 + gap)
    rows = []
    with exclusive(root):
        if "5070 Ti" not in torch.cuda.get_device_name():
            raise RuntimeError("Unexpected CUDA device")
        for arm in ARMS:
            for seed in SEEDS:
                checkpoint = root / f"selfgen_memory_{arm}_s{seed}.pt"
                record = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
                if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != record["checkpoint_sha256"]:
                    raise RuntimeError("Checkpoint digest mismatch")
                model = make_model(arm, seed).to(DEVICE)
                model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                results = []
                for (mode, gap), (episode, age) in sets.items():
                    results.append({"scenario": mode, "nominal_gap": gap,
                                    "age_min": int(age.min()), "age_mean": float(age.float().mean()),
                                    "age_max": int(age.max()), "age_ge_512": int((age >= 512).sum()),
                                    **evaluate_ages(model, episode, age)})
                rows.append({"arm": arm, "seed": seed, "results": results})
                print(arm, seed, [(r["scenario"], r["nominal_gap"], round(r["acc"], 3))
                                  for r in results], flush=True)
                del model
        write_json(root / "selfgen_memory_stress.json", rows)
    print("STRESS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
