"""Evaluate last-write recall on frozen MQAR checkpoints."""
import argparse
import hashlib
from pathlib import Path

import torch

from common import cache_write, configure
from sequence import FAMILIES, VOCAB, Sequence, mqar


@torch.inference_mode()
def run(args):
    configure(1023, args.device, 1)
    for length in args.lengths:
        for family in FAMILIES:
            for seed in (0, 1, 2):
                root = args.cache / f"mqar{length}-{family}-s{seed}"
                path = root / "checkpoint.pt"
                if not (root / "summary.json").is_file() or (root / "overwrite_audit.json").is_file():
                    continue
                model = Sequence(family, "mqar").to(args.device).eval()
                model.load_state_dict(torch.load(path, weights_only=True, map_location=args.device))
                rng = torch.Generator(device=args.device).manual_seed(38754)
                hit_last, hit_original, hit_other, count = 0, 0, 0, 0
                for begin in range(0, args.examples, 128):
                    count_batch = min(128, args.examples - begin)
                    x, targets, query, updated = mqar(length, count_batch, rng, args.device, overwrite=True)
                    pair = torch.arange(count_batch, device=args.device)
                    predicted = model(x, query).argmax(-1)
                    correct = predicted == targets
                    last = correct[pair, updated].sum().item()
                    hit_last += last
                    hit_other += correct.sum().item() - last
                    old = x[pair, 2*updated+1] - VOCAB//2
                    hit_original += (old == predicted[pair, updated]).sum().item()
                    count += len(x)
                result = dict(overwritten=hit_last/count, stale=hit_original/count,
                              other=hit_other/(count*(length//8-1)), examples=count,
                              checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                cache_write(root / "overwrite_audit.json", result)
                print(length, family, seed, result["overwritten"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".cache/axiomnet_v1"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--examples", type=int, default=2048)
    run(parser.parse_args())
