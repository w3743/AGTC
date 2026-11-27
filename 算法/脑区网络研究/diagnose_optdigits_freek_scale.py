"""Validation-only probe of how router score scale changes sparsemax support."""
import argparse
import json
import tempfile
from pathlib import Path

import torch

from optdigits_freek_core import build_core, sparsemax
from public_sequence_bench import load_data


@torch.no_grad()
def replay(checkpoint, inputs, labels, scale=1.0):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_core(**saved["model_kwargs"])
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    recorded = []
    native_route = model._hard_route

    def scaled_route(scores, cardinality):
        recorded.append(scores.detach())
        return native_route(scores * scale, cardinality)

    model._hard_route = scaled_route
    predictions = []
    for chunk in inputs.split(64):
        state = model.initial_state(len(chunk))
        logits = []
        for row in chunk.unbind(1):
            state = model.step({"patch": row}, state).state
            logits.append(model.pre_action)
        predictions.append(torch.stack(logits).mean(0).argmax(1))
    raw = torch.cat(recorded)
    metrics = dict(score_std=raw.std(dim=1, unbiased=False).mean().item(),
                   mean_k=(sparsemax(raw * scale) > 0).sum(1).float().mean().item(),
                   correct=int(torch.cat(predictions).eq(labels).sum()), count=len(labels))
    return metrics, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path(__file__).parent / "runs/optdigits_freek_v1")
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        splits, _ = load_data("Optdigits", args.cache or Path(tmp))
        inputs, labels = splits[1]
        for seed in range(3):
            early, _ = replay(args.runs / f"free_seed{seed}_step60.pt", inputs, labels)
            path = args.runs / f"free_seed{seed}_step480.pt"
            late, raw = replay(path, inputs, labels)
            ratio = early["score_std"] / late["score_std"]
            # First hold the native states fixed. Then replay the full sequence
            # so changing an earlier mask can also affect later scores and states.
            frozen_k = (sparsemax(raw * ratio) > 0).sum(1).float().mean().item()
            rerun, _ = replay(path, inputs, labels, scale=ratio)
            results.append(dict(seed=seed, native60=early, native480=late, scale=ratio,
                                frozen_state_rescaled_k=frozen_k, rescaled_replay480=rerun))
    dest = args.runs / "validation_score_scale.json"
    dest.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
