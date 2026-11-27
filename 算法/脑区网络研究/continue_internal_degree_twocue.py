"""Test whether module sensitivity is useful when learned roles are preserved."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn.utils import parametrize

from internal_degree_twocue import (
    ARMS, TEST_SEED, assign_degrees, joint_mean, make_cases, make_model, prior_model,
)
from internal_rewire_twocue import (
    BackwardGraph, ROOT, SEEDS, TEST_GAPS, TRAIN_GAPS, backward, cue_groups, digest,
    evaluate, prepare, write,
)


STEPS = 240
ARMS_WITH_CONTROL = ("unchanged", *ARMS)


def expand(args, arm, seed, degrees):
    prior, decoder, previous = prior_model(args, "fixed", seed)
    if arm == "unchanged":
        return prior, decoder, previous.mask
    model, _ = make_model(seed, args.device)
    assign_degrees(model, seed, degrees)
    mask = model.parametrizations.W_cell[0].mask
    if not bool((mask | ~previous.mask).all()):
        raise RuntimeError("Expanded support must include all old active edges")
    weights = prior.state_dict()
    key = "parametrizations.W_cell.0.mask"
    weights[key] = mask
    model.load_state_dict(weights)
    # All dormant weights in the reference checkpoint were zero. The added
    # edges must therefore have precisely zero contribution before training.
    if not torch.equal(model.W_cell, prior.W_cell):
        raise RuntimeError("Expansion must preserve the function at step zero")
    return model, decoder, mask


def fit(args, seed, arm, cases, degrees):
    model, decoder, mask = expand(args, arm, seed, degrees)
    parameters = [*model.parameters(), *decoder.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=0.002, fused=args.device == "cuda")
    data_rng = torch.Generator().manual_seed(seed + 149719)
    torch.manual_seed(seed + 18013)
    fingerprints, graphs = sha256(), {}
    initial = evaluate(model, decoder, cases)
    for step in range(STEPS):
        gap = TRAIN_GAPS[(step + seed) % len(TRAIN_GAPS)]
        x, y = cue_groups(gap, 8, data_rng)
        fingerprints.update(x.numpy().tobytes())
        fingerprints.update(y.numpy().tobytes())
        inputs = (*prepare(x, args.device), y.to(args.device).flatten(0, 1))
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if args.device == "cuda":
            if gap not in graphs:
                graphs[gap] = BackwardGraph(model, decoder, inputs, parameters, optimizer)
            graphs[gap].replay(inputs, parameters)
        else:
            with parametrize.cached():
                backward(model, decoder, *inputs)
        nn_grad = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
    if not bool(torch.isfinite(nn_grad)):
        raise RuntimeError("Nonfinite final gradient")
    final = evaluate(model, decoder, cases, raw=True)
    stem = args.out / f"{arm}_seed{seed}"
    temporary = stem.with_suffix(".pt.tmp")
    torch.save(dict(model=model.state_dict(), decoder=decoder.state_dict(), degrees=degrees), temporary)
    temporary.replace(stem.with_suffix(".pt"))
    return dict(seed=seed, arm=arm, steps=STEPS, degrees=degrees, active_edges=int(mask.sum()),
                train_sha256=fingerprints.hexdigest(), initial=initial, final=final,
                weights_sha256=digest(stem.with_suffix(".pt")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=ROOT / "runs/internal_rewire_twocue_v1")
    parser.add_argument("--cold", type=Path, default=ROOT / "runs/internal_degree_twocue_v1")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/internal_degree_twocue_v1/continued")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    protocol = dict(arms=ARMS_WITH_CONTROL, seeds=SEEDS, steps=STEPS, new_edges_initial=0,
                    original_edge_budget=768, expanded_edge_budget=960, train_seed_offset=149719,
                    test_seed=TEST_SEED, optimizer="AdamW restart, learning rate 0.002",
                    source_sha256=digest(Path(__file__)),
                    cold_protocol_sha256=digest(args.cold / "protocol.json"),
                    prior_protocol_sha256=digest(args.prior / "protocol.json"),
                    device=args.device, torch=str(torch.__version__))
    protocol_path = args.out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != json.loads(json.dumps(protocol)):
        raise RuntimeError("This directory contains a different protocol")
    write(protocol_path, protocol)
    cases = make_cases(TEST_SEED, TEST_GAPS, 128, args.device)
    summary = []
    for seed in SEEDS:
        group = []
        for arm in ARMS_WITH_CONTROL:
            path = args.out / f"{arm}_seed{seed}.json"
            cold = args.cold / f"{arm}_seed{seed}.json"
            degrees = [4] * 16 if arm == "unchanged" else json.loads(cold.read_text(encoding="utf-8"))["degrees"]
            if path.exists():
                result = json.loads(path.read_text(encoding="utf-8"))
                if digest(path.with_suffix(".pt")) != result["weights_sha256"] or result["degrees"] != degrees:
                    raise RuntimeError(f"Invalid existing continuation {path}")
            else:
                result = fit(args, seed, arm, cases, degrees)
                write(path, result)
            group.append(result)
            summary.append(dict(seed=seed, arm=arm, initial=joint_mean(result["initial"]),
                                final=joint_mean(result["final"]),
                                by_gap={row["gap"]: row["joint"] for row in result["final"]}))
            print(f"Continued {arm} seed {seed}: {summary[-1]['final']:.4f}", flush=True)
        if (len({row["train_sha256"] for row in group}) != 1
                or any(row["initial"] != group[0]["initial"] for row in group)):
            raise RuntimeError("Expected common starting predictions and training data")
    write(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
