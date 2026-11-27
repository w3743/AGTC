"""Paired FreeTopo budget/readout experiment. Choose one final readout on validation."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from public_sequence_bench import (ARCHIVES, BATCH, LR, STEPS, baseline, evaluate,
                                   forward, freetopo, load_data, parameter_count)


READOUTS = ("mean", "mean_last")
SEEDS = (0, 1, 2)


def run_arm(data, classes, seed, readout, original_steps, arch):
    x, y = data[0]
    torch.manual_seed(seed)
    if arch in ("adaptive", "fixed"):
        model = freetopo(arch == "adaptive", classes, x.shape[-1])
    else:
        with torch.random.fork_rng(devices=[]):
            target = parameter_count(freetopo(True, classes, x.shape[-1]))
        model = baseline(arch, classes, target, x.shape[-1])
    model = model.to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    batches = torch.Generator().manual_seed(10000 + seed)
    validation = {}
    best_score = -1
    original_weights = None
    for step in range(1, 2 * original_steps + 1):
        model.train()
        ids = torch.randint(len(x), (BATCH,), generator=batches).to(x.device)
        scores, pred, routing, _ = forward(model, x[ids], readout)
        loss = F.cross_entropy(scores, y[ids]) + 0.1 * pred + 0.1 * routing
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % (original_steps // 4) == 0:
            val = evaluate(model, data[1], readout)
            validation[step] = val
            if readout == "mean" and step <= original_steps and val["correct"] > best_score:
                best_score = val["correct"]
                original_weights = copy.deepcopy(model.state_dict())
    return model, original_weights, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=ARCHIVES, required=True)
    parser.add_argument("--model", choices=("adaptive", "fixed", "mamba", "transformer"), default="adaptive")
    parser.add_argument("--curve-only", action="store_true",
                        help="Record validation checkpoints for the common mean readout without scoring test.")
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    splits, classes = load_data(args.dataset, args.cache)
    data = [(x.to(args.device), y.to(args.device)) for x, y in splits]
    original_steps = 240 if args.dataset == "Optdigits" else STEPS
    history, models, originals = {}, {}, {}
    for readout in (("mean",) if args.curve_only else READOUTS):
        history[readout] = {}
        for seed in SEEDS:
            model, original, validation = run_arm(data, classes, seed, readout, original_steps, args.model)
            if not args.curve_only:
                models[readout, seed] = model
            if original is not None and not args.curve_only:
                originals[seed] = original
            history[readout][seed] = validation
            print(args.dataset, seed, readout, validation[original_steps]["correct"],
                  validation[2 * original_steps]["correct"], flush=True)

    # Fixed in advance: total validation successes over seeds at the doubled budget.
    # Ties retain the historical mean readout. Score the test split only after selection.
    selected = max(history, key=lambda r: sum(history[r][s][2*original_steps]["correct"] for s in SEEDS))
    improved, original = {}, {}
    for seed in (() if args.curve_only else SEEDS):
        improved[seed] = evaluate(models[selected, seed], data[2], selected)
        base = models["mean", seed]
        base.load_state_dict(originals[seed])
        original[seed] = evaluate(base, data[2])
    directory = Path(__file__).resolve().parent
    result = dict(dataset=args.dataset, model=args.model, device=args.device, torch=str(torch.__version__),
                  archive_sha256=ARCHIVES[args.dataset], original_steps=original_steps,
                  doubled_steps=2*original_steps, validation=history, selected=selected,
                  original_test=original, selected_test=improved,
                  source_sha256={name:hashlib.sha256((directory/name).read_bytes()).hexdigest()
                                 for name in ("public_sequence_bench.py","public_sequence_readout.py",
                                              "freetopo_can.py","baselines.py","micro_agtc.py")})
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.model == "adaptive" else "_" + args.model
    if args.curve_only:
        suffix += "_curve"
    path = args.out / (args.dataset + suffix + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    tmp.replace(path)
    print("selected", selected, "test counts", [v["correct"] for v in improved.values()], flush=True)


if __name__ == "__main__":
    main()
