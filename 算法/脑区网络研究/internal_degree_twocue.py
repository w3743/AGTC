"""Allocate equal recurrent-edge budgets using a prior single-module wiring audit."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn.utils import parametrize

from internal_rewire import attach_rewire
from internal_rewire_twocue import (
    BackwardGraph, PRIMARY_GAPS, ROOT, SEEDS, TEST_GAPS, TRAIN_GAPS, backward,
    build_optdigits_freetopo, cue_groups, digest, evaluate, prepare, write,
)


ARMS = ("uniform", "targeted", "random", "bottom")
AUDIT_SEED, TEST_SEED = 202688000, 202699000
AUDIT_DRAWS = (81011, 81012, 81013)


def make_cases(seed, gaps, groups, device):
    cases = []
    for gap in gaps:
        rng = torch.Generator().manual_seed(seed + gap)
        x, y = cue_groups(gap, groups, rng)
        cases.append((gap, prepare(x, device), y.to(device)))
    return cases


def make_model(seed, device):
    torch.manual_seed(seed)
    model = build_optdigits_freetopo(5, 4, 12).to(device)
    decoder = nn.Linear(model.M * model.d, 8).to(device)
    return model, decoder


def prior_model(args, arm, seed):
    stem = f"{arm}_seed{seed}"
    path = args.prior / f"{stem}.pt"
    metadata = json.loads((args.prior / f"{stem}.json").read_text(encoding="utf-8"))
    if digest(path) != metadata["weights_sha256"]:
        raise ValueError(f"Unexpected prior checkpoint hash for {stem}")
    model, decoder = make_model(seed, args.device)
    ctl = attach_rewire(model, arm=arm, seed=seed, degree=4)
    weights = torch.load(path, map_location=args.device, weights_only=True)
    model.load_state_dict(weights["model"])
    decoder.load_state_dict(weights["decoder"])
    return model, decoder, ctl


def joint_mean(rows, gaps=PRIMARY_GAPS):
    return sum(row["joint"] for row in rows if row["gap"] in gaps) / len(gaps)


@contextmanager
def shuffle_module(model, ctl, module, seed):
    mask = ctl.mask[module]
    d = model.d
    weight = model.parametrizations.W_cell.original[module, :, -d:]
    rng = torch.Generator().manual_seed(seed)
    saved_mask, saved_weight = mask.clone(), weight.detach().clone()
    on_cpu = saved_mask.cpu()
    order = torch.rand(on_cpu.shape, generator=rng).argsort(dim=-1)
    unchanged = on_cpu.gather(1, order).eq(on_cpu).all(1)
    while unchanged.any():
        order[unchanged] = torch.rand(on_cpu[unchanged].shape, generator=rng).argsort(dim=-1)
        unchanged = on_cpu.gather(1, order).eq(on_cpu).all(1)
    order = order.to(mask.device)
    with torch.no_grad():
        mask.copy_(saved_mask.gather(1, order))
        weight.copy_(saved_weight.gather(1, order.repeat(2, 1)))
    try:
        yield
    finally:
        with torch.no_grad():
            mask.copy_(saved_mask)
            weight.copy_(saved_weight)


def audit_modules(args, seed, cases):
    model, decoder, ctl = prior_model(args, "fixed", seed)
    baseline = evaluate(model, decoder, cases)
    gaps = tuple(gap for gap, _, _ in cases)
    before = joint_mean(baseline, gaps)
    audit = []
    for module in range(model.M):
        scores = []
        for draw in AUDIT_DRAWS:
            with shuffle_module(model, ctl, module, draw):
                scores.append(evaluate(model, decoder, cases))
        drops = [before - joint_mean(rows, gaps) for rows in scores]
        audit.append(dict(module=module, drops=drops, mean_drop=sum(drops) / len(drops), scores=scores))
    rank = sorted(range(model.M), key=lambda module: (-audit[module]["mean_drop"], module))
    return dict(seed=seed, baseline=baseline, modules=audit, rank=rank)


def degrees_for(arm, seed, rank):
    if arm == "uniform":
        return [5] * 16
    rng = torch.Generator().manual_seed(seed + 11471)
    selected = {"targeted": rank[:4], "bottom": rank[-4:],
                "random": torch.randperm(16, generator=rng)[:4].tolist()}[arm]
    return [8 if module in selected else 4 for module in range(16)]


@torch.no_grad()
def assign_degrees(model, seed, degrees):
    raw = model.W_cell.detach().clone()
    ctl = attach_rewire(model, arm="fixed", seed=seed, degree=4)
    order = torch.rand(ctl.mask.shape, generator=torch.Generator().manual_seed(seed)).argsort(-1)
    keep = torch.arange(model.d) < torch.tensor(degrees)[:, None, None]
    support = torch.zeros_like(ctl.mask, device="cpu").scatter_(-1, order, keep.expand_as(order))
    if not torch.equal(support.sum(-1), torch.tensor(degrees)[:, None].expand(-1, model.d)):
        raise RuntimeError("Incorrect per-module degree")
    if int(support.sum()) != 960 or not bool((support.to(ctl.mask.device) | ~ctl.mask).all()):
        raise RuntimeError("Incorrect budget or missing common four-edge support")
    ctl.mask.copy_(support)
    raw[..., -model.d:].masked_fill_(~ctl.mask.repeat(1, 2, 1), 0)
    model.parametrizations.W_cell.original.copy_(raw)
    return sha256(support.numpy().tobytes()).hexdigest()


def fit(args, seed, arm, degrees, dev):
    model, decoder = make_model(seed, args.device)
    initial = sha256()
    for parameter in [*model.parameters(), *decoder.parameters()]:
        initial.update(parameter.detach().cpu().numpy().tobytes())
    mask_hash = assign_degrees(model, seed, degrees)
    parameters = [*model.parameters(), *decoder.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=0.002, fused=args.device == "cuda")
    rng = torch.Generator().manual_seed(seed + 49719)
    data_hash = sha256()
    graphs, curve = {}, []
    training_seconds = 0.0
    started = perf_counter()
    for step in range(1, 961):
        gaps = (0,) if step <= 120 else (0, 4) if step <= 360 else TRAIN_GAPS
        gap = gaps[(step + seed) % len(gaps)]
        x, y = cue_groups(gap, 8, rng)
        data_hash.update(x.numpy().tobytes())
        data_hash.update(y.numpy().tobytes())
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
        nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        if step in (120, 240, 360, 480, 720, 960):
            if args.device == "cuda":
                torch.cuda.synchronize()
            training_seconds += perf_counter() - started
            scores = evaluate(model, decoder, dev)
            curve.append(dict(step=step, development=scores, training_seconds=training_seconds))
            started = perf_counter()
    previous = json.loads((args.prior / f"fixed_seed{seed}.json").read_text(encoding="utf-8"))
    if data_hash.hexdigest() != previous["train_sha256"]:
        raise RuntimeError("Training data differs from the previous experiment")
    path = args.out / f"{arm}_seed{seed}.pt"
    temp = path.with_suffix(".pt.tmp")
    torch.save(dict(model=model.state_dict(), decoder=decoder.state_dict(), degrees=degrees), temp)
    temp.replace(path)
    result = dict(arm=arm, seed=seed, degrees=degrees, active_edges=960, curve=curve,
                  train_sha256=data_hash.hexdigest(), raw_initial_sha256=initial.hexdigest(),
                  mask_sha256=mask_hash, weights_sha256=digest(path))
    write(path.with_suffix(".json"), result)
    print(f"Trained {arm} seed {seed} in {training_seconds:.1f}s", flush=True)
    return result


def sealed_test(args, row, cases):
    arm, seed = row["arm"], row["seed"]
    path = args.out / f"{arm}_seed{seed}.pt"
    if digest(path) != row["weights_sha256"]:
        raise RuntimeError(f"Unexpected checkpoint hash for {path}")
    model, decoder = make_model(seed, args.device)
    assign_degrees(model, seed, row["degrees"])
    weights = torch.load(path, map_location=args.device, weights_only=True)
    model.load_state_dict(weights["model"])
    decoder.load_state_dict(weights["decoder"])
    scores = evaluate(model, decoder, cases, raw=True)
    write(path.with_suffix(".test.json"), scores)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=ROOT / "runs/internal_rewire_twocue_v1")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/internal_degree_twocue_v1")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    sources = [Path(__file__), ROOT / "internal_rewire_twocue.py", ROOT / "internal_rewire.py",
               ROOT / "freetopo_can.py", ROOT / "optdigits_k_schedule_study.py",
               ROOT / "public_sequence_bench.py", ROOT.parent / "rnn研究/experiments/evolving_rnn_two_cues.py"]
    config = dict(audit_seed=AUDIT_SEED, test_seed=TEST_SEED, audit_gaps=(64, 128, 256),
                  audit_groups=64, test_groups=128, audit_draws=AUDIT_DRAWS, budget=960,
                  steps=960, arms=ARMS, seeds=SEEDS, device=args.device, torch=str(torch.__version__),
                  hardware=torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                  source_sha256={path.name: digest(path) for path in sources})
    protocol = args.out / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text(encoding="utf-8")) != json.loads(json.dumps(config)):
        raise RuntimeError("This directory contains a different protocol")
    write(protocol, config)
    audit_cases = make_cases(AUDIT_SEED, config["audit_gaps"], config["audit_groups"], args.device)
    dev = make_cases(AUDIT_SEED + 2000, (0, 4, 16, 32, 64), 64, args.device)
    training = []
    for seed in SEEDS:
        path = args.out / f"module_audit_seed{seed}.json"
        if path.exists():
            audit = json.loads(path.read_text(encoding="utf-8"))
        else:
            audit = audit_modules(args, seed, audit_cases)
            write(path, audit)
        print(f"Audit seed {seed}, top modules {audit['rank'][:4]}", flush=True)
        for offset in range(len(ARMS)):
            arm = ARMS[(offset + seed) % len(ARMS)]
            path = args.out / f"{arm}_seed{seed}.json"
            degrees = degrees_for(arm, seed, audit["rank"])
            row = json.loads(path.read_text(encoding="utf-8")) if path.exists() else fit(args, seed, arm, degrees, dev)
            if row["degrees"] != degrees:
                raise RuntimeError("Saved allocation differs from protocol")
            training.append(row)
        if len({row["raw_initial_sha256"] for row in training if row["seed"] == seed}) != 1:
            raise RuntimeError("Unpaired initialization")
    cases = make_cases(TEST_SEED, TEST_GAPS, config["test_groups"], args.device)
    summary = []
    for row in training:
        scores = sealed_test(args, row, cases)
        summary.append(dict(arm=row["arm"], seed=row["seed"], primary=joint_mean(scores),
                            by_gap=[dict(gap=score["gap"], joint=score["joint"]) for score in scores]))
    for arm in ("dense", "fixed"):
        for seed in SEEDS:
            model, decoder, _ = prior_model(args, arm, seed)
            scores = evaluate(model, decoder, cases, raw=True)
            write(args.out / f"{arm}_seed{seed}.test.json", scores)
            summary.append(dict(arm=arm, seed=seed, primary=joint_mean(scores),
                                by_gap=[dict(gap=score["gap"], joint=score["joint"]) for score in scores]))
    write(args.out / "summary.json", summary)
    print("Completed sealed test", flush=True)


if __name__ == "__main__":
    main()
