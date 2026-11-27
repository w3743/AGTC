"""Compare the original K=5 update with a 2+3 split using stale or refreshed messages."""
import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import torch

from optdigits_k_schedule_study import (
    ARCHIVES, BATCH, LR, ROOT, SPLIT_SEED, evaluate, load_optdigits_or_custom,
    make_batch_schedule, parameter_count, timer, update,
)
from optdigits_selfloop_study import route_rng_digest, tensor_digest
from optdigits_twophase_core import build_core


ARMS = ("old", "stale", "fresh")
K = 5
WEIGHT_DECAY = 0.01
SOURCE_FILES = (
    "optdigits_twophase_study.py", "optdigits_twophase_core.py", "optdigits_selfloop_study.py",
    "optdigits_k_schedule_study.py", "public_sequence_bench.py", "freetopo_can.py",
    "baselines.py", "micro_agtc.py", "brain_audit.py",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "agtc-ucr")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "optdigits_twophase_v1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=480)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=BATCH)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if min(args.steps, args.eval_every, args.batch_size, args.threads) < 1:
        parser.error("steps, eval-every, batch-size and threads must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be finite and positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique")
    return args


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def evaluated_split(model, split, arm):
    if arm != "fresh":
        return evaluate(model, split, readout="mean"), None, {}
    fresh, fresh_pred = evaluate(model, split, readout="mean", return_predictions=True)
    original = model.refresh_messages
    try:
        model.refresh_messages = False
        # The shared sequence evaluator starts each minibatch with zero state.
        stale, stale_pred = evaluate(model, split, readout="mean", return_predictions=True)
    finally:
        model.refresh_messages = original
    _, labels = split
    fresh_correct, stale_correct = fresh_pred == labels, stale_pred == labels
    lost = int((fresh_correct & ~stale_correct).sum())
    gained = int((~fresh_correct & stale_correct).sum())
    return fresh, stale, dict(predictions_changed=int((fresh_pred != stale_pred).sum()),
                             correct_to_wrong=lost, wrong_to_correct=gained,
                             net_correct_change=gained - lost)


def warm_device(data, classes, args):
    x, y = data[0]
    size = min(8, args.batch_size, len(x))
    for arm in ARMS:
        model = build_core(arm, classes, x.shape[-1]).to(x.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
        for _ in range(5):
            update(model, optimizer, "hard_k5", x[:size], y[:size])
    timer(x.device)


def train_arm(args, arm, seed, data, classes, schedule, digest, metadata, anchor):
    x, y = data[0]
    torch.manual_seed(seed)
    model = build_core(arm, classes, x.shape[-1]).to(x.device)
    paired = dict(parameters=parameter_count(model),
                  batch_schedule_sha256=digest,
                  initial_parameters_sha256=tensor_digest(model.named_parameters()),
                  initial_route_rng_sha256=route_rng_digest(x.device),
                  route_noise_std=model.route_noise_std)
    if anchor is not None and any(value != anchor[key] for key, value in paired.items()):
        raise RuntimeError(f"Initial pairing failed for {arm} seed={seed}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    elapsed, previous = 0.0, 0
    curve = []
    print(f"Starting {arm} seed={seed}", flush=True)
    for end in metadata["checkpoint_steps"]:
        model.train()
        begin = timer(x.device)
        for ids in schedule[previous:end]:
            loss = update(model, optimizer, "hard_k5", x[ids], y[ids])
        elapsed += timer(x.device) - begin
        previous = end
        rng_digest = route_rng_digest(x.device)
        if anchor is not None and rng_digest != anchor["curve"][len(curve)]["route_rng_sha256"]:
            raise RuntimeError(f"Route RNG pairing failed for {arm} seed={seed} step={end}")
        val, stale, flips = evaluated_split(model, data[1], arm)
        if rng_digest != route_rng_digest(x.device):
            raise RuntimeError(f"Validation advanced the route RNG for {arm} seed={seed} step={end}")
        row = dict(step=end, active_k=K, train_seconds=elapsed, train_batch_loss=float(loss),
                   val_acc=val["accuracy"], val_correct=val["correct"], val_count=val["count"],
                   mean_k=val["mean_k"], route_rng_sha256=rng_digest)
        message = f"{arm} seed={seed} step={end} val={val['correct']}/{val['count']}"
        if stale is not None:
            row.update(val_acc_at_stale=stale["accuracy"], val_correct_at_stale=stale["correct"],
                       **{f"val_{key}": value for key, value in flips.items()})
            message += f" at_stale={stale['correct']}/{stale['count']}"
        curve.append(row)
        print(f"{message} train_seconds={elapsed:.2f}", flush=True)

    final_test, stale_test, flips = evaluated_split(model, data[2], arm)
    final_rng = route_rng_digest(x.device)
    if final_rng != curve[-1]["route_rng_sha256"]:
        raise RuntimeError(f"Test advanced the route RNG for {arm} seed={seed}")
    result = dict(**metadata, **paired, arm=arm, seed=seed, curve=curve, final_test=final_test,
                  arm_position=metadata["arm_order"][str(seed)].index(arm) + 1,
                  final_route_rng_sha256=final_rng)
    if stale_test is not None:
        name = f"{arm}_seed{seed}"
        checkpoint = args.out / f"{name}.pt"
        pending = checkpoint.with_suffix(".pt.tmp")
        torch.save(dict(model_state_dict=model.cpu().state_dict(), step=args.steps, seed=seed,
                        config=metadata["config"], config_sha256=metadata["config_sha256"],
                        model_kwargs=dict(arm=arm, classes=classes, patch_size=x.shape[-1])), pending)
        pending.replace(checkpoint)
        result.update(final_test_at_stale=stale_test, checkpoint=checkpoint.name,
                      checkpoint_sha256=sha256(checkpoint),
                      **{f"test_{key}": value for key, value in flips.items()})
    return result


def run_study(args, custom=None):
    torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    data, classes = load_optdigits_or_custom(args.cache, custom)
    names = ("train", "val", "test")
    split_hashes = {name: tensor_digest([("x", x), ("y", y)])
                    for name, (x, y) in zip(names, data, strict=True)}
    data = [(x.to(device), y.to(device)) for x, y in data]
    checkpoints = sorted({*range(args.eval_every, args.steps + 1, args.eval_every),
                          min(60, args.steps), args.steps})
    arm_order = {}
    for position, seed in enumerate(args.seeds):
        rotation = position % len(ARMS)
        arm_order[str(seed)] = list(ARMS[rotation:] + ARMS[:rotation])
    config = dict(**{key: str(value) if isinstance(value, Path) else value
                     for key, value in vars(args).items()},
                  arm_order=arm_order, checkpoint_steps=checkpoints, readout="mean",
                  active_k=K, phase_sizes=[2, 3], optimizer="AdamW", weight_decay=WEIGHT_DECAY,
                  next_patch_loss_weight=0.1, route_loss_weight=0.1, max_grad_norm=1.0,
                  batch_schedule_seed_offset=10000,
                  dataset="Optdigits" if custom is None else "custom",
                  archive_sha256=ARCHIVES["Optdigits"] if custom is None else None,
                  split_seed=SPLIT_SEED if custom is None else None, split_sha256=split_hashes)
    config_bytes = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    hardware = (torch.cuda.get_device_name(device) if device.type == "cuda"
                else platform.processor() or platform.machine())
    metadata = {key: config[key] for key in ("dataset", "archive_sha256", "split_seed", "split_sha256",
                                              "readout", "checkpoint_steps", "arm_order")}
    metadata.update(classes=classes, split_sizes=[len(y) for _, y in data],
                    patch_size=data[0][0].shape[-1], sequence_length=data[0][0].shape[1],
                    device=str(device), hardware_name=hardware, torch_version=str(torch.__version__),
                    python_version=platform.python_version(), numpy_version=np.__version__,
                    cuda_version=torch.version.cuda, config=config,
                    config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                    source_sha256={name: sha256(ROOT / name) for name in SOURCE_FILES})
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "config.json").exists():
        raise FileExistsError(f"Choose a new output directory for this study: {args.out}")
    write_json(args.out / "config.json", metadata)
    print(f"{hardware} | config SHA256 {metadata['config_sha256']}", flush=True)
    warm_device(data, classes, args)
    results = []
    for seed in args.seeds:
        schedule, digest = make_batch_schedule(seed, len(data[0][0]), args.steps, args.batch_size)
        schedule = schedule.to(device)
        anchor = None
        for arm in arm_order[str(seed)]:
            result = train_arm(args, arm, seed, data, classes, schedule, digest, metadata, anchor)
            output = args.out / f"{arm}_seed{seed}.json"
            write_json(output, result)
            print(f"Saved {output} test={result['final_test']['correct']}/{result['final_test']['count']}",
                  flush=True)
            results.append(result)
            if anchor is None:
                anchor = result
    return results


if __name__ == "__main__":
    run_study(parse_args())
