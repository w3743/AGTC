"""Train paired fixed-K Optdigits models with controlled internal connectivity."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import platform

import torch
from torch.nn.utils import parametrize

from internal_rewire import attach_rewire
from optdigits_k_schedule_study import (
    ARCHIVES, BATCH, LR, ROOT, SPLIT_SEED, build_optdigits_freetopo, evaluate,
    load_optdigits_or_custom, make_batch_schedule, parameter_count, timer, update,
    warm_device,
)
from optdigits_selfloop_study import route_rng_digest, tensor_digest


ARMS = ("dense", "fixed", "random", "gradient")
SHUFFLE_SEEDS = (81001, 81002, 81003)
SOURCE_FILES = (
    Path(__file__).name, "internal_rewire.py", "optdigits_k_schedule_study.py",
    "optdigits_selfloop_study.py", "freetopo_can.py", "public_sequence_bench.py",
    "baselines.py", "micro_agtc.py", "brain_audit.py",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=480)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--rewire-every", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--freeze", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=BATCH)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if min(args.steps, args.eval_every, args.rewire_every, args.batch_size, args.threads) < 1:
        parser.error("steps, intervals, batch size and threads must be positive")
    if min(args.warmup, args.freeze) < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("warmup and freeze must be nonnegative and LR must be positive")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        parser.error("seeds and arms must be unique")
    return args


def describe_mask(mask):
    indegrees = mask.sum(dim=-1)
    return dict(edges=int(mask.sum()), indegree_min=int(indegrees.min()),
                indegree_max=int(indegrees.max()), sha256=tensor_digest([("mask", mask)]))


def compare_predictions(original, changed, labels):
    before = original == labels
    after = changed == labels
    return dict(predictions_changed=int((original != changed).sum()),
                correct_to_wrong=int((before & ~after).sum()),
                wrong_to_correct=int((~before & after).sum()))


def untouched_parameter_digest(model):
    values = [("W_cell_x_c", model.W_cell[:, :, :2 * model.d])]
    values.extend((name, value) for name, value in model.named_parameters()
                  if name not in ("W_cell", "parametrizations.W_cell.original"))
    return tensor_digest(values)


def recurrent_values(model, mask):
    cell = model.W_cell[:, :, -model.d:]
    return cell.masked_select(mask.repeat(1, 2, 1)).reshape(model.M, 2 * model.d, 4)


def weight_pair_digest(values):
    gates, candidates = values.chunk(2, dim=1)
    candidate_order = candidates.argsort(dim=-1, stable=True)
    gates = gates.gather(-1, candidate_order)
    candidates = candidates.gather(-1, candidate_order)
    order = gates.argsort(dim=-1, stable=True)
    return tensor_digest([("gate", gates.gather(-1, order)), ("candidate", candidates.gather(-1, order))])


def evaluate_test(model, controller, arm, split):
    test, prediction = evaluate(model, split, return_predictions=True)
    if arm == "dense":
        return test, []
    initial_mask = controller.mask.clone()
    initial_parameters = tensor_digest(model.named_parameters())
    original_pairs = weight_pair_digest(recurrent_values(model, initial_mask))
    results = []
    for seed in SHUFFLE_SEEDS:
        with controller.shuffled(seed=seed):
            mask = describe_mask(controller.mask)
            if mask["indegree_min"] != 4 or mask["indegree_max"] != 4:
                raise RuntimeError("The intervention did not preserve indegree four")
            shuffled_pairs = weight_pair_digest(recurrent_values(model, controller.mask))
            if original_pairs != shuffled_pairs:
                raise RuntimeError("The intervention did not preserve paired internal weights per target")
            replaced = int((initial_mask & ~controller.mask).sum())
            shuffled_test, shuffled_prediction = evaluate(model, split, return_predictions=True)
        if not torch.equal(initial_mask, controller.mask):
            raise RuntimeError("The intervention did not restore the final mask")
        if tensor_digest(model.named_parameters()) != initial_parameters:
            raise RuntimeError("The intervention did not restore the final parameters")
        results.append(dict(seed=seed, mask=mask, original_edges_replaced=replaced,
                            weight_pairs_sha256=shuffled_pairs,
                            test=shuffled_test, **compare_predictions(prediction, shuffled_prediction, split[1])))
    return test, results


def train_arm(args, arm, seed, data, classes, schedule, digest, checkpoints, rewire_steps):
    x, y = data[0]
    torch.manual_seed(seed)
    model = build_optdigits_freetopo(5, classes, x.shape[-1]).to(x.device)
    base_parameters = tensor_digest(model.named_parameters())
    controller = attach_rewire(model, arm=arm, seed=seed, degree=4)
    initial_mask = describe_mask(controller.mask) if arm != "dense" else None
    initial_parameters = tensor_digest(model.named_parameters())
    initial_untouched = untouched_parameter_digest(model)
    initial_route_rng = route_rng_digest(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    elapsed, previous = 0.0, 0
    curve, rewires = [], []
    for end in checkpoints:
        model.train()
        start = timer(x.device)
        for step in range(previous + 1, end + 1):
            ids = schedule[step - 1]
            rewire = arm in ("random", "gradient") and step in rewire_steps
            capture = nullcontext() if arm == "dense" else parametrize.cached()
            if rewire:
                capture = controller.capture_gradients(step, args.rewire_every)
            with capture:
                loss = update(model, optimizer, "hard_k5", x[ids], y[ids])
            if rewire:
                replaced = controller.maybe_rewire(optimizer, step, args.rewire_every)
                rewires.append(dict(step=step, replaced=replaced, mask=controller.mask.clone()))
        elapsed += timer(x.device) - start
        previous = end
        val = evaluate(model, data[1])
        curve.append(dict(step=end, train_seconds=elapsed, train_batch_loss=float(loss),
                          val_acc=val["accuracy"], val_correct=val["correct"],
                          val_count=val["count"], mean_k=val["mean_k"]))
        print(f"{arm} seed={seed} step={end} val={val['accuracy']:.4f} "
              f"train_seconds={elapsed:.2f}", flush=True)

    for event in rewires:
        event["mask"] = describe_mask(event["mask"])
    final_test, shuffled = evaluate_test(model, controller, arm, data[2])
    slots = parameter_count(model)
    active = slots - (2 * (model.M * model.d * model.d - initial_mask["edges"]) if initial_mask else 0)
    result = dict(arm=arm, seed=seed, parameters=slots, unmasked_parameters=active, optimizer_updates=args.steps,
                  initial_base_parameters_sha256=base_parameters, initial_parameters_sha256=initial_parameters,
                  initial_untouched_parameters_sha256=initial_untouched,
                  final_parameters_sha256=tensor_digest(model.named_parameters()),
                  initial_route_rng_sha256=initial_route_rng, final_route_rng_sha256=route_rng_digest(x.device),
                  initial_mask=initial_mask, final_mask=describe_mask(controller.mask) if arm != "dense" else None,
                  route_noise_std=model.route_noise_std, batch_schedule_sha256=digest, curve=curve,
                  rewires=rewires, final_test=final_test, shuffled_test=shuffled)
    hit = next((row for row in curve if 5 * row["val_correct"] >= 4 * row["val_count"]), None)
    result["first_val_at_80"] = None if hit is None else {key: hit[key] for key in ("step", "train_seconds")}
    path = args.out / f"{arm}_seed{seed}.pt"
    pending = path.with_suffix(".pt.tmp")
    torch.save(dict(model_state_dict=model.cpu().state_dict(), arm=arm, seed=seed, step=args.steps,
                    model_kwargs=dict(k_init=5, classes=classes, patch_size=x.shape[-1]),
                    mask_metadata=result["final_mask"]), pending)
    pending.replace(path)
    result["checkpoint"] = path.name
    result["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def run_study(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    data, classes = load_optdigits_or_custom(args.cache)
    split_hashes = {name: tensor_digest([("x", x), ("y", y)])
                    for name, (x, y) in zip(("train", "val", "test"), data)}
    data = [(x.to(device), y.to(device)) for x, y in data]
    checkpoints = sorted({*range(args.eval_every, args.steps + 1, args.eval_every), args.steps})
    rewire_steps = set(range(args.rewire_every, args.steps - args.freeze + 1, args.rewire_every))
    rewire_steps = {step for step in rewire_steps if step >= args.warmup}
    metadata = dict(dataset="Optdigits", classes=classes, archive_sha256=ARCHIVES["Optdigits"],
                    split_seed=SPLIT_SEED, split_sizes=[len(y) for _, y in data], split_sha256=split_hashes,
                    patch_size=data[0][0].shape[-1], sequence_length=data[0][0].shape[1],
                    device=str(device), hardware_name=(torch.cuda.get_device_name(device) if device.type == "cuda"
                                                       else platform.processor()),
                    torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                    platform=platform.platform(), readout="mean", active_k=5, degree=4,
                    checkpoint_steps=checkpoints, rewire_steps=sorted(rewire_steps), shuffle_seeds=SHUFFLE_SEEDS,
                    config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                    source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                   for name in SOURCE_FILES})
    args.out.mkdir(parents=True, exist_ok=True)
    warm_device(data, classes, args, device)
    for i, seed in enumerate(args.seeds):
        schedule, digest = make_batch_schedule(seed, len(data[0][1]), args.steps, args.batch_size)
        schedule = schedule.to(device)
        offset = i % len(args.arms)
        for arm in args.arms[offset:] + args.arms[:offset]:
            result = train_arm(args, arm, seed, data, classes, schedule, digest, checkpoints, rewire_steps)
            path = args.out / f"{arm}_seed{seed}.json"
            pending = path.with_suffix(".json.tmp")
            pending.write_text(json.dumps(dict(**metadata, **result), indent=2, allow_nan=False) + "\n",
                               encoding="utf-8")
            pending.replace(path)
            print(f"saved {path} test={result['final_test']['accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    run_study(parse_args())
