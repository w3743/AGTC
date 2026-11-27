"""Pair fixed K=5, a learned sparsemax support, and a fixed training-budget control."""
import argparse
import copy
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from optdigits_freek_core import build_core
from optdigits_k_schedule_study import (
    ARCHIVES, BATCH, LR, ROOT, SPLIT_SEED, load_optdigits_or_custom,
    make_batch_schedule, parameter_count, timer,
)
from optdigits_selfloop_study import route_rng_digest, tensor_digest
from optdigits_twophase_study import sha256, write_json


ARMS = ("old5", "free", "fixed_matched")
MODULES = 16
WEIGHT_DECAY = 0.01
SOURCES = (
    "optdigits_freek_study.py", "optdigits_freek_core.py", "optdigits_selfloop_study.py",
    "optdigits_k_schedule_study.py", "optdigits_twophase_study.py", "optdigits_twophase_core.py",
    "public_sequence_bench.py", "freetopo_can.py", "baselines.py", "micro_agtc.py", "brain_audit.py",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "agtc-ucr")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "optdigits_freek_v1")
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


def forward_sequence(model, x, override=None):
    state = model.initial_state(len(x))
    logits, predictions, awake, clean, probs = [], [], [], [], []
    for position, patch in enumerate(x.unbind(1)):
        obs = {"patch": patch}
        if override is None:
            out = model.step(obs, state)
        else:
            k = override[:, position] if isinstance(override, torch.Tensor) else override
            out = model.step(obs, state, override_k=k)
        state = out.state
        logits.append(model.pre_action)
        awake.append(out.awake.detach().sum(-1))
        if model.training:
            predictions.append(out.world_pred)
            clean.append(out.hard_det)
            probs.append(out.wake_probs)
    scores = torch.stack(logits).mean(0)
    actual_k = torch.stack(awake, dim=1)
    if not model.training:
        return scores, actual_k
    hard = torch.stack(clean)
    next_loss = F.mse_loss(torch.stack(predictions[:-1], dim=1), x[:, 1:])
    route_loss = model.routing_regularizer(hard, torch.stack(probs))
    return scores, next_loss, route_loss, actual_k, hard.detach().sum(-1).transpose(0, 1)


def update(model, optimizer, x, y):
    scores, next_loss, route_loss, actual_k, clean_k = forward_sequence(model, x)
    loss = F.cross_entropy(scores, y) + 0.1 * next_loss + 0.1 * route_loss
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach(), actual_k, clean_k


def summarize_k(k, *, detailed=False):
    k = k.detach().cpu().numpy()
    if k.min() < 1 or k.max() > MODULES:
        raise ValueError("K must remain in the feasible support range")
    result = dict(mean=float(k.mean()), variance=float(k.var()), count=k.size,
                  total_active=int(k.sum()), histogram=np.bincount(k.ravel(), minlength=MODULES+1).tolist())
    if detailed:
        result.update(by_step_histogram=[np.bincount(column, minlength=MODULES+1).tolist()
                                         for column in k.T],
                      sample_sum_histogram=np.bincount(k.sum(axis=1), minlength=MODULES*k.shape[1]+1).tolist())
    return result


@torch.no_grad()
def evaluate(model, dataset, override=None):
    model.eval()
    x, y = dataset
    begin = timer(x.device)
    predictions, counts = [], []
    for start in range(0, len(x), 64):
        override_chunk = override[start:start + 64] if isinstance(override, torch.Tensor) else override
        scores, actual_k = forward_sequence(model, x[start:start + 64], override_chunk)
        predictions.append(scores.argmax(1))
        counts.append(actual_k)
    pred = torch.cat(predictions)
    k_values = torch.cat(counts)
    elapsed = timer(x.device) - begin
    k = summarize_k(k_values, detailed=True)
    correct = int((pred == y).sum())
    classes = model.action_head.out_features
    confusion = torch.bincount(y * classes + pred, minlength=classes**2).reshape(classes, -1).tolist()
    return (dict(correct=correct, count=len(y), accuracy=correct / len(y), confusion=confusion,
                 mean_k=k["mean"], k=k, seconds=elapsed), pred, k_values)


def evaluate_interventions(model, dataset, native, constant_k, permutation_seed):
    native_result, pred, k = native
    rng = torch.Generator(device="cpu").manual_seed(permutation_seed)
    indices = torch.stack([torch.randperm(len(k), generator=rng) for _ in range(k.shape[1])], dim=1)
    permuted_k = k.gather(0, indices.to(k.device))
    _, y = dataset
    original_correct = pred == y
    interventions = {}
    for mode, override in (("constant", constant_k), ("permuted", permuted_k)):
        result, changed_pred, actual_k = evaluate(model, dataset, override)
        intended_k = torch.full_like(k, override) if isinstance(override, int) else override
        if not torch.equal(actual_k, intended_k):
            raise RuntimeError(f"Evaluation did not apply the requested {mode} counts")
        new_correct = changed_pred == y
        lost = int((original_correct & ~new_correct).sum())
        gained = int((~original_correct & new_correct).sum())
        classes = model.action_head.out_features
        transitions = torch.bincount(pred * classes + changed_pred, minlength=classes**2)
        interventions[mode] = dict(**result, predictions_changed=int((pred != changed_pred).sum()),
                                   correct_to_wrong=lost, wrong_to_correct=gained,
                                   net_correct_change=gained - lost,
                                   prediction_transition_counts=transitions.reshape(classes, -1).tolist())
    permuted_stats = interventions["permuted"]["k"]
    for name in ("total_active", "by_step_histogram"):
        if permuted_stats[name] != native_result["k"][name]:
            raise RuntimeError(f"Row-position permutation changed {name}")
    interventions["constant"]["fixed_k"] = constant_k
    interventions["permuted"]["permutation_seed"] = permutation_seed
    interventions["permuted"]["counts_changed"] = int((permuted_k != k).sum())
    return interventions


def save_checkpoint(args, model, seed, step, classes, patch_size, metadata):
    path = args.out / f"free_seed{seed}_step{step}.pt"
    pending = path.with_suffix(".pt.tmp")
    torch.save(dict(model_state_dict={key: value.detach().cpu()
                                     for key, value in model.state_dict().items()},
                    step=step, seed=seed, config_sha256=metadata["config_sha256"],
                    model_kwargs=dict(arm="free", classes=classes, patch_size=patch_size)), pending)
    pending.replace(path)
    return dict(file=path.name, sha256=sha256(path))


def train_arm(args, arm, seed, data, classes, schedule, digest, metadata, anchor, fixed_k=None):
    x, y = data[0]
    torch.manual_seed(seed)
    model = build_core(arm, classes, x.shape[-1], **({"fixed_k": fixed_k} if arm == "fixed_matched" else {}))
    model.to(x.device)
    paired = dict(parameters=parameter_count(model), batch_schedule_sha256=digest,
                  initial_parameters_sha256=tensor_digest(model.named_parameters()),
                  initial_route_rng_sha256=route_rng_digest(x.device), route_noise_std=model.route_noise_std)
    if anchor is not None and any(value != anchor[key] for key, value in paired.items()):
        raise RuntimeError(f"Initial pairing failed for {arm} seed={seed}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    elapsed, previous, total_active = 0.0, 0, 0
    curve, checkpoints = [], {}
    print(f"Starting {arm} seed={seed} fixed_k={fixed_k}", flush=True)
    for end in metadata["checkpoint_steps"]:
        model.train()
        actual_counts, clean_counts = [], []
        begin = timer(x.device)
        for ids in schedule[previous:end]:
            loss, actual_k, clean_k = update(model, optimizer, x[ids], y[ids])
            actual_counts.append(actual_k)
            clean_counts.append(clean_k)
        interval = timer(x.device) - begin
        elapsed += interval
        previous = end
        train_k = summarize_k(torch.cat(actual_counts))
        train_clean_k = summarize_k(torch.cat(clean_counts))
        total_active += train_k["total_active"]
        rng_digest = route_rng_digest(x.device)
        if anchor is not None and rng_digest != anchor["curve"][len(curve)]["route_rng_sha256"]:
            raise RuntimeError(f"Route RNG pairing failed for {arm} seed={seed} step={end}")
        native = evaluate(model, data[1])
        val = native[0]
        row = dict(step=end, train_seconds=elapsed, train_interval_seconds=interval,
                   train_batch_loss=float(loss), examples_seen=end * args.batch_size,
                   train_k=train_k, train_clean_k=train_clean_k, train_cumulative_total_active=total_active,
                   val_acc=val["accuracy"], val_correct=val["correct"], val_count=val["count"],
                   mean_k=val["mean_k"], val_k=val["k"], val_seconds=val["seconds"],
                   route_rng_sha256=rng_digest)
        if arm == "free" and end in metadata["intervention_steps"]:
            constant_k = round(val["mean_k"])
            row["val_interventions"] = evaluate_interventions(model, data[1], native, constant_k,
                                                               1000000 + seed * 10000 + end * 2)
            checkpoints[str(end)] = save_checkpoint(args, model, seed, end, classes, x.shape[-1], metadata)
        if rng_digest != route_rng_digest(x.device):
            raise RuntimeError(f"Validation advanced the route RNG for {arm} seed={seed} step={end}")
        curve.append(row)
        print(f"{arm} seed={seed} step={end} val={val['correct']}/{val['count']} "
              f"train_K={train_k['mean']:.4f} val_K={val['mean_k']:.4f} train_seconds={elapsed:.2f}", flush=True)

    result = dict(**metadata, **paired, arm=arm, seed=seed, fixed_k=fixed_k,
                  arm_position=metadata["arm_order"][str(seed)].index(arm) + 1, curve=curve,
                  checkpoints=checkpoints)
    if arm == "free":
        count = sum(row["train_k"]["count"] for row in curve)
        mean_k = total_active / count
        result["matched_budget"] = dict(k=round(mean_k), training_mean_k=mean_k,
                                        training_count=count, total_active=total_active)
    native_test = evaluate(model, data[2])
    result["final_test"] = native_test[0]
    if arm == "free":
        result["test_interventions"] = evaluate_interventions(model, data[2], native_test,
                                                              round(curve[-1]["mean_k"]),
                                                              1000001 + seed * 10000 + args.steps * 2)
    result["final_route_rng_sha256"] = route_rng_digest(x.device)
    if result["final_route_rng_sha256"] != curve[-1]["route_rng_sha256"]:
        raise RuntimeError(f"Test advanced the route RNG for {arm} seed={seed}")
    return result


def warm_device(data, classes, args):
    x, y = data[0]
    size = min(8, args.batch_size, len(x))
    for arm in ARMS:
        kwargs = {"fixed_k": 6} if arm == "fixed_matched" else {}
        model = build_core(arm, classes, x.shape[-1], **kwargs).to(x.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
        for _ in range(5):
            update(model, optimizer, x[:size], y[:size])
    timer(x.device)


def run_study(args, custom=None):
    torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    data, classes = load_optdigits_or_custom(args.cache, custom)
    split_hashes = {name: tensor_digest((("x", x), ("y", y)))
                    for name, (x, y) in zip(("train", "val", "test"), data, strict=True)}
    data = [(x.to(device), y.to(device)) for x, y in data]
    intervention_steps = sorted({min(60, args.steps), args.steps})
    checkpoints = sorted({*range(args.eval_every, args.steps + 1, args.eval_every), *intervention_steps})
    arm_order = {str(seed): list(ARMS if position % 2 == 0 else ("free", "old5", "fixed_matched"))
                 for position, seed in enumerate(args.seeds)}
    config = dict(**{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                  arm_order=arm_order, checkpoint_steps=checkpoints, intervention_steps=intervention_steps,
                  readout="mean", message_scale=1 / math.sqrt(5), optimizer="AdamW", weight_decay=WEIGHT_DECAY,
                  next_patch_loss_weight=0.1, route_loss_weight=0.1, max_grad_norm=1.0,
                  batch_schedule_seed_offset=10000, matched_budget_basis="all actual noisy free training rows",
                  k_rounding="nearest integer, half to even", train_seconds_include_route_count_collection=True,
                  dataset="Optdigits" if custom is None else "custom",
                  archive_sha256=ARCHIVES["Optdigits"] if custom is None else None,
                  split_seed=SPLIT_SEED if custom is None else None, split_sha256=split_hashes)
    config_bytes = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    hardware = (torch.cuda.get_device_name(device) if device.type == "cuda"
                else platform.processor() or platform.machine())
    metadata = {key: config[key] for key in ("dataset", "archive_sha256", "split_seed", "split_sha256",
                                              "readout", "checkpoint_steps", "intervention_steps", "arm_order")}
    metadata.update(classes=classes, split_sizes=[len(y) for _, y in data],
                    patch_size=data[0][0].shape[-1], sequence_length=data[0][0].shape[1],
                    device=str(device), hardware_name=hardware, torch_version=str(torch.__version__),
                    python_version=platform.python_version(), numpy_version=np.__version__,
                    cuda_version=torch.version.cuda, config=config,
                    config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                    source_sha256={name: sha256(ROOT / name) for name in SOURCES})
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "config.json").exists():
        raise FileExistsError(f"Choose a new output directory: {args.out}")
    write_json(args.out / "config.json", metadata)
    print(f"{hardware} | config SHA256 {metadata['config_sha256']}", flush=True)
    warm_device(data, classes, args)
    results = []
    for seed in args.seeds:
        schedule, digest = make_batch_schedule(seed, len(data[0][0]), args.steps, args.batch_size)
        schedule = schedule.to(device)
        by_arm = {}
        for arm in arm_order[str(seed)]:
            budget = by_arm["free"]["matched_budget"] if arm == "fixed_matched" else None
            fixed_k = budget["k"] if budget else (5 if arm == "old5" else None)
            anchor = next(iter(by_arm.values()), None)
            if arm == "fixed_matched" and fixed_k == 5:
                result = copy.deepcopy(by_arm["old5"])
                result.update(arm=arm, arm_position=arm_order[str(seed)].index(arm) + 1,
                              reused_from_arm="old5")
            else:
                result = train_arm(args, arm, seed, data, classes, schedule, digest, metadata, anchor, fixed_k)
            if budget is not None:
                result["matched_budget"] = budget
            output = args.out / f"{arm}_seed{seed}.json"
            write_json(output, result)
            print(f"Saved {output} test={result['final_test']['correct']}/{result['final_test']['count']}", flush=True)
            by_arm[arm] = result
            results.append(result)
    return results


if __name__ == "__main__":
    run_study(parse_args())
