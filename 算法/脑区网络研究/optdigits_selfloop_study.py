"""Compare masked and learnable zero-initialized graph self-loops at hard K=5."""
import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import torch

from optdigits_k_schedule_study import (
    ARCHIVES, BATCH, LR, ROOT, SPLIT_SEED, build_optdigits_freetopo, evaluate,
    load_optdigits_or_custom, make_batch_schedule, parameter_count, timer, update,
    warm_device,
)


ARMS = ("old", "self")
K = 5


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "agtc-ucr")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "optdigits_selfloop_v1")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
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
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        parser.error("seeds and arms must be unique")
    return args


def tensor_digest(tensors):
    digest = hashlib.sha256()
    for name, tensor in tensors:
        digest.update(repr((name, tuple(tensor.shape), str(tensor.dtype))).encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def initial_metrics(model, device):
    parameters = list(model.named_parameters())
    shared = [(name, value[model.off_diagonal] if name == "A_logits" else value)
              for name, value in parameters]
    return dict(initial_parameters_sha256=tensor_digest(parameters),
                initial_shared_parameters_sha256=tensor_digest(shared),
                initial_route_rng_sha256=route_rng_digest(device),
                initial_self_loop_logits=model.A_logits.diagonal().tolist(),
                initial_self_loop_weights=model.A.diagonal().tolist())


def route_rng_digest(device):
    state = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
    return tensor_digest([("route_rng", state)])


def evaluate_pair(model, split):
    original, original_pred = evaluate(model, split, readout="mean", return_predictions=True)
    if not model.allow_self_loops:
        return original, original, 0, 0, 0

    model.allow_self_loops = False
    try:
        # evaluate() calls forward() from a fresh zero state for every minibatch.
        masked, masked_pred = evaluate(model, split, readout="mean", return_predictions=True)
    finally:
        model.allow_self_loops = True
    _, labels = split
    old_correct, masked_correct = original_pred == labels, masked_pred == labels
    return (original, masked, int((original_pred != masked_pred).sum()),
            int((old_correct & ~masked_correct).sum()), int((~old_correct & masked_correct).sum()))


def train_arm(args, arm, seed, data, classes, schedule, digest, checkpoints, metadata):
    x, y = data[0]
    torch.manual_seed(seed)
    model = build_optdigits_freetopo(K, classes, x.shape[-1], allow_self_loops=(arm == "self"))
    model.to(x.device)
    initial = initial_metrics(model, x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    elapsed, previous = 0.0, 0
    curve = []
    for end in checkpoints:
        model.train()
        begin = timer(x.device)
        for ids in schedule[previous:end]:
            loss = update(model, optimizer, "hard_k5", x[ids], y[ids])
        elapsed += timer(x.device) - begin
        previous = end
        val, masked, changed, lost, gained = evaluate_pair(model, data[1])
        curve.append(dict(step=end, active_k=K, train_seconds=elapsed,
                          train_batch_loss=float(loss), val_acc=val["accuracy"],
                          val_correct=val["correct"], val_count=val["count"], mean_k=val["mean_k"],
                          val_acc_without_self_loops=masked["accuracy"],
                          val_correct_without_self_loops=masked["correct"],
                          val_predictions_changed=changed, val_correct_to_wrong=lost,
                          val_wrong_to_correct=gained, val_net_correct_change=gained - lost,
                          self_loop_weights=model.A.diagonal().tolist(),
                          self_loop_gradients=model.A_logits.grad.diagonal().tolist()))
        print(f"{arm} seed={seed} step={end} val={val['accuracy']:.4f} "
              f"masked={masked['accuracy']:.4f} train_seconds={elapsed:.2f}", flush=True)

    final_test, masked_test, changed, lost, gained = evaluate_pair(model, data[2])
    name = f"{arm}_seed{seed}"
    result = dict(**metadata, **initial, arm=arm, seed=seed, parameters=parameter_count(model),
                  trainable_self_loop_edges=model.M if model.allow_self_loops else 0,
                  batch_schedule_sha256=digest, final_route_rng_sha256=route_rng_digest(x.device),
                  route_noise_std=model.route_noise_std, curve=curve, final_test=final_test,
                  final_test_without_self_loops=masked_test, test_predictions_changed=changed,
                  test_correct_to_wrong=lost, test_wrong_to_correct=gained,
                  test_net_correct_change=gained - lost)
    if model.allow_self_loops:
        checkpoint = args.out / f"{name}.pt"
        pending = checkpoint.with_suffix(".pt.tmp")
        torch.save(dict(model_state_dict=model.cpu().state_dict(), step=args.steps, seed=seed,
                        config=metadata["config"], model_kwargs=dict(k_init=K, classes=classes,
                                                                   patch_size=x.shape[-1],
                                                                   allow_self_loops=True)), pending)
        pending.replace(checkpoint)
        result["checkpoint"] = checkpoint.name
        result["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    return result


def run_study(args, custom=None):
    torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    data, classes = load_optdigits_or_custom(args.cache, custom)
    split_hashes = {name: tensor_digest([("x", x), ("y", y)])
                    for name, (x, y) in zip(("train", "val", "test"), data)}
    data = [(x.to(device), y.to(device)) for x, y in data]
    checkpoints = sorted({*range(args.eval_every, args.steps + 1, args.eval_every),
                          min(60, args.steps), args.steps})
    sources = [Path(__file__), *(ROOT / filename for filename in (
        "optdigits_k_schedule_study.py", "freetopo_can.py", "public_sequence_bench.py",
        "baselines.py", "micro_agtc.py", "brain_audit.py"))]
    hardware = (torch.cuda.get_device_name(device) if device.type == "cuda"
                else platform.processor() or platform.machine())
    metadata = dict(dataset="Optdigits" if custom is None else "custom", classes=classes,
                    archive_sha256=ARCHIVES["Optdigits"] if custom is None else None,
                    split_seed=SPLIT_SEED if custom is None else None,
                    split_sizes=[len(y) for _, y in data], split_sha256=split_hashes,
                    patch_size=data[0][0].shape[-1], sequence_length=data[0][0].shape[1],
                    device=str(device), hardware_name=hardware, torch_version=str(torch.__version__),
                    readout="mean", checkpoint_steps=checkpoints,
                    config={key: str(value) if isinstance(value, Path) else value
                            for key, value in vars(args).items()},
                    source_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                   for path in sources})
    args.out.mkdir(parents=True, exist_ok=True)
    warm_device(data, classes, args, device)
    results = []
    for seed in args.seeds:
        schedule, digest = make_batch_schedule(seed, len(data[0][0]), args.steps, args.batch_size)
        schedule = schedule.to(device)
        for arm in args.arms:
            result = train_arm(args, arm, seed, data, classes, schedule, digest, checkpoints, metadata)
            output = args.out / f"{arm}_seed{seed}.json"
            pending = output.with_suffix(".json.tmp")
            pending.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
            pending.replace(output)
            results.append(result)
    return results


if __name__ == "__main__":
    run_study(parse_args())
