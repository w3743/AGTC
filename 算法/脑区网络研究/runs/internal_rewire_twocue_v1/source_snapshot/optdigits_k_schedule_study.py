"""Optdigits early-learning study with paired minibatches and mean readout."""
import argparse
import copy
import csv
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from public_sequence_bench import (
    ARCHIVES, BATCH, LR, MOD_DIM, SPLIT_SEED, FreeTopoCAN, SequenceFreeTopo,
    attach_heads, baseline, evaluate, forward, load_data, parameter_count,
)

CORE_ARMS = ("hard_k5", "dense_k16", "warmup_to_k5")
ARMS = (*CORE_ARMS, "transformer", "mamba")
THRESHOLDS = (60, 70, 80, 85, 88, 90, 92)
MILESTONES = (60, 80, 120, 200, 240, 360, 480)
CSV_FIELDS = ("arm", "seed", "step", "active_k", "train_seconds", "val_acc",
              "val_correct", "val_count", "mean_k", "val_acc_at_k5",
              "mean_k_at_k5", "train_batch_loss")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "agtc-ucr")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=480)
    p.add_argument("--warmup-steps", type=int, default=80)
    p.add_argument("--anneal-end", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=BATCH)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args(argv)
    if not 1 <= args.warmup_steps <= args.anneal_end <= args.steps:
        p.error("require 1 <= warmup_steps <= anneal_end <= steps")
    if min(args.eval_every, args.batch_size, args.threads) < 1:
        p.error("eval-every, batch-size and threads must be positive")
    if not (math.isfinite(args.lr) and args.lr > 0):
        p.error("lr must be finite and positive")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        p.error("seeds and arms must be unique")
    return args


def load_optdigits_or_custom(cache, custom=None):
    return load_data("Optdigits", cache) if custom is None else custom


def active_k_for_step(arm, step, warmup_steps, anneal_end, k_target=5, m=16) -> int:
    if arm == "hard_k5":
        return k_target
    if arm == "dense_k16":
        return m
    if arm != "warmup_to_k5":
        raise ValueError(f"No K schedule for {arm}")
    if step <= warmup_steps:
        return m
    if step > anneal_end:
        return k_target
    progress = (step - warmup_steps) / (anneal_end - warmup_steps)
    return max(k_target, min(m, round(m - progress * (m - k_target))))


def build_optdigits_freetopo(k_init: int, classes: int, patch_size: int, *,
                             allow_self_loops=False, model_class=SequenceFreeTopo):
    model = model_class(M=16, d=12, r=4, K=k_init, mod_dim=MOD_DIM, fwp_dim=4,
                        use_input_ema=True, use_pred_err=True, use_block_fwp=True,
                        use_signed_graph=True, use_adaptive_k=False,
                        allow_self_loops=allow_self_loops)
    model.err_router = nn.Linear(patch_size, 16)
    model.err_proj = nn.Linear(patch_size, 4 * MOD_DIM)
    nn.init.zeros_(model.err_router.weight)
    nn.init.zeros_(model.err_router.bias)
    nn.init.normal_(model.err_proj.weight, std=0.02)
    nn.init.zeros_(model.err_proj.bias)
    return attach_heads(model, classes, patch_size)


def make_batch_schedule(seed, n_train, steps, batch_size):
    rng = torch.Generator(device="cpu").manual_seed(10000 + seed)
    indices = torch.stack([torch.randint(n_train, (batch_size,), generator=rng, device="cpu")
                           for _ in range(steps)])
    return indices, hashlib.sha256(indices.numpy().tobytes()).hexdigest()


def set_k(model, k):
    model.K = k
    model.message_scale = 1.0 / math.sqrt(k)


@torch.no_grad()
def evaluate_at_k5(model, split):
    original = model.K, model.message_scale
    try:
        set_k(model, 5)
        return evaluate(model, split, readout="mean")
    finally:
        model.K, model.message_scale = original


def update(model, optimizer, arm, batch_x, batch_y):
    logits, next_loss, route_loss, _ = forward(model, batch_x, readout="mean")
    route_weight = 0.1 if isinstance(model, FreeTopoCAN) and model.K < model.M and arm != "dense_k16" else 0.0
    loss = F.cross_entropy(logits, batch_y) + 0.1 * next_loss + route_weight * route_loss
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach()


def timer(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def warm_device(data, classes, args, device):
    x, y = data[0]
    size = min(8, args.batch_size)
    batch_x, batch_y = x[:size].clone(), y[:size].clone()
    model = build_optdigits_freetopo(5, classes, x.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    for _ in range(5):
        update(model, opt, "hard_k5", batch_x, batch_y)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_arm(args, arm, seed, data, classes, schedule, digest, checkpoints, target):
    x, y = data[0]
    torch.manual_seed(seed)
    if arm in CORE_ARMS:
        model = build_optdigits_freetopo(5 if arm == "hard_k5" else 16, classes, x.shape[-1])
    else:
        model = baseline(arm, classes, target, x.shape[-1])
    model.to(x.device)
    count = parameter_count(model)
    if abs(count / target - 1) > 0.05:
        raise ValueError(f"{arm} parameter mismatch: {count} vs {target}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    elapsed, previous = 0.0, 0
    best = weights = None
    curve = []
    for end in checkpoints:
        model.train()
        start = timer(x.device)
        for step in range(previous + 1, end + 1):
            k = None
            if arm in CORE_ARMS:
                k = active_k_for_step(arm, step, args.warmup_steps, args.anneal_end)
                set_k(model, k)
            ids = schedule[step - 1]
            loss = update(model, optimizer, arm, x[ids], y[ids])
        elapsed += timer(x.device) - start
        previous = end
        val = evaluate(model, data[1], readout="mean")
        row = dict(step=end, active_k=k, train_seconds=elapsed, train_batch_loss=float(loss),
                   val_acc=val["accuracy"], val_correct=val["correct"], val_count=val["count"],
                   mean_k=val["mean_k"])
        if arm == "warmup_to_k5":
            sparse = evaluate_at_k5(model, data[1])
            row.update(val_acc_at_k5=sparse["accuracy"], val_correct_at_k5=sparse["correct"],
                       mean_k_at_k5=sparse["mean_k"])
        curve.append(row)
        eligible = arm != "warmup_to_k5" or (end >= args.anneal_end and k == 5)
        if eligible and (best is None or row["val_correct"] > best["val_correct"]):
            best, weights = row, copy.deepcopy(model.state_dict())
    if arm in CORE_ARMS:
        set_k(model, 16 if arm == "dense_k16" else 5)
    final_test = evaluate(model, data[2], readout="mean")
    best_test = None
    if weights is not None:
        model.load_state_dict(weights)
        best_test = evaluate(model, data[2], readout="mean")
    return dict(arm=arm, seed=seed, parameters=count, batch_schedule_sha256=digest,
                curve=curve, final_test=final_test, best_val_test=best_test,
                best_val_step=best and best["step"], best_val_acc=best and best["val_acc"],
                best_val_train_seconds=best and best["train_seconds"])


def stats(values):
    values = list(values)
    return dict(count=len(values), mean=statistics.mean(values) if values else None,
                std=statistics.stdev(values) if len(values) > 1 else (0.0 if values else None))


def threshold_times(runs, metric):
    result = {}
    correct = "val_correct_at_k5" if metric == "val_acc_at_k5" else "val_correct"
    for percent in THRESHOLDS:
        hits = {}
        for run in runs:
            # Integer comparison includes exact threshold ties despite float32 rounding.
            first = next((r for r in run["curve"] if 100*r[correct] >= percent*r["val_count"]), None)
            hits[str(run["seed"])] = first and {k: first[k] for k in ("step", "train_seconds")}
        reached = [h for h in hits.values() if h is not None]
        summary = dict(count_reached=len(reached), count_total=len(hits))
        for field in ("step", "train_seconds"):
            values = [hit[field] for hit in reached]
            summary[field] = dict(mean=statistics.mean(values) if values else None,
                                  median=statistics.median(values) if values else None)
        result[f"{percent/100:.2f}"] = dict(per_seed=hits, aggregate=summary)
    return result


def summarize(grouped):
    summaries, times = {}, {}
    for arm, runs in grouped.items():
        metrics = ["val_acc"]
        if arm == "warmup_to_k5":
            metrics.append("val_acc_at_k5")
        times[arm] = {metric: threshold_times(runs, metric) for metric in metrics}
        milestones = {}
        for rows in zip(*(r["curve"] for r in runs)):
            if rows[0]["step"] in MILESTONES:
                milestones[str(rows[0]["step"])] = {
                    key: stats(r[key] for r in rows) for key in [*metrics, "train_seconds"]}
        summary = dict(milestones=milestones, time_to_accuracy={
            m: {t: hit["aggregate"] for t, hit in table.items()} for m, table in times[arm].items()})
        for field in ("final_test", "best_val_test"):
            summary[field] = stats(r[field]["accuracy"] for r in runs if r[field] is not None)
        summaries[arm] = summary
    return summaries, times


def plot_curves(grouped, args, device_label):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from brain_audit import set_font

    with plt.rc_context():
        set_font()
        fig, (steps_ax, time_ax) = plt.subplots(1, 2, figsize=(13, 5), sharey=True,
                                               layout="constrained")
        steps_ax.axvspan(0, args.warmup_steps, color="gold", alpha=0.13, label="Warmup")
        steps_ax.axvspan(args.warmup_steps, args.anneal_end, color="gray", alpha=0.12, label="Anneal")
        for arm, runs in grouped.items():
            curves = [run["curve"] for run in runs]
            steps = [row["step"] for row in curves[0]]
            seconds = np.mean([[row["train_seconds"] for row in curve] for curve in curves], axis=0)
            metrics = ["val_acc", "val_acc_at_k5"] if arm == "warmup_to_k5" else ["val_acc"]
            for metric in metrics:
                sparse = metric == "val_acc_at_k5"
                values = np.array([[row[metric] for row in curve] for curve in curves])
                mean = values.mean(axis=0)
                std = values.std(axis=0, ddof=int(len(runs) > 1))
                for ax, axis_values in ((steps_ax, steps), (time_ax, seconds)):
                    color = f"C{ARMS.index(arm)}"
                    ax.plot(axis_values, mean, "--" if sparse else "-", color=color,
                            marker=".", label=arm + (" @ K=5" if sparse else ""))
                    ax.fill_between(axis_values, mean-std, mean+std, color=color, alpha=0.12)
        steps_ax.set(xlabel="Training step", ylabel="Validation accuracy", xlim=(0, args.steps),
                     title="A   Learning by update")
        time_ax.set(xlabel="Cumulative pure training time (s, mean across seeds)",
                    title="B   Learning by training time")
        time_ax.set_xlim(left=0)
        for ax in (steps_ax, time_ax):
            ax.grid(alpha=0.2)
        steps_ax.legend(fontsize=8, ncol=2)
        fig.suptitle(f"Optdigits K schedule  |  {device_label}")
        fig.savefig(args.out / "optdigits_k_schedule.png", dpi=150)
        plt.close(fig)


def run_study(args, custom=None):
    torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    data, classes = load_optdigits_or_custom(args.cache, custom)
    data = [(x.to(device), y.to(device)) for x, y in data]
    checkpoints = sorted({*range(args.eval_every, args.steps + 1, args.eval_every),
                          args.warmup_steps, args.anneal_end, args.steps})
    target = parameter_count(build_optdigits_freetopo(5, classes, data[0][0].shape[-1]))
    warm_device(data, classes, args, device)
    grouped = {arm: [] for arm in args.arms}
    digests = {}
    for seed in args.seeds:
        schedule, digest = make_batch_schedule(seed, len(data[0][0]), args.steps, args.batch_size)
        digests[str(seed)] = digest
        schedule = schedule.to(device)
        for arm in args.arms:
            grouped[arm].append(train_arm(args, arm, seed, data, classes, schedule, digest,
                                          checkpoints, target))
    sources = [Path(__file__), *(ROOT / f for f in ("public_sequence_bench.py", "freetopo_can.py",
                                                   "baselines.py", "micro_agtc.py", "brain_audit.py"))]
    hardware = (torch.cuda.get_device_name(device) if device.type == "cuda"
                else platform.processor() or platform.machine())
    results = dict(dataset="Optdigits" if custom is None else "custom", classes=classes,
                   archive_sha256=ARCHIVES["Optdigits"] if custom is None else None,
                   split_seed=SPLIT_SEED if custom is None else None,
                   split_sizes=[len(y) for _, y in data], patch_size=data[0][0].shape[-1],
                   sequence_length=data[0][0].shape[1], device=str(device), hardware_name=hardware,
                   torch_version=str(torch.__version__), readout="mean", checkpoint_steps=checkpoints,
                   target_parameters=target, batch_schedule_sha256=digests, runs=grouped,
                   config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                   source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    summary, times = summarize(grouped)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, payload in (("results", results), ("time_to_accuracy", times), ("summary", summary)):
        (args.out / f"{name}.json").write_text(json.dumps(payload, indent=2, allow_nan=False),
                                               encoding="utf-8")
    with (args.out / "curves.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for arm, runs in grouped.items():
            for run in runs:
                writer.writerows(dict(row, arm=arm, seed=run["seed"]) for row in run["curve"])
    plot_curves(grouped, args, hardware)
    return results


if __name__ == "__main__":
    run_study(parse_args())
