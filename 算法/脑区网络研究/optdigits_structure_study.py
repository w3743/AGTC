"""Paired width and normalized residual Optdigits study on one GPU."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from optdigits_k_schedule_study import build_optdigits_freetopo, make_batch_schedule, stats
from p1p2_serial_cuda import BackwardReplay, clock, sha, write_json
from public_sequence_bench import (
    MOD_DIM, SPLIT_SEED, SequenceFreeTopo, attach_heads, baseline, evaluate, forward,
    load_data, parameter_count,
)


ARMS = ("base_m16_d12", "wide_m4", "base_norm_res", "wide_norm_res", "transformer", "mamba")
WIDE = (4, 29, 8, 2, 6)
TARGET = 37_500
THRESHOLDS = (42, 50, 60, 65, 68, 70, 80, 85, 90, 92)


class NormResidualFreeTopo(SequenceFreeTopo):
    """Pre-normalize the cell drives and add an input bypass to its candidate."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cell_norm = nn.RMSNorm(3 * self.d, eps=1e-6)
        self.residual_logits = nn.Parameter(torch.full((self.M, self.d), -2.0))

    def _cell(self, x, c, h, weight, bias, alpha):
        drives = self.cell_norm(torch.cat((x, c, h), dim=-1))
        gate, candidate = (torch.bmm(drives, weight.transpose(1, 2)) + bias[:, None]).chunk(2, -1)
        candidate = candidate + self.residual_logits.sigmoid()[:, None] * drives[..., :self.d]
        return self._cell_update(torch.cat((gate, candidate), -1), h, alpha[:, None, None])


def build_model(arm, classes=10, patch=8):
    if arm in ("transformer", "mamba"):
        with torch.random.fork_rng(devices=[]):
            target = parameter_count(build_optdigits_freetopo(5, classes, patch))
        return baseline(arm, classes, target, patch)
    normalized = arm.endswith("norm_res")
    cls = NormResidualFreeTopo if normalized else SequenceFreeTopo
    if arm.startswith("base"):
        return build_optdigits_freetopo(5, classes, patch, model_class=cls)
    m, d, r, k, fwp = WIDE
    model = cls(M=m, d=d, r=r, K=k, mod_dim=MOD_DIM, fwp_dim=fwp,
                use_input_ema=True, use_pred_err=True, use_block_fwp=True,
                use_signed_graph=True, use_adaptive_k=False)
    model.err_router = nn.Linear(patch, m)
    model.err_proj = nn.Linear(patch, 4 * MOD_DIM)
    nn.init.zeros_(model.err_router.weight)
    nn.init.zeros_(model.err_router.bias)
    nn.init.normal_(model.err_proj.weight, std=0.02)
    nn.init.zeros_(model.err_proj.bias)
    return attach_heads(model, classes, patch)


def loss_for(model, x, y):
    logits, next_loss, route_loss, _ = forward(model, x, readout="mean")
    return F.cross_entropy(logits, y) + 0.1 * (next_loss + route_loss)


def model_config(model):
    keys = ("M", "d", "r", "K", "fwp_dim", "d_model", "n_layers", "n_heads",
            "mlp_hidden", "d_state", "dt_rank")
    return {key: getattr(model, key) for key in keys if hasattr(model, key)}


def fit(arm, seed, data, classes, args):
    x, y = data[0]
    schedule, digest = make_batch_schedule(seed, len(y), args.steps, args.batch)
    schedule = schedule.to(x.device)
    torch.manual_seed(seed)
    model = build_model(arm, classes, x.shape[-1]).to(x.device)
    count = parameter_count(model)
    if abs(count / TARGET - 1) > 0.05:
        raise ValueError(f"{arm}: {count} is outside 5% of {TARGET}")
    params = tuple(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.001, weight_decay=0.01, fused=x.is_cuda)
    model.train()
    sample = (x[schedule[0]], y[schedule[0]])
    replay = None
    if x.is_cuda and not args.eager:
        replay = BackwardReplay(lambda a, b: loss_for(model, a, b), sample, params, optimizer)
    elapsed = 0.0
    curve, best, best_weights = [], None, None
    for start in range(0, args.steps, args.every):
        model.train()
        end = min(args.steps, start + args.every)
        begin = clock(x.device)
        for ids in schedule[start:end]:
            batch = (x[ids], y[ids])
            optimizer.zero_grad(set_to_none=True)
            if replay is None:
                loss = loss_for(model, *batch)
                loss.backward()
            else:
                loss = replay.run(batch)
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        elapsed += clock(x.device) - begin
        value = float(loss.detach())
        if not np.isfinite(value):
            raise FloatingPointError(f"{arm} seed {seed} step {end}: {value}")
        val = evaluate(model, data[1], "mean")
        row = dict(step=end, train_seconds=elapsed, train_batch_loss=value, val_acc=val["accuracy"],
                   val_correct=val["correct"], val_count=val["count"], mean_k=val["mean_k"])
        curve.append(row)
        if best is None or row["val_correct"] > best["val_correct"]:
            best, best_weights = row, copy.deepcopy(model.state_dict())
        print(f"P1 {arm} seed={seed} step={end} val={val['accuracy']:.4f} train={elapsed:.2f}s",
              flush=True)
    final_test = evaluate(model, data[2], "mean")
    model.load_state_dict(best_weights)
    best_test = evaluate(model, data[2], "mean")
    return dict(arm=arm, seed=seed, parameters=count, model=model_config(model),
                batch_schedule_sha256=digest, curve=curve, final_test=final_test,
                best_val_step=best["step"], best_val_test=best_test)


def summarize(runs):
    grouped = {arm: [run for run in runs if run["arm"] == arm] for arm in ARMS}
    grouped = {arm: items for arm, items in grouped.items() if items}
    report, times = {}, {}
    for arm, items in grouped.items():
        report[arm] = dict(
            parameters=items[0]["parameters"], model=items[0]["model"],
            milestones={str(rows[0]["step"]): {key: stats(row[key] for row in rows)
                        for key in ("val_acc", "train_seconds")}
                        for rows in zip(*(run["curve"] for run in items), strict=True)},
            final_test=stats(run["final_test"]["accuracy"] for run in items),
            best_val_test=stats(run["best_val_test"]["accuracy"] for run in items),
        )
        times[arm] = {}
        for threshold in THRESHOLDS:
            hits = {str(run["seed"]): next((
                {key: row[key] for key in ("step", "train_seconds")}
                for row in run["curve"] if row["val_correct"] * 100 >= row["val_count"] * threshold
            ), None) for run in items}
            times[arm][str(threshold)] = dict(
                per_seed=hits, reached=sum(hit is not None for hit in hits.values()),
                **{key: stats(hit[key] for hit in hits.values() if hit is not None)
                   for key in ("step", "train_seconds")})
    return grouped, report, times


def render(out, rows, summary, hardware):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (ax_step, ax_time) = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True,
                                           layout="constrained")
    for arm, runs in rows.items():
        val = np.array([[r["val_acc"] for r in run["curve"]] for run in runs])
        center = val.mean(axis=0)
        spread = val.std(axis=0, ddof=1 if len(runs) > 1 else 0)
        steps = [r["step"] for r in runs[0]["curve"]]
        seconds = [summary[arm]["milestones"][str(step)]["train_seconds"]["mean"] for step in steps]
        for axis, values in ((ax_step, steps), (ax_time, seconds)):
            line, = axis.plot(values, center, marker=".", label=arm)
            axis.fill_between(values, center - spread, center + spread, color=line.get_color(), alpha=.12)
    ax_step.axvline(60, color="0.5", lw=1, ls=":")
    ax_step.set(xlabel="Optimizer updates", ylabel="Validation accuracy")
    ax_time.set(xlabel="Synchronized training time (s)")
    for axis in (ax_step, ax_time):
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.grid(alpha=.2)
    ax_time.legend(fontsize=8)
    fig.suptitle(f"Optdigits structure study | {hardware}")
    fig.savefig(out / "optdigits_structure.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--eager", action="store_true")
    p.add_argument("--steps", type=int, default=480)
    p.add_argument("--every", type=int, default=20)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    data, classes = load_data("Optdigits", args.cache)
    data = [(x.to(device), y.to(device)) for x, y in data]
    cfg = {key: getattr(args, key) for key in ("device", "eager", "steps", "every", "batch",
                                               "seeds", "arms")}
    root = Path(__file__).resolve().parent
    sources = (Path(__file__).name, "p1p2_serial_cuda.py", "optdigits_k_schedule_study.py",
               "freetopo_can.py", "baselines.py", "public_sequence_bench.py", "micro_agtc.py")
    protocol = dict(config=cfg, hardware=hardware, torch=torch.__version__, cuda=torch.version.cuda,
                    source_sha256={name: sha(root / name) for name in sources},
                    archive_sha256=sha(args.cache / "Optdigits.zip"), split_seed=SPLIT_SEED,
                    split_sizes=[len(y) for _, y in data], target_parameters=TARGET,
                    lr=.001, weight_decay=.01, clip_grad=1., readout="mean",
                    scope="Offline desktop GPU research")
    protocol_path = args.out / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != json.loads(json.dumps(protocol)):
            raise ValueError("Existing output protocol differs; choose a new output directory")
    write_json(protocol_path, protocol)
    runs = []
    for seed in args.seeds:
        for arm in args.arms:
            path = args.out / f"{arm}_seed{seed}.json"
            if path.exists():
                row = json.loads(path.read_text(encoding="utf-8"))
            else:
                row = fit(arm, seed, data, classes, args)
                write_json(path, row)
            runs.append(row)
        if len({row["batch_schedule_sha256"] for row in runs if row["seed"] == seed}) != 1:
            raise RuntimeError(f"Seed {seed} batch schedule drifted")
    grouped, summary, times = summarize(runs)
    write_json(args.out / "summary.json", dict(protocol=protocol, arms=summary, runs=runs))
    write_json(args.out / "time_to_accuracy.json", times)
    with (args.out / "curves.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, ["arm", "seed", *runs[0]["curve"][0].keys(),
                                        "batch_schedule_sha256"])
        writer.writeheader()
        for run in runs:
            writer.writerows(dict(row, arm=run["arm"], seed=run["seed"],
                                  batch_schedule_sha256=run["batch_schedule_sha256"])
                             for row in run["curve"])
    render(args.out, grouped, summary, hardware)


if __name__ == "__main__":
    main()
