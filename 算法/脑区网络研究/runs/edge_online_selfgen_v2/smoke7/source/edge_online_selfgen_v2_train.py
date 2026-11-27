"""Serial RTX pretraining. C++20 generates the training and holdout sensor records."""

import argparse
import copy
from pathlib import Path
import json
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from edge_online_selfgen_v2_model import X, TICKS, RECORD, INTRA, INTER, NAMES, make, export, selected


def read(path, device):
    return torch.from_numpy(np.fromfile(path, dtype="<f4").reshape(-1, TICKS, RECORD)).to(device)


def memory_targets(batch, length):
    labels = batch[..., X + 1].long()
    q = batch[..., X].long()
    targets = []
    ticks = torch.arange(TICKS, device=batch.device)[None, :]
    for address in range(2):
        mask = (labels >= 0) & (q == address)
        first = (ticks * mask).sum(1) - 512 + 5
        y = (labels.clamp_min(0) * mask).sum(1)
        sparse = ((ticks >= first[:, None]) & ((ticks - first[:, None]) % 9 == 0)) | mask
        targets.append(torch.where(sparse[:, :length], y[:, None], -100))
    return torch.stack(targets, -1)


@torch.no_grad()
def validation(model, dataset, batch):
    model.eval()
    n = correct = count = tp = fp = fn = safe = 0
    offset = slip = 0.
    for records in dataset.split(batch):
        q = records[..., X].long()
        frames = records[..., :X].contiguous()
        full = model(frames, q)[0] if hasattr(model, "address") else model(frames)[0]
        y = selected(full, q)
        label = records[..., X + 1].long()
        good = label >= 0
        n += int(good.sum())
        correct += int(((y[..., :16].argmax(-1) == label) & good).sum())
        physical = records[:, 80:, X + 2:X + 5]
        pred = y[:, 80:, 16:]
        offset += float(((pred[..., 0] - physical[..., 0]) * 32).square().sum())
        slip += float(((pred[..., 1] - physical[..., 1]) * .6).square().sum())
        alert = pred[..., 2] >= 0
        risk = physical[..., 2] >= .5
        count += risk.numel()
        safe += int((alert == risk).sum())
        tp += int((alert & risk).sum())
        fp += int((alert & ~risk).sum())
        fn += int((~alert & risk).sum())
    return dict(recall=correct / n, offset_cm=(offset / count) ** .5, slip=(slip / count) ** .5,
                safety_f1=2 * tp / max(1, 2 * tp + fp + fn), safety_acc=safe / count)


def train(args, seed, kind, device):
    start = time.monotonic()
    model = make(kind, seed).to(device)
    path = args.work / f"stage0_seed{seed}_model{kind}"
    train_path = args.work / f"training_{seed}_{args.episodes}.bin"
    validation_path = args.work / f"development_{seed}_128.bin"
    for p, group, episodes in ((train_path, -1, args.episodes), (validation_path, 1, 128)):
        expected = episodes * TICKS * RECORD * 4
        if not p.exists() or p.stat().st_size != expected:
            subprocess.run([str(args.bench), "data", str(p), str(seed), str(group), str(episodes), "512"], check=True)
    torch.cuda.reset_peak_memory_stats()
    training = read(train_path, device)
    holdout = read(validation_path, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.0015)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=.13,
                                                  div_factor=4, final_div_factor=12)
    rng = torch.Generator().manual_seed(52959 + seed)
    history, growth = [], []
    growth_interval = max(1, args.steps // 8)
    stages = {growth_interval: .4375, growth_interval * 2: .625,
              growth_interval * 3: .8125, args.steps // 2: 1.}
    initial_forward_packet = args.work / f"growth_seed{seed}.bin"
    if kind == 0:
        holdout[:2].cpu().numpy().reshape(-1, RECORD).tofile(initial_forward_packet)
    for step in range(1, args.steps + 1):
        if kind == 0 and step in stages:
            model.eval()
            fixture = holdout[:2, :160, :X].cpu().contiguous()
            versions = []
            with torch.no_grad():
                for version in ("before", "after"):
                    if version == "after":
                        model.grow(round(INTRA * stages[step]), round(INTER * stages[step]))
                    cpu = copy.deepcopy(model).cpu()
                    weight = args.work / f"growth_seed{seed}_{step}_{version}.ftbin"
                    trace = args.work / f"growth_seed{seed}_{step}_{version}.bin"
                    export(weight, cpu, kind)
                    subprocess.run([str(args.bench), "trace", str(weight), str(initial_forward_packet),
                                    str(trace), "0"], check=True)
                    versions.append((cpu(fixture)[0], np.fromfile(trace, dtype="<f4")))
            jump = float((versions[0][0] - versions[1][0]).abs().max())
            native_jump = float(np.max(np.abs(versions[0][1] - versions[1][1])))
            if jump != 0. or native_jump != 0.:
                raise RuntimeError(f"growth changed predictions at update {step}: {jump}, native={native_jump}")
            growth.append(dict(step=step, kind=kind, inside=model.in_count, between=model.out_count,
                               jump=jump, native_jump=native_jump))
        model.train()
        ids = torch.randint(len(training), (args.batch,), generator=rng).to(device)
        records = training.index_select(0, ids)
        if step <= args.steps * .12:
            length = 160
        elif step <= args.steps * .26:
            length = 288
        elif step <= args.steps * .40:
            length = 416
        else:
            length = TICKS
        targets = memory_targets(records, length)
        if length == TICKS and args.carry_every and step % args.carry_every == 0:
            previous = training.index_select(0, torch.randint(len(training), (args.batch,), generator=rng).to(device))
            targets = torch.cat((memory_targets(previous, length), targets), 1)
            records = torch.cat((previous, records), 1)
            length *= 2
        input_frames = records[:, :length, :X].contiguous()
        if kind == 3:
            query = records[:, :length, X].long()
            pred, mi = model(input_frames, query)
            logits = selected(pred, query)[..., :16]
            labels = targets.gather(-1, query.unsqueeze(-1)).squeeze(-1)
            memory = F.cross_entropy(logits.reshape(-1, 16), labels.reshape(-1))
        else:
            pred, mi = model(input_frames)
            logits = pred[..., :32].reshape(args.batch, length, 2, 16)
            memory = F.cross_entropy(logits.reshape(-1, 16), targets.reshape(-1))
        weights = torch.linspace(.38, 1, length, device=device)
        physics = records[:, :length, X + 2:X + 5]
        offset = ((pred[..., 32] - physics[..., 0]).square() * weights).mean()
        slip = ((pred[..., 33] - physics[..., 1]).square() * weights).mean()
        health = F.binary_cross_entropy_with_logits(pred[..., 34], physics[..., 2], reduction="none")
        health = (health * weights).mean()
        loss = args.memory_weight * memory + args.offset_weight * offset + args.slip_weight * slip + .85 * health + mi
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step == 1 or step % args.progress == 0 or step == args.steps:
            v = validation(model, holdout, args.batch)
            progress = dict(seed=seed, model=NAMES[kind], step=step, length=length, wall_s=round(time.monotonic() - start, 2),
                            loss=float(loss.detach()), memory_loss=float(memory.detach()), norm=float(norm), **v)
            history.append(progress)
            print(json.dumps(progress), flush=True)
            (path.with_suffix(".progress.json")).write_text(json.dumps(history, indent=2), encoding="utf-8")
    if kind == 0:
        np.savez(path.with_suffix(".npz"), **model.topology())
    export(path.with_suffix(".ftbin"), model, kind)
    summary = dict(seed=seed, model=NAMES[kind], history=history, growth=growth, device=torch.cuda.get_device_name(),
                   torch=torch.__version__, cuda=torch.version.cuda,
                   peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                   hyperparameters=dict(steps=args.steps, batch=args.batch, lr=args.lr, episodes=args.episodes,
                                        memory_weight=args.memory_weight, offset_weight=args.offset_weight,
                                        slip_weight=args.slip_weight,
                                        carry_every=args.carry_every))
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return history[-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--gate", type=Path, required=True)
    p.add_argument("--smoke-gate", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--kinds", type=int, nargs="+", default=[0])
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--episodes", type=int, default=1152)
    p.add_argument("--progress", type=int, default=150)
    p.add_argument("--batch", type=int, default=7)
    p.add_argument("--lr", type=float, default=.012)
    p.add_argument("--memory-weight", type=float, default=1.25)
    p.add_argument("--offset-weight", type=float, default=10)
    p.add_argument("--slip-weight", type=float, default=8)
    p.add_argument("--carry-every", type=int, default=4)
    a = p.parse_args()
    a.work, a.bench = a.work.resolve(), a.bench.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    report = json.loads(a.gate.read_text(encoding="utf-8"))
    growth = report.get("growth_trials", [])
    if (report["growth_forward_jump"] != 0 or len(report["parity"]) != 4
            or len(growth) != 12 or any(row["jump"] or row["native_jump"] for row in growth)):
        raise RuntimeError("invalid CPU gate record")
    if len(a.seeds) > 1 and (a.smoke_gate is None
            or not json.loads(a.smoke_gate.read_text(encoding="utf-8"))["passed"]):
        raise RuntimeError("three-seed pretraining requires a passed seed-0 smoke record")
    if not torch.cuda.is_available() or "5070 Ti" not in torch.cuda.get_device_name():
        raise RuntimeError("Stage 0 requires the named RTX 5070 Ti host")
    torch.set_num_threads(2)
    # Keep inference and development in FP32. Input windows fit within VRAM at this batch size.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for seed in a.seeds:
        for kind in a.kinds:
            train(a, seed, kind, torch.device("cuda"))


if __name__ == "__main__":
    main()
