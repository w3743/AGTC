"""Validation-driven supervised cells for the public suite."""
import argparse
from dataclasses import dataclass
import math
import os
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from data import atomic_json
from media import AudioData, CifarData, prepare_audio
from sequence_data import ForecastData, ListOpsData, SyntheticData, WikiData, generator
from task_models import CACHE, TASKS, choose_width, families, make_model, parameters

SEQUENCE_LRS = (0.0003, 0.001, 0.003)
FORECAST_LRS = (0.0001, 0.0005, 0.001)
VISION_LR = 0.002
VISION_RECIPE = "gpu-crop-flip-erase-mix-v1"


@dataclass(frozen=True)
class Schedule:
    epochs: int
    batch: int
    steps: int | None = None
    warmup: int = 1
    patience: int | None = None


def schedule(name, stage):
    sweep = stage == "sweep"
    if name == "WikiText-2":
        return Schedule(6 if sweep else 30, 64, 250, 1 if sweep else 2)
    if name == "MQAR-256":
        return Schedule(8 if sweep else 20, 64, 250, 1)
    if name == "S5":
        return Schedule(6 if sweep else 20, 128, 250, 1)
    if name == "ListOps":
        return Schedule(4 if sweep else 20, 32, warmup=1)
    if name == "SpeechCommands-v2":
        return Schedule(4, 128, 256) if sweep else Schedule(25, 128)
    if TASKS[name].group == "forecast":
        return Schedule(5 if sweep else 20, 64, patience=4)
    return Schedule(200, 256, warmup=10)


def set_seed(seed):
    torch.set_num_threads(int(os.environ.get("AXIOM_CPU_THREADS", "2")))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False


def cache_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def require_n1x():
    if not torch.cuda.is_available():
        raise RuntimeError("Expected the local N1X CUDA device")
    device = torch.cuda.get_device_properties(0)
    if "N1X" not in device.name or device.total_memory < 75 * 2 ** 30:
        raise RuntimeError(f"Expected local N1X 80GB, found {device.name}, {device.total_memory} bytes")


def open_data(name, device, pilot=False):
    if name == "WikiText-2":
        return WikiData(device)
    if name in ("S5", "MQAR-256"):
        return SyntheticData(name, device)
    if name == "ListOps":
        return ListOpsData(device)
    if name == "SpeechCommands-v2":
        return AudioData(device)
    if TASKS[name].group == "forecast":
        return ForecastData(name.rsplit("-H", 1)[0], TASKS[name].horizon, device)
    return CifarData(name, device, pilot=pilot)


def select_features(name, x, select):
    if name in ("S5", "MQAR-256", "WikiText-2", "ListOps"):
        return select
    return (slice(None), -1)


def predict(model, name, x, select):
    if TASKS[name].group in ("vision", "forecast"):
        return model(x)
    return model(x, select_features(name, x, select))


def objective(name, y, target):
    if TASKS[name].group == "forecast":
        return F.mse_loss(y.float(), target)
    if target.is_floating_point():
        return F.cross_entropy(y.float(), target)
    return F.cross_entropy(y.float().flatten(0, -2), target.flatten(), ignore_index=-100)


def metric_key(name):
    if name == "WikiText-2":
        return "bpb"
    if TASKS[name].group == "forecast":
        return "mse"
    return "accuracy"


@torch.inference_mode()
def evaluate(model, data, name, split, batch, length=None, regime="clean"):
    model.eval()
    g = generator(32231 if split == "valid" else 43981)
    perturb = generator(43982)
    totals = torch.zeros(4, dtype=torch.float64, device="cuda")
    audio = name == "SpeechCommands-v2"
    task = TASKS[name]
    if audio and regime == "noise_5db":
        split = "test-noise"
    for x, y, select in data.batches(split, batch, g, length=length):
        if task.group == "vision":
            x = data.normalize(data.corrupt(x, regime, perturb))
        elif audio:
            x = data.corrupt(x, regime, perturb)
        elif regime == "sensor_stress":
            keep = torch.rand((len(x), 1, x.shape[-1]), device=x.device, generator=perturb) >= 0.10
            noise = torch.randn(x.shape, device=x.device, generator=perturb) * 0.25
            x = (x + noise).masked_fill(~keep, 0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = predict(model, name, x, select).float()
        if task.group == "forecast":
            residual = prediction - y
            totals[0] += residual.square().sum()
            totals[1] += residual.abs().sum()
            totals[3] += y.numel()
        elif name == "WikiText-2":
            totals[0] += F.cross_entropy(prediction.flatten(0, -2), y.flatten(),
                                         reduction="sum", ignore_index=-100)
            totals[3] += (y != -100).sum()
        else:
            if name == "S5":
                prediction, y = prediction[:, -1], y[:, -1]
            totals[0] += (prediction.argmax(-1) == y).sum()
            if name == "CIFAR-100":
                totals[1] += prediction.topk(5, dim=-1).indices.eq(y[..., None]).any(-1).sum()
            totals[3] += y.numel()
    value, aux, _, count = totals.tolist()
    if task.group == "forecast":
        return {"mse": value / count, "mae": aux / count, "targets": int(count)}
    if name == "WikiText-2":
        return {"bpb": value / count / math.log(2), "targets": int(count)}
    out = {"accuracy": value / count, "targets": int(count)}
    if name == "CIFAR-100":
        out["top5"] = aux / count
    return out


def final_metrics(model, data, name, batch):
    lengths = {"WikiText-2": (256, 512, 1024), "MQAR-256": (256, 512), "S5": (32, 64, 128, 256)}
    if name in lengths:
        return {f"L{length}": evaluate(model, data, name, "test", batch, length)
                for length in lengths[name]}
    regimes = ["clean"]
    if TASKS[name].group == "vision":
        regimes += ["gaussian", "cutout", "motion", "box"]
    if name == "SpeechCommands-v2":
        regimes += ["noise_5db", "time_dropout"]
    if TASKS[name].horizon == 96:
        regimes += ["sensor_stress"]
    return {regime: evaluate(model, data, name, "test", batch, regime=regime) for regime in regimes}


def run_supervised(name, family, seed, lr, stage, directory):
    require_n1x()
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    set_seed(seed)
    torch.set_float32_matmul_precision("high")
    task = TASKS[name]
    vision = task.group == "vision"
    config = schedule(name, stage)
    width = choose_width(task, family)
    model = make_model(task, family, width).cuda()
    if vision:
        model.to(memory_format=torch.channels_last)
    pilot = stage == "sanity" and vision
    data = open_data(name, "cuda", pilot)
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    decay = [p for p in model.parameters() if p.ndim > 1]
    optimizer = torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0}],
                                  lr=lr, weight_decay=0.05 if task.group == "vision" else 0.01,
                                  fused=True)
    resume = directory / "resume.pt"
    best = directory / "best.pt"
    start, history, best_value, best_epoch = 0, [], None, -1
    if resume.exists():
        payload = torch.load(resume, weights_only=False, map_location="cpu")
        if vision and (payload.get("vision_recipe"), payload.get("lr")) != (VISION_RECIPE, lr):
            raise ValueError("Vision checkpoint uses a different training recipe")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start, history, best_value, best_epoch = (payload[key] for key in
                                                   ("epoch", "history", "best_value", "best_epoch"))
    key = metric_key(name)
    minimize = key in ("mse", "bpb")
    for epoch in range(start, config.epochs):
        if config.patience and epoch - best_epoch >= config.patience:
            break
        model.train()
        set_seed(4_000_000 * seed + epoch)
        rng = generator(8_000_000 * seed + epoch)
        aug = generator(6_000_000 * seed + epoch + 1729)
        np_rng = np.random.default_rng(6_000_000 * seed + epoch + 901)
        progress = (epoch - config.warmup) / max(1, config.epochs - config.warmup - 1)
        factor = ((epoch + 1) / config.warmup if epoch < config.warmup else
                  0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2)
        for group in optimizer.param_groups:
            group["lr"] = lr * factor
        losses = torch.zeros((), device="cuda")
        for step, (x, y, select) in enumerate(data.batches("train", config.batch, rng, steps=config.steps), 1):
            if vision:
                x, y = data.train_augment(x, y, select, np_rng, aug)
            if task.group == "audio":
                x = data.normalize(x)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = predict(model, name, x, select)
                loss = objective(name, prediction, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses += loss.detach()
        avg_loss = float(losses / step)
        if not math.isfinite(avg_loss):
            raise FloatingPointError(f"{name} {family} LR {lr}: nonfinite mean loss")
        validation = (None if vision and not pilot else
                      evaluate(model, data, name, "valid", config.batch))
        history.append({"epoch": epoch + 1, "steps": step, "mean_loss": avg_loss, "validation": validation})
        if validation is None or best_value is None or (validation[key] < best_value if minimize else
                                                         validation[key] > best_value):
            best_value = validation[key] if validation is not None else None
            best_epoch = epoch + 1
            if not vision or pilot or (epoch + 1) % 5 == 0 or epoch + 1 == config.epochs:
                cache_checkpoint(best, model.state_dict())
        if not vision or (epoch + 1) % 5 == 0 or epoch + 1 == config.epochs:
            cache_checkpoint(resume, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                      "epoch": epoch + 1, "best_value": best_value,
                                      "best_epoch": best_epoch, "history": history,
                                      "vision_recipe": VISION_RECIPE if vision else None, "lr": lr})
        print(f"{name} {family} s{seed} e{epoch + 1}/{config.epochs} loss={avg_loss:.5g} val={validation}",
              flush=True)
        if config.patience and epoch + 1 - best_epoch >= config.patience:
            break
    model.load_state_dict(torch.load(best, weights_only=True, map_location="cpu"))
    result = {"task": name, "family": family, "seed": seed, "lr": lr, "stage": stage, "width": width,
              "parameters": parameters(model), "epochs": len(history),
              "gradient_steps": sum(h["steps"] for h in history),
              "selected_epoch": best_epoch, "validation": None if best_value is None else {key: best_value},
              "device": torch.cuda.get_device_name(), "torch": torch.__version__}
    if stage == "full":
        result["test"] = final_metrics(model, data, name, config.batch)
    if vision:
        result["vision_recipe"] = VISION_RECIPE
    result.update(elapsed_seconds=time.monotonic() - started,
                  peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20)
    return result


def cell_path(stage, task, family, seed, lr=None):
    name = f"{task}/{family}/s{seed}"
    if stage == "sweep":
        name += f"-{lr:.5f}"
    return CACHE / "cells" / stage / name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--family")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--stage", choices=("sweep", "sanity", "full"), default="full")
    parser.add_argument("--prepare-audio", action="store_true")
    parser.add_argument("--prepare-listops", action="store_true")
    args = parser.parse_args()
    if args.prepare_audio:
        require_n1x()
        prepare_audio()
        return
    if args.prepare_listops:
        ListOpsData("cpu")
        return
    if args.task is None or args.family not in families(TASKS[args.task]) or args.lr is None:
        parser.error("--task, compatible --family and --lr are required")
    directory = cell_path(args.stage, args.task, args.family, args.seed, args.lr)
    if (directory / "summary.json").exists():
        return
    directory.mkdir(parents=True, exist_ok=True)
    if TASKS[args.task].group == "rl":
        from rl import run_control
        result = run_control(args.task, args.family, args.seed, args.lr, args.stage, directory)
    else:
        result = run_supervised(args.task, args.family, args.seed, args.lr, args.stage, directory)
    atomic_json(directory / "summary.json", result)


if __name__ == "__main__":
    main()
