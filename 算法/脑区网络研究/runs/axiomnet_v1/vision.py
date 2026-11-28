"""CIFAR-10 clean, frozen common corruptions, and class-incremental trials."""
import argparse
import copy
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10

from common import accuracy, cache_write, checkpoint, configure, provenance
from models import AttentionBlock, AxiomBackbone, AxiomBlock, parameters


FAMILIES = ("AxiomNet", "ViT", "ResNet")
CORRUPTIONS = ("clean", "gaussian", "patch_cutout", "motion_blur", "box_blur")


class Residual(nn.Module):
    def __init__(self, before, after, stride):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(before, after, 3, stride, 1, bias=False), nn.BatchNorm2d(after), nn.ReLU(),
            nn.Conv2d(after, after, 3, 1, 1, bias=False), nn.BatchNorm2d(after))
        self.shortcut = nn.Identity() if before == after else nn.Sequential(
            nn.Conv2d(before, after, 1, stride, bias=False), nn.BatchNorm2d(after))

    def forward(self, x):
        return (self.body(x) + self.shortcut(x)).relu()


class Vision(nn.Module):
    def __init__(self, family, fused=True):
        super().__init__()
        self.family = family
        if family == "ResNet":
            width = 192
            self.features_net = nn.Sequential(
                nn.Conv2d(3, 48, 3, 1, 1, bias=False), nn.BatchNorm2d(48), nn.ReLU(),
                Residual(48, 48, 1), Residual(48, 48, 1),
                Residual(48, 96, 2), Residual(96, 96, 1),
                Residual(96, 192, 2), Residual(192, 192, 1))
        else:
            width = 160 if family == "AxiomNet" else 176
            self.patch = nn.Conv2d(3, width, 4, 4)
            self.row = nn.Parameter(torch.randn(8, width) * .02)
            self.col = nn.Parameter(torch.randn(8, width) * .02)
            if family == "AxiomNet":
                self.features_net = AxiomBackbone(width, 10, 6)
                for block in self.features_net.blocks:
                    block.fused = fused
            else:
                self.features_net = nn.Sequential(*(AttentionBlock(width, 8, False) for _ in range(6)))
            self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 10)

    def features(self, x):
        if self.family == "ResNet":
            return self.features_net(x).mean((-1, -2))
        p = self.patch(x).flatten(2).transpose(1, 2)
        p = p + (self.row[:, None] + self.col[None, :]).flatten(0, 1)
        z = self.features_net(p)
        return self.norm(z[0] if self.family == "AxiomNet" else z).mean(1)

    def forward(self, x):
        return self.head(self.features(x))


def normalize(x):
    mean = x.new_tensor((.4914, .4822, .4465))[None, :, None, None]
    std = x.new_tensor((.2470, .2435, .2616))[None, :, None, None]
    return (x - mean) / std


def augment(x, rng):
    b = len(x)
    device = x.device
    dx, dy = torch.randint(9, (2, b), device=device, generator=rng)
    flip = torch.rand(b, device=device, generator=rng) < .5
    grid = torch.arange(32, device=device)
    row = dy[:, None, None] + grid[None, :, None]
    col = dx[:, None, None] + torch.where(flip[:, None], 31 - grid, grid)[:, None, :]
    x = F.pad(x, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
    return x[torch.arange(b, device=device)[:, None, None], row, col].permute(0, 3, 1, 2)


def corrupt(x, kind, rng):
    if kind == "gaussian":
        return (x + .15 * torch.randn(x.shape, device=x.device, generator=rng)).clamp(0, 1)
    if kind == "patch_cutout":
        selected = torch.rand(len(x), 64, device=x.device, generator=rng).argsort(1)[:, :16]
        keep = x.new_ones(len(x), 64).scatter_(1, selected, 0)
        mask = keep.reshape(-1, 1, 8, 8).repeat_interleave(4, 2).repeat_interleave(4, 3)
        return x * mask
    if kind == "motion_blur":
        return F.avg_pool2d(F.pad(x, (2, 2, 0, 0), mode="reflect"), (1, 5), stride=1)
    if kind == "box_blur":
        return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
    return x


def dataset(root, train, device):
    data = CIFAR10(root, train=train, download=True)
    return (torch.as_tensor(data.data, device=device).permute(0, 3, 1, 2),
            torch.tensor(data.targets, device=device))


def schedule(model, data, labels, ids, epochs, args, seed, first=0, last=10):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.05, fused=args.device == "cuda")
    steps = epochs * math.ceil(len(ids) / args.batch)
    rng = torch.Generator(device=args.device).manual_seed(seed)
    count = 0
    model.train()
    for epoch in range(epochs):
        hit, size, loss_sum = 0, 0, torch.zeros((), device=args.device)
        for batch in ids[torch.randperm(len(ids), device=args.device, generator=rng)].split(args.batch):
            x = normalize(augment(data[batch].float() / 255, rng))
            y = labels[batch] - first
            warm = min(1., (count + 1) / max(1, steps // 20))
            optimizer.param_groups[0]["lr"] = .001 * warm * (.05 + .95 * (.5 + .5 * math.cos(math.pi * count / steps)))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
                pred = model(x)[:, first:last]
                loss = F.cross_entropy(pred, y, label_smoothing=.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            count += 1
            loss_sum += loss.detach() * len(batch)
            size += len(batch)
        mean_loss = loss_sum.item() / size
        if not math.isfinite(mean_loss):
            raise FloatingPointError("CIFAR-10 training loss is non-finite")
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            print(args.family, seed, first, epoch + 1, "loss", round(mean_loss, 4), flush=True)


@torch.inference_mode()
def evaluation(model, x, y, args, kind="clean", head=None, seen=10):
    model.eval()
    rng = torch.Generator(device=args.device).manual_seed(44129)
    hit = 0
    by_task, counts = [0] * (seen // 2), [0] * (seen // 2)
    for inputs, labels in zip(x.split(args.batch), y.split(args.batch)):
        inputs = normalize(corrupt(inputs.float() / 255, kind, rng))
        if head is None:
            logits = model(inputs)[:, :seen]
        else:
            logits = F.normalize(model.features(inputs), dim=-1) @ head[:seen].T
        correct = logits.argmax(-1) == labels
        hit += correct.sum().item()
        for t in range(seen // 2):
            task = labels // 2 == t
            counts[t] += task.sum().item()
            by_task[t] += (task & correct).sum().item()
    return hit / len(x), [h / n for h, n in zip(by_task, counts)]


@torch.inference_mode()
def append_prototypes(model, data, labels, ids, first, args):
    model.eval()
    sums = model.head.weight.new_zeros(2, model.head.in_features)
    for batch in ids.split(args.batch):
        features = F.normalize(model.features(normalize(data[batch].float() / 255)), dim=-1)
        sums.index_add_(0, labels[batch] - first, features)
    return F.normalize(sums, dim=-1)


def continual(args, model, train, test, frozen):
    x, y = train
    tx, ty = test
    rows, seen_accuracy, prototypes = [], [], []
    for task in range(5):
        first, last = task * 2, (task + 1) * 2
        ids = torch.where((y >= first) & (y < last))[0]
        if task == 0 or not frozen:
            # All seen logits participate during the fine-tuning control.
            schedule(model, x, y, ids, args.task_epochs, args, args.seed + 910 + task, 0, last)
        if frozen:
            prototypes.append(append_prototypes(model, x, y, ids, first, args))
        keep = ty < last
        score, row = evaluation(model, tx[keep], ty[keep], args, seen=last,
                                head=torch.cat(prototypes) if frozen else None)
        rows.append(row)
        seen_accuracy.append(score)
    forgetting = [max(row[t] for row in rows[t:-1]) - rows[-1][t] for t in range(4)]
    return dict(accuracy_matrix=rows, seen_accuracy=seen_accuracy, final=seen_accuracy[-1],
                average_incremental=sum(seen_accuracy) / 5, forgetting=sum(forgetting) / 4)


@contextmanager
def trial_lock(path):
    # Local POSIX/Windows locks are released if a runner exits mid-trial.
    with (path / "trial.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            while True:
                lock.seek(0)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except PermissionError:
                    time.sleep(10)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=FAMILIES, default="AxiomNet")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--task-epochs", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache", type=Path, default=Path(".cache/axiomnet_v1"))
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    configure(args.seed, args.device)
    train = dataset(args.cache / "data", True, args.device)
    test = dataset(args.cache / "data", False, args.device)
    if args.prepare:
        print("CIFAR-10 prepared", len(train[0]), len(test[0]), torch.__version__, flush=True)
        return
    key = f"vision-{args.family}-s{args.seed}"
    path = args.cache / key
    path.mkdir(parents=True, exist_ok=True)
    with trial_lock(path):
        if not (path / "summary.json").is_file():
            train_case(args, train, test, path)


def train_case(args, train, test, path):
    result = dict(provenance=provenance(args))
    clean_model = Vision(args.family, not args.reference).to(args.device)
    result["parameters"] = parameters(clean_model)
    saved = path / "clean.pt"
    if saved.exists():
        payload = torch.load(saved, map_location=args.device)
        if payload["epochs"] != args.epochs or payload["batch"] != args.batch:
            raise ValueError("Clean checkpoint schedule differs from the requested schedule")
        clean_model.load_state_dict(payload["model"])
    else:
        schedule(clean_model, *train, torch.arange(len(train[0]), device=args.device),
                 args.epochs, args, args.seed + 300)
        checkpoint(saved, dict(epochs=args.epochs, batch=args.batch, model=clean_model.state_dict()))
    result["accuracy"] = {kind: evaluation(clean_model, *test, args, kind)[0] for kind in CORRUPTIONS}
    cache_write(path / "clean.json", result)
    result["continual"] = {}
    for frozen in (True, False):
        configure(args.seed, args.device)
        model = Vision(args.family, not args.reference).to(args.device)
        result["continual"]["prototype" if frozen else "finetune"] = continual(args, model, train, test, frozen)
        cache_write(path / "partial.json", result)
    cache_write(path / "summary.json", result)


if __name__ == "__main__":
    main()
