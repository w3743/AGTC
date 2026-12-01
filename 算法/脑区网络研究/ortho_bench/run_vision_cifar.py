"""Full-budget Patch-CIFAR-10 with identical inputs and training for six families."""
import argparse
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import pickle
from statistics import mean, stdev
import sys
import tarfile
import time
from types import SimpleNamespace
from unittest.mock import patch
from urllib.request import urlopen
import shutil

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
ROOT = HERE.parents[2]
CACHE = ROOT / ".cache" / HERE.name
sys.path.insert(0, str(RUNS / "neurograph_v5"))

from model import Backbone, SEEDS, SiliconController
from native import verify, stress_tape
from neurograph_v2 import protocol_ng as recipe
from neurograph_v4.protocol_ng import hardware, gpu_identity, gpu_sample
from axiomnet_public_suite_v1.fair_models import Backbone as FairBackbone
from models_v3 import Backbone as UnifiedBackbone, UNIFIED
from common import trial_lock

V5 = "NeuroGraph v5"
DELTA, UNIFIED_NAME = "DeltaNet (AxiomNet v1)", "AxiomV3-Unified"
FAMILIES = ("CausalTransformer", "MambaSSM", "Modern GRU", DELTA, UNIFIED_NAME, V5)
URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
DATA_MD5 = "c58f30108f718f92721af3b95e74349a"
BATCH, EPOCHS, TARGET, TAIL = 256, 30, 300_000, 16
MEAN, SD = (.4914, .4822, .4465), (.2470, .2435, .2616)
LR, DECAY = .001, .05


class Classifier(nn.Module):
    def __init__(self, family, width, inner):
        super().__init__()
        self.embed = nn.Linear(48, width)
        self.head = nn.Linear(width, 10)
        if family == V5:
            self.backbone = recipe.SuiteBackbone(Backbone(width, inner))
        elif family == UNIFIED_NAME:
            self.backbone = UnifiedBackbone(width, 4, 3, inner, UNIFIED)
        else:
            name = {"Modern GRU": "GRU", DELTA: "AxiomNet"}.get(family, family)
            self.backbone = FairBackbone(name, width, 3, 4)

    def forward(self, patches):
        h = self.backbone(self.embed(patches))[0]
        return self.head(h[:, -TAIL:].mean(dim=1))


@lru_cache
def geometry(family):
    options = []
    with torch.device("meta"):
        if family == V5:
            pairs = [(w, i) for w in (72, 80, 64, 88) for i in range(w, 3 * w + 1, 8)]
        elif family == UNIFIED_NAME:
            pairs = [(w, i) for w in range(56, 121, 8)
                     for i in range(max(w, 2 * w - 24), 2 * w + 25, 8)]
        else:
            pairs = [(w, 2 * w) for w in range(56, 145, 4)]
        for width, inner in pairs:
            count = sum(p.numel() for p in Classifier(family, width, inner).parameters())
            if abs(count - TARGET) <= .05 * TARGET:
                options.append((width, inner, count))
    if not options:
        raise ValueError(f"No parameter match for {family}")
    if family == V5 and any(row[:2] == (72, 80) for row in options):
        return next(row for row in options if row[:2] == (72, 80))
    return min(options, key=lambda row: (abs(row[2] - TARGET), abs(row[1] - 2 * row[0]), row[0]))


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return file_digest(stream, algorithm).hexdigest()


def load_data():
    archive = CACHE / "cifar-10-python.tar.gz"
    CACHE.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        temporary = archive.with_suffix(".download")
        with urlopen(URL, timeout=90) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target, length=1 << 20)
        if digest(temporary, "md5") != DATA_MD5:
            raise ValueError("CIFAR-10 download failed its checksum")
        temporary.replace(archive)
    if digest(archive, "md5") != DATA_MD5:
        raise ValueError("CIFAR-10 archive failed its checksum")
    with tarfile.open(archive, "r:gz") as tar:
        def split(names):
            images, labels = [], []
            for name in names:
                with tar.extractfile(f"cifar-10-batches-py/{name}") as raw:
                    batch = pickle.load(raw, encoding="bytes")
                images.append(batch[b"data"].reshape(-1, 3, 32, 32))
                labels.extend(batch[b"labels"])
            x = torch.from_numpy(np.concatenate(images)).to("cuda")
            return x, torch.tensor(labels, device="cuda")

        train, test = split([f"data_batch_{i}" for i in range(1, 6)]), split(["test_batch"])
    if (len(train[0]), len(test[0])) != (50_000, 10_000):
        raise ValueError("Unexpected standard CIFAR-10 split size")
    return train, test, digest(archive)


def patches(x):
    return x.reshape(-1, 3, 8, 4, 8, 4).permute(0, 2, 4, 3, 5, 1).reshape(-1, 64, 48)


class Data:
    def __init__(self):
        (train, self.y), (test, self.test_y), self.sha256 = load_data()
        self.train = F.pad(train, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1).contiguous()
        self.mean = train.new_tensor(MEAN, dtype=torch.float32)[None, :, None, None]
        self.sd = train.new_tensor(SD, dtype=torch.float32)[None, :, None, None]
        self.test = self.normalize(test)
        self.axis = torch.arange(32, device="cuda")[None, :]

    def normalize(self, x):
        return patches((x.float().mul_(1 / 255.) - self.mean) / self.sd)

    def batches(self, seed, epoch):
        rng = torch.Generator(device="cuda").manual_seed(8_000_000 * seed + epoch)
        count = len(self.y)
        indices = torch.randperm(count, generator=rng, device="cuda")
        offsets = torch.randint(9, (count, 2), generator=rng, device="cuda")
        flips = torch.randint(2, (count, 1), generator=rng, device="cuda").bool()
        rows = self.axis + offsets[:, :1]
        cols = torch.where(flips, 31 - self.axis, self.axis) + offsets[:, 1:]
        for start in range(0, count, BATCH):
            end = slice(start, start + BATCH)
            i = indices[end]
            x = self.train[i[:, None, None], rows[end, :, None], cols[end, None, :]]
            yield self.normalize(x.permute(0, 3, 1, 2)), self.y[i]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    recipe.write_json(path, value)
    if path.stat().st_size >= 2_000_000:
        raise ValueError(f"Oversize evidence: {path}")


def train_one(family, seed, data, folder, stamp):
    from train import cache_checkpoint, set_seed

    set_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    width, inner, total = geometry(family)
    model = Classifier(family, width, inner).cuda()
    is_v5 = family == V5
    graph = model.backbone.graph if is_v5 else SimpleNamespace(watch=False, topology_version=0)
    if sum(p.numel() for p in model.parameters()) != total:
        raise ValueError("Live model count differs from parameter matching")
    lr = torch.tensor(LR, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=DECAY, capturable=True, fused=True)
    batches = (len(data.y) + BATCH - 1) // BATCH
    with patch.object(recipe, "SelfOrganizationController", SiliconController):
        controller = (recipe.install_controller(model, opt, seed, recipe.plasticity_schedule(batches * EPOCHS, 64),
                                                hooks=False, total_steps=batches * EPOCHS) if is_v5 else None)

    def update(x, y):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        return loss.detach()

    runner = recipe.CudaTrainingStep(graph, update, controller)
    resume, best = folder / "resume.pt", folder / "checkpoint.pt"
    start, elapsed = 0, 0.
    history = []
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        for group in opt.param_groups:
            group["lr"] = lr
        start, elapsed, history = (state[key] for key in ("epoch", "elapsed", "history"))
        runner.counts.update(state["cuda_steps"])
    for epoch in range(start, EPOCHS):
        lr.fill_(LR * (1 + np.cos(np.pi * epoch / EPOCHS)) / 2)
        loss_sum = torch.zeros((), device="cuda")
        for x, y in data.batches(seed, epoch):
            loss_sum += len(y) * runner(x, y, eligible=len(y) == BATCH)
        loss = float(loss_sum / len(data.y))
        if not np.isfinite(loss):
            raise FloatingPointError(f"{family} s{seed} e{epoch + 1}: {loss}")
        history.append(loss)
        cache_checkpoint(resume, dict(model=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch + 1,
                                      elapsed=elapsed + time.monotonic() - started, history=history,
                                      cuda_steps=runner.counts))
        print(f"{family} 种子 {seed} 第 {epoch + 1}/{EPOCHS} 轮 损失 {loss:.5f}", flush=True)
    del runner
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        hits = sum((model(x).argmax(-1) == y).sum() for x, y in
                   zip(data.test.split(BATCH), data.test_y.split(BATCH), strict=True))
        correct = int(hits)
    cache_checkpoint(best, model.state_dict())
    row = dict(stamp, seed=seed, width=width, inner=inner, parameters=total, correct=correct,
               top1=correct / len(data.test_y), elapsed_seconds=elapsed + time.monotonic() - started,
               gradient_steps=batches * EPOCHS, losses=history, checkpoint_sha256=digest(best),
               peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20)
    if is_v5:
        row.update(topology=graph.export_topology(), backbone_cost=graph.cost())
        save(folder / "plasticity.json", controller.record())
    return row


def audit(folder, data):
    width, inner, _ = geometry(V5)
    model = Classifier(V5, width, inner).eval()
    model.load_state_dict(torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True))
    with torch.inference_mode():
        x = model.embed(data.test[:64].cpu()).reshape(-1, width)
    tape = x, torch.arange(len(x)) % 64 == 0
    return verify(folder / "native", model.backbone.graph, {"test_patches": tape, "stress": stress_tape(width)})


def publish(protocol):
    rows = {}
    for family in FAMILIES:
        records = []
        for seed in SEEDS:
            file = CACHE / family / f"s{seed}" / "result.json"
            if file.exists():
                row = read(file)
                if any(row.get(key) != value for key, value in protocol.items()):
                    raise ValueError(f"Result differs from the locked protocol: {file}")
                records.append(row)
        width, inner, count = geometry(family)
        rows[family] = dict(width=width, inner=inner, parameters=count, records=records)
        if len(records) == len(SEEDS):
            hits = [row["top1"] for row in records]
            rows[family].update(top1_mean=mean(hits), top1_sample_sd=stdev(hits))
    closure_path = CACHE / V5 / "s0" / "verification.json"
    closure = read(closure_path) if closure_path.exists() else None
    complete = all(len(group["records"]) == len(SEEDS) for group in rows.values()) and closure is not None
    save(HERE / "vision_cifar10.json", dict(status="complete" if complete else "partial", protocol=protocol,
                                            families=rows, arm64=closure, rk3588_board_acceptance="pending"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    with trial_lock(CACHE / "gpu"):
        host = hardware()
        data = Data()
        if args.download:
            return
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        stamp = dict(dataset="CIFAR-10", archive_sha256=data.sha256, url=URL, train_examples=50_000,
                     test_examples=10_000, length=64, input_dim=48, average_pool_last=TAIL,
                     channel_mean=list(MEAN), channel_sd=list(SD), seeds=list(SEEDS), epochs=EPOCHS,
                     optimizer="AdamW", lr=LR, weight_decay=DECAY, schedule="cosine", batch=BATCH,
                     parameters_target=TARGET, parameter_tolerance=.05, augmentation="reflect4+crop32+hflip0.5",
                     model_sha256=digest(RUNS / "neurograph_v5" / "model.py"), runner_sha256=digest(Path(__file__)),
                     hardware=host, gpu_identity=gpu_identity())
        publish(stamp)
        for family in (V5, *FAMILIES[:-1]):
            for seed in SEEDS:
                folder = CACHE / family / f"s{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                result, protocol = folder / "result.json", folder / "protocol.json"
                if protocol.exists() and read(protocol) != stamp:
                    raise ValueError(f"Cached run differs from the locked protocol: {folder}")
                if not result.exists():
                    save(protocol, stamp)
                    before = gpu_sample()
                    row = train_one(family, seed, data, folder, stamp)
                    save(result, dict(row, gpu_before=before, gpu_after=gpu_sample()))
                    publish(stamp)
                if family == V5 and seed == 0 and not (folder / "verification.json").exists():
                    save(folder / "verification.json", audit(folder, data))
                    publish(stamp)
            from build_leaderboard import main as build_leaderboard
            build_leaderboard()


if __name__ == "__main__":
    main()
