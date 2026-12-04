import hashlib
from itertools import permutations
import json
import pickle
import tarfile

import numpy as np
import torch
from torch.nn import functional as F

BATCHES = (96, 64, 192, 48)
LENGTHS = (32, 128, 64, 96)
END_TRAIN, END_VALID, END_TEST = (v * 30 * 24 * 4 for v in (12, 16, 20))
MD5_CIFAR = "c58f30108f718f92721af3b95e74349a"
SHA_ETT = "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e"


def digest(path, kind="sha256"):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, kind).hexdigest()


def write_json(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def a4_table(device):
    elements = [p for p in permutations(range(4))
                if sum(a > b for j, a in enumerate(p) for b in p[j + 1:]) % 2 == 0]
    ids = {p: i for i, p in enumerate(elements)}
    return torch.tensor([[ids[tuple(p[j] for j in g)] for g in elements] for p in elements], device=device)


def a4(batch, length, rng, device, table):
    x = torch.randint(12, (batch, length), generator=rng, device=device)
    y = x
    stride = 1
    while stride < length:
        y = torch.cat((y[:, :stride], table[y[:, :-stride], y[:, stride:]]), 1)
        stride *= 2
    return x, y


def mqar(batch, length, rng, device):
    pairs = 16
    keys = torch.rand((batch, 63), device=device, generator=rng).argsort(1)[:, :pairs] + 1
    answers = torch.rand((batch, 64), device=device, generator=rng).argsort(1)[:, :pairs]
    slots = torch.arange(1, (length - 2 * pairs) // 2 + 1, dtype=torch.float32, device=device)
    gap = torch.multinomial(slots.pow(-.99).expand(batch, -1), pairs, generator=rng)
    insert = 2 * pairs + 2 * gap
    x = torch.zeros((batch, length), device=device, dtype=torch.long)
    x[:, :2 * pairs:2] = keys
    x[:, 1:2 * pairs:2] = answers + 64
    x.scatter_(1, insert, keys)
    labels = torch.full_like(x, -100).scatter_(1, insert, answers)
    return x, labels


class Data:
    def __init__(self, root, device):
        self.device = device
        self.table = a4_table(device)
        cifar, ett = root / "cifar-10-python.tar.gz", root / "ETTm1.csv"
        if digest(cifar, "md5") != MD5_CIFAR or digest(ett) != SHA_ETT:
            raise ValueError("数据文件校验失败")
        self.hashes = {path.name: digest(path) for path in (cifar, ett)}
        with tarfile.open(cifar, "r:gz") as tar:
            def images(names):
                xs, ys = [], []
                for name in names:
                    with tar.extractfile(f"cifar-10-batches-py/{name}") as stream:
                        record = pickle.load(stream, encoding="bytes")
                    xs.append(record[b"data"].reshape(-1, 3, 32, 32))
                    ys.extend(record[b"labels"])
                return torch.from_numpy(np.concatenate(xs)).to(device), torch.tensor(ys, device=device)

            self.train_img, self.train_labels = images(f"data_batch_{idx}" for idx in range(1, 6))
            self.test_img, self.test_labels = images(("test_batch",))
        if (len(self.train_img), len(self.test_img)) != (50_000, 10_000):
            raise ValueError("CIFAR-10 划分大小不一致")
        self.channel_mean = torch.tensor((.4914, .4822, .4465), device=device)[None, :, None, None]
        self.channel_sd = torch.tensor((.2470, .2435, .2616), device=device)[None, :, None, None]
        values = np.loadtxt(ett, delimiter=",", skiprows=1, usecols=range(1, 8))
        if values.shape != (69_680, 7) or not np.isfinite(values).all():
            raise ValueError("ETTm1 通道值无效")
        train = values[:END_TRAIN]
        self.ett = torch.tensor((values - train.mean(0)) / train.std(0), device=device, dtype=torch.float32)
        self.offset = torch.arange(192, device=device)
        self.img_order = {}

    def vision(self, x, rng=None):
        if rng is not None:
            b = len(x)
            padded = F.pad(x, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
            yy, xx = torch.randint(9, (2, b, 1), device=self.device, generator=rng)
            axis = torch.arange(32, device=self.device)
            flip = torch.rand((b, 1), device=self.device, generator=rng) < .5
            yy, xx = yy + axis, xx + torch.where(flip, 31 - axis, axis)
            x = padded[torch.arange(b, device=self.device)[:, None, None], yy[:, :, None],
                       xx[:, None, :]].permute(0, 3, 1, 2)
        x = (x.float().mul_(1 / 255.) - self.channel_mean) / self.channel_sd
        return x.reshape(-1, 3, 8, 4, 8, 4).permute(0, 2, 4, 3, 5, 1).reshape(-1, 64, 48)

    def forecast(self, rows):
        windows = self.ett[rows[:, None] + self.offset]
        return windows[:, :96], windows[:, 96:]

    def train(self, mode, seed, tick):
        rng = generator(self.device, 1_500_017 + seed * 1_000_003 + tick * 5 + mode)
        b, length = BATCHES[mode], LENGTHS[mode]
        if mode == 0:
            return a4(b, length, rng, self.device, self.table)
        if mode == 1:
            return mqar(b, length, rng, self.device)
        if mode == 2:
            span = len(self.train_img)
            epoch, offset = divmod(tick * b, span)
            key = (seed, epoch)
            if key not in self.img_order:
                self.img_order[key] = torch.randperm(span, device=self.device,
                                                   generator=generator(self.device, 510017 + seed * 97 + epoch))
            rows = self.img_order[key][offset:offset + b]
            if len(rows) < b:
                next_key = (seed, epoch + 1)
                if next_key not in self.img_order:
                    self.img_order[next_key] = torch.randperm(span, device=self.device,
                                                            generator=generator(self.device, 510018 + seed * 97 + epoch))
                rows = torch.cat((rows, self.img_order[next_key][:b-len(rows)]))
            return self.vision(self.train_img[rows], rng), self.train_labels[rows]
        rows = torch.randint(END_TRAIN - 192 + 1, (b,), device=self.device, generator=rng)
        return self.forecast(rows)

    def test(self, mode, variant, batch, audit=False):
        rng = generator(self.device, 48_000_017 if audit else 47_000_013 + int(variant or 0))
        if mode < 2:
            length = int(variant)
            count = 256 if audit else 4096
            sample = a4(count, length, rng, self.device, self.table) if mode == 0 else (
                mqar(count, length, rng, self.device))
            yield from zip(*(v.split(batch) for v in sample), strict=True)
        elif mode == 2:
            if audit:
                rows = torch.randperm(len(self.test_img), device=self.device, generator=rng)[:256]
                x, y = self.test_img[rows], self.test_labels[rows]
            else:
                x, y = self.test_img, self.test_labels
            for px, py in zip(x.split(batch), y.split(batch), strict=True):
                yield self.vision(px), py
        else:
            rng = generator(self.device, 43982)
            rows = torch.arange(END_TRAIN - 96 if audit else END_VALID - 96,
                                END_VALID - 192 + 1 if audit else END_TEST - 192 + 1,
                                device=self.device)
            if audit:
                rows = rows[torch.linspace(0, len(rows) - 1, 256, device=self.device).long()]
            for selection in rows.split(batch):
                x, y = self.forecast(selection)
                if variant:
                    keep = torch.rand((len(x), 1, x.size(-1)), generator=rng, device=self.device) >= .10
                    noise = torch.randn(x.shape, generator=rng, device=self.device) * .25
                    x = (x + noise).masked_fill(~keep, 0.)
                yield x, y


