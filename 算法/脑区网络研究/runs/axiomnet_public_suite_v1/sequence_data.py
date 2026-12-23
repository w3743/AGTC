"""Fixed official splits and deterministic synthetic task batches."""
import csv
from itertools import permutations
import zipfile

import numpy as np
import torch

from data import DATA, WIKI

LOOKBACK = 96
LISTOPS_TOKENS = {token: i for i, token in enumerate(
    ("<pad>", *map(str, range(10)), "[MIN", "[MAX", "[MED", "[SM", "]", "<unused>"))}


def generator(seed, device="cuda"):
    return torch.Generator(device=device).manual_seed(seed)


def mqar(count, length, rng, device):
    """Zoology MQAR layout and power law with the historical 128-token alphabet."""
    pairs, vocab = 32, 128
    keys = torch.rand(count, vocab // 2 - 1, device=device, generator=rng).argsort(1)[:, :pairs] + 1
    answers = torch.rand(count, vocab // 2, device=device, generator=rng).argsort(1)[:, :pairs]
    slots = torch.arange(1, (length - 2 * pairs) // 2 + 1, dtype=torch.float32, device=device)
    gap = torch.multinomial(slots.pow(-0.99).expand(count, -1), pairs, generator=rng,
                            replacement=False)
    insert = 2 * pairs + gap * 2
    x = torch.randint(vocab, (count, length), device=device, generator=rng)
    x[:, :2 * pairs:2] = keys
    x[:, 1:2 * pairs:2] = answers + vocab // 2
    x.scatter_(1, insert, keys)
    return x, answers, (torch.arange(count, device=device)[:, None], insert)


def s5_table():
    group = list(permutations(range(5)))
    ids = {x: i for i, x in enumerate(group)}
    return torch.tensor([[ids[tuple(a[j] for j in b)] for b in group] for a in group])


def s5(count, length, rng, device, table):
    x = torch.randint(120, (count, length), device=device, generator=rng)
    result = x[:, 0]
    prefix = [result]
    for symbol in x[:, 1:].unbind(1):
        result = table[result, symbol]
        prefix.append(result)
    return x, torch.stack(prefix, 1), None


class SyntheticData:
    def __init__(self, name, device):
        self.name, self.device = name, device
        self.table = s5_table().to(device) if name == "S5" else None

    def batches(self, split, batch, rng, steps=None, length=None):
        train = split == "train"
        for _ in range(steps if train else 32):
            if self.name == "MQAR-256":
                yield mqar(batch, length or 256, rng, self.device)
            else:
                if train:
                    n = int(torch.randint(4, 33, (), device=self.device, generator=rng))
                else:
                    n = length or 32
                yield s5(batch, n, rng, self.device, self.table)


class WikiData:
    def __init__(self, device):
        self.device = device
        with zipfile.ZipFile(DATA / WIKI) as archive:
            self.splits = {split: torch.frombuffer(bytearray(archive.read(f"wikitext-2-raw/wiki.{split}.raw")),
                                                  dtype=torch.uint8).to(device)
                           for split in ("train", "valid", "test")}

    def batches(self, split, batch, rng, steps=None, length=None):
        length = length or 256
        stream = self.splits[split]
        offset = torch.arange(length, device=self.device)
        if split == "train":
            for _ in range(steps):
                start = torch.randint(len(stream) - length, (batch,), device=self.device, generator=rng)
                index = start[:, None] + offset
                yield stream[index].long(), stream[index + 1].long(), None
        else:
            starts = torch.arange(0, len(stream) - 1, length, device=self.device)
            for start in starts.split(batch):
                index = start[:, None] + offset
                labels = stream[(index + 1).clamp_max(len(stream) - 1)].long()
                labels.masked_fill_(index + 1 >= len(stream), -100)
                yield stream[index.clamp_max(len(stream) - 1)].long(), labels, None


class ListOpsData:
    def __init__(self, device):
        self.device = device
        self.splits = {}
        for split, upstream in (("train", "train"), ("valid", "val"), ("test", "test")):
            file = DATA / f"listops-{upstream}.tsv"
            packed = file.with_suffix(".npz")
            if not packed.exists():
                self.pack(file, packed)
            with np.load(packed) as data:
                self.splits[split] = tuple(torch.from_numpy(data[n]).to(device) for n in ("x", "y", "length"))

    @staticmethod
    def pack(file, packed):
        import os

        with file.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            examples = [(bytes(LISTOPS_TOKENS[token] for token in row["Source"].split()
                               if token not in ("(", ")")), int(row["Target"])) for row in reader]
        x = np.zeros((len(examples), 2000), dtype=np.uint8)
        y = np.empty(len(examples), dtype=np.uint8)
        length = np.empty(len(examples), dtype=np.int32)
        for i, (tokens, target) in enumerate(examples):
            x[i, :len(tokens)] = np.frombuffer(tokens, dtype=np.uint8)
            length[i], y[i] = len(tokens), target
        tmp = packed.with_name(f"{packed.stem}.{os.getpid()}.npz")
        np.savez(tmp, x=x, y=y, length=length)
        tmp.replace(packed)

    def batches(self, split, batch, rng, **unused):
        x, y, length = self.splits[split]
        order = (torch.randperm(len(y), device=self.device, generator=rng) if split == "train" else
                 torch.arange(len(y), device=self.device))
        for rows in order.split(batch):
            end = length[rows].long()
            # Quantize the truncated padded length to limit distinct Triton specializations.
            xlen = min(x.shape[1], (int(end.max()) + 127) // 128 * 128)
            yield x[rows, :xlen].long(), y[rows].long(), (torch.arange(len(rows), device=self.device), end - 1)


class ForecastData:
    def __init__(self, name, horizon, device):
        import pandas as pd

        self.horizon, self.device = horizon, device
        x = pd.read_csv(DATA / f"{name.lower() if name == 'Weather' else name}.csv")
        dims = x.drop(columns="date").to_numpy(dtype=np.float64)
        if name == "Weather":
            train, test = int(len(dims) * 0.7), int(len(dims) * 0.2)
            bounds = (0, train, len(dims) - test, len(dims))
        else:
            factor = 4 if name == "ETTm1" else 1
            bounds = tuple(n * 30 * 24 * factor for n in (0, 12, 16, 20))
        train = dims[:bounds[1]]
        self.values = torch.as_tensor((dims - train.mean(0)) / train.std(0), dtype=torch.float32,
                                      device=device)
        self.bounds = dict(zip(("train", "valid", "test"), zip(bounds, bounds[1:])))
        self.offset = torch.arange(LOOKBACK + horizon, device=device)

    def batches(self, split, batch, rng, **unused):
        start, end = self.bounds[split]
        start = max(0, start - LOOKBACK)
        count = end - start - LOOKBACK - self.horizon + 1
        order = (torch.randperm(count, device=self.device, generator=rng) if split == "train" else
                 torch.arange(count, device=self.device))
        for rows in order.split(batch):
            windows = self.values[start + rows[:, None] + self.offset]
            yield windows[:, :LOOKBACK], windows[:, LOOKBACK:], None
