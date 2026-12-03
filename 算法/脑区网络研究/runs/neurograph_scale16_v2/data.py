"""同一种子各臂使用同批数据。评估随机流独立于训练与路由噪声。"""

from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

import torch

from .model import TASKS
from runs.axiomnet_v3 import protocol_v3
from ortho_bench import run_vision_cifar as vision
from runs.axiomnet_public_suite_v1.sequence_data import ForecastData
from runs.axiomnet_public_suite_v1.data import DATA, FILES

ROOT = Path(__file__).resolve().parents[4]
CACHE = ROOT / ".cache" / "neurograph_scale16_v2"
TRAIN_BATCHES = dict(zip(TASKS, (96, 64, 256, 32)))
EVAL_BATCHES = dict(zip(TASKS, (128, 64, 256, 64)))
EVAL_SAMPLES = 4096
CASES = (
    ("A4", "A4_L32", 32), ("A4", "A4_L128", 128),
    ("MQAR", "MQAR_L128", 128), ("MQAR", "MQAR_L256", 256),
    ("CIFAR", "CIFAR", 64), ("ETT", "ETT_clean", 96), ("ETT", "ETT_stress", 96),
)
PRIMARY_CASES = ("A4_L32", "MQAR_L128", "CIFAR", "ETT_clean")


def generator(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


class Data:
    def __init__(self):
        archive = vision.CACHE / "cifar-10-python.tar.gz"
        if not archive.is_file():
            raise FileNotFoundError(archive)
        self.vision = vision.Data()
        ett = DATA / "ETTm1.csv"
        with ett.open("rb") as stream:
            self.ett_sha = file_digest(stream, "sha256").hexdigest()
        if self.ett_sha != FILES[ett.name][2]:
            raise ValueError("ETTm1 缓存摘要不符")
        self.ett = ForecastData("ETTm1", 96, "cuda")
        self.table = protocol_v3.tracking.multiplication("A4", "cuda")

    @property
    def provenance(self):
        return dict(cifar_sha256=self.vision.sha256, ett_sha256=self.ett_sha,
                    ett_bounds=self.ett.bounds, cifar_splits=(len(self.vision.y), len(self.vision.test_y)))

    def synthetic(self, task, batch, length, rng):
        if task == "A4":
            tokens = torch.randint(12, (batch, length), generator=rng, device="cuda")
            return tokens, protocol_v3.tracking.products(tokens, self.table), None

        pairs = 16
        keys = (torch.rand((batch, 63), generator=rng, device="cuda").argsort(1)[:, :pairs] + 1)
        values = torch.rand((batch, 64), generator=rng, device="cuda").argsort(1)[:, :pairs]
        positions = (torch.rand((batch, length // 2), generator=rng, device="cuda")
                     .argsort(1)[:, :pairs] + length // 2)
        x = torch.zeros((batch, length), dtype=torch.long, device="cuda")
        x[:, :2 * pairs:2] = keys
        x[:, 1:2 * pairs:2] = values + 64
        x.scatter_(1, positions, keys)
        return x, values.contiguous(), positions.contiguous()

    @lru_cache(maxsize=4)
    def cifar_order(self, seed, epoch):
        return torch.randperm(len(self.vision.y), generator=generator(88_000_000 + seed * 10_000 + epoch),
                              device="cuda")

    def cifar_train(self, seed, step, batch, rng):
        n = len(self.vision.y)
        epoch, start = divmod(step * batch, n)
        rows = self.cifar_order(seed, epoch)[start:start + batch]
        if len(rows) < batch:
            rows = torch.cat((rows, self.cifar_order(seed, epoch + 1)[:batch - len(rows)]))
        offsets = torch.randint(9, (batch, 2), generator=rng, device="cuda")
        flips = torch.randint(2, (batch, 1), generator=rng, device="cuda").bool()
        axis = self.vision.axis
        r = axis + offsets[:, :1]
        c = torch.where(flips, 31 - axis, axis) + offsets[:, 1:]
        images = self.vision.train[rows[:, None, None], r[:, :, None], c[:, None, :]]
        return self.vision.normalize(images.permute(0, 3, 1, 2)), self.vision.y[rows], None

    def training(self, seed, step, batches=TRAIN_BATCHES):
        rngs = [generator(1_000_000_000 + seed * 20_000_000 + step * 4 + i) for i in range(4)]
        start, end = self.ett.bounds["train"]
        rows = torch.randint(start, end - 192 + 1, (batches["ETT"],), generator=rngs[3], device="cuda")
        windows = self.ett.values[rows[:, None] + self.ett.offset]
        return (
            self.synthetic("A4", batches["A4"], 32, rngs[0]),
            self.synthetic("MQAR", batches["MQAR"], 128, rngs[1]),
            self.cifar_train(seed, step, batches["CIFAR"], rngs[2]),
            (windows[:, :96], windows[:, 96:], None),
        )

    def evaluation(self, task, case, length):
        batch = EVAL_BATCHES[task]
        if task in ("A4", "MQAR"):
            rng = generator(47_000_013 + length if task == "A4" else 49_000_013 + length)
            x, y, q = self.synthetic(task, EVAL_SAMPLES, length, rng)
            for n in range(0, len(x), batch):
                s = slice(n, n + batch)
                yield x[s], y[s], None if q is None else q[s]
        elif task == "CIFAR":
            for x, y in zip(self.vision.test.split(batch), self.vision.test_y.split(batch)):
                yield x, y, None
        else:
            rng = generator(43982)
            for x, y, _ in self.ett.batches("test", batch, generator(43981)):
                if case == "ETT_stress":
                    keep = torch.rand((len(x), 1, 7), device=x.device, generator=rng) >= .10
                    noise = torch.randn(x.shape, device=x.device, generator=rng) * .25
                    x = (x + noise).masked_fill(~keep, 0)
                yield x, y, None

    def routing_probe(self):
        """固定训练内探针避免重复窥视正式测试集。"""
        return tuple(x for x, _, _ in self.training(17, 999, dict.fromkeys(TASKS, 256)))
