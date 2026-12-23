"""CIFAR training transforms and Speech Commands v2 waveform preprocessing."""
import io
import math
import pickle
import tarfile
import wave

import numpy as np
import torch
from torch.nn import functional as F

from data import DATA, SPEECH
from sequence_data import generator


class CifarData:
    def __init__(self, name, device, pilot=False):
        version = int(name.split("-")[-1])
        archive_name = f"cifar-{version}-python.tar.gz"
        subsets = ({"train": [f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)],
                    "test": ["cifar-10-batches-py/test_batch"]} if version == 10 else
                   {split: [f"cifar-100-python/{split}"] for split in ("train", "test")})
        key = b"labels" if version == 10 else b"fine_labels"
        self.mean = torch.tensor((0.4914, 0.4822, 0.4465) if version == 10 else
                                 (0.5071, 0.4867, 0.4408), device=device)[None, :, None, None]
        self.std = torch.tensor((0.2470, 0.2435, 0.2616) if version == 10 else
                                (0.2675, 0.2565, 0.2761), device=device)[None, :, None, None]
        self.splits = {}
        self.device, self.classes = device, version
        self.pixels = torch.arange(32, device=device)
        with tarfile.open(DATA / archive_name) as archive:
            for split, names in subsets.items():
                arrays = [pickle.load(archive.extractfile(name), encoding="bytes") for name in names]
                x = torch.from_numpy(np.concatenate([data[b"data"] for data in arrays])).view(-1, 3, 32, 32)
                y = torch.tensor([label for data in arrays for label in data[key]])
                if len(y) != (50000 if split == "train" else 10000):
                    raise ValueError("Unexpected CIFAR split size")
                self.splits[split] = (x.permute(0, 2, 3, 1).contiguous().to(device), y.to(device))
        if pilot:
            x, y = self.splits["train"]
            self.splits.pop("test")
            order = torch.randperm(len(y), generator=generator(76340, "cpu")).to(device)
            self.splits["valid"] = (x[order[:5000]], y[order[:5000]])
            self.splits["train"] = (x[order[5000:]], y[order[5000:]])

    def batches(self, split, batch, rng, **unused):
        x, y = self.splits[split]
        if split != "train":
            for start in range(0, len(y), batch):
                stop = start + batch
                yield x[start:stop].permute(0, 3, 1, 2).float().div_(255), y[start:stop], None
            return
        for indices in torch.randperm(len(y), device=self.device, generator=rng).split(batch):
            yield x, y[indices], indices

    def normalize(self, x):
        return (x - self.mean) / self.std

    def train_augment(self, images, y, indices, np_rng, rng):
        count = len(y)
        pixels = self.pixels[None, :]
        row, col = torch.randint(-4, 5, (2, count, 1), device=self.device, generator=rng)
        flip = torch.rand((count, 1), device=self.device, generator=rng) < 0.5
        row = (row + pixels).abs()
        col = (col + torch.where(flip, 31 - pixels, pixels)).abs()
        row, col = torch.minimum(row, 62 - row), torch.minimum(col, 62 - col)
        x = images[indices[:, None, None], row[:, :, None], col[:, None, :]]
        x = self.normalize(x.permute(0, 3, 1, 2).float().div_(255))
        boxes = torch.rand((5, count, 1), device=self.device, generator=rng)
        erase, area, aspect, top, left = boxes
        area = (0.02 + 0.13 * area) * 1024
        aspect = 0.5 + 1.5 * aspect
        height, width = (area * aspect).sqrt().round(), (area / aspect).sqrt().round()
        top, left = (top * (33 - height)).floor(), (left * (33 - width)).floor()
        rows = (pixels >= top) & (pixels < top + height) & (erase < 0.25)
        cols = (pixels >= left) & (pixels < left + width)
        x.masked_fill_((rows[:, :, None] & cols[:, None, :])[:, None], 0)

        targets = torch.full((count, self.classes), 0.05 / self.classes, device=self.device)
        targets.scatter_(1, y[:, None], 0.95 + 0.05 / self.classes)
        mode = np_rng.random()
        if mode >= 0.5:
            return x, targets
        lam = np_rng.beta(0.2, 0.2)
        other = torch.randperm(count, device=self.device, generator=rng)
        if mode < 0.25:
            x.lerp_(x[other], 1 - lam)
        else:
            half = int(math.sqrt(1 - lam) * 16)
            row, col = np_rng.integers(0, 32, size=2)
            y0, y1 = max(0, row - half), min(32, row + half)
            x0, x1 = max(0, col - half), min(32, col + half)
            x[:, :, y0:y1, x0:x1] = x[other, :, y0:y1, x0:x1]
            lam = 1 - (y1 - y0) * (x1 - x0) / 1024
        return x, targets.lerp(targets[other], 1 - lam)

    def corrupt(self, x, regime, rng):
        if regime == "gaussian":
            return (x + 0.15 * torch.randn(x.shape, device=x.device, generator=rng)).clamp(0, 1)
        if regime == "cutout":
            start = torch.randint(17, (len(x), 2), device=x.device, generator=rng)
            coord = torch.arange(32, device=x.device)[None]
            strips = [(coord >= s[:, None]) & (coord < s[:, None] + 16) for s in start.T]
            return x.masked_fill((strips[0][:, :, None] & strips[1][:, None])[:, None], 0)
        if regime == "motion":
            return F.avg_pool2d(F.pad(x, (3, 3, 0, 0), mode="reflect"), (1, 7), stride=1)
        if regime == "box":
            return F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), 5, stride=1)
        return x


def mel_features(signal):
    window = torch.hann_window(400, device=signal.device)
    spectrum = torch.stft(signal, n_fft=512, hop_length=160, win_length=400,
                          window=window, return_complex=True).abs().square()
    points = torch.linspace(0, 2595 * math.log10(1 + 8000 / 700), 66, device=signal.device)
    hz = 700 * (10 ** (points / 2595) - 1)
    bins = torch.linspace(0, 8000, 257, device=signal.device)[:, None]
    up = (bins - hz[:-2]) / (hz[1:-1] - hz[:-2])
    down = (hz[2:] - bins) / (hz[2:] - hz[1:-1])
    filters = torch.minimum(up, down).clamp_min(0)
    return (spectrum.transpose(1, 2) @ filters).clamp_min(1e-6).log()


def read_wave(data):
    with wave.open(io.BytesIO(data)) as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Unexpected Speech Commands WAV format")
        samples = np.frombuffer(stream.readframes(16000), dtype="<i2").astype(np.float32) / 32768
    return np.pad(samples, (0, 16000 - len(samples)))


def prepare_audio(device="cuda"):
    """Pack per-split log-Mel arrays directly from the archive, without extracting WAVs."""
    output = DATA / "speech_v2_logmel"
    done = output / "labels.txt"
    if done.is_file():
        return
    output.mkdir(parents=True, exist_ok=True)
    source = DATA / SPEECH
    splits = {"train": 84843, "valid": 9981, "test": 11005}
    with tarfile.open(source, "r:gz") as archive:
        labels = sorted({m.name.removeprefix("./").split("/")[0] for m in archive
                         if m.isfile() and m.name.endswith(".wav") and "_background_noise_" not in m.name})
        names = {m.name.removeprefix("./"): m for m in archive.getmembers()
                 if m.name.removeprefix("./") in ("validation_list.txt", "testing_list.txt")}
        valid, test = (set(archive.extractfile(names[name]).read().decode().splitlines())
                       for name in ("validation_list.txt", "testing_list.txt"))
    labels = {name: i for i, name in enumerate(labels)}
    if len(labels) != 35:
        raise ValueError(f"Expected 35 Speech Commands labels, found {len(labels)}")
    files = {split: np.lib.format.open_memmap(output / f"{split}.npy", mode="w+",
                                             dtype=np.float16, shape=(count, 101, 64))
             for split, count in splits.items()}
    noise_file = np.lib.format.open_memmap(output / "test-noise.npy", mode="w+",
                                          dtype=np.float16, shape=(splits["test"], 101, 64))
    targets = {split: np.empty(count, dtype=np.uint8) for split, count in splits.items()}
    offset = dict.fromkeys(splits, 0)
    queue = {split: [] for split in splits}
    rng = generator(20261128, device)

    def flush(split):
        if not queue[split]:
            return
        waves, categories = zip(*queue[split])
        x = torch.as_tensor(np.stack(waves), device=device)
        start = offset[split]
        rows = slice(start, start + len(x))
        files[split][rows] = mel_features(x).half().cpu().numpy()
        if split == "test":
            eps = torch.randn(x.shape, device=device, generator=rng)
            scale = ((x.square().mean(1, keepdim=True) / eps.square().mean(1, keepdim=True))
                     * 10 ** (-5 / 10)).sqrt()
            noise_file[rows] = mel_features(x + eps * scale).half().cpu().numpy()
        targets[split][rows] = categories
        offset[split] += len(x)
        queue[split].clear()

    with tarfile.open(source, "r|gz") as archive, torch.inference_mode():
        for member in archive:
            name = member.name.removeprefix("./")
            label = name.split("/")[0]
            if not member.isfile() or not name.endswith(".wav") or label not in labels:
                continue
            split = "test" if name in test else "valid" if name in valid else "train"
            queue[split].append((read_wave(archive.extractfile(member).read()), labels[label]))
            if len(queue[split]) == 128:
                flush(split)
        for split in splits:
            flush(split)
            files[split].flush()
            np.save(output / f"{split}-labels.npy", targets[split])
    noise_file.flush()
    if offset != splits:
        raise ValueError(f"Unexpected packed audio counts {offset}")
    tmp = output / "labels.part"
    tmp.write_text("\n".join(labels) + "\n", encoding="utf-8")
    tmp.replace(done)


class AudioData:
    def __init__(self, device):
        root = DATA / "speech_v2_logmel"
        if not (root / "labels.txt").is_file():
            raise RuntimeError("Run audio preprocessing before training")
        self.device = device
        self.x = {split: torch.as_tensor(np.load(root / f"{split}.npy"), device=device)
                  for split in ("train", "valid", "test", "test-noise")}
        self.y = {split: torch.as_tensor(np.load(root / f"{split}-labels.npy"), device=device,
                                         dtype=torch.long)
                  for split in ("train", "valid", "test")}

    def batches(self, split, batch, rng, steps=None, **unused):
        target = self.y[split.removesuffix("-noise")]
        features = self.x[split]
        if split == "train":
            # Keep the original permutation stream while gathering packed features on CUDA.
            order = torch.as_tensor(np.random.default_rng(rng.initial_seed()).permutation(len(target)),
                                    device=self.device)
            if steps is not None:
                order = order[:steps * batch]
            for rows in order.split(batch):
                yield features[rows].float(), target[rows], None
            return
        for start in range(0, len(target), batch):
            rows = slice(start, start + batch)
            yield features[rows].float(), target[rows], None

    def normalize(self, x):
        return (x + 5.0) / 6.0

    def corrupt(self, x, regime, rng):
        x = self.normalize(x)
        if regime == "time_dropout":
            start = torch.randint(x.shape[1] - 25 + 1, (len(x), 1), device=x.device, generator=rng)
            frame = torch.arange(x.shape[1], device=x.device)[None]
            x = x.masked_fill(((frame >= start) & (frame < start + 25))[..., None], 0)
        return x
