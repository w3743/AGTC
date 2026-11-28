"""CIFAR training transforms and Speech Commands v2 waveform preprocessing."""
import io
import math
import os
import pickle
import tarfile
import wave

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision.transforms import v2

from data import DATA, SPEECH
from sequence_data import generator


class CifarImages(Dataset):
    def __init__(self, x, y, training):
        self.x, self.y = x, y
        self.transform = (v2.Compose([v2.RandomCrop(32, padding=4), v2.RandomHorizontalFlip(),
                                      v2.RandAugment(num_ops=2, magnitude=9)])
                          if training else None)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        if self.transform is None:
            return self.x[index], self.y[index]
        index, aug_seed = index
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(aug_seed)
            x = self.transform(self.x[index])
        return x, self.y[index]


class CifarSampler(Sampler):
    def __init__(self, size):
        self.size = size
        self.rng = None

    def __iter__(self):
        epoch_seed = self.rng.initial_seed() << 32
        return ((i, epoch_seed + i) for i in torch.randperm(self.size, generator=self.rng).tolist())

    def __len__(self):
        return self.size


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
        with tarfile.open(DATA / archive_name) as archive:
            for split, names in subsets.items():
                arrays = [pickle.load(archive.extractfile(name), encoding="bytes") for name in names]
                x = torch.from_numpy(np.concatenate([data[b"data"] for data in arrays])).view(-1, 3, 32, 32)
                y = torch.tensor([label for data in arrays for label in data[key]])
                if len(y) != (50000 if split == "train" else 10000):
                    raise ValueError("Unexpected CIFAR split size")
                self.splits[split] = CifarImages(x, y, split == "train")
        if pilot:
            training = self.splits.pop("train")
            self.splits.pop("test")
            order = torch.randperm(len(training), generator=generator(76340, "cpu"))
            self.splits["valid"] = CifarImages(training.x[order[:5000]], training.y[order[:5000]], False)
            self.splits["train"] = CifarImages(training.x[order[5000:]], training.y[order[5000:]], True)
        self.training_loader = None
        self.sampler = CifarSampler(len(self.splits["train"]))

    def batches(self, split, batch, rng, **unused):
        if split == "train":
            self.sampler.rng = rng
            if self.training_loader is None:
                workers = int(os.environ.get("AXIOM_CIFAR_WORKERS", "4"))
                self.training_loader = DataLoader(
                    self.splits[split], batch_size=batch, sampler=self.sampler,
                    generator=generator(82795, "cpu"), num_workers=workers,
                    multiprocessing_context="spawn" if workers else None,
                    persistent_workers=bool(workers),
                )
            loader = self.training_loader
        else:
            loader = DataLoader(self.splits[split], batch_size=batch, generator=generator(0, "cpu"))
        for x, y in loader:
            yield x.to(self.device, non_blocking=True).float().div_(255), y.to(self.device), None

    def normalize(self, x):
        return (x - self.mean) / self.std

    def train_augment(self, x, y, np_rng, torch_rng):
        alpha = 0.8 if np_rng.random() < 0.5 else 1.0
        lam = np_rng.beta(alpha, alpha)
        other = torch.randperm(len(x), device=x.device, generator=torch_rng)
        y = F.one_hot(y, self.classes).float() * 0.9 + (0.1 / self.classes)
        if alpha == 0.8:
            x = x * lam + x[other] * (1 - lam)
        else:
            height, width = x.shape[-2:]
            half = int(math.sqrt(1 - lam) * height / 2)
            row, col = np_rng.integers(0, height, size=2)
            y0, y1 = max(0, row - half), min(height, row + half)
            x0, x1 = max(0, col - half), min(width, col + half)
            x[:, :, y0:y1, x0:x1] = x[other, :, y0:y1, x0:x1]
            lam = 1 - (y1 - y0) * (x1 - x0) / (height * width)
        return self.normalize(x), y * lam + y[other] * (1 - lam)

    def corrupt(self, x, regime, rng, np_rng):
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
        self.x = {split: np.load(root / f"{split}.npy", mmap_mode="r")
                  for split in ("train", "valid", "test", "test-noise")}
        self.y = {split: np.load(root / f"{split}-labels.npy") for split in ("train", "valid", "test")}

    def batches(self, split, batch, rng, **unused):
        target = self.y[split.removesuffix("-noise")]
        order = (np.random.default_rng(rng.initial_seed()).permutation(len(target)) if split == "train" else
                 np.arange(len(target)))
        for start in range(0, len(target), batch):
            rows = order[start:start + batch]
            x = torch.from_numpy(self.x[split][rows]).to(self.device, dtype=torch.float32)
            y = torch.from_numpy(target[rows]).to(self.device, dtype=torch.long)
            yield x, y, None

    def normalize(self, x):
        return (x + 5.0) / 6.0

    def corrupt(self, x, regime, rng):
        x = self.normalize(x)
        if regime == "time_dropout":
            start = torch.randint(x.shape[1] - 25 + 1, (len(x), 1), device=x.device, generator=rng)
            frame = torch.arange(x.shape[1], device=x.device)[None]
            x = x.masked_fill(((frame >= start) & (frame < start + 25))[..., None], 0)
        return x
