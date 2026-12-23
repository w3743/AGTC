"""Task front ends, prediction heads, parameter budgets and published anchors."""
from functools import lru_cache
from itertools import product
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import StochasticDepth

from anchors import ForecastAnchor
from fair_models import ANCHORS, FAMILIES, VISION, Backbone, SequenceModel, Task, parameters

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = ROOT / ".cache" / "axiomnet_public_suite_v1"
DATA = CACHE / "data"

POP = {
    "RepeatPrevious": ("popgym-RepeatPreviousEasy-v0", 4, 4),
    "RepeatFirst": ("popgym-RepeatFirstEasy-v0", 4, 4),
    "Autoencode": ("popgym-AutoencodeEasy-v0", 6, 4),
    "PositionOnlyCartPole": ("popgym-PositionOnlyCartPoleEasy-v0", 2, 2),
}
MUJOCO = {
    "HalfCheetah-v5": (17, 6),
    "Hopper-v5": (11, 3),
    "Walker2d-v5": (17, 6),
}
TASKS = {
    "WikiText-2": Task(256, 256, 1_500_000, 6, 8, 256, True),
    "MQAR-256": Task(128, 64, 300_000, 4, 4, 256, True),
    "S5": Task(120, 120, 250_000, 4, 4, 32, True),
    "ListOps": Task(17, 10, 300_000, 4, 4, 2000, True),
    "SpeechCommands-v2": Task(64, 35, 450_000, 4, 4, 101, group="audio"),
    "CIFAR-10": Task(48, 10, 1_600_000, 6, 8, 64, group="vision"),
    "CIFAR-100": Task(48, 100, 1_600_000, 6, 8, 64, group="vision"),
}
for dataset, channels in (("ETTh1", 7), ("ETTm1", 7), ("Weather", 21)):
    for horizon in (96, 192):
        TASKS[f"{dataset}-H{horizon}"] = Task(channels, channels, 200_000, 4, 4, 96,
                                              horizon=horizon, group="forecast")
for name, (_, obs, actions) in POP.items():
    TASKS[name] = Task(obs, actions, 65_000, 2, 4, 1, group="rl")
for name, (obs, actions) in MUJOCO.items():
    TASKS[name] = Task(obs, actions, 80_000, 2, 4, 1, group="rl", continuous=True)

FLAGSHIP_DOMAINS = {
    "Language modeling": ("WikiText-2",),
    "Associative recall": ("MQAR-256",),
    "Physical forecasting": ("ETTm1-H96",),
    "Memory RL and locomotion": ("RepeatPrevious", "RepeatFirst", "Hopper-v5", "Walker2d-v5"),
    "Vision and speech": ("CIFAR-10", "CIFAR-100", "SpeechCommands-v2"),
}
FLAGSHIP_TASKS = tuple(task for names in FLAGSHIP_DOMAINS.values() for task in names)


def families(task):
    if task.group == "vision":
        return VISION
    if task.group == "forecast":
        return FAMILIES + ANCHORS
    return FAMILIES


class RevIN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def normalize(self, x):
        mean = x.mean(1, keepdim=True).detach()
        scale = (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt().detach()
        return (x - mean) / scale * self.gain + self.bias, (mean, scale)

    def denormalize(self, y, stats):
        mean, scale = stats
        return (y - self.bias) / (self.gain + 1e-10) * scale + mean


class Forecast(nn.Module):
    def __init__(self, family, width, task):
        super().__init__()
        self.revin = RevIN(task.inputs)
        self.input = nn.Linear(task.inputs, width)
        self.backbone = Backbone(family, width, task.depth, task.heads)
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.channel = nn.Linear(width, task.inputs)
        self.temporal = nn.Linear(task.length, task.horizon)

    def forward(self, x):
        x, stats = self.revin.normalize(x)
        x, _ = self.backbone(self.input(x))
        y = self.channel(self.norm(x))
        return self.revin.denormalize(self.temporal(y.transpose(1, 2)).transpose(1, 2), stats)


class VisionBlock(nn.Module):
    def __init__(self, width, heads, rate):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.drop = StochasticDepth(rate, "row")

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.drop(self.attention(h, h, h, need_weights=False)[0])
        return x + self.drop(self.ff(self.norm2(x)))


class PatchClassifier(nn.Module):
    def __init__(self, family, width, task):
        super().__init__()
        self.patch = nn.Conv2d(3, width, 4, stride=4)
        self.position = nn.Parameter(torch.empty(1, 64, width))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.family = family
        rates = [0.1 * i / (task.depth - 1) for i in range(task.depth)]
        if family == "AxiomNet":
            self.backbone = Backbone(family, width, task.depth, task.heads)
            self.drop = nn.ModuleList(StochasticDepth(rate, "row") for rate in rates)
            self.norm = nn.RMSNorm(width, eps=1e-6)
        else:
            self.backbone = nn.Sequential(*(VisionBlock(width, task.heads, rate) for rate in rates))
            self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, task.outputs)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2) + self.position
        if self.family == "AxiomNet":
            if self.training:
                # Drop whole residual increments externally. Each imported block is unchanged.
                for block, drop in zip(self.backbone.axiom.blocks, self.drop):
                    y, _, _ = block(x)
                    x = x + drop(y - x)
            else:
                x, _ = self.backbone(x)
        else:
            x = self.backbone(x)
        return self.head(self.norm(x).mean(1))


class ResidualImageBlock(nn.Module):
    def __init__(self, channels_in, channels_out, stride, rate):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 3, stride, 1, bias=False),
            nn.BatchNorm2d(channels_out), nn.ReLU(),
            nn.Conv2d(channels_out, channels_out, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels_out), StochasticDepth(rate, "row"),
        )
        self.skip = (nn.Identity() if stride == 1 else
                     nn.Sequential(nn.Conv2d(channels_in, channels_out, 1, stride, bias=False),
                                   nn.BatchNorm2d(channels_out)))

    def forward(self, x):
        return F.relu(self.skip(x) + self.conv(x))


class CifarResNet(nn.Module):
    def __init__(self, width, task):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(width), nn.ReLU())
        layers = []
        input_width = width
        for stage in range(3):
            channels = width * 2 ** stage
            for block in range(2):
                layers.append(ResidualImageBlock(input_width, channels, 2 if stage and not block else 1,
                                                 0.1 * len(layers) / 5))
                input_width = channels
        self.blocks = nn.Sequential(*layers)
        self.head = nn.Linear(input_width, task.outputs)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)).mean((2, 3)))


class Policy(nn.Module):
    def __init__(self, family, width, task):
        super().__init__()
        self.input = nn.Linear(task.inputs, width)
        self.backbone = Backbone(family, width, task.depth, task.heads)
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.actor = nn.Linear(width, task.outputs)
        self.critic = nn.Linear(width, 1)
        if task.continuous:
            self.log_std = nn.Parameter(torch.zeros(task.outputs))
        for module, gain in ((self.input, 2 ** 0.5), (self.actor, 0.01), (self.critic, 1.0)):
            if module.weight.device.type != "meta":
                nn.init.orthogonal_(module.weight, gain)
                nn.init.zeros_(module.bias)

    def forward(self, observation, state=None, reset=None, cache=False):
        x, state = self.backbone(self.input(observation), state, reset, cache)
        x = self.norm(x)
        return self.actor(x), self.critic(x).squeeze(-1), state


def make_model(task, family, width):
    if family in ANCHORS:
        return ForecastAnchor(family, task)
    if task.group == "rl":
        return Policy(family, width, task)
    if task.group == "forecast":
        return Forecast(family, width, task)
    if task.group == "vision":
        return CifarResNet(width, task) if family == "ResNet" else PatchClassifier(family, width, task)
    return SequenceModel(family, width, task)


def budget_candidates(task, family):
    stride = 2 * task.heads if family == "ViT" else task.heads if family != "ResNet" else 1
    with torch.device("meta"):
        low, high = 1, 512 // stride
        while low < high:
            mid = (low + high) // 2
            if parameters(make_model(task, family, mid * stride)) < 0.9 * task.target:
                low = mid + 1
            else:
                high = mid
        choices = []
        for index in range(low, 512 // stride + 1):
            width = index * stride
            count = parameters(make_model(task, family, width))
            if count > 1.1 * task.target:
                break
            choices.append((width, count))
        return choices


@lru_cache
def matched_widths(task):
    model_families = tuple(family for family in families(task) if family not in ANCHORS)
    combinations = product(*(budget_candidates(task, family) for family in model_families))
    best, best_error = None, float("inf")
    for group in combinations:
        widths, counts = zip(*group)
        if max(counts) / min(counts) > 1.10:
            continue
        error = sum((count - task.target) ** 2 for count in counts)
        if error < best_error:
            best, best_error = widths, error
    if best is None:
        raise ValueError(f"No hardware-aligned widths match the budget for {task}")
    return dict(zip(model_families, best))


def choose_width(task, family):
    return None if family in ANCHORS else matched_widths(task)[family]
