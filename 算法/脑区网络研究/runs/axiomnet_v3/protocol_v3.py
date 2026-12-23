"""Adapt only the model factory in the archived task recipes."""
from argparse import Namespace
from dataclasses import replace
from functools import lru_cache
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from models_v3 import Backbone, CANDIDATES, CLEAN, TRACE_NAMES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = ROOT / ".cache" / "axiomnet_v3"
PUBLIC = HERE.parent / "axiomnet_public_suite_v1"
V1 = HERE.parent / "axiomnet_v1"
V2 = HERE.parent / "axiomnet_v2"
sys.path[1:1] = [str(PUBLIC), str(V2)]

import task_models as public
import tracking
from data import DATA
from train import require_n1x

LUNAR = "LunarLander-v3"
TRACKING = ("Parity", "A4")
BONUS = "S5-v2"
FORECAST = "ETTm1-H96"
PPO = ("Hopper-v5", "Walker2d-v5")
MEMORY_RL = ("RepeatPrevious", "RepeatFirst")
VISION = ("CIFAR-10", "CIFAR-100")
GUARDRAILS = ("MQAR-256", "SpeechCommands-v2", "WikiText-2")
PILOT_TASKS = (*TRACKING, *PPO, FORECAST, LUNAR, *GUARDRAILS)
FINAL_TASKS = (*TRACKING, *PPO, FORECAST, LUNAR, *MEMORY_RL, *GUARDRAILS, *VISION)
TASKS = dict(public.TASKS)
TASKS.update({name: replace(TASKS[name], target=168_000) for name in TRACKING})
TASKS.update({name: replace(TASKS[name], target=75_000) for name in PPO})
TASKS[LUNAR] = public.Task(8, 4, 64_000, 2, 4, 1, group="rl")


class SuiteBackbone(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.axiom = core

    def forward(self, x, state=None, reset=None, cache=False):
        y, state, _ = self.axiom(x, state, reset)
        return y, state


def make_model(name, family, width, inner):
    task = TASKS[name]
    core = Backbone(width, task.heads, task.depth, inner, family)
    if name == LUNAR:
        from control import Policy
        model = Policy("AxiomNet", task.inputs, task.outputs, False, "lunar")
        if model.enc.out_features != width:
            model.enc = nn.Linear(task.inputs, width)
            model.actor = nn.Linear(width, task.outputs)
            model.value = nn.Linear(width, 1)
            if model.actor.weight.device.type != "meta":
                for module, gain in ((model.actor, 0.01), (model.value, 1.0)):
                    nn.init.orthogonal_(module.weight, gain)
                    nn.init.zeros_(module.bias)
        model.core = core
        return model
    model = public.make_model(task, "AxiomNet", width)
    model.backbone = SuiteBackbone(core)
    return model


def budget_options(name, family):
    task = TASKS[name]
    # The published recipes fix the number of heads. Prefer an 8-aligned
    # width whenever it meets the budget. Some small budgets need head alignment.
    options = []
    for width in range(16, 193, task.heads):
        for inner in ((2 * width,) if family == CLEAN else (3 * width // 2, 2 * width)):
            core = 5 * width ** 2 + 3 * width * inner + (6 + 2 * task.heads) * width + 5 * task.heads
            if family != CLEAN:
                core += 6 * width ** 2 + 8 * width
            count = core * task.depth
            if not .8 * task.target <= count <= 1.1 * task.target:
                continue
            with torch.device("meta"):
                total = sum(p.numel() for p in make_model(name, family, width, inner).parameters())
            error = abs(total / task.target - 1)
            if error <= .10:
                options.append((error > .05, width % math.lcm(task.heads, 8) != 0, error, -inner,
                                width, inner, total))
    return options


@lru_cache
def matched_configurations(name):
    options = product(*(budget_options(name, family) for family in CANDIDATES))
    valid = [pair for pair in options if max(a[-1] for a in pair) / min(a[-1] for a in pair) <= 1.10]
    if not valid:
        raise ValueError(f"No pair of configurations within the 10% budget for {name}")
    chosen = min(valid, key=lambda pair: (sum(a[0] for a in pair), sum(a[1] for a in pair),
                                         sum(a[2] for a in pair), pair))
    return {family: a[-3:] for family, a in zip(CANDIDATES, chosen, strict=True)}


def configuration(name, family):
    return matched_configurations(name)[family]


def run_public(cell):
    import rl
    import train

    name, family = cell.task, cell.family
    width, inner, _ = configuration(name, family)
    module = rl if name in (*PPO, *MEMORY_RL) else train
    recipe = rl.run_control if module is rl else train.run_supervised

    def candidate(task, _family, chosen):
        model = make_model(name, family, chosen, inner)
        if module is rl:
            from stream_v2 import capture_policy_steps
            capture_policy_steps(model)
        return model

    with patch.object(module, "make_model", candidate), patch.object(module, "choose_width", return_value=width):
        return recipe(name, "AxiomNet", cell.seed, cell.lr, cell.stage, cell.path)


def run_tracking(cell):
    width, inner, _ = configuration(cell.task, cell.family)
    factory = lambda task, family, selected: make_model(cell.task, family, selected, inner)
    with patch.object(tracking, "choose_width", return_value=width):
        return tracking.run_tracking(cell.task, cell.family, cell.seed, cell.lr, cell.path, factory)


def lunar_gates(audit, model):
    observed, paired, events = (np.concatenate(parts) for parts in zip(*audit))
    result = {"fields": TRACE_NAMES, "max_beta_by_layer_head": [
        (1 + block.max_beta_logit.detach().sigmoid()).tolist() for block in model.core.blocks]}
    for name, mask in (("spike", events[:, 1]), ("strict_clean", ~events.any(axis=1))):
        actual, clean = observed[mask], paired[mask]
        values = actual.reshape(-1, len(TRACE_NAMES))
        beta = values[:, 2]
        result[name] = dict(steps=int(mask.sum()), layer_head_observations=len(values),
                            beta_lt_005=int((beta < .05).sum()), beta_gt_1=int((beta > 1).sum()),
                            mean=dict(zip(TRACE_NAMES, values.mean(0, dtype=np.float64).tolist())) if len(values) else None,
                            paired_mean=dict(zip(TRACE_NAMES, (actual - clean).mean((0, 1, 2),
                                                                                  dtype=np.float64).tolist())) if len(values) else None)
    return result


def run_lunar(cell):
    import control

    require_n1x()
    start = time.monotonic()
    width, inner, _ = configuration(LUNAR, cell.family)
    args = Namespace(task="lunar", family=cell.family, seed=cell.seed, updates=None, envs=64,
                     episodes=32, device="cuda", cache=cell.path, graph=True, archived=False)
    control.configure(cell.seed, "cuda", 1)
    model = make_model(LUNAR, cell.family, width, inner)
    with patch.object(control, "policy_for", return_value=model), patch.object(control, "summarize_gates", lunar_gates):
        control.train_and_score(args, f"{LUNAR} {cell.family} s{cell.seed}", cell.path)
    result = read(cell.path / "summary.json")
    result["test"] = {key: dict(values, **{"return": values["mean"]}) for key, values in result.pop("regimes").items()}
    return dict(result, width=width, elapsed_seconds=time.monotonic() - start)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_data():
    import numpy as np

    provenance = read(PUBLIC / "data_provenance.json")
    audited = {}
    for name in ("ETTm1.csv", "wikitext-2-raw-v1.zip", "speech_commands_v0.02.tar.gz",
                 "cifar-10-python.tar.gz", "cifar-100-python.tar.gz"):
        sha = digest(DATA / name)
        if sha != provenance[name]["sha256"]:
            raise RuntimeError(f"Cached archive differs from the published digest for {name}")
        audited[name] = {"sha256": sha}
    feat = DATA / "speech_v2_logmel"
    prior = read(ROOT / ".cache" / "axiomnet_v2" / "data_audit.json")
    for name, count in (("train", 84843), ("valid", 9981), ("test", 11005), ("test-noise", 11005)):
        path = feat / f"{name}.npy"
        key = str(path.relative_to(DATA))
        sha = digest(path)
        shape = np.load(path, mmap_mode="r").shape
        if sha != prior[key]["sha256"] or shape != (count, 101, 64):
            raise RuntimeError(f"Cached speech features differ from verified v2 inputs for {name}")
        audited[key] = {"sha256": sha, "shape": shape}
    names = (("labels.txt", None), ("train-labels.npy", 84843),
             ("valid-labels.npy", 9981), ("test-labels.npy", 11005))
    for name, count in names:
        path = feat / name
        if count is None:
            if len(path.read_text(encoding="utf-8").splitlines()) != 35:
                raise RuntimeError("Expected 35 speech labels")
        else:
            labels = np.load(path, mmap_mode="r")
            if labels.shape != (count,) or labels.min() < 0 or labels.max() >= 35:
                raise RuntimeError(f"Invalid cached labels for {name}")
        audited[str(path.relative_to(DATA))] = {"sha256": digest(path)}
    return audited
