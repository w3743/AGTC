"""Train two-layer residual Box2D baselines with the archived v3 PPO recipe."""
import argparse
from argparse import Namespace
from pathlib import Path
from statistics import mean, stdev
import time
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from protocol_v3 import CACHE, HERE, LUNAR, ROOT, TASKS, digest, read, require_n1x
from fair_models import Backbone
import control


BASELINES = ("GRU", "CausalTransformer", "MambaSSM")
AXIOM = "AxiomV3-Unified"
SEEDS = (0, 1, 2)
DIRECTORY = CACHE / "fair_lunar_baselines"
SUMMARY = HERE / "lunar_fair_baselines.json"
AXIOM_PARAMETERS = 62_613
# Gymnasium truncates LunarLander at 1,000 actions. CUDA graphs need a fixed
# input shape, so pad detached attention history to that capacity.
CONTEXT = 1000


class LunarPolicy(nn.Module):
    gaussian = False

    def __init__(self, family, width):
        super().__init__()
        task = TASKS[LUNAR]
        self.family = family
        self.enc = nn.Linear(task.inputs, width)
        self.core = Backbone(family, width, task.depth, task.heads)
        self.actor = nn.Linear(width, task.outputs)
        self.value = nn.Linear(width, 1)
        if self.actor.weight.device.type != "meta":
            for module, gain in ((self.actor, .01), (self.value, 1.)):
                nn.init.orthogonal_(module.weight, gain)
                nn.init.zeros_(module.bias)

    def initial(self, batch, device):
        width = self.enc.out_features
        states = []
        for block in self.core.blocks:
            if self.family == "GRU":
                states.append(torch.zeros(batch, width, device=device))
            elif self.family == "MambaSSM":
                states.extend((torch.zeros(batch, block.inner, 16, device=device),
                               torch.zeros(batch, 3, block.inner, device=device)))
            else:
                kv = torch.empty(batch, block.heads, 0, block.dim, device=device)
                segments = torch.empty(batch, 0, dtype=torch.long, device=device)
                position = torch.zeros(batch, dtype=torch.long, device=device)
                states.extend((kv, kv, segments, position, position))
        return tuple(states)

    def forward(self, obs, reset, state, trace=False):
        if self.family == "GRU":
            layers = tuple(hidden.unsqueeze(0) for hidden in state)
        else:
            stride = 2 if self.family == "MambaSSM" else 5
            layers = tuple(state[i:i + stride] for i in range(0, len(state), stride))
        z, next_state = self.core(self.enc(obs).tanh(), layers, reset, cache=True)
        if self.family == "GRU":
            flat = tuple(hidden.squeeze(0) for hidden in next_state)
        else:
            if self.family == "CausalTransformer" and not obs.is_cuda:
                # Positions since the most recent reset bound the unmasked history
                # on every row. Keep the full episode, dropping only masked keys.
                length = min(int(next_state[0][4].max()), CONTEXT)
                next_state = tuple((k[:, :, -length:].contiguous(), v[:, :, -length:].contiguous(),
                                    seg[:, -length:].contiguous(), start, pos)
                                   for k, v, seg, start, pos in next_state)
            flat = tuple(part for layer in next_state for part in layer)
        return self.actor(z), self.value(z).squeeze(-1), flat, None


class FixedShapeRollout(control.Rollout):
    def collect(self, rng):
        batch, initial, finished = super().collect(rng)
        padded = []
        for i in range(0, len(initial), 5):
            k, v, segments, start, pos = initial[i:i + 5]
            missing = CONTEXT - segments.shape[1]
            padded.extend((F.pad(k, (0, 0, missing, 0)),
                           F.pad(v, (0, 0, missing, 0)),
                           F.pad(segments, (missing, 0), value=-1), start, pos))
        return batch, tuple(padded), finished


def configuration(family):
    # The suite uses a head-aligned width grid. Retain all four RoPE heads.
    stride = 8 if family == "CausalTransformer" else 4
    with torch.device("meta"):
        options = [(width, sum(p.numel() for p in LunarPolicy(family, width).parameters()))
                   for width in range(16, 129, stride)]
    # Both the 64k design target and the selected v3 model must be within 10%.
    options = [(width, count) for width, count in options
               if all(abs(count / target - 1) <= .10 for target in (AXIOM_PARAMETERS, 64_000))]
    return min(options, key=lambda pair: abs(pair[1] - AXIOM_PARAMETERS))


def train(seed, families):
    require_n1x()
    for family in families:
        path = DIRECTORY / family / f"s{seed}"
        width, count = configuration(family)
        args = Namespace(task="lunar", family=family, seed=seed, updates=None, envs=64,
                         episodes=32, device="cuda", cache=path, graph=True, archived=False)
        with control.trial_lock(path):
            if (path / "summary.json").is_file() and (path / "checkpoint.pt").is_file():
                continue
            control.configure(seed, "cuda", 1)
            model = LunarPolicy(family, width)
            print(f"{family} s{seed}: {count} parameters, width {width}", flush=True)
            # Keep control.Policy's rollout, loss, optimizer and evaluation. The
            # transformer needs only an input-shape adapter at the learner boundary.
            rollout = FixedShapeRollout if family == "CausalTransformer" else control.Rollout
            start = time.monotonic()
            with patch.object(control, "policy_for", return_value=model), patch.object(control, "Rollout", rollout):
                control.train_and_score(args, f"{LUNAR} {family} s{seed}", path)
            print(f"{family} s{seed} completed in {time.monotonic() - start:.1f}s", flush=True)


def aggregate(values):
    return dict(mean=mean(values), sample_sd=stdev(values), seed_means=values)


def readme_section(summary, videos):
    names = ("AxiomNet v3", "GRU", "CausalTransformer (RoPE)", "MambaSSM (2x)")
    lines = [
        "## Fair 2-Layer LunarLander-v3 Baseline Verification", "",
        "All four policies used the same multi-pressure PPO recipe for 1,050,624 transitions per seed "
        "and 32 held-out episodes per regime and seed. The archived comparison below uses the original "
        "one-layer baselines. This table gives the matched two-layer comparison.", "",
        "| Policy | Parameters | Nominal | Sensor faults | Heavy wind | Composite |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for family, name in zip((AXIOM, *BASELINES), names, strict=True):
        model = summary["models"][family]
        values = [f"{model['regimes'][key]['mean']:.4f} ± {model['regimes'][key]['sample_sd']:.4f}"
                  for key in summary["regimes"]]
        lines.append(f"| {name} | {model['parameters']:,} | " + " | ".join(values) + " |")
    lines.extend(["", "Mean ± sample SD across training seeds 0, 1 and 2. "
                  "[Exact seed means and checkpoints](lunar_fair_baselines.json).", ""])
    if videos:
        lines.extend([
            "[Competition gallery](videos/competition_gallery.html) · [Hopper MP4](videos/hopper_competition.mp4) · "
            "[Walker2d MP4](videos/walker2d_competition.mp4) · [LunarLander MP4](videos/lunarlander_competition.mp4) · "
            "[Replay manifest](videos/video_manifest.json)", "",
        ])
    return lines


def summarize():
    regimes = control.REGIMES["lunar"]
    specs = {}
    for family in (AXIOM, *BASELINES):
        axiom = family == AXIOM
        width, count = (44, AXIOM_PARAMETERS) if axiom else configuration(family)
        paths = [(CACHE / "cells" / LUNAR / family / "full" / f"s{seed}-0.0003"
                  if axiom else DIRECTORY / family / f"s{seed}") for seed in SEEDS]
        rows = [read(path / "summary.json") for path in paths]
        for seed, row in zip(SEEDS, rows, strict=True):
            if row["parameters"] != count or row["transitions"] != 513 * 64 * control.HORIZON:
                raise ValueError(f"Different budget in {family} s{seed}")
            expected = dict(task="lunar", family=family, seed=seed, envs=64, updates=None, episodes=32, graph=True,
                            archived=False, device="cuda")
            config = row["provenance"]["config"]
            if any(config.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Different protocol in {family} s{seed}")
            for regime in regimes:
                values = row["regimes"][regime]
                if values["seeds"] != [90_000_000 + 10_000 * seed + i for i in range(32)]:
                    raise ValueError(f"Unexpected held-out episodes in {family} s{seed} {regime}")
                if len(values["returns"]) != 32:
                    raise ValueError(f"Missing held-out returns in {family} s{seed} {regime}")
        specs[family] = dict(
            width=width, parameters=count, layers=2,
            checkpoints=[dict(training_seed=seed, path=(path / "checkpoint.pt").relative_to(ROOT).as_posix(),
                              sha256=digest(path / "checkpoint.pt"))
                         for seed, path in zip(SEEDS, paths, strict=True)],
            regimes={regime: aggregate([row["regimes"][regime]["mean"] for row in rows])
                     for regime in regimes},
        )
    control.cache_write(SUMMARY, dict(
        task=LUNAR, seeds=SEEDS, reference=AXIOM, baseline_budget_target=64_000,
        maximum_parameter_deviation=.10, train_envs=64, horizon=control.HORIZON,
        updates=513, transitions_per_seed=513 * 64 * control.HORIZON,
        evaluation_episodes_per_seed_and_regime=32, regimes=regimes,
        evaluation_seed_rule="90000000 + 10000 * training_seed + episode_index",
        initial_learning_rate=.0003, ppo_epochs=4, minibatches_per_epoch=2, reward_scale=.01,
        policy_protocol="axiomnet_v1/control.py via axiomnet_v3/protocol_v3.py",
        source_sha256={name: digest(path) for name, path in {
            "control.py": Path(control.__file__), "protocol_v3.py": HERE / "protocol_v3.py",
            "fair_models.py": HERE.parent / "axiomnet_public_suite_v1" / "fair_models.py",
        }.items()},
        sample_sd="Between the three per-seed 32-episode means, ddof=1",
        scope="Offline PyTorch on N1X. RK3588 C++20 runtime and real-board validation pending.",
        models=specs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--families", nargs="+", choices=BASELINES, default=BASELINES)
    args = parser.parse_args()
    if args.seed is None:
        summarize()
    else:
        train(args.seed, args.families)


if __name__ == "__main__":
    main()
