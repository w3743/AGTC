"""Fixed two-column LunarLander policy and isolated matched PPO evaluation."""
import argparse
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean, stdev
import sys
import time
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ROOT = HERE.parents[3]
CACHE = ROOT / ".cache" / HERE.name
sys.path[:0] = [str(RUNS), *(str(RUNS / name) for name in
                           ("axiomnet_v3", "neurograph_v4", "axiomnet_v1"))]
from neurograph_v4.neurograph_model import DeltaColumn, NeuroGraphBackbone, NeuroGraphPolicy
from protocol_v3 import require_n1x
import control

ARMS = ("MotorCore-NormReadout", "MotorCore-ResidualReadout")
SEEDS = (0, 1, 2)
TARGET = 62_613
TRANSITIONS = 513 * 64 * control.HORIZON
PROBE = HERE / "motor_core_probe.json"


class MotorBackbone(NeuroGraphBackbone):
    def valid_edge(self, src, dst):
        return super().valid_edge(src, dst) and (
            src != dst or not isinstance(self.columns[src], DeltaColumn)
        )


class NeuroGraphMotorCore(NeuroGraphPolicy):
    def __init__(self, arm, width, inner):
        if arm not in ARMS:
            raise ValueError(f"Unknown readout {arm}")
        core = MotorBackbone(width, 4, inner, n_max=2, n_init=2, cross_stream=True)
        core.set_edge(1, 0, 1., 1.)
        core.set_edge(2, 1, 1., 1.)
        core.capture_safe = True
        super().__init__(8, 4, core)
        self.arm = arm

    def features(self, obs, reset, state):
        if obs.size(1) == 1:
            x = self.enc(obs[:, 0]).tanh()
            y, state = self.core.step(x, state, None if reset is None else reset[:, 0])
            x, y = x[:, None], y[:, None]
        else:
            x = self.enc(obs).tanh()
            y, state = self.core(x, state, reset)
        if self.arm == ARMS[1]:
            y = x + y
        return y, state

    def forward(self, obs, reset, state, trace=False):
        z, state = self.features(obs, reset, state)
        return self.actor(z), self.value(z).squeeze(-1), state, None

    def step(self, obs, state=None, reset=None):
        logits, value, state, _ = self(obs[:, None], None if reset is None else reset[:, None], state)
        return logits[:, 0], value[:, 0], state


@lru_cache
def geometry():
    with torch.device("meta"):
        options = [(w, i, count(NeuroGraphMotorCore(ARMS[0], w, i)))
                   for w in (48, 56) for i in range(8, 161, 8) if 2 * i >= 3 * w]
    result = min(options, key=lambda spec: abs(spec[2] - TARGET))
    if abs(result[2] / TARGET - 1) > .10:
        raise ValueError(f"Parameter budget mismatch {result}")
    return result


def count(model):
    return sum(p.numel() for p in model.parameters())


def make_core(arm):
    width, inner, _ = geometry()
    return NeuroGraphMotorCore(arm, width, inner)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def trial(arm, seed):
    return CACHE / "motor" / arm / f"s{seed}"


def load_core(arm, seed):
    model = make_core(arm).eval()
    saved = torch.load(trial(arm, seed) / "checkpoint.pt", map_location="cpu", weights_only=True)
    if saved["transitions"] != TRANSITIONS:
        raise ValueError("Checkpoint PPO budget differs from the matched protocol")
    model.load_state_dict(saved["weights"])
    return model


def settings(arm, seed):
    return argparse.Namespace(task="lunar", family=arm, seed=seed, updates=None, envs=64,
                              episodes=32, device="cuda", cache=trial(arm, seed),
                              graph=True, archived=False)


def train(arm, seed):
    args = settings(arm, seed)
    path = args.cache
    with control.trial_lock(path):
        if (path / "summary.json").is_file() and (path / "checkpoint.pt").is_file():
            return
        control.configure(seed, args.device, 1)
        model = make_core(arm)
        print(arm, seed, geometry(), flush=True)
        started = time.monotonic()
        with patch.object(control, "policy_for", return_value=model):
            control.train_and_score(args, f"{arm} s{seed}", path)
        print(arm, seed, f"{time.monotonic() - started:.1f}s", flush=True)


def probe():
    rows = {}
    for arm in ARMS:
        train(arm, 0)
        path = trial(arm, 0)
        row = read(path / "summary.json")
        rows[arm] = dict(row, checkpoint_sha256=sha(path / "checkpoint.pt"))
    winner = max(ARMS, key=lambda arm: rows[arm]["regimes"]["nominal"]["mean"])
    control.cache_write(PROBE, dict(training_seed=0, transitions_per_arm=TRANSITIONS,
                                  geometry=dict(zip(("width", "inner", "parameters"), geometry())),
                                  selection="Higher sample mean over the 32 shared nominal evaluation seeds",
                                  changed_factor="Add the tanh encoder feature directly to the trained v4 OUT readout",
                                  arms=rows, winner=winner))


def aggregate(values):
    values = list(values)
    return dict(mean=mean(values), sample_sd=stdev(values) if len(values) > 1 else None,
                seed_means=values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "full", "all"), nargs="?", default="all")
    args = parser.parse_args()
    require_n1x()
    if args.stage in ("probe", "all"):
        probe()
    if args.stage in ("full", "all"):
        winner = read(PROBE)["winner"]
        for seed in SEEDS:
            train(winner, seed)


if __name__ == "__main__":
    main()
