"""Separate direct surprise modulation from the learned state and input paths."""
import argparse
import hashlib
from pathlib import Path

import torch

from common import cache_write, configure
from control import REGIMES, evaluate, policy_for


def run(args):
    configure(9381, "cpu", 1)
    path = args.cache / f"control-{args.task}-AxiomNet-s{args.seed}"
    archived = path / "checkpoint.pt"
    if not archived.is_file():
        raise FileNotFoundError(archived)
    saved = torch.load(archived, map_location="cpu", weights_only=True)
    if saved["transitions"] < 1_000_000:
        raise ValueError("Gate audit requires a formal checkpoint")
    model = policy_for(args.task, "AxiomNet").eval()
    model.load_state_dict(saved["weights"])
    sensor, _, _ = evaluate(args, model, "sensor_faults")
    carry_cleared = {}
    for regime in REGIMES[args.task]:
        row, _, _ = evaluate(args, model, regime, persistent=False)
        carry_cleared[regime] = row
    cache_write(path / "gate_audit.json", dict(checkpoint_sha256=hashlib.sha256(archived.read_bytes()).hexdigest(),
                                              surprise=sensor["surprise_audit"],
                                              without_persistent_matrix=carry_cleared))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".cache/axiomnet_v1"))
    parser.add_argument("--task", choices=("bipedal", "lunar"), required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--episodes", type=int, default=32)
    run(parser.parse_args())
