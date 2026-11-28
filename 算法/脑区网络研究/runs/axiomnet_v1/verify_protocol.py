"""Executable protocol checks for observations, perturbations and held-out regimes."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from common import cache_write, configure
from control import Arena, FAMILIES, Faults, Rollout, policy_for, select_archived_sources
from models import parameters
from sequence import Sequence, VOCAB, mqar
from vision import FAMILIES as VISION_FAMILIES, Vision, corrupt


def run():
    configure(9, "cpu", 1)
    checks = {}
    for length in (128, 256):
        rng = torch.Generator().manual_seed(42)
        x, values, query = mqar(length, 32, rng, "cpu")
        pairs = length // 8
        assert x.shape == (32, length) and query.shape == (32, pairs)
        assert (query >= 2 * pairs).all() and (query % 2 == 0).all()
        lookup = x.gather(1, query)
        assert torch.equal(lookup, x[:, :pairs*2:2])
        assert torch.equal(values, x[:, 1:pairs*2:2] - VOCAB//2)
        checks[f"mqar{length}"] = dict(pairs=pairs, vocab=VOCAB, labels_match_context=True)
    img = torch.ones(32, 3, 32, 32)
    cut = corrupt(img, "patch_cutout", torch.Generator().manual_seed(39))
    assert ((cut[:, 0] == 0).sum((1, 2)) == 256).all()
    checks["cutout"] = dict(occluded_patches=16, patches=64)
    lunar = Arena("lunar", "composite")
    try:
        lunar.reset(97)
        checks["composite"] = dict(gravity=float(lunar.env.unwrapped.world.gravity[1]),
                                   wind=lunar.env.unwrapped.wind_power)
        assert abs(checks["composite"]["gravity"] + 12.2) < 1e-5
        assert checks["composite"]["wind"] == 20
    finally:
        lunar.close()
    for task, action in (("bipedal", np.array([.82, -.63, .32, -.5], np.float32)), ("lunar", 1)):
        regime = "weak_leg" if task == "bipedal" else "composite"
        arena = Arena(task, regime)
        nominal = Arena(task, "heavy_wind" if task == "lunar" else "nominal")
        try:
            arena.reset(47)
            nominal.reset(47)
            a, _, _, _, _ = arena.step(action)
            b, _, _, _, _ = nominal.step(action)
            if task == "bipedal":
                affected = np.array([j.GetMaxMotorTorque() for j in arena.env.unwrapped.joints])
                reference = np.array([j.GetMaxMotorTorque() for j in nominal.env.unwrapped.joints])
                ratios = affected / reference
                np.testing.assert_allclose(ratios, [.7, .7, 1., 1.], rtol=1e-6)
                checks["torque_ratios"] = ratios.tolist()
                assert arena.env.observation_space.shape == (24,) and arena.actions == 4
            else:
                assert not np.array_equal(a[2], b[2])
            corruption = Faults(task, 55)
            assert corruption.amplitude == (4. if task == "bipedal" else 5.)
            assert corruption.freeze == (6 if task == "bipedal" else 8)
            assert corruption.dropout == (.20 if task == "bipedal" else .25)
            checks[task] = dict(observations=len(arena.encoding.continuous), actions=arena.actions,
                                perturbation_verified=True, amplitude=corruption.amplitude, freeze=corruption.freeze)
        finally:
            arena.close()
            nominal.close()
    for task in ("bipedal", "lunar", "repeat"):
        args = argparse.Namespace(task=task, seed=13, envs=3)
        policy = policy_for(task, "AxiomNet").eval()
        rollout, restored = Rollout(args, policy), Rollout(args, policy)
        rng = torch.Generator().manual_seed(6374)
        try:
            rollout.collect(rng)
            restored.restore(copy.deepcopy(rollout.snapshot()))
            paired = torch.Generator()
            paired.set_state(rng.get_state())
            raw, state, scores = rollout.collect(rng)
            repeated, resumed_state, resumed_scores = restored.collect(paired)
            assert scores == resumed_scores and all(torch.equal(a, b) for a, b in zip(raw, repeated))
            assert all(torch.equal(a, b) for a, b in zip(state, resumed_state))
        finally:
            rollout.close()
            restored.close()
        checks[task + "_resume"] = "bit-exact subsequent rollout"
    select_archived_sources()
    sets = {t: {family: parameters(policy_for(t, family)) for family in
                ((*FAMILIES, "OmniTopo") if t != "bipedal" else FAMILIES)}
            for t in ("bipedal", "lunar", "repeat")}
    sets.update({t: {family: parameters(Sequence(family, t)) for family in FAMILIES}
                 for t in ("mqar", "psmnist")})
    sets["cifar10"] = {family: parameters(Vision(family)) for family in VISION_FAMILIES}
    for key, counts in sets.items():
        for family, n in counts.items():
            assert abs(n / counts["AxiomNet"] - 1) <= .1, (key, family, counts)
    checks["parameter_counts"] = sets
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/axiomnet_v1/protocol_verification.json"))
    args = parser.parse_args()
    cache_write(args.output, run())
