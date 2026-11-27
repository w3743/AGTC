"""Independent calibration and held-out paired single-column interventions."""

import numpy as np
import torch

from selfgen_memory_v4_data import CONDITIONS, SensorWorld, seed_for
from selfgen_memory_v4_models import ARMS, M
from selfgen_memory_v4_study import (
    SEEDS, case, evaluate, guard_gpu, hash_episode, load, save_json,
)

TARGETS = (0, 2)


def hit_array(report, shape):
    return np.unpackbits(np.frombuffer(bytes.fromhex(report["correct_packed"]), dtype=np.uint8),
                         count=int(np.prod(shape))).reshape(shape).astype(np.int8)


def paired_drop(base, treated, query):
    diff = base - treated
    return np.stack([(diff * (query == s)).sum(1) / (query == s).sum(1) for s in TARGETS], 1)


@torch.no_grad()
def lesioned(model, data, column):
    model.lesion[column] = True
    try:
        return hit_array(evaluate(model, data), data.query.shape)
    finally:
        model.lesion[column] = False


def double_dissociation(model, world, seed):
    calibration = case(world, seed, "lesion_cal", 512, CONDITIONS[2], 192, asks_from=TARGETS)
    held = case(world, seed, "lesion_holdout", 512, CONDITIONS[2], 384, asks_from=TARGETS)
    before = hit_array(evaluate(model, calibration), calibration.query.shape)
    calibrations = [paired_drop(before, lesioned(model, calibration, col), calibration.query).mean(0)
                    for col in range(M)]
    contrast = np.diff(np.asarray(calibrations), axis=-1).ravel()
    best = max(((a, b) for a in range(M) for b in range(M) if a != b),
               key=lambda pair: contrast[pair[1]] - contrast[pair[0]])
    before = hit_array(evaluate(model, held), held.query.shape)
    a, b = (paired_drop(before, lesioned(model, held, col), held.query) for col in best)
    tests = np.stack((a[:, 0] - b[:, 0], b[:, 1] - a[:, 1],
                      a[:, 0] - a[:, 1], b[:, 1] - b[:, 0]), 1)
    r = np.random.default_rng(seed_for("lesion_bootstrap", seed))
    samples = r.integers(0, len(tests), size=(4000, len(tests)))
    means = tests[samples].mean(1)
    intervals = np.quantile(means, [.025, .975], axis=0)
    drops = np.stack((a.mean(0), b.mean(0)))
    return dict(targets=TARGETS, columns=best, calibration_sha256=hash_episode(calibration),
                holdout_sha256=hash_episode(held), drops=drops.tolist(),
                passed=bool((intervals[0] > 0).all() and (drops.diagonal() > 0).all()),
                test_names=["S0_between_columns", "S2_between_columns",
                            "column_A_S0_preference", "column_B_S2_preference"],
                intervals=intervals.T.tolist(), contrasts=tests.mean(0).tolist(),
                calibration= np.asarray(calibrations).tolist())


def run_lesions(formal, path):
    for seed in SEEDS:
        world = SensorWorld(seed)
        for arm in ARMS[:2]:
            guard_gpu()
            out = path / f"{arm}_seed{seed}.json"
            if out.exists():
                continue
            result = double_dissociation(load(formal, arm, seed), world, seed)
            save_json(out, result)
            print(f"lesion {arm} seed={seed} passed={result['passed']} drops={result['drops']}", flush=True)
