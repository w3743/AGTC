"""Matched positive-evidence follow-up at rho=.60 and a stronger C control."""

import argparse
import copy
import hashlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import torch

from selfgen_memory_v5_data import ALL, MID, NEW, OLD, SensorWorld, seed_for
from selfgen_memory_v5_models import Columns, protected_hashes
from selfgen_memory_v5_novelty import candidates, spherical_modes
from selfgen_memory_v5_study import (
    ARTIFACTS, CUDA, checkpoint, fit, freeze_append, known_dispatch_hash, load,
    make_eval, paired, save, score, serial_cuda, train, build,
)

REJECT = "v5_residual_reject_12"
COMPETE = "v5_residual_competing"
GATED = "v5_mamba_blind_gate_full_finetune"


class CompetingColumns(Columns):
    """Acquire current-stage modes from the first 16 new-stream minibatches."""

    def __init__(self, seed):
        super().__init__(seed, mode="residual", size=12)
        self.collect = False
        self.observations = []
        self.incoming = None

    @torch.no_grad()
    def consume(self, x):
        self.observations.append(x.detach())
        if len(self.observations) != 16:
            return
        # The first 32 minibatches have a fixed length of 64, so stacking
        # preserves the complete present-stage prefix and uses no labels.
        fit_frames, calibration = (torch.cat(group) for group in
                                   (self.observations[:8], self.observations[8:]))
        features, weights = candidates(fit_frames)
        check, _ = candidates(calibration)
        centers = spherical_modes(features, weights, 4, seed_for("incoming_modes", self.seed))
        sim = torch.nn.functional.normalize(check, dim=-1) @ centers.T
        nearest, label = sim.max(-1)
        err = (1 - nearest.clamp(0, 1).square()) * check.square().sum(-1)
        for k in range(4):
            mask = label == k
            near, loss = (nearest[mask], err[mask]) if mask.sum() >= 28 else (nearest, err)
            self.dispatch.thresholds[8 + k] = (torch.quantile(near, .025) - .065).clamp(.39, .72)
            self.dispatch.residual_cut[8 + k] = torch.quantile(loss, .995) * 1.32
        self.dispatch.centers[8:12].copy_(centers)
        self.dispatch.owners[8:12] = 1
        self.dispatch.banks_fitted.fill_(2)
        self.incoming = dict(batches=16, frames=int(fit_frames.shape[0] * fit_frames.shape[1]),
                             selected=len(features), calibration_selected=len(check),
                             thresholds=self.dispatch.thresholds[8:12].tolist())
        self.collect = False
        self.observations.clear()

    def forward(self, x, asks, **kwargs):
        if self.collect and self.training:
            self.consume(x)
        return super().forward(x, asks, **kwargs)


def run_b(out, seed, pilot):
    pre, adapt, size, cal_size = (320, 160, 72, 192) if pilot else (1280, 480, 256, 384)
    pre_world, world = SensorWorld(seed, 0.), SensorWorld(seed, .60)
    base = CompetingColumns(seed).to(CUDA)
    base.banks[0].query_live[len(OLD):] = False
    prefix = train(base, pre_world, seed, "B0", OLD, pre, 24, .003, REJECT)
    calibration = fit(base, pre_world, seed, "B0", 0, OLD, cal_size)
    known = known_dispatch_hash(base, 8)
    allocation = freeze_append(base, MID, False)
    results = []
    evalset = make_eval(world, seed, "B_eval", OLD + MID, size, every=True)
    for arm in (REJECT, COMPETE):
        model = copy.deepcopy(base)
        model.collect = arm == COMPETE
        before = protected_hashes(model)
        tr = train(model, world, seed, "B1", MID, adapt, 24, .004, arm)
        assert known == known_dispatch_hash(model, 8)
        assert before == protected_hashes(model)
        if arm == COMPETE:
            assert model.incoming is not None and not model.observations
        rows = score(model, evalset, arm)
        state = checkpoint(out, f"B_rho0.6_{arm}", model)
        results.append(dict(arm=arm, rho=.60, train=[prefix, tr], evaluations=rows, weights=state,
                            stage0_calibration=calibration, allocation=allocation,
                            incoming=model.incoming, protected_detector=known))
    paired(results)
    if not pilot:
        formal = load(ARTIFACTS / "formal" / f"seed{seed}" / "selfgen_memory_v5_B.json")
        paired([*results, next(r for r in formal if r["rho"] == .60)])
    return results


def gated_c(out, seed):
    world = SensorWorld(seed, .35)
    model = build("gated_mamba", seed).to(CUDA)
    train_history, before = [], []
    for i, (streams, steps) in enumerate(zip((OLD, MID, NEW), (1280, 480, 480), strict=True)):
        stage = train(model, world, seed, f"C{i}", streams, steps, 24, .003 if i == 0 else .004,
                      GATED)
        train_history.append(stage)
        sets = (OLD, OLD + MID, ALL)
        evaluations = make_eval(world, seed, f"C{i}_eval", sets[i], 256, every=True)
        rows = score(model, evaluations, f"C{i} {GATED}")
        if i < 2:
            before.append(rows)
    result = dict(arm=GATED, train=train_history, before=before, evaluations=rows,
                  weights=checkpoint(out, f"C_{GATED}", model))
    formal = load(ARTIFACTS / "formal" / f"seed{seed}" / "selfgen_memory_v5_C.json")
    paired([result, formal[0]])
    return result


def main(mode):
    pilot = mode == "pilot"
    root = ARTIFACTS / ("followup_pilot" if pilot else "followup")
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    metadata = root / "selfgen_memory_v5_environment.json"
    if metadata.exists() and load(metadata)["source_sha256"] != digest:
        raise RuntimeError("Existing follow-up results used a different source")
    save(metadata, dict(source_sha256=digest, mode=mode, matched_prefix_macs=7884))
    for seed in ((0,) if pilot else (0, 1, 2)):
        out = root / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        b = out / "selfgen_memory_v5_B.json"
        if not b.exists():
            save(b, run_b(out, seed, pilot))
        c = out / "selfgen_memory_v5_C.json"
        if not pilot and not c.exists():
            save(c, gated_c(out, seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "formal"))
    arguments = parser.parse_args()
    with serial_cuda():
        main(arguments.mode)
