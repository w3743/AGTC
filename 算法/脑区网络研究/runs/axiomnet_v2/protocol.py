"""Reuse published task heads and experiment recipes with v2 backbones."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from models_v2 import CANDIDATES, DUAL, Backbone, SuiteBackbone, TRACE_NAMES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = ROOT / ".cache" / "axiomnet_v2"
PUBLIC = HERE.parent / "axiomnet_public_suite_v1"
V1 = HERE.parent / "axiomnet_v1"
sys.path.insert(1, str(PUBLIC))

import task_models as public_models
from data import DATA
from train import require_n1x


def make_model(task, family, width):
    if family not in CANDIDATES:
        return public_models.make_model(task, family, width)
    model = public_models.make_model(task, "AxiomNet", width)
    model.backbone = SuiteBackbone(width, task.heads, task.depth, family == DUAL)
    return model


def run_public(name, family, seed, lr, stage, directory):
    import rl
    import train

    def candidate(task, _family, width):
        model = make_model(task, family, width)
        if name in public_models.MUJOCO:
            from stream_v2 import capture_policy_steps
            capture_policy_steps(model)
        return model

    inputs = {
        "ETTm1-H96": ("ETTm1.csv",),
        "WikiText-2": ("wikitext-2-raw-v1.zip",),
        "SpeechCommands-v2": tuple(f"speech_v2_logmel/{name}" for name in (
            "labels.txt", "train.npy", "valid.npy", "test.npy", "test-noise.npy",
            "train-labels.npy", "valid-labels.npy", "test-labels.npy")),
    }
    for basename in inputs.get(name, ()):
        if not (DATA / basename).is_file():
            raise FileNotFoundError(f"Verified local data is missing: {DATA / basename}")
    module = rl if name in public_models.MUJOCO else train
    run = rl.run_control if module is rl else train.run_supervised
    # Preserve AxiomNet's flat rollout-state indexing and the exact recipe.
    with patch.object(module, "make_model", candidate):
        result = run(name, "AxiomNet", seed, lr, stage, directory)
    return dict(result, family=family)


def lunar_policy(family):
    import control

    policy = control.policy_for("lunar", "AxiomNet")
    if family in CANDIDATES:
        policy.core = Backbone(56, 4, 2, family == DUAL, inner=108)
    return policy


def gate_audit(audit, model):
    observed, counterfactual, events = (np.concatenate(value) for value in zip(*audit))
    result = {"trace_fields": TRACE_NAMES, "heads_per_step": observed.shape[1] * observed.shape[2]}
    for name, mask in (("spike_steps", events[:, 1]), ("strict_clean_steps", ~events.any(axis=1))):
        x, cf = observed[mask], counterfactual[mask]
        views = x.reshape(-1, len(TRACE_NAMES))
        if not len(views):
            result[name] = {"steps": 0, "layer_head_observations": 0}
            continue
        beta = views[:, 2]
        result[name] = {
            "steps": int(mask.sum()),
            "layer_head_observations": len(views),
            "beta_eff_lt_005": int((beta < .05).sum()),
            "beta_eff_lt_005_pct": 100 * float((beta < .05).mean()),
            "all_layer_head_beta_eff_lt_005_pct": 100 * float((x[..., 2] < .05).all(axis=(1, 2)).mean()),
            "beta_eff_gt_1_pct": 100 * float((beta > 1).mean()),
            "update_gain_gt_1_pct": 100 * float(((beta * views[:, 3]) > 1).mean()),
            "means": dict(zip(TRACE_NAMES, views.mean(0, dtype=np.float64).tolist())),
            "paired_delta": dict(zip(TRACE_NAMES, (x - cf).mean((0, 1, 2), dtype=np.float64).tolist())),
            "beta_eff_quantiles_05_50_95": np.quantile(beta, [.05, .5, .95]).tolist(),
            "damping_quantiles_05_50_95": np.quantile(views[:, 3], [.05, .5, .95]).tolist(),
            "beta_eff_by_layer_head": x[..., 2].mean(0, dtype=np.float64).tolist(),
            "paired_beta_eff_by_layer_head": (x[..., 2] - cf[..., 2]).mean(0, dtype=np.float64).tolist(),
            "brake_effect_mean": float((views[:, 2] - views[:, 4]).mean(dtype=np.float64)),
        }
    result["learned_tau_gamma_lambda_raw"] = [b.surprise.detach().cpu().tolist() for b in model.core.blocks]
    return result


def run_lunar(family, seed, directory):
    import argparse
    import time
    import control

    require_n1x()
    started = time.monotonic()
    # The tracked v1 entry point trains on CPU rollouts and CUDA PPO. Graph capture
    # affects scheduling only. The guard path is disabled by archived=False.
    args = argparse.Namespace(task="lunar", family=family, seed=seed, updates=None, envs=64,
                              episodes=32, device="cuda", cache=directory, graph=True, archived=False)
    control.configure(seed, "cuda", 1)
    policy = lunar_policy(family)
    with patch.object(control, "policy_for", lambda _task, _family: policy), \
         patch.object(control, "summarize_gates", gate_audit):
        control.train_and_score(args, f"LunarLander-v3 {family} s{seed}", directory)
    import json
    result = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    return dict(result, task="LunarLander-v3", family=family, seed=seed, lr=0.0003,
                stage="full", elapsed_seconds=time.monotonic() - started,
                test={name: dict(data, **{"return": data["mean"]}) for name, data in result["regimes"].items()})
