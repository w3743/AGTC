"""Paired deterministic N1X Stage-0 training and seed-zero smoke gate."""
import argparse
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import json
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from diff_routing_v1_model import BASE, C, NAMES, W, X, export, make
from diff_routing_v1_tests import (
    COL_MAC, FIXED_ENT, MACS, RAW, ROOT, RUN, digest, git, native, save, source_hashes,
)

EPISODES, STEPS, BATCH = 3072, 640, 24
MI, HOMEOSTASIS = .003, .002


def dataset(seed):
    path = RAW / f"nominal_s{seed}.bin"
    stats = native("dataset", path, seed, EPISODES)
    assert stats["impulse_draws"] == stats["frozen_ticks"] == 0
    assert .098 < stats["dropout_draws"] / stats["sensor_slots"] < .102
    data = np.fromfile(path, dtype="<f4").reshape(EPISODES, 128, 99)
    event = data[:, :, -1] >= 0
    assert np.all(event.sum(-1) == 1)
    stats["sha256"] = digest(path)
    numpy_rng = np.random.default_rng(335981 + seed)
    rows = numpy_rng.integers(0, len(data), size=(STEPS, BATCH))
    stats["paired_batch_indices_sha256"] = hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()
    return torch.from_numpy(data).cuda(), torch.from_numpy(np.argwhere(event)[:, 1]).cuda(), \
        torch.from_numpy(rows).cuda(), stats


def entropy(p):
    return -(p * p.clamp_min(1.e-8).log()).sum(-1)


def gradnorm(parameters):
    grads = [p.grad for p in parameters if p.grad is not None]
    return torch.nn.utils.get_total_norm(grads) if grads else torch.zeros((), device="cuda")


def smoothness(curve):
    recall, rmse = curve[:, 3], curve[:, 2] ** .5
    window = 64
    mean = lambda a: np.convolve(a, np.ones(window) / window, mode="valid")
    def first(value):
        ix = np.flatnonzero(value)
        return int(ix[0] + window) if len(ix) else None

    return {
        "loss_adjacent_step_rms": float(np.sqrt(np.mean(np.diff(curve[:, 0]) ** 2))),
        "loss_last_half_adjacent_step_rms": float(np.sqrt(np.mean(np.diff(curve[len(curve)//2:, 0]) ** 2))),
        "router_gradient_variance": float(curve[:, 4].var(ddof=1)),
        "backbone_gradient_variance": float(curve[:, 5].var(ddof=1)),
        "router_gradient_mean": float(curve[:, 4].mean()),
        "backbone_gradient_mean": float(curve[:, 5].mean()),
        "converge_recall_step": first(mean(recall) >= .95),
        "converge_rmse_step": first(mean(rmse) <= .04),
        "converge_joint_step": first((mean(recall) >= .95) & (mean(rmse) <= .04)),
        "rolling_window": window,
        "last64_recall": float(recall[-64:].mean()),
        "last64_rmse": float(rmse[-64:].mean()),
    }


def fit(seed, kind, data, positions, rows, regularized, resume, source_commit):
    tag = f"s{seed}_m{kind}" + ("" if regularized else "_no_mi")
    weights = RAW / f"stage0_{tag}.bin"
    metadata = RAW / f"train_{tag}.json"
    curve_path = RAW / f"curve_{tag}.npy"
    topology = RAW / f"topology_{tag}.npz"
    if resume and metadata.exists() and weights.exists() and curve_path.exists() and (kind == 4 or topology.exists()):
        record = json.loads(metadata.read_text())
        if record["source_commit"] == source_commit and record["weight_sha256"] == digest(weights):
            return record

    torch.cuda.reset_peak_memory_stats()
    model = make(kind, seed).cuda()
    router = [p for name, p in model.named_parameters() if name.startswith("route") or name == "routing"]
    router_ids = {id(p) for p in router}
    backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in router_ids]
    optimizer = torch.optim.AdamW(router + backbone, lr=.0025, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.0004)
    log = []
    jumps = []
    ema = None
    started = time.monotonic()
    batch_ids = torch.arange(BATCH, device="cuda")
    for i, ids in enumerate(rows, 1):
        batch = data[ids]
        raw = batch[..., :X]
        x = batch[..., X:2 * X] if kind < 4 else raw
        target = batch[:, 12:, -3:-1]
        where = positions[ids]
        labels = batch[batch_ids, where, -1].long()
        model.train()
        if kind < 4 and i in (128, 256, 384):
            with torch.no_grad():
                model.eval()
                probe = model(raw[:1], x[:1])
                model.grow(8 + i // 16)
                after = model(raw[:1], x[:1])
                assert torch.equal(probe.view(torch.int32), after.view(torch.int32))
                jumps.append({"step": i, "edges_per_column": model.count, "bit_equal": True, "jump": 0.})
                model.train()
        result, p = model(raw, x, with_route=True)
        query = result[batch_ids, where, :C]
        tracking = F.mse_loss(result[:, 12:, C:], target)
        ce = F.cross_entropy(query, labels)
        task = ce + 12. * tracking
        loss = task
        if p is not None and regularized:
            average = p.mean((0, 1))
            if ema is None:
                ema = average.detach()
            combined = .5 * (average + ema)
            mutual_information = entropy(average) - entropy(p).mean()
            loss = task - MI * mutual_information + HOMEOSTASIS * combined.square().sum()
            ema = .95 * ema + .05 * average.detach()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_router, grad_backbone = gradnorm(router), gradnorm(backbone)
        torch.nn.utils.clip_grad_norm_(router + backbone, 2.)
        optimizer.step()
        schedule.step()
        recall = (query.argmax(-1) == labels).float().mean()
        log.append(torch.stack((task.detach(), ce.detach(), tracking.detach(), recall, grad_router, grad_backbone,
                                loss.detach())))
        if i % 64 == 0:
            arr = torch.stack(log[-64:]).cpu().numpy()
            if not np.isfinite(arr).all():
                raise RuntimeError(f"nonfinite objective/gradient at {tag} step {i}")
            print(f"{tag} step={i} recall={arr[:, 3].mean():.3f} RMSE={np.sqrt(arr[:, 2].mean()):.5f}",
                  flush=True)
    curve = torch.stack(log).cpu().numpy()
    np.save(curve_path, curve)
    model.eval()
    export(weights, model)
    if kind < 4:
        np.savez_compressed(topology, edges=model.connect.cpu().numpy(),
                            edge_weights=model.edge.detach().cpu().numpy(),
                            projection=model.proj.weight.detach().cpu().numpy().reshape(16, W, X))
    # Log locally retained curves, plus compact 64-step means for tracked evidence.
    windows = np.array([piece.mean(0) for piece in np.array_split(curve, STEPS // 64)])
    record = {"seed": seed, "model": kind, "name": NAMES[kind], "regularized": regularized,
              "weight_sha256": digest(weights), "curve_sha256": digest(curve_path),
              "source_commit": source_commit, "growth": jumps, "smoothness": smoothness(curve),
              "windows": windows.tolist(), "duration_seconds": time.monotonic() - started,
              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    save(metadata, record)
    return record


def smoke():
    rows = []
    for kind in range(5):
        weights = RAW / f"stage0_s0_m{kind}.bin"
        rows.extend(native("ood", weights, 0, fault, 0, 0, 1) for fault in range(4))
    by_model = [[row for row in rows if row["model"] == kind] for kind in range(5)]
    checks = {}
    mean_macs = list(MACS)
    for kind in (1, 3):
        cell = by_model[kind]
        active_mean = cell[0]["activity"]["mean"]
        mean_macs[kind] = FIXED_ENT + active_mean * (COL_MAC + (3 * X if kind == 3 else 0))
        checks[NAMES[kind]] = {
            "p99_and_max_at_most_3": all(row["activity"]["p99"] <= 3 and row["activity"]["max"] <= 3 for row in cell),
            "nominal_recall_ge_90pct_rmse_le_0_065": cell[0]["full"]["recall"] >= .90 and cell[0]["full"]["rmse"] <= .065,
            "ood_macro_recall_ge_65pct_rmse_le_0_085": bool(
                np.mean([row["full"]["recall"] for row in cell[1:]]) >= .65 and
                np.mean([row["full"]["rmse"] for row in cell[1:]]) <= .085),
        }
    spread = (max(mean_macs) - min(mean_macs)) / min(mean_macs)
    record = {"checks": checks, "nominal_mean_macs": mean_macs, "nominal_mean_spread": spread,
              "pass_gate": all(all(g.values()) for g in checks.values()) and spread <= .05,
              "thresholds_fixed_before_seed0": True, "results": rows}
    save(RUN / "seed0_smoke_gate.json", record)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    gate = json.loads((RUN / "pretraining_gate.json").read_text())
    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain=v1", "--untracked-files=no")
    if status or not gate["pass_gate"] or gate["source_sha256"] != source_hashes() or gate["source_commit"] != commit:
        raise RuntimeError("training requires the clean, committed, natively gated source and executable")
    if not torch.cuda.is_available() or "N1X" not in torch.cuda.get_device_name():
        raise RuntimeError("N1X CUDA required")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    card = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                    "--format=csv,noheader"], text=True).strip()
    settings = {
        "baseline_sha": BASE, "source_commit": commit, "source_branch": git("branch", "--show-current"),
        "tracked_status": status, "command": [sys.executable, *sys.argv], "gpu": card,
        "torch": torch.__version__, "cuda": torch.version.cuda, "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "deterministic": True, "tf32": False, "steps": STEPS, "batch": BATCH, "seeds": [0, 1, 2],
        "episodes_per_seed": EPISODES, "fit_regimes": [0], "dropout": .10, "curriculum": False,
        "noise_sd": .038, "mi": MI, "homeostasis": HOMEOSTASIS, "learning_rate": .0025,
        "optimizer": "AdamW, weight decay .001, global gradient clip 2, cosine to .0004",
        "curve_keys": ["task_loss", "nll", "tracking_mse", "query_recall", "router_grad_norm",
                       "backbone_grad_norm", "full_objective"],
        "data": {}, "fits": [],
    }
    for seed in range(3):
        data, positions, rows, stats = dataset(seed)
        settings["data"][seed] = stats
        for kind in range(5):
            settings["fits"].append(fit(seed, kind, data, positions, rows, True, args.resume, commit))
        if seed == 0:
            gate = smoke()
            print("SEED 0 SMOKE", json.dumps({k: v for k, v in gate.items() if k != "results"}), flush=True)
            if not gate["pass_gate"]:
                raise RuntimeError("seed 0 did not clear the preregistered smoke gate")
            for kind in (0, 1):
                settings["fits"].append(fit(seed, kind, data, positions, rows, False, args.resume, commit))
        save(RUN / "training_summary.json", settings)
        del data, positions, rows
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
