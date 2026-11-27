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

from diff_routing_v2_model import BASE, C, NAMES, W, X, export, make, route_initialization
from diff_routing_v2_io import RAW, RUN, digest, git, native, save, source_hashes

EPISODES, STEPS, BATCH = 3072, 640, 24
MI, HOMEOSTASIS, SPARSITY = .003, .002, .015


def dataset(seed, *, raw=RAW, invoke=native):
    path = raw / f"nominal_s{seed}.bin"
    stats = invoke("dataset", path, seed, EPISODES)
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


def fit(seed, kind, data, positions, rows, initialization, resume, source_commit, *,
        raw_dir=RAW, names=NAMES, make_model=make, export_model=export):
    tag = f"s{seed}_m{kind}"
    weights = raw_dir / f"stage0_{tag}.bin"
    metadata = raw_dir / f"train_{tag}.json"
    curve_path = raw_dir / f"curve_{tag}.npy"
    topology = raw_dir / f"topology_{tag}.npz"
    state_path = raw_dir / f"model_{tag}.pt"
    if resume and all(p.exists() for p in (metadata, weights, curve_path, topology, state_path)):
        record = json.loads(metadata.read_text())
        if record["source_commit"] == source_commit and record["weight_sha256"] == digest(weights):
            return record

    torch.cuda.reset_peak_memory_stats()
    model = make_model(kind, seed, initialization).cuda()
    router = [p for name, p in model.named_parameters() if name.startswith("route") or name == "routing"]
    router_ids = {id(p) for p in router}
    backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in router_ids]
    router_lr = .0025 if not kind else min(.0025, initialization[2] * .00025)
    optimizer = torch.optim.AdamW([{"params": router, "lr": router_lr}, {"params": backbone, "lr": .0025}],
                                  weight_decay=.001)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: .16 + .84 * .5 * (1 + np.cos(np.pi*i/STEPS)))
    log = []
    jumps = []
    support = torch.zeros(16, device="cuda", dtype=torch.int64)
    visits = torch.zeros(15, device="cuda", dtype=torch.int64) if kind else None
    support_sizes = torch.arange(16, device="cuda")
    ema = None
    started = time.monotonic()
    batch_ids = torch.arange(BATCH, device="cuda")
    for i, ids in enumerate(rows, 1):
        batch = data[ids]
        raw = batch[..., :X]
        x = batch[..., X:2 * X]
        target = batch[:, 12:, -3:-1]
        where = positions[ids]
        labels = batch[batch_ids, where, -1].long()
        model.train()
        if kind:
            model.temperature.fill_(initialization[2] * (.85 + .15 * min(1., i / 128.)))
        if i in (128, 256, 384):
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
        average = p.mean((0, 1))
        if ema is None:
            ema = average.detach()
        combined = .5 * (average + ema)
        route_entropy = entropy(p)
        mutual_information = entropy(average) - route_entropy.mean()
        loss = task - MI * mutual_information + HOMEOSTASIS * combined.square().sum()
        if kind:
            # A smooth penalty for spreading beyond the two-column entropy budget.
            excess = F.softplus(10. * (route_entropy - .67)) / 10.
            loss = loss + SPARSITY * excess.square().mean()
            positive = p.detach() > 0.
            support += (positive.sum(-1, keepdim=True) == support_sizes).sum((0, 1))
            visits += positive.sum((0, 1))
        ema = .95 * ema + .05 * average.detach()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_router, grad_backbone = gradnorm(router), gradnorm(backbone)
        torch.nn.utils.clip_grad_norm_(router + backbone, 2.)
        optimizer.step()
        model.bound_recurrence()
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
    export_model(weights, model)
    torch.save({"state": model.state_dict(), "edges_per_column": model.count}, state_path)
    np.savez_compressed(topology, edges=model.connect.cpu().numpy(),
                        edge_weights=model.edge.detach().cpu().numpy(),
                        projection=model.proj.weight.detach().cpu().numpy().reshape(16, W, X))
    support_hist = support.tolist() if kind else [0, 0, STEPS * BATCH * 128] + [0] * 13
    # Log locally retained curves, plus compact 64-step means for tracked evidence.
    windows = np.array([piece.mean(0) for piece in np.array_split(curve, len(curve) // 64)])
    record = {"seed": seed, "model": kind, "name": names[kind], "temperature": float(model.temperature), "router_lr": router_lr,
              "training_native_fast_support": support_hist,
              "training_fast_visits": visits.tolist() if kind else None,
              "training_native_le2_fraction": sum(support_hist[:3]) / sum(support_hist),
              "weight_sha256": digest(weights), "curve_sha256": digest(curve_path),
              "source_commit": source_commit, "growth": jumps, "smoothness": smoothness(curve),
              "windows": windows.tolist(), "duration_seconds": time.monotonic() - started,
              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    save(metadata, record)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    commit = git("rev-parse", "HEAD")
    fingerprints = source_hashes()
    if git("branch", "--show-current") != "brain/exp-diff-routing":
        raise RuntimeError("run from the v2 experiment branch")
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
        "source_sha256": fingerprints, "command": [sys.executable, *sys.argv], "gpu": card,
        "torch": torch.__version__, "cuda": torch.version.cuda, "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "deterministic": True, "tf32": False, "steps": STEPS, "batch": BATCH, "seeds": [0, 1, 2],
        "episodes_per_seed": EPISODES, "fit_regimes": [0], "dropout": .10, "curriculum": False,
        "noise_sd": .038, "mi": MI, "homeostasis": HOMEOSTASIS, "sparsity_penalty": SPARSITY, "learning_rate": .0025,
        "entmax_temperature": "Ramp from .85 of the nominal-only calibration to full temperature over steps 1–128",
        "optimizer": "AdamW, weight decay .001, global gradient clip 2, cosine to .0004",
        "curve_keys": ["task_loss", "nll", "tracking_mse", "query_recall", "router_grad_norm",
                       "backbone_grad_norm", "full_objective"],
        "data": {}, "fits": [],
    }
    for seed in range(3):
        data, positions, rows, stats = dataset(seed)
        settings["data"][seed] = stats
        initialization = route_initialization(data[..., :X])
        for kind in range(len(NAMES)):
            settings["fits"].append(fit(seed, kind, data, positions, rows, initialization, args.resume, commit))
            save(RUN / "training_summary.json", settings)
        del data, positions, rows
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
