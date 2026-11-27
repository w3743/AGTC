"""Serial RTX Stage-0 training. Native lifetime learning starts separately."""
import argparse
import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F

from edge_scale_v1_gate import RUN, run, source_hashes
from edge_scale_v1_model import C, NAMES, X, export, make

EPISODES, STEPS, BATCH = 3072, 640, 24


def dataset(seed):
    path = RUN / f"nominal_s{seed}.bin"
    stats = json.loads(run("dataset", path, seed, EPISODES))
    assert stats["impulse_draws"] == stats["frozen_ticks"] == 0
    assert .098 < stats["dropout_draws"] / stats["sensor_slots"] < .102
    data = np.fromfile(path, dtype="<f4").reshape(EPISODES, 128, 99)
    has_event = data[:, :, -1] >= 0
    assert np.all(has_event.sum(-1) == 1)
    positions = np.argwhere(has_event)[:, 1]
    return torch.from_numpy(data).cuda(), torch.from_numpy(positions).cuda(), stats


def fit(seed, kind, data, positions):
    torch.cuda.reset_peak_memory_stats()
    model = make(kind, seed).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0025, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.0004)
    generator = np.random.default_rng(335981 + seed)
    record = {"seed": seed, "model": kind, "name": NAMES[kind], "curve": [], "devgrow": []}
    batch_ids = torch.arange(BATCH, device="cuda")
    started = time.perf_counter()
    last = []
    for step in range(1, STEPS + 1):
        rows = torch.as_tensor(generator.integers(0, len(data), size=BATCH), device="cuda")
        batch = data[rows]
        raw = batch[..., :X]
        x = batch[..., X:2 * X] if kind == 0 else raw
        where = positions[rows]
        labels = batch[batch_ids, where, -1].long()
        if kind < 2 and step in (128, 256, 384):
            before = export_probe(model, kind, seed, step, "before")
            model.grow(8 + step // 16)
            after = export_probe(model, kind, seed, step, "after")
            # Verify same CPU fixture before/after each actual trained growth.
            jump = validate_growth(before, after)
            record["devgrow"].append({"step": step, "edges_per_column": model.count, "jump": jump})
        result = model(raw, x)
        query = result[batch_ids, where, :C]
        tracking = F.mse_loss(result[:, 12:, C:], batch[:, 12:, -3:-1])
        nll = F.cross_entropy(query, labels)
        loss = nll + 12. * tracking
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        optimizer.step()
        schedule.step()
        last.append(torch.stack((nll.detach(), tracking.detach(), (query.argmax(-1) == labels).float().mean())))
        if step % 64 == 0:
            ce, mse, recall = torch.stack(last).mean(0).tolist()
            if not np.isfinite(ce + mse):
                raise RuntimeError("nonfinite objective")
            entry = {"step": step, "nll": ce, "tracking_rmse": mse ** .5, "recall": recall}
            record["curve"].append(entry)
            print(f"seed={seed} model={kind} step={step} recall={recall:.3f} RMSE={mse ** .5:.4f}", flush=True)
            last.clear()
    export(RUN / f"stage0_s{seed}_m{kind}.bin", model, kind)
    if kind < 3:
        np.savez_compressed(
            RUN / f"topology_s{seed}_m{kind}.npz",
            edges=model.connect.cpu().numpy(), original=model.original.numpy(),
            edge_weights=model.edge.detach().cpu().numpy(),
            projection=model.proj.weight.detach().cpu().numpy().reshape(16, -1, X),
            tau=model.tau.detach().cpu().sigmoid().numpy(),
            initial_tau=model.prior.sigmoid().numpy(), write=model.write.detach().cpu().sigmoid().numpy(),
        )
    record["duration_s"] = time.perf_counter() - started
    record["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    (RUN / f"train_s{seed}_m{kind}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def export_probe(model, kind, seed, step, when):
    path = RUN / f"devgrow_s{seed}_m{kind}_{step}_{when}.bin"
    export(path, model, kind)
    return path


def validate_growth(before, after):
    from edge_scale_v1_gate import TRACE, fixture
    runner_input = RUN / "train_devgrow_input.bin"
    fixture(333, True)[:224].tofile(runner_input)
    output = RUN / "train_devgrow_output.bin"
    traces = []
    for path in (before, after):
        run("trace", path, runner_input, output, 1)
        traces.append(np.fromfile(output, dtype=TRACE))
    jump = float(np.max(np.abs(traces[0]["y"] - traces[1]["y"])))
    if jump != 0. or not np.array_equal(traces[0]["y"].view("u4"), traces[1]["y"].view("u4")):
        raise RuntimeError(f"trained developmental growth changed output by {jump}")
    return jump


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="skip fully exported seed/model pairs")
    args = parser.parse_args()
    provenance = json.loads((RUN / "gate.json").read_text(encoding="utf-8"))
    if not provenance["pass"] or len(provenance["cases"]) != 75 or source_hashes() != provenance["source_sha256"]:
        raise RuntimeError("source or compiler output changed after passing pretraining gate")
    if not torch.cuda.is_available() or "5070 Ti" not in torch.cuda.get_device_name(0):
        raise RuntimeError("RTX 5070 Ti required")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    settings = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                "steps": STEPS, "batch": BATCH, "episodes_per_seed": EPISODES,
                "fit_regimes": [0], "dropout": .10, "noise_sd": .038, "curriculum": False, "data": {}}
    for seed in range(3):
        data, positions, distribution = dataset(seed)
        settings["data"][seed] = distribution
        for kind in range(5):
            if args.resume and all((RUN / name).exists() for name in
                                   (f"stage0_s{seed}_m{kind}.bin", f"train_s{seed}_m{kind}.json")):
                continue
            fit(seed, kind, data, positions)
        del data, positions
    (RUN / "training.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
