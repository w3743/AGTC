"""Old-six pretraining, unlabeled novelty calibration and new-two-only updates."""

import hashlib
import time

import numpy as np
import torch

from selfgen_memory_v4_data import ALL, CONDITIONS, NEW, OLD, SensorWorld, training_batch
from selfgen_memory_v4_models import ARMS, MAMBA_GATED, Columns
from selfgen_memory_v4_study import (
    BATCH, DEVICE, SEEDS, STEPS, case, evaluate, guard_gpu, hash_episode, load,
    read_json, same_hash, save_json, train, update,
)

RATES = (.0012, .003, .006)
SAVES = (0, 16, 32, 64, 128, 256)
METHODS = (("protect_grow", ARMS[0]), ("columns_full_finetune", ARMS[0]),
           ("mamba_full_finetune", MAMBA_GATED), ("transformer_full_finetune", ARMS[3]))
SCOPES = ("old", "new", "old_in_mixed", "new_in_mixed")


@torch.no_grad()
def calibrate(model, world, seed, device=DEVICE):
    # A separate pre-switch, old-only stream supplies *observations*, no event metadata.
    fit = case(world, seed, "novelty_fit", 128, CONDITIONS[0], 512, OLD)
    x = torch.from_numpy(fit.sensor).to(device)
    _, gate, _, _ = model.scores_and_gate(x)
    flat = x.flatten(0, 1).double()
    w = gate.flatten().double()
    cov = flat.T @ (flat * w[:, None]) / w.sum()
    eigen, axes = torch.linalg.eigh(cov)
    # Four raw-route projections already exist for the four reserve columns.
    axes = axes[:, :4].float()
    indices = axes.abs().argmax(0)
    axes *= axes[indices, torch.arange(4, device=device)].sign()
    cal = case(world, seed, "novelty_cut", 128, CONDITIONS[2], 512, OLD)
    y = torch.from_numpy(cal.sensor).to(device)
    _, gate, _, _ = model.scores_and_gate(y)
    maximum = (y @ axes).abs().amax(-1)
    # Accept at most about 0.5% of the old pre-switch effectively open frames.
    threshold = torch.quantile(maximum[gate >= .10], .995).clamp_min(.32)
    return axes, threshold, dict(
        fit_sha256=hash_episode(fit), calibration_sha256=hash_episode(cal),
        low_eigenvalues=eigen[:12].cpu().tolist(), threshold=threshold.item(),
        observations=int(w.numel()), calibration_open=int((gate >= .10).sum()),
        calibrated_false_positive=float((maximum[gate >= .10] > threshold).float().mean()))


@torch.no_grad()
def configure_protected(model, axes, threshold):
    reserve = model.reserve
    model.route_x[:, reserve] = axes
    model.novelty_threshold.copy_(threshold)
    model.eligible.fill_(True)
    model.protected = True
    masks = {name: torch.zeros_like(param, dtype=torch.bool)
             for name, param in model.named_parameters()}
    for key in ("project", "offset", "internal", "cross"):
        masks[key][reserve] = True
    masks["route_e"][:, reserve] = True
    masks["route_bias"][reserve] = True
    masks["decoder"][6:, reserve] = True
    return masks


def protected_tensors(model, masks):
    frozen = {name: p.detach().view(torch.int32)[~masks[name]].clone()
              for name, p in model.named_parameters()}
    for name in ("mask_internal", "mask_cross"):
        frozen[name] = getattr(model, name)[~model.reserve].clone()
    for name, buf in model.named_buffers():
        if name not in ("mask_internal", "mask_cross"):
            bits = buf.detach().view(torch.int32) if buf.dtype == torch.float32 else buf.detach()
            frozen[name] = bits.clone()
    return frozen


def verify_frozen(model, masks, expected):
    actual = protected_tensors(model, masks)
    for name, before in expected.items():
        if not torch.equal(before, actual[name]):
            raise RuntimeError(f"Protected tensor changed: {name}")
    return int(sum(x.numel() for x in actual.values()))


def make_cases(world, seed, domain="adapt", size=192):
    return {
        "old": case(world, seed, domain + "_old", 512, CONDITIONS[2], size, OLD),
        "new": case(world, seed, domain + "_new", 512, CONDITIONS[2], size, NEW),
        "old_in_mixed": case(world, seed, domain + "_mixed", 512, CONDITIONS[2], size, ALL, OLD),
        "new_in_mixed": case(world, seed, domain + "_mixed", 512, CONDITIONS[2], size, ALL, NEW),
    }


def evaluate_cases(model, cases):
    return {scope: evaluate(model, item, diagnostics=isinstance(model, Columns))
            for scope, item in cases.items()}


def run_branch(path, pretrain, method, arm, seed, rate, cases, novelty=None, factory=None):
    target = path / f"{method}_seed{seed}_lr{rate:.4f}.json"
    if target.is_file():
        return read_json(target)
    guard_gpu()
    digest = hashlib.sha256()
    start = time.perf_counter()
    frozen, masks = None, None
    if factory is not None:
        model, masks = factory()
        frozen = protected_tensors(model, masks)
    else:
        model = load(pretrain, arm, seed, old_only=True)
    if factory is None and method == "protect_grow":
        masks = configure_protected(model, novelty[0], novelty[1])
        frozen = protected_tensors(model, masks)
    elif factory is None and isinstance(model, Columns):
        model.eligible.fill_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0., fused=True)
    growth = {SAVES[-1] // 2 * stage // 8: stage for stage in range(1, 9)}
    points, log = [], []
    world = SensorWorld(seed)
    for step in range(SAVES[-1] + 1):
        if step:
            model.train()
            data = training_batch(world, seed, step, "adapt", NEW, BATCH)
            if not np.isin(data.packets, NEW).all() or not np.isin(data.query, NEW).all():
                raise RuntimeError("Old-stream replay detected")
            data.update_hash(digest)
            probe = isinstance(model, Columns) and step in growth
            ce, _ = update(model, opt, data.tensors(DEVICE), probe=probe, protect=masks)
            if probe:
                added = model.grow(growth[step], opt, model.reserve)
                log.append(dict(step=step, edges=added, macs=model.macs().cpu().tolist()))
        if step in SAVES:
            verification = verify_frozen(model, masks, frozen) if frozen is not None else None
            points.append(dict(step=step, evaluations=evaluate_cases(model, cases),
                               frozen_scalars_bitwise=verification,
                               last_train_ce=float(ce) if step else None))
            print(f"adapt {method} seed={seed} lr={rate:.4f} {step}/{SAVES[-1]} "
                  f"old={points[-1]['evaluations']['old']['accuracy']:.3f} "
                  f"new={points[-1]['evaluations']['new']['accuracy']:.3f}", flush=True)
            guard_gpu()
    result = dict(seed=seed, method=method, arm=arm, rate=rate, points=points, growth=log,
                  adaptation_sha256=digest.hexdigest(), seconds=time.perf_counter() - start,
                  evaluation_sha256={scope: hash_episode(item) for scope, item in cases.items()})
    checkpoint = target.with_suffix(".pt")
    tmp = checkpoint.with_suffix(".tmp")
    torch.save(model.state_dict(), tmp)
    tmp.replace(checkpoint)
    result["weights_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    save_json(target, result)
    return result


def run_continual(path):
    pretrain = path / "selfgen_memory_v4_pretrain"
    for seed in SEEDS:
        arms = (ARMS[0], MAMBA_GATED, ARMS[3])
        records = [train(pretrain, arm, seed, "pretrain", STEPS, old_only=True) for arm in arms]
        same_hash(records, "train_sha256")
        world = SensorWorld(seed)
        cases = make_cases(world, seed)
        if not np.array_equal(cases["old_in_mixed"].sensor, cases["new_in_mixed"].sensor):
            raise RuntimeError("Mixed evaluations did not observe identical sensory traces")
        base = {}
        for arm in arms:
            model = load(pretrain, arm, seed, old_only=True)
            base[arm] = evaluate_cases(model, cases)
            if arm == ARMS[0]:
                novel = calibrate(model, world, seed)
        save_json(path / f"selfgen_memory_v4_baseline_seed{seed}.json",
                  dict(baselines=base, novelty=novel[2],
                       hashes={scope: hash_episode(item) for scope, item in cases.items()},
                       old_pretrain_sha256=records[0]["train_sha256"]))
        branches = [run_branch(path, pretrain, method, arm, seed, rate, cases, novel)
                    for method, arm in METHODS for rate in RATES]
        same_hash(branches, "adaptation_sha256")
        same_hash([{"eval": tuple(b["evaluation_sha256"].items())} for b in branches], "eval")
