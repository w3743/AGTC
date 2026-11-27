"""Fit stage-local novelty summaries using only unlabelled observations."""

import torch
from torch.nn import functional as F

from selfgen_memory_v5_data import hash_episode, seed_for
from selfgen_memory_v5_models import AXES, previous


def candidates(x):
    # A broad energy detector selects observations with enough information to
    # estimate an address direction. Isolated one-channel spikes are downweighted.
    sq = x.square()
    energy = sq.sum(-1)
    clean_energy = energy - 1.35 * sq.amax(-1)
    selected = clean_energy > 1.15
    return x[selected], clean_energy[selected].clamp_max(3.)


def spherical_modes(x, weight, count, seed):
    z = F.normalize(x, dim=-1)
    best_quality, best = -float("inf"), None
    generator = torch.Generator(device=x.device).manual_seed(seed)
    for _ in range(4):
        first = int(torch.multinomial(weight, 1, generator=generator))
        centers = [z[first]]
        near = z @ centers[0]
        for _ in range(count - 1):
            prob = (1 - near).square() * weight
            ix = int(torch.multinomial(prob, 1, generator=generator))
            centers.append(z[ix])
            near = torch.maximum(near, z @ z[ix])
        centers = torch.stack(centers)
        for _ in range(30):
            sims = z @ centers.T
            # A soft update damps payload and outliers while retaining a
            # winning component for each underlying address.
            assignment = sims.div(.055).softmax(-1) * weight[:, None]
            centers = F.normalize(assignment.T @ z, dim=-1)
        quality = float(((z @ centers.T).amax(-1) * weight).sum())
        if quality > best_quality:
            best_quality, best = quality, centers
    return best


@torch.no_grad()
def calibrate(model, index, fit, cal, device):
    x = torch.from_numpy(fit.sensor).to(device)
    y = torch.from_numpy(cal.sensor).to(device)
    dispatch = model.dispatch
    record = dict(stage=index, fit_sha256=hash_episode(fit), calibration_sha256=hash_episode(cal),
                  fit_vehicles=fit.diagnostics["vehicles"])
    if model.mode == "cov":
        bank = model.banks[0]
        sq = x.square()
        _, gate, _ = bank.eval().evaluate_route(x, previous(x), sq.sum(-1), sq.amax(-1))
        flat = x.flatten(0, 1).double()
        w = gate.flatten().double()
        eigen, axes = torch.linalg.eigh(flat.T @ (flat * w[:, None]) / w.sum().clamp_min(1))
        axes = axes[:, :AXES].float()
        axes *= axes[axes.abs().argmax(0), torch.arange(AXES, device=device)].sign()
        dispatch.axes.copy_(axes)
        energy = y.square().sum(-1)
        ratios = (y @ axes).abs().sum(-1) / (AXES * energy).clamp_min(1e-8).sqrt()
        populated = ratios[energy >= 1.]
        cut = torch.quantile(populated, .995).clamp(.47, .54)
        dispatch.cut.copy_(cut)
        record.update(threshold=float(cut), selected=int(populated.numel()),
                      calibration_reject=float((populated > cut).float().mean()),
                      low_eigenvalues=eigen[:AXES].cpu().tolist())
        return record

    sample, weight = candidates(x)
    held, _ = candidates(y)
    start, count = (0, 7) if model.mode == "residual7" else ((0, 8) if index == 0 else (8, 4))
    centers = spherical_modes(sample, weight, count, seed_for("prototype", model.seed, index))
    similarity = F.normalize(held, dim=-1) @ centers.T
    near, assignment = similarity.max(-1)
    loss = (1 - near.clamp(0, 1).square()) * held.square().sum(-1)
    stats = []
    for k in range(count):
        mask = assignment == k
        local_cos, local_loss = (near[mask], loss[mask]) if mask.sum() >= 32 else (near, loss)
        cut = (torch.quantile(local_cos, .025) - .065).clamp(.39, .72)
        size_cut = torch.quantile(local_loss, .995) * 1.32
        dispatch.thresholds[start + k] = cut
        dispatch.residual_cut[start + k] = size_cut
        stats.append(dict(calibration_hits=int(mask.sum()), min_cosine=float(cut),
                          max_squared_residual=float(size_cut)))
    dispatch.centers[start:start + count].copy_(centers)
    dispatch.owners[start:start + count] = index
    dispatch.banks_fitted.fill_(index + 1)
    record.update(fitted=count, selected=int(sample.shape[0]), calibrations=stats)
    return record
