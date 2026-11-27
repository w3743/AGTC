"""Matched follow-up using compact novelty features and an independent reserve write gate."""

import torch
from torch import nn

from selfgen_memory_v4_continual import METHODS, RATES, evaluate_cases, make_cases, run_branch
from selfgen_memory_v4_data import CONDITIONS, OLD, SensorWorld, seed_for
from selfgen_memory_v4_models import ARMS, Columns, build, previous
from selfgen_memory_v4_study import ARTIFACTS, DEVICE, SEEDS, case, guard_gpu, hash_episode, load, save_json

AXES = 7
NAME = "protect_grow_novel_write"


class NovelColumns(Columns):
    def __init__(self, seed):
        super().__init__(seed, old_only=True)
        rng = torch.Generator().manual_seed(seed_for("novel_routes", seed))
        self.novel_route = nn.Parameter(torch.randn(AXES, 4, generator=rng) * .15)
        self.novel_error_route = nn.Parameter(torch.zeros(4))
        self.novel_write_x = nn.Parameter(torch.zeros(32))
        self.novel_write_e = nn.Parameter(torch.zeros(32))
        self.novel_write_energy = nn.Parameter(torch.tensor([1.12, .08]))
        self.novel_write_bias = nn.Parameter(torch.tensor(-1.60))
        self.register_buffer("novel_axes", torch.zeros(32, AXES))
        self.register_buffer("novel_cut", torch.tensor(.53))

    @staticmethod
    def detector(coords, energy):
        return coords.abs().sum(-1) / (AXES * energy).clamp_min(1e-8).sqrt()

    def scores_and_gate(self, x):
        error = x - (previous(x) * self.predict_gain + self.predict_bias)
        energy = torch.stack((x.square().sum(-1), error.square().sum(-1)), -1)
        coords = x @ self.novel_axes
        novelty = self.detector(coords, energy[..., 0]) > self.novel_cut
        old_scores = x @ self.route_x[:, :12] + error @ self.route_e[:, :12] + self.route_bias[:12]
        new_scores = coords @ self.novel_route + energy[..., 1, None] * self.novel_error_route
        new_scores = new_scores + self.route_bias[12:]
        scores = torch.cat((old_scores.masked_fill(novelty.unsqueeze(-1), -torch.inf),
                            new_scores.masked_fill(~novelty.unsqueeze(-1), -torch.inf)), -1)

        # A dispatch selects one set of 66 gate coefficients on each frame; the
        # batched implementation expresses that dependency with indexed weights.
        weights = torch.cat((torch.stack((self.write_x, self.novel_write_x)),
                             torch.stack((self.write_e, self.novel_write_e)),
                             torch.stack((self.write_energy, self.novel_write_energy))), -1)
        bias = torch.stack((self.write_bias, self.novel_write_bias))
        selected = novelty.long()
        evidence = (torch.cat((x, error, energy), -1) * weights[selected]).sum(-1) + bias[selected]
        gate = (2 * evidence.sigmoid() - 1).clamp_min(0)
        return scores, gate, error, None


@torch.no_grad()
def calibrate_novelty(base, world, seed):
    fit = case(world, seed, "novelty_fit", 128, CONDITIONS[0], 512, OLD)
    x = torch.from_numpy(fit.sensor).to(DEVICE)
    _, gate, _, _ = base.scores_and_gate(x)
    flat = x.flatten(0, 1).double()
    w = gate.flatten().double()
    eigen, axes = torch.linalg.eigh(flat.T @ (flat * w[:, None]) / w.sum())
    axes = axes[:, :AXES].float()
    axis_ids = torch.arange(AXES, device=DEVICE)
    axes *= axes[axes.abs().argmax(0), axis_ids].sign()
    cal = case(world, seed, "novelty_cut", 128, CONDITIONS[2], 512, OLD)
    y = torch.from_numpy(cal.sensor).to(DEVICE)
    energy = y.square().sum(-1)
    ratios = NovelColumns.detector(y @ axes, energy)
    populated = ratios[energy >= 1]
    cut = torch.quantile(populated, .995).clamp(.47, .54)
    return axes, cut, dict(axes=AXES, threshold=cut.item(), low_eigenvalues=eigen[:AXES].cpu().tolist(),
                           selected=int(populated.numel()),
                           fit_sha256=hash_episode(fit), calibration_sha256=hash_episode(cal),
                           calibrated_false_positive=float((populated > cut).float().mean()))


@torch.no_grad()
def configure(model, axes, threshold):
    model.novel_axes.copy_(axes)
    model.novel_cut.copy_(threshold)
    model.eligible.fill_(True)
    masks = {name: torch.zeros_like(param, dtype=torch.bool)
             for name, param in model.named_parameters()}
    for key in ("project", "offset", "internal", "cross", "route_bias"):
        masks[key][model.reserve] = True
    for name, allowed in masks.items():
        if name.startswith("novel_"):
            allowed.fill_(True)
    masks["decoder"][6:, model.reserve] = True
    return masks


def expanded_model(base, seed, axes, threshold):
    model = NovelColumns(seed).to(axes.device)
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    if unexpected or any(not x.startswith("novel_") for x in missing):
        raise RuntimeError(f"Incompatible pretraining checkpoint: {missing}, {unexpected}")
    masks = configure(model, axes, threshold)
    return model, masks


def run_gate_control(path, seeds=SEEDS, rates=RATES):
    pretrain = ARTIFACTS / "continual" / "selfgen_memory_v4_pretrain"
    for seed in seeds:
        base = load(pretrain, ARMS[0], seed, old_only=True)
        world = SensorWorld(seed)
        axes, cut, diagnostics = calibrate_novelty(base, world, seed)
        cases = make_cases(world, seed)
        save_json(path / f"selfgen_memory_v4_novelty_seed{seed}.json", diagnostics)
        for rate in rates:
            run_branch(path, pretrain, NAME, ARMS[0], seed, rate, cases,
                       factory=lambda: expanded_model(base, seed, axes, cut))


def confirm(path):
    for seed in SEEDS:
        world = SensorWorld(seed)
        cases = make_cases(world, seed, "adapt_confirmation", 384)
        hashes = {name: hash_episode(data) for name, data in cases.items()}
        records = []
        for method, arm in (*METHODS, (NAME, ARMS[0])):
            directory = ARTIFACTS / ("continual_gate" if method == NAME else "continual")
            for rate in RATES:
                model = NovelColumns(seed) if method == NAME else build(arm, seed, old_only=True)
                checkpoint = directory / f"{method}_seed{seed}_lr{rate:.4f}.pt"
                model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                if method == "protect_grow":
                    model.protected = True
                evaluation = evaluate_cases(model.to(DEVICE), cases)
                records.append(dict(method=method, rate=rate, seed=seed, step=256,
                                    evaluations=evaluation))
                print(f"confirm {method} seed={seed} lr={rate:.4f} "
                      f"old={evaluation['old']['accuracy']:.3f} "
                      f"new={evaluation['new']['accuracy']:.3f}", flush=True)
                guard_gpu()
        save_json(path / f"selfgen_memory_v4_confirmation_seed{seed}.json",
                  dict(hashes=hashes, records=records))
