"""CPU gate required before any CUDA training. Run with -B in the workspace."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from freetopo_core_v1_data import CLASSES, EVENT, STREAMS, UNITS, Fleet
from freetopo_core_v1_export import export, fixture
from freetopo_core_v1_model import (EDGES, INITIAL_EDGES, CausalTransformer, FreeTopoCore,
                                    MambaSSM, affine_scan, mac_count)


def dataset(fleet, split, count, seed):
    rng = np.random.default_rng(seed)
    return [fleet.sample(count, 512, rng, stage=stage, split=split, arrival='dispersed')
            for stage in range(3)]


def baseline_arrays(batches):
    x = torch.cat([b.x for b in batches])
    y = torch.cat([b.truth for b in batches])
    q = torch.cat([b.query for b in batches])
    answer = torch.cat([b.label for b in batches])
    at = torch.cat([b.control for b in batches])
    lag = at[:, None] - torch.cat([b.sent_at for b in batches])
    current = x[torch.arange(len(x)), at]
    memory = torch.cat((current[:, None].expand(-1, q.shape[1], -1), F.one_hot(q, STREAMS)), -1)
    return x, y, memory.flatten(0, 1), answer.flatten(), lag.flatten()


def fit(x, y, inputs, *, hidden, memory):
    mean, std = x.mean(0), x.std(0).clamp_min(.005)
    x, inputs = (x - mean) / std, (inputs - mean) / std
    output = CLASSES if memory else 3
    model = (nn.Sequential(nn.Linear(x.shape[-1], hidden), nn.Tanh(), nn.Linear(hidden, output))
             if hidden else nn.Linear(x.shape[-1], output))
    optimizer = torch.optim.Adam(model.parameters(), lr=.004)
    for _ in range(350):
        i = torch.randint(len(x), (256,))
        value = model(x[i])
        loss = F.cross_entropy(value, y[i]) if memory else F.mse_loss(value, y[i])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        return model(inputs)


def temporal(x):
    p = x[..., EVENT:]
    left, right = p[..., 6:10], p[..., 10:14]

    def wall(sector):
        return torch.nanmedian(sector.masked_fill(sector == 0, float('nan')), dim=-1).values

    left, right = wall(left), wall(right)
    plausible = ((left + right - .8).abs() < .16) & (left > .025) & (right > .025)
    ticks = torch.arange(p.shape[1]).expand_as(plausible)
    last = torch.where(plausible, ticks + 1, 0).cummax(dim=1).values
    index = (last - 1).clamp_min(0)
    offset = ((right - left) * 1.25).nan_to_num().gather(1, index) * (last > 0)
    age = (ticks + 1 - last).clamp_max(128) / 32.
    # Body-frame travel and heading change since the last plausible wall pair.
    # The fitted causal estimator learns how much to trust these noisy proxies.
    sensed = p[..., (2, 3, 4, 16)].cumsum(1) * .05
    travel = sensed - sensed.gather(1, index.unsqueeze(-1).expand_as(sensed))
    states = [p, offset.unsqueeze(-1), age.unsqueeze(-1), travel]
    for pole in (.75, .95, .985):
        states.append(affine_scan(torch.full_like(p, pole), (1 - pole) * p))
    return torch.cat(states, -1)


def stats(prediction, target):
    err = (prediction - target).abs() * torch.tensor(UNITS)
    return {'rmse': err.square().mean(0).sqrt().tolist(), 'p99': err.quantile(.99, dim=0).tolist()}


def shortcuts():
    fleet = Fleet(70)
    train, test = baseline_arrays(dataset(fleet, 'train', 72, 8)), baseline_arrays(dataset(fleet, 'holdout', 64, 19))
    x, y, mem, labels, _ = train
    vx, vy, v_mem, v_labels, v_lag = test
    keep = v_lag >= 256
    report = {}
    raw = vx[..., EVENT:]
    left, right = raw[..., 6:10], raw[..., 10:14]
    left = torch.nanmedian(left.masked_fill(left == 0, float('nan')), dim=-1).values.nan_to_num(.4)
    right = torch.nanmedian(right.masked_fill(right == 0, float('nan')), dim=-1).values.nan_to_num(.4)
    drag = (2 * (1 - raw[..., 5] / ((raw[..., 0] + raw[..., 1]) / 2).clamp_min(.10))).clamp(0, .6)
    instant = torch.stack(((right - left) * 1.25, drag / .6, torch.zeros_like(drag)), -1)
    n = (len(v_labels) + CLASSES - 1) // CLASSES
    raw_label = labels.bincount(minlength=CLASSES).argmax().repeat(n * CLASSES)[:len(v_labels)]
    report['raw'] = {'memory': (raw_label == v_labels).float().mean().item(),
                     'memory_256': (raw_label[keep] == v_labels[keep]).float().mean().item(),
                     **stats(instant[:, 64::4].flatten(0, 1), vy[:, 64::4].flatten(0, 1))}
    target = vy[:, 64::4].flatten(0, 1)
    for name, width in (('linear', 0), ('mlp', 128)):
        guess = fit(mem, labels, v_mem, hidden=width, memory=True).argmax(-1)
        pred = fit(x[:, 64::4].flatten(0, 1), y[:, 64::4].flatten(0, 1),
                   vx[:, 64::4].flatten(0, 1), hidden=width, memory=False)
        report[name] = {'memory': (guess == v_labels).float().mean().item(),
                        'memory_256': (guess[keep] == v_labels[keep]).float().mean().item(), **stats(pred, target)}
    hist = fit(temporal(x)[:, 64::4].flatten(0, 1), y[:, 64::4].flatten(0, 1),
               temporal(vx)[:, 64::4].flatten(0, 1), hidden=128, memory=False)
    report['causal_ema_mlp'] = stats(hist, target)
    report['long_delay_queries'] = int(keep.sum())
    return report


def assert_shortcuts(report):
    for name in ('raw', 'linear', 'mlp'):
        assert report[name]['memory'] < .115 and report[name]['memory_256'] < .125, report
    for metric, multiplier in ((0, .85), (1, .92)):
        assert report['causal_ema_mlp']['rmse'][metric] < multiplier * min(
            report[name]['rmse'][metric] for name in ('raw', 'linear', 'mlp')), report


def run(bench, folder):
    torch.manual_seed(120)
    torch.set_num_threads(2)
    report = {}
    costs = [mac_count(i) for i in range(3)]
    assert max(costs) <= 12000 and max(costs) / min(costs) <= 1.03, costs
    report['macs'] = costs
    fleet = Fleet(9)
    for index, cut in ((1, 6), (2, 8)):
        support = fleet.support.reshape(20, EVENT)
        old = np.linalg.qr(support[:2 * cut].T)[0]
        measured = np.linalg.norm(support[2 * cut:2 * (cut + 2)] @ old, axis=1)
        assert np.max(abs(measured - .45)) < 2e-6, (index, measured)
    rng = np.random.default_rng(6)
    batch = fleet.sample(4, 71, rng)
    core = FreeTopoCore()
    assert torch.all(core.mask.sum((1, 2)) == INITIAL_EDGES)
    scores, prediction, _ = core(batch.x, batch.query, batch.control)
    (scores.square().mean() + prediction.square().mean()).backward()
    model_out = (scores.detach(), prediction.detach())
    core.grow(EDGES)
    new = core(batch.x, batch.query, batch.control)
    growth_error = max((a - b).abs().max().item() for a, b in zip(model_out, new))
    assert growth_error == 0., growth_error
    assert torch.all(core.mask[:core.columns].sum((1, 2)) == EDGES)
    report['growth_jump'] = growth_error
    report['parity'] = {}
    for name, model, stage in [('core0', core, 0), ('core1', core, 1), ('core2', core, 2),
                               ('fixed0', FreeTopoCore(static=True, fixed=True), 0),
                               ('mamba', MambaSSM(), 0), ('transformer', CausalTransformer(), 0)]:
        batch = fleet.sample(5, 512 if stage else 173, rng, stage=stage, split='holdout')
        assert batch.x.shape[-1] == 50 and set(batch.vehicle.tolist()).issubset(set(range(6, 10)))
        if stage:
            model.train()
            model.begin_stage(stage)
            model.zero_grad(set_to_none=True)
            a, _, _ = model(batch.x, batch.query, batch.control, forced_stage=stage)
            a.square().mean().backward()
            model.grow(EDGES)
            assert model.columns == 12 + 4 * stage
        model.eval()
        if isinstance(model, (FreeTopoCore, MambaSSM)):
            with torch.inference_mode():
                dense = model(batch.x, batch.query, batch.control)
                sparse = model(batch.x, batch.query, batch.control, compact=True)
                assert max((a - b).abs().max() for a, b in zip(dense[:2], sparse[:2])) < 1e-5
        if isinstance(model, FreeTopoCore):
            _, _, aux = model(batch.x, batch.query, batch.control)
            assert aux['route'].shape[-1] == 2 and aux['route'].amax() < model.columns
            assert (aux['route'][..., 0] != aux['route'][..., 1]).all()
        path = folder / f'freetopo_core_v1_unit_{name}.ftbin'
        case = path.with_suffix('.ftcase')
        export(model, path)
        contents = path.read_bytes()
        export(model, path)
        assert path.read_bytes() == contents
        fixture(model, batch, case)
        result = subprocess.run([str(bench), str(path), str(case)], capture_output=True, text=True)
        assert result.returncode == 0, (name, result.stdout, result.stderr)
        report['parity'][name] = json.loads(result.stdout)
    malformed = folder / 'freetopo_core_v1_unit_truncated.ftbin'
    malformed.write_bytes(contents[:80])
    bad = subprocess.run([str(bench), str(malformed), str(case)], capture_output=True, text=True)
    assert bad.returncode == 2 and 'truncated' in bad.stderr
    report['reject_truncated'] = True
    report['shortcuts'] = shortcuts()
    path = folder / 'freetopo_core_v1_unit.json'
    path.write_text(json.dumps(report, indent=2), encoding='utf8')
    assert_shortcuts(report['shortcuts'])
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bench', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.bench.resolve(), args.out)
