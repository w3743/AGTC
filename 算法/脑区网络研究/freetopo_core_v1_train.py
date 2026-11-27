"""Serial CUDA training and preregistered held-out evaluation for FreeTopo Core v1."""

import argparse
import json
import os
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from freetopo_core_v1_data import Batch, CLASSES, EVENT, STREAM_STAGE, UNITS, Fleet
from freetopo_core_v1_model import EDGES, INITIAL_EDGES, CausalTransformer, FreeTopoCore, MambaSSM, mac_count


MODELS = {'dynamic': FreeTopoCore, 'static': lambda: FreeTopoCore(static=True),
          'fixed': lambda: FreeTopoCore(fixed=True), 'mamba': MambaSSM, 'transformer': CausalTransformer}
JOINT = ('dynamic', 'static', 'mamba', 'transformer')
CONTINUAL = ('dynamic', 'fixed', 'mamba', 'transformer')
ROOT = Path('runs/freetopo_core_v1')
FORMAL_STEPS = (512, 384, 384)
SMOKE_STEPS = (24, 12, 12)
BATCH = 32


def write_json(path, result):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    temporary.replace(path)


def checkpoint_path(out, name, stage):
    return out / f'freetopo_core_v1_{name}_stage{stage}.pt'


def load_checkpoint(path, device='cpu'):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    model = MODELS[payload['name']]()
    if isinstance(model, FreeTopoCore):
        for stage in range(1, payload['stage'] + 1):
            model.begin_stage(stage)
    model.load_state_dict(payload['weights'])
    model.to(device).eval()
    return model


def train_batch(model, batch, stage):
    truth = batch.truth
    forced = stage if isinstance(model, FreeTopoCore) else None
    logits, _, info = model(batch.x, batch.query, batch.control, forced_stage=forced, compact=True)
    memory = F.cross_entropy(logits.flatten(0, 1), batch.label.flatten())
    physics = F.mse_loss(info['raw_physical'], truth)
    loss = memory + 1.5 * physics
    if isinstance(model, FreeTopoCore):
        loss = loss + .075 * info['negative_mi'] + .20 * info['competition']
    return loss, torch.stack((memory.detach(), physics.detach(), info['active'].float().mean()))


def fit_stage(model, fleet, seed, stage, steps, smoke, device):
    # Every competitor sees the same current-stage examples, order, and budget.
    generator = np.random.default_rng(np.random.SeedSequence([14339, seed, stage]))
    materialized = 128 if smoke else 2048
    dataset = [fleet.sample(256 if not smoke else 64, 512, generator, stage=stage,
                            new_only=True, arrival=('dispersed' if i % 4 == 3 else 'burst')).to(device)
               for i in range(materialized // (64 if smoke else 256))]
    group = torch.tensor(STREAM_STAGE, device=device)
    assert all(bool((group[b.arrivals[b.arrivals >= 0]] == stage).all()) for b in dataset)
    if stage and isinstance(model, FreeTopoCore):
        model.begin_stage(stage)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=.0035 if stage == 0 else .0025)
    schedule = {max(1, int(steps * progress)): INITIAL_EDGES + (EDGES - INITIAL_EDGES) * index // 5
                for index, progress in enumerate((.04, .13, .22, .31, .40), 1)}
    selector = np.random.default_rng(np.random.SeedSequence([21721, seed, stage]))
    started = time.monotonic()
    curve = []
    average = []
    for step in range(1, steps + 1):
        pool = dataset[(step - 1) % len(dataset)]
        indices = torch.from_numpy(selector.choice(len(pool.x), BATCH, replace=False)).to(device)
        batch = Batch(*(getattr(pool, f.name)[indices] for f in fields(pool)))
        optimizer.zero_grad(set_to_none=True)
        loss, log = train_batch(model, batch, stage)
        loss.backward()
        if isinstance(model, FreeTopoCore):
            model.freeze_previous_gradients()
            if step in schedule:
                model.grow(schedule[step], optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        if stage == 0 or not isinstance(model, FreeTopoCore):
            model.homeostasis(log[2])
        for param_group in optimizer.param_groups:
            param_group['lr'] = (.0035 if stage == 0 else .0025) * (1 - .65 * step / steps)
        average.append(log)
        if step % (6 if smoke else 64) == 0 or step == steps:
            means = torch.stack(average).mean(0).cpu().tolist()
            if not np.isfinite(means).all():
                raise RuntimeError(f'non-finite training values at Stage {stage}, step {step}: {means}')
            curve.append(dict(step=step, ce=means[0], mse=means[1], wake=means[2], seconds=time.monotonic() - started))
            print(f'  stage={stage} step={step:>3}/{steps} CE={means[0]:.3f} MSE={means[1]:.4f} '
                  f'wake={means[2]:.3f} ({curve[-1]["seconds"]:.1f}s)', flush=True)
            average.clear()
    return curve


def physics_metrics(error):
    return {'rmse': np.sqrt(np.mean(error ** 2, axis=(0, 1))).tolist(),
            'p99': np.quantile(error, .99, axis=(0, 1)).tolist(), 'frames': int(np.prod(error.shape[:2]))}


def accuracy(hits):
    return {'accuracy': float(hits.mean()) if len(hits) else None, 'n': len(hits), 'correct': int(hits.sum())}


def eval_batches(fleet, number, length, seed, **settings):
    rng = np.random.default_rng(seed)
    for begin in range(0, number, BATCH):
        yield fleet.sample(min(BATCH, number - begin), length, rng, **settings)


@torch.inference_mode()
def evaluate(model, batches, device):
    hits, error, lag, streams, controls, active, arrivals, vehicle = ([] for _ in range(8))
    for batch in batches:
        b = batch.to(device)
        logits, physical, info = model(b.x, b.query, b.control, compact=True)
        if not bool(torch.isfinite(logits).all() & torch.isfinite(physical).all()):
            raise RuntimeError('non-finite held-out output')
        hits.append((logits.argmax(-1).cpu() == batch.label).numpy())
        error.append((physical.cpu() - batch.truth).abs().numpy() * UNITS)
        lag.append((batch.control[:, None] - batch.sent_at).numpy())
        streams.append(batch.query.numpy())
        controls.append(batch.control.numpy())
        active.append(info['active'].cpu().numpy())
        arrivals.append(batch.arrivals.numpy() >= 0)
        vehicle.extend(batch.vehicle.tolist())
    hit, err, delay, stream, ctl, wake, packet = map(np.concatenate, (hits, error, lag, streams, controls, active, arrivals))
    result = dict(memory=accuracy(hit.ravel()), all_three=accuracy(hit.all(1)),
                  delay={str(t): accuracy(hit[delay >= t]) for t in (256, 512, 896)},
                  by_stream_stage={str(g): accuracy(hit[STREAM_STAGE[stream] == g]) for g in range(3)},
                  physics=physics_metrics(err[:, 64:]), startup=physics_metrics(err[:, :64]),
                  at_control=physics_metrics(err[np.arange(len(err)), ctl][:, None]),
                  vehicles=sorted(set(vehicle)), wake_fraction=float(wake.mean()),
                  wake_recall=float(wake[packet].mean()), lag_quantiles=np.quantile(delay, [0, .5, .9, 1]).tolist())
    return result


def measure(model, name, trained, fleet, seed, number, device):
    model.eval()
    result = {'params': sum(p.numel() for p in model.parameters()), 'active_macs_three_queries': mac_count(model.kind, 3)}
    if trained == 0 and name in JOINT:
        cases = (('512', 512, 'holdout', 'burst'), ('1024', 1024, 'holdout', 'burst'),
                 ('1024_dispersed', 1024, 'holdout', 'dispersed'),
                 ('1024_dispersed_1of8', 1024, 'stress', 'dispersed_1of8'))
        result['joint'] = {tag: evaluate(model, eval_batches(fleet, number, length, 6100 + seed * 10 + i,
                                                            stage=0, split=split, arrival=arrival), device)
                           for i, (tag, length, split, arrival) in enumerate(cases)}
    if name in CONTINUAL:
        result['continual'] = {str(region): evaluate(model, eval_batches(fleet, number, 512, 11300 + seed * 10 + region,
                                                                       stage=region, split='holdout'), device)
                               for region in range(trained + 1)}
        if trained == 2:
            result['mixed_stream_regimes'] = {str(region): evaluate(model, eval_batches(
                fleet, number, 1024, 14100 + seed * 10 + region, stage=region, event_stage=2,
                split='stress', arrival='dispersed_1of8'), device) for region in range(3)}
    return result


def run_seed(seed, root, smoke):
    device = 'cuda:0'
    out = root / f'freetopo_core_v1_seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    steps = SMOKE_STEPS if smoke else FORMAL_STEPS
    number = 32 if smoke else 256
    fleet = Fleet(seed)
    summary_path = out / 'freetopo_core_v1_metrics.json'
    result = json.loads(summary_path.read_text(encoding='utf8')) if summary_path.exists() else {
        'seed': seed, 'steps': list(steps), 'batch': BATCH, 'test_episodes_per_case': number,
        'torch': str(torch.__version__), 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(), 'models': {}}
    for name, make in MODELS.items():
        torch.manual_seed(52817 + seed)
        model = make().to(device)
        cases = result['models'].setdefault(name, {})
        for stage, count in enumerate(steps if name in CONTINUAL else steps[:1]):
            path = checkpoint_path(out, name, stage)
            if str(stage) in cases:
                model = load_checkpoint(path, device)
                print(f'seed={seed} model={name} stage={stage} resumed', flush=True)
                continue
            print(f'seed={seed} model={name} stage={stage}', flush=True)
            curve = fit_stage(model, fleet, seed, stage, count, smoke, device)
            metrics = measure(model, name, stage, fleet, seed, number, device)
            metrics['curve'] = curve
            if isinstance(model, FreeTopoCore):
                metrics['resident_columns'] = model.columns
                metrics['edges_per_column'] = model.mask[:model.columns].sum((1, 2)).tolist()
                assert int(model.mask[model.group == stage].sum((1, 2)).min()) == EDGES
            temporary = path.with_suffix('.pt.tmp')
            torch.save({'seed': seed, 'name': name, 'stage': stage, 'weights': model.state_dict()}, temporary)
            temporary.replace(path)
            cases[str(stage)] = metrics
            write_json(summary_path, result)
            status = metrics.get('joint', {}).get('512') or metrics['continual'][str(stage)]
            print(f'  held-out acc={status["memory"]["accuracy"]:.3f} RMSE={status["physics"]["rmse"]}', flush=True)
    result['cuda_peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
    write_json(summary_path, result)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or '5070 Ti' not in torch.cuda.get_device_name():
        raise SystemExit('The formal trainer requires the RTX 5070 Ti CUDA host')
    smoke = args.mode == 'smoke'
    if smoke and args.seeds != [0]:
        raise SystemExit('The smoke gate uses seed 0 only')
    root = ROOT / ('freetopo_core_v1_smoke' if smoke else 'freetopo_core_v1_formal')
    root.mkdir(parents=True, exist_ok=True)
    lock = ROOT / 'freetopo_core_v1_cuda.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, 'w', encoding='ascii') as file:
        file.write(str(os.getpid()))
    try:
        for seed in args.seeds:
            run_seed(seed, root, smoke)
    finally:
        lock.unlink()


if __name__ == '__main__':
    run()
