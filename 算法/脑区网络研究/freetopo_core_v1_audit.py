"""CPU-only edge-matched structural null and paired specialization interventions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from freetopo_core_v1_data import STREAM_STAGE, UNITS, Fleet
from freetopo_core_v1_train import ROOT, checkpoint_path, eval_batches, load_checkpoint, write_json


DRAWS = 4096


def degree_metrics(degree):
    n = degree.shape[-1]
    order = 2 * np.arange(1, n + 1) - n - 1
    gini = (np.sort(degree, axis=-1) * order).sum(-1) / (n * degree.sum(-1))
    return gini, degree.max(-1)


def structure(model, rng):
    initial = model.initial_mask[:model.columns].numpy()
    final = model.mask[:model.columns].numpy()
    assert np.all(~initial | final)
    observed = np.stack(degree_metrics(final.sum(-1)))
    null = np.zeros((2, DRAWS))
    for base, grown in zip(initial, final):
        missing = np.flatnonzero(~base)
        add = int(grown.sum() - base.sum())
        width = base.shape[0]
        for start in range(0, DRAWS, 256):
            selected = np.argpartition(rng.random((256, len(missing))), add - 1, axis=1)[:, :add]
            targets = missing[selected] // width + width * np.arange(256)[:, None]
            counts = np.bincount(targets.ravel(), minlength=256 * width).reshape(256, width) + base.sum(-1)
            null[:, start:start + 256] += np.stack(degree_metrics(counts)) / len(initial)
    values = {}
    for i, name in enumerate(('indegree_gini', 'hub_max_indegree')):
        reference = null[i]
        stat = observed[i].mean()
        values[name] = dict(observed=float(stat), null_mean=float(reference.mean()), null_sd=float(reference.std(ddof=1)),
                            null_q95=float(np.quantile(reference, .95)),
                            p_upper=float((1 + np.count_nonzero(reference >= stat - 1e-12)) / (DRAWS + 1)))
    return values, observed


def holm(tests, raw, adjusted):
    ranked = sorted(tests, key=lambda case: case[raw])
    running = 0.
    for rank, case in enumerate(ranked):
        running = max(running, (len(ranked) - rank) * case[raw])
        case[adjusted] = min(1., running)


def counts(stream, columns, resident):
    return np.bincount((stream[:, None] * resident + columns).ravel(), minlength=10 * resident).reshape(10, resident)


def mi(entries):
    total = entries.sum()
    if not total:
        return 0.
    row, col = np.nonzero(entries)
    joint = entries[row, col] / total
    product = entries.sum(1)[row] * entries.sum(0)[col] / total ** 2
    return float(np.sum(joint * np.log2(joint / product)))


def conditional_mi(entries):
    return sum(group.sum() * mi(group) for group in (entries[:6], entries[6:8], entries[8:])) / entries.sum()


@torch.inference_mode()
def run_interventions(model, batches, lesions):
    results = {label: {'hit': [], 'rmse2': []} for label in lesions}
    stream, routes, queries = [], [], []
    real = 0
    for b in batches:
        query, labels, arrival = b.query.numpy(), b.label.numpy(), b.arrivals.numpy()
        queries.append(query)
        real += (arrival >= 0).sum()
        for label, intervention in lesions.items():
            output, physical, meta = model(b.x, b.query, b.control, compact=True, **intervention)
            results[label]['hit'].append(output.argmax(-1).numpy() == labels)
            error = (physical.numpy()[:, 64:] - b.truth.numpy()[:, 64:]) * UNITS
            results[label]['rmse2'].append((error ** 2).mean(1))
            if label == 'base':
                active = meta['active'].numpy()
                packet = active & (arrival >= 0)
                row, tick = np.nonzero(packet)
                compact_index = active.cumsum(1)[row, tick] - 1
                stream.append(arrival[row, tick])
                routes.append(meta['route'].numpy()[row, compact_index])
    combined = {label: {key: np.concatenate(rows) for key, rows in record.items()} for label, record in results.items()}
    return combined, np.concatenate(queries), np.concatenate(stream), np.concatenate(routes), int(real)


def routing(stream, column, resident, real, rng):
    observed = counts(stream, column, resident)
    value = conditional_mi(observed)
    group = STREAM_STAGE[stream]
    blocks = [np.flatnonzero(group == i) for i in range(3)]
    permuted = stream.copy()
    null = np.empty(DRAWS)
    for i in range(DRAWS):
        for block in blocks:
            permuted[block] = rng.permutation(stream[block])
        null[i] = conditional_mi(counts(permuted, column, resident))
    return dict(mi_bits=mi(observed), within_stage_mi_bits=value, null_mean_bits=float(null.mean()),
                p_upper=float((1 + (null >= value).sum()) / (DRAWS + 1)), route_counts=observed.tolist(),
                awake_packets=len(stream), packets=real, real_packet_wake=len(stream) / real)


def ci(value):
    return np.quantile(value, [.025, .975], axis=0).tolist()


def memory_drop(base, changed, resampled, condition=None):
    loss = base.astype(float) - changed
    if condition is None:
        condition = np.ones_like(base)
    per_ep = (loss * condition).sum(1)
    n = condition.sum(1)
    return float(per_ep.sum() / n.sum()), per_ep[resampled].sum(1) / n[resampled].sum(1)


def lesion_metrics(results, queries, hub, ordinary, pair, rng):
    base = results['base']
    resampled = rng.integers(0, len(queries), (DRAWS, len(queries)))
    records, draws = {}, {}
    base_rmse = base['rmse2'].mean(0) ** .5
    base_rmse_draw = base['rmse2'][resampled].mean(1) ** .5
    for key, intervention in results.items():
        if key == 'base':
            continue
        point, samples = memory_drop(base['hit'], intervention['hit'], resampled)
        rmse = intervention['rmse2'].mean(0) ** .5
        delta_draws = intervention['rmse2'][resampled].mean(1) ** .5 - base_rmse_draw
        records[key] = dict(memory_drop=point, memory_drop_ci=ci(samples), rmse=rmse.tolist(),
                            rmse_delta=(rmse - base_rmse).tolist(), rmse_delta_ci=ci(delta_draws))
        draws[key] = samples
    hub_delta = records['hub']['memory_drop'] - records['ordinary']['memory_drop']
    task_pass = (records['hub']['memory_drop_ci'][0] > .02
                 and np.allclose(records['hub']['rmse_delta'], 0, atol=1e-8)
                 and max(abs(edge) for edge in records['fast']['memory_drop_ci']) <= .02
                 and records['fast']['rmse_delta_ci'][0][0] > .10)
    stream_delta = []
    for name, target, off_target in (('stream_a', pair[0], pair[1]), ('stream_b', pair[1], pair[0])):
        changed = results[name]['hit']
        own, own_dist = memory_drop(base['hit'], changed, resampled, queries == target)
        cross, cross_dist = memory_drop(base['hit'], changed, resampled, queries == off_target)
        stream_delta.append(dict(target=int(target), control=int(off_target), target_drop=own, other_drop=cross,
                                 target_ci=ci(own_dist), other_ci=ci(cross_dist), interaction_ci=ci(own_dist - cross_dist)))
    streams_pass = all(x['target_ci'][0] > .02 and x['interaction_ci'][0] > 0
                       and max(abs(edge) for edge in x['other_ci']) <= .02 for x in stream_delta)
    return dict(base_accuracy=float(base['hit'].mean()), base_rmse=base_rmse.tolist(), conditions=records,
                hub=int(hub), ordinary=int(ordinary), hub_vs_ordinary_drop=hub_delta,
                hub_vs_ordinary_ci=ci(draws['hub'] - draws['ordinary']),
                strict_memory_vs_fast_pass=bool(task_pass), stream_deltas=stream_delta,
                strict_stream_vs_stream_pass=bool(streams_pass))


def pick_columns(model, degrees, stream, column):
    table = counts(stream, column, model.columns)
    groups = model.group[:model.columns].numpy()
    gini, max_degree = degrees
    hub = np.lexsort((np.arange(model.columns), -gini, -max_degree))[0]
    same = np.flatnonzero((groups == groups[hub]) & (np.arange(len(groups)) != hub))
    degree_diff = abs(max_degree[same] - np.median(max_degree[np.append(same, hub)]))
    ordinary = same[np.lexsort((same, abs(table.sum(0)[same] - table.sum(0)[hub]), degree_diff))[0]]
    # Pick within Stage 0 so a stream-vs-stream effect cannot be explained
    # solely by protected group partitions introduced for continual learning.
    probability = table[:6, :12] / np.maximum(1, table[:6].sum(1, keepdims=True))
    contrast = probability[:, None, :] - probability[None, :, :]
    contrast -= np.eye(6)[:, :, None] * 10
    best_a, best_b = np.unravel_index(contrast.max(2).argmax(), (6, 6))
    a = contrast[best_a, best_b].argmax()
    inverse = contrast[best_b, best_a].copy()
    inverse[a] = -np.inf
    b = inverse.argmax()
    return hub, ordinary, (best_a, best_b), (a, b), table.tolist()


def run(root, out, seeds):
    torch.set_num_threads(2)
    prior = json.loads(out.read_text(encoding='utf8')) if out.exists() else {'structure': [], 'specialization': []}
    stages, specialization = prior['structure'], prior['specialization']
    for seed in seeds:
        stages = [row for row in stages if row['seed'] != seed]
        specialization = [row for row in specialization if row['seed'] != seed]
        source = root / f'freetopo_core_v1_seed{seed}'
        rng = np.random.default_rng(82700 + seed)
        for stage in (0, 1, 2):
            model = load_checkpoint(checkpoint_path(source, 'dynamic', stage))
            structural, degrees = structure(model, rng)
            stages.append(dict(seed=seed, stage=stage, columns=model.columns, **structural))
        fleet = Fleet(seed)
        _, _, stream, column, _ = run_interventions(model, eval_batches(
            fleet, 128, 512, 91500 + seed, stage=2, split='holdout', arrival='dispersed'), {'base': {}})
        hub, ordinary, pair, (a, b), calibration = pick_columns(model, degrees, stream, column)
        interventions = dict(base={}, hub={'lesion_memory': int(hub)}, ordinary={'lesion_memory': int(ordinary)},
                             fast={'lesion_fast': 1}, stream_a={'lesion_memory': int(a)}, stream_b={'lesion_memory': int(b)})
        results, queries, stream, column, real = run_interventions(model, eval_batches(
            fleet, 384, 512, 91600 + seed, stage=2, split='stress', arrival='dispersed'), interventions)
        specialization.append(dict(seed=seed, routing=routing(stream, column, model.columns, real, rng),
                                   interventions=lesion_metrics(results, queries, hub, ordinary, pair, rng),
                                   calibration_counts=calibration, stream_columns=[int(a), int(b)], episodes=len(queries)))
        stages.sort(key=lambda row: (row['seed'], row['stage']))
        specialization.sort(key=lambda row: row['seed'])
        holm([stage[name] for stage in stages for name in ('indegree_gini', 'hub_max_indegree')], 'p_upper', 'p_holm')
        holm([row['routing'] for row in specialization], 'p_upper', 'p_holm')
        write_json(out, dict(draws=DRAWS, structure=stages, specialization=specialization))
        print(f'audit seed={seed} complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'freetopo_core_v1_formal')
    parser.add_argument('--out', type=Path, default=ROOT / 'freetopo_core_v1_audit.json')
    parser.add_argument('--seeds', type=int, nargs='+', default=(0, 1, 2))
    args = parser.parse_args()
    run(args.input, args.out, args.seeds)
