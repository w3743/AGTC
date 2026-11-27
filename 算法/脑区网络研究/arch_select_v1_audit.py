"""Prequential metrics, held-out lesion contrasts and conditional random growth."""
import numpy as np

SCALAR_METRICS = ("memory", "rmse", "event_ap", "memory_ce", "tracking_mse")


def average_precision(score, positive):
    if not positive.any():
        return float("nan")
    order = np.argsort(-score, kind="stable")
    values = score[order]
    positive = positive[order]
    end = np.r_[values[1:] != values[:-1], True]
    hits = positive.cumsum()[end]
    total = np.arange(1, len(values)+1)[end]
    return float(np.sum(np.diff(hits, prepend=0) * hits / total) / hits[-1])


def metrics(output, target, score, track_from=0):
    classified = output[..., :16].argmax(-1) == target[..., :16].argmax(-1)
    selected = output[score, :16]
    correct = (selected * target[score, :16]).sum(-1)
    max_logit = selected.max(-1)
    ce = max_logit + np.log(np.exp(selected-max_logit[:, None]).sum(-1)) - correct
    mse = ((output[..., track_from:, 16:18] - target[..., track_from:, 16:18])**2)
    per_state = np.sqrt(mse.mean(axis=tuple(range(mse.ndim-1))))
    actual = target[score, 18].astype(bool)
    return dict(memory=float(classified[score].mean()), rmse=float(np.sqrt(mse.mean())),
                rmse_axes=per_state.tolist(), event_ap=average_precision(output[score, 18], actual),
                event_rate=float(actual.mean()), memory_ce=float(ce.mean()), tracking_mse=float(mse.mean()),
                scored=int(score.sum()), ticks=int(np.prod(output.shape[:-1])))


def episode_losses(output, target, score, track_from=64):
    selected = output[:, :, :16]
    centered = selected-selected.max(-1, keepdims=True)
    ce = np.log(np.exp(centered).sum(-1))-(centered*target[..., :16]).sum(-1)
    mem = (ce * score).sum(-1) / score.sum(-1)
    phys = ((output[:, track_from:, 16:18]-target[:, track_from:, 16:18])**2).mean(axis=(1, 2))
    return np.column_stack((mem, phys))


def bootstrap_contrasts(calibration, holdout, seed):
    def standard(values):
        return (values-values.mean()) / max(float(values.std()), 1e-10)

    summary = calibration.mean(axis=1)
    rank = np.argsort(standard(summary[:, 0])-standard(summary[:, 1]), kind="stable")
    slow, fast = rank[-3:].tolist(), rank[:3].tolist()
    baseline, slow_loss, fast_loss = holdout(slow, fast)
    harms = np.stack((slow_loss-baseline, fast_loss-baseline), axis=1)
    contrasted = np.stack((harms[:, 0, 0]-harms[:, 1, 0],
                           harms[:, 1, 1]-harms[:, 0, 1]), axis=-1)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(contrasted), size=(4096, len(contrasted)))
    interval = np.quantile(contrasted[sampled].mean(1), [.025, .975], axis=0).T
    damage = harms.mean(0)
    return dict(slow=slow, fast=fast, damage=damage.tolist(), difference=contrasted.mean(0).tolist(),
                ci95=interval.tolist(),
                double_dissociation=bool((interval[:, 0] > 0).all() and
                                         damage[0, 0] > 0 and damage[1, 1] > 0))


def degree_statistics(degrees):
    rank = np.arange(1, degrees.shape[-1]+1)
    gini = ((2*rank-degrees.shape[-1]-1)*np.sort(degrees, axis=-1)).sum(-1)
    gini = gini / np.maximum(degrees.shape[-1]*degrees.sum(-1), 1)
    return np.stack((gini, degrees.max(axis=-1)), axis=-1)


def random_growth(masks, events, seed, draws=4096):
    """Condition on birth times, eligible source sets, and link counts.

    Parent tags and functional synapses are reported separately; both count as
    directed development assignments in the structural null. For a functional
    synapse the eligible older nodes must have co-activated with its destination
    at least five times before wiring, just as for the C++ moment estimator.
    """
    rng = np.random.default_rng(seed)
    observed = np.zeros(24, dtype=np.int32)
    sampled = np.zeros((draws, 24), dtype=np.int32)
    rows = np.arange(draws)[:, None]
    nodes = np.arange(24, dtype=np.uint32)
    design = []
    count_synapses = 0
    for event in events:
        prior = event["columns"]-4
        tick = event["tick"]
        parents = np.array(event["parents"])
        observed[parents] += 1
        # C++ considers every older column for a parent assignment.
        cuts = rng.random((draws, prior)).argsort(axis=1)[:, :len(parents)]
        sampled[rows, cuts] += 1
        sizes = []
        for slot, end in enumerate(event["wiring_ticks"]):
            if end < 0:
                continue
            destination = prior+slot
            post_ticks = masks[tick:end][((masks[tick:end] >> destination) & 1).astype(bool)]
            coactivation = ((post_ticks[:, None] >> nodes[None, :prior]) & 1).sum(0)
            eligible = np.flatnonzero(coactivation >= 5)
            src = np.array(event["sources"][slot])
            assert np.isin(src, eligible).all(), (event, eligible, coactivation)
            observed[src] += 1
            count_synapses += len(src)
            cuts = eligible[rng.random((draws, len(eligible))).argsort(axis=1)[:, :len(src)]]
            sampled[rows, cuts] += 1
            sizes.append(int(len(eligible)))
        design.append(dict(tick=tick, older=prior, parent_slots=int(len(parents)), wiring_eligible=sizes))
    actual = degree_statistics(observed)
    null = degree_statistics(sampled)
    p = (1 + (null >= actual).sum(0))/(draws+1)
    info = dict(statistic=actual.tolist(), p_one_sided=p.tolist(), degree=observed.tolist(),
                design=design, draws=draws, synapses=count_synapses,
                parent_tags=4*len(events), identifiable=bool(events))
    return info, null


def holm(pvalues):
    p = np.asarray(pvalues)
    ordered = np.argsort(p)
    result = np.empty_like(p)
    result[ordered] = np.minimum(1, np.maximum.accumulate((len(p)-np.arange(len(p))) * p[ordered]))
    return result

