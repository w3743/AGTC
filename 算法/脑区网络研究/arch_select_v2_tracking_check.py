"""Held-out sensor, target, and shortcut audits on reproducible v2 episodes."""
import json
from pathlib import Path

import numpy as np

from arch_select_v2_tasks import (
    BLOCKS, CLASSES, CODES, EVAL_ANCHORS, INPUT, MAX_TRAIN_ANCHOR, RHO, TRAIN_TICKS, generate,
)

RUN = Path(__file__).resolve().parent / "runs" / "arch_select_v2"
PAIR = np.triu_indices(INPUT)


def quadratic(x):
    return np.column_stack((np.ones(len(x), dtype=x.dtype), x, x[:, PAIR[0]] * x[:, PAIR[1]]))


def lagged_emas(x):
    parts = [np.ones_like(x[..., :1]), x]
    for delta in (8, 24, 48, 80, 132, 210):
        state = np.zeros_like(x)
        for t in range(1, x.shape[1]):
            state[:, t] = state[:, t-1] + (x[:, t-1] - state[:, t-1]) / delta
        parts.append(state)
    return np.concatenate(parts, axis=-1)


def fit_frame(x, y):
    width = 1 + INPUT + len(PAIR[0])
    gram = np.eye(width) * .1
    rhs = np.zeros((width, y.shape[-1]))
    for start in range(0, len(x), 8192):
        features = quadratic(x[start:start+8192])
        gram += features.T @ features
        rhs += features.T @ y[start:start+8192]
    return np.linalg.solve(gram, rhs)


def tracking(seed, age):
    data = generate(seed, 192, age + 1, anchor=True)
    start = 192
    x = data.x[:, start:]
    y = data.y[:, start:, 16:18]
    frame_weight = fit_frame(x[:96].reshape(-1, INPUT), y[:96].reshape(-1, 2))
    flat_x = x[96:].reshape(-1, INPUT)
    frame = np.concatenate([quadratic(flat_x[i:i+8192]) @ frame_weight
                            for i in range(0, len(flat_x), 8192)])
    history = lagged_emas(data.x)[:, start:]
    fit = history[:96].reshape(-1, history.shape[-1])
    weight = np.linalg.solve(fit.T @ fit + .1*np.eye(fit.shape[-1]),
                             fit.T @ y[:96].reshape(-1, 2))
    test = y[96:].reshape(-1, 2)
    frame_rmse = np.sqrt(np.mean((frame - test)**2, axis=0))
    causal_rmse = np.sqrt(np.mean(((history[96:] @ weight).reshape(-1, 2) - test)**2, axis=0))
    return dict(frame_rmse=frame_rmse.tolist(), causal_rmse=causal_rmse.tolist(),
                ratios=(frame_rmse/causal_rmse).tolist(), train_episodes=96, test_episodes=96,
                burnin=start, seed=seed)


def check_corruption(clean, ood):
    for name in ("y", "score", "age", "key", "write", "anchor_score"):
        assert np.array_equal(getattr(clean, name), getattr(ood, name)), name
    assert not (clean.x == 0).any() and not (ood.x == 0).any()
    assert not clean.impulse.any() and not clean.freeze.any()
    assert abs(clean.dropout.mean() - .10) < .003
    assert abs(ood.dropout.mean() - .35) < .003 and abs(ood.impulse.mean() - .05) < .003
    overlap = ~(clean.dropout | ood.dropout | ood.impulse | ood.freeze)
    assert np.array_equal(clean.x[overlap], ood.x[overlap])
    span = 120
    for start in range(0, ood.x.shape[1] - span + 1, span):
        freeze = ood.freeze[:, start:start+span]
        part = ood.x[:, start:start+span]
        assert freeze[:, :1].any()
        assert (freeze == freeze[:, :1]).all()
        assert (part == part[:, :1])[freeze].all()
    tail = ood.x.shape[1] % span
    if tail:
        assert not ood.freeze[:, -tail:].any()
    return dict(nominal_dropout=float(clean.dropout.mean()), ood_dropout=float(ood.dropout.mean()),
                ood_impulse=float(ood.impulse.mean()), ood_freeze=float(ood.freeze.mean()),
                freeze_span=span, paired_targets=True)


def check_anchors(data):
    assert data.anchor_score.sum(axis=1).min() == data.anchor_score.sum(axis=1).max() == 1
    rows, query = np.nonzero(data.anchor_score)
    ages = data.age[rows, query]
    bind = query - ages
    assert data.score[rows, query].all()
    assert data.write[rows, bind].all()
    assert (data.key[rows, bind] == data.key[rows, query]).all()
    assert (data.y[rows, bind, :CLASSES] == data.y[rows, query, :CLASSES]).all()
    for row, start, stop in zip(rows, bind, query):
        assert not (data.write[row, start+1:stop] &
                    (data.key[row, start+1:stop] == data.key[row, stop])).any()
    return dict(episodes=len(rows), age_min=int(ages.min()), age_max=int(ages.max()),
                age_unique=int(len(np.unique(ages))), query_min=int(query.min()),
                query_max=int(query.max()))


def shortcut_audit(data, age):
    split = data.x.shape[0] // 2
    train = data.score[:split]
    fit = fit_frame(data.x[:split][train], data.y[:split][train, :CLASSES])
    test = data.score[split:]
    x, targets = data.x[split:][test], data.y[split:][test]
    pred = np.concatenate([(quadratic(x[i:i+8192]) @ fit).argmax(1)
                           for i in range(0, len(x), 8192)])
    correct = pred == targets[:, :CLASSES].argmax(1)
    frame = float(correct.mean())
    anchor_correct = []
    for seed in range(11941, 11949):
        episodes = generate(seed, 128, age + 1, anchor=True)
        prediction = (quadratic(episodes.x[episodes.anchor_score]) @ fit).argmax(1)
        true_class = episodes.y[episodes.anchor_score, :CLASSES].argmax(1)
        anchor_correct.append(prediction == true_class)
    anchor_correct = np.concatenate(anchor_correct)
    anchor_frame = float(anchor_correct.mean())
    context = targets[:, :5].sum(-1) > 0
    physical = targets[:, 16] > .48
    event = targets[:, 18].astype(bool)
    assert np.array_equal(event, context & physical)
    assert .008 < event.mean() < .13
    assert .12 < event[physical].mean() < .55 and .015 < event[context].mean() < .5
    assert (physical & ~context).sum() > 100 and (~physical & context).sum() > 100
    assert frame < .085 and anchor_frame < .085
    return dict(memory_frame_accuracy=frame, memory_frame_rows=len(x), chance=1/CLASSES,
                exact_anchor_frame_accuracy=anchor_frame, exact_anchor_rows=len(anchor_correct),
                event_prevalence=float(event.mean()), event_precision_state_only=float(event[physical].mean()),
                event_precision_context_only=float(event[context].mean()), event_precision_both=1.)


def check_live():
    size = sum(block[1] for block in BLOCKS)
    data = generate(11893, 8, size, live=True)
    assert data.x.shape == (8, size, INPUT)
    assert not data.anchor_score.any()
    metrics = {}
    start = 0
    for name, length, _, _, degraded in BLOCKS:
        span = slice(start, start + length)
        drop = float(data.dropout[:, span].mean())
        impulse = float(data.impulse[:, span].mean())
        freeze = float(data.freeze[:, span].mean())
        if degraded:
            assert abs(drop - .35) < .003 and abs(impulse - .05) < .003 and freeze > 0
        else:
            assert abs(drop - .1) < .003 and impulse == freeze == 0
        metrics[name] = dict(start=start, end=start+length, dropout=drop, impulse=impulse, freeze=freeze)
        start += length
    return metrics


def main():
    assert np.allclose(np.linalg.norm(CODES, axis=-1), 1, atol=1e-6)
    assert np.allclose((CODES[1:] * CODES[0]).sum(-1), RHO, atol=1e-6)
    training = check_anchors(generate(77011, 2048, TRAIN_TICKS, anchor=True))
    assert training["age_min"] == 2 and training["age_max"] == MAX_TRAIN_ANCHOR
    assert training["age_unique"] >= MAX_TRAIN_ANCHOR - 4 and training["query_max"] == TRAIN_TICKS - 1
    report = dict(train_anchors=training, eval={}, live=check_live(), protocol_blocks=BLOCKS,
                  frame_design="linear and quadratic raw sensor terms",
                  causal_design="raw sensor and six lagged EMA scales with held-out linear regression")
    for age in EVAL_ANCHORS:
        clean = generate(5100, 192, age + 1, anchor=True)
        bad = generate(5100, 192, age + 1, anchor=True, ood=True)
        anchor_report = check_anchors(clean)
        assert anchor_report["age_min"] == anchor_report["age_max"] == age
        report["eval"][str(age)] = dict(anchors=anchor_report, corruption=check_corruption(clean, bad),
                                        shortcuts=shortcut_audit(clean, age), tracking=tracking(53296, age))
    RUN.mkdir(exist_ok=True, parents=True)
    (RUN / "raw_sensor_tracking_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for age, evidence in report["eval"].items():
        ratio = evidence["tracking"]["ratios"]
        print(f"Age {age}: raw sensor RMSE ratios {ratio}")
        assert ratio[0] >= 3 and ratio[1] >= 3.5, ratio


if __name__ == "__main__":
    main()
