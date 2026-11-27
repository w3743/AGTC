"""Held-out tracking check using the exact nominal sensor input seen by the models."""
import json
import numpy as np
from arch_select_v1_native import RUN
from arch_select_v1_tasks import generate


def numeric(features, target, train_count, start):
    width = features.shape[-1]
    fit = features[:train_count, start:].reshape(-1, width)
    weights = np.linalg.solve(fit.T@fit + .1*np.eye(width),
                              fit.T@target[:train_count, start:].reshape(-1, 2))
    return np.sqrt(((features[train_count:, start:]@weights-target[train_count:, start:])**2).mean((0,1)))


def history_mean(x, time_constants):
    output = [x]
    for delta in time_constants:
        f = np.zeros_like(x)
        for t in range(1, x.shape[1]):
            f[:, t] = f[:, t-1] + (x[:, t]-f[:, t-1])/delta
        output.append(f)
    return np.concatenate(output, axis=-1)


if __name__ == "__main__":
    data = generate(53296, 192, 1025, anchor=True)
    x, target = data.x, data.y[..., 16:18]
    one = np.ones_like(x[..., :1])
    pair = np.triu_indices(x.shape[-1])
    quadratic = np.concatenate((one, x, x[..., pair[0]]*x[..., pair[1]]), axis=-1)
    frame = numeric(quadratic, target, 96, 192)
    del quadratic
    filtered = history_mean(x, [8, 24, 48, 80, 132, 210])
    causal = numeric(np.concatenate((one, filtered), axis=-1), target, 96, 192)
    report = dict(frame=frame.tolist(), causal=causal.tolist(), ratios=(frame/causal).tolist(),
                  frame_design="linear and quadratic raw sensor terms",
                  causal_design="raw sensor and six preceding EMA scales, trained causal regression",
                  train_episodes=96, test_episodes=96, burnin=192)
    (RUN/"raw_sensor_tracking_audit.json").write_text(json.dumps(report, indent=2))
    print(report)

