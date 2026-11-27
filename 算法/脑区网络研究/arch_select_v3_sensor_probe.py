"""Development diagnostics for the fixed sensor filter, with no model fitting."""
import numpy as np

from arch_select_v3_front import PAYLOAD, candidate_features, clean
from arch_select_v3_tasks import BLOCKS, MIX, generate


def probe(ood):
    data = generate(77812, 192, 513, ood=ood, anchor=True)
    x = data.x.copy()
    valid = np.abs(x) < 3.25
    valid[:, 1:] &= x[:, 1:] != x[:, :-1]
    x = np.where(valid, x, 0)
    z = x @ MIX.T
    row = np.arange(len(x))
    print("OOD", ood, "anchor key/value", (z[:, 0, :8].argmax(1) == data.key[:, 0]).mean(),
          (z[:, 0, 8:24].argmax(1) == data.y[:, 0, :16].argmax(1)).mean(), flush=True)
    est_key = z[..., :8].argmax(-1)
    key = z[..., :8].max(-1)
    # Project the key estimate off the surviving channels before decoding the value.
    key_vector = MIX[est_key] * valid
    amplitude = key / np.maximum(.2, (key_vector**2).sum(-1))
    z = (x - amplitude[..., None] * key_vector) @ MIX.T
    payload = z[..., 8:24]
    peak = payload.max(-1)
    residual = (payload**2).sum(-1) - peak**2
    concentration = peak / np.sqrt(.25 + residual)
    target = data.y[..., :16].argmax(-1)
    value = payload.argmax(-1)
    print("post key removal", ((value[:, 0] == target[:, 0]) &
          (est_key[:, 0] == data.key[:, 0])).mean(), flush=True)
    missing = (~valid).sum(-1)
    quality = .35 * peak + .65 * 1.4 * concentration + .4 * key - .10 * missing
    print("query key", (est_key[:, -1] == data.key[:, -1]).mean(), flush=True)
    for q in (0.5, .9, 1.3, 1.7, 2.1):
        hit = quality > q
        for bonus in (.15, .35, .6, .9):
            memory = np.full((len(x), 8), -1)
            stored = np.full((len(x), 8), -100.)
            fault = np.zeros(len(x))
            correct = []
            for t in range(x.shape[1]):
                fault = .92 * fault + .08 * missing[:, t]
                risk = np.clip((fault - .15) / 1.5, 0, 1)
                required = risk * (stored[row, est_key[:, t]] + bonus) + (1-risk) * 2.4
                required = np.where(stored[row, est_key[:, t]] < -10, q, required)
                select = hit[:, t] & (quality[:, t] > required)
                i = row[select]
                j = est_key[i, t]
                memory[i, j] = value[i, t]
                stored[i, j] = quality[i, t]
                correct.append(memory[row, est_key[:, t]] == target[:, t])
            correct = np.stack(correct, axis=1)
            print(q, bonus, round(float(hit[~data.write].mean()), 4),
                  round(float(hit[data.write].mean()), 3),
                  round(float(correct[:, -1].mean()), 3),
                  round(float(correct[data.score].mean()), 3), flush=True)


def prototypes():
    for seed in (45059, 45101, 45102):
        data = generate(seed, 1, sum(b[1] for b in BLOCKS), live=True)
        z, _, _ = candidate_features(*clean(data.x))
        p = z[0, :, 8:24][:, np.argsort(PAYLOAD)]
        e = (p*p).sum(-1)
        for option in range(3):
            if option==0:
                v = p
            elif option==1:
                v = np.maximum(0, p-.35)**2
            else:
                v = np.maximum(0, p-.50)**2
                v[p.max(-1)<1.4] = 0
            cross = np.stack([(v*np.roll(v, lag, axis=1)).sum(-1)/(.05+(v*v).sum(-1))
                              for lag in range(1, 9)], axis=-1)
            offset = 0
            print(seed, option, "global energy", e.mean(), flush=True)
            nominal = cross[:1200].mean(0)
            for name, width, *_ in BLOCKS:
                a = cross[offset:offset+width]
                m = a[:width//256*256].reshape(-1, 256, 8).mean(1)
                print(name, np.round(a.mean(0), 3).tolist(),
                      np.round(np.linalg.norm(m-nominal, axis=1), 3).tolist(), flush=True)
                offset += width


if __name__ == "__main__":
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="prototype":
        prototypes()
    else:
        for condition in (False, True):
            probe(condition)
