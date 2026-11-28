"""Batch-one reference executing supported columns and live recurrence edges."""

import numpy as np
import torch
from torch.nn import functional as F

from v2_model import PROFILE, WIDTH


def rms(x, eps):
    return x * np.reciprocal(np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + eps))


def silu(x):
    return x / (1. + np.exp(-x))


class SparseStep:
    def __init__(self, model):
        self.model = model
        self.initial = model.initial
        self.drive, self.mid, self.vote = (p.detach().numpy() for p in (model.drive, model.mid, model.vote))
        mask, weight = model.mask.numpy(), model.edge_weight.detach().numpy()
        self.edge = []
        for i in range(model.limit):
            if mask[i].all():
                self.edge.append((None, weight[i]))
            else:
                src = mask[i].nonzero()[1].reshape(mask.shape[1], -1)
                self.edge.append((src, np.take_along_axis(weight[i], src, axis=1)))

    def __call__(self, obs, reset, state):
        model = self.model
        banks = obs[..., model.obs].long() if obs.shape[-1] > model.obs else None
        obs = obs[..., :model.obs]
        stem = F.silu(model.stem(obs))
        probs = model.routing(stem, banks)[0, 0].numpy()
        h = np.zeros_like(state[0][0].numpy()) if bool(reset[0, 0]) else state[0][0].numpy().copy()
        x = stem[0, 0].numpy()
        cols = np.flatnonzero(probs > 0)
        for i in cols:
            src, w = self.edge[i]
            pre = x @ self.drive[i, :-1] + self.drive[i, -1]
            old = h[i]
            normalized = rms(old, model.recurrent_eps)
            rec = w @ normalized if src is None else (w * normalized[src]).sum(1)
            r, z, n = np.split(pre, 3)
            rr, rz, rn = np.split(rec, 3)
            candidate = np.tanh(n + rn / (1. + np.exp(-(r + rr))))
            h[i] = old + (candidate - old) / (1. + np.exp(-(z + rz)))
        consensus = rms((probs[cols, None] * h[cols]).sum(0), .1)
        weighted = np.zeros(model.actions + 1, np.float32)
        for i in cols:
            local = rms(h[i], .1)
            joined = np.concatenate((local, consensus - local))
            middle = joined @ self.mid[i, :-1] + self.mid[i, -1]
            v = np.tanh(middle) if PROFILE == "e" else silu(middle)
            weighted += probs[i] * (v @ self.vote[i, :-1] + self.vote[i, -1])
        weighted[-1] = (.35 if PROFILE == "f" else .75) * np.tanh(weighted[-1])
        if PROFILE == "b":
            shared = model.anchor[0](obs) + model.consensus_in(torch.from_numpy(consensus)[None, None])
            anchor = model.anchor[1:](shared)
        else:
            anchor = model.anchor(obs)
        output = anchor + torch.from_numpy(weighted)[None, None]
        return output[..., :-1], output[..., -1], (torch.from_numpy(h)[None],)
