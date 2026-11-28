"""Offline, batch-one reference that visits only supported columns and live edges."""

import numpy as np
import torch

from clean_model import WIDTH


class SparseStep:
    def __init__(self, model):
        self.model = model
        self.initial = model.initial
        self.drive, self.mid, self.vote = (p.detach().numpy() for p in (model.drive, model.mid, model.vote))
        mask, weights = model.mask.numpy(), model.edge_weight.detach().numpy()
        self.edges = []
        for col in range(model.capacity):
            if mask[col].all():
                self.edges.append(weights[col])
            else:
                dest, src = mask[col].nonzero()
                self.edges.append((dest, src, weights[col, dest, src]))

    def __call__(self, obs, reset, state):
        model = self.model
        banks = obs[..., model.obs:].argmax(-1) if obs.shape[-1] > model.obs else None
        obs = obs[..., :model.obs]
        routes = model.routing(obs, banks)[0, 0].detach().numpy()
        h = np.zeros((model.capacity, WIDTH), np.float32) if bool(reset[0, 0]) else state[0][0].numpy().copy()
        raw = obs[0, 0].numpy()
        votes = np.zeros((model.capacity, model.actions + 1), dtype=np.float32)
        active = np.flatnonzero(routes > 0)
        for col in active:
            edges = self.edges[col]
            if isinstance(edges, tuple):
                dest, src, values = edges
                rec = np.bincount(dest, values * h[col, src], minlength=WIDTH).astype(np.float32)
            else:
                rec = edges @ h[col]
            drive, middle, vote = self.drive[col], self.mid[col], self.vote[col]
            h[col] = np.tanh(raw @ drive[:-1] + drive[-1] + rec)
            hidden = np.tanh(h[col] @ middle[:-1] + middle[-1])
            votes[col] = hidden @ vote[:-1] + vote[-1]
        out = torch.from_numpy((routes[active, None] * votes[active]).sum(0))[None, None]
        return out[..., :-1], out[..., -1], (torch.from_numpy(h)[None],)
