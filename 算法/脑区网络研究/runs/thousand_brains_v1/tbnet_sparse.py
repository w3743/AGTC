"""Batch-one CPU streaming path that visits only routed columns and live edges."""

import torch

from tbnet_model import WIDTH


def topology(model):
    cache = []
    for col in range(model.capacity):
        dest, slot = model.mask[col].nonzero(as_tuple=True)
        source = model.sources[col, dest, slot]
        cache.append((dest, slot, source))
    return cache


def step(model, obs, reset, state, diagnostics):
    x = obs[0, 0, :model.obs]
    banks = obs[..., model.obs:].argmax(-1) if obs.shape[-1] > model.obs else None
    choices = model.alive & (model.admit > 0)
    if banks is not None:
        choices = choices & ((model.bank == 0) | (model.bank == banks[0, 0]))
    ids = choices.nonzero().flatten()
    route_weights = model.route[ids]
    scores = route_weights[:, :-1] @ x.clamp(-3, 3) + route_weights[:, -1]
    scores = scores - 2.2 * (1 - model.admit[ids])
    from public_benchmark_models import entmax15
    padded = x.new_full((model.capacity,), -1e5)
    padded[ids] = scores
    route = entmax15(padded)
    indices = (route > 0).nonzero().flatten()

    h0, edge0, mem0, seen0, prev, scale, holds = state
    cut = reset[0, 0]
    h, edge, mem = (part[0] * ~cut for part in (h0, edge0, mem0))
    seen = seen0[0] & ~cut
    base = model.input_logit[indices, None]
    if not model.has_continuous:
        base = base.sigmoid()
    gain = torch.nn.functional.softplus(model.sensitivity[indices, None])
    threshold = model.threshold[indices, None].clamp_min(0)
    candidate, scale, holds, gamma = model.sensor(
        x[None], mem[indices, None], seen[indices, None, None], prev, scale, holds,
        cut.reshape(1, 1), base, gain, threshold)
    mem[indices] = candidate[:, 0]

    cache = getattr(model, "_sparse_cache", None)
    if cache is None:
        cache = model._sparse_cache = topology(model)
    votes = x.new_zeros(model.capacity, model.actions + 1)
    for col in indices.tolist():
        dst, slot, src = cache[col]
        old = edge[col, dst, slot]
        if model.variant == "NoEdgeMem":
            updated = h[col, src]
        else:
            retention = model.edge_logit[col, dst, slot].sigmoid()
            updated = retention * old + (1 - retention) * h[col, src]
        edge[col, dst, slot] = updated
        recurrent = x.new_zeros(WIDTH)
        recurrent.index_add_(0, dst, updated * model.edge_weight[col, dst, slot])
        drive, mid, vote = model.drive[col], model.mid[col], model.vote[col]
        h[col] = ((mem[col] @ drive[:-1]) + drive[-1] + recurrent).tanh()
        features = ((h[col] @ mid[:-1]) + mid[-1]).tanh()
        votes[col] = features @ vote[:-1] + vote[-1]
    seen[indices] = True
    out = (route.unsqueeze(-1) * votes).sum(0)[None, None]
    state = (h[None], edge[None], mem[None], seen[None], x[None].clone(), scale, holds)
    if diagnostics:
        retention = x.new_zeros(model.capacity, 1, model.obs)
        retention[indices] = gamma
        return out[..., :-1], out[..., -1], state, (route[None, None], retention)
    return out[..., :-1], out[..., -1], state
