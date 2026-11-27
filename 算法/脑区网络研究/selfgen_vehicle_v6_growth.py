"""Grow masks using dormant-edge gradient energy without a function jump."""
import torch


@torch.no_grad()
def grow(model, optimizer, event, events=8):
    from selfgen_vehicle_v6_models import LOCAL_EDGES, LONG_EDGES

    result = []
    for p, mask, score, allowed, budget in (
        (model.local, model.local_mask, model.local_score, ~model.local_mask, LOCAL_EDGES),
        (model.long, model.long_mask, model.long_score, ~model.long_mask & model.allowed_long, LONG_EDGES),
    ):
        target = round(budget * (.25 + .75 * event / events))
        idx = score.masked_fill(~allowed, -torch.inf).flatten().topk(target-int(mask.sum())).indices
        mask.flatten().index_fill_(0, idx, True)
        p.flatten().index_fill_(0, idx, 0.)
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = optimizer.state.get(p, {}).get(key)
            if value is not None:
                value.flatten().index_fill_(0, idx, 0.)
        score.zero_()
        result.append(target)
    return result

