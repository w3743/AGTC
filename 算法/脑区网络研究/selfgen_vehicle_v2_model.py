"""Grow-only support for the unchanged v1 FreeTopo forward and native ABI."""

import torch

import selfgen_vehicle_env as env
from selfgen_vehicle_model import FreeTopo, _masked_weight, build_model


MODELS = ("devgrow_freetopo", "static_freetopo", "mamba_stable", "causal_transformer")


class DevGrow(FreeTopo):
    def __init__(self, *, random_growth=False, growth_seed=0, **kwargs):
        super().__init__(**kwargs, dynamic=True)
        self.random_growth = random_growth
        self.growth_seed = growth_seed
        self.growing = False
        self.register_buffer("hidden_score", torch.zeros_like(self.w_h), persistent=False)
        self.register_buffer("white_score", torch.zeros_like(self.a_base), persistent=False)
        with torch.no_grad():
            generator = torch.Generator().manual_seed(growth_seed)
            for mask, budget, weight in (
                (self.hidden_mask, self.hidden_budget, self.w_h),
                (self.adjacency_mask, self.adjacency_budget, self.a_base),
            ):
                rows = mask.reshape(-1, mask.shape[-1])
                start = round(budget * 0.275)
                if start < len(rows):
                    raise ValueError("Initial budget cannot cover every receiver")
                count = torch.full((len(rows),), start // len(rows))
                count[torch.randperm(len(rows), generator=generator)[:start % len(rows)]] += 1
                order = torch.rand(rows.shape, generator=generator).masked_fill(~rows, 2).argsort(-1)
                rows.copy_(torch.zeros_like(rows).scatter_(
                    -1, order, torch.arange(rows.shape[-1]) < count[:, None]
                ))
                weight.masked_fill_(~mask, 0)

    def _slow_weights(self, wiring):
        if wiring is not None or not (self.dynamic and self.training):
            return super()._slow_weights(wiring)
        hidden = _masked_weight(self.w_h, self.hidden_mask, True)
        live = (self.a_base + self._low_rank_a()) * self.adjacency_mask
        probe = (self.a_base - self.a_base.detach()) * ~self.adjacency_mask
        return hidden, live + probe

    @torch.no_grad()
    def collect_gradients(self):
        for weight, mask, score in (
            (self.w_h, self.hidden_mask, self.hidden_score),
            (self.a_base, self.adjacency_mask, self.white_score),
        ):
            if self.growing:
                score.addcmul_(weight.grad, weight.grad)
            weight.grad.masked_fill_(~mask, 0)

    @torch.no_grad()
    def grow(self, optimizer, event, events):
        counts = {}
        for name, mask, weight, score, budget, allowed in (
            ("hidden", self.hidden_mask, self.w_h, self.hidden_score, self.hidden_budget, None),
            ("white", self.adjacency_mask, self.a_base, self.white_score, self.adjacency_budget,
             self.adjacency_allowed),
        ):
            target = round(budget * (0.275 + 0.725 * event / events))
            count = target - int(mask.sum())
            dormant = ~mask if allowed is None else ~mask & allowed
            if self.random_growth:
                rng = torch.Generator(device=mask.device).manual_seed(self.growth_seed + event * 13)
                score.copy_(torch.rand(score.shape, device=score.device, generator=rng))
            chosen = score.masked_fill(~dormant, -torch.inf).flatten().topk(count).indices
            mask.flatten().index_fill_(0, chosen, True)
            values = weight.flatten()
            if name == "white":
                # The effective signed edge includes the shared low-rank term.
                values.index_copy_(0, chosen, -self._low_rank_a().flatten()[chosen])
            else:
                values.index_fill_(0, chosen, 0)
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                moment = optimizer.state.get(weight, {}).get(key)
                if moment is not None:
                    moment.flatten().index_fill_(0, chosen, 0)
            score.zero_()
            counts[name] = {"added": count, "total": target}
        return counts


def make_model(name, seed):
    torch.manual_seed(9301 + seed)
    if name in ("devgrow_freetopo", "random_freetopo"):
        return DevGrow(
            obs_dim=env.OBS_DIM, group_sizes=env.OBS_GROUPS, modules=32, width=96, k=5,
            random_growth=name == "random_freetopo", growth_seed=70513 + seed
        )
    options = {"modules": 32, "width": 96, "k": 5} if name == "static_freetopo" else {}
    return build_model(name, env.OBS_DIM, group_sizes=env.OBS_GROUPS, **options)
