"""Training-time routing losses and an exportable steady-state FreeTopo bias."""

import math

import torch
from torch import nn
from torch.nn import functional as F

import selfgen_vehicle_env as env
from selfgen_vehicle_model import (
    CausalTransformer, StableMamba, _bounded_carry, _feedback, _recurrent_rms, _rms,
)
from selfgen_vehicle_v2_model import DevGrow, make_model as make_v2


MODELS = ("devgrow_mi_freetopo", "static_freetopo", "mamba_stable", "causal_transformer")


class RoutedFreeTopo(DevGrow):
    def __init__(self, seed, develop):
        super().__init__(obs_dim=env.OBS_DIM, group_sizes=env.OBS_GROUPS, modules=32,
                         width=96, k=5, growth_seed=70_513 + seed)
        self.develop = develop
        self.dynamic = develop
        if not develop:
            # Same initialized weights and final budgets as the balanced v2 static model.
            original = make_v2("static_freetopo", seed)
            self.load_state_dict(original.state_dict())
        self.register_buffer("ema_usage", torch.full((self.M,), self.k / self.M))
        self.register_buffer("routing_offset", torch.zeros(self.M), persistent=False)
        self.gamma = 0.8

    @torch.no_grad()
    def update_usage(self, usage):
        self.ema_usage.lerp_(usage, 0.06)

    def effective_bias(self):
        return self.route_b - self.gamma * (self.ema_usage - self.k / self.M) + self.routing_offset

    def _step(self, obs, state, slow_weights, freeze_mask):
        # Keep the v1 inference equations and original top-k lesion semantics.
        h, fwp, prediction = state
        hidden, base = slow_weights
        effective_obs = _feedback(obs, prediction, scale=0.1)
        norm_h = _recurrent_rms(h, self.training)
        allowed = (torch.ones_like(h[..., 0], dtype=torch.bool) if freeze_mask is None
                   else ~freeze_mask.expand_as(h[..., 0]))
        score = (norm_h * self.route_w).sum(-1) + F.linear(
            effective_obs, self.route_input, self.effective_bias())
        chosen = score.topk(self.k, dim=-1).indices
        active = torch.zeros_like(allowed).scatter(1, chosen, True) & allowed
        route = active.to(h.dtype)
        if self.training:
            probabilities = score.masked_fill(~allowed, torch.finfo(score.dtype).min).softmax(-1)
            relaxed = (self.k * probabilities).clamp(max=1) * allowed
            route = route + 0.25 * (relaxed - relaxed.detach())

        group_route = (torch.einsum("bmh,mgh->bmg", norm_h, self.group_w) + self.group_b).softmax(-1)
        routed_input = effective_obs.unsqueeze(1) * group_route.index_select(-1, self.obs_group) * self.groups
        sensory = torch.bmm(routed_input.transpose(0, 1), self.w_in.transpose(-1, -2)).transpose(0, 1)
        recurrent = torch.bmm(norm_h.transpose(0, 1), hidden.transpose(-1, -2)).transpose(0, 1)
        query, key = self.q(norm_h), self.k_proj(norm_h)
        edges = base * torch.tanh(1 + (query @ key.transpose(-1, -2)) / math.sqrt(self.rank))
        edges = edges * allowed.unsqueeze(1)
        message = (edges @ norm_h) / (1 + edges.abs().sum(-1, keepdim=True))

        pre = _rms(sensory + recurrent + message + self.b).unflatten(-1, (-1, self.block_size))
        fast = (fwp @ pre.unsqueeze(-1)).squeeze(-1)
        candidate = (pre + fast).tanh()
        next_h = h + route.unsqueeze(-1) * self.tau.sigmoid() * (candidate.flatten(-2) - h)
        correction = (candidate - fast).unsqueeze(-1) * pre.unsqueeze(-2)
        next_fwp = (0.99 * fwp + (0.04 / self.block_size) * correction).clamp(-2, 2)
        next_fwp = torch.where(active[..., None, None, None], next_fwp, fwp)

        logits = torch.einsum("bmh,emh->bem", next_h, self.read_w) + self.read_b
        masked_logits = logits.masked_fill(~active.unsqueeze(1), torch.finfo(logits.dtype).min)
        readout = masked_logits.softmax(-1) * active.unsqueeze(1)
        pooled = readout @ next_h
        output = self._outputs(*pooled.unbind(dim=1))
        output.update(route=route, group_route=group_route, readout=readout)
        if self.training:
            output["route_probabilities"] = probabilities
            if torch.is_grad_enabled():
                next_h, next_fwp = next_h.view_as(next_h), next_fwp.view_as(next_fwp)
                next_h.register_hook(_bounded_carry)
                next_fwp.register_hook(_bounded_carry)
        return output, (next_h, next_fwp, output["pred_obs"])


def make_model(name, seed):
    if name in MODELS[:2]:
        torch.manual_seed(9301 + seed)
        return RoutedFreeTopo(seed, develop=name == MODELS[0])
    if name in MODELS[2:]:
        return make_v2(name, seed)
    raise ValueError(name)


def recurrent_features(model, state):
    if isinstance(model, RoutedFreeTopo):
        return state[0].flatten(1)
    if isinstance(model, StableMamba):
        # Normalize once after concatenating the selective recurrent states.
        return torch.cat([ssm.flatten(1) for _, ssm in state[1:]], dim=-1)
    if isinstance(model, CausalTransformer):
        # Current values at all layers include progressively contextualized tokens.
        return torch.cat([value[:, :, -1].flatten(1) for _, value in state[1:]], dim=-1)
    raise TypeError(type(model))


def make_probe(model):
    features = recurrent_features(model, model.initial_state(1))
    return nn.Linear(features.shape[-1], 4, device=features.device)


def probe_logits(model, probe, state):
    return probe(_rms(recurrent_features(model, state)))


def export_state(model):
    state = dict(model.state_dict())
    if isinstance(model, RoutedFreeTopo):
        state.pop("ema_usage")
        state["route_b"] = model.effective_bias().detach()
    return state


def routing_loss(probabilities, conditional, marginal):
    log_p = probabilities.clamp_min(1e-12).log()
    mean = probabilities.mean(dim=0)
    h_cond = -(probabilities * log_p).sum(-1).mean()
    h_marg = -(mean * mean.clamp_min(1e-12).log()).sum()
    return conditional * h_cond - marginal * h_marg
