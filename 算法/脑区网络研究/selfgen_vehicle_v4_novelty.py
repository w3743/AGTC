"""Raw-sensor novelty triggers and a protected reserve route for online adaptation."""

import math

import torch
from torch.nn import functional as F

import selfgen_vehicle_env as env
from selfgen_vehicle_model import _bounded_carry, _feedback, _recurrent_rms, _rms
from selfgen_vehicle_v4_model import VehicleFreeTopo


def strong_fault(obs):
    left, right = (obs[:, i] * env.MAX_SPEED for i in (32, 33))
    omega = 4 * obs[:, 34]
    speed = (0.78 + 0.21 * obs[:, 38] - obs[:, 39]) / 0.025
    ground_lr = speed - 0.5 * env.TRACK_GAUGE_M * omega
    ground_rr = speed + 0.5 * env.TRACK_GAUGE_M * omega
    valid = (left > 0.24) & (right > 0.24) & (ground_rr > 0.14) & (omega.abs() < 3.98)
    return valid & (right * ground_lr < 0.51 * left * ground_rr)


def new_command(obs, tick):
    # This detector uses the repeated red/blue command glyph after the start.
    pixels = obs[:, :24].unflatten(-1, (6, 4))[:, 2:4]
    red, green, blue, _ = pixels.unbind(-1)
    chroma = torch.maximum(red, blue) - green
    return (tick >= 64) & ((chroma > 0.43) & (torch.minimum(red, blue) < 0.34)).all(-1)


class NoveltyFreeTopo(VehicleFreeTopo):
    """Keep one old route slot while opening K−1 slots for low-usage columns."""

    def __init__(self, seed, shape, mode, reserve):
        super().__init__(seed, True, shape)
        if mode not in {"fault", "rule"} or not self.k - 1 <= len(reserve) < self.M:
            raise ValueError("Novel routes need a supported shift and enough reserve columns")
        self.mode = mode
        mask = torch.zeros(self.M, dtype=torch.bool)
        mask[reserve] = True
        self.register_buffer("reserve", mask, persistent=False)

    def initial_state(self, batch_size, device=None, dtype=None):
        h, fast, prediction = super().initial_state(batch_size, device, dtype)
        return h, fast, prediction, h.new_zeros(batch_size, dtype=torch.bool), h.new_zeros((), dtype=torch.long)

    def _step(self, obs, state, slow_weights, freeze_mask):
        h, fwp, prediction, changed, tick = state
        hidden, base = slow_weights
        changed = changed | (strong_fault(obs) if self.mode == "fault" else new_command(obs, tick))
        effective_obs = _feedback(obs, prediction, scale=0.1)
        norm_h = _recurrent_rms(h, self.training)
        score = (norm_h * self.route_w).sum(-1) + F.linear(effective_obs, self.route_input, self.effective_bias())
        allowed = torch.ones_like(score, dtype=torch.bool) if freeze_mask is None else ~freeze_mask.expand_as(score)
        smallest = torch.finfo(score.dtype).min

        def choose(scores, count):
            return torch.zeros_like(allowed).scatter(1, scores.topk(count, dim=-1).indices, True)

        reserve_score = score.masked_fill(~self.reserve | ~allowed, smallest)
        old_score = score.masked_fill(self.reserve | ~allowed, smallest)
        preferred = choose(reserve_score, self.k - 1) | choose(old_score, 1)
        active = torch.where(changed[:, None], preferred, choose(score, self.k)) & allowed
        route = active.to(h.dtype)
        if self.training:
            normal = score.masked_fill(~allowed, smallest).softmax(-1)
            branch = ((self.k - 1) * reserve_score.softmax(-1) + old_score.softmax(-1)) / self.k
            probabilities = torch.where(changed[:, None], branch, normal)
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
        updated = (0.99 * fwp + (0.04 / self.block_size) * correction).clamp(-2, 2)
        next_fwp = torch.where(active[..., None, None, None], updated, fwp)
        logits = torch.einsum("bmh,emh->bem", next_h, self.read_w) + self.read_b
        readout = logits.masked_fill(~active.unsqueeze(1), smallest).softmax(-1) * active.unsqueeze(1)
        output = self._outputs(*(readout @ next_h).unbind(dim=1))
        output.update(route=route, group_route=group_route, readout=readout)
        if self.training:
            output["route_probabilities"] = probabilities
            if torch.is_grad_enabled():
                next_h, next_fwp = next_h.view_as(next_h), next_fwp.view_as(next_fwp)
                next_h.register_hook(_bounded_carry)
                next_fwp.register_hook(_bounded_carry)
        return output, (next_h, next_fwp, output["pred_obs"], changed, tick + 1)
