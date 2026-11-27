"""Offline sparse event memory with input-only routing and an explicit edge cap."""

import hashlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path

V2 = Path(__file__).resolve().parent.parent / "selfgen_memory_v2"
if not V2.is_dir():
    V2 = V2.with_name("selfgen_memory_v2_20261127")
sys.path.insert(0, str(V2))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from selfgen_memory_v2_core import (
    CLASSES, EVENT, FEATURES, N_STREAMS, RULE, VALID, Microcolumns,
    build as build_v2, domain_seed, freeze_exact, scan,
)

MAX_MACS = 8304
MODULES = 16
TEMPERATURE = .22
WRITE_SCAN_BLOCK = 4
TRAIN_HASHES = (
    "448af36e209c4eccee0205141db53b669feb2b85cfe9248233c39b4b92723e87",
    "9e21d0a06432e82fb767244d7486791a81bc3da4e0829c11794c0d01fe7febb3",
    "540fab49d9862fa3f7e6f12150088da1593d06b17c70d885bbc45bbeb35dc710",
)
ADAPT_HASHES = (
    "cbab90c94e1e4c3d3701c7b60793f0609ed9fb21b921413c0e030e88586f6b88",
    "ad004b828da5350beac8c55e897b8851463daf6985c7e88c4820438a9c4468ff",
    "6d6620f86377ff57410f1bedf68a3d90938b5986ce0a0371d5dc22fc3627965e",
)
V2_FILES = {
    "core": "154a3e3d190ff9735109031154dadf2b816143fca8d74316045014e739fdd363",
    "study": "2dead37ca76da698dcd1f341cf470e8cf1019214b3ac0e7580c25b5b9447f5e0",
    "audit": "765effef741eb21b95eeebfa1b563cfe1d93dd07765691cc0700f026d6e291f9",
}


def verify_v2():
    for part, expected in V2_FILES.items():
        path = V2 / f"selfgen_memory_v2_{part}.py"
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"v2 source differs from the paired protocol: {path}")
    return V2_FILES


@dataclass(frozen=True)
class Shape:
    k: int
    width: int
    internal_degree: int
    objective: str = "mi"


SHAPES = {
    "shared_unbalanced_k5": Shape(5, 20, 4, "none"),
    "naive_balance": Shape(5, 20, 4, "local"),
    "mi_homeo_k5": Shape(5, 20, 4),
    "mi_homeo_k3_pilot": Shape(3, 32, 8),
    "mi_homeo_k2_wide": Shape(2, 40, 24),
    "mi_homeo_k2_d48_pilot": Shape(2, 48, 8),
}
BASELINES = {"v2_collapse_base": "devgrow_ondemand", "mamba_matched": "mamba_matched"}
PILOT_ARMS = ("v2_collapse_base", "shared_unbalanced_k5", "naive_balance",
              "mi_homeo_k5", "mi_homeo_k3_pilot", "mi_homeo_k2_wide",
              "mi_homeo_k2_d48_pilot", "mamba_matched")
FORMAL_ARMS = ("v2_collapse_base", "naive_balance", "mi_homeo_k5",
               "mi_homeo_k2_wide", "mamba_matched", "shared_unbalanced_k5")


def entropy(prob):
    return -(prob * prob.clamp_min(1e-12).log()).sum(-1)


def inclusion_distribution(scores, route, temperature=TEMPERATURE):
    """Mean of the K soft categorical choices, excluding earlier hard winners."""
    remaining = torch.ones_like(scores, dtype=torch.bool)
    logits = scores / temperature
    choices = []
    for rank in route.unbind(-1):
        choices.append(logits.masked_fill(~remaining, -torch.inf).softmax(-1))
        remaining = remaining.scatter(-1, rank.unsqueeze(-1), False)
    return torch.stack(choices).mean(0)


def routing_entropies(prob, valid):
    valid = valid.to(prob.dtype)
    count = valid.sum().clamp_min(1)
    conditional = (entropy(prob) * valid).sum() / count
    marginal = entropy((prob * valid.unsqueeze(-1)).sum((0, 1)) / count)
    return conditional, marginal


def write_scan(keep, drive, updates):
    # The v2 within-block scan divides by cumulative retention. The stronger
    # v3 gate can approach 0.995, so limit the block product to four factors.
    return freeze_exact(scan(keep, drive, block=WRITE_SCAN_BLOCK), updates)


class EventColumns(Microcolumns):
    """Shared v3 writer. Its three K=5 arms differ only in routing objectives."""

    def __init__(self, arm, seed):
        nn.Module.__init__(self)
        self.arm, self.shape = arm, SHAPES[arm]
        self.modules_count = m = MODULES
        self.k, self.width = k, d = self.shape.k, self.shape.width
        self.project = nn.Parameter(torch.randn(m, FEATURES, 2 * d) * .12)
        self.offset = nn.Parameter(torch.zeros(m, 2 * d))
        self.internal = nn.Parameter(torch.randn(m, d, d) * .12)
        self.cross = nn.Parameter(torch.randn(m, m) * .12)
        self.norm = nn.Parameter(torch.ones(m, d))
        self.decoder = nn.Parameter(torch.randn(m, N_STREAMS, d, CLASSES) * .05)
        self.rule_decoder = nn.Parameter(torch.zeros_like(self.decoder))
        self.route_id = nn.Parameter(torch.randn(N_STREAMS, m) * .16)
        self.route_residual = nn.Parameter(torch.randn(N_STREAMS, m) * .08)
        self.rule_bias = nn.Parameter(torch.zeros(N_STREAMS, m))
        self.register_buffer("dropped", torch.zeros(m, dtype=torch.bool))
        self.register_buffer("ema_usage", torch.full((m,), k / m))
        self.register_buffer("rule_plastic", torch.ones(m, dtype=torch.bool))
        self.register_buffer("legal_internal", torch.ones_like(self.internal, dtype=torch.bool))
        self.register_buffer("legal_cross", ~torch.eye(m, dtype=torch.bool))
        self.initial_degrees = {"internal": self.shape.internal_degree // 4, "cross": 1}
        # Using separate pool caps yields a deterministic upper bound even if all
        # selected destinations are the most expensive ones simultaneously.
        self.caps = {"cross": 6, "internal": (MAX_MACS - self.fixed_cost()) // k - 6 * d}
        rng = torch.Generator().manual_seed(domain_seed("v3_mask", seed))
        for name, weight, _, legal in self._initial_pools():
            order = torch.rand(legal.shape, generator=rng).masked_fill_(~legal, 2).argsort(-1)
            first = torch.zeros_like(legal).scatter_(-1, order[..., :self.initial_degrees[name]], True)
            self.register_buffer("mask_" + name, first)
            with torch.no_grad():
                weight.masked_fill_(~first, 0)
        self.homeo = 0.
        self.use_rule_context = False

    def _initial_pools(self):
        return [(name, getattr(self, name), None, getattr(self, "legal_" + name))
                for name in ("internal", "cross")]

    def fixed_cost(self):
        return N_STREAMS * self.modules_count + self.k * FEATURES * 2 * self.width

    def cost(self):
        return self.fixed_cost() + self.k * self.width * (self.shape.internal_degree + 4)

    def upper_bound(self):
        return self.fixed_cost() + self.k * (self.caps["internal"] + self.width * self.caps["cross"])

    def cost_for(self, route):
        edges = self.mask_internal.sum((1, 2)) + self.width * self.mask_cross.sum(1)
        return self.fixed_cost() + edges[route].sum(-1)

    def rank_score(self):
        return self.mask_internal.sum((1, 2)) / self.width + self.mask_cross.sum(1)

    def set_progress(self, step, steps):
        if self.shape.objective == "mi":
            self.homeo = .8 * min(1., max(0., 2. - 4. * step / steps))

    def score_routes(self, sensor, query):
        observed = sensor[..., EVENT]
        stream = observed.argmax(-1)
        residual = observed - F.one_hot(stream, N_STREAMS)
        raw = self.route_id[stream] + residual @ self.route_residual
        if self.use_rule_context:
            early_rule = query[:, 0, RULE, None, None] > .5
            raw = raw + early_rule * self.rule_bias[stream]
            raw = raw.masked_fill(early_rule & ~self.rule_plastic, -1e4)
        return raw

    def routing(self, sensor, query):
        scores = self.score_routes(sensor, query)
        valid = sensor[..., VALID] == 1
        if self.training and self.homeo:
            scores = scores - self.homeo * (self.ema_usage - self.k / self.modules_count)
        route = scores.topk(self.k).indices
        if self.training and self.homeo:
            with torch.no_grad():
                usage = scores.new_zeros(self.modules_count).scatter_add_(
                    0, route.flatten(), valid.unsqueeze(-1).expand_as(route).flatten().to(scores.dtype))
                self.ema_usage.lerp_(usage / valid.sum().clamp_min(1), .05)
        selected = scores.softmax(-1).gather(-1, route)
        weight = 1 + self.k * (selected - selected.detach())
        return route, weight, scores

    def aux(self, scores, route, valid):
        if self.shape.objective == "none":
            return scores.new_zeros(())
        if self.shape.objective == "local":
            conditional, _ = routing_entropies((scores / TEMPERATURE).softmax(-1), valid)
            return -.65 * conditional
        conditional, marginal = routing_entropies(inclusion_distribution(scores, route), valid)
        return .65 * (conditional - marginal)

    def memory(self, sensor, query, probe):
        route, weight, scores = self.routing(sensor, query)
        d = self.width
        index = route.unsqueeze(-1).expand(-1, -1, -1, d)
        projection = torch.einsum("btf,btkfd->btkd", sensor, self.project[route])
        value, gate = (projection + self.offset[route]).chunk(2, -1)
        # The observed bus validity bit controls writes. Learned per-unit gates
        # can retain old contents or overwrite them on noisy valid events.
        active = (sensor[..., VALID, None] == 1) & ~self.dropped[route]
        alpha = .995 * (2.5 * gate + 1.4).sigmoid() * active.unsqueeze(-1)
        state_shape = (*sensor.shape[:2], self.modules_count, d)
        updates = torch.zeros(state_shape[:-1], dtype=torch.bool, device=sensor.device).scatter(2, route, active)
        write = sensor.new_zeros(state_shape).scatter(2, index, alpha)
        local_drive = sensor.new_zeros(state_shape).scatter(2, index, alpha * value.tanh())
        local = write_scan(1 - write, local_drive, updates)
        prior = F.pad(local[:, :-1], (0, 0, 0, 0, 1, 0))
        normalized = prior * (prior.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * self.norm
        normalized = normalized.masked_fill(self.dropped.view(1, 1, -1, 1), 0)
        own = normalized.gather(2, index)
        inside = self.masked(self.internal, self.mask_internal, probe)[route]
        cross = self.masked(self.cross, self.mask_cross, probe)[route]
        residual = (inside @ own.unsqueeze(-1)).squeeze(-1) + cross @ normalized
        candidate = (value + .45 * residual).tanh() * weight.unsqueeze(-1)
        drive = sensor.new_zeros(state_shape).scatter(2, index, alpha * candidate)
        state = write_scan(1 - write, drive, updates)
        return state, route, scores

    def forward(self, sensor, query, *, probe=False, details=False):
        state, route, scores = self.memory(sensor, query, probe)
        asks = query[..., EVENT].argmax(-1)
        read = self.decoder.transpose(0, 1)[asks]
        read = read + query[..., RULE, None, None, None] * self.rule_decoder.transpose(0, 1)[asks]
        logits = torch.einsum("bmd,bqmdc->bqc", state[:, -1], read) / math.sqrt(self.modules_count)
        if details:
            return logits, route, self.aux(scores, route, sensor[..., VALID] == 1)
        return logits

    @torch.no_grad()
    def grow(self, goals, grads, optimizer, plastic=None):
        added = {}
        for name, weight, mask, legal in self.pools():
            m = len(mask)
            active = mask.reshape(m, -1)
            available = (legal & ~mask).reshape(m, -1)
            if plastic is not None:
                scope = plastic[:, None, None] if name == "internal" else plastic[:, None] & plastic[None, :]
                available &= scope.expand_as(mask).reshape(m, -1)
            score = grads[name].abs().reshape(m, -1).masked_fill(~available, -torch.inf)
            room = self.caps[name] - active.sum(1)
            order = score.argsort(-1, descending=True)
            rank = torch.empty_like(order).scatter_(1, order, torch.arange(order.shape[1], device=order.device).expand_as(order))
            score.masked_fill_(rank >= room[:, None], -torch.inf)
            amount = goals[name] - int(mask.sum())
            if not 0 <= amount <= int(score.isfinite().sum()):
                raise ValueError(f"Unattainable {name} target {goals[name]}")
            selected = score.flatten().topk(amount).indices
            mask.flatten()[selected] = True
            weight.flatten()[selected] = 0
            for key in ("exp_avg", "exp_avg_sq"):
                if key in optimizer.state.get(weight, {}):
                    optimizer.state[weight][key].flatten()[selected] = 0
            added[name] = amount
        return added


def build(arm, seed):
    if arm in BASELINES:
        return build_v2(BASELINES[arm], seed)
    torch.manual_seed(domain_seed("weights", seed))
    return EventColumns(arm, seed)


def route_statistics(counts):
    counts = np.asarray(counts, dtype=np.float64)
    if counts.sum() == 0:
        raise ValueError("Route statistics require valid frames")
    joint = counts / counts.sum()
    rows, cols = joint.sum(1), joint.sum(0)

    def bits(x):
        return -np.sum(x * np.log2(np.maximum(x, 1e-30)))

    marginal = bits(cols)
    conditional = bits(joint) - bits(rows)
    return dict(marginal_bits=float(marginal), conditional_stream_bits=float(conditional),
                mi_stream_bits=float(marginal - conditional),
                top4_share=float(np.sort(cols)[-4:].sum()), used_columns=int((cols > 0).sum()),
                effective_columns=float(2 ** marginal))
