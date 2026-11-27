"""Protected K=2 memory banks, blind dispatch, and per-prefix MAC accounting."""

import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from selfgen_memory_v5_baselines import GatedMamba, Mamba, Transformer, scan
from selfgen_memory_v5_data import CLASSES, FEATURES, STREAMS, seed_for

K, D, LANES, MACS = 2, 40, 16, 7884
PROTOTYPES, AXES = 12, 7
BASE_MACS = FEATURES + 2 * FEATURES + 2 * FEATURES + 4 + LANES * 2 * FEATURES
STATE_MACS = 3 * D
DISPATCH_MACS = {"none": 0, "residual": FEATURES * PROTOTYPES, "residual7": FEATURES * AXES, "cov": FEATURES * AXES}
ARMS = {
    "mamba": Mamba, "gated_mamba": GatedMamba, "transformer": Transformer,
}


def previous(x):
    return F.pad(x[:, :-1], (0, 0, 1, 0))


def inner_edges(mode):
    return (MACS - BASE_MACS - DISPATCH_MACS[mode]) // K - FEATURES * (2 * D) - STATE_MACS


def entropy(prob):
    return -(prob * prob.clamp_min(1e-12).log()).sum(-1)


def route_penalty(scores, route, gate):
    primary = (scores / .24).softmax(-1)
    remaining = scores.scatter(-1, route[..., :1], -torch.inf)
    prob = (primary + (remaining / .24).softmax(-1)) * .5
    importance = gate.detach()
    mass = importance.sum().clamp_min(1)
    local = (entropy(prob) * importance).sum() / mass
    marginal = entropy((prob * importance.unsqueeze(-1)).sum((0, 1)) / mass)
    return .55 * (local - marginal)


class Bank(nn.Module):
    def __init__(self, size, final_edges, seed, mature=False):
        super().__init__()
        self.size, self.final_edges = size, final_edges
        gen = torch.Generator().manual_seed(seed)
        self.project = nn.Parameter(torch.randn(size, FEATURES, 2 * D, generator=gen) * .11)
        self.offset = nn.Parameter(torch.zeros(size, 2 * D))
        self.internal = nn.Parameter(torch.zeros(size, D, D))
        self.decoder = nn.Parameter(torch.randn(STREAMS, size, D, CLASSES, generator=gen) * .07)
        self.router = nn.Parameter(torch.randn(2 * FEATURES, LANES, generator=gen) * .1)
        self.route_bias = nn.Parameter(torch.zeros(LANES))
        self.predict_gain = nn.Parameter(torch.full((FEATURES,), .60))
        self.predict_bias = nn.Parameter(torch.zeros(FEATURES))
        self.write = nn.Parameter(torch.cat((torch.zeros(2 * FEATURES),
                                             torch.tensor([1.55, .09, -1.4, -.15]))))
        self.write_bias = nn.Parameter(torch.tensor(-1.9))
        first = final_edges if mature else 127
        active = torch.rand(size, D * D, generator=gen).argsort(-1)[:, :first]
        mask = torch.zeros(size, D * D, dtype=torch.bool).scatter_(1, active, True)
        self.register_buffer("mask", mask.reshape(size, D, D))
        self.register_buffer("usage", torch.full((size,), K / size))
        self.register_buffer("writes", torch.zeros(size))
        self.register_buffer("lane_ids", torch.arange(LANES) % size)
        self.register_buffer("query_live", torch.ones(STREAMS, dtype=torch.bool))
        self.register_buffer("live", torch.ones(size, dtype=torch.bool))
        self.homeo = 0.
        with torch.no_grad():
            self.internal.copy_(torch.randn(size, D, D, generator=gen) * .085 * self.mask)

    def evaluate_route(self, x, prior, energy, extreme):
        err = x - (prior * self.predict_gain + self.predict_bias).tanh()
        data = torch.cat((x, err), -1)
        lanes = data @ self.router + self.route_bias
        ids = self.lane_ids.expand_as(lanes)
        score = x.new_full((*x.shape[:2], self.size), -torch.inf)
        score = score.scatter_reduce(-1, ids, lanes, reduce="amax", include_self=False)
        if self.training:
            score = score - self.homeo * self.usage
        delta = err.square()
        evidence = torch.cat((data, energy[..., None], delta.sum(-1, keepdim=True),
                              extreme[..., None], delta.amax(-1, keepdim=True)), -1)
        gate = (2 * (evidence @ self.write + self.write_bias).sigmoid() - 1).clamp_min(0)
        return score.masked_fill(~self.live, -torch.inf), gate, err

    @torch.no_grad()
    def grow(self, fraction, optimizer):
        old = int(self.mask[0].sum())
        goal = 127 + (self.final_edges - 127) * fraction // 8
        mask = self.mask.flatten(1)
        gradient = self.internal.grad.flatten(1).abs().masked_fill(mask, -torch.inf)
        indices = gradient.topk(goal - old).indices
        mask.scatter_(1, indices, True)
        self.internal.flatten(1).scatter_(1, indices, 0.)
        for name in ("exp_avg", "exp_avg_sq"):
            optimizer.state[self.internal][name].flatten(1).scatter_(1, indices, 0.)
        return (goal - old) * self.size


class Dispatcher(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        slots = AXES if mode == "residual7" else PROTOTYPES
        self.register_buffer("centers", torch.zeros(slots, FEATURES))
        self.register_buffer("owners", torch.zeros(slots, dtype=torch.long))
        self.register_buffer("thresholds", torch.full((slots,), 2.))
        self.register_buffer("residual_cut", torch.full((slots,), float("inf")))
        self.register_buffer("axes", torch.zeros(FEATURES, AXES))
        self.register_buffer("cut", torch.tensor(float("inf")))
        self.register_buffer("banks_fitted", torch.tensor(0, dtype=torch.long))

    def forward(self, x, energy, bank_count):
        zero = torch.zeros(x.shape[:2], dtype=torch.long, device=x.device)
        norm = energy.clamp_min(1e-8).sqrt()
        if self.mode == "none":
            return zero, x.new_zeros(x.shape[:2])
        if self.mode == "cov":
            score = (x @ self.axes).abs().sum(-1) / (math.sqrt(AXES) * norm)
            return (score > self.cut).long().clamp_max(bank_count - 1), score
        similarity = x @ self.centers.T / norm[..., None]
        # Unit-vector reconstruction error from the nearest positive direction.
        # Requiring both cosine and residual closeness yields a signed distance
        # margin and avoids accepting opposite-facing observations.
        residual = (1 - similarity.clamp(0, 1).square()).clamp_min(0)
        cutoff = self.thresholds
        close = (similarity >= cutoff) & (residual * energy[..., None] <= self.residual_cut)
        accepted = similarity.masked_fill(~close, -torch.inf)
        best, ix = accepted.max(-1)
        return torch.where(best.isfinite(), self.owners[ix], bank_count - 1), similarity.amax(-1)


class Columns(nn.Module):
    def __init__(self, seed, mode="none", size=16, cap=16):
        super().__init__()
        self.seed, self.mode, self.cap = seed, mode, cap
        self.dispatch = Dispatcher(mode)
        self.banks = nn.ModuleList([Bank(size, inner_edges(mode), seed_for("bank", seed))])
        self.overflow = nn.ParameterList()
        self.frozen = 0

    @property
    def pool(self):
        return sum(bank.size for bank in self.banks)

    def train(self, mode=True):
        super().train(mode)
        for bank in self.banks[:self.frozen]:
            bank.eval()
        return self

    def append_stage(self, queries, expand=False):
        """Seal all written columns and allocate four independent destinations."""
        for bank in self.banks[self.frozen:]:
            bank.requires_grad_(False)
            bank.eval()
        self.frozen = len(self.banks)
        # At most the actually unused columns could be reclaimed. A zero-write
        # column is rare here, but must be excluded from all old routes before reuse.
        if self.pool + 4 <= self.cap or expand:
            seed = seed_for("bank", self.seed, len(self.banks))
            bank = Bank(4, inner_edges(self.mode), seed).to(self.dispatch.centers.device)
            bank.query_live.fill_(False)
            bank.query_live[list(queries)] = True
            self.banks.append(bank)
            return bank
        # Saturation control: the learned prefix dynamics and routes stay frozen.
        # A new readout uses those states, the strongest plastic path left here.
        seed = seed_for("overflow", self.seed)
        gen = torch.Generator().manual_seed(seed)
        weight = torch.randn(len(queries), self.pool, D, CLASSES, generator=gen) * .07
        self.overflow.append(nn.Parameter(weight.to(self.dispatch.centers.device)))
        return None

    def active_cost(self, route):
        edges = torch.cat([bank.mask.sum((1, 2)) for bank in self.banks])
        return (BASE_MACS + DISPATCH_MACS[self.mode]
                + K * (FEATURES * 2 * D + STATE_MACS) + edges[route].sum(-1))

    def forward(self, x, asks, *, details=False, probe=False):
        x2 = x.square()
        energy, extreme = x2.sum(-1), x2.amax(-1)
        group, similarity = self.dispatch(x, energy, len(self.banks))
        prior = previous(x)
        scores, gates, errors = [], [], []
        offset = 0
        for idx, bank in enumerate(self.banks):
            score, gate, error = bank.evaluate_route(x, prior, energy, extreme)
            scores.append(score.masked_fill(group[..., None] != idx, -torch.inf))
            gates.append(gate)
            errors.append(error)
            offset += bank.size
        scores = torch.cat(scores, -1)
        route = scores.topk(K).indices
        gate = torch.stack(gates, -1).gather(-1, group[..., None]).squeeze(-1)
        err = torch.stack(errors, -2).gather(
            -2, group[..., None, None].expand(*group.shape, 1, FEATURES)).squeeze(-2)
        if self.training:
            with torch.no_grad():
                writes = torch.zeros(self.pool, device=x.device).scatter_add_(
                    0, route.flatten(), gate[..., None].expand_as(route).flatten())
                for bank, count in zip(self.banks, writes.split([b.size for b in self.banks])):
                    if bank.training:
                        bank.usage.lerp_(count / count.sum().clamp_min(1) * K, .05)
                        bank.writes.add_(count)
        prob = scores.softmax(-1).gather(-1, route)
        straight_through = 1 + K * (prob - prob.detach())
        project = torch.cat([bank.project for bank in self.banks])
        bias = torch.cat([bank.offset for bank in self.banks])
        z = torch.einsum("btf,btkfd->btkd", x, project[route]) + bias[route]
        value, logit = z.chunk(2, -1)
        alpha = .995 * (2.5 * logit + 1.4).sigmoid() * gate[..., None, None]
        loc = route[..., None].expand(*route.shape, D)
        blank = x.new_zeros((*x.shape[:2], self.pool, D))
        decay = 1 - blank.scatter(2, loc, alpha)
        local = scan(decay, blank.scatter(2, loc, alpha * value.tanh()), block=4)
        own = F.pad(local[:, :-1], (0, 0, 0, 0, 1, 0)).gather(2, loc)
        recurrent = []
        for bank in self.banks:
            weights = bank.internal * bank.mask
            if probe and bank.training:
                weights = weights + (bank.internal - bank.internal.detach()) * ~bank.mask
            recurrent.append(weights)
        residual = (torch.cat(recurrent)[route] @ own[..., None]).squeeze(-1)
        candidate = (value + .45 * residual).tanh() * straight_through[..., None]
        state = scan(decay, blank.scatter(2, loc, alpha * candidate), block=4)[:, -1]
        logits = state.new_zeros((*asks.shape, CLASSES))
        for bank, local_state in zip(self.banks, state.split([b.size for b in self.banks], 1)):
            pred = torch.einsum("bmd,bqmdc->bqc", local_state, bank.decoder[asks])
            logits = logits + pred / math.sqrt(bank.size) * bank.query_live[asks, None]
        if self.overflow:
            index = (asks - 8).clamp(0, 1)
            extra = torch.einsum("bmd,bqmdc->bqc", state, self.overflow[0][index])
            logits = torch.where((asks >= 8)[..., None], extra / math.sqrt(self.pool), logits)
        if details:
            return logits, route, gate, scores, err, group, similarity
        return logits


def protected_hashes(model):
    hashes = []
    for bank in model.banks[:model.frozen]:
        digest = hashlib.sha256()
        for name, tensor in bank.state_dict().items():
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        hashes.append(digest.hexdigest())
    return hashes


def build(name, seed, **kwargs):
    torch.manual_seed(seed_for("weights", seed))
    return Columns(seed, **kwargs) if name == "columns" else ARMS[name]()
