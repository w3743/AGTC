"""Offline training graphs for the native FreeTopo, selective SSM and attention runtimes."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from freetopo_core_v1_data import CLASSES, EVENT, PHYS, STREAMS

CAPACITY, WIDTH, K = 20, 40, 2
EDGES, INITIAL_EDGES = 880, 220
SSM_WIDTH, SSM_RANK = 64, 4
ATTN_WIDTH, WINDOW = 20, 33
FILTER_WIDTH = 24
QUERY_GROUP = (0, 0, 0, 0, 0, 0, 1, 1, 2, 2)


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-4)


def affine_scan(a, b, all_ticks=True):
    """Exact affine scan apart from FP reassociation. Blocks bound product underflow."""
    batch, ticks = b.shape[:2]
    block = 16
    tail = (-ticks) % block
    if tail:
        a = torch.cat((a, a.new_ones(batch, tail, *a.shape[2:])), 1)
        b = torch.cat((b, b.new_zeros(batch, tail, *b.shape[2:])), 1)
    shape = (batch, (ticks + tail) // block, block, *b.shape[2:])
    a, b = a.reshape(shape), b.reshape(shape)
    product = a.cumprod(2)
    inside = (b / product).cumsum(2) * product
    end_a, end_b = product[:, :, -1], inside[:, :, -1]
    span = 1
    while span < end_b.shape[1]:
        end_b = torch.cat((end_b[:, :span], end_b[:, span:] + end_a[:, span:] * end_b[:, :-span]), 1)
        end_a = torch.cat((end_a[:, :span], end_a[:, span:] * end_a[:, :-span]), 1)
        span *= 2
    if not all_ticks and not tail:
        return end_b[:, -1]
    before = torch.cat((torch.zeros_like(end_b[:, :1]), end_b[:, :-1]), 1)
    return (inside + product * before.unsqueeze(2)).flatten(1, 2)[:, :ticks]


class FastState(nn.Module):
    """Three groups of eight IIR channels, plus an optional instantaneous residual."""

    def __init__(self, fast_skip=True):
        super().__init__()
        self.p1 = nn.Linear(PHYS, FILTER_WIDTH)
        self.p2 = nn.Linear(2 * FILTER_WIDTH, FILTER_WIDTH)
        self.p3 = nn.Linear(FILTER_WIDTH, 3)
        self.register_buffer('poles', torch.tensor([.62, .92, .983]).repeat_interleave(8))
        self.fast_skip = fast_skip

    def forward(self, x, lesion=None):
        z = self.p1(x).tanh()
        if lesion is not None:
            channels = torch.arange(FILTER_WIDTH, device=x.device) // 8
            z = z * (channels != lesion)
        a = self.poles.expand_as(z)
        state = affine_scan(a, (1 - a) * z)
        skip = z if self.fast_skip else torch.zeros_like(z)
        raw = self.p3(self.p2(torch.cat((skip, state), -1)).tanh())
        return torch.stack((raw[..., 0], raw[..., 1].clamp(0., 1.), raw[..., 2]), -1), raw


class CoreBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.fast = FastState()
        self.memory_weight = nn.Parameter(torch.empty(STREAMS, CLASSES, WIDTH))
        nn.init.uniform_(self.memory_weight, -1 / math.sqrt(WIDTH), 1 / math.sqrt(WIDTH))
        self.memory_bias = nn.Parameter(torch.zeros(STREAMS, CLASSES))
        self.gate_linear = nn.Parameter(torch.zeros(EVENT))
        self.register_buffer('threshold', torch.tensor(.48))
        self.register_buffer('wake_ema', torch.tensor(.12))

    def wake(self, x):
        energy = x.square().sum(-1).clamp_min(1e-12).sqrt() + (x * self.gate_linear).sum(-1)
        active = energy > self.threshold
        strength = .68 + .19 * torch.sigmoid(8 * (energy - self.threshold))
        value = active.to(x.dtype) * strength
        if self.training:
            soft = torch.sigmoid(22 * (energy - self.threshold))
            value = value + .12 * (soft - soft.detach())
        return active, value

    @torch.no_grad()
    def homeostasis(self, fraction):
        self.wake_ema.lerp_(fraction, .05)
        # Each episode has 6--10 unique packets and four overwrites, plus decoys.
        self.threshold.add_(.007 * (self.wake_ema - .13)).clamp_(.37, .65)

    def decode(self, features, query):
        return torch.einsum('bqow,bqw->bqo', self.memory_weight[query], features) + self.memory_bias[query]

    @staticmethod
    def control_state(state, control):
        return state[torch.arange(len(control), device=control.device), control]

    def compact_events(self, event, active, strength, control):
        """Drop identity updates before scan. Preserve a training gate-gradient band."""
        retained = active
        if self.training:
            energy = event.square().sum(-1).clamp_min(1e-12).sqrt() + (event * self.gate_linear).sum(-1)
            retained = retained | (energy.detach() > self.threshold - .18)
        ticks = torch.arange(event.shape[1], device=event.device).expand_as(active)
        count = max(1, int(retained.sum(1).amax()))
        sentinel = event.shape[1]
        positions = ticks.masked_fill(~retained, sentinel).topk(count, largest=False).values
        exists = positions < sentinel
        select = positions.clamp_max(sentinel - 1)
        rows = torch.arange(len(event), device=event.device)[:, None]
        controls = ((positions <= control[:, None]).sum(1) - 1).clamp_min(0)
        has_state = positions[:, 0] <= control
        return event[rows, select], active[rows, select] & exists, strength[rows, select] * exists, controls, has_state


class FreeTopoCore(CoreBase):
    """K=2 within the winning prototype group. The router always scores 20 slots.

    Dynamic uses 12, then 16, then 20 resident columns. Fixed reserves four of
    its sixteen slots for two protected two-column groups. Group 0 stays frozen
    when group 1 begins and groups 0--1 stay frozen when group 2 begins.
    """

    kind = 0

    def __init__(self, *, static=False, fixed=False):
        super().__init__()
        self.static = static
        self.fixed = fixed
        self.stage = 0
        self.group_sizes = (12, 2, 2) if fixed else (12, 4, 4)
        self.register_buffer('query_group', torch.tensor(QUERY_GROUP))
        groups = [g for g, count in enumerate(self.group_sizes) for _ in range(count)]
        self.register_buffer('group', torch.tensor(groups + [3] * (CAPACITY - len(groups))))
        self.proto = nn.Parameter(F.normalize(torch.randn(CAPACITY, EVENT), dim=-1))
        self.input_weight = nn.Parameter(torch.randn(CAPACITY, WIDTH, EVENT) / math.sqrt(EVENT))
        self.input_bias = nn.Parameter(torch.zeros(CAPACITY, WIDTH))
        self.edge = nn.Parameter(torch.randn(CAPACITY, WIDTH, WIDTH) * .05)
        self.read = nn.Parameter(torch.randn(STREAMS, CAPACITY) * .12)
        order = torch.rand(CAPACITY, WIDTH * WIDTH).argsort(dim=-1)
        mask = torch.zeros_like(order, dtype=torch.bool)
        mask.scatter_(1, order[:, :(EDGES if static else INITIAL_EDGES)], True)
        self.register_buffer('mask', mask.reshape(CAPACITY, WIDTH, WIDTH))
        # The null model conditions on the actual developmental seed graph.
        self.register_buffer('initial_mask', self.mask.clone())
        with torch.no_grad():
            self.edge.mul_(self.mask)

    @property
    def columns(self):
        return sum(self.group_sizes if self.fixed else self.group_sizes[:self.stage + 1])

    def cross_read(self):
        valid = self.group[None] == self.query_group[:, None]
        return self.read.masked_fill(~valid, -1e9).softmax(-1)

    def forward(self, x, query, control, *, forced_stage=None, lesion_memory=None, lesion_fast=None, compact=False):
        event = x[..., :EVENT]
        active, strength = self.wake(event)
        has_state = None
        if compact:
            event, _, strength, control, has_state = self.compact_events(event, active, strength, control)
        e = rms(event) / math.sqrt(EVENT)
        score = e @ F.normalize(self.proto, dim=-1).T
        bias = torch.tensor((0., -.065, -.13, -1e9), device=x.device)
        score = score + bias[self.group]
        eligible = self.group[None, None] <= self.stage
        winner = self.group[score.masked_fill(~eligible, -1e9).argmax(-1)]
        allowed = self.group == (winner[..., None] if forced_stage is None else forced_stage)
        restricted = score.masked_fill(~allowed, -1e9)
        route = restricted.topk(K, dim=-1).indices
        hard = torch.zeros_like(score).scatter_(-1, route, 1.)
        soft = (restricted * 9.).softmax(-1)
        routed = hard + 2. * (soft - soft.detach()) if self.training else hard
        if lesion_memory is not None:
            routed = routed * (torch.arange(CAPACITY, device=x.device) != lesion_memory)
        columns = self.columns
        z = torch.einsum('bte,cwe->btcw', e, self.input_weight[:columns]) + self.input_bias[:columns]
        edge = self.edge[:columns]
        mask = self.mask[:columns]
        effective = edge * mask
        if self.training and not self.static:
            effective = effective + (edge - edge.detach()) * (~mask)
        candidate = (z + torch.einsum('btcw,cvw->btcv', rms(z), effective)).tanh()
        mix = (routed[..., :columns] * strength[..., None]).unsqueeze(-1)
        state = affine_scan((1 - mix).expand_as(candidate), mix * candidate)
        at_control = self.control_state(state, control)
        if has_state is not None:
            at_control = at_control * has_state[:, None, None]
        broadcast = torch.einsum('bqc,bcw->bqw', self.cross_read()[query, :columns], at_control)
        physical, raw = self.fast(x[..., EVENT:], lesion_fast)
        weight = strength.detach().unsqueeze(-1)
        marginal = (soft * weight).sum((0, 1)) / weight.sum().clamp_min(1.)
        entropy = -(soft * soft.clamp_min(1e-8).log()).sum(-1)
        negative_mi = (entropy * strength.detach()).sum() / weight.sum().clamp_min(1.)
        negative_mi = negative_mi + (marginal * marginal.clamp_min(1e-8).log()).sum()
        competition = x.new_zeros(())
        if forced_stage:
            old = score.masked_fill(self.group >= forced_stage, -1e9).amax(-1)
            new = score.masked_fill(self.group != forced_stage, -1e9).amax(-1)
            competition = (F.relu(.055 + old - new) * strength.detach()).sum() / weight.sum().clamp_min(1.)
        return self.decode(broadcast, query), physical, {
            'active': active, 'route': route, 'winner': winner, 'negative_mi': negative_mi,
            'competition': competition, 'raw_physical': raw,
        }

    @torch.no_grad()
    def begin_stage(self, stage):
        if not 0 <= stage <= 2 or stage != self.stage + 1:
            raise ValueError('expand in stage order')
        self.stage = stage

    @torch.no_grad()
    def freeze_previous_gradients(self):
        if not self.stage:
            return
        for p in (self.proto, self.input_weight, self.input_bias, self.edge):
            if p.grad is not None:
                p.grad[self.group != self.stage] = 0
        for p in (self.read, self.memory_weight, self.memory_bias):
            if p.grad is not None:
                p.grad[self.query_group != self.stage] = 0
        self.gate_linear.grad = None

    @torch.no_grad()
    def grow(self, target, optimizer=None):
        if self.static or self.edge.grad is None:
            return
        rows = (self.group == self.stage).nonzero().flatten()
        current = int(self.mask[rows[0]].sum())
        if not current <= target <= EDGES:
            raise ValueError('growth must increase degree within budget')
        if target == current:
            return
        order = self.edge.grad[rows].flatten(1).abs().masked_fill(self.mask[rows].flatten(1), -1)
        indices = order.topk(target - current, dim=1).indices
        mask = self.mask.flatten(1)
        row_index = rows[:, None]
        # Explicitly zero weights and optimizer moments before exposing edges.
        self.edge.flatten(1)[row_index, indices] = 0
        if optimizer is not None:
            for key in ('exp_avg', 'exp_avg_sq'):
                if key in optimizer.state[self.edge]:
                    optimizer.state[self.edge][key].flatten(1)[row_index, indices] = 0
        mask[row_index, indices] = True


class MambaSSM(CoreBase):
    """Single selective diagonal ZOH SSM layer with a blind observation gate."""

    kind = 1

    def __init__(self):
        super().__init__()
        self.drive = nn.Linear(EVENT, 2 * SSM_WIDTH + 2 * SSM_RANK)
        self.output = nn.Linear(SSM_WIDTH, WIDTH)
        self.log_rate = nn.Parameter(torch.linspace(-2., .8, SSM_RANK).repeat(SSM_WIDTH, 1))

    def forward(self, x, query, control, *, compact=False, **kwargs):
        event = x[..., :EVENT]
        active, strength = self.wake(event)
        applied = active
        has_state = None
        if compact:
            event, applied, strength, control, has_state = self.compact_events(event, active, strength, control)
        u, dt, b, c = self.drive(rms(event) / math.sqrt(EVENT)).split(
            (SSM_WIDTH, SSM_WIDTH, SSM_RANK, SSM_RANK), -1)
        delta = strength[..., None, None] * (.13 + .87 * dt.sigmoid()).unsqueeze(-1)
        a = (-self.log_rate.clamp(-4., 1.).exp() * delta).exp()
        state = affine_scan(a, (1 - a) * b.unsqueeze(-2) * u.tanh().unsqueeze(-1))
        ticks = torch.arange(event.shape[1], device=x.device).expand_as(applied)
        last = torch.where(applied, ticks + 1, 0).cummax(1).values
        at = self.control_state(last, control)
        if has_state is not None:
            at = at * has_state
        selector = c[torch.arange(len(x), device=x.device), (at - 1).clamp_min(0)] * (at > 0)[:, None]
        h = (self.control_state(state, control) * selector[:, None, :]).sum(-1)
        features = self.output(h).tanh().unsqueeze(1).expand(-1, query.shape[1], -1)
        physical, raw = self.fast(x[..., EVENT:])
        return self.decode(features, query), physical, {'active': active, 'raw_physical': raw}


class CausalTransformer(CoreBase):
    """Single-layer, two-head causal query attention on the last 33 gated tokens.

    The query is a learned stream prompt. Queries do not enter the KV cache.
    Every cache slot is processed at a read, including masked empty slots.
    """

    kind = 2

    def __init__(self):
        super().__init__()
        self.kv = nn.Linear(EVENT, 2 * ATTN_WIDTH)
        self.prompt = nn.Parameter(torch.randn(STREAMS, ATTN_WIDTH) * .6)
        self.recency = nn.Parameter(torch.full((2,), .10))
        self.projection = nn.Linear(ATTN_WIDTH, WIDTH)

    def forward(self, x, query, control, **kwargs):
        event = x[..., :EVENT]
        active, strength = self.wake(event)
        ticks = torch.arange(x.shape[1], device=x.device).expand_as(active)
        eligible = active & (ticks <= control[:, None])
        times = torch.where(eligible, ticks + 1, 0).topk(WINDOW, dim=-1).values
        present = times > 0
        indices = (times - 1).clamp_min(0)
        batch = torch.arange(len(x), device=x.device)[:, None]
        selected = event[batch, indices]
        keys, vals = self.kv(rms(selected) / math.sqrt(EVENT)).chunk(2, dim=-1)
        # Preserve the exact inference value while allowing the shared blind
        # gate to learn from the values that survive hard token selection.
        if self.training:
            s = strength[batch, indices].unsqueeze(-1)
            vals = vals * (1 + s - s.detach())
        head = ATTN_WIDTH // 2
        keys = keys.reshape(len(x), WINDOW, 2, head)
        vals = vals.reshape(len(x), WINDOW, 2, head)
        q = self.prompt[query].reshape(len(x), -1, 2, head)
        scores = torch.einsum('bqhd,bshd->bqhs', q, keys) / math.sqrt(head)
        age = (control[:, None] + 1 - times).clamp_min(0).to(x.dtype)
        scores = scores - self.recency.reshape(1, 1, 2, 1) * torch.log1p(age)[:, None, None, :]
        weights = scores.masked_fill(~present[:, None, None], -1e9).softmax(-1)
        weights = weights * present[:, None, None]
        context = torch.einsum('bqhs,bshd->bqhd', weights, vals).flatten(2)
        features = self.projection(context + self.prompt[query]).tanh()
        physical, raw = self.fast(x[..., EVENT:])
        return self.decode(features, query), physical, {'active': active, 'raw_physical': raw}


def mac_count(kind, queries=3):
    """FP32 product-accumulates per active frame after development.

    Includes both heads and zero-padded fixed-length query work. Excludes
    RMS scaling, exponentials, activation, comparison, and data movement.
    Affine recurrent updates and reductions are counted explicitly.
    """
    shared = 2 * EVENT + PHYS * FILTER_WIDTH + 2 * FILTER_WIDTH ** 2 + 4 * FILTER_WIDTH
    classify = queries * WIDTH * CLASSES
    if kind == 0:
        return shared + CAPACITY * EVENT + K * (WIDTH * EVENT + EDGES + WIDTH) + queries * WIDTH * CAPACITY + classify
    if kind == 1:
        return (shared + EVENT * (2 * SSM_WIDTH + 2 * SSM_RANK) + 2 * SSM_WIDTH * SSM_RANK
                + SSM_WIDTH * WIDTH + classify)
    if kind == 2:
        return shared + 2 * EVENT * ATTN_WIDTH + queries * (2 * WINDOW * ATTN_WIDTH + ATTN_WIDTH * WIDTH) + classify
    raise ValueError('unknown model kind')
