"""Offline synthetic vehicle memory, sparse growth, and matched sequence models."""

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STREAMS = (
    "主作业区", "禁行区", "充电位", "载荷状态",
    "左侧牵引异常", "传感器降级", "通讯中断策略", "制动状态",
)
N_STREAMS = len(STREAMS)
CLASSES = 16
SENSORS = 8
EVENT = slice(SENSORS, SENSORS + N_STREAMS)
PAYLOAD = slice(EVENT.stop, EVENT.stop + CLASSES)
VALID, RULE = PAYLOAD.stop, PAYLOAD.stop + 1
FEATURES = RULE + 1
K = 5
WIDTH = 20
FINAL_DEGREE = 4
GROW_EVENTS = 8
LENGTHS = (64, 128, 256, 512, 1024)
CONDITIONS = ("distributed_1of8", "distributed_2of8", "late_1of8", "late_2of8")
ARMS = ("devgrow_ondemand", "static_ondemand", "devgrow_clock",
        "devgrow_scaled", "mamba_matched", "transformer_matched")


@dataclass
class Episode:
    sensor: np.ndarray
    query: np.ndarray
    answer: np.ndarray
    ids: np.ndarray
    ages: np.ndarray
    delivered: np.ndarray
    packets: np.ndarray
    receives: np.ndarray

    def tensors(self, device, start=0, end=None):
        return tuple(torch.from_numpy(a[start:end]).to(device)
                     for a in (self.sensor, self.query, self.answer))

    def update_hash(self, digest):
        for a in (self.sensor, self.query, self.answer):
            digest.update(np.asarray(a.shape, dtype="<i8").tobytes())
            digest.update(a.tobytes())


def domain_seed(domain, seed, index=0):
    key = f"selfgen_memory_v2/{domain}/{seed}/{index}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


def episode(length, size, seed, condition, *, new_rule=False, forced_ids=None):
    if condition not in CONDITIONS or length < 64:
        raise ValueError("Unsupported condition or sequence length")
    background, design, channel = np.random.SeedSequence(seed).spawn(3)
    rng = np.random.default_rng(background)
    protocol = np.random.default_rng(design)
    packets_rng = np.random.default_rng(channel)
    retained = 1 if condition.endswith("1of8") else 2
    late = condition.startswith("late")
    rows = np.arange(size)[:, None]
    sensor = rng.normal(0, .16, (size, length, FEATURES)).astype(np.float32)
    phase = np.arange(length)[None, :, None] * np.linspace(.013, .062, SENSORS)
    sensor[:, :, :SENSORS] += .24 * np.sin(phase + rng.uniform(0, 6.28, (size, 1, SENSORS)))
    sensor[..., VALID] = 0
    sensor[..., RULE] = 0
    fake = rng.random((size, length)) < .76
    b, t = np.nonzero(fake)
    sensor[b, t, EVENT.start + rng.integers(N_STREAMS, size=len(b))] += 1
    sensor[b, t, PAYLOAD.start + rng.integers(CLASSES, size=len(b))] += 1

    first_ids = protocol.random((size, N_STREAMS)).argsort(-1)
    overwrite_ids = protocol.random((size, N_STREAMS)).argsort(-1)[:, :4]
    initial = protocol.integers(CLASSES, size=(size, N_STREAMS))
    changes = protocol.integers(1, CLASSES, size=(size, 4))
    overrides = (initial[rows, overwrite_ids] + changes) % CLASSES
    packet_ids = np.concatenate((first_ids, overwrite_ids), axis=1)
    values = np.concatenate((initial[rows, first_ids], overrides), axis=1)
    jitter = packets_rng.random((size, 12))
    offsets = packets_rng.random((size, 12, 8)).argsort(-1)[..., :retained]
    offsets = np.sort(offsets, axis=-1)
    if late:
        left = np.concatenate((np.linspace(0, .76, 9)[:-1], np.linspace(.80, 1, 5)[:-1]))
        right = np.concatenate((np.linspace(0, .76, 9)[1:], np.linspace(.80, 1, 5)[1:]))
    else:
        left = np.arange(12) / 12
        right = (np.arange(12) + 1) / 12
    starts = np.floor((left + jitter * (right - left)) * (length - 7)).astype(np.int64)
    receives = starts[..., None] + offsets
    # Resolve occupied bus frames in packet order. Only delivered frames consume slots.
    flat = receives.reshape(size, -1)
    flat[:] = np.maximum.accumulate(flat - np.arange(flat.shape[1]), axis=1) + np.arange(flat.shape[1])
    room = length - flat[:, -1] - 1
    flat[:] += np.minimum(room, 0)[:, None]
    if flat.min() < 0:
        raise RuntimeError("Packet schedule exceeded the available frame slots")
    b = np.broadcast_to(rows[:, :, None], receives.shape)
    ids = np.broadcast_to(packet_ids[..., None], receives.shape)
    vals = np.broadcast_to(values[..., None], receives.shape)
    # All receivers observe the same noisy raw message and validity bit.
    clean = rng.normal(0, .17, (size, 12, 8, N_STREAMS + CLASSES)).astype(np.float32)
    noisy = clean[np.arange(size)[:, None, None], np.arange(12)[None, :, None], offsets]
    sensor[b, receives, EVENT.start:PAYLOAD.stop] = noisy
    sensor[b, receives, EVENT.start + ids] += .95
    sensor[b, receives, PAYLOAD.start + vals] += .95
    sensor[b, receives, VALID] = 1

    final = initial.copy()
    final[rows, overwrite_ids] = overrides
    last = np.empty_like(final)
    last[rows, first_ids] = receives[:, :N_STREAMS, -1]
    last[rows, overwrite_ids] = receives[:, N_STREAMS:, -1]
    asks = protocol.random((size, N_STREAMS)).argsort(-1)[:, :3]
    if forced_ids is not None:
        remaining = np.isin(np.arange(N_STREAMS), forced_ids, invert=True)
        third = protocol.random((size, remaining.sum())).argmin(-1)
        asks[:, :2] = forced_ids
        asks[:, 2] = np.flatnonzero(remaining)[third]
    query = np.zeros((size, 3, FEATURES), dtype=np.float32)
    query[rows, np.arange(3), EVENT.start + asks] = 1
    query[..., RULE] = float(new_rule)
    answer = final[rows, asks]
    if new_rule:
        answer = ((2 * (asks % 4) + 1) * answer + 2 * asks + 1) % CLASSES
    return Episode(sensor, query, answer, asks, length - 1 - last[rows, asks],
                   np.full(size, retained), np.stack((packet_ids, values), -1), receives)


def previous(x):
    return F.pad(x[:, :-1], (0, 0, 1, 0))


def scan(keep, drive, block=16):
    """Stable affine scan. A sleeping slot has (keep, drive) = (1, 0)."""
    length = drive.shape[1]
    padding = (-length) % block
    if padding:
        extra = (drive.shape[0], padding, *drive.shape[2:])
        keep = torch.cat((keep, keep.new_ones(extra)), 1)
        drive = torch.cat((drive, drive.new_zeros(extra)), 1)
    factors = keep.unflatten(1, (-1, block)).cumprod(2)
    local = (drive.unflatten(1, (-1, block)) / factors).cumsum(2) * factors
    carry, power = local[:, :, -1], factors[:, :, -1]
    offset = 1
    while offset < carry.shape[1]:
        later = carry[:, offset:] + power[:, offset:] * carry[:, :-offset]
        carry = torch.cat((carry[:, :offset], later), 1)
        power = torch.cat((power[:, :offset], power[:, offset:] * power[:, :-offset]), 1)
        offset *= 2
    prefix = torch.cat((torch.zeros_like(carry[:, :1]), carry[:, :-1]), 1)
    return (local + factors * prefix.unsqueeze(2)).flatten(1, 2)[:, :length]


def freeze_exact(state, update):
    """Repeat the exact last written value across all sleeping positions."""
    index = torch.arange(1, state.shape[1] + 1, device=state.device).view(1, -1, 1)
    last = torch.where(update, index, 0).cummax(1).values
    padded = torch.cat((torch.zeros_like(state[:, :1]), state), 1)
    return padded.gather(1, last.unsqueeze(-1).expand_as(state))


def uniform_support(legal, rng):
    rank = torch.rand(legal.shape, generator=rng).masked_fill_(~legal, 2)
    order = rank.argsort(-1)[..., :FINAL_DEGREE]
    growth = torch.zeros_like(legal).scatter_(-1, order[..., :1], True)
    fixed = torch.zeros_like(legal).scatter_(-1, order, True)
    return growth, fixed


def grow_count(initial, target, index):
    return initial + (target - initial) * index // GROW_EVENTS


class Microcolumns(nn.Module):
    def __init__(self, arm, seed):
        super().__init__()
        self.arm = arm
        self.modules_count = m = 32 if arm == "devgrow_scaled" else 16
        self.route_width = r = 7 if m == 32 else 8
        self.message_rank = rank = 2 if m == 32 else 4
        self.project = nn.Parameter(torch.randn(m, FEATURES, 2 * WIDTH) * .12)
        self.offset = nn.Parameter(torch.zeros(m, 2 * WIDTH))
        self.internal = nn.Parameter(torch.randn(m, WIDTH, WIDTH) * .12)
        self.cross = nn.Parameter(torch.randn(m, m) * .12)
        self.norm = nn.Parameter(torch.ones(m, WIDTH))
        self.decoder = nn.Parameter(torch.randn(m, N_STREAMS, WIDTH, CLASSES) * .05)
        self.rule_decoder = nn.Parameter(torch.zeros_like(self.decoder))
        self.predict_gain = nn.Parameter(torch.zeros(FEATURES))
        self.predict_bias = nn.Parameter(torch.zeros(FEATURES))
        self.route_input = nn.Linear(2 * FEATURES, r)
        self.route_content = nn.Parameter(torch.randn(r, m) * .24)
        self.mail_out = nn.Parameter(torch.randn(m, rank) * .30)
        self.mail_in = nn.Parameter(torch.randn(rank, m) * .30)
        rng = torch.Generator().manual_seed(domain_seed("mask", seed))
        self.register_buffer("legal_internal", torch.ones_like(self.internal, dtype=torch.bool))
        self.register_buffer("legal_cross", ~torch.eye(m, dtype=torch.bool))
        for key in ("internal", "cross"):
            first, full = uniform_support(getattr(self, "legal_" + key), rng)
            mask = full if arm == "static_ondemand" else first
            self.register_buffer("mask_" + key, mask)
            with torch.no_grad():
                getattr(self, key).masked_fill_(~mask, 0)
        self.register_buffer("dropped", torch.zeros(m, dtype=torch.bool))
        self.register_buffer("clock", (K * torch.arange(m)[:, None] + torch.arange(K)) % m)

    def pools(self):
        return [(key, getattr(self, key), getattr(self, "mask_" + key),
                 getattr(self, "legal_" + key)) for key in ("internal", "cross")]

    def routing(self, x):
        forecast = previous(x) * self.predict_gain.sigmoid() + self.predict_bias
        errors = x - forecast
        content = self.route_input(torch.cat((x, errors), -1)).tanh() @ self.route_content
        # A low-rank router mailbox is distinct from the gated memory being read.
        mailbox = previous(content.tanh() @ self.mail_out) @ self.mail_in
        scores = content + mailbox / math.sqrt(self.modules_count)
        if self.arm == "devgrow_clock":
            route = self.clock[torch.arange(x.shape[1], device=x.device) % self.modules_count]
            route = route.expand(x.shape[0], -1, -1)
        else:
            route = scores.topk(K, dim=-1, sorted=False).indices
        # The same straight-through score gradient is used in both routing arms.
        selected = scores.softmax(-1).gather(-1, route)
        weight = 1 + K * (selected - selected.detach())
        return route, weight, errors

    @staticmethod
    def masked(weight, mask, probe):
        active = weight * mask
        return active + (weight - weight.detach()) * (~mask) if probe else active

    def memory(self, sensor, probe=False):
        route, route_weight, errors = self.routing(sensor)
        indexed = route.unsqueeze(-1).expand(-1, -1, -1, WIDTH)
        # Only K input projections and K destination rows are evaluated.
        projection = torch.einsum("btf,btkfd->btkd", sensor, self.project[route])
        value, gate = (projection + self.offset[route]).chunk(2, -1)
        valid = sensor[..., VALID, None, None]
        alpha = (.0008 + .67 * valid) * (2.5 * gate - 1.1).sigmoid()
        active = ~self.dropped[route]
        alpha = alpha * active.unsqueeze(-1)
        shape = (*sensor.shape[:2], self.modules_count, WIDTH)
        updates = torch.zeros(shape[:-1], dtype=torch.bool, device=sensor.device).scatter(2, route, active)
        write = sensor.new_zeros(shape).scatter(2, indexed, alpha)
        local_drive = sensor.new_zeros(shape).scatter(2, indexed, alpha * value.tanh())
        local = freeze_exact(scan(1 - write, local_drive), updates)
        prior = F.pad(local[:, :-1], (0, 0, 0, 0, 1, 0))
        normalized = prior * (prior.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * self.norm
        normalized = normalized.masked_fill(self.dropped.view(1, 1, -1, 1), 0)
        own = normalized.gather(2, indexed)
        inside = self.masked(self.internal, self.mask_internal, probe)[route]
        cross = self.masked(self.cross, self.mask_cross, probe)[route]
        residual = (inside @ own.unsqueeze(-1)).squeeze(-1) + cross @ normalized
        candidate = (value + .45 * residual).tanh() * route_weight.unsqueeze(-1)
        drive = sensor.new_zeros(shape).scatter(2, indexed, alpha * candidate)
        state = freeze_exact(scan(1 - write, drive), updates)
        return state, route, errors

    def forward(self, sensor, query, *, probe=False, details=False):
        state, route, errors = self.memory(sensor, probe)
        asks = query[..., EVENT].argmax(-1)
        read = self.decoder.transpose(0, 1)[asks]
        new = self.rule_decoder.transpose(0, 1)[asks]
        read = read + query[..., RULE, None, None, None] * new
        logits = torch.einsum("bmd,bqmdc->bqc", state[:, -1], read) / math.sqrt(self.modules_count)
        if details:
            pred_loss = errors[..., :SENSORS].square().mean()
            return logits, route, pred_loss
        return logits

    def rank_score(self):
        return self.mask_internal.sum((1, 2)) / WIDTH + self.mask_cross.sum(1)

    def cost(self):
        route = FEATURES + 2 * FEATURES * self.route_width + self.route_width * self.modules_count
        route += 2 * self.modules_count * self.message_rank
        return route + K * (FEATURES * 2 * WIDTH + (WIDTH * FINAL_DEGREE * 2))

    def cost_for(self, indices):
        per_column = self.mask_internal.sum((1, 2)) + WIDTH * self.mask_cross.sum(1)
        uniform_edges = K * WIDTH * FINAL_DEGREE * 2
        return self.cost() - uniform_edges + per_column[indices].sum(-1)

    @torch.no_grad()
    def grow(self, goals, grads, optimizer, plastic=None):
        record = {}
        for key, weight, mask, legal in self.pools():
            if plastic is not None:
                rows = (plastic[:, None, None] if key == "internal"
                        else plastic[:, None] & plastic[None, :])
                legal = legal & rows
            available = legal & ~mask
            amount = goals[key] - int(mask.sum())
            if not 0 <= amount <= int(available.sum()):
                raise ValueError(f"Unattainable {key} edge budget")
            score = grads[key].abs().masked_fill(~available, -torch.inf)
            selected = score.flatten().topk(amount).indices
            mask.reshape(-1)[selected] = True
            weight.reshape(-1)[selected] = 0
            for name in ("exp_avg", "exp_avg_sq"):
                if name in optimizer.state.get(weight, {}):
                    optimizer.state[weight][name].reshape(-1)[selected] = 0
            record[key] = amount
        return record

    def grad_mask(self, plastic=None):
        for key, weight, mask, _ in self.pools():
            if weight.grad is not None:
                weight.grad.mul_(mask)
        if plastic is None:
            return
        column_params = {"project", "offset", "internal", "norm", "decoder", "rule_decoder"}
        for key, weight in self.named_parameters():
            if weight.grad is None:
                continue
            if key in column_params:
                weight.grad[~plastic] = 0
            elif key == "cross":
                weight.grad.mul_(plastic[:, None] & plastic[None, :])
            else:
                weight.grad.zero_()


class Mamba(nn.Module):
    """One Mamba-style selective SSM block with causal convolution and stable ZOH."""
    states, rank, kernel = 12, 4, 4

    def __init__(self, width):
        super().__init__()
        self.width = width
        inner = 2 * width
        self.embed = nn.Linear(FEATURES, width)
        self.norm = nn.RMSNorm(width)
        self.input = nn.Linear(width, 2 * inner, bias=False)
        self.conv = nn.Conv1d(inner, inner, self.kernel, groups=inner)
        with torch.no_grad():
            self.conv.weight.mul_(.04)
            self.conv.weight[..., -1] = 1
            self.conv.bias.zero_()
        self.mix = nn.Linear(inner, self.rank + 2 * self.states, bias=False)
        self.delta = nn.Linear(self.rank, inner)
        nn.init.constant_(self.delta.bias, -5.1)
        self.bn, self.cn = nn.RMSNorm(self.states), nn.RMSNorm(self.states)
        self.rate = nn.Parameter(torch.linspace(math.log(.02), math.log(3), self.states).repeat(inner, 1))
        self.skip = nn.Parameter(torch.ones(inner))
        self.output = nn.Linear(inner, width, bias=False)
        self.head = nn.Sequential(nn.RMSNorm(width), nn.Linear(width, CLASSES))

    def project(self, token):
        x = self.embed(token)
        u, gate = self.input(self.norm(x)).chunk(2, -1)
        return x, u, gate

    def factors(self, token, u):
        u = F.silu(u)
        dt, b, c = self.mix(u).split((self.rank, self.states, self.states), -1)
        dt = F.softplus(self.delta(dt) + 3.6 * token[..., VALID, None]).clamp(.00005, .22)
        rate = self.rate.clamp(math.log(.01), math.log(4)).exp()
        log_keep = -dt[..., None] * rate
        drive = (-log_keep.expm1() / rate) * self.bn(b).unsqueeze(-2) * u.unsqueeze(-1)
        return u, self.cn(c), log_keep.exp(), drive

    def forward(self, sensor, query):
        _, u, _ = self.project(sensor)
        raw = F.pad(u.transpose(1, 2), (self.kernel - 1, 0))
        _, _, keep, drive = self.factors(sensor, self.conv(raw).transpose(1, 2))
        state = scan(keep, drive)[:, -1, None]
        x, q_u, gate = self.project(query)
        history = raw[:, :, -(self.kernel - 1):].transpose(1, 2)
        w = self.conv.weight.squeeze(1).transpose(0, 1)
        q_u = q_u * w[-1] + (history * w[:-1]).sum(1, keepdim=True) + self.conv.bias
        q_u, c, keep, drive = self.factors(query, q_u)
        y = ((keep * state + drive) * c.unsqueeze(-2)).sum(-1) + self.skip * q_u
        return self.head(x + self.output(y * F.silu(gate)))

    @classmethod
    def cost_for_width(cls, width):
        inner = 2 * width
        return FEATURES * width + inner * (3 * width + cls.kernel + 2 * cls.rank + 6 * cls.states)

    def cost(self):
        return self.cost_for_width(self.width)


class Transformer(nn.Module):
    """One pre-norm causal layer, full KV, two heads with learned relative recency."""
    heads = 2

    def __init__(self, width, ff):
        super().__init__()
        self.width, self.ff = width, ff
        self.embed = nn.Linear(FEATURES, width)
        self.norm = nn.RMSNorm(width)
        self.qkv = nn.Linear(width, width * 3, bias=False)
        self.ao = nn.Linear(width, width, bias=False)
        self.norm2 = nn.RMSNorm(width)
        self.up = nn.Linear(width, ff * 2, bias=False)
        self.down = nn.Linear(ff, width, bias=False)
        self.head = nn.Linear(width, CLASSES)
        self.recency = nn.Parameter(torch.tensor([-9., -5.]))
        self.valid_bias = nn.Parameter(torch.full((self.heads,), 2.))

    def project(self, token):
        x = self.embed(token)
        parts = self.qkv(self.norm(x)).unflatten(-1, (3, self.heads, self.width // self.heads))
        return x, [part.transpose(1, 2) for part in parts.unbind(-3)]

    def forward(self, sensor, query):
        # Sensor outputs have no successors in a single layer except for their KV.
        _, (_, k, v) = self.project(sensor)
        x, (q, qk, qv) = self.project(query)
        score = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        ages = torch.arange(sensor.shape[1], 0, -1, device=sensor.device)
        score = score - ages * self.recency.exp()[None, :, None, None]
        score = score + sensor[:, None, None, :, VALID] * self.valid_bias[None, :, None, None]
        own = (q * qk).sum(-1, keepdim=True) / math.sqrt(q.shape[-1])
        prob = torch.cat((score, own), -1).softmax(-1)
        a = (prob[..., :-1] @ v + prob[..., -1:] * qv).transpose(1, 2).flatten(-2)
        x = x + self.ao(a)
        gate, up = self.up(self.norm2(x)).chunk(2, -1)
        return self.head(x + self.down(F.silu(gate) * up))

    @staticmethod
    def cost_for_shape(width, ff, length):
        return FEATURES * width + 4 * width ** 2 + 3 * width * ff + width * (length + 1)

    def cost(self, length=512):
        return self.cost_for_shape(self.width, self.ff, length)

    def realized_prefix_cost(self):
        # Forward skips sensor attention/MLP because their outputs are unobserved.
        return FEATURES * self.width + 3 * self.width ** 2


def build(arm, seed):
    torch.manual_seed(domain_seed("weights", seed))
    if arm in ARMS[:4]:
        return Microcolumns(arm, seed)
    ref = Microcolumns("static_ondemand", seed).cost()
    torch.manual_seed(domain_seed("weights", seed))
    if arm == "mamba_matched":
        width = min(range(8, 65), key=lambda w: abs(Mamba.cost_for_width(w) - ref))
        return Mamba(width)
    if arm == "transformer_matched":
        shapes = ((w, ff) for w in range(8, 33, 2) for ff in range(w, 8 * w + 1))
        width, ff = min(shapes, key=lambda wh: (
            abs(Transformer.cost_for_shape(*wh, 512) - ref), abs(wh[1] / wh[0] - 3)))
        return Transformer(width, ff)
    raise ValueError(f"Unknown arm {arm}")
