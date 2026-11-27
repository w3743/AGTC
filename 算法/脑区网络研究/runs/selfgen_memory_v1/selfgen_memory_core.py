"""Standalone vehicle-style episodic recall, topology and MAC-matched controls."""

import hashlib
import math
from dataclasses import dataclass, fields

import torch
from torch import nn
from torch.nn import functional as F


CUES = ("work_zone", "alternate_zone", "charger_bearing", "terrain_fault")
CLASSES = 8
FEATURES = 28
VALID, QUERY, RULE = 16, 17, 18
EVENT_PREFIX = 64
K = 5
WIDTH = 32
REF_GAP = 512
TRAIN_GAPS = (0, 32, 64, 128)
TEST_GAPS = (64, 128, 256, 512, 1024)
ARMS = ("selfgen_global", "static_uniform", "static_hetero", "mamba_matched",
        "transformer_matched", "selfgen_scaled")


@dataclass
class Episode:
    sensor: torch.Tensor
    query: torch.Tensor
    answer: torch.Tensor
    last_value: torch.Tensor
    written: torch.Tensor
    overwritten: torch.Tensor
    initial_value: torch.Tensor

    def digest(self):
        digest = hashlib.sha256()
        for item in fields(self):
            value = getattr(self, item.name).contiguous()
            digest.update(f"{item.name}:{value.dtype}:{tuple(value.shape)}\n".encode())
            digest.update(value.numpy().tobytes())
        return digest.hexdigest()

    def tensors(self, device):
        return tuple(getattr(self, name).to(device) for name in ("sensor", "query", "answer"))


def vehicle_batch(gap, size, seed, rule=0):
    """Four independent streams, 3–4 present IDs and up to two superseding packets."""
    rng = torch.Generator().manual_seed(seed)
    length = EVENT_PREFIX + gap
    sensor = torch.zeros(size, length, FEATURES)
    t = torch.arange(length).view(1, length, 1)
    period = torch.tensor([36, 47, 58, 61, 73, 81, 95, 107, 121])
    phase = torch.rand(size, 1, 9, generator=rng) * (2 * math.pi)
    sensor[..., 19:] = .55 * (phase + t / period).sin() + .35 * torch.randn(
        size, length, 9, generator=rng)
    clutter = torch.rand(size, length, generator=rng) < .22
    sensor[..., :4].scatter_(-1, torch.randint(4, (size, length, 1), generator=rng),
                            clutter[..., None].float())
    sensor[..., 4:12].scatter_(-1, torch.randint(CLASSES, (size, length, 1), generator=rng),
                              clutter[..., None].float())
    initial = torch.randint(CLASSES, (size, 4), generator=rng)
    change = torch.randint(1, CLASSES, (size, 2), generator=rng)
    order = torch.rand(size, 4, generator=rng).argsort(-1)
    keep_first = torch.rand(size, generator=rng) >= .25
    overwrite = torch.rand(size, 2, generator=rng) < torch.tensor([.70, .42])
    starts = torch.randint(3, (size, 5), generator=rng)
    row = torch.arange(size)
    last = torch.full((size, 4), -1, dtype=torch.long)
    written = torch.zeros(size, 4, dtype=torch.bool)
    overwritten = written.clone()

    def write(slot, cue, value, use):
        start = starts[:, slot] + slot * 10 if slot < 5 else torch.full_like(row, 56)
        active_row = row[use]
        ticks = start[use, None] + torch.arange(8)
        payload = sensor[active_row[:, None], ticks]
        payload[..., :12] = 0
        payload.scatter_(-1, cue[use, None, None].expand(-1, 8, 1), 1)
        payload.scatter_(-1, value[use, None, None].expand(-1, 8, 1) + 4, 1)
        payload[..., VALID] = 1
        sensor[active_row[:, None], ticks] = payload
        last[active_row, cue[use]] = value[use]
        written[active_row, cue[use]] = True

    all_rows = torch.ones_like(keep_first)
    for slot in range(3):
        cue = order[:, slot]
        write(slot, cue, initial[row, cue], keep_first if slot == 0 else all_rows)
    for offset in range(2):
        cue = order[:, offset + 1]
        use = overwrite[:, offset]
        write(3 + offset, cue, (initial[row, cue] + change[:, offset]) % CLASSES, use)
        overwritten[row[use], cue[use]] = True
    cue = order[:, 3]
    write(5, cue, initial[row, cue], all_rows)

    ids = torch.rand(size, 4, generator=rng).masked_fill(~written, 2).argsort(-1)[:, :2]
    query = torch.zeros(size, 2, FEATURES)
    query[..., 12:16].scatter_(-1, ids[..., None], 1)
    query[..., QUERY] = 1
    query[..., RULE] = rule
    answer = (last.gather(1, ids) + rule * (2 * (ids % 3) + 1)) % CLASSES
    return Episode(sensor, query, answer, last, written, overwritten, initial)


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return F.rms_norm(x, self.weight.shape, self.weight)


def scan(keep, drive, block=32):
    """Differentiable full-sequence scan for h[t] = keep[t]*h[t-1]+drive[t]."""
    # B x T x ..., stable block-local products with pairwise carry propagation.
    # Block-normalized cumulative sums use the keep floor from each model.
    length = drive.shape[1]
    pad = (-length) % block
    if pad:
        extra = (drive.shape[0], pad, *drive.shape[2:])
        keep = torch.cat((keep, keep.new_ones(extra)), 1)
        drive = torch.cat((drive, drive.new_zeros(extra)), 1)
    keep = keep.unflatten(1, (-1, block))
    drive = drive.unflatten(1, (-1, block))
    product = keep.cumprod(2)
    local = (drive / product).cumsum(2) * product
    carry, power = local[:, :, -1], product[:, :, -1]
    offset = 1
    while offset < carry.shape[1]:
        later = carry[:, offset:] + power[:, offset:] * carry[:, :-offset]
        carry = torch.cat((carry[:, :offset], later), 1)
        power = torch.cat((power[:, :offset], power[:, offset:] * power[:, :-offset]), 1)
        offset *= 2
    prefix = torch.cat((torch.zeros_like(carry[:, :1]), carry[:, :-1]), 1)
    return (local + product * prefix.unsqueeze(2)).flatten(1, 2)[:, :length]


def route_table(modules):
    return (K * torch.arange(modules)[:, None] + torch.arange(K)) % modules


def support(degree, width, rng, allow=None):
    shape = (*degree.shape, width)
    rank = torch.rand(shape, generator=rng)
    if allow is not None:
        rank.masked_fill_(~allow, 2)
    order = rank.argsort(-1)
    return torch.zeros(shape, dtype=torch.bool).scatter_(
        -1, order, torch.arange(width) < degree.unsqueeze(-1))


@torch.no_grad()
def global_exchange(mask, weight, gradient, fraction, allowed, minimum=1):
    """Global magnitude prune and dormant |dL/dW| grow, with exact row bounds."""
    # This CPU control path runs only on probe steps. Indexes are global across columns.
    flat = mask.reshape(-1, mask.shape[-1]).cpu()
    permit = allowed.reshape_as(mask).reshape_as(flat).cpu()
    orig = flat.flatten().tolist()
    size = flat.shape[-1]
    row_count = flat.sum(-1).tolist()
    room = torch.full((flat.shape[0],), size, dtype=torch.long).tolist()
    requested = max(1, round(sum(orig) * fraction))
    active = torch.where((flat & permit).flatten())[0]
    dormant = torch.where((~flat & permit).flatten())[0]
    weight = weight.detach().abs().flatten().cpu()
    gradient = gradient.detach().abs().flatten().cpu()
    active = active[weight[active].argsort(stable=True)].tolist()
    dormant = dormant[gradient[dormant].argsort(descending=True, stable=True)].tolist()
    removed, added = [], []
    live = row_count.copy()
    for index in active:
        row = index // size
        if live[row] > minimum:
            removed.append(index)
            live[row] -= 1
            if len(removed) == requested:
                break
    # Cap growth by the original row capacity so truncated pruning can be restored safely.
    for index in dormant:
        if len(added) == len(removed):
            break
        row = index // size
        if row_count[row] < room[row]:
            added.append(index)
            row_count[row] += 1
    removed = removed[:len(added)]
    changed = torch.zeros_like(mask).flatten()
    if added:
        removed = torch.tensor(removed, device=mask.device)
        added = torch.tensor(added, device=mask.device)
        mask.view(-1)[removed] = False
        mask.view(-1)[added] = True
        changed[removed] = changed[added] = True
    return changed.view_as(mask)


class FreeTopoMemory(nn.Module):
    def __init__(self, arm, seed, width=WIDTH):
        super().__init__()
        self.modules_count = m = 32 if arm == "selfgen_scaled" else 16
        self.width = d = width
        self.arm = arm
        self.project = nn.Parameter(torch.randn(m, FEATURES, 2 * d) * .13)
        self.offset = nn.Parameter(torch.zeros(m, 2 * d))
        self.internal = nn.Parameter(torch.randn(m, d, d) * .17)
        self.cross = nn.Parameter(torch.randn(m, m) * .17)
        self.norm = nn.Parameter(torch.ones(m, d))
        self.decoder = nn.Parameter(torch.randn(m, d, 4, CLASSES) * .025)
        self.adapter = nn.Parameter(torch.zeros_like(self.decoder))
        self.bias = nn.Parameter(torch.zeros(m, 4, CLASSES))
        self.bias_adapter = nn.Parameter(torch.zeros_like(self.bias))
        rng = torch.Generator().manual_seed(seed + 42213)
        degree = torch.full((m,), 4, dtype=torch.long)
        if arm == "static_hetero":
            degree.fill_(3)
            degree[torch.randperm(m, generator=rng)[:4]] = 7
        self.register_buffer("degree_target", degree)
        self.register_buffer("mask_internal", support(degree[:, None].expand(-1, d), d, rng))
        self.register_buffer("mask_cross", support(degree, m, rng, ~torch.eye(m, dtype=torch.bool)))
        self.register_buffer("route", route_table(m))
        self.register_buffer("dropped", torch.zeros(m, dtype=torch.bool))
        self.register_buffer("protected", torch.zeros(m, dtype=torch.bool))
        self.register_buffer("off_diagonal", ~torch.eye(m, dtype=torch.bool))

    def masks(self):
        return ((self.internal, self.mask_internal, ~self.protected[:, None, None].expand_as(
            self.mask_internal)), (self.cross, self.mask_cross, self.off_diagonal &
            ~self.protected[:, None] & ~self.protected[None, :]))

    @staticmethod
    def masked(weight, mask, probe):
        if probe:
            return weight - weight.detach() + weight.detach() * mask
        return weight * mask

    def forward(self, sensor, query, probe=False):
        size, length = sensor.shape[:2]
        m, d = self.modules_count, self.width
        if length % m:
            raise ValueError("Sensor sequence length must contain whole routing periods")
        # Each group of K columns is genuinely selected for the sensor projections.
        x = sensor.unflatten(1, (-1, m))
        projected = torch.einsum("btpf,pkfd->btpkd", x, self.project[self.route])
        projected = projected + self.offset[self.route]
        values, gate = projected.chunk(2, -1)
        write = (gate - 10 + 9.5 * x[..., VALID, None, None]).sigmoid().clamp(max=.73)
        columns = self.route.reshape(1, 1, m, K, 1).expand_as(values)
        shape = (size, length // m, m, m, d)
        write = write * (~self.dropped[self.route])[..., None]
        keep = 1 - write.new_zeros(shape).scatter(3, columns, write).flatten(1, 2)
        drive = values.new_zeros(shape).scatter(3, columns, write * values.tanh()).flatten(1, 2)
        local = scan(keep, drive)
        previous = torch.cat((torch.zeros_like(local[:, :1]), local[:, :-1]), 1)
        previous = previous * (previous.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        previous = (previous * self.norm).unflatten(1, (-1, m))
        prior = previous.gather(3, columns)
        iw = self.masked(self.internal, self.mask_internal, probe)[self.route]
        cw = self.masked(self.cross, self.mask_cross, probe)[self.route]
        internal = torch.einsum("btpki,pkji->btpkj", prior, iw)
        lateral = torch.einsum("btpmd,pkm->btpkd", previous, cw)
        candidate = (values + internal + lateral).tanh()
        drive = values.new_zeros(shape).scatter(3, columns, candidate * write).flatten(1, 2)
        state = scan(keep, drive)[:, -1]
        return self.read(state, query)

    def read(self, state, query):
        logits = torch.einsum("bmd,mdqc->bmqc", state, self.decoder)
        adjust = torch.einsum("bmd,mdqc->bmqc", state, self.adapter)
        alive = (~self.dropped).view(1, -1, 1, 1) / math.sqrt(self.modules_count)
        old = ((logits + self.bias) * alive).sum(1)
        change = ((adjust + self.bias_adapter) * alive).sum(1)
        request = query[..., 12:16]
        return request @ old + query[..., RULE, None] * (request @ change)

    def read_stream(self, state, query):
        # One batch member and two independent queries. Gather the requested heads.
        state = state * (~self.dropped)[:, None]
        ids = query[0, :, 12:16].argmax(-1)
        old = torch.einsum("md,mdqc->qc", state, self.decoder[:, :, ids])
        change = torch.einsum("md,mdqc->qc", state, self.adapter[:, :, ids])
        alive = (~self.dropped)[:, None, None]
        old = old + (self.bias[:, ids] * alive).sum(0)
        change = change + (self.bias_adapter[:, ids] * alive).sum(0)
        return ((old + query[0, :, RULE, None] * change) / math.sqrt(self.modules_count))[None]

    @torch.no_grad()
    def pack_stream(self):
        """Materialize sparse edge lists per phase; weight lookup lies outside timing."""
        packed = []
        for dest in self.route:
            col, out, source = self.mask_internal[dest].nonzero(as_tuple=True)
            cross_col, cross_in = self.mask_cross[dest].nonzero(as_tuple=True)
            packed.append((dest, self.project[dest], self.offset[dest], self.norm[dest],
                           col, col * self.width + out, source, self.internal[dest[col], out, source],
                           cross_col, cross_in, self.cross[dest[cross_col], cross_in, None]))
        return packed

    def stream_step(self, sensor, state, packed):
        local, prior, memory = state
        dest, proj, bias, norm, col, index, source, weight, crow, cin, cweight = packed
        value, gate = (torch.einsum("f,kfd->kd", sensor, proj) + bias).chunk(2, -1)
        write = (gate - 10 + 9.5 * sensor[VALID]).sigmoid().clamp(max=.73)
        write = write * (~self.dropped[dest])[:, None]
        internal = torch.zeros_like(value).flatten().scatter_add(
            0, index, prior[dest[col], source] * weight).view_as(value)
        cross = torch.zeros_like(value).index_add(0, crow, prior[cin] * cweight)
        memory[dest] = torch.lerp(memory[dest], (value + internal + cross).tanh(), write)
        new = torch.lerp(local[dest], value.tanh(), write)
        local[dest] = new
        prior[dest] = new * (new.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * norm
        return local, prior, memory

    def score(self):
        return (self.mask_internal.sum((1, 2)).float() / self.width +
                self.mask_cross.sum(1).float())

    def hubs(self):
        return self.score().argsort(descending=True, stable=True)[:self.modules_count // 4]

    def active_macs(self):
        active = self.mask_internal.sum((1, 2)) + self.width * self.mask_cross.sum(1)
        local = K * FEATURES * 2 * self.width
        return local + active[self.route].sum(1)

    def decode_macs(self):
        # Two requested heads, two rule branches, eight answer classes.
        return 2 * 2 * self.modules_count * self.width * CLASSES

    def mask_gradients(self):
        for parameter, mask, _ in self.masks():
            parameter.grad.mul_(mask)
        for name, parameter in self.named_parameters():
            if name not in ("internal", "cross"):
                allowed = ~self.protected
                parameter.grad.mul_(allowed.reshape(-1, *([1] * (parameter.ndim - 1))))
        self.internal.grad[self.protected] = 0
        self.cross.grad[self.protected, :] = 0
        self.cross.grad[:, self.protected] = 0

    @torch.no_grad()
    def rewire(self, optimizer, gradients, fraction):
        counts = {}
        for key, (parameter, mask, allowed), gradient in zip(
                ("internal", "cross"), self.masks(), gradients, strict=True):
            changed = global_exchange(mask, parameter, gradient, fraction, allowed)
            parameter.masked_fill_(changed, 0)
            for field in ("exp_avg", "exp_avg_sq"):
                optimizer.state[parameter][field].masked_fill_(changed, 0)
            counts[key] = int(changed.sum()) // 2
        return counts


def mamba_cost(width, state=12, rank=4):
    inner = 2 * width
    return FEATURES * width + inner * (3 * width + 2 * rank + 6 * state)


class MambaSSM(nn.Module):
    """Repository-style no-convolution selective SSM, stable zero-order hold."""
    def __init__(self, width, state=12, rank=4):
        super().__init__()
        inner = 2 * width
        self.width, self.states, self.rank = width, state, rank
        self.embed = nn.Linear(FEATURES, width)
        self.norm = RMSNorm(width)
        self.input = nn.Linear(width, 2 * inner, bias=False)
        self.mix = nn.Linear(inner, rank + 2 * state, bias=False)
        self.delta = nn.Linear(rank, inner)
        nn.init.constant_(self.delta.bias, -5.5)
        self.b_norm, self.c_norm = RMSNorm(state), RMSNorm(state)
        self.rate = nn.Parameter(torch.linspace(math.log(.04), math.log(3), state).repeat(inner, 1))
        self.skip = nn.Parameter(torch.ones(inner))
        self.out = nn.Linear(inner, width, bias=False)
        self.final = RMSNorm(width)
        self.readout = nn.Linear(width, CLASSES)

    def factors(self, token):
        x = self.embed(token)
        u, gate = self.input(self.norm(x)).chunk(2, -1)
        u = F.silu(u)
        dt, b, c = self.mix(u).split((self.rank, self.states, self.states), -1)
        dt = F.softplus(self.delta(dt) + 3 * token[..., VALID, None]).clamp(.00005, .15)
        rate = self.rate.clamp(math.log(.02), math.log(4)).exp()
        log_keep = -dt[..., None] * rate
        drive = (-log_keep.expm1() / rate) * self.b_norm(b).unsqueeze(-2) * u.unsqueeze(-1)
        return x, u, gate, self.c_norm(c), log_keep.exp(), drive

    def features(self, x, u, gate, c, state):
        y = (state * c.unsqueeze(-2)).sum(-1) + self.skip * u
        return self.final(x + self.out(y * F.silu(gate)))

    def result(self, x, u, gate, c, state):
        return self.readout(self.features(x, u, gate, c, state))

    def forward(self, sensor, query):
        *_, keep, drive = self.factors(sensor)
        state = scan(keep, drive)[:, -1, None]
        x, u, gate, c, keep, drive = self.factors(query)
        return self.result(x, u, gate, c, keep * state + drive)

    def stream_step(self, token, state):
        x, u, gate, c, keep, drive = self.factors(token)
        state = keep * state + drive
        self.features(x, u, gate, c, state)
        return state

    def stream_query(self, query, state):
        x, u, gate, c, keep, drive = self.factors(query)
        return self.result(x, u, gate, c, keep * state + drive)


def transformer_cost(width, ff, context):
    return FEATURES * width + 4 * width ** 2 + 3 * width * ff + 2 * width * context


class CausalTransformer(nn.Module):
    """One-layer causal pre-norm transformer, SwiGLU, RoPE, full KV."""
    def __init__(self, width, ff, heads=2):
        super().__init__()
        self.width, self.ff, self.heads = width, ff, heads
        self.dim = width // heads
        self.embed = nn.Linear(FEATURES, width)
        self.norm = RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.qnorm, self.knorm = RMSNorm(self.dim), RMSNorm(self.dim)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.ff_norm = RMSNorm(width)
        self.gate = nn.Linear(width, 2 * ff, bias=False)
        self.down = nn.Linear(ff, width, bias=False)
        self.head = nn.Linear(width, CLASSES)
        inv = torch.arange(0, self.dim, 2) * (-math.log(10000) / self.dim)
        angles = torch.arange(8192)[:, None] * inv.exp()
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)

    def rotary(self, x, positions):
        a, b = x[..., ::2], x[..., 1::2]
        c, s = self.rope_cos[positions], self.rope_sin[positions]
        return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)

    def project(self, token, positions):
        x = self.embed(token)
        q, k, v = self.qkv(self.norm(x)).unflatten(-1, (3, self.heads, self.dim)).unbind(-3)
        q = self.rotary(self.qnorm(q).transpose(-3, -2), positions)
        k = self.rotary(self.knorm(k).transpose(-3, -2), positions)
        return x, q, k, v.transpose(-3, -2)

    def attend(self, x, q, k, v):
        a = F.scaled_dot_product_attention(q, k, v).transpose(-3, -2).flatten(-2)
        x = x + self.attention_out(a)
        gate, up = self.gate(self.ff_norm(x)).chunk(2, -1)
        return self.head(x + self.down(F.silu(gate) * up))

    def forward(self, sensor, query):
        length = sensor.shape[1]
        # Single-layer sensor representations have no descendants except their KV.
        # The two simultaneous requests each append their own token at position length.
        _, _, keys, values = self.project(sensor, slice(length))
        x, q, k, v = self.project(query, length)
        cache_k = torch.cat((keys.unsqueeze(1).expand(-1, 2, -1, -1, -1),
                             k.transpose(1, 2).unsqueeze(-2)), -2)
        cache_v = torch.cat((values.unsqueeze(1).expand(-1, 2, -1, -1, -1),
                             v.transpose(1, 2).unsqueeze(-2)), -2)
        x = x.reshape(-1, 1, self.width)
        q = q.transpose(1, 2).reshape(-1, self.heads, 1, self.dim)
        return self.attend(x, q, cache_k.flatten(0, 1),
                           cache_v.flatten(0, 1)).reshape(-1, 2, CLASSES)

    def stream_step(self, token, keys, values, position):
        x, q, k, v = self.project(token, position)
        keys[:, :, position:position + 1] = k
        values[:, :, position:position + 1] = v
        self.attend(x, q, keys[:, :, :position + 1], values[:, :, :position + 1])

    def stream_query(self, query, keys, values, position):
        answers = []
        for ask in query.split(1, 1):
            x, q, k, v = self.project(ask, position)
            keys[:, :, position:position + 1] = k
            values[:, :, position:position + 1] = v
            answers.append(self.attend(x, q, keys[:, :, :position + 1],
                                       values[:, :, :position + 1]))
        return torch.cat(answers, 1)


def match_dimensions(target, length=EVENT_PREFIX + REF_GAP):
    mamba = min(range(8, 65, 2), key=lambda width: abs(mamba_cost(width) - target))
    # Match mean amortized token MACs, with full context costs reported separately.
    average_context = (length + 1) / 2
    transformer = min(((w, h) for w in range(8, 33, 4) for h in range(w, 6 * w + 1)),
                      key=lambda dims: (abs(transformer_cost(*dims, average_context) - target),
                                        abs(dims[1] / dims[0] - 2)))
    return mamba, transformer


def make_model(arm, seed):
    torch.manual_seed(42791 + seed)
    target = K * WIDTH * (2 * FEATURES + 8)
    mamba, transformer = match_dimensions(target)
    if arm == "mamba_matched":
        return MambaSSM(mamba)
    if arm == "transformer_matched":
        return CausalTransformer(*transformer)
    return FreeTopoMemory(arm, seed)
