"""Pure-PyTorch OrthoBench baselines with fixed-size, batch-first streaming state.

The backbone consumes [B, T, W] or [B, W]. A reset in [B, T] clears the
selected row's history before processing that tick. A [B] mask resets at
the first tick of a call. State is a flat tuple of tensors with leading
batch dimension, so PPO can slice, save and restore environments by row.
"""

import argparse
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class Task(NamedTuple):
    inputs: int
    outputs: int
    length: int
    budget: int
    context: int
    tokens: bool = False


TASKS = {
    "A4": Task(12, 12, 32, 163_000, 128, True),
    "MQAR-256": Task(128, 64, 256, 300_000, 512, True),
    "Patch-CIFAR-10": Task(48, 10, 64, 300_000, 64),
    "ETTm1-H96": Task(7, 7, 96, 210_000, 96),
    "LunarLander-v3": Task(8, 4, 32, 62_500, 1024),
    "Parity": Task(2, 2, 32, 163_000, 256, True),
}


class Config(NamedTuple):
    width: int
    depth: int
    inner: int
    heads: int


# The four-head configurations include the complete task model in the budget.
# Width and inner size were tuned on meta with the task recipes' layer depths.
GEOMETRY = {
    "RoPE-Transformer": {
        "A4": Config(64, 4, 128, 4),
        "MQAR-256": Config(88, 4, 152, 4),
        "Patch-CIFAR-10": Config(104, 3, 176, 4),
        "ETTm1-H96": Config(72, 4, 136, 4),
        "LunarLander-v3": Config(56, 2, 112, 4),
        "Parity": Config(64, 4, 128, 4),
    },
    "GatedDeltaNet": {
        "A4": Config(64, 4, 96, 4),
        "MQAR-256": Config(80, 4, 152, 4),
        "Patch-CIFAR-10": Config(92, 3, 192, 4),
        "ETTm1-H96": Config(64, 4, 144, 4),
        "LunarLander-v3": Config(52, 2, 104, 4),
        "Parity": Config(60, 4, 120, 4),
    },
    "RWKV7": {
        "A4": Config(60, 4, 120, 4),
        "MQAR-256": Config(80, 4, 160, 4),
        "Patch-CIFAR-10": Config(96, 3, 168, 4),
        "ETTm1-H96": Config(68, 4, 120, 4),
        "LunarLander-v3": Config(52, 2, 104, 4),
        "Parity": Config(60, 4, 120, 4),
    },
    "Mamba2": {
        "A4": Config(80, 4, 152, 4),
        "MQAR-256": Config(104, 4, 208, 4),
        "Patch-CIFAR-10": Config(120, 3, 256, 4),
        "ETTm1-H96": Config(104, 4, 144, 4),
        "LunarLander-v3": Config(64, 2, 144, 4),
        "Parity": Config(80, 4, 152, 4),
    },
}


def rms(width):
    return nn.RMSNorm(width, eps=1e-6)


# Keep input-dependent decay near its calibrated half-life at initialization.
DECAY_PROJECTION_INIT_SCALE = 0.1


def initial_decay_rates(count, slowest_retention):
    # Even spacing on a log scale gives each head or channel a distinct half-life.
    return torch.logspace(math.log10(-math.log(0.80)), math.log10(-math.log(slowest_retention)), count)


def inverse_softplus(value):
    return value + (-torch.expm1(-value)).log()


def clear_rows(value, reset):
    mask = reset.reshape(reset.shape[0], *([1] * (value.ndim - 1)))
    return value.masked_fill(mask, 0)


class SwiGLU(nn.Module):
    def __init__(self, width, inner):
        super().__init__()
        self.input = nn.Linear(width, 2 * inner, bias=False)
        self.output = nn.Linear(inner, width, bias=False)

    def forward(self, x):
        gate, value = self.input(x).chunk(2, dim=-1)
        return self.output(F.silu(gate) * value)


class ShortConv(nn.Module):
    """Depthwise causal convolution with three stored raw input taps per channel."""

    def __init__(self, channels):
        super().__init__()
        self.history_shape = (channels, 3)
        self.conv = nn.Conv1d(channels, channels, 4, groups=channels)

    def forward(self, x, history, reset):
        weight = self.conv.weight[:, 0]
        activated = []
        for value, cut in zip(x.unbind(1), reset.unbind(1), strict=True):
            history = clear_rows(history, cut)
            window = torch.cat((history, value.unsqueeze(-1)), dim=-1)
            activated.append(F.silu((window * weight).sum(-1) + self.conv.bias))
            history = window[..., 1:]
        return torch.stack(activated, dim=1), history


class RoPETransformer(nn.Module):
    def __init__(self, config, context):
        super().__init__()
        width, _, inner, heads = config
        self.heads, self.size, self.context = heads, width // heads, context
        self.cache_shape = (heads, context, self.size)
        inv_freq = 10_000.0 ** (-torch.arange(0, self.size, 2, dtype=torch.float32) / self.size)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.norm = rms(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm, self.k_norm = rms(self.size), rms(self.size)
        self.output = nn.Linear(width, width, bias=False)
        self.ff_norm, self.ff = rms(width), SwiGLU(width, inner)

    def initial(self, batch, device, dtype):
        shape = (batch, *self.cache_shape)
        return (torch.zeros(shape, device=device, dtype=dtype),
                torch.zeros(shape, device=device, dtype=dtype),
                torch.zeros(batch, device=device, dtype=torch.long))

    def rotate(self, x, position):
        angle = position[:, None, :, None] * self.inv_freq.float()
        cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def forward(self, x, state, reset):
        batch, steps, width = x.shape
        q, k, v = self.qkv(self.norm(x)).view(batch, steps, 3, self.heads, self.size).unbind(2)
        q, k, v = self.q_norm(q).transpose(1, 2), self.k_norm(k).transpose(1, 2), v.transpose(1, 2)
        tick = torch.arange(steps, device=x.device)
        if state is None and reset is None and steps <= self.context:
            position = tick.unsqueeze(0)
            k = self.rotate(k, position)
            y = F.scaled_dot_product_attention(self.rotate(q, position), k, v, is_causal=True)
            padding = (0, 0, self.context - steps, 0)
            age = torch.full((batch,), steps, device=x.device, dtype=torch.long)
            next_state = F.pad(k, padding), F.pad(v, padding), age
        else:
            if state is None:
                state = self.initial(batch, x.device, v.dtype)
            past_k, past_v, age = state
            if reset is None:
                last_reset = torch.full((batch, steps), -1, device=x.device, dtype=torch.long)
            else:
                last_reset = torch.where(reset, tick, -1).cummax(dim=1).values
                past_k, past_v = clear_rows(past_k, reset[:, 0]), clear_rows(past_v, reset[:, 0])
            position = torch.where(last_reset >= 0, tick - last_reset, age[:, None] + tick)
            first_key = torch.where(last_reset >= 0, last_reset, -age[:, None])
            first_key = torch.maximum(first_key, tick - self.context + 1)
            key_tick = torch.arange(-self.context, steps, device=x.device)
            visible = (key_tick <= tick[:, None]) & (key_tick >= first_key.unsqueeze(-1))
            k = self.rotate(k, position)
            k = torch.cat((past_k.to(k.dtype), k), dim=2)
            v = torch.cat((past_v.to(v.dtype), v), dim=2)
            y = F.scaled_dot_product_attention(self.rotate(q, position), k, v, attn_mask=visible[:, None])
            age = position[:, -1] + 1
            invalid = key_tick[-self.context:] < steps - age[:, None]
            # Keep the most recent keys right-aligned and physically zero every unused slot.
            next_state = (k[:, :, -self.context:].masked_fill(invalid[:, None, :, None], 0),
                          v[:, :, -self.context:].masked_fill(invalid[:, None, :, None], 0), age)
        x = x + self.output(y.transpose(1, 2).reshape(batch, steps, width))
        return x + self.ff(self.ff_norm(x)), next_state


class GatedDeltaNet(nn.Module):
    _version = 2

    def __init__(self, config, context):
        super().__init__()
        width, _, inner, heads = config
        self.heads, self.size = heads, width // heads
        self.norm = rms(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.conv = ShortConv(3 * width)
        self.gates = nn.Linear(width, 2 * heads, bias=True)
        alpha_rates = torch.arange(heads, 0, -1, dtype=torch.float32)
        self.alpha_log = nn.Parameter(alpha_rates.log())
        self.gate = nn.Linear(width, width)
        alpha_steps = initial_decay_rates(heads, 0.996) / alpha_rates
        with torch.no_grad():
            self.gates.weight[:heads].mul_(DECAY_PROJECTION_INIT_SCALE)
            self.gates.bias[:heads].copy_(inverse_softplus(alpha_steps))
            self.gate.bias.fill_(1.0)
        self.read_norm = rms(self.size)
        self.output = nn.Linear(width, width, bias=False)
        self.ff_norm, self.ff = rms(width), SwiGLU(width, inner)

    def initial(self, batch, device, dtype):
        return (torch.zeros((batch, self.heads, self.size, self.size), device=device, dtype=dtype),
                torch.zeros((batch, *self.conv.history_shape), device=device, dtype=dtype))

    def forward(self, x, state, reset):
        memory, history = state
        h = self.norm(x)
        qkv, history = self.conv(self.qkv(h), history, reset)
        q, k, v = qkv.unflatten(-1, (3, self.heads, self.size)).unbind(2)
        q, k = F.normalize(q, dim=-1, eps=1e-6), F.normalize(k, dim=-1, eps=1e-6)
        alpha, beta = self.gates(h).chunk(2, dim=-1)
        alpha, beta = (-self.alpha_log.exp() * F.softplus(alpha)).exp(), beta.sigmoid()
        reads = []
        for qt, kt, vt, decay, write, cut in zip(*(t.unbind(1) for t in (q, k, v, alpha, beta, reset)),
                                                 strict=True):
            # State is [key, value]. Decay first, then replace along the normalized key.
            memory = clear_rows(memory, cut) * decay[..., None, None]
            predicted = (kt.unsqueeze(-1) * memory).sum(-2)
            delta = write.unsqueeze(-1) * (vt - predicted)
            memory = memory + kt.unsqueeze(-1) * delta.unsqueeze(-2)
            reads.append((qt.unsqueeze(-1) * memory).sum(-2))
        read = self.read_norm(torch.stack(reads, dim=1)).flatten(-2)
        x = x + self.output(read * F.silu(self.gate(h)))
        return x + self.ff(self.ff_norm(x)), (memory, history)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        bias_key, weight_key = prefix + "gate.bias", prefix + "gate.weight"
        if local_metadata.get("version", 1) < 2 and bias_key not in state_dict and weight_key in state_dict:
            # Checkpoints from the bias-free projection use a zero output-gate offset.
            weight = state_dict[weight_key]
            state_dict[bias_key] = weight.new_zeros(weight.shape[0])
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)


def lagged_delta(x, previous, reset):
    lagged = torch.cat((previous.unsqueeze(1), x[:, :-1]), dim=1)
    return lagged.masked_fill(reset.unsqueeze(-1), 0) - x


class RWKV7(nn.Module):
    decay_scale = 0.6

    def __init__(self, config, context):
        super().__init__()
        width, _, inner, heads = config
        self.width, self.heads, self.size = width, heads, width // heads
        self.norm = rms(width)
        self.mix = nn.Parameter(torch.linspace(0.1, 0.6, 6).unsqueeze(1).repeat(1, width))
        self.receptance = nn.Linear(width, width, bias=False)
        self.decay = nn.Linear(width, width)
        with torch.no_grad():
            self.decay.weight.mul_(DECAY_PROJECTION_INIT_SCALE)
            self.decay.bias.copy_((initial_decay_rates(width, 0.995) / self.decay_scale).logit())
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.rate = nn.Linear(width, width)
        self.gate = nn.Linear(width, width)
        self.remove_scale = nn.Parameter(torch.ones(heads, self.size))
        self.write_scale = nn.Parameter(torch.full((heads, self.size), 0.5))
        self.read_norm = rms(self.size)
        self.output = nn.Linear(width, width, bias=False)
        self.channel_norm = rms(width)
        self.channel_mix = nn.Parameter(torch.full((width,), 0.25))
        self.channel_in = nn.Linear(width, inner, bias=False)
        self.channel_out = nn.Linear(inner, width, bias=False)

    def initial(self, batch, device, dtype):
        return (torch.zeros((batch, self.heads, self.size, self.size), device=device, dtype=dtype),
                torch.zeros((batch, self.width), device=device, dtype=dtype),
                torch.zeros((batch, self.width), device=device, dtype=dtype))

    def forward(self, x, state, reset):
        memory, previous_time, previous_channel = state
        h = self.norm(x)
        delta = lagged_delta(h, previous_time, reset)
        xr, xw, xk, xv, xa, xg = (h + delta * weight for weight in self.mix.unbind(0))
        split = (self.heads, self.size)
        r = self.receptance(xr).unflatten(-1, split)
        w = (-self.decay_scale * self.decay(xw).sigmoid()).exp().unflatten(-1, split)
        key = self.key(xk).unflatten(-1, split)
        v = self.value(xv).unflatten(-1, split)
        a = self.rate(xa).sigmoid().unflatten(-1, split)
        remove = F.normalize(key * self.remove_scale, dim=-1, eps=1e-6)
        write = key * (1 + (a - 1) * self.write_scale)
        adjust = remove * a
        reads = []
        for rt, wt, kt, at, bt, vt, cut in zip(*(t.unbind(1) for t in (r, w, remove, adjust, write, v, reset)),
                                               strict=True):
            # State is [value, key]. Apply diag(w) - k a^T to the previous state.
            memory = clear_rows(memory, cut)
            removed = (memory * kt.unsqueeze(-2)).sum(-1)
            memory = (memory * wt.unsqueeze(-2) - removed.unsqueeze(-1) * at.unsqueeze(-2)
                      + vt.unsqueeze(-1) * bt.unsqueeze(-2))
            reads.append((memory * rt.unsqueeze(-2)).sum(-1))
        read = self.read_norm(torch.stack(reads, dim=1)).flatten(-2)
        x = x + self.output(read * self.gate(xg).sigmoid())
        channel = self.channel_norm(x)
        mixed = channel + self.channel_mix * lagged_delta(channel, previous_channel, reset)
        # A small negative slope preserves a gradient even on the two-token Parity vocabulary.
        channel_features = F.leaky_relu(self.channel_in(mixed), negative_slope=0.01).square()
        x = x + self.channel_out(channel_features)
        return x, (memory, h[:, -1], channel[:, -1])


class Mamba2(nn.Module):
    def __init__(self, config, context):
        super().__init__()
        width, _, inner, heads = config
        self.inner, self.heads, self.size, self.order = inner, heads, inner // heads, 16
        self.norm = rms(width)
        self.conv_channels = inner + 2 * self.order
        self.input = nn.Linear(width, inner + self.conv_channels + heads, bias=False)
        self.conv = ShortConv(self.conv_channels)
        a_rates = torch.arange(heads, 0, -1, dtype=torch.float32)
        dt = initial_decay_rates(heads, 0.995) / a_rates
        self.dt_bias = nn.Parameter(inverse_softplus(dt))
        self.a_log = nn.Parameter(a_rates.log())
        with torch.no_grad():
            self.input.weight[-heads:].mul_(DECAY_PROJECTION_INIT_SCALE)
        self.skip = nn.Parameter(torch.ones(heads))
        self.read_norm = rms(inner)
        self.output = nn.Linear(inner, width, bias=False)

    def initial(self, batch, device, dtype):
        return (torch.zeros((batch, self.heads, self.size, self.order), device=device, dtype=dtype),
                torch.zeros((batch, *self.conv.history_shape), device=device, dtype=dtype))

    def forward(self, x, state, reset):
        memory, history = state
        gate, projected, dt = self.input(self.norm(x)).split((self.inner, self.conv_channels, self.heads), dim=-1)
        projected, history = self.conv(projected, history, reset)
        signal, b, c = projected.split((self.inner, self.order, self.order), dim=-1)
        signal = signal.unflatten(-1, (self.heads, self.size))
        dt = F.softplus(dt + self.dt_bias)
        decay = (-dt * self.a_log.exp()).exp()
        reads = []
        for u, bt, ct, step, wt, cut in zip(*(t.unbind(1) for t in (signal, b, c, dt, decay, reset)),
                                           strict=True):
            # SSD uses a scalar transition per head and shares B and C across heads.
            write = (step.unsqueeze(-1) * u).unsqueeze(-1) * bt[:, None, None, :]
            memory = clear_rows(memory, cut) * wt[..., None, None] + write
            reads.append((memory * ct[:, None, None, :]).sum(-1))
        read = torch.stack(reads, dim=1) + signal * self.skip[None, None, :, None]
        return x + self.output(self.read_norm(read.flatten(-2) * F.silu(gate))), (memory, history)


BLOCKS = {"RoPE-Transformer": RoPETransformer, "GatedDeltaNet": GatedDeltaNet,
          "RWKV7": RWKV7, "Mamba2": Mamba2}


class SequenceAdapter(nn.Module):
    def __init__(self, family, config, context):
        super().__init__()
        self.width = config.width
        self.attention = family == "RoPE-Transformer"
        self.state_size = 3 if self.attention or family == "RWKV7" else 2
        self.blocks = nn.ModuleList(BLOCKS[family](config, context) for _ in range(config.depth))

    def initial(self, batch, device, dtype=None):
        if dtype is None:
            dtype = self.blocks[0].norm.weight.dtype
        return tuple(tensor for block in self.blocks for tensor in block.initial(batch, device, dtype))

    def forward(self, x, state=None, reset=None, cache=False):
        # Existing benchmark adapters accept cache. The fixed-size state is always returned.
        single_tick = x.ndim == 2
        if single_tick:
            x = x.unsqueeze(1)
        batch, steps, _ = x.shape
        if steps == 0:
            return x, self.initial(batch, x.device, x.dtype) if state is None else state
        if reset is not None:
            reset = reset.to(device=x.device, dtype=torch.bool)
            if reset.shape == (batch,):
                reset = F.pad(reset[:, None], (0, steps - 1))
            elif reset.shape != (batch, steps):
                raise ValueError(f"expected reset shape {(batch, steps)} or {(batch,)}, got {tuple(reset.shape)}")
        if not self.attention:
            if state is None:
                state = self.initial(batch, x.device, x.dtype)
            if reset is None:
                reset = torch.zeros((batch, steps), dtype=torch.bool, device=x.device)
        next_state = []
        for i, block in enumerate(self.blocks):
            offset = i * self.state_size
            layer_state = None if state is None else state[offset:offset + self.state_size]
            x, layer_state = block(x, layer_state, reset)
            next_state.extend(layer_state)
        return (x[:, 0] if single_tick else x), tuple(next_state)


# Task heads mirror the existing recipes without importing their dataset and training dependencies.
class SequenceModel(nn.Module):
    def __init__(self, backbone, task):
        super().__init__()
        self.task, self.backbone = task, backbone
        self.input = nn.Embedding(task.inputs, backbone.width)
        self.norm = rms(backbone.width)
        self.output = nn.Linear(backbone.width, task.outputs)

    def forward(self, x, select=None):
        h, _ = self.backbone(self.input(x))
        if select is not None:
            h = h[select]
        return self.output(self.norm(h))


class Classifier(nn.Module):
    def __init__(self, backbone, task):
        super().__init__()
        self.backbone = backbone
        self.embed = nn.Linear(task.inputs, backbone.width)
        self.head = nn.Linear(backbone.width, task.outputs)

    def forward(self, patches):
        h, _ = self.backbone(self.embed(patches))
        return self.head(h[:, -16:].mean(dim=1))


class RevIN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def normalize(self, x):
        mean = x.mean(dim=1, keepdim=True).detach()
        scale = (x.var(dim=1, unbiased=False, keepdim=True) + 1e-5).sqrt().detach()
        return (x - mean) / scale * self.gain + self.bias, (mean, scale)

    def denormalize(self, y, stats):
        mean, scale = stats
        return (y - self.bias) / (self.gain + 1e-10) * scale + mean


class Forecast(nn.Module):
    def __init__(self, backbone, task):
        super().__init__()
        self.backbone = backbone
        self.revin = RevIN(task.inputs)
        self.input = nn.Linear(task.inputs, backbone.width)
        self.norm = rms(backbone.width)
        self.channel = nn.Linear(backbone.width, task.outputs)
        self.temporal = nn.Linear(task.length, 96)

    def forward(self, x):
        x, stats = self.revin.normalize(x)
        h, _ = self.backbone(self.input(x))
        y = self.channel(self.norm(h))
        return self.revin.denormalize(self.temporal(y.transpose(1, 2)).transpose(1, 2), stats)


class LanderPolicy(nn.Module):
    gaussian = False

    def __init__(self, family, core, task):
        super().__init__()
        self.family, self.core = family, core
        self.enc = nn.Linear(task.inputs, core.width)
        self.actor = nn.Linear(core.width, task.outputs)
        self.value = nn.Linear(core.width, 1)
        if self.actor.weight.device.type != "meta":
            nn.init.orthogonal_(self.actor.weight, gain=0.01)
            nn.init.orthogonal_(self.value.weight)
            nn.init.zeros_(self.actor.bias)
            nn.init.zeros_(self.value.bias)

    def initial(self, batch, device):
        return self.core.initial(batch, device)

    def forward(self, obs, reset=None, state=None, trace=False):
        h, state = self.core(self.enc(obs).tanh(), state, reset)
        return self.actor(h), self.value(h).squeeze(-1), state, None


def make_sota_model(family, task):
    """Build a parameter-matched model using the existing task's call convention."""
    spec = TASKS[task]
    backbone = SequenceAdapter(family, GEOMETRY[family][task], spec.context)
    if task == "LunarLander-v3":
        return LanderPolicy(family, backbone, spec)
    if task == "Patch-CIFAR-10":
        return Classifier(backbone, spec)
    if task == "ETTm1-H96":
        return Forecast(backbone, spec)
    return SequenceModel(backbone, spec)


def geometry():
    counts = {}
    with torch.device("meta"):
        for family in BLOCKS:
            for task, spec in TASKS.items():
                count = sum(p.numel() for p in make_sota_model(family, task).parameters())
                if 20 * abs(count - spec.budget) >= spec.budget:
                    raise AssertionError(f"{family} / {task}: {count:,} outside ±5% of {spec.budget:,}")
                counts[family, task] = count
    return counts


def check_tensor(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)


def check_state(actual, expected):
    for received, reference in zip(actual, expected, strict=True):
        check_tensor(received, reference)
        if torch.count_nonzero(received[reference == 0]):
            raise AssertionError("Unused state slots were not exactly zero")


@torch.no_grad()
def check_stream(core):
    batch, steps = 3, 10
    x = torch.randn(batch, steps, core.width)
    _, initial = core(torch.randn(batch, 4, core.width))
    reset = torch.zeros(batch, steps, dtype=torch.bool)
    reset[0, (0, 4)], reset[1, (3, 7)] = True, True

    whole, final = core(x, initial, reset)
    state, outputs = initial, []
    for t in range(steps):
        y, state = core(x[:, t], state, reset[:, t])
        outputs.append(y)
    check_tensor(torch.stack(outputs, dim=1), whole)
    check_state(state, final)

    first, middle = core(x[:, :5], initial, reset[:, :5])
    rest, state = core(x[:, 5:], middle, reset[:, 5:])
    check_tensor(torch.cat((first, rest), dim=1), whole)
    check_state(state, final)

    for row, segments in enumerate((((0, 4), (4, steps)), ((3, 7), (7, steps)))):
        for start, end in segments:
            fresh, fresh_state = core(x[row:row + 1, start:end])
            check_tensor(whole[row:row + 1, start:end], fresh)
            if end == steps:
                check_state(tuple(s[row:row + 1] for s in final), fresh_state)
    untouched, untouched_state = core(x[2:], tuple(s[2:] for s in initial))
    check_tensor(whole[2:], untouched)
    check_state(tuple(s[2:] for s in final), untouched_state)

    # A reset must discard input state even if the previous episode corrupted it.
    poison = tuple(s.masked_fill(reset[:, :1].reshape(batch, *([1] * (s.ndim - 1))), torch.nan)
                   if s.is_floating_point() else s for s in initial)
    tick, state = core(x[:, 0], poison, reset[:, 0])
    fresh, fresh_state = core(x[:1, 0], core.initial(1, x.device))
    check_tensor(tick[:1], fresh)
    check_state(tuple(s[:1] for s in state), fresh_state)


def check_model(family, task, expected_parameters):
    spec = TASKS[task]
    batch = 3
    steps = spec.context if spec.tokens else spec.length
    model = make_sota_model(family, task)
    if sum(p.numel() for p in model.parameters()) != expected_parameters:
        raise AssertionError("CPU parameter count differs from meta geometry")

    if spec.tokens:
        # Ensure that every embedding row receives a gradient.
        tokens = (torch.randperm(batch * steps) % spec.inputs).view(batch, steps)
        output = model(tokens)
        outputs = ((output, (batch, steps, spec.outputs)),)
        with torch.no_grad():
            selection = (torch.arange(batch), torch.tensor([3, 11, steps - 1]))
            check_tensor(model(tokens, selection), output[selection])
    else:
        inputs = torch.randn(batch, steps, spec.inputs)
        if task == "LunarLander-v3":
            reset = torch.zeros(batch, steps, dtype=torch.bool)
            reset[0, 0], reset[1, 7] = True, True
            logits, value, state, _ = model(inputs, reset, model.initial(batch, inputs.device))
            outputs = ((logits, (batch, steps, spec.outputs)), (value, (batch, steps)))
            with torch.no_grad():
                single = model(inputs[:1, :1], reset[:1, :1], tuple(t[:1] for t in state))
                check_tensor(single[0], logits[:1, :1])
                check_tensor(single[1], value[:1, :1])
        elif task == "ETTm1-H96":
            outputs = ((model(inputs), (batch, 96, spec.outputs)),)
        else:
            outputs = ((model(inputs), (batch, spec.outputs)),)

    for output, shape in outputs:
        if tuple(output.shape) != shape or not torch.isfinite(output).all():
            raise AssertionError(f"expected finite output with shape {shape}, got {tuple(output.shape)}")
    sum((output * torch.randn_like(output)).mean() for output, _ in outputs).backward()
    for name, p in model.named_parameters():
        if p.grad is None or not torch.isfinite(p.grad).all() or not torch.all(p.grad != 0):
            raise AssertionError(f"missing, nonfinite or zero gradient in {name}")
    check_stream(model.core if task == "LunarLander-v3" else model.backbone)


def smoke(counts):
    torch.set_num_threads(1)
    with torch.device("cpu"):
        for (family, task), count in counts.items():
            torch.random.default_generator.manual_seed(20261205)
            try:
                check_model(family, task, count)
            except AssertionError as error:
                raise AssertionError(f"{family} / {task}: {error}") from error
            print(f"PASS  {family:<17} {task}", flush=True)
        # Exercise actual window eviction as well as reset, independent of task lengths.
        check_stream(SequenceAdapter("RoPE-Transformer", Config(16, 2, 32, 4), 4))
    print(f"CPU smoke passed for all {len(counts)} models and KV window eviction.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("geometry", "smoke"))
    command = parser.parse_args().command
    counts = geometry()
    if command == "geometry":
        print(f"{'Family':<17} {'Task':<16} {'W/D/I/H':<14} {'Parameters':>10} {'Budget':>9} {'Delta':>8}")
        for (family, task), count in counts.items():
            shape = "/".join(map(str, GEOMETRY[family][task]))
            budget = TASKS[task].budget
            print(f"{family:<17} {task:<16} {shape:<14} {count:>10,} {budget:>9,} {count / budget - 1:>+8.2%}")
    else:
        smoke(counts)


if __name__ == "__main__":
    main()
