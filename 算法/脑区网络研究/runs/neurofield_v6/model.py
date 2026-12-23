"""NeuroField v6 offline research model with fixed-size streaming state."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .triton_scan import fused_coupled_field_scan, fused_spinor_scan
from .triton_scan import online_coupled_field_scan as online_scan


class StateV6(NamedTuple):
    memory: torch.Tensor       # [B, L, H, d, d]
    hidden: torch.Tensor       # [B, L, H, d]
    spin: torch.Tensor         # [B, L, H, 4], scalar first
    conv_tail: torch.Tensor    # [B, L, 3, width], oldest first
    slow_memory: torch.Tensor  # [B, L, H, d, d]


class TraceV6(NamedTuple):
    alpha: torch.Tensor            # [B, T, L, H]
    beta: torch.Tensor             # [B, T, L, H]
    routing_weights: torch.Tensor  # [B, T, L, columns]
    routing_entropy: torch.Tensor  # [B, T, L], in nats
    spin_norm: torch.Tensor        # [B, T, L, H]


def causal_conv_cut_mask(reset):
    """Mark each historical tap crossed by a reset, oldest tap first."""
    cut = F.pad(reset, (2, 0))
    recent = cut[:, 2:]
    previous = recent | cut[:, 1:-1]
    return torch.stack((previous | cut[:, :-2], previous, recent), dim=-1)


class NeuroFieldV6Layer(nn.Module):
    def __init__(self, width, inner, layers, columns, heads, depth):
        super().__init__()
        self.width, self.inner, self.columns, self.heads = width, inner, columns, heads
        self.head_dim = width // heads
        scale = 1 / math.sqrt(layers)
        self.routing_scale = math.sqrt(columns)
        self.conv_norm = nn.RMSNorm(width, eps=1e-6)
        self.conv_weight = nn.Parameter(torch.empty(width, 4))
        self.in_proj = nn.Linear(width, 6 * width + 2 * heads, bias=False)
        self.spin_in = nn.Linear(width, 4 * heads, bias=False)
        self.q_bias = nn.Parameter(torch.empty(width).normal_(std=.10))
        self.k_bias = nn.Parameter(torch.empty(width).normal_(std=.10))
        half_lives = torch.logspace(math.log10(2), math.log10(256), heads)
        self.alpha_bias = nn.Parameter((-math.log(2) / half_lives).exp().logit())
        self.beta_bias = nn.Parameter(torch.zeros(heads))
        self.z_bias = nn.Parameter(torch.linspace(-0.5, 2.0, heads))
        self.W_h = nn.Parameter(torch.empty(heads, self.head_dim, self.head_dim))
        self.gamma_q = nn.Parameter(torch.full((heads,), .25))
        self.gamma_v = nn.Parameter(torch.full((heads,), .25))
        self.gamma_k = nn.Parameter(torch.full((heads, self.head_dim), .25))
        self.spin_bias = nn.Parameter(torch.zeros(heads, 4))
        self.spin_proj = nn.Parameter(torch.empty(heads, 16, self.head_dim).normal_(std=16 ** -.5))
        # Limit the spin residual throughout training when fewer blocks refine it.
        depth_span = min(1., max(1, layers - 1) / 3)
        self.spin_residual_scale = depth_span ** 6
        spin_gain = .5 * min(1., inner / width)
        self.gamma_s = nn.Parameter(torch.full((heads,), spin_gain * (.1 if depth else 1.)))
        self.register_buffer("spin_eye", torch.eye(4).mul_(.25), persistent=False)
        self.o_proj = nn.Linear(width, width, bias=False)

        self.field_norm = nn.RMSNorm(width, eps=1e-6)
        self.router_w = nn.Parameter(torch.empty(width, columns).normal_(std=width ** -.5))
        self.tau = nn.Parameter(torch.ones(()))
        # Flatten the column axes into GEMM dimensions. The down GEMM sums all weighted columns.
        self.column_up = nn.Linear(width, columns * 2 * inner, bias=False)
        self.column_down = nn.Linear(columns * inner, width, bias=False)
        # Limit the initial correction from columns with a narrow expansion.
        self.layer_scale = nn.Parameter(torch.full((width,), min(1., (2. * inner / width) ** 2)))
        with torch.no_grad():
            self.conv_weight[:, :3].zero_()
            self.conv_weight[:, 3].fill_(1.)
            for recurrent in self.W_h.unbind(0):
                nn.init.orthogonal_(recurrent, gain=.85)
            self.spin_bias[:, 0].fill_(2. if depth else .25)
            if depth == 0:
                self.spin_bias[:2, 0].fill_(.65)
            # Limit the initial recurrent correction with narrow columns.
            readout_gain = min(1., (8. * inner / (5. * width)) ** 2)
            self.o_proj.weight.mul_(scale * readout_gain)
            self.column_down.weight.mul_(scale)

    def causal_conv(self, x, tail, cut_mask):
        norm_x = self.conv_norm(x)
        tape = torch.cat((tail, norm_x), dim=1)
        window = tape.unfold(1, 4, 1)
        tail = tape[:, -3:]
        if cut_mask is not None:
            window = window.masked_fill(F.pad(cut_mask, (0, 1)).unsqueeze(-2), 0)
            # The last tick's taps 1, 2 and 3 are exactly the outgoing tail.
            tail = tail.masked_fill(F.pad(cut_mask[:, -1, 1:], (0, 1)).unsqueeze(-1), 0)
        return (window * self.conv_weight).sum(-1), norm_x, tail

    def forward(self, x, state, reset, cut_mask, clear_slow, trace, reference, online_adapt):
        memory, hidden, spin, tail, slow = state
        local, norm_x, tail = self.causal_conv(x, tail, cut_mask)
        width, heads = self.width, self.heads
        q, k, v, u, z_logit, r_logit, a, b = self.in_proj(local).float().split(
            (width, width, width, width, width, width, heads, heads), dim=-1
        )
        dq_raw = self.spin_in(norm_x).float().unflatten(-1, (heads, 4))
        increment = F.normalize(dq_raw + self.spin_bias, dim=-1, eps=1e-6)
        polarized, free = increment.split((min(2, heads), max(0, heads - 2)), dim=-2)
        scalar, axis = polarized.split((1, 3), dim=-1)
        # Sharpen near-identity and near-half-turn increments without changing
        # the direction of the imaginary axis. The scan renormalizes the result.
        polarized = torch.cat((scalar.pow(3), axis * axis.square().sum(-1, keepdim=True)), dim=-1)
        dq_raw = torch.cat((polarized, free), dim=-2)
        shape = (heads, self.head_dim)
        q = (q + self.q_bias).unflatten(-1, shape)
        k = (k + self.k_bias).unflatten(-1, shape)
        v, u, z_logit, r_logit = (t.unflatten(-1, shape) for t in (v, u, z_logit, r_logit))
        alpha = (a + self.alpha_bias).sigmoid()
        beta = 2. * (b + self.beta_bias).sigmoid()
        z = (z_logit + self.z_bias[:, None]).sigmoid()
        inputs = (q, k, v, alpha, beta, u, z, r_logit, self.W_h, self.gamma_q, self.gamma_v,
                  self.gamma_k, memory, hidden, reset)
        if online_adapt:
            read, memory, hidden, slow = online_scan(*inputs, slow, reference=reference)
        else:
            read, memory, hidden = fused_coupled_field_scan(*inputs, reference=reference)
            if clear_slow is not None:
                slow = slow.masked_fill(clear_slow, 0)
        spin_seq, spin = fused_spinor_scan(dq_raw, torch.zeros_like(self.spin_bias), spin, reset,
                                           reference=reference)
        spin_outer = (spin_seq.unsqueeze(-1) * spin_seq.unsqueeze(-2) - self.spin_eye).flatten(-2)
        spin_read = torch.einsum("bths,hsd->bthd", spin_outer, self.spin_proj)
        spin_gain = self.spin_residual_scale * self.gamma_s
        combined = read + spin_gain[:, None] * spin_read
        x = x + self.o_proj(combined.flatten(-2))

        normalized = self.field_norm(x)
        logits = (normalized @ self.router_w).float() / self.tau.clamp_min(.1)
        weights = logits.softmax(dim=-1)
        up = self.column_up(normalized).unflatten(-1, (self.columns, 2 * self.inner))
        gate, value = up.chunk(2, dim=-1)
        columns = F.silu(gate) * value
        weighted = columns * (self.routing_scale * weights.to(columns.dtype).unsqueeze(-1))
        x = x + self.layer_scale * self.column_down(weighted.flatten(-2))
        audit = None
        if trace:
            entropy = -(weights * logits.log_softmax(dim=-1)).sum(-1)
            audit = TraceV6(alpha, beta, weights, entropy, spin_seq.norm(dim=-1))
        return x, StateV6(memory, hidden, spin, tail, slow), audit


class NeuroFieldV6(nn.Module):
    def __init__(self, width, inner, layers=4, columns=4, heads=4):
        super().__init__()
        if min(width, inner, layers, columns, heads) < 1 or width % heads or width // heads > 32:
            raise ValueError("Use positive dimensions and width = heads * d with 1 <= d <= 32")
        self.width, self.inner, self.layers, self.columns, self.heads = width, inner, layers, columns, heads
        self.head_dim = width // heads
        self.blocks = nn.ModuleList(
            NeuroFieldV6Layer(width, inner, layers, columns, heads, depth) for depth in range(layers)
        )

    def initial(self, batch, device):
        shape = (batch, self.layers, self.heads, self.head_dim, self.head_dim)
        spin = torch.zeros(batch, self.layers, self.heads, 4, device=device, dtype=torch.float32)
        spin[..., 0] = 1.
        return StateV6(torch.zeros(shape, device=device, dtype=torch.float32),
                       torch.zeros(shape[:-1], device=device, dtype=torch.float32),
                       spin,
                       torch.zeros(batch, self.layers, 3, self.width, device=device, dtype=torch.float32),
                       torch.zeros(shape, device=device, dtype=torch.float32))

    def forward(self, x, state=None, reset=None, trace=False, reference=False, online_adapt=False):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not online_adapt):
            return self._forward(x, state, reset, trace, reference, online_adapt)

    def _forward(self, x, state, reset, trace, reference, online_adapt):
        tick = x.ndim == 2
        x = (x.unsqueeze(1) if tick else x).float()
        batch, steps, _ = x.shape
        if state is None:
            state = self.initial(batch, x.device)
        if not steps:
            audit = TraceV6(x.new_empty((batch, 0, self.layers, self.heads)),
                            x.new_empty((batch, 0, self.layers, self.heads)),
                            x.new_empty((batch, 0, self.layers, self.columns)),
                            x.new_empty((batch, 0, self.layers)),
                            x.new_empty((batch, 0, self.layers, self.heads))) if trace else None
            return x, StateV6(*(t.detach() for t in state)) if online_adapt else state, audit

        cut_mask = clear_slow = None
        if reset is not None:
            reset = reset.to(device=x.device, dtype=torch.bool)
            if reset.shape == (batch,):
                reset = F.pad(reset[:, None], (0, steps - 1))
            if reset.shape != (batch, steps):
                raise ValueError(f"Expected reset shape {(batch, steps)} or {(batch,)}, got {tuple(reset.shape)}")
            cut_mask = causal_conv_cut_mask(reset)
            if not online_adapt:
                clear_slow = reset.any(dim=1)[:, None, None, None]

        states, traces = [], []
        for layer, block in enumerate(self.blocks):
            local_state = StateV6(*(tensor[:, layer] for tensor in state))
            x, next_state, audit = block(x, local_state, reset, cut_mask, clear_slow,
                                         trace, reference, online_adapt)
            states.append(next_state)
            if trace:
                traces.append(audit)
        state = StateV6(*(torch.stack(parts, dim=1) for parts in zip(*states, strict=True)))
        audit = TraceV6(*(torch.stack(parts, dim=2) for parts in zip(*traces, strict=True))) if trace else None
        x = x * torch.rsqrt(1 + (x / 1024).square())
        return (x[:, 0] if tick else x), state, audit
