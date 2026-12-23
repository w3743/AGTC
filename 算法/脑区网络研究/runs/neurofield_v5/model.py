"""两波并行多时间尺度门控工作空间与多时间尺度矩阵记忆。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from runs.neurofield_v1.model import State, Trace, matrix_parameter, matrix_read, project, rms


class NeuroFieldCell(nn.Module):
    def __init__(self, width, inner, waves, columns, heads):
        super().__init__()
        self.head_shape = (heads, width // heads)
        self.conv = nn.Parameter(torch.zeros(columns, 4, width))
        self.query = matrix_parameter(columns, width, width)
        self.query_bias = nn.Parameter(torch.empty(columns, width).normal_(std=.10))
        self.think = matrix_parameter(columns, 2 * width, 2 * inner)
        self.down = nn.Parameter(torch.empty(columns, inner, width).normal_(std=1 / math.sqrt(waves * inner)))
        self.write = matrix_parameter(columns, width, 2 * width + 2 * heads)
        self.key_bias = nn.Parameter(torch.empty(columns, width).normal_(std=.10))
        alpha_bias = torch.tensor([0.5, 2.0, 3.0, 4.0])
        if heads != alpha_bias.numel():
            alpha_bias = F.interpolate(alpha_bias[None, None], size=heads, mode="linear", align_corners=True).flatten()
        self.alpha_bias = nn.Parameter(alpha_bias.repeat(columns, 1))
        self.beta_bias = nn.Parameter(torch.zeros(columns, heads))
        self.mem_scale = nn.Parameter(torch.ones(columns, width))
        with torch.no_grad():
            self.conv[:, -1].fill_(1.)

    def forward(self, wave, c, memory, tail, weights, reference, audit):
        query_weight, think_weight, down_weight, write_weight = weights
        tape = torch.cat((tail, rms(c).unsqueeze(-2)), dim=-2)
        local = (tape * self.conv[wave]).sum(-2)
        raw = project(local, query_weight[wave], reference).float().unflatten(-1, self.head_shape)
        bias = self.query_bias[wave].unflatten(-1, self.head_shape)
        query = F.normalize(raw + bias, dim=-1)
        read = matrix_read(memory, query, reference).flatten(-2)
        read = read * torch.rsqrt(1 + read.square().mean(-1, keepdim=True))
        value, gate = project(torch.cat((local, self.mem_scale[wave] * read), dim=-1),
                              think_weight[wave], reference).chunk(2, dim=-1)
        u = project(value * F.silu(gate), down_weight[wave], reference).float()
        key, value, gates = project(rms(c + u), write_weight[wave], reference).float().split(
            (c.size(-1), c.size(-1), 2 * self.head_shape[0]), dim=-1)
        key = F.normalize((key + self.key_bias[wave]).unflatten(-1, self.head_shape), dim=-1)
        a, b = gates.chunk(2, dim=-1)
        alpha = (a + self.alpha_bias[wave]).sigmoid()
        beta = (b + self.beta_bias[wave]).sigmoid()
        error = value.unflatten(-1, self.head_shape) - alpha.unsqueeze(-1) * matrix_read(memory, key, reference)
        damping = torch.rsqrt(1 + .25 * error.square().mean(-1, keepdim=True))
        update = (beta.unsqueeze(-1) * damping * error).unsqueeze(-1) * key.unsqueeze(-2)
        fraction = bias.norm(dim=-1) / (raw.norm(dim=-1) + bias.norm(dim=-1)).clamp_min(1e-8) if audit else None
        return u, alpha[..., None, None] * memory + update, tape[..., 1:, :], alpha, fraction


class NeuroField(nn.Module):
    def __init__(self, width, inner, waves=2, cols_per_wave=2, heads=4, slots=4):
        super().__init__()
        if min(width, inner, waves, cols_per_wave, heads, slots) < 1 or width % heads:
            raise ValueError("形状须为正整数，柱宽须整除头数")
        self.width, self.waves, self.cols_per_wave, self.slots = width, waves, cols_per_wave, slots
        self.columns, self.heads, self.head_dim = waves * cols_per_wave, heads, width // heads
        self.cell = NeuroFieldCell(width, inner, waves, self.columns, heads)
        self.read_signature = nn.Parameter(torch.empty(self.columns, width).normal_(std=.15))
        self.write_signature = nn.Parameter(torch.empty(self.columns, width).normal_(std=.15))
        carry_bias = torch.tensor([0.0, 1.5, 3.0, 4.45])
        if slots != carry_bias.numel():
            carry_bias = F.interpolate(carry_bias[None, None], size=slots, mode="linear", align_corners=True).flatten()
        self.carry_gate = nn.Parameter(carry_bias[:, None] + torch.empty(slots, width).normal_(std=.10))
        self.layer_scale = nn.Parameter(torch.ones(self.columns))
        self.slot_embed = nn.Parameter(torch.empty(slots, width).normal_(std=.20))

    def initial(self, batch, device):
        return State(
            torch.zeros(batch, self.columns, self.heads, self.head_dim, self.head_dim, device=device),
            torch.zeros(batch, self.columns, 3, self.width, device=device),
            torch.zeros(batch, self.slots, self.width, device=device),
        )

    def weights(self, dtype):
        return tuple(getattr(self.cell, name).to(dtype) for name in ("query", "think", "down", "write"))

    def step(self, x, state, reset, weights, reference=False, audit=False):
        memory, tail, workspace = (v.masked_fill(reset[(...,) + (None,) * (v.ndim - 1)], 0.) for v in state)
        carry = self.carry_gate.sigmoid()
        highway, workspace = x, workspace * carry
        memories, tails, traces = [], [], []
        for start in range(0, self.columns, self.cols_per_wave):
            wave = slice(start, start + self.cols_per_wave)
            key_slots = rms(workspace) + self.slot_embed
            address = torch.cat((self.read_signature[wave], self.write_signature[wave]))
            scores = (torch.stack([key_slots @ s for s in address.unbind()], dim=1) if reference else
                      (key_slots[:, None] * address[:, None]).sum(-1))
            read, write = (scores * self.width ** -.5).softmax(dim=-1).chunk(2, dim=1)
            mix = read @ workspace if reference else (read[..., None] * workspace[:, None]).sum(-2)
            u, matrix, tape, alpha, bias = self.cell(wave, highway[:, None] + mix,
                                                     memory[:, wave], tail[:, wave], weights, reference, audit)
            delta = self.layer_scale[wave, None] * u
            highway = highway + delta.sum(dim=1)
            workspace = workspace + (1. - carry) * (write.transpose(1, 2) @ delta if reference else
                                                    (write[..., None] * delta.unsqueeze(-2)).sum(dim=1))
            memories.append(matrix)
            tails.append(tape)
            if audit:
                traces.append(Trace(alpha, bias, read, write))
        y = highway + .5 * workspace.mean(dim=1)
        y = y * torch.rsqrt(1 + (y / 1024).square())
        trace = Trace(*(torch.cat(parts, dim=1) for parts in zip(*traces, strict=True))) if audit else None
        return y, State(torch.cat(memories, dim=1), torch.cat(tails, dim=1), workspace), trace

    def forward(self, x, state=None, reset=None, trace=False, reference=False):
        if state is None:
            state = self.initial(len(x), x.device)
        if reset is None:
            reset = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        step = compiled_step if x.is_cuda and not reference else NeuroField.step
        x = x.float()
        dtype = torch.get_autocast_dtype("cuda") if x.is_cuda and torch.is_autocast_enabled("cuda") else x.dtype
        weights = self.weights(dtype)
        outputs, traces = [], []
        with torch.autocast(x.device.type, enabled=False):
            for token, cut in zip(x.unbind(1), reset.unbind(1), strict=True):
                y, state, values = step(self, token, state, cut, weights, reference, trace)
                outputs.append(y)
                if trace:
                    traces.append(values)
        audit = Trace(*(torch.stack(parts, dim=1) for parts in zip(*traces, strict=True))) if trace else None
        return torch.stack(outputs, dim=1), state, audit


compiled_step = torch.compile(NeuroField.step, fullgraph=True, dynamic=False)
