"""顺序微柱、四槽工作空间与多时间尺度矩阵记忆。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from runs.neurofield_v1.model import State, Trace, matrix_parameter, matrix_read, project, rms


class NeuroFieldCell(nn.Module):
    """沿首轴保存各柱独立的参数，每拍依序执行。"""
    def __init__(self, width, inner, columns, heads):
        super().__init__()
        self.head_shape = (heads, width // heads)
        self.conv = nn.Parameter(torch.zeros(columns, 4, width))
        self.query = matrix_parameter(columns, width, width)
        self.query_bias = nn.Parameter(torch.empty(columns, width).normal_(std=.10))
        self.think = matrix_parameter(columns, 2 * width, 2 * inner)
        self.down = nn.Parameter(torch.empty(columns, inner, width).normal_(std=1 / math.sqrt(columns * inner)))
        self.write = matrix_parameter(columns, width, 2 * width + 2 * heads)
        self.key_bias = nn.Parameter(torch.empty(columns, width).normal_(std=.10))
        alpha_bias = torch.tensor([0.5, 2.0, 3.0, 4.0])
        if heads != alpha_bias.numel():
            alpha_bias = F.interpolate(alpha_bias[None, None], size=heads, mode="linear", align_corners=True).flatten()
        self.alpha_bias = nn.Parameter(alpha_bias.repeat(columns, 1))
        self.beta_bias = nn.Parameter(torch.zeros(columns, heads))
        self.mem_scale = nn.Parameter(torch.full((columns, width), .25))
        with torch.no_grad():
            self.conv[:, -1].fill_(1.)

    def forward(self, col, c, memory, tail, weights, reference, audit):
        query_weight, think_weight, down_weight, write_weight = weights
        tape = torch.cat((tail, rms(c).unsqueeze(-2)), dim=-2)
        local = (tape * self.conv[col]).sum(-2)
        raw = project(local, query_weight[col], reference).float().unflatten(-1, self.head_shape)
        bias = self.query_bias[col].unflatten(-1, self.head_shape)
        query = F.normalize(raw + bias, dim=-1)
        read = matrix_read(memory, query, reference).flatten(-2)
        read = read * torch.rsqrt(1 + read.square().mean(-1, keepdim=True))
        value, gate = project(torch.cat((local, self.mem_scale[col] * read), dim=-1),
                              think_weight[col], reference).chunk(2, dim=-1)
        u = project(value * F.silu(gate), down_weight[col], reference).float()
        key, value, gates = project(rms(c + u), write_weight[col], reference).float().split(
            (c.size(-1), c.size(-1), 2 * self.head_shape[0]), dim=-1)
        key = F.normalize((key + self.key_bias[col]).unflatten(-1, self.head_shape), dim=-1)
        a, b = gates.chunk(2, dim=-1)
        alpha = (a + self.alpha_bias[col]).sigmoid()
        beta = (b + self.beta_bias[col]).sigmoid()
        error = value.unflatten(-1, self.head_shape) - alpha.unsqueeze(-1) * matrix_read(memory, key, reference)
        damping = torch.rsqrt(1 + .25 * error.square().mean(-1, keepdim=True))
        update = (beta.unsqueeze(-1) * damping * error).unsqueeze(-1) * key.unsqueeze(-2)
        fraction = bias.norm(dim=-1) / (raw.norm(dim=-1) + bias.norm(dim=-1)).clamp_min(1e-8) if audit else None
        return u, alpha[..., None, None] * memory + update, tape[..., 1:, :], alpha, fraction


class NeuroField(nn.Module):
    def __init__(self, width, inner, columns=4, heads=4, slots=4):
        super().__init__()
        if min(width, inner, columns, heads, slots) < 1 or width % heads:
            raise ValueError("形状须为正整数，柱宽须整除头数")
        self.width, self.columns, self.slots = width, columns, slots
        self.heads, self.head_dim = heads, width // heads
        self.cell = NeuroFieldCell(width, inner, columns, heads)
        self.read_signature = nn.Parameter(torch.empty(self.columns, width).normal_(std=.15))
        self.write_signature = nn.Parameter(torch.empty(self.columns, width).normal_(std=.15))
        self.carry_gate = nn.Parameter(torch.empty(slots, width).normal_(std=.10))
        self.layer_scale = nn.Parameter(torch.full((self.columns,), .5))
        self.slot_embed = nn.Parameter(torch.empty(slots, width).normal_(std=.20))

    def initial(self, batch, device):
        memory = torch.zeros(batch, self.columns, self.heads, self.head_dim, self.head_dim, device=device)
        tail = torch.zeros(batch, self.columns, 3, self.width, device=device)
        workspace = torch.zeros(batch, self.slots, self.width, device=device)
        return State(memory, tail, workspace)

    def weights(self, dtype):
        return tuple(getattr(self.cell, name).to(dtype) for name in ("query", "think", "down", "write"))

    def step(self, x, state, reset, weights, reference=False, audit=False):
        memory, tail, workspace = (v.masked_fill(reset[(...,) + (None,) * (v.ndim - 1)], 0.) for v in state)
        highway, workspace = x, workspace * self.carry_gate.sigmoid()
        memories, tails, traces = [], [], []
        for index in range(self.columns):
            col = slice(index, index + 1)
            key_slots = rms(workspace) + self.slot_embed
            address = torch.cat((self.read_signature[col], self.write_signature[col]))
            scores = ((key_slots @ address.T).transpose(1, 2) if reference else
                      (key_slots[:, None] * address[:, None]).sum(-1))
            read, write = (scores * self.width ** -.5).softmax(dim=-1).chunk(2, dim=1)
            mix = read @ workspace if reference else (read[..., None] * workspace[:, None]).sum(-2)
            u, matrix, tape, alpha, bias = self.cell(col, highway[:, None] + mix,
                                                   memory[:, col], tail[:, col], weights, reference, audit)
            delta = (self.layer_scale[col, None] * u).squeeze(1)
            highway = highway + delta
            workspace = workspace + write.transpose(1, 2) * delta[:, None]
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
