"""非线性快权重微柱、活工作空间和直通残差高速路。"""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from runs.neurofield_v1.model import State, Trace, matrix_parameter, rms


class NeuroFieldCell(nn.Module):
    """独立柱参数沿首轴堆叠，逐柱执行同一读、思、写方程。"""

    def __init__(self, width, inner, columns, heads):
        super().__init__()
        self.heads, self.head_dim = heads, width // heads
        self.conv = nn.Parameter(torch.zeros(columns, 4, width))
        self.query = matrix_parameter(columns, width, width)
        self.query_bias = nn.Parameter(torch.empty(columns, width).normal_(std=.10))
        self.think = matrix_parameter(columns, 2 * width, 2 * inner)
        self.down = matrix_parameter(columns, inner, width)
        self.write = matrix_parameter(columns, width, 2 * width + 2 * heads)
        self.key_bias = nn.Parameter(torch.empty(columns, width).normal_(std=.10))
        self.gate_bias = nn.Parameter(torch.zeros(columns, 2 * heads))
        with torch.no_grad():
            self.conv[:, -1].fill_(1.)
            self.gate_bias[:, :heads].fill_(2.)

    def forward(self, i, c, memory, tail, awake, weights, reference=False, audit=False):
        query_weight, think_weight, down_weight, write_weight = weights
        shape = (self.heads, self.head_dim)

        def project(source, weight):
            return source.to(weight.dtype) @ weight[i]

        def read_matrix(address):
            if reference:
                return (memory @ address.unsqueeze(-1)).squeeze(-1)
            return (memory * address.unsqueeze(-2)).sum(-1)

        tape = torch.cat((tail, rms(c).unsqueeze(1)), dim=1)
        local = (tape * self.conv[i]).sum(1)
        raw_query = project(local, query_weight).float().unflatten(-1, shape)
        query_bias = self.query_bias[i].unflatten(-1, shape)
        query = F.normalize(raw_query + query_bias, dim=-1)
        raw_read = read_matrix(query).flatten(-2)
        read = raw_read * torch.rsqrt(1 + raw_read.square().mean(-1, keepdim=True))
        value, gate = project(torch.cat((local, read), dim=-1), think_weight).chunk(2, dim=-1)
        u = project(value * F.silu(gate), down_weight).float()
        h = c + u
        key, value, ab = project(rms(h), write_weight).float().split(
            (c.size(-1), c.size(-1), 2 * self.heads), dim=-1)
        key = F.normalize((key + self.key_bias[i]).unflatten(-1, shape), dim=-1)
        alpha, beta = (ab + self.gate_bias[i]).sigmoid().chunk(2, dim=-1)
        error = value.unflatten(-1, shape) - alpha.unsqueeze(-1) * read_matrix(key)
        damping = torch.rsqrt(1 + .25 * error.square().mean(-1, keepdim=True))
        update = (beta.unsqueeze(-1) * damping * error).unsqueeze(-1) * key.unsqueeze(-2)
        memory = torch.where(awake[:, None, None], alpha[..., None, None] * memory + update, memory)
        tail = torch.where(awake[:, None], tape[:, 1:], tail)
        bias_fraction = None
        if audit:
            bias_norm = query_bias.norm(dim=-1)
            bias_fraction = bias_norm / (raw_query.norm(dim=-1) + bias_norm).clamp_min(1e-8)
        return u, h, (memory, tail), alpha, bias_fraction


class NeuroField(nn.Module):
    """固定形状的多头矩阵记忆和可学习跨拍工作空间。"""

    def __init__(self, width, inner, columns=4, heads=4, slots=4):
        super().__init__()
        if width % heads:
            raise ValueError("柱宽须整除头数")
        self.width, self.columns, self.slots = width, columns, slots
        self.heads, self.head_dim = heads, width // heads
        self.cell = NeuroFieldCell(width, inner, columns, heads)
        self.read_signature = nn.Parameter(torch.empty(columns, width).normal_(std=.15))
        self.write_signature = nn.Parameter(torch.empty(columns, width).normal_(std=.15))
        self.threshold = nn.Parameter(torch.full((columns,), -.5))
        self.workspace_carry = nn.Parameter(torch.empty(slots, width).normal_(std=.10))
        self.output_gain = nn.Parameter(torch.ones(width))

    def initial(self, batch, device):
        return State(
            torch.zeros(batch, self.columns, self.heads, self.head_dim, self.head_dim, device=device),
            torch.zeros(batch, self.columns, 3, self.width, device=device),
            torch.zeros(batch, self.slots, self.width, device=device),
        )

    def weights(self, dtype):
        return tuple(getattr(self.cell, name).to(dtype) for name in ("query", "think", "down", "write"))

    def step(self, x, state, reset, weights, reference=False, audit=False):
        memory, tail, workspace = (
            torch.where(reset.view(-1, *([1] * (v.ndim - 1))), 0., v) for v in state
        )
        workspace = workspace * self.workspace_carry.sigmoid()
        workspace = torch.cat((workspace[:, :1] + x[:, None], workspace[:, 1:]), dim=1)
        highway = x
        memories, tails, traces = [], [], []
        scale = self.width ** -.5
        for i in range(self.columns):
            norm = rms(workspace)
            if reference:
                read_score = norm @ self.read_signature[i]
                write_score = norm @ self.write_signature[i]
            else:
                read_score = (norm * self.read_signature[i]).sum(-1)
                write_score = (norm * self.write_signature[i]).sum(-1)
            rho = (read_score * scale - self.threshold[i]).relu().square()
            total = rho.sum(-1, keepdim=True)
            mix = ((rho / (total + 1e-6)).unsqueeze(-1) * workspace).sum(1)
            active = total / (.25 + total)
            u, _, (matrix, tape), alpha, bias = self.cell(
                i, highway + mix, memory[:, i], tail[:, i], total > 0, weights, reference, audit)
            write = active * (write_score * scale).softmax(dim=-1)
            highway = highway + active * u
            workspace = workspace + write.unsqueeze(-1) * u.unsqueeze(1)
            memories.append(matrix)
            tails.append(tape)
            if audit:
                traces.append(Trace(alpha, bias, rho, write))
        y = rms(highway + .5 * workspace.mean(dim=1)) * self.output_gain
        return y, State(torch.stack(memories, dim=1), torch.stack(tails, dim=1), workspace), (
            Trace(*(torch.stack(parts, dim=1) for parts in zip(*traces, strict=True))) if audit else None)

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


compiled_step = torch.compile(NeuroField.step, dynamic=False, fullgraph=True)
