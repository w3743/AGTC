"""单矩阵微柱与全局工作空间。状态的首轴始终是样本轴。"""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class State(NamedTuple):
    memory: torch.Tensor
    tail: torch.Tensor
    workspace: torch.Tensor


class Trace(NamedTuple):
    alpha: torch.Tensor
    query_bias_fraction: torch.Tensor
    read_resonance: torch.Tensor
    write_resonance: torch.Tensor


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def project(x, weight, reference):
    # x [B,N,D]，weight [N,D,K]。参考路径使用独立矩阵乘法。
    x = x.to(weight.dtype)
    if reference:
        return torch.stack([a @ w for a, w in zip(x.unbind(1), weight.unbind(0), strict=True)], dim=1)
    return torch.bmm(x.transpose(0, 1), weight).transpose(0, 1)


def matrix_read(memory, address, reference):
    if reference:
        return (memory @ address.unsqueeze(-1)).squeeze(-1)
    return (memory * address.unsqueeze(-2)).sum(-1)


def matrix_parameter(columns, inputs, outputs):
    bound = 1 / math.sqrt(inputs)
    return nn.Parameter(torch.empty(columns, inputs, outputs).uniform_(-bound, bound))


class NeuroFieldCell(nn.Module):
    """每根柱有独立参数，所有柱用同一个批量算子执行。"""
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
            self.conv[:, -1].fill_(1)
            self.gate_bias[:, :heads].fill_(2.)

    def forward(self, c, memory, tail, activity, weights, reference=False, audit=False):
        query_weight, think_weight, down_weight, write_weight = weights
        tape = torch.cat((tail, rms(c).unsqueeze(-2)), dim=-2)
        local = (tape * self.conv).sum(-2)
        raw_query = project(local, query_weight, reference).float()
        query = F.normalize((raw_query + self.query_bias).unflatten(-1, (self.heads, self.head_dim)), dim=-1)
        raw_read = matrix_read(memory, query, reference).flatten(-2)
        read = raw_read * torch.rsqrt(1 + raw_read.square().mean(-1, keepdim=True))
        value, gate = project(torch.cat((local, read), dim=-1), think_weight, reference).chunk(2, dim=-1)
        h = c + project(value * F.silu(gate), down_weight, reference).float()
        key, value, ab = project(rms(h), write_weight, reference).float().split(
            (c.size(-1), c.size(-1), 2 * self.heads), dim=-1)
        key = F.normalize((key + self.key_bias).unflatten(-1, (self.heads, self.head_dim)), dim=-1)
        value = value.unflatten(-1, (self.heads, self.head_dim))
        alpha, beta = (ab + self.gate_bias).sigmoid().chunk(2, dim=-1)
        error = value - alpha.unsqueeze(-1) * matrix_read(memory, key, reference)
        damping = torch.rsqrt(1 + .25 * error.square().mean(-1, keepdim=True))
        update = (beta.unsqueeze(-1) * damping * error).unsqueeze(-1) * key.unsqueeze(-2)
        # 零共振精确冻结两项状态，醒着时执行完整的微柱更新。
        awake = activity.unsqueeze(-1)
        memory = torch.where(awake[..., None, None], alpha[..., None, None] * memory + update, memory)
        tail = torch.where(awake[..., None], tape[:, :, 1:], tail)
        if audit:
            input_norm = raw_query.unflatten(-1, (self.heads, self.head_dim)).norm(dim=-1)
            bias_norm = self.query_bias.unflatten(-1, (self.heads, self.head_dim)).norm(dim=-1)
            return h, memory, tail, alpha, bias_norm / (input_norm + bias_norm).clamp_min(1e-8)
        return h, memory, tail, None, None


def fused_backend(graph, inputs):
    return torch._inductor.compile(graph, inputs)


class NeuroField(nn.Module):
    """同一工作空间协议覆盖序列、视觉和流式控制。"""
    def __init__(self, width, inner, columns=4, heads=4, slots=4, pulses=1):
        super().__init__()
        if width % heads or pulses not in (1, 2):
            raise ValueError("柱宽须整除头数，脉动次数须为 1 或 2")
        self.width, self.columns, self.slots = width, columns, slots
        self.heads, self.head_dim, self.pulses = heads, width // heads, pulses
        self.cell = NeuroFieldCell(width, inner, columns, heads)
        self.read_signature = nn.Parameter(torch.empty(columns, width).normal_(std=.15))
        self.write_signature = nn.Parameter(torch.empty(columns, width).normal_(std=.15))
        self.threshold = nn.Parameter(torch.full((columns,), -.5))
        self.workspace_carry = nn.Parameter(torch.empty(slots, width).normal_(std=.10))
        self.output_gain = nn.Parameter(torch.ones(width))
        self.use_compile = True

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
            torch.where(reset.reshape(-1, *([1] * (v.ndim - 1))), 0., v) for v in state
        )
        workspace = workspace * self.workspace_carry.sigmoid()
        workspace = torch.cat((workspace[:, :1] + x[:, None], workspace[:, 1:]), dim=1)
        traces = []
        for pulse in range(self.pulses):
            correspondence = (rms(workspace)[:, None] * self.read_signature[None, :, None]).sum(-1)
            rho = (correspondence * self.width ** -.5 - self.threshold[None, :, None]).relu().square()
            total = rho.sum(-1, keepdim=True)
            mix = ((rho / (total + 1e-6)).unsqueeze(-1) * workspace[:, None]).sum(-2)
            h, memory, next_tail, alpha, bias = self.cell(
                x[:, None] + mix, memory, tail, total.squeeze(-1) > 0, weights, reference, audit)
            # 各次脉动共享原始物理拍的卷积历史，只在拍末提交一次。
            if pulse == 0:
                next_tail_for_step = next_tail
            else:
                next_tail_for_step = torch.where((total > 0).unsqueeze(-1), next_tail, next_tail_for_step)
            signature = (rms(h) * self.write_signature).sum(-1, keepdim=True) * self.width ** -.5
            write = (signature - self.threshold[None, :, None]).relu().square()
            weights_by_slot = rho * write / (1 + total)
            workspace = workspace + (weights_by_slot[..., None] * h[:, :, None]).sum(dim=1) / (
                1 + weights_by_slot.sum(dim=1).unsqueeze(-1))
            if audit:
                traces.append(Trace(alpha, bias, rho, weights_by_slot))
        y = rms(workspace.mean(dim=1)) * self.output_gain
        return y, State(memory, next_tail_for_step, workspace), tuple(traces)

    def forward(self, x, state=None, reset=None, trace=False, reference=False):
        if state is None:
            state = self.initial(len(x), x.device)
        if reset is None:
            reset = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        x = x.float()
        # 手动转换一次，让每拍复用投影权重。矩阵记忆、卷积尾、共振和门控保持 FP32。
        dtype = torch.get_autocast_dtype("cuda") if x.is_cuda and torch.is_autocast_enabled("cuda") else x.dtype
        weights = self.weights(dtype)
        step = compiled_step if x.is_cuda and self.use_compile and not reference else NeuroField.step
        outputs, traces = [], []
        with torch.autocast(x.device.type, enabled=False):
            for token, cut in zip(x.unbind(1), reset.unbind(1), strict=True):
                y, state, values = step(self, token, state, cut, weights, reference, trace)
                outputs.append(y)
                if trace:
                    traces.append(tuple(torch.stack(parts, dim=1) for parts in zip(*values, strict=True)))
        audit = Trace(*(torch.stack(parts, dim=1) for parts in zip(*traces, strict=True))) if trace else None
        return torch.stack(outputs, dim=1), state, audit


# 只编译单拍，训练反传由 AOTAutograd 生成。外层对固定序列形状捕获 CUDA Graph。
compiled_step = torch.compile(NeuroField.step, dynamic=False, fullgraph=True, backend=fused_backend)
