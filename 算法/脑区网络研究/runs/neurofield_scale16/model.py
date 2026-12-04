"""NeuroField 双波微柱与 Scale-16 v4 预测误差竞争路由。"""
from typing import NamedTuple

import math
import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl

WIDTH, HEADS, INNER, DIM, SLOTS = 48, 4, 136, 12, 4
COLUMNS, WAVES, LANES = 4, 2, 2
ARMS = ("NF-Dense-4", "NeuroField-Scale16", "NF-Dense-16")
MODES = ("A4", "MQAR", "CIFAR", "ETT")
LOOKBACK, TAU_COMP, SINKHORN_ROUNDS = 8, .5, 8


def rms(x):
    return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()


def statistics(z):
    mu = z.mean(-2)
    sd = (z.var(-2, unbiased=False) + 1e-5).sqrt()
    diff = (z[..., 1:, :] - z[..., :-1, :]).abs().sum(-2) / max(1, z.size(-2) - 1)
    return torch.cat((mu, sd, diff), -1)


def causal_revin(x):
    """逐拍归一化。实验时输入段最长九十六拍。"""
    value = x.float()
    n = torch.arange(1, value.size(1) + 1, device=value.device)[None, :, None]
    mean = value.cumsum(1) / n
    var = (value.square().cumsum(1) / n - mean.square()).clamp_min(0.)
    return (value - mean) * (var + 1e-5).rsqrt()


@torch.no_grad()
def sinkhorn(errors, jitter=None):
    centered = errors.float() - errors.float().mean(-1, keepdim=True)
    score = -centered / (centered.square().mean(-1, keepdim=True).sqrt() + 1e-4)
    if jitter is not None:
        score = score + jitter
    target = len(errors) / errors.size(-1)
    log_q = score / TAU_COMP
    for _ in range(SINKHORN_ROUNDS):
        log_q = log_q - log_q.logsumexp(1, keepdim=True)
        log_q = log_q - log_q.logsumexp(0, keepdim=True) + math.log(target)
    q = log_q.exp()
    residual = (q.sum(1) - 1.).abs().max()
    # 有限轮交替缩放之后，用非负外积补齐剩余行列质量。
    q = q / q.sum(1, keepdim=True).clamp_min(1.)
    q = q * (target / q.sum(0, keepdim=True)).clamp_max(1.)
    row_gap = (1. - q.sum(1, keepdim=True)).clamp_min(0.)
    col_gap = (target - q.sum(0, keepdim=True)).clamp_min(0.)
    q = q + row_gap * (col_gap / col_gap.sum().clamp_min(1e-12))
    return q, residual


@triton.jit
def _project(X, W, Ends, Y, n_in: tl.constexpr, n_out: tl.constexpr, reverse: tl.constexpr):
    area, m, n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start = tl.load(Ends + area)
    stop = tl.load(Ends + area + 1)
    if start + m * 16 < stop:
        row = start + m * 16 + tl.arange(0, 16)
        col = n * 32 + tl.arange(0, 32)
        acc = tl.full((16, 32), 0., tl.float32)
        for block in range(tl.cdiv(n_in, 32)):
            k = block * 32 + tl.arange(0, 32)
            x = tl.load(X + row[:, None] * n_in + k[None, :],
                        (row[:, None] < stop) & (k[None, :] < n_in), 0)
            offset = k[:, None] * n_out + col[None, :] if reverse else (
                col[None, :] * n_in + k[:, None])
            w = tl.load(W + area * n_in * n_out + offset,
                        (k[:, None] < n_in) & (col[None, :] < n_out), 0)
            acc = tl.dot(x, w, acc)
        tl.store(Y + row[:, None] * n_out + col[None, :], acc,
                 (row[:, None] < stop) & (col[None, :] < n_out))


@triton.jit
def _project_dw(X, DY, Ends, DW, n_in: tl.constexpr, n_out: tl.constexpr):
    area, o, i = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start = tl.load(Ends + area)
    stop = tl.load(Ends + area + 1)
    out = o * 32 + tl.arange(0, 32)
    col = i * 32 + tl.arange(0, 32)
    acc = tl.full((32, 32), 0., tl.float32)
    for block in range(tl.cdiv(stop - start, 32)):
        row = start + block * 32 + tl.arange(0, 32)
        x = tl.load(X + row[:, None] * n_in + col[None, :],
                    (row[:, None] < stop) & (col[None, :] < n_in), 0)
        dy = tl.load(DY + row[None, :] * n_out + out[:, None],
                     (row[None, :] < stop) & (out[:, None] < n_out), 0)
        acc = tl.dot(dy, x, acc)
    tl.store(DW + (area * n_out + out[:, None]) * n_in + col[None, :], acc,
             (out[:, None] < n_out) & (col[None, :] < n_in))


class GroupedProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, ends, max_rows):
        batch, n_in = x.shape
        areas, n_out, _ = weight.shape
        result = x.new_empty((batch, n_out))
        _project[(areas, triton.cdiv(max_rows, 16), triton.cdiv(n_out, 32))](
            x, weight, ends, result, n_in, n_out, False, num_warps=4)
        ctx.max_rows = max_rows
        ctx.save_for_backward(x, weight, ends)
        return result

    @staticmethod
    def backward(ctx, grad):
        x, weight, ends = ctx.saved_tensors
        _, n_in = x.shape
        areas, n_out, _ = weight.shape
        dy = grad.contiguous()
        dx, dw = torch.empty_like(x), torch.empty_like(weight)
        _project[(areas, triton.cdiv(ctx.max_rows, 16), triton.cdiv(n_in, 32))](
            dy, weight, ends, dx, n_out, n_in, True, num_warps=4)
        _project_dw[(areas, triton.cdiv(n_out, 32), triton.cdiv(n_in, 32))](
            x, dy, ends, dw, n_in, n_out, num_warps=4)
        return dx, dw, None, None


def project(x, weight, ends):
    lanes, areas, batch, _ = x.shape
    n_out, n_in = weight.shape[-2:]
    source = x.to(weight.dtype)
    if ends is None:
        value = torch.bmm(source.flatten(0, 1), weight.flatten(0, 1).transpose(1, 2))
    elif source.is_cuda and weight.dtype == torch.bfloat16:
        value = GroupedProjection.apply(source.reshape(-1, n_in).contiguous(),
                                        weight.reshape(-1, n_out, n_in), ends, batch)
    else:
        cuts = ends.tolist()
        value = torch.cat([F.linear(source.reshape(-1, n_in)[lo:hi], w)
                           for lo, hi, w in zip(cuts[:-1], cuts[1:],
                                                weight.flatten(0, 1), strict=True)])
    return value.reshape(lanes, areas, batch, n_out).float()


class FieldState(NamedTuple):
    memory: torch.Tensor
    tail: torch.Tensor


def prepare_read(c, tail, conv):
    tape = torch.cat((tail, rms(c).unsqueeze(-2)), -2)
    return (tape * conv).sum(-2), tape[..., 1:, :]


def memory_read(query, query_bias, memory, local):
    query = F.normalize((query + query_bias).unflatten(-1, (HEADS, DIM)), dim=-1)
    raw = (memory * query.unsqueeze(-2)).sum(-1).flatten(-2)
    read = raw * (1. + raw.square().mean(-1, keepdim=True)).rsqrt()
    return torch.cat((local, read), -1)


def think_activation(projection):
    value, gate = projection.chunk(2, -1)
    return value * F.silu(gate)


def memory_write(projection, key_bias, gate_bias, memory):
    key, value, gates = projection.split((WIDTH, WIDTH, 2 * HEADS), -1)
    key = F.normalize((key + key_bias).unflatten(-1, (HEADS, DIM)), dim=-1)
    alpha, beta = (gates + gate_bias).sigmoid().chunk(2, -1)
    prediction = (memory * key.unsqueeze(-2)).sum(-1)
    error = value.unflatten(-1, (HEADS, DIM)) - alpha.unsqueeze(-1) * prediction
    damping = (1. + .25 * error.square().mean(-1, keepdim=True)).rsqrt()
    change = beta.unsqueeze(-1) * damping * error
    return alpha[..., None, None] * memory + change.unsqueeze(-1) * key.unsqueeze(-2), alpha


def workspace_read(highway, workspace, read_signature, write_signature):
    norm = rms(workspace).unsqueeze(0)
    read = ((norm * read_signature).sum(-1) * WIDTH ** -.5).softmax(-1)
    write = ((norm * write_signature).sum(-1) * WIDTH ** -.5).softmax(-1)
    mix = (read.unsqueeze(-1) * workspace).sum(-2)
    return highway + mix, write


def workspace_write(highway, workspace, write, u, gain):
    change = gain * u
    return highway + change.sum(0), workspace + (write.unsqueeze(-1) * change.unsqueeze(-2)).sum(0)


FIELD_OPERATIONS = (prepare_read, memory_read, think_activation, memory_write,
                    workspace_read, workspace_write)
# PyTorch 2.8 的静态启动器在 Windows 捕获流句柄时可能溢出 C long。
FUSED_OPERATIONS = tuple(torch.compile(op, fullgraph=True, dynamic=True,
                                       options={"use_static_cuda_launcher": False})
                         for op in FIELD_OPERATIONS)


class NeuroFieldCell(nn.Module):
    """一根微柱的独立参数，运行时每波两根并行。"""

    projections = ("query", "think", "down", "write")

    def __init__(self):
        super().__init__()
        self.conv = nn.Parameter(torch.zeros(4, WIDTH))
        self.query = nn.Parameter(torch.empty(WIDTH, WIDTH))
        self.query_bias = nn.Parameter(torch.empty(WIDTH))
        self.think = nn.Parameter(torch.empty(2 * INNER, 2 * WIDTH))
        self.down = nn.Parameter(torch.empty(WIDTH, INNER))
        self.write = nn.Parameter(torch.empty(2 * WIDTH + 2 * HEADS, WIDTH))
        self.key_bias = nn.Parameter(torch.empty(WIDTH))
        self.gate_bias = nn.Parameter(torch.tensor((-1., .5, 2., 3.5, -1.5, -1.5, -1.5, -1.5)))
        with torch.no_grad():
            self.conv[-1].fill_(1.)
            for matrix in (self.query, self.think, self.write):
                matrix.normal_(std=matrix.shape[-1] ** -.5)
            self.down.normal_(std=(2 * COLUMNS * INNER) ** -.5)
            self.query_bias.normal_(std=.1)
            self.key_bias.normal_(std=.1)

    @staticmethod
    def step(c, memory, tail, p, ends, operations):
        convolve, read, activate, write = operations
        local, tail = convolve(c, tail, p["conv"])
        think_input = read(project(local, p["query"], ends), p["query_bias"], memory, local)
        u = project(activate(project(think_input, p["think"], ends)), p["down"], ends)
        update = project(rms(c + u), p["write"], ends)
        memory, alpha = write(update, p["key_bias"], p["gate_bias"], memory)
        return u, memory, tail, alpha


class CorticalAreaGraph(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.areas = 1 if arm == 0 else 4
        self.sparse = arm == 1
        self.encoder = nn.ModuleList((nn.Embedding(12, WIDTH), nn.Embedding(128, WIDTH),
                                      nn.Linear(48, WIDTH), nn.Linear(7, WIDTH)))
        self.head = nn.ModuleList(nn.Linear(WIDTH, n) for n in (12, 64, 10, 7))
        self.temporal = nn.Linear(96, 96)
        self.output_norm = nn.Parameter(torch.ones(WIDTH))
        self.cell = nn.ParameterDict(self.area_parameters())
        if self.sparse:
            self.scout = nn.Sequential(nn.Linear(3 * WIDTH, 64), nn.SiLU(), nn.Linear(64, 4))
            self.register_buffer("area_bias", torch.zeros(4))
            self.register_buffer("load_ema", torch.full((4,), .25))

    def area_parameters(self):
        areas = []
        for _ in range(self.areas):
            cells = [dict(NeuroFieldCell().named_parameters()) for _ in range(COLUMNS)]
            trainable = {key: torch.stack([p[key].detach() for p in cells])
                         for key in cells[0]}
            trainable["read_signature"] = torch.empty(COLUMNS, 1, WIDTH).normal_(std=.15)
            trainable["write_signature"] = torch.empty(COLUMNS, 1, WIDTH).normal_(std=.15)
            trainable["gain"] = torch.full((COLUMNS, WIDTH), .5)
            trainable["carry"] = torch.empty(SLOTS, WIDTH).normal_(std=.1)
            areas.append(trainable)
        packed = {}
        for key in areas[0]:
            value = torch.stack([area[key] for area in areas])
            if key != "carry":
                value = value.unflatten(1, (WAVES, LANES)).permute(1, 2, 0, *range(3, value.ndim + 1))
            packed[key] = nn.Parameter(value.contiguous())
        return packed

    @property
    def backbone_parameters(self):
        return sum(p.numel() for p in self.cell.values())

    def encode(self, x, mode):
        if mode == 3:
            mean = x.mean(1, keepdim=True)
            scale = (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
            return self.encoder[mode]((x - mean) / scale).float(), (mean, scale)
        return self.encoder[mode](x).float(), None

    def predict(self, outputs, mode, stats):
        if mode == 2:
            outputs = outputs[:, -16:].mean(1)
        y = self.head[mode](outputs).float()
        if mode == 3:
            mean, scale = stats
            return self.temporal(y.transpose(1, 2)).transpose(1, 2).float() * scale + mean
        return y

    def route_input(self, x, mode, encoded=None):
        if mode == 3:
            return self.encoder[3](causal_revin(x)).float()
        return self.encode(x, mode)[0] if encoded is None else encoded

    def route_features(self, x):
        return statistics(rms(x[:, :LOOKBACK].float()))

    @torch.no_grad()
    def route(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return (self.scout(self.route_features(x)) + self.area_bias).argmax(-1)

    def streaming_routes(self, x):
        with torch.autocast(x.device.type, enabled=False):
            z = rms(x.float())
            prefix = torch.stack([statistics(z[:, :n]) for n in range(1, min(LOOKBACK - 1, z.size(1)) + 1)], 1)
            if z.size(1) >= LOOKBACK:
                windows = z.unfold(1, LOOKBACK, 1).transpose(-1, -2)
                features = torch.cat((prefix, statistics(windows)), 1)
            else:
                features = prefix
            logits = self.scout(features)
            return (logits + self.area_bias).argmax(-1)

    @torch.no_grad()
    def update_bias(self, load, envelope):
        self.load_ema.lerp_(load, .05)
        error = .25 - self.load_ema
        stable = error.abs().amax() <= .05
        self.area_bias.mul_(torch.where(stable, .95, .995))
        self.area_bias.add_(torch.where(stable, 0., .08 * error))
        self.area_bias.sub_(self.area_bias.mean())
        self.area_bias.clamp_(-envelope, envelope)

    def packing(self, encoded, ids):
        if ids is None:
            return encoded.unsqueeze(0).expand(self.areas, -1, -1, -1), None, None, None
        order = ids.argsort(stable=True)
        sorted_ids = ids.index_select(0, order)
        counts = sorted_ids[:, None].eq(torch.arange(4, device=ids.device)).sum(0, dtype=torch.int32)
        ends = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
        return encoded.index_select(0, order).unsqueeze(0), sorted_ids, ends, order

    def parameters_for_core(self, sorted_ids, use_bf16):
        p = {}
        for key, value in self.cell.items():
            if key in NeuroFieldCell.projections:
                p[key] = value.to(torch.bfloat16) if use_bf16 else value
            elif key == "carry":
                p[key] = value.sigmoid().unsqueeze(1) if sorted_ids is None else value.sigmoid()[sorted_ids][None]
            else:
                p[key] = value.unsqueeze(3) if sorted_ids is None else value.index_select(2, sorted_ids).unsqueeze(2)
        carry = p.pop("carry")
        return tuple({key: value[wave] for key, value in p.items()} for wave in range(WAVES)), carry

    def run_core(self, encoded, ids=None, trace=False):
        packed, sorted_ids, ends, order = self.packing(encoded, ids)
        areas, batch, length, _ = packed.shape
        if ids is not None:
            ends = torch.cat((ends[:-1], ends + batch))
        use_bf16 = encoded.is_cuda and torch.is_autocast_enabled("cuda")
        params, carry = self.parameters_for_core(sorted_ids, use_bf16)
        operations = FUSED_OPERATIONS if use_bf16 and torch.is_grad_enabled() else FIELD_OPERATIONS
        cell_ops, (read_workspace, write_workspace) = operations[:4], operations[4:]
        old = tuple(FieldState(
            packed.new_zeros((LANES, areas, batch, HEADS, DIM, DIM)),
            packed.new_zeros((LANES, areas, batch, 3, WIDTH))) for _ in range(WAVES))
        workspace = packed.new_zeros((areas, batch, SLOTS, WIDTH))
        outputs, traces = [], []
        with torch.autocast(encoded.device.type, enabled=False):
            for tick in packed.unbind(2):
                workspace = workspace * carry
                highway = tick
                updated, alpha_t = [], []
                for p, state in zip(params, old, strict=True):
                    c, write = read_workspace(highway, workspace, p["read_signature"], p["write_signature"])
                    u, matrix, tail, alpha = NeuroFieldCell.step(c, state.memory, state.tail, p, ends, cell_ops)
                    highway, workspace = write_workspace(highway, workspace, write, u, p["gain"])
                    updated.append(FieldState(matrix, tail))
                    if trace:
                        alpha_t.append(alpha)
                old = updated
                outputs.append((rms(highway + .5 * workspace.mean(-2)) * self.output_norm).mean(0))
                if trace:
                    traces.append(torch.cat(alpha_t, 0).permute(1, 2, 0, 3))
        result = torch.stack(outputs, 1)
        inverse = None if order is None else order.argsort()
        if inverse is not None:
            result = result.index_select(0, inverse)
        if not trace:
            return result
        alpha = torch.stack(traces, 2)
        if inverse is not None:
            alpha = alpha.squeeze(0).index_select(0, inverse)
        return result, alpha

    @torch.no_grad()
    def probe_predictions(self, x, mode):
        encoded, stats = self.encode(x, mode)
        features = self.route_features(self.route_input(x[:, :LOOKBACK], mode, encoded))
        # 同一 Triton 路径及相同精度，将每条探针样本各交给四区一次。
        batch = len(x)
        ids = torch.arange(self.areas, device=x.device).repeat_interleave(batch)
        copies = encoded.repeat(self.areas, 1, 1)
        if stats is not None:
            stats = tuple(v.repeat(self.areas, 1, 1) for v in stats)
        output = self.predict(self.run_core(copies, ids), mode, stats)
        return output.unflatten(0, (self.areas, batch)), features

    def forward(self, x, mode):
        encoded, stats = self.encode(x, mode)
        if self.sparse:
            with torch.no_grad():
                ids = self.route(self.route_input(x[:, :LOOKBACK], mode, encoded))
            core = self.run_core(encoded, ids)
        else:
            ids = None
            core = self.run_core(encoded)
        return self.predict(core, mode, stats), ids
