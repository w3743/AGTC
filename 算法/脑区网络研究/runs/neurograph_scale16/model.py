"""The v8 canonical cell in area-batched form, with hard conditional updates."""
import os
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
V8 = next(HERE.glob("*/*/runs/neurograph_v8/model.py"), None)
REFERENCE = Path(os.environ.get("SCALE16_REFERENCE", V8.parents[2] if V8 else HERE.parent.parent))
sys.path[:0] = [str(REFERENCE), str(REFERENCE / "runs")]

from runs.neurograph_v8.model import CanonicalColumn

WIDTH, HEADS, INNER, DIM = 48, 4, 96, 12
COLUMN_PARAMETERS = 40_232
ARMS = ("Dense-4", "Scale-16 Top-4", "Dense-16")
ARM_AREAS = (1, 4, 4)
MODES = ("A4", "MQAR", "CIFAR", "ETT")
CHAIN, PRUNE = .25, .001


def rms(x):
    return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()


@triton.jit
def _routed_projection(X, W, Rows, Counts, Y, batch: tl.constexpr, ins: tl.constexpr,
                       outs: tl.constexpr, reverse: tl.constexpr):
    area, tile_m, tile_n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    count = tl.load(Counts + area)
    if tile_m * 16 < count:
        index = tile_m * 16 + tl.arange(0, 16)
        row = tl.load(Rows + area * batch + index, index < count, 0)
        out = tile_n * 32 + tl.arange(0, 32)
        acc = tl.full((16, 32), 0., tl.float32)
        for k in range(triton.cdiv(ins, 32)):
            col = k * 32 + tl.arange(0, 32)
            x = tl.load(X + (area * batch + row[:, None]) * ins + col[None, :],
                        (index[:, None] < count) & (col[None, :] < ins), 0)
            offset = col[:, None] * outs + out[None, :] if reverse else (
                out[None, :] * ins + col[:, None])
            w = tl.load(W + area * ins * outs + offset,
                        (col[:, None] < ins) & (out[None, :] < outs), 0)
            acc = tl.dot(x, w, acc)
        tl.store(Y + (area * batch + row[:, None]) * outs + out[None, :], acc,
                 (index[:, None] < count) & (out[None, :] < outs))


@triton.jit
def _routed_weight_grad(X, DY, Rows, Counts, DW, batch: tl.constexpr,
                        ins: tl.constexpr, outs: tl.constexpr):
    area, tile_o, tile_i = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    count = tl.load(Counts + area)
    out = tile_o * 32 + tl.arange(0, 32)
    col = tile_i * 32 + tl.arange(0, 32)
    acc = tl.full((32, 32), 0., tl.float32)
    for tile_m in range(tl.cdiv(count, 32)):
        index = tile_m * 32 + tl.arange(0, 32)
        row = tl.load(Rows + area * batch + index, index < count, 0)
        x = tl.load(X + (area * batch + row[:, None]) * ins + col[None, :],
                    (index[:, None] < count) & (col[None, :] < ins), 0)
        dy = tl.load(DY + (area * batch + row[None, :]) * outs + out[:, None],
                     (index[None, :] < count) & (out[:, None] < outs), 0)
        acc = tl.dot(dy, x, acc)
    tl.store(DW + (area * outs + out[:, None]) * ins + col[None, :], acc,
             (out[:, None] < outs) & (col[None, :] < ins))


class RoutedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, rows, counts):
        areas, batch, ins = x.shape
        outs = w.size(1)
        result = x.new_zeros((areas, batch, outs))
        _routed_projection[(areas, triton.cdiv(batch, 16), triton.cdiv(outs, 32))](
            x, w, rows, counts, result, batch, ins, outs, False, num_warps=4)
        ctx.save_for_backward(x, w, rows, counts)
        return result

    @staticmethod
    def backward(ctx, grad):
        x, w, rows, counts = ctx.saved_tensors
        areas, batch, ins = x.shape
        outs = w.size(1)
        dx, dw, dy = torch.zeros_like(x), torch.empty_like(w), grad.contiguous()
        _routed_projection[(areas, triton.cdiv(batch, 16), triton.cdiv(ins, 32))](
            dy, w, rows, counts, dx, batch, outs, ins, True, num_warps=4)
        _routed_weight_grad[(areas, triton.cdiv(outs, 32), triton.cdiv(ins, 32))](
            x, dy, rows, counts, dw, batch, ins, outs, num_warps=4)
        return dx, dw, None, None


def project(x, weight, dispatch, bias=None):
    if dispatch is None:
        out = torch.bmm(x, weight.transpose(1, 2)).float()
    else:
        out = RoutedLinear.apply(x.to(torch.bfloat16).contiguous(), weight, *dispatch).float()
    return out if bias is None else out + bias[:, None]


class CorticalScale16(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm, self.areas = arm, ARM_AREAS[arm]
        self.sparse = arm == 1
        self.encoder = nn.ModuleList((nn.Embedding(12, WIDTH), nn.Embedding(128, WIDTH),
                                      nn.Linear(48, WIDTH), nn.Linear(7, WIDTH)))
        self.head = nn.ModuleList(nn.Linear(WIDTH, n) for n in (12, 64, 10, 7))
        self.temporal = nn.Linear(96, 96)
        self.output_norm = nn.Parameter(torch.ones(WIDTH))
        self.route = nn.Linear(WIDTH, 20, bias=False)
        nn.init.normal_(self.route.weight, std=.035)
        self.route.requires_grad_(self.sparse)
        self.feedback = nn.Parameter(torch.full((self.areas,), .15))
        cells = [dict(CanonicalColumn(WIDTH, HEADS, INNER).named_parameters())
                 for _ in range(self.areas * 4)]
        assert sum(p.numel() for p in cells[0].values()) == COLUMN_PARAMETERS
        self.weight_names = tuple(cells[0])
        self.cell = nn.ParameterDict({
            name.replace(".", "_"): nn.Parameter(torch.stack(
                [cell[name].detach() for cell in cells]).view(self.areas, 4, *p.shape)
                .transpose(0, 1).contiguous())
            for name, p in cells[0].items()
        })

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

    def effective_feedback(self):
        return self.feedback if self.training else torch.where(
            self.feedback.abs() >= PRUNE, self.feedback, 0.)

    def routes(self, x):
        if self.sparse:
            with torch.autocast(x.device.type, enabled=False):
                raw = self.route(rms(x.float()))
                scores = (raw[..., :4, None] + raw[..., 4:].unflatten(-1, (4, 4))).flatten(-2)
                indices = scores.argsort(dim=-1, descending=True, stable=True)[..., :4]
                active = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, indices, True)
                soft = scores.softmax(-1)
                hard = scores.masked_fill(~active, -torch.inf).softmax(-1)
                weights = hard + (soft - soft.detach()) if self.training else hard
                return active, weights, soft.mean((0, 1))
        active = x.new_ones((*x.shape[:2], self.areas * 4), dtype=torch.bool)
        return active, active.to(x.dtype) / (self.areas * 4), None

    def initial(self, x):
        a, b = self.areas, len(x)
        return tuple((x.new_zeros(a, b, WIDTH),
                      x.new_zeros(a, b, HEADS, DIM, DIM),
                      x.new_zeros(a, b, 3, WIDTH)) for _ in range(4))

    def _column(self, x, previous, p, on, dispatch):
        hidden, memory, tail = previous
        wx = project(rms(x) * p["gru_norm_weight"][:, None],
                     p["gru_weight_ih_l0"], dispatch, p["gru_bias_ih_l0"])
        wh = project(hidden, p["gru_weight_hh_l0"], dispatch, p["gru_bias_hh_l0"])
        xr, xz, xn = wx.chunk(3, -1)
        hr, hz, hn = wh.chunk(3, -1)
        update = (xz + hz).sigmoid()
        h = (xn + (xr + hr).sigmoid() * hn).tanh()
        h = h + update * (hidden - h)
        u = x + h

        z = rms(u) * p["norm_weight"][:, None]
        window = torch.cat((tail, z.unsqueeze(-2)), -2)
        z = (window * p["conv"].transpose(1, 2)[:, None]).sum(-2)
        q, k, v = project(z, p["qkv_weight"], dispatch).unflatten(-1, (3, HEADS, DIM)).unbind(-3)
        q, k = (F.normalize(t, dim=-1, eps=1e-6) for t in (q, k))
        alpha, beta = project(z, p["gates_weight"], dispatch, p["gates_bias"]).unflatten(
            -1, (HEADS, 2)).sigmoid().unbind(-1)
        prediction = (memory * k.unsqueeze(-2)).sum(-1)
        error = v - alpha[..., None] * prediction
        damping = (1 + error.square().sum(-1) / (4 * DIM)).rsqrt()
        change = (beta * damping)[..., None] * error
        m = alpha[..., None, None] * memory + change.unsqueeze(-1) * k.unsqueeze(-2)
        read = (m * q.unsqueeze(-2)).sum(-1)
        read = (read * (1 + read.square().mean(-1, keepdim=True)).rsqrt()).flatten(-2)
        inc = project(read * F.silu(project(z, p["out_gate_weight"], dispatch)), p["out_weight"], dispatch)
        u = u + p["mem_scale"][:, None] * inc
        value, gate = project(rms(u) * p["ff_norm_weight"][:, None], p["ff_up_weight"], dispatch).chunk(2, -1)
        y = u + project(value * F.silu(gate), p["ff_down_weight"], dispatch)
        new = (h, m, window[..., 1:, :])
        if on is not None:
            # An inactive column has no output, and all three state parts hold.
            y = y.masked_fill(~on[..., None], 0.)
            new = tuple(torch.where(on.view(*on.shape, *((1,) * (v.ndim - 2))), v, old)
                        for v, old in zip(new, previous, strict=True))
        return y, new

    def core(self, encoded):
        active, weights, load = self.routes(encoded)
        ticks = encoded.transpose(0, 1).unbind(0)
        shape = (encoded.size(1), self.areas, 4, len(encoded))
        mask_table, mix = (t.permute(1, 2, 0).reshape(shape) for t in (active, weights))
        masks = mask_table.unbind(0)
        routed_bf16 = self.sparse and encoded.is_cuda and torch.is_autocast_enabled("cuda")
        if routed_bf16:
            order = mask_table.to(torch.uint8).argsort(dim=-1, descending=True).to(torch.int32)
            counts = mask_table.sum(-1, dtype=torch.int32)
        packed = [p.to(torch.bfloat16) if routed_bf16 and p.ndim == 4 and key != "conv" else p
                  for key, p in self.cell.items()]
        params = tuple(dict(zip(self.cell.keys(), item, strict=True))
                       for item in zip(*(p.unbind(0) for p in packed), strict=True))
        old = self.initial(encoded)
        feedback = self.effective_feedback()[:, None, None]
        last = encoded.new_zeros(self.areas, len(encoded), WIDTH)
        outputs = []
        for t, (tick, mask, weight) in enumerate(zip(ticks, masks, mix.unbind(0), strict=True)):
            source = tick[None].expand(self.areas, -1, -1)
            prev = source
            state = []
            board = tick
            for depth, (p, carry) in enumerate(zip(params, old, strict=True)):
                u = source if depth == 0 else source + CHAIN * prev
                if depth == 1:
                    u = u + feedback * last
                dispatch = (order[t, :, depth].contiguous(), counts[t, :, depth].contiguous()) if routed_bf16 else None
                on = mask[:, depth].contiguous() if self.sparse else None
                prev, new = self._column(u, carry, p, on, dispatch)
                state.append(new)
                board = board + (prev * weight[:, depth, :, None]).sum(0)
            last = prev
            old = state
            outputs.append(rms(board) * self.output_norm)
        return torch.stack(outputs, 1), active, load

    def forward(self, x, mode):
        encoded, stats = self.encode(x, mode)
        core, active, load = self.core(encoded)
        return self.predict(core, mode, stats), active, load

    def canonical(self, area, depth):
        """Restore the original v8 module for the independent FP32 reference."""
        cell = CanonicalColumn(WIDTH, HEADS, INNER)
        cell.load_state_dict({**cell.state_dict(), **{
            name: self.cell[name.replace(".", "_")][depth, area].detach()
            for name in self.weight_names}})
        return cell.eval()

    @torch.inference_mode()
    def reference(self, x):
        """Single sequence, per-tick original v8 cells, physically only selected."""
        active, weights, _ = self.routes(x)
        columns = [[self.canonical(a, d) for d in range(4)] for a in range(self.areas)]
        carry = [[c.initial(1, x.device) for c in area] for area in columns]
        feedback = self.effective_feedback()
        last = x.new_zeros(self.areas, 1, 1, WIDTH)
        stream = []
        for t, tick in enumerate(x.split(1, dim=1)):
            board = tick.clone()
            for a, area in enumerate(columns):
                prior = torch.zeros_like(tick)
                previous_feedback = last[a].clone()
                for d, cell in enumerate(area):
                    idx = a * 4 + d
                    if active[0, t, idx]:
                        u = tick if d == 0 else tick + CHAIN * prior
                        if d == 1:
                            u = u + feedback[a] * previous_feedback
                        prior, carry[a][d] = cell(u, carry[a][d], None)
                        board.add_(weights[0, t, idx] * prior)
                    else:
                        prior = torch.zeros_like(tick)
                last[a].copy_(prior)
            stream.append(rms(board) * self.output_norm)
        return torch.cat(stream, 1), active
