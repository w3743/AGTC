"""规范微柱全链、统计路由与严格分组投影。"""
import os
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl

REFERENCE = Path(os.environ.get("SCALE16_REFERENCE", Path(__file__).resolve().parents[2]))
sys.path[:0] = [str(REFERENCE), str(REFERENCE / "runs")]
from runs.neurograph_v8.model import CanonicalColumn

WIDTH, HEADS, INNER, DIM = 48, 4, 96, 12
COLUMN_PARAMETERS = 40_232
ARMS = ("四柱稠密", "十六柱整区择一", "十六柱稠密")
MODES = ("A4", "MQAR", "CIFAR", "ETT")
LOOKBACK, TEMPERATURE = 8, 1.0


def rms(x):
    return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()


def statistics(z):
    mu = z.mean(-2)
    sd = (z.var(-2, unbiased=False) + 1e-5).sqrt()
    diff = (z[..., 1:, :] - z[..., :-1, :]).abs().sum(-2) / max(1, z.size(-2) - 1)
    return torch.cat((mu, sd, diff), -1)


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
    def forward(ctx, x, weight, ends):
        batch, n_in = x.shape
        areas, n_out, _ = weight.shape
        result = x.new_empty((batch, n_out))
        _project[(areas, triton.cdiv(batch, 16), triton.cdiv(n_out, 32))](
            x, weight, ends, result, n_in, n_out, False, num_warps=4)
        ctx.save_for_backward(x, weight, ends)
        return result

    @staticmethod
    def backward(ctx, grad):
        x, weight, ends = ctx.saved_tensors
        batch, n_in = x.shape
        areas, n_out, _ = weight.shape
        dy = grad.contiguous()
        dx, dw = torch.empty_like(x), torch.empty_like(weight)
        _project[(areas, triton.cdiv(batch, 16), triton.cdiv(n_in, 32))](
            dy, weight, ends, dx, n_out, n_in, True, num_warps=4)
        _project_dw[(areas, triton.cdiv(n_out, 32), triton.cdiv(n_in, 32))](
            x, dy, ends, dw, n_in, n_out, num_warps=4)
        return dx, dw, None


def project(x, weight, ends, bias=None):
    if ends is None:
        value = torch.bmm(x, weight.transpose(1, 2)).float()
    elif x.is_cuda and torch.is_autocast_enabled("cuda"):
        value = GroupedProjection.apply(x.squeeze(0).to(torch.bfloat16).contiguous(),
                                        weight, ends).unsqueeze(0).float()
    else:
        cuts = ends.tolist()
        value = torch.cat([F.linear(x[:, lo:hi], weight[i])
                           for i, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=True))], 1)
    return value if bias is None else value + bias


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
        self.apical_scale = nn.Parameter(torch.full((self.areas,), .15))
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
        if self.sparse:
            self.scout = nn.Sequential(nn.Linear(3 * WIDTH, 64), nn.SiLU(), nn.Linear(64, 4))
            self.register_buffer("area_bias", torch.zeros(4))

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

    def route(self, x, noise):
        with torch.autocast(x.device.type, enabled=False):
            logits = self.scout(statistics(rms(x[:, :LOOKBACK].float())))
            ids = (logits.detach() + self.area_bias + noise).argmax(-1)
            p = (logits / TEMPERATURE).softmax(-1)
            affinity = p.gather(1, ids[:, None])
            gate = 1. + (affinity - affinity.detach())
            entropy = -(p * p.clamp_min(1e-12).log()).sum(-1).mean()
        return ids, gate, entropy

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
            score = torch.zeros_like(logits[:, 0])
            bonus = torch.zeros_like(score)
            decisions = []
            for tick in logits.unbind(1):
                score = .85 * score + .15 * tick + .15 * bonus
                selected = (score + self.area_bias).argmax(-1)
                bonus = selected[:, None].eq(torch.arange(4, device=x.device)).to(score.dtype)
                decisions.append(selected)
        return torch.stack(decisions, 1)

    @torch.no_grad()
    def update_bias(self, load, gamma):
        self.area_bias.add_(gamma * (.25 - load).sign())
        self.area_bias.sub_(self.area_bias.mean())

    def initial(self, x):
        a, b = x.shape[:2]
        return tuple((x.new_zeros((a, b, WIDTH)),
                      x.new_zeros((a, b, HEADS, DIM, DIM)),
                      x.new_zeros((a, b, 3, WIDTH))) for _ in range(4))

    def _column(self, x, previous, p, ends):
        hidden, memory, tail = previous
        wx = project(rms(x) * p["gru_norm_weight"],
                     p["gru_weight_ih_l0"], ends, p["gru_bias_ih_l0"])
        wh = project(hidden, p["gru_weight_hh_l0"], ends, p["gru_bias_hh_l0"])
        xr, xz, xn = wx.chunk(3, -1)
        hr, hz, hn = wh.chunk(3, -1)
        update = (xz + hz).sigmoid()
        h = (xn + (xr + hr).sigmoid() * hn).tanh()
        h = h + update * (hidden - h)
        u = x + h

        z = rms(u) * p["norm_weight"]
        window = torch.cat((tail, z.unsqueeze(-2)), -2)
        z = (window * p["conv"]).sum(-2)
        q, k, v = project(z, p["qkv_weight"], ends).unflatten(-1, (3, HEADS, DIM)).unbind(-3)
        q, k = (F.normalize(t, dim=-1, eps=1e-6) for t in (q, k))
        alpha, beta = project(z, p["gates_weight"], ends, p["gates_bias"]).unflatten(
            -1, (HEADS, 2)).sigmoid().unbind(-1)
        prediction = (memory * k.unsqueeze(-2)).sum(-1)
        error = v - alpha[..., None] * prediction
        damping = (1 + error.square().sum(-1) / (4 * DIM)).rsqrt()
        change = (beta * damping)[..., None] * error
        m = alpha[..., None, None] * memory + change.unsqueeze(-1) * k.unsqueeze(-2)
        read = (m * q.unsqueeze(-2)).sum(-1)
        read = (read * (1 + read.square().mean(-1, keepdim=True)).rsqrt()).flatten(-2)
        inc = project(read * F.silu(project(z, p["out_gate_weight"], ends)), p["out_weight"], ends)
        u = u + p["mem_scale"] * inc
        value, gate = project(rms(u) * p["ff_norm_weight"], p["ff_up_weight"], ends).chunk(2, -1)
        y = u + project(value * F.silu(gate), p["ff_down_weight"], ends)
        return y, (h, m, window[..., 1:, :])

    def packing(self, encoded, ids):
        if ids is None:
            return encoded.unsqueeze(0).expand(self.areas, -1, -1, -1), None, None, None
        order = ids.argsort(stable=True)
        sorted_ids = ids.index_select(0, order)
        counts = sorted_ids[:, None].eq(torch.arange(4, device=ids.device)).sum(0, dtype=torch.int32)
        ends = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
        return encoded.index_select(0, order).unsqueeze(0), sorted_ids, ends, order

    def parameters_for_core(self, sorted_ids, use_bf16):
        packed = []
        for key, param in self.cell.items():
            if param.ndim == 4 and key != "conv":
                p = param.to(torch.bfloat16) if use_bf16 else param
            else:
                p = param.transpose(-1, -2) if key == "conv" else param
                p = p.unsqueeze(2) if sorted_ids is None else p.index_select(1, sorted_ids).unsqueeze(1)
            packed.append(p.unbind(0))
        return tuple(dict(zip(self.cell.keys(), layer, strict=True))
                     for layer in zip(*packed, strict=True))

    def run_core(self, encoded, ids=None):
        packed, sorted_ids, ends, order = self.packing(encoded, ids)
        grouped = ids is not None and encoded.is_cuda and torch.is_autocast_enabled("cuda")
        params = self.parameters_for_core(sorted_ids, grouped)
        scale = self.apical_scale.tanh()
        scale = (scale[:, None, None] if ids is None else scale[sorted_ids][None, :, None])
        old = self.initial(packed)
        last = torch.zeros_like(packed[:, :, 0])
        outputs = []
        for tick in packed.unbind(2):
            previous = tick
            state = []
            for depth, (p, carry) in enumerate(zip(params, old, strict=True)):
                source = previous + scale * rms(last) if depth == 1 else previous
                previous, new = self._column(source, carry, p, ends)
                state.append(new)
            last = previous
            old = state
            outputs.append((rms(previous) * self.output_norm).mean(0))
        result = torch.stack(outputs, 1)
        return result if ids is None else result.index_select(0, order.argsort())

    def forward(self, x, mode, noise=None):
        encoded, stats = self.encode(x, mode)
        if self.sparse:
            ids, gate, entropy = self.route(encoded, 0. if noise is None else noise)
            core = self.run_core(encoded, ids) * gate[:, None, :]
        else:
            ids, entropy = None, None
            core = self.run_core(encoded)
        return self.predict(core, mode, stats), ids, entropy

    def canonical(self, area, depth):
        cell = CanonicalColumn(WIDTH, HEADS, INNER)
        cell.load_state_dict({**cell.state_dict(), **{
            name: self.cell[name.replace(".", "_")][depth, area].detach().cpu()
            for name in self.weight_names}})
        return cell.eval()

