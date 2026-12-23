"""开发机离线用固定脑区链和因果丘脑路由。"""

import torch
from torch import nn
from torch.nn import functional as F
import triton
from triton import language as tl

from runs.neurograph_v8.model import CanonicalColumn
from runs.neurograph_fastcore.fused_core import column_step, delta_step, rms, weights

WIDTH, HEADS, INNER = 48, 4, 96
ARMS = ("Dense-4", "Scale-16 Area-Top1", "Dense-16")
TASKS = ("A4", "MQAR", "CIFAR", "ETT")


def area_step(x, scale, state, past, parameters, tapes, clip):
    """基底输入为前柱完整残差输出，只有柱 1 读上一拍反馈。"""
    carry = []
    for i, (old, p, tape) in enumerate(zip(state, parameters, tapes)):
        if i == 1:
            x = x + scale * past
        x, new = column_step(x, old, None, p, tape, clip)
        carry.append(new)
    return x, tuple(carry), rms(x)


fast_step = torch.compile(
    area_step, dynamic=True, fullgraph=True,
    options={"epilogue_fusion": True, "emulate_precision_casts": True, "triton.cudagraphs": False},
)


@triton.jit
def _project_groups(X, W, BIAS, ENDS, Y, IN: tl.constexpr, OUT: tl.constexpr,
                    WK: tl.constexpr, WN: tl.constexpr,
                    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BIASED: tl.constexpr):
    expert = tl.program_id(2)
    lo = tl.load(ENDS + expert - 1, expert > 0, 0)
    hi = tl.load(ENDS + expert)
    base = lo + tl.program_id(0) * M
    if base < hi:
        row = base + tl.arange(0, M)
        col = tl.program_id(1) * N + tl.arange(0, N)
        depth = tl.arange(0, K)
        x = tl.load(X + row[:, None] * IN + depth[None, :],
                    (row[:, None] < hi) & (depth[None, :] < IN), 0)
        w = tl.load(W + expert * IN * OUT + depth[:, None] * WK + col[None, :] * WN,
                    (depth[:, None] < IN) & (col[None, :] < OUT), 0)
        result = tl.dot(x, w, input_precision="tf32x3")
        if BIASED:
            bias = tl.load(BIAS + expert * OUT + col, col < OUT, 0).to(tl.float32)
            result = result + bias[None, :]
        tl.store(Y + row[:, None] * OUT + col[None, :], result,
                 (row[:, None] < hi) & (col[None, :] < OUT))


@triton.jit
def _projection_weight_grad(TAPE, ENDS, OUT, LENGTH: tl.constexpr, IN: tl.constexpr,
                            WIDTH_OUT: tl.constexpr, SPLITS: tl.constexpr, PAD_IN: tl.constexpr,
                            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    expert, part = tl.program_id(2) // SPLITS, tl.program_id(2) % SPLITS
    lo = tl.load(ENDS + expert - 1, expert > 0, 0) * LENGTH
    hi = tl.load(ENDS + expert) * LENGTH
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    result = tl.full((BM, BN), 0, tl.float32)
    for start in range(lo + part * BK, hi, SPLITS * BK):
        row = start + k
        base = row * (IN + WIDTH_OUT)
        x = tl.load(TAPE + m[:, None] + base[None, :],
                    (m[:, None] < IN) & (row[None, :] < hi), 0)
        if PAD_IN > IN:
            x = tl.where((m[:, None] == IN) & (row[None, :] < hi), 1., x).to(x.dtype)
        dy = tl.load(TAPE + base[:, None] + IN + n[None, :],
                     (row[:, None] < hi) & (n[None, :] < WIDTH_OUT), 0)
        result += tl.dot(x, dy, input_precision="tf32x3")
    index = (expert * SPLITS + part) * PAD_IN * WIDTH_OUT + m[:, None] * WIDTH_OUT + n[None, :]
    tl.store(OUT + index, result, (m[:, None] < PAD_IN) & (n[None, :] < WIDTH_OUT))


def group_project(x, weight, bias, ends):
    batch, inputs = x.shape
    outputs = weight.size(-1)
    projected = x.new_empty((batch, outputs))
    _project_groups[(triton.cdiv(batch, 16), triton.cdiv(outputs, 32), len(ends))](
        x.contiguous(), weight, bias, ends, projected, inputs, outputs,
        weight.stride(1), weight.stride(2), 16, 32, triton.next_power_of_2(inputs),
        bias is not None, num_warps=4, enable_fp_fusion=False)
    return projected


class _GroupTape(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, bias, ends, length, batch):
        experts, inputs, outputs = weight.shape
        ctx.shape = inputs, outputs, bias is not None
        ctx.save_for_backward(ends)
        return weight.new_zeros(()).expand(length, batch, inputs + outputs)

    @staticmethod
    def backward(ctx, tape):
        (ends,) = ctx.saved_tensors
        inputs, outputs, biased = ctx.shape
        padded = inputs + int(biased)
        # 行先按区排列，再按每条序列的时间排列。空区的规约为零。
        length = tape.size(0)
        tape = tape.transpose(0, 1).contiguous()
        splits = 8
        partials = torch.empty((len(ends), splits, padded, outputs), device=tape.device, dtype=torch.float32)
        _projection_weight_grad[(triton.cdiv(padded, 16), triton.cdiv(outputs, 32), len(ends) * splits)](
            tape, ends, partials, length, inputs, outputs, splits, padded, 16, 32, 32,
            num_warps=4, enable_fp_fusion=False)
        total = partials.sum(1).to(tape.dtype)
        return total[:, :inputs], total[:, inputs] if biased else None, None, None, None


class _GroupLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, ends, tape):
        ctx.save_for_backward(x, weight, ends)
        return group_project(x, weight, bias, ends)

    @staticmethod
    def backward(ctx, dy):
        x, weight, ends = ctx.saved_tensors
        dx = group_project(dy, weight.transpose(1, 2), None, ends)
        tape = torch.cat((x, dy), -1)
        return dx, None, None, None, tape


def grouped_step(x, scale, state, past, parameters, tapes, clip, ends):
    carry = []
    for i, ((hidden, memory, tail), p, current) in enumerate(zip(state, parameters, tapes)):
        if i == 1:
            x = x + scale * past
        gru, delta, ff_norm, projections = p
        pairs = tuple(zip(projections, current))

        def project(signal, index):
            (weight, bias), tape = pairs[index]
            return _GroupLinear.apply(signal.to(weight.dtype), weight, bias, ends, tape)

        norm, gate = gru
        ir, iz, ig = project(rms(x) * norm, 0).chunk(3, -1)
        hr, hz, hg = project(hidden, 1).chunk(3, -1)
        r, z = (ir + hr).sigmoid(), (iz + hz).sigmoid()
        candidate = (ig + r * hg).tanh()
        hidden = candidate + z * (hidden - candidate)
        x = x + hidden * gate

        norm, conv, mem_scale, gate = delta
        window = torch.cat((tail, (rms(x) * norm)[:, :, None]), -1)
        z = (window * conv).sum(-1)
        tail = window[..., 1:].contiguous()
        read, memory = delta_step(project(z, 2), memory.contiguous(), None, clip)
        x = x + mem_scale * project(read, 3) * gate

        value, gate = project(rms(x) * ff_norm, 4).chunk(2, -1)
        x = x + project(value * F.silu(gate), 5)
        carry.append((hidden, memory, tail))
    return x, tuple(carry), rms(x)


fast_grouped = torch.compile(
    grouped_step, dynamic=True, fullgraph=True,
    options={"epilogue_fusion": True, "emulate_precision_casts": True, "triton.cudagraphs": False},
)


class CorticalArea(nn.Module):
    def __init__(self):
        super().__init__()
        self.columns = nn.ModuleList(CanonicalColumn(WIDTH, HEADS, INNER) for _ in range(4))
        self.apical_scale = nn.Parameter(torch.tensor(.15))
        self.norm = nn.RMSNorm(WIDTH, eps=1e-6)
        if any(sum(p.numel() for p in c.parameters()) != 40_232 for c in self.columns):
            raise ValueError("规范柱参数量变化")

    def initial(self, x):
        carry = tuple((h, m, tail.transpose(1, 2).contiguous())
                      for h, m, tail in (c.initial(len(x), x.device) for c in self.columns))
        return carry, x.new_zeros((len(x), WIDTH), dtype=torch.float32)

    def prepare(self, length, batch):
        return tuple(zip(*(weights(c, length, batch) for c in self.columns)))

    def forward(self, x):
        length = x.size(1)
        parameters, tapes = self.prepare(length, len(x))
        state, past = self.initial(x)
        clip = self.columns[0].clip_inv_sq
        scale = self.apical_scale.tanh()
        outputs = []
        # 明确拥有批行连续布局，并避免 autocast 把长期状态降为 BF16。
        for t, signal in enumerate(x.float().transpose(0, 1).contiguous().unbind(0)):
            current = tuple(tuple(tape[t] for tape in col) for col in tapes)
            out, state, past = fast_step(signal, scale, state, past, parameters, current, clip)
            outputs.append(out)
        return self.norm(torch.stack(outputs, dim=1))


class CorticalAreaGraph(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        # 各臂先初始化相同前端和读出，然后初始化首区。
        self.encoders = nn.ModuleDict({
            "A4": nn.Embedding(12, WIDTH),
            "MQAR": nn.Embedding(128, WIDTH, padding_idx=0),
            "CIFAR": nn.Linear(48, WIDTH),
            "ETT": nn.Linear(7, WIDTH),
        })
        self.heads = nn.ModuleDict({
            "A4": nn.Linear(WIDTH, 12),
            "MQAR": nn.Linear(WIDTH, 64),
            "CIFAR": nn.Linear(WIDTH, 10),
            "ETT": nn.Linear(WIDTH, 7),
        })
        self.temporal = nn.Linear(96, 96)
        self.areas = nn.ModuleList(CorticalArea() for _ in range(1 if arm == ARMS[0] else 4))
        self.fuse_norm = nn.RMSNorm(WIDTH, eps=1e-6) if arm == ARMS[2] else None
        self.sentinel = (nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 4))
                         if arm == ARMS[1] else None)

    def encode(self, task, x):
        return self.encoders[task](x).float()

    def logits(self, x):
        return self.sentinel(rms(x.float())).float()

    def choose(self, prefix, noise=None):
        logits = self.logits(prefix)
        if noise is not None:
            logits = logits + noise
        probabilities = logits.softmax(dim=-1)
        return probabilities, probabilities.detach().argmax(-1)

    def backbone(self, x, selected=None):
        if self.arm == ARMS[0]:
            return self.areas[0](x)
        if self.arm == ARMS[2]:
            size = len(x)
            area_id = torch.arange(4, device=x.device).repeat_interleave(size)
            ends = torch.arange(1, 5, device=x.device, dtype=torch.int32) * size
            outputs = self._run_groups(x.repeat(4, 1, 1), area_id, ends)
            return self.fuse_norm(outputs.view(4, size, *outputs.shape[1:]).mean(0))
        # 区间边界留在设备上，循环中的分组投影只计算区间实际拥有的行。
        order = selected.argsort(stable=True)
        area_id = selected.index_select(0, order)
        ends = (area_id[:, None] <= torch.arange(4, device=x.device)).sum(0, dtype=torch.int32)
        output = self._run_groups(x.index_select(0, order), area_id, ends)
        return output.index_select(0, order.argsort())

    def _run_groups(self, x, area_id, ends):
        batch, length, _ = x.shape
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else torch.float32

        def pick(sequence):
            return torch.stack(tuple(sequence)).index_select(0, area_id)

        def projection(ws, bs, kind):
            w = torch.stack(tuple(ws)).transpose(1, 2).contiguous().to(kind)
            bias = None if bs is None else torch.stack(tuple(bs)).to(kind)
            tape = _GroupTape.apply(w, bias, ends, length, batch).unbind(0)
            return (w.detach(), None if bias is None else bias.detach()), tape

        parameters, tapes = [], []
        for columns in zip(*(area.columns for area in self.areas)):
            p, tape = zip(
                projection((c.gru.weight_ih_l0 for c in columns), (c.gru.bias_ih_l0 for c in columns), torch.float32),
                projection((c.gru.weight_hh_l0 for c in columns), (c.gru.bias_hh_l0 for c in columns), torch.float32),
                projection((torch.cat((c.qkv.weight, c.out_gate.weight, c.gates.weight)) for c in columns),
                           (F.pad(c.gates.bias, (4 * WIDTH, 0)) for c in columns), dtype),
                projection((c.out.weight for c in columns), None, dtype),
                projection((c.ff.up.weight for c in columns), None, dtype),
                projection((c.ff.down.weight for c in columns), None, dtype),
            )
            gru = pick(c.gru_norm.weight for c in columns), pick(c.gru_gate for c in columns)[:, None]
            delta = (pick(c.norm.weight for c in columns), pick(c.conv for c in columns),
                     pick(c.mem_scale for c in columns), pick(c.delta_gate for c in columns)[:, None])
            parameters.append((gru, delta, pick(c.ff_norm.weight for c in columns), p))
            tapes.append(tape)
        state, past = self.areas[0].initial(x)
        scale = pick(a.apical_scale for a in self.areas).tanh()[:, None]
        clip = self.areas[0].columns[0].clip_inv_sq
        outputs = []
        for t, signal in enumerate(x.float().transpose(0, 1).contiguous().unbind(0)):
            current = tuple(tuple(tape[t] for tape in col) for col in tapes)
            y, state, past = fast_grouped(signal, scale, state, past, tuple(parameters), current, clip, ends)
            outputs.append(y)
        return rms(torch.stack(outputs, 1)) * pick(a.norm.weight for a in self.areas)[:, None]

    def predict(self, task, y, queries=None):
        if task == "CIFAR":
            return self.heads[task](y[:, -16:].mean(1))
        if task == "MQAR":
            y = y.gather(1, queries[..., None].expand(-1, -1, y.size(-1)))
        if task == "ETT":
            channel = self.heads[task](y).transpose(1, 2)
            return self.temporal(channel).transpose(1, 2)
        return self.heads[task](y)

    @torch.no_grad()
    def stream(self, x, stay_bonus=.15):
        """连续输入只累积当前已见证据。区休眠期间保留其独立递归状态。"""
        # 每拍 MLP 无时序依赖，预计算只是把四段送入同一个逐拍变换。
        logits = self.logits(x)
        carry = [area.initial(x[None]) for area in self.areas]
        prepared = [area.prepare(1, 1) for area in self.areas]
        scales = [area.apical_scale.tanh() for area in self.areas]
        score = torch.zeros_like(logits[0])
        active, trace = None, []
        for signal, evidence in zip(x, logits):
            score = .85 * score + .15 * evidence
            if active is not None:
                score[active] += stay_bonus
            active = int(score.argmax())
            params, tapes = prepared[active]
            state, past = carry[active]
            out, state, past = fast_step(signal[None], scales[active], state, past, params,
                                         tuple(tuple(tape[0] for tape in col) for col in tapes),
                                         self.areas[active].columns[0].clip_inv_sq)
            self.areas[active].norm(out)
            carry[active] = state, past
            trace.append(active)
        return trace


def routing_loss(probabilities, selected):
    # 每个张量均先按样本平均，再对四个模态等权求平均。
    hard = torch.stack([F.one_hot(s, 4).float().mean(0) for s in selected]).mean(0)
    soft = torch.stack([p.mean(0) for p in probabilities]).mean(0)
    entropy = torch.stack([-(p * p.clamp_min(1e-12).log()).sum(-1).mean()
                           for p in probabilities]).mean()
    return .075 * (4 * hard * soft).sum() + .02 * entropy
