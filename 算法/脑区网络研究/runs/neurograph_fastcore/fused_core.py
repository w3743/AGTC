"""通过 TorchInductor 生成规范柱的 Triton 前向与反向核。"""
from functools import lru_cache

import torch
from torch.nn import functional as F
import triton
from triton import language as tl


@triton.jit
def _delta_step(Z, M, CUT, READ, LAST, DREAD, DLAST, DZ, DM,
                H: tl.constexpr, D: tl.constexpr, R: tl.constexpr, CLIP: tl.constexpr,
                CUT_ON: tl.constexpr, REVERSE: tl.constexpr):
    p = tl.program_id(0)
    row, head = p // H, p % H
    j = tl.arange(0, R)
    valid = j < D
    entry = valid[:, None] & valid[None, :]
    W: tl.constexpr = H * D
    base = row * (4 * W + 2 * H)
    zv = base + head * D + j
    zg = base + 4 * W + 2 * head
    mi = p * D * D + j[:, None] * D + j[None, :]
    ri = p * D + j
    old = tl.load(M + mi, entry, 0.)
    if CUT_ON:
        reset = tl.load(CUT + row) != 0
        old = tl.where(reset, 0., old)
    q0 = tl.load(Z + zv, valid, 0.).to(tl.float32)
    k0 = tl.load(Z + zv + W, valid, 0.).to(tl.float32)
    v = tl.load(Z + zv + 2 * W, valid, 0.).to(tl.float32)
    g = tl.load(Z + zv + 3 * W, valid, 0.).to(tl.float32)
    qn = tl.sqrt(tl.sum(q0 * q0, 0))
    kn = tl.sqrt(tl.sum(k0 * k0, 0))
    qi = 1. / tl.maximum(qn, 1.e-6)
    ki = 1. / tl.maximum(kn, 1.e-6)
    q, k = q0 * qi, k0 * ki
    a = tl.sigmoid(tl.load(Z + zg).to(tl.float32))
    b = tl.sigmoid(tl.load(Z + zg + 1).to(tl.float32))
    prediction = tl.sum(old * k[None, :], 1)
    error = v - a * prediction
    damp = tl.rsqrt(1. + CLIP * tl.sum(error * error, 0))
    update = b * damp * error
    after = a * old + update[:, None] * k[None, :]
    read = tl.sum(after * q[None, :], 1)
    rho = tl.rsqrt(1. + tl.sum(read * read, 0) / D)
    sig = tl.sigmoid(g)
    gate = (g * sig).to(Z.dtype.element_ty).to(tl.float32)
    if not REVERSE:
        tl.store(READ + ri, read * rho * gate, valid)
        tl.store(LAST + mi, after, entry)
    else:
        dy = tl.load(DREAD + ri, valid, 0.)
        dy_read = dy * gate
        dr = rho * (dy_read - read * rho * rho * (tl.sum(dy_read * read, 0) / D))
        dg = (dy * (read * rho)).to(Z.dtype.element_ty).to(tl.float32) * sig * (1. + g * (1. - sig))
        delta = tl.load(DLAST + mi, entry, 0.) + dr[:, None] * q[None, :]
        du = tl.sum(delta * k[None, :], 1)
        projection = tl.sum(error * du, 0)
        dv = b * damp * (du - CLIP * damp * damp * projection * error)
        dp = -a * dv
        dk = tl.sum(delta * update[:, None] + old * dp[:, None], 0)
        dq = tl.sum(after * dr[:, None], 0)
        dq = qi * (dq - tl.where(qn >= 1.e-6, q * tl.sum(q * dq, 0), 0.))
        dk = ki * (dk - tl.where(kn >= 1.e-6, k * tl.sum(k * dk, 0), 0.))
        da = (tl.sum(tl.sum(delta * old, 1), 0) - tl.sum(dv * prediction, 0)) * a * (1. - a)
        db = damp * projection * b * (1. - b)
        dm = a * delta + dp[:, None] * k[None, :]
        if CUT_ON:
            dm = tl.where(reset, 0., dm)
        tl.store(DM + mi, dm, entry)
        tl.store(DZ + zv, dq, valid)
        tl.store(DZ + zv + W, dk, valid)
        tl.store(DZ + zv + 2 * W, dv, valid)
        tl.store(DZ + zv + 3 * W, dg, valid)
        tl.store(DZ + zg, da)
        tl.store(DZ + zg + 1, db)


@torch.library.triton_op("neurograph_fastcore::delta_step", mutates_args={})
def delta_step(z: torch.Tensor, memory: torch.Tensor, cut: torch.Tensor | None,
               clip: float) -> tuple[torch.Tensor, torch.Tensor]:
    batch, heads, dim, _ = memory.shape
    read = memory.new_empty((batch, heads * dim))
    last = torch.empty_like(memory)
    torch.library.wrap_triton(_delta_step)[(batch * heads,)](
        z, memory, cut, read, last, None, None, None, None,
        heads, dim, triton.next_power_of_2(dim), clip, cut is not None, False,
        num_warps=4 if dim > 16 else 2, enable_fp_fusion=False)
    return read, last


def _save_delta(ctx, inputs, output):
    z, memory, cut, ctx.clip = inputs
    ctx.save_for_backward(z, memory, cut)


def _reverse_delta(ctx, dread, dlast):
    z, memory, cut = ctx.saved_tensors
    batch, heads, dim, _ = memory.shape
    dz, dm = torch.empty_like(z), torch.empty_like(memory)
    torch.library.wrap_triton(_delta_step)[(batch * heads,)](
        z, memory, cut, None, None, dread.contiguous(), dlast.contiguous(), dz, dm,
        heads, dim, triton.next_power_of_2(dim), ctx.clip, cut is not None, True,
        num_warps=4 if dim > 16 else 2, enable_fp_fusion=False)
    return dz, dm, None, None


delta_step.register_autograd(_reverse_delta, setup_context=_save_delta)


class _WeightTape(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, bias, length, batch):
        outputs, inputs = weight.shape
        ctx.sizes = inputs, outputs
        ctx.has_bias = bias is not None
        # 线性层只读取权重，tape 仅用于把逐拍激活和伴随梯度带回本层。
        return weight.new_zeros(()).expand(length, batch, inputs + outputs)

    @staticmethod
    def backward(ctx, tape):
        inputs, outputs = ctx.sizes
        x, dy = tape.flatten(0, 1).split((inputs, outputs), -1)
        with torch.autocast("cuda", enabled=False):
            return dy.T @ x, dy.sum(0) if ctx.has_bias else None, None, None


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, tape):
        ctx.save_for_backward(x, weight)
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        with torch.autocast("cuda", enabled=False):
            dx = dy @ weight if ctx.needs_input_grad[0] else None
        tape = torch.cat((x, dy), -1) if ctx.needs_input_grad[3] else None
        return dx, None, None, tape


def linear(x, projection, tape):
    weight, bias = projection
    with torch.autocast("cuda", enabled=False):
        return _Linear.apply(x.to(weight.dtype), weight, bias, tape)


def weights(column, length, batch):
    amp_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else torch.float32
    projections = []

    def project(weight, bias=None, dtype=amp_dtype):
        weight = weight.to(dtype)
        bias = None if bias is None else bias.to(dtype)
        projections.append((weight, bias))

    gru = ()
    if column.gru_active:
        g = column.gru
        gru = (column.gru_norm.weight, column.gru_gate)
        project(g.weight_ih_l0, g.bias_ih_l0, torch.float32)
        project(g.weight_hh_l0, g.bias_hh_l0, torch.float32)
    delta = ()
    if column.delta_active:
        # 三个投影共用同一个卷积输出，沿输出维合并后每拍只调用一次矩阵乘。
        joined = torch.cat((column.qkv.weight, column.out_gate.weight, column.gates.weight))
        bias = F.pad(column.gates.bias, (4 * column.width, 0))
        delta = (column.norm.weight, column.conv, column.mem_scale, column.delta_gate)
        project(joined, bias)
        project(column.out.weight)
    project(column.ff.up.weight)
    project(column.ff.down.weight)
    tapes = tuple(_WeightTape.apply(w, bias, length, batch).unbind(0) for w, bias in projections)
    frozen = tuple((w.detach(), None if bias is None else bias.detach()) for w, bias in projections)
    return (gru, delta, column.ff_norm.weight, frozen), tapes


def rms(x, weight=None):
    return F.rms_norm(x, (x.size(-1),), weight, 1e-6)


def column_step(x, state, cut, parameters, current_tapes, clip):
    hidden, memory, tail = state
    gru, delta, ff_norm, projections = parameters
    p = tuple(zip(projections, current_tapes))
    if gru:
        norm, gate = gru
        with torch.autocast("cuda", enabled=False):
            h = hidden if cut is None else hidden.masked_fill(cut, 0)
            ir, iz, ig = linear(rms(x, norm), *p[0]).chunk(3, -1)
            hr, hz, hg = linear(h, *p[1]).chunk(3, -1)
            r, z = (ir + hr).sigmoid(), (iz + hz).sigmoid()
            candidate = (ig + r * hg).tanh()
            hidden = candidate + z * (h - candidate)
        x = x + hidden * gate
        p = p[2:]
    if delta:
        norm, conv, mem_scale, gate = delta
        window = torch.cat((tail if cut is None else tail.masked_fill(cut[..., None], 0),
                            rms(x, norm)[:, :, None]), -1)
        z = (window * conv).sum(-1)
        tail = window[..., 1:].contiguous()
        read, memory = delta_step(linear(z, *p[0]), memory.contiguous(), cut, clip)
        x = x + mem_scale * linear(read, *p[1]) * gate
        p = p[2:]
    value, gate = linear(rms(x, ff_norm), *p[0]).chunk(2, -1)
    return x + linear(value * F.silu(gate), *p[1]), (hidden, memory, tail)


@lru_cache(maxsize=64)
def compiled_step(basal, apical, geometry, signature):
    # 一个时间步共享同一套核。拓扑与支路结构由张量组的结构特化。
    def step(routes, scales, cut, state, past, parameters, tapes):
        outputs, normalized, next_state = [], {}, []
        for d, clip in enumerate(geometry):
            b = [routes[d][s] * outputs[s] if s >= 0 else routes[d][s] for s in basal[d]]
            x = sum(b[1:], b[0]) if b else torch.zeros_like(state[d][0])
            a = []
            for s in apical[d]:
                if s < 0:
                    a.append(routes[d][s])
                elif s >= d:
                    old = past[s] if cut is None else past[s].masked_fill(cut, 0)
                    a.append(routes[d][s] * old)
                else:
                    a.append(routes[d][s] * normalized[s])
            if a:
                x = x + scales[d] * sum(a[1:], a[0])
            y, carry = column_step(x, state[d], cut, parameters[d], tapes[d], clip)
            outputs.append(y)
            next_state.append(carry)
            if any(d in row for row in apical):
                normalized[d] = rms(y)
        return tuple(outputs), tuple(next_state), {s: normalized[s] for s in past}

    # 让不同拓扑、支路和形状使用独立的 Dynamo 重编译计数。
    step.__code__ = step.__code__.replace()
    return torch.compile(step, fullgraph=True, dynamic=False,
                         options={"epilogue_fusion": True, "emulate_precision_casts": True,
                                  "triton.cudagraphs": False})
