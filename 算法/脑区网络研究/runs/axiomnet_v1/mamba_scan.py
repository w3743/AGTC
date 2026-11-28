"""Chunked, fused Mamba-1 selective scan with FP32 chunk boundary states."""
import torch
import triton
import triton.language as tl


@triton.jit
def compose(left_a, left_b, right_a, right_b):
    return right_a * left_a, right_a * left_b + right_b


@triton.jit
def block_inputs(Z, DT, B, A, batch, times, channels, states,
                 length: tl.constexpr, width: tl.constexpr):
    zpos = (batch * length + times[:, None]) * width + channels[None, :]
    valid = (times[:, None] < length) & (channels[None, :] < width)
    dt = tl.load(DT + zpos, valid, 0)
    z = tl.load(Z + zpos, valid, 0)
    bpos = (batch * length + times[:, None]) * 16 + states[None, :]
    b = tl.load(B + bpos, times[:, None] < length, 0)
    a = tl.exp(dt[:, :, None] * A[None, :, :])
    v = (dt * z)[:, :, None] * b[:, None, :]
    return zpos, bpos, valid, a, v, z, dt, b


@triton.jit
def forward(Z, DT, A, B, C, OUT, CHECKPOINTS,
            length: tl.constexpr, width: tl.constexpr, segment: tl.constexpr,
            lanes: tl.constexpr, chunks: tl.constexpr, save: tl.constexpr):
    batch, group = tl.program_id(0), tl.program_id(1)
    step = tl.arange(0, segment)
    channel = group * lanes + tl.arange(0, lanes)
    state = tl.arange(0, 16)
    addr = channel[:, None] * 16 + state[None, :]
    coeff = tl.load(A + addr, channel[:, None] < width, 0)
    boundary = tl.full((lanes, 16), 0., tl.float32)
    for chunk in range(chunks):
        if save:
            tl.store(CHECKPOINTS + (batch * chunks + chunk) * width * 16 + addr,
                     boundary, channel[:, None] < width)
        times = chunk * segment + step
        zpos, bpos, valid, a, v, _, _, _ = block_inputs(Z, DT, B, coeff, batch, times, channel,
                                                         state, length, width)
        v += tl.where(step[:, None, None] == 0, a * boundary[None, :, :], 0.)
        _, h = tl.associative_scan((a, v), 0, compose)
        c = tl.load(C + bpos, times[:, None] < length, 0)
        y = tl.sum(h * c[:, None, :], 2)
        tl.store(OUT + zpos, y, valid)
        boundary = tl.sum(tl.where(step[:, None, None] == segment-1, h, 0.), 0)


@triton.jit
def backward(Z, DT, A, B, C, DY, CHECKPOINTS, DZ, DDT, DA, DB, DC,
             batches: tl.constexpr, length: tl.constexpr, width: tl.constexpr,
             segment: tl.constexpr, lanes: tl.constexpr, chunks: tl.constexpr):
    batch, group = tl.program_id(0), tl.program_id(1)
    step = tl.arange(0, segment)
    channel = group * lanes + tl.arange(0, lanes)
    state = tl.arange(0, 16)
    addr = channel[:, None] * 16 + state[None, :]
    coeff = tl.load(A + addr, channel[:, None] < width, 0)
    carry = tl.full((lanes, 16), 0., tl.float32)
    da = tl.full((lanes, 16), 0., tl.float32)
    prev = tl.broadcast_to(tl.maximum(step-1, 0)[:, None, None], (segment, lanes, 16))
    for rev in range(chunks):
        chunk = chunks - rev - 1
        times = chunk * segment + step
        zpos, bpos, valid, a, v, z, dt, b = block_inputs(Z, DT, B, coeff, batch, times, channel,
                                                         state, length, width)
        boundary = tl.load(CHECKPOINTS + (batch * chunks + chunk) * width * 16 + addr,
                           channel[:, None] < width, 0)
        v += tl.where(step[:, None, None] == 0, a * boundary[None, :, :], 0.)
        _, h = tl.associative_scan((a, v), 0, compose)
        hprev = tl.where(step[:, None, None] == 0, boundary[None, :, :], tl.gather(h, prev, 0))
        c = tl.load(C + bpos, times[:, None] < length, 0)
        dy = tl.load(DY + zpos, valid, 0)
        next_dt = tl.load(DT + zpos + width, valid & (times[:, None] + 1 < length), 0)
        next_a = tl.exp(next_dt[:, :, None] * coeff[None, :, :])
        forcing = dy[:, :, None] * c[:, None, :]
        forcing += tl.where(step[:, None, None] == segment-1, carry[None, :, :], 0.)
        _, g = tl.associative_scan((next_a, forcing), 0, compose, reverse=True)
        carry = tl.sum(tl.where(step[:, None, None] == 0, g * a, 0.), 0)
        dz = tl.sum(g * b[:, None, :], 2) * dt
        ddt = tl.sum(g * (a * hprev * coeff[None, :, :] + z[:, :, None] * b[:, None, :]), 2)
        da += tl.sum(g * a * hprev * dt[:, :, None], 0)
        db = tl.sum(g * (dt*z)[:, :, None], 1)
        dc = tl.sum(h * dy[:, :, None], 1)
        tl.store(DZ + zpos, dz, valid)
        tl.store(DDT + zpos, ddt, valid)
        partial = group * batches * length * 16 + bpos
        tl.store(DB + partial, db, times[:, None] < length)
        tl.store(DC + partial, dc, times[:, None] < length)
    tl.store(DA + batch * width * 16 + addr, da, channel[:, None] < width)


class SelectiveScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, dt, a, b, c, save):
        batch, length, width = z.shape
        lanes, segment = 4, 32
        chunks = triton.cdiv(length, segment)
        out = torch.empty_like(z)
        stamps = z.new_empty(batch, chunks, width, 16) if save else z.new_empty(0)
        forward[(batch, triton.cdiv(width, lanes))](
            z, dt, a, b, c, out, stamps, length, width, segment, lanes, chunks, save, num_warps=4)
        if save:
            ctx.save_for_backward(z, dt, a, b, c, stamps)
        return out

    @staticmethod
    def backward(ctx, dy):
        z, dt, a, b, c, stamps = ctx.saved_tensors
        batch, length, width = z.shape
        lanes, segment = 4, 32
        groups, chunks = triton.cdiv(width, lanes), triton.cdiv(length, segment)
        dz, ddt = torch.empty_like(z), torch.empty_like(dt)
        da = z.new_empty(batch, width, 16)
        db = z.new_empty(groups, batch, length, 16)
        dc = torch.empty_like(db)
        backward[(batch, groups)](
            z, dt, a, b, c, dy.contiguous(), stamps, dz, ddt, da, db, dc,
            batch, length, width, segment, lanes, chunks, num_warps=4)
        return dz, ddt, da.sum(0), db.sum(0), dc.sum(0), None


def scan(z, dt, a, b, c):
    if a.shape[-1] != 16:
        raise ValueError("Selective scan expects 16 states per channel")
    args = tuple(x.float().contiguous() for x in (z, dt, a, b, c))
    save = torch.is_grad_enabled() and any(x.requires_grad for x in args)
    return SelectiveScan.apply(*args, save)
