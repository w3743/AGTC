"""Exact state-dependent CUDA delta scan, one Triton program per batch/head."""
import torch
import triton
import triton.language as tl


@triton.jit
def scan(Q, K, V, G, U, M0, RESET, O, LAST, TRACE, SAVED,
         length: tl.constexpr, heads: tl.constexpr, dim: tl.constexpr,
         tile: tl.constexpr, save: tl.constexpr):
    p = tl.program_id(0)
    x = tl.arange(0, tile)
    valid = (x[:, None] < dim) & (x[None, :] < dim)
    matrix = x[:, None] * dim + x[None, :]
    initial = p * dim * dim + matrix
    mem = tl.load(M0 + initial, valid, 0)
    ua = tl.load(U + (p % heads) * 2)
    ub = tl.load(U + (p % heads) * 2 + 1)
    for t in range(length):
        i = p * length + t
        off = i * dim + x
        cut = tl.load(RESET + (p // heads) * length + t)
        mem = tl.where(cut, 0., mem)
        if save:
            tl.store(SAVED + i * dim * dim + matrix, mem, valid)
        q = tl.load(Q + off, x < dim, 0)
        k = tl.load(K + off, x < dim, 0)
        v = tl.load(V + off, x < dim, 0)
        pred = tl.sum(mem * k[None, :], 1)
        e = v - pred
        surprise = tl.sqrt(tl.sum(e * e, 0))
        z = tl.log(1. + surprise)
        a = tl.sigmoid(tl.load(G + 2 * i) + ua * z)
        b = tl.sigmoid(tl.load(G + 2 * i + 1) + ub * z)
        update = b * (v - a * pred)
        mem = a * mem + update[:, None] * k[None, :]
        out = tl.sum(mem * q[None, :], 1)
        tl.store(O + off, out, x < dim)
        tl.store(TRACE + 3 * i, surprise)
        tl.store(TRACE + 3 * i + 1, a)
        tl.store(TRACE + 3 * i + 2, b)
    tl.store(LAST + initial, mem, valid)


@triton.jit
def reverse(Q, K, V, RESET, LAST_GRAD, DO, TRACE, SAVED,
            DQ, DK, DV, DG, DU, DM,
            length: tl.constexpr, heads: tl.constexpr, dim: tl.constexpr, tile: tl.constexpr):
    p = tl.program_id(0)
    x = tl.arange(0, tile)
    valid = (x[:, None] < dim) & (x[None, :] < dim)
    matrix = x[:, None] * dim + x[None, :]
    index = p * dim * dim + matrix
    grad_mem = tl.load(LAST_GRAD + index, valid, 0)
    du_a = tl.full((), 0., tl.float32)
    du_b = tl.full((), 0., tl.float32)
    for rev in range(length):
        t = length - rev - 1
        i = p * length + t
        off = i * dim + x
        old = tl.load(SAVED + i * dim * dim + matrix, valid, 0)
        q = tl.load(Q + off, x < dim, 0)
        k = tl.load(K + off, x < dim, 0)
        v = tl.load(V + off, x < dim, 0)
        dy = tl.load(DO + off, x < dim, 0)
        s = tl.load(TRACE + 3 * i)
        a = tl.load(TRACE + 3 * i + 1)
        b = tl.load(TRACE + 3 * i + 2)
        pred = tl.sum(old * k[None, :], 1)
        e = v - a * pred
        after = a * old + (b * e[:, None]) * k[None, :]
        dq = tl.sum(after * dy[:, None], 0)
        grad_mem += dy[:, None] * q[None, :]
        grad_outer = tl.sum(grad_mem * k[None, :], 1)
        dpred = -a * b * grad_outer
        dk = tl.sum(grad_mem * (b * e[:, None]) + old * dpred[:, None], 0)
        dv = b * grad_outer
        d_a = (tl.sum(tl.sum(grad_mem * old, 1), 0)
               - b * tl.sum(grad_outer * pred, 0)) * a * (1. - a)
        d_b = tl.sum(e * grad_outer, 0) * b * (1. - b)
        z = tl.log(1. + s)
        du_a += d_a * z
        du_b += d_b * z
        tl.store(DQ + off, dq, x < dim)
        tl.store(DK + off, dk, x < dim)
        tl.store(DV + off, dv, x < dim)
        tl.store(DG + 2 * i, d_a)
        tl.store(DG + 2 * i + 1, d_b)
        cut = tl.load(RESET + (p // heads) * length + t)
        grad_mem = tl.where(cut, 0., a * grad_mem + dpred[:, None] * k[None, :])
    tl.store(DM + index, grad_mem, valid)
    tl.store(DU + p * 2, du_a)
    tl.store(DU + p * 2 + 1, du_b)


class Delta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, gates, coeff, memory, reset, save):
        batch, heads, length, dim = q.shape
        output, last = torch.empty_like(q), torch.empty_like(memory)
        trace = q.new_empty(batch, heads, length, 3)
        saved = q.new_empty(batch, heads, length, dim, dim) if save else q.new_empty(0)
        scan[(batch * heads,)](q, k, v, gates, coeff, memory, reset, output, last, trace,
                               saved, length, heads, dim, triton.next_power_of_2(dim), save,
                               num_warps=4 if dim > 16 else 2)
        ctx.mark_non_differentiable(trace)
        if save:
            ctx.save_for_backward(q, k, v, gates, reset, trace, saved)
        return output, last, trace

    @staticmethod
    def backward(ctx, grad_out, grad_last, _grad_trace):
        q, k, v, gates, reset, trace, saved = ctx.saved_tensors
        batch, heads, length, dim = q.shape
        dq, dk, dv, dg = (torch.empty_like(x) for x in (q, k, v, gates))
        du = q.new_empty(batch, heads, 2)
        dm = q.new_empty(batch, heads, dim, dim)
        reverse[(batch * heads,)](
            q, k, v, reset, grad_last.contiguous(), grad_out.contiguous(), trace, saved,
            dq, dk, dv, dg, du, dm, length, heads, dim, triton.next_power_of_2(dim),
            num_warps=4 if dim > 16 else 2,
        )
        return dq, dk, dv, dg, du.sum(0), dm, None, None


def delta(q, k, v, logits, coefficients, memory, reset):
    save = torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v, logits, coefficients, memory))
    q, k, v, logits = (x.transpose(1, 2).contiguous() for x in (q, k, v, logits))
    out, last, trace = Delta.apply(q, k, v, logits, coefficients.contiguous(),
                                   memory.contiguous(), reset.contiguous(), save)
    return out.transpose(1, 2), last, trace.transpose(1, 2)
