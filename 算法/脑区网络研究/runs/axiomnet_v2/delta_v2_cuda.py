"""Fused matrix scan and detached-surprise adjoint."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["length"])
def _scan(Q, K, V, G, U, M0, RESET, O, LAST, TRACE, SAVED,
          length, heads: tl.constexpr, dim: tl.constexpr,
          tile: tl.constexpr, save: tl.constexpr, trace: tl.constexpr):
    p = tl.program_id(0)
    x = tl.arange(0, tile)
    valid = (x[:, None] < dim) & (x[None, :] < dim)
    matrix = x[:, None] * dim + x[None, :]
    initial = p * dim * dim + matrix
    mem = tl.load(M0 + initial, valid, 0)
    tau = tl.load(U + (p % heads) * 3)
    gamma = tl.load(U + (p % heads) * 3 + 1)
    damping = tl.load(U + (p % heads) * 3 + 2)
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
        alpha = tl.sigmoid(tl.load(G + 2 * i))
        beta = 2. * tl.sigmoid(tl.load(G + 2 * i + 1))
        pred = tl.sum(mem * k[None, :], 1)
        error = v - alpha * pred
        surprise = tl.sqrt(tl.sum(error * error, 0))
        brake = tl.sigmoid(tau - gamma * libdevice.log1p(surprise))
        inverse = tl.div_rn(1., 1. + damping * surprise)
        beta_eff = beta * brake
        gain = beta_eff * inverse
        mem = alpha * mem + (gain * error[:, None]) * k[None, :]
        read = tl.sum(mem * q[None, :], 1)
        tl.store(O + off, read, x < dim)
        if save or trace:
            tl.store(TRACE + 6 * i, surprise)
            tl.store(TRACE + 6 * i + 1, alpha)
            tl.store(TRACE + 6 * i + 2, beta_eff)
            tl.store(TRACE + 6 * i + 3, inverse)
            tl.store(TRACE + 6 * i + 4, beta)
            tl.store(TRACE + 6 * i + 5, brake)
    tl.store(LAST + initial, mem, valid)


@triton.jit(do_not_specialize=["length"])
def _reverse(Q, K, V, RESET, LAST_GRAD, DO, TRACE, SAVED,
             DQ, DK, DV, DG, DU, DM,
             length, heads: tl.constexpr, dim: tl.constexpr, tile: tl.constexpr):
    p = tl.program_id(0)
    x = tl.arange(0, tile)
    valid = (x[:, None] < dim) & (x[None, :] < dim)
    matrix = x[:, None] * dim + x[None, :]
    initial = p * dim * dim + matrix
    grad_mem = tl.load(LAST_GRAD + initial, valid, 0)
    d_tau = tl.full((), 0., tl.float32)
    d_gamma = tl.full((), 0., tl.float32)
    d_damping = tl.full((), 0., tl.float32)
    for rev in range(length):
        t = length - rev - 1
        i = p * length + t
        off = i * dim + x
        mem = tl.load(SAVED + i * dim * dim + matrix, valid, 0)
        q = tl.load(Q + off, x < dim, 0)
        k = tl.load(K + off, x < dim, 0)
        v = tl.load(V + off, x < dim, 0)
        dy = tl.load(DO + off, x < dim, 0)
        surprise = tl.load(TRACE + 6 * i)
        alpha = tl.load(TRACE + 6 * i + 1)
        beta_eff = tl.load(TRACE + 6 * i + 2)
        inverse = tl.load(TRACE + 6 * i + 3)
        beta = tl.load(TRACE + 6 * i + 4)
        brake = tl.load(TRACE + 6 * i + 5)
        gain = beta_eff * inverse
        pred = tl.sum(mem * k[None, :], 1)
        error = v - alpha * pred
        write = gain * error
        after = alpha * mem + write[:, None] * k[None, :]
        dq = tl.sum(after * dy[:, None], 0)
        grad_mem += dy[:, None] * q[None, :]
        grad_write = tl.sum(grad_mem * k[None, :], 1)
        dv = gain * grad_write
        dpred = -alpha * dv
        dk = tl.sum(grad_mem * write[:, None] + mem * dpred[:, None], 0)
        d_alpha = tl.sum(tl.sum(grad_mem * mem, 1) - dv * pred, 0)
        d_gain = tl.sum(grad_write * error, 0)
        d_beta = d_gain * gain * (1. - 0.5 * beta)
        d_brake_logit = d_gain * gain * (1. - brake)
        d_tau += d_brake_logit
        d_gamma -= d_brake_logit * libdevice.log1p(surprise)
        d_damping -= d_gain * gain * inverse * surprise
        tl.store(DQ + off, dq, x < dim)
        tl.store(DK + off, dk, x < dim)
        tl.store(DV + off, dv, x < dim)
        tl.store(DG + 2 * i, d_alpha * alpha * (1. - alpha))
        tl.store(DG + 2 * i + 1, d_beta)
        cut = tl.load(RESET + (p // heads) * length + t)
        grad_mem = tl.where(cut, 0., alpha * grad_mem + dpred[:, None] * k[None, :])
    tl.store(DM + initial, grad_mem, valid)
    tl.store(DU + p * 3, d_tau)
    tl.store(DU + p * 3 + 1, d_gamma)
    tl.store(DU + p * 3 + 2, d_damping)


class _Delta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, logits, coefficients, memory, reset, save, trace):
        batch, heads, length, dim = q.shape
        output, last = torch.empty_like(q), torch.empty_like(memory)
        values = q.new_empty((batch, heads, length, 6) if save or trace else (0,))
        saved = q.new_empty((batch, heads, length, dim, dim) if save else (0,))
        _scan[(batch * heads,)](
            q, k, v, logits, coefficients, memory, reset, output, last, values, saved,
            length, heads, dim, triton.next_power_of_2(dim), save, trace,
            num_warps=4 if dim > 16 else 2, enable_fp_fusion=False,
        )
        ctx.mark_non_differentiable(values)
        if save:
            ctx.save_for_backward(q, k, v, reset, values, saved)
        return output, last, values

    @staticmethod
    def backward(ctx, grad_output, grad_last, _grad_values):
        q, k, v, reset, values, saved = ctx.saved_tensors
        batch, heads, length, dim = q.shape
        dq, dk, dv = (torch.empty_like(x) for x in (q, k, v))
        dg = q.new_empty((batch, heads, length, 2))
        du = q.new_empty((batch, heads, 3))
        dm = q.new_empty((batch, heads, dim, dim))
        _reverse[(batch * heads,)](
            q, k, v, reset, grad_last.contiguous(), grad_output.contiguous(), values, saved,
            dq, dk, dv, dg, du, dm, length, heads, dim, triton.next_power_of_2(dim),
            num_warps=4 if dim > 16 else 2, enable_fp_fusion=False,
        )
        return dq, dk, dv, dg, du.sum(0), dm, None, None, None


def delta(q, k, v, logits, coefficients, memory, reset, trace=False):
    save = torch.is_grad_enabled() and any(
        x.requires_grad for x in (q, k, v, logits, coefficients, memory)
    )
    q, k, v, logits = (x.transpose(1, 2).contiguous() for x in (q, k, v, logits))
    output, last, values = _Delta.apply(
        q, k, v, logits, coefficients.contiguous(), memory.contiguous(), reset.contiguous(), save, trace
    )
    return output.transpose(1, 2), last, values.transpose(1, 2) if trace else None
