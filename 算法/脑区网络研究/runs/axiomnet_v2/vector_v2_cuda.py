"""Persistent bounded-vector scan with a batched weight-gradient reduction."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["length"])
def _forward(U, R, X, W, S0, CUT, Y, size: tl.constexpr, length, tile: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, tile)
    valid = (i[:, None] < size) & (i[None, :] < size)
    w = tl.load(W + i[:, None] * size + i[None, :], valid, 0.)
    state = tl.load(S0 + row * size + i, i < size, 0.)
    for t in range(length):
        step = row * length + t
        off = step * size + i
        state = tl.where(tl.load(CUT + step), 0., state)
        u = tl.load(U + off, i < size, 0.)
        r = tl.load(R + off, i < size, 0.)
        x = tl.load(X + off, i < size, 0.)
        proposal = libdevice.tanh(x + tl.sum(w * (r * state)[None, :], 1))
        state = (1. - u) * state + u * proposal
        tl.store(Y + off, state, i < size)


@triton.jit(do_not_specialize=["length"])
def _backward(U, R, X, W, S0, CUT, Y, DY, DU, DR, DX, DS0, FACTOR,
              size: tl.constexpr, length, tile: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, tile)
    valid = (i[:, None] < size) & (i[None, :] < size)
    w = tl.load(W + i[:, None] * size + i[None, :], valid, 0.)
    grad = tl.full((tile,), 0., tl.float32)
    initial = tl.load(S0 + row * size + i, i < size, 0.)
    for rev in range(length):
        t = length - rev - 1
        step = row * length + t
        off = step * size + i
        cut = tl.load(CUT + step)
        previous = tl.load(Y + off - size, (t > 0) & (i < size), 0.)
        previous = tl.where(cut, 0., tl.where(t == 0, initial, previous))
        u = tl.load(U + off, i < size, 0.)
        r = tl.load(R + off, i < size, 0.)
        x = tl.load(X + off, i < size, 0.)
        product = r * previous
        proposal = libdevice.tanh(x + tl.sum(w * product[None, :], 1))
        grad += tl.load(DY + off, i < size, 0.)
        dx = grad * u * (1. - proposal * proposal)
        dfactor = tl.sum(w * dx[:, None], 0)
        tl.store(DU + off, grad * (proposal - previous), i < size)
        tl.store(DR + off, dfactor * previous, i < size)
        tl.store(DX + off, dx, i < size)
        tl.store(FACTOR + off, product, i < size)
        grad = tl.where(cut, 0., (1. - u) * grad + dfactor * r)
    tl.store(DS0 + row * size + i, grad, i < size)


class _Vector(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, r, x, weight, state, cut, save):
        batch, length, size = x.shape
        y = torch.empty_like(x)
        _forward[(batch,)](
            u, r, x, weight, state, cut, y, size, length, triton.next_power_of_2(size),
            num_warps=4 if size <= 64 else 8, enable_fp_fusion=False,
        )
        if save:
            ctx.save_for_backward(u, r, x, weight, state, cut, y)
        return y

    @staticmethod
    def backward(ctx, dy):
        u, r, x, weight, state, cut, y = ctx.saved_tensors
        batch, length, size = x.shape
        du, dr, dx, factors = (torch.empty_like(x) for _ in range(4))
        ds = torch.empty_like(state)
        _backward[(batch,)](
            u, r, x, weight, state, cut, y, dy.contiguous(), du, dr, dx, ds, factors,
            size, length, triton.next_power_of_2(size),
            num_warps=4 if size <= 64 else 8, enable_fp_fusion=False,
        )
        dw = dx.flatten(0, 1).T @ factors.flatten(0, 1)
        return du, dr, dx, dw, ds, None, None


def vector(u, r, x, weight, state, cut):
    inputs = (u, r, x, weight, state)
    save = torch.is_grad_enabled() and any(value.requires_grad for value in inputs)
    return _Vector.apply(*(value.contiguous() for value in inputs), cut.contiguous(), save)
