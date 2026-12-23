"""NeuroField 阻尼 Delta-Rule 扫描及完整模型的融合边界。

1. 给定整段 q、k、v、alpha、beta 后，各样本各头可独立扫描。一个
   Triton program 持有一个 FP32 矩阵，逐拍复用寄存器和片上归约，
   只向全局内存写读出、末态和训练所需的分块起点。反向传播保留状态
   的伴随矩阵，按需重放当前块的前缀。reset 通过掩码截断状态和梯度。
   有独立投影的模型可将 v5 的 [B, N, H, d, d] 按柱合并到头维，
   并在送入扫描前完成投影和头内归一化。各头保留各自的衰减门控。
2. 完整 v5 每拍的矩阵读取参与 THINK 门控 MLP，THINK 的输出再参与
   k、v、alpha、beta 的写入投影。同一波内可批量做各柱的投影和融合
   卷积、归一化、门控、矩阵读取与写回等短算子。工作空间读写依赖跨柱
   归约，后续波也依赖上一波更新后的 highway 和 workspace。逐拍要保留
   这些依赖，以及卷积历史和工作空间的 reset。
3. 对固定的批量、块长和波数，可用静态 CUDA Graph 捕获一个时间块
   内按依赖顺序执行的投影 GEMM、融合算子和归约，并在块边界传递
   三项状态。只依赖外部输入的投影分量可以跨拍批量预计算；依赖读取、
   THINK 或工作空间的投影仍按拍、按波执行。CUDA Graph 降低调度
   开销，矩阵状态跨投影调用的访存则取决于进一步的单拍或持久化融合。
"""

from __future__ import annotations

import argparse
import time

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    triton = None


def _triton_jit(fn):
    return triton.jit(fn) if triton is not None else fn


_CHUNK = 8
_NUM_WARPS = 4
_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_PARITY_LIMIT = 1e-4


@_triton_jit
def _write_terms(M, K, V, Alpha, Beta, offset, idx, D: tl.constexpr):
    key = tl.load(K + offset * D + idx, idx < D, other=0).to(tl.float32)
    value = tl.load(V + offset * D + idx, idx < D, other=0).to(tl.float32)
    alpha = tl.load(Alpha + offset).to(tl.float32)
    beta = tl.load(Beta + offset).to(tl.float32)
    read_key = tl.sum(M * key[None, :], axis=1)
    error = value - alpha * read_key
    damping = tl.rsqrt(1.0 + (0.25 / D) * tl.sum(error * error, axis=0))
    write = (beta * damping) * error
    return key, alpha, beta, read_key, error, damping, write


@_triton_jit
def _clear_state(M, Reset, batch, t, T: tl.constexpr):
    if Reset is not None:
        cut = tl.load(Reset + batch * T + t)
        return tl.where(cut, 0.0, M)
    return M


@_triton_jit
def _store_grad(pointer, value, mask=True):
    # Match PyTorch's round-to-nearest when the original input is BF16 or FP16.
    tl.store(pointer, value.to(pointer.dtype.element_ty, fp_downcast_rounding="rtne"), mask)


@_triton_jit
def _scan_forward(
    Q, K, V, Alpha, Beta, Initial, Reset, Read, Final, Boundaries,
    T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    PAD: tl.constexpr, CHUNK: tl.constexpr,
):
    head_id = tl.program_id(0).to(tl.int64)
    batch, head = head_id // H, head_id % H
    idx = tl.arange(0, PAD)
    valid = (idx[:, None] < D) & (idx[None, :] < D)
    matrix = idx[:, None] * D + idx[None, :]
    state_offset = head_id * D * D + matrix
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK
    if Initial is None:
        M = tl.full((PAD, PAD), 0.0, tl.float32)
    else:
        M = tl.load(Initial + state_offset, valid, other=0).to(tl.float32)

    for block in range(blocks):
        if Boundaries is not None:
            boundary = (head_id * blocks + block) * D * D + matrix
            tl.store(Boundaries + boundary, M, valid)
        start = block * CHUNK
        for t in range(start, tl.minimum(start + CHUNK, T)):
            M = _clear_state(M, Reset, batch, t, T)
            offset = (batch * T + t) * H + head
            query = tl.load(Q + offset * D + idx, idx < D, other=0).to(tl.float32)
            read = tl.sum(M * query[None, :], axis=1)
            tl.store(Read + offset * D + idx, read, idx < D)
            key, alpha, _, _, _, _, write = _write_terms(M, K, V, Alpha, Beta, offset, idx, D)
            M = alpha * M + write[:, None] * key[None, :]
    tl.store(Final + state_offset, M, valid)


@_triton_jit
def _scan_backward(
    Q, K, V, Alpha, Beta, Reset, Boundaries, GradRead, GradFinal,
    GradQ, GradK, GradV, GradAlpha, GradBeta, GradInitial,
    T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    PAD: tl.constexpr, CHUNK: tl.constexpr,
):
    head_id = tl.program_id(0).to(tl.int64)
    batch, head = head_id // H, head_id % H
    idx = tl.arange(0, PAD)
    valid = (idx[:, None] < D) & (idx[None, :] < D)
    matrix = idx[:, None] * D + idx[None, :]
    state_offset = head_id * D * D + matrix
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK
    if GradFinal is None:
        G = tl.full((PAD, PAD), 0.0, tl.float32)
    else:
        G = tl.load(GradFinal + state_offset, valid, other=0).to(tl.float32)

    for reverse_block in range(blocks):
        block = blocks - 1 - reverse_block
        boundary = (head_id * blocks + block) * D * D + matrix
        start_M = tl.load(Boundaries + boundary, valid, other=0).to(tl.float32)
        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        for reverse_step in range(stop - start):
            t = stop - 1 - reverse_step
            M = start_M
            for previous in range(start, t):
                M = _clear_state(M, Reset, batch, previous, T)
                offset = (batch * T + previous) * H + head
                key, alpha, _, _, _, _, write = _write_terms(M, K, V, Alpha, Beta, offset, idx, D)
                M = alpha * M + write[:, None] * key[None, :]
            M = _clear_state(M, Reset, batch, t, T)

            offset = (batch * T + t) * H + head
            vector = offset * D + idx
            key, alpha, beta, read_key, error, damping, write = _write_terms(
                M, K, V, Alpha, Beta, offset, idx, D
            )
            # G = dL/dM_next, and write = beta * damping * error.
            grad_write = tl.sum(G * key[None, :], axis=1)
            dot = tl.sum(grad_write * error, axis=0)
            grad_error = (beta * damping) * (
                grad_write - ((0.25 / D) * damping * damping * dot) * error
            )
            grad_key = tl.sum(G * write[:, None], axis=0)
            grad_key -= alpha * tl.sum(M * grad_error[:, None], axis=0)
            grad_alpha = tl.sum(tl.sum(G * M, axis=1), axis=0)
            grad_alpha -= tl.sum(grad_error * read_key, axis=0)
            _store_grad(GradK + vector, grad_key, idx < D)
            _store_grad(GradV + vector, grad_error, idx < D)
            _store_grad(GradAlpha + offset, grad_alpha)
            _store_grad(GradBeta + offset, damping * dot)

            G = alpha * G - (alpha * grad_error)[:, None] * key[None, :]
            if GradRead is not None:
                grad_read = tl.load(GradRead + vector, idx < D, other=0).to(tl.float32)
                query = tl.load(Q + vector, idx < D, other=0).to(tl.float32)
                G += grad_read[:, None] * query[None, :]
                grad_query = tl.sum(M * grad_read[:, None], axis=0)
            else:
                grad_query = tl.full((PAD,), 0.0, tl.float32)
            _store_grad(GradQ + vector, grad_query, idx < D)
            G = _clear_state(G, Reset, batch, t, T)
    if GradInitial is not None:
        _store_grad(GradInitial + state_offset, G, valid)


def _validate(q, k, v, alpha, beta, init_M, reset):
    if q.ndim != 4 or not 1 <= q.shape[-1] <= 32 or q.shape[2] == 0:
        raise ValueError("q must have shape [B, T, H, d] with H >= 1 and 1 <= d <= 32")
    B, T, H, d = q.shape
    for name, tensor, shape in (
        ("q", q, (B, T, H, d)), ("k", k, (B, T, H, d)), ("v", v, (B, T, H, d)),
        ("alpha", alpha, (B, T, H)), ("beta", beta, (B, T, H)),
        ("init_M", init_M, (B, H, d, d)), ("reset", reset, (B, T)),
    ):
        if tensor is None and name in ("init_M", "reset"):
            continue
        if tensor.shape != shape or tensor.device != q.device:
            raise ValueError(f"{name} must have shape {shape} on {q.device}")
        dtypes = (torch.bool,) if name == "reset" else _DTYPES
        if tensor.dtype not in dtypes:
            raise TypeError(f"{name} must have one of these dtypes: {dtypes}")


def _reference_scan(q, k, v, alpha, beta, init_M, reset):
    B, T, H, d = q.shape
    M = q.new_zeros((B, H, d, d), dtype=torch.float32) if init_M is None else init_M.float()
    q, k, v, alpha, beta = (tensor.float() for tensor in (q, k, v, alpha, beta))
    if T == 0:
        return q, M
    reads = []
    for t in range(T):
        if reset is not None:
            M = M.masked_fill(reset[:, t, None, None, None], 0.0)
        query, key, value = q[:, t], k[:, t], v[:, t]
        decay, rate = alpha[:, t, :, None], beta[:, t, :, None]
        reads.append((M * query.unsqueeze(-2)).sum(-1))
        error = value - decay * (M * key.unsqueeze(-2)).sum(-1)
        damping = torch.rsqrt(1.0 + 0.25 * error.square().mean(-1, keepdim=True))
        write = rate * damping * error
        M = decay.unsqueeze(-1) * M + write.unsqueeze(-1) * key.unsqueeze(-2)
    return torch.stack(reads, dim=1), M


def reference_damped_delta_scan(q, k, v, alpha, beta, init_M=None, reset=None):
    """Differentiable PyTorch reference with FP32 readout and state."""
    _validate(q, k, v, alpha, beta, init_M, reset)
    return _reference_scan(q, k, v, alpha, beta, init_M, reset)


def _launch_forward(q, k, v, alpha, beta, init_M, reset, save_boundaries):
    B, T, H, d = q.shape
    read = q.new_empty(q.shape, dtype=torch.float32)
    final = q.new_empty((B, H, d, d), dtype=torch.float32)
    boundaries = (
        q.new_empty((B, H, triton.cdiv(T, _CHUNK), d, d), dtype=torch.float32)
        if save_boundaries else None
    )
    with torch.cuda.device_of(q):
        _scan_forward[(B * H,)](
            q, k, v, alpha, beta, init_M, reset, read, final, boundaries,
            T, H, d, triton.next_power_of_2(d), _CHUNK if save_boundaries else T,
            num_warps=_NUM_WARPS, enable_fp_fusion=False,
        )
    return read, final, boundaries


class _DampedDeltaScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, alpha, beta, init_M, reset):
        read, final, boundaries = _launch_forward(q, k, v, alpha, beta, init_M, reset, True)
        ctx.save_for_backward(q, k, v, alpha, beta, reset, boundaries)
        ctx.init_dtype = init_M.dtype if ctx.needs_input_grad[5] else None
        ctx.set_materialize_grads(False)
        return read, final

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_read, grad_final):
        q, k, v, alpha, beta, reset, boundaries = ctx.saved_tensors
        B, T, H, d = q.shape
        grad_q, grad_k, grad_v, grad_alpha, grad_beta = (
            torch.empty_like(tensor) for tensor in (q, k, v, alpha, beta)
        )
        grad_init = q.new_empty((B, H, d, d), dtype=ctx.init_dtype) if ctx.init_dtype else None
        with torch.cuda.device_of(q):
            _scan_backward[(B * H,)](
                q, k, v, alpha, beta, reset, boundaries,
                grad_read.contiguous() if grad_read is not None else None,
                grad_final.contiguous() if grad_final is not None else None,
                grad_q, grad_k, grad_v, grad_alpha, grad_beta, grad_init,
                T, H, d, triton.next_power_of_2(d), _CHUNK,
                num_warps=_NUM_WARPS, enable_fp_fusion=False,
            )
        return grad_q, grad_k, grad_v, grad_alpha, grad_beta, grad_init, None


def fused_damped_delta_scan(q, k, v, alpha, beta, init_M=None, reset=None, *, reference=False):
    """Scan [B, T, H, d] inputs with [B, T, H] gates and optional [B, T] reset.

    Return FP32 readout [B, T, H, d] and final state [B, H, d, d].
    Floating inputs may use FP32, FP16 or BF16. CUDA supports first-order
    autograd. CPU and reference=True use ordinary PyTorch autograd.
    """
    _validate(q, k, v, alpha, beta, init_M, reset)
    if reference or not q.is_cuda or q.shape[0] == 0 or q.shape[1] == 0:
        return _reference_scan(q, k, v, alpha, beta, init_M, reset)
    if triton is None:
        raise RuntimeError("Triton is required for the CUDA scan")
    inputs = tuple(t.contiguous() if t is not None else None for t in (q, k, v, alpha, beta, init_M, reset))
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in inputs[:6]):
        return _DampedDeltaScan.apply(*inputs)
    read, final, _ = _launch_forward(*inputs, save_boundaries=False)
    return read, final


@_triton_jit
def _load_vector(Ptr, offset, idx, D: tl.constexpr):
    return tl.load(Ptr + offset * D + idx, idx < D, other=0).to(tl.float32)


@_triton_jit
def _signed_gate(RLogit, R, N: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    logits = tl.load(RLogit + idx, idx < N, other=0).to(tl.float32)
    tl.store(R + idx, libdevice.tanh(logits), idx < N)


@_triton_jit
def _coupled_read(M, h, W, gamma_q, Q, U, Z, R, offset, idx, D: tl.constexpr):
    raw_q = _load_vector(Q, offset, idx, D) + gamma_q * h
    q_scale = tl.rsqrt(tl.sum(raw_q * raw_q, axis=0) + 1e-6)
    query = raw_q * q_scale
    raw_read = tl.sum(M * query[None, :], axis=1)
    read_scale = tl.rsqrt(1.0 + tl.sum(raw_read * raw_read, axis=0) / D)
    read = raw_read * read_scale
    z = _load_vector(Z, offset, idx, D)
    r = _load_vector(R, offset, idx, D)
    gated_h = r * h
    recurrent = tl.sum(W * gated_h[None, :], axis=1)
    candidate = libdevice.tanh(recurrent + _load_vector(U, offset, idx, D) + read)
    next_h = (1.0 - z) * h + z * candidate
    return next_h, read, query, q_scale, read_scale, z, r, gated_h, candidate


@_triton_jit
def _coupled_write(M, h, gamma_v, gamma_k, K, V, Alpha, Beta, offset, idx, D: tl.constexpr):
    raw_key = _load_vector(K, offset, idx, D) + gamma_k * h
    key_scale = tl.rsqrt(tl.sum(raw_key * raw_key, axis=0) + 1e-6)
    key = raw_key * key_scale
    value = _load_vector(V, offset, idx, D) + gamma_v * h
    alpha = tl.load(Alpha + offset).to(tl.float32)
    beta = tl.load(Beta + offset).to(tl.float32)
    read_key = tl.sum(M * key[None, :], axis=1)
    error = value - alpha * read_key
    damping = tl.rsqrt(1.0 + (0.25 / D) * tl.sum(error * error, axis=0))
    write = (beta * damping) * error
    return key, alpha, beta, read_key, error, damping, write, key_scale


@_triton_jit
def _coupled_forward(
    Q, K, V, Alpha, Beta, U, Z, R, W, GammaQ, GammaV, GammaK, InitialM, InitialH, Reset, InitialSlow,
    Y, FinalM, FinalH, BoundaryM, BoundaryH, FinalSlow,
    T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, PAD: tl.constexpr, CHUNK: tl.constexpr,
):
    head_id = tl.program_id(0).to(tl.int64)
    batch, head = head_id // H, head_id % H
    idx = tl.arange(0, PAD)
    valid = (idx[:, None] < D) & (idx[None, :] < D)
    matrix = idx[:, None] * D + idx[None, :]
    state_offset = head_id * D * D + matrix
    weight = tl.load(W + head * D * D + matrix, valid, other=0).to(tl.float32)
    gamma_q = tl.load(GammaQ + head).to(tl.float32)
    gamma_v = tl.load(GammaV + head).to(tl.float32)
    gamma_k = _load_vector(GammaK, head, idx, D)
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK
    if InitialM is None:
        M = tl.full((PAD, PAD), 0.0, tl.float32)
    else:
        M = tl.load(InitialM + state_offset, valid, other=0).to(tl.float32)
    if InitialH is None:
        h = tl.full((PAD,), 0.0, tl.float32)
    else:
        h = _load_vector(InitialH, head_id, idx, D)
    if InitialSlow is not None:
        slow = tl.load(InitialSlow + state_offset, valid, other=0).to(tl.float32)

    for block in range(blocks):
        if BoundaryM is not None:
            boundary = head_id * blocks + block
            tl.store(BoundaryM + boundary * D * D + matrix, M, valid)
            tl.store(BoundaryH + boundary * D + idx, h, idx < D)
        start = block * CHUNK
        for t in range(start, tl.minimum(start + CHUNK, T)):
            M = _clear_state(M, Reset, batch, t, T)
            h = _clear_state(h, Reset, batch, t, T)
            offset = (batch * T + t) * H + head
            read_memory = M
            if InitialSlow is not None:
                slow = _clear_state(slow, Reset, batch, t, T)
                read_memory = M + slow
            h, read, _, _, _, _, _, _, _ = _coupled_read(
                read_memory, h, weight, gamma_q, Q, U, Z, R, offset, idx, D
            )
            key, alpha, _, _, error, _, write, _ = _coupled_write(
                M, h, gamma_v, gamma_k, K, V, Alpha, Beta, offset, idx, D
            )
            M = alpha * M + write[:, None] * key[None, :]
            if InitialSlow is not None:
                error = error - tl.sum(slow * key[None, :], axis=1)
                energy = tl.sum(error * error, axis=0) / D
                slow_write = (0.01 * tl.div_rn(energy, 1.0 + energy) * tl.rsqrt(1.0 + energy)) * error
                slow = 0.999 * slow + slow_write[:, None] * key[None, :]
            tl.store(Y + offset * D + idx, h + read, idx < D)
    tl.store(FinalM + state_offset, M, valid)
    tl.store(FinalH + head_id * D + idx, h, idx < D)
    if InitialSlow is not None:
        tl.store(FinalSlow + state_offset, slow, valid)


@_triton_jit
def _coupled_replay(M, h, weight, gamma_q, gamma_v, gamma_k, Q, K, V, Alpha, Beta, U, Z, R,
                    Reset, batch, head, start, stop, idx, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr):
    for t in range(start, stop):
        M = _clear_state(M, Reset, batch, t, T)
        h = _clear_state(h, Reset, batch, t, T)
        offset = (batch * T + t) * H + head
        h, _, _, _, _, _, _, _, _ = _coupled_read(M, h, weight, gamma_q, Q, U, Z, R, offset, idx, D)
        key, alpha, _, _, _, _, write, _ = _coupled_write(M, h, gamma_v, gamma_k, K, V, Alpha, Beta, offset, idx, D)
        M = alpha * M + write[:, None] * key[None, :]
    return M, h


@_triton_jit
def _coupled_backward(
    Q, K, V, Alpha, Beta, U, Z, R, W, GammaQ, GammaV, GammaK, Reset, BoundaryM, BoundaryH, GradY, GradM, GradH,
    GradQ, GradK, GradV, GradAlpha, GradBeta, GradU, GradZ, GradR, BatchGradW, BatchGradGammaQ, BatchGradGammaV, BatchGradGammaK,
    GradInitialM, GradInitialH, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, PAD: tl.constexpr, CHUNK: tl.constexpr,
):
    head_id = tl.program_id(0).to(tl.int64)
    batch, head = head_id // H, head_id % H
    idx = tl.arange(0, PAD)
    valid = (idx[:, None] < D) & (idx[None, :] < D)
    matrix = idx[:, None] * D + idx[None, :]
    state_offset = head_id * D * D + matrix
    weight = tl.load(W + head * D * D + matrix, valid, other=0).to(tl.float32)
    gamma_q = tl.load(GammaQ + head).to(tl.float32)
    gamma_v = tl.load(GammaV + head).to(tl.float32)
    gamma_k = _load_vector(GammaK, head, idx, D)
    blocks: tl.constexpr = (T + CHUNK - 1) // CHUNK
    if GradM is None:
        grad_M = tl.full((PAD, PAD), 0.0, tl.float32)
    else:
        grad_M = tl.load(GradM + state_offset, valid, other=0).to(tl.float32)
    if GradH is None:
        grad_h = tl.full((PAD,), 0.0, tl.float32)
    else:
        grad_h = _load_vector(GradH, head_id, idx, D)
    grad_W = tl.full((PAD, PAD), 0.0, tl.float32)
    grad_gamma_q = tl.full((), 0.0, tl.float32)
    grad_gamma_v = tl.full((), 0.0, tl.float32)
    grad_gamma_k = tl.full((PAD,), 0.0, tl.float32)

    for reverse_block in range(blocks):
        block = blocks - 1 - reverse_block
        boundary = head_id * blocks + block
        start_M = tl.load(BoundaryM + boundary * D * D + matrix, valid, other=0)
        start_h = _load_vector(BoundaryH, boundary, idx, D)
        start = block * CHUNK
        stop = tl.minimum(start + CHUNK, T)
        # Keep even-tick snapshots on chip, so the adjoint replays at most one
        # tick from a snapshot and still reads only one global checkpoint.
        split_2 = tl.minimum(start + 2, stop - 1)
        split_4 = tl.minimum(start + 4, stop - 1)
        split_6 = tl.minimum(start + 6, stop - 1)
        M_2, h_2 = _coupled_replay(start_M, start_h, weight, gamma_q, gamma_v, gamma_k, Q, K, V, Alpha, Beta, U, Z, R,
                                   Reset, batch, head, start, split_2, idx, T, H, D)
        M_4, h_4 = _coupled_replay(M_2, h_2, weight, gamma_q, gamma_v, gamma_k, Q, K, V, Alpha, Beta, U, Z, R,
                                   Reset, batch, head, split_2, split_4, idx, T, H, D)
        M_6, h_6 = _coupled_replay(M_4, h_4, weight, gamma_q, gamma_v, gamma_k, Q, K, V, Alpha, Beta, U, Z, R,
                                   Reset, batch, head, split_4, split_6, idx, T, H, D)
        for reverse_step in range(stop - start):
            t = stop - 1 - reverse_step
            replay_start = tl.where(t < split_2, start, tl.where(t < split_4, split_2,
                                    tl.where(t < split_6, split_4, split_6)))
            M = tl.where(t < split_2, start_M, tl.where(t < split_4, M_2, tl.where(t < split_6, M_4, M_6)))
            h = tl.where(t < split_2, start_h, tl.where(t < split_4, h_2, tl.where(t < split_6, h_4, h_6)))
            M, h = _coupled_replay(M, h, weight, gamma_q, gamma_v, gamma_k, Q, K, V, Alpha, Beta, U, Z, R,
                                  Reset, batch, head, replay_start, t, idx, T, H, D)
            M = _clear_state(M, Reset, batch, t, T)
            h = _clear_state(h, Reset, batch, t, T)
            offset = (batch * T + t) * H + head
            vector = offset * D + idx
            next_h, read, query, q_scale, read_scale, z, r, gated_h, candidate = _coupled_read(
                M, h, weight, gamma_q, Q, U, Z, R, offset, idx, D
            )
            key, alpha, beta, read_key, error, damping, write, key_scale = _coupled_write(
                M, next_h, gamma_v, gamma_k, K, V, Alpha, Beta, offset, idx, D
            )

            # Reverse the damped outer-product write and its value modulation.
            grad_write = tl.sum(grad_M * key[None, :], axis=1)
            dot = tl.sum(grad_write * error, axis=0)
            grad_error = (beta * damping) * (grad_write - ((0.25 / D) * damping * damping * dot) * error)
            grad_key = tl.sum(grad_M * write[:, None], axis=0)
            grad_key -= alpha * tl.sum(M * grad_error[:, None], axis=0)
            grad_alpha = tl.sum(tl.sum(grad_M * M, axis=1), axis=0) - tl.sum(grad_error * read_key, axis=0)
            grad_raw_key = key_scale * (grad_key - key * tl.sum(grad_key * key, axis=0))
            _store_grad(GradK + vector, grad_raw_key, idx < D)
            _store_grad(GradV + vector, grad_error, idx < D)
            _store_grad(GradAlpha + offset, grad_alpha)
            _store_grad(GradBeta + offset, damping * dot)
            grad_gamma_k += grad_raw_key * next_h
            grad_M = alpha * grad_M - (alpha * grad_error)[:, None] * key[None, :]
            grad_gamma_v += tl.sum(grad_error * next_h, axis=0)

            # Reverse the gated recurrent update. The read also feeds the output directly.
            if GradY is None:
                dy = tl.full((PAD,), 0.0, tl.float32)
            else:
                dy = _load_vector(GradY, offset, idx, D)
            grad_next_h = grad_h + dy + gamma_v * grad_error + gamma_k * grad_raw_key
            grad_pre = (z * grad_next_h) * (1.0 - candidate * candidate)
            grad_gated_h = tl.sum(weight * grad_pre[:, None], axis=0)
            _store_grad(GradU + vector, grad_pre, idx < D)
            _store_grad(GradZ + vector, grad_next_h * (candidate - h), idx < D)
            _store_grad(GradR + vector, (1.0 - r * r) * (grad_gated_h * h), idx < D)
            grad_W += grad_pre[:, None] * gated_h[None, :]
            grad_h = (1.0 - z) * grad_next_h + r * grad_gated_h

            grad_read = dy + grad_pre
            grad_raw_read = read_scale * (grad_read - read * (tl.sum(grad_read * read, axis=0) / D))
            grad_query = tl.sum(M * grad_raw_read[:, None], axis=0)
            grad_raw_q = q_scale * (grad_query - query * tl.sum(grad_query * query, axis=0))
            _store_grad(GradQ + vector, grad_raw_q, idx < D)
            grad_gamma_q += tl.sum(grad_raw_q * h, axis=0)
            grad_h += gamma_q * grad_raw_q
            grad_M += grad_raw_read[:, None] * query[None, :]
            grad_h = _clear_state(grad_h, Reset, batch, t, T)
            grad_M = _clear_state(grad_M, Reset, batch, t, T)

    tl.store(BatchGradW + state_offset, grad_W, valid)
    tl.store(BatchGradGammaQ + head_id, grad_gamma_q)
    tl.store(BatchGradGammaV + head_id, grad_gamma_v)
    tl.store(BatchGradGammaK + head_id * D + idx, grad_gamma_k, idx < D)
    if GradInitialM is not None:
        _store_grad(GradInitialM + state_offset, grad_M, valid)
    if GradInitialH is not None:
        _store_grad(GradInitialH + head_id * D + idx, grad_h, idx < D)


def _validate_coupled(q, k, v, alpha, beta, u, z, r_logit, W_h, gamma_q, gamma_v, gamma_k, init_M, init_h, reset):
    _validate(q, k, v, alpha, beta, init_M, reset)
    B, _, H, d = q.shape
    for name, tensor, shape in (
        ("u", u, q.shape), ("z", z, q.shape), ("r_logit", r_logit, q.shape), ("W_h", W_h, (H, d, d)),
        ("gamma_q", gamma_q, (H,)), ("gamma_v", gamma_v, (H,)),
        ("gamma_k", gamma_k, (H, d)), ("init_h", init_h, (B, H, d)),
    ):
        if name == "init_h" and tensor is None:
            continue
        if tensor.shape != shape or tensor.device != q.device:
            raise ValueError(f"{name} must have shape {tuple(shape)} on {q.device}")
        if tensor.dtype not in _DTYPES:
            raise TypeError(f"{name} must have one of these dtypes: {_DTYPES}")


def _reference_coupled(q, k, v, alpha, beta, u, z, r_logit, W_h, gamma_q, gamma_v, gamma_k, init_M, init_h, reset, slow=None):
    B, T, H, d = q.shape
    M = q.new_zeros((B, H, d, d), dtype=torch.float32) if init_M is None else init_M.float()
    h = q.new_zeros((B, H, d), dtype=torch.float32) if init_h is None else init_h.float()
    q, k, v, alpha, beta, u, z, r_logit, W_h, gamma_q, gamma_v, gamma_k = (
        tensor.float() for tensor in (q, k, v, alpha, beta, u, z, r_logit, W_h, gamma_q, gamma_v, gamma_k)
    )
    if slow is not None:
        slow = slow.float()
    outputs = []
    for t in range(T):
        if reset is not None:
            cut = reset[:, t, None, None]
            M = M.masked_fill(cut.unsqueeze(-1), 0.0)
            h = h.masked_fill(cut, 0.0)
            if slow is not None:
                slow = slow.masked_fill(cut.unsqueeze(-1), 0.0)
        query = q[:, t] + gamma_q[:, None] * h
        query = query * torch.rsqrt(query.square().sum(-1, keepdim=True) + 1e-6)
        read_memory = M if slow is None else M + slow
        read = (read_memory * query.unsqueeze(-2)).sum(-1)
        read = read * torch.rsqrt(1.0 + read.square().mean(-1, keepdim=True))
        gated_h = r_logit[:, t].tanh() * h
        candidate = (W_h * gated_h.unsqueeze(-2)).sum(-1) + u[:, t] + read
        h = (1.0 - z[:, t]) * h + z[:, t] * candidate.tanh()
        outputs.append(h + read)

        decay, rate = alpha[:, t, :, None], beta[:, t, :, None]
        raw_key = k[:, t] + gamma_k * h
        key = (raw_key * torch.rsqrt(raw_key.square().sum(-1, keepdim=True) + 1e-6)).unsqueeze(-2)
        error = v[:, t] + gamma_v[:, None] * h - decay * (M * key).sum(-1)
        damping = torch.rsqrt(1.0 + 0.25 * error.square().mean(-1, keepdim=True))
        M = decay.unsqueeze(-1) * M + ((rate * damping) * error).unsqueeze(-1) * key
        if slow is not None:
            error = error - (slow * key).sum(-1)
            energy = error.square().mean(-1, keepdim=True)
            slow_write = (0.01 * (energy / (1.0 + energy)) * torch.rsqrt(1.0 + energy)) * error
            slow = 0.999 * slow + slow_write.unsqueeze(-1) * key
    return torch.stack(outputs, dim=1) if outputs else q, M, h, slow


def _launch_coupled(inputs, save_boundaries=False, slow=None):
    q = inputs[0]
    B, T, H, d = q.shape
    y = q.new_empty(q.shape, dtype=torch.float32)
    M = q.new_empty((B, H, d, d), dtype=torch.float32)
    h = q.new_empty((B, H, d), dtype=torch.float32)
    final_slow = torch.empty_like(M) if slow is not None else None
    boundary_M = boundary_h = None
    chunk = _CHUNK if save_boundaries else T
    if save_boundaries:
        blocks = triton.cdiv(T, chunk)
        boundary_M = q.new_empty((B, H, blocks, d, d), dtype=torch.float32)
        boundary_h = q.new_empty((B, H, blocks, d), dtype=torch.float32)
    # The gate depends on the input only. Compute it once in parallel and
    # reuse it during the scan and checkpoint replay.
    r_logit = inputs[7]
    signed_gate = torch.empty_like(r_logit, dtype=torch.float32)
    with torch.cuda.device_of(q):
        _signed_gate[(triton.cdiv(r_logit.numel(), 512),)](r_logit, signed_gate, r_logit.numel(), 512)
        _coupled_forward[(B * H,)](
            *inputs[:7], signed_gate, *inputs[8:], slow, y, M, h, boundary_M, boundary_h, final_slow,
            T, H, d, triton.next_power_of_2(d), chunk,
            num_warps=1 if d <= 16 else 4, enable_fp_fusion=False,
        )
    return (y, M, h, final_slow), boundary_M, boundary_h, signed_gate


def _contiguous(inputs):
    return tuple(t.contiguous() if t is not None else None for t in inputs)


class _CoupledFieldScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        outputs, boundary_M, boundary_h, signed_gate = _launch_coupled(inputs, save_boundaries=True)
        ctx.save_for_backward(*inputs[:7], signed_gate, *inputs[8:12], inputs[-1], boundary_M, boundary_h)
        ctx.r_logit_dtype = inputs[7].dtype
        ctx.init_dtypes = tuple(inputs[i].dtype if ctx.needs_input_grad[i] else None for i in (12, 13))
        ctx.set_materialize_grads(False)
        return outputs[:3]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y, grad_M, grad_h):
        *inputs, reset, boundary_M, boundary_h = ctx.saved_tensors
        q = inputs[0]
        B, T, H, d = q.shape
        time_grads = (*map(torch.empty_like, inputs[:7]), torch.empty_like(inputs[7], dtype=ctx.r_logit_dtype))
        batch_grads = tuple(q.new_empty((B, *t.shape), dtype=torch.float32) for t in inputs[8:])
        grad_initial = tuple(
            q.new_empty(shape, dtype=dtype) if dtype is not None else None
            for shape, dtype in zip(((B, H, d, d), (B, H, d)), ctx.init_dtypes, strict=True)
        )
        # Keep narrow matrix reductions within a warp. Wider matrices and the
        # hidden-only adjoint need more threads to hold the replay snapshots.
        if d <= 16:
            terminal_hidden_only = grad_y is None and grad_M is None
            warps = 8 if d > 8 and terminal_hidden_only else 1
        else:
            warps = 8 if d > 24 else 4
        with torch.cuda.device_of(q):
            _coupled_backward[(B * H,)](
                *inputs, reset, boundary_M, boundary_h, *_contiguous((grad_y, grad_M, grad_h)),
                *time_grads, *batch_grads, *grad_initial, T, H, d, triton.next_power_of_2(d), _CHUNK,
                num_warps=warps, enable_fp_fusion=False,
            )
        parameter_grads = tuple(g.sum(dim=0).to(t.dtype) for g, t in zip(batch_grads, inputs[8:], strict=True))
        return *time_grads, *parameter_grads, *grad_initial, None


def fused_coupled_field_scan(q, k, v, alpha, beta, u, z, r_logit, W_h, gamma_q, gamma_v, gamma_k,
                             init_M=None, init_h=None, reset=None, *, reference=False):
    """Scan [B, T, H, d] vectors with FP32 fast weights and recurrent hidden states.

    The CUDA path supports first-order autograd with eight-tick checkpoints.
    CPU and reference=True use the differentiable PyTorch equations.
    """
    inputs = (q, k, v, alpha, beta, u, z, r_logit, W_h, gamma_q, gamma_v, gamma_k, init_M, init_h, reset)
    _validate_coupled(*inputs)
    if reference or not q.is_cuda or q.shape[0] == 0 or q.shape[1] == 0:
        return _reference_coupled(*inputs)[:3]
    if triton is None:
        raise RuntimeError("Triton is required for the CUDA scan")
    inputs = _contiguous(inputs)
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in inputs[:-1]):
        return _CoupledFieldScan.apply(*inputs)
    return _launch_coupled(inputs)[0][:3]


@torch.no_grad()
def online_coupled_field_scan(q, k, v, alpha, beta, u, z, r_logit, W_h, gamma_q, gamma_v, gamma_k,
                              init_M, init_h, reset, slow, *, adapt=True, reference=False):
    """Optionally add a bounded, slowly decaying residual memory to the shared recurrence."""
    if not adapt:
        result = fused_coupled_field_scan(q, k, v, alpha, beta, u, z, r_logit, W_h, gamma_q, gamma_v,
                                          gamma_k, init_M, init_h, reset, reference=reference)
        if reset is not None:
            slow = slow.masked_fill(reset.any(dim=1)[:, None, None, None], 0)
        return *result, slow
    inputs = (q, k, v, alpha, beta, u, z, r_logit, W_h, gamma_q, gamma_v, gamma_k, init_M, init_h, reset)
    _validate_coupled(*inputs)
    if slow.shape != (q.shape[0], q.shape[2], q.shape[3], q.shape[3]) or slow.device != q.device:
        raise ValueError("slow must match the shape and device of the fast memory")
    if slow.dtype not in _DTYPES:
        raise TypeError(f"slow must have one of these dtypes: {_DTYPES}")
    if reference or not q.is_cuda or q.shape[0] == 0 or q.shape[1] == 0:
        return _reference_coupled(*inputs, slow=slow)
    if triton is None:
        raise RuntimeError("Triton is required for the CUDA scan")
    return _launch_coupled(_contiguous(inputs), slow=slow.contiguous())[0]


_SPIN_BLOCK = 8
_SPIN_EPS = 1e-6


def _hamilton(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


_quat_product = _triton_jit(_hamilton)


@_triton_jit
def _quat_conjugate(q):
    return q[0], -q[1], -q[2], -q[3]


@_triton_jit
def _spin_load(ptr, offset, mask):
    return (tl.load(ptr + offset, mask, other=0).to(tl.float32),
            tl.load(ptr + offset + 1, mask, other=0).to(tl.float32),
            tl.load(ptr + offset + 2, mask, other=0).to(tl.float32),
            tl.load(ptr + offset + 3, mask, other=0).to(tl.float32))


@_triton_jit
def _spin_store(ptr, offset, q, mask):
    for i in tl.static_range(4):
        tl.store(ptr + offset + i, q[i], mask)


@_triton_jit
def _spin_reset(q, cut):
    return (tl.where(cut, 1., q[0]), tl.where(cut, 0., q[1]),
            tl.where(cut, 0., q[2]), tl.where(cut, 0., q[3]))


@_triton_jit
def _spin_increment(raw, bias, live, eps: tl.constexpr):
    w, x, y, z = raw[0] + bias[0], raw[1] + bias[1], raw[2] + bias[2], raw[3] + bias[3]
    norm_sq = w * w + x * x + y * y + z * z
    active = live & (norm_sq > eps * eps)
    norm = tl.sqrt_rn(tl.where(active, norm_sq, 1.))
    inv = tl.div_rn(1., norm)
    return _spin_reset((w * inv, x * inv, y * inv, z * inv), ~active), tl.where(active, inv, 0.)


@_triton_jit
def _spin_step(Delta, Reset, spin, bias, batch, head, t, T, H: tl.constexpr, live, eps: tl.constexpr):
    time = batch * T + t
    cut = tl.load(Reset + time, live, other=0) if Reset is not None else live & False
    offset = (time * H + head) * 4
    increment, inv = _spin_increment(_spin_load(Delta, offset, live), bias, live, eps)
    return _spin_reset(spin, cut), increment, inv, cut, offset


@_triton_jit
def _spin_forward(Delta, Bias, Initial, Reset, Sequence, Final, Boundary, T, N,
                  H: tl.constexpr, BLOCK: tl.constexpr, CHUNK: tl.constexpr, EPS: tl.constexpr):
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    batch, head = pair // H, pair % H
    live = pair < N
    bias = _spin_load(Bias, head * 4, live)
    spin = _spin_load(Initial, pair * 4, live)
    if Boundary is not None:
        blocks = tl.cdiv(T, CHUNK)
        for block in range(blocks):
            _spin_store(Boundary, (pair * blocks + block) * 4, spin, live)
            for t in range(block * CHUNK, tl.minimum((block + 1) * CHUNK, T)):
                prior, increment, _, _, offset = _spin_step(Delta, Reset, spin, bias, batch, head, t, T, H, live, EPS)
                spin = _quat_product(increment, prior)
                _spin_store(Sequence, offset, spin, live)
    else:
        for t in range(T):
            prior, increment, _, _, offset = _spin_step(Delta, Reset, spin, bias, batch, head, t, T, H, live, EPS)
            spin = _quat_product(increment, prior)
            _spin_store(Sequence, offset, spin, live)
    _spin_store(Final, pair * 4, spin, live)


@_triton_jit
def _spin_backward(Delta, Bias, Reset, Boundary, GradSequence, GradFinal, GradDelta, BatchGradBias, GradInitial,
                   T, N, H: tl.constexpr, BLOCK: tl.constexpr, CHUNK: tl.constexpr, EPS: tl.constexpr):
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    batch, head = pair // H, pair % H
    live = pair < N
    bias = _spin_load(Bias, head * 4, live)
    zero = tl.full((BLOCK,), 0., tl.float32)
    grad_spin = _spin_load(GradFinal, pair * 4, live) if GradFinal is not None else (zero, zero, zero, zero)
    grad_bias = (zero, zero, zero, zero)
    blocks = tl.cdiv(T, CHUNK)
    for reverse in range(blocks):
        block = blocks - 1 - reverse
        spin = _spin_load(Boundary, (pair * blocks + block) * 4, live)
        snapshots = ()
        for i in tl.static_range(CHUNK):
            t = block * CHUNK + i
            prior, increment, inv, cut, _ = _spin_step(Delta, Reset, spin, bias, batch, head, t, T, H,
                                                        live & (t < T), EPS)
            snapshots += ((prior, increment, inv, cut),)
            spin = _quat_product(increment, prior)
        for i in tl.static_range(CHUNK - 1, -1, -1):
            t = block * CHUNK + i
            tick_live = live & (t < T)
            prior, increment, inv, cut = snapshots[i]
            offset = ((batch * T + t) * H + head) * 4
            if GradSequence is not None:
                g = _spin_load(GradSequence, offset, tick_live)
                grad_spin = (grad_spin[0] + g[0], grad_spin[1] + g[1],
                             grad_spin[2] + g[2], grad_spin[3] + g[3])
            # Hamilton multiplication is bilinear. Multiply the adjoint by
            # the conjugate of the other operand on the corresponding side.
            g = _quat_product(grad_spin, _quat_conjugate(prior))
            dot = g[0] * increment[0] + g[1] * increment[1] + g[2] * increment[2] + g[3] * increment[3]
            grad_raw = ((g[0] - dot * increment[0]) * inv, (g[1] - dot * increment[1]) * inv,
                        (g[2] - dot * increment[2]) * inv, (g[3] - dot * increment[3]) * inv)
            if GradDelta is not None:
                _spin_store(GradDelta, offset, grad_raw, tick_live)
            grad_bias = (grad_bias[0] + grad_raw[0], grad_bias[1] + grad_raw[1],
                         grad_bias[2] + grad_raw[2], grad_bias[3] + grad_raw[3])
            grad_spin = _quat_product(_quat_conjugate(increment), grad_spin)
            grad_spin = (tl.where(cut, 0., grad_spin[0]), tl.where(cut, 0., grad_spin[1]),
                         tl.where(cut, 0., grad_spin[2]), tl.where(cut, 0., grad_spin[3]))
    if BatchGradBias is not None:
        _spin_store(BatchGradBias, pair * 4, grad_bias, live)
    if GradInitial is not None:
        _spin_store(GradInitial, pair * 4, grad_spin, live)


def _reference_spin(dq_raw, spin_bias, initial_spin, reset):
    spin = initial_spin.float()
    if dq_raw.shape[1] == 0:
        return dq_raw.float(), spin

    identity = spin.new_tensor([1., 0., 0., 0.])
    raw = dq_raw.float() + spin_bias.float()
    w, x, y, z = raw.unbind(-1)
    norm_sq = w.square() + x.square() + y.square() + z.square()
    active = norm_sq > _SPIN_EPS ** 2
    safe_norm = torch.where(active, norm_sq, 1.).sqrt()
    increments = torch.where(active.unsqueeze(-1), raw * safe_norm.reciprocal().unsqueeze(-1), identity)
    seq = []
    for t, increment in enumerate(increments.unbind(1)):
        if reset is not None:
            spin = torch.where(reset[:, t, None, None], identity, spin)
        spin = torch.stack(_hamilton(increment.unbind(-1), spin.unbind(-1)), dim=-1)
        seq.append(spin)
    return torch.stack(seq, dim=1), spin


def _launch_spin(dq_raw, spin_bias, initial_spin, reset, checkpoint=False):
    batch, steps, heads, _ = dq_raw.shape
    seq = torch.empty_like(dq_raw, dtype=torch.float32)
    final = torch.empty_like(initial_spin, dtype=torch.float32)
    boundary = (dq_raw.new_empty((batch, heads, triton.cdiv(steps, _CHUNK), 4), dtype=torch.float32)
                if checkpoint else None)
    pairs = batch * heads
    with torch.cuda.device_of(dq_raw):
        _spin_forward[(triton.cdiv(pairs, _SPIN_BLOCK),)](
            dq_raw, spin_bias, initial_spin, reset, seq, final, boundary, steps, pairs, heads,
            _SPIN_BLOCK, _CHUNK, _SPIN_EPS, num_warps=1, enable_fp_fusion=False,
        )
    return seq, final, boundary


class _SpinorScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dq_raw, spin_bias, initial_spin, reset):
        seq, final, boundary = _launch_spin(dq_raw, spin_bias, initial_spin, reset, checkpoint=True)
        ctx.save_for_backward(dq_raw, spin_bias, reset, boundary)
        ctx.initial_dtype = initial_spin.dtype
        ctx.set_materialize_grads(False)
        return seq, final

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_seq, grad_final):
        dq_raw, spin_bias, reset, boundary = ctx.saved_tensors
        batch, steps, heads, _ = dq_raw.shape
        pairs = batch * heads
        need_delta, need_bias, need_initial, _ = ctx.needs_input_grad
        grad_delta = torch.empty_like(dq_raw) if need_delta else None
        batch_grad_bias = dq_raw.new_empty((batch, heads, 4), dtype=torch.float32) if need_bias else None
        grad_initial = dq_raw.new_empty((batch, heads, 4), dtype=ctx.initial_dtype) if need_initial else None
        with torch.cuda.device_of(dq_raw):
            _spin_backward[(triton.cdiv(pairs, _SPIN_BLOCK),)](
                dq_raw, spin_bias, reset, boundary, *_contiguous((grad_seq, grad_final)),
                grad_delta, batch_grad_bias, grad_initial, steps, pairs, heads,
                _SPIN_BLOCK, _CHUNK, _SPIN_EPS, num_warps=1, enable_fp_fusion=False,
            )
        grad_bias = batch_grad_bias.sum(dim=0).to(spin_bias.dtype) if need_bias else None
        return grad_delta, grad_bias, grad_initial, None


def fused_spinor_scan(dq_raw, spin_bias, initial_spin, reset=None, *, reference=False):
    """Multiply normalized increments into FP32 spin states in time order.

    Reset starts the current tick at the identity. Near-zero increments also
    act as the identity, keeping the state on the unit sphere.
    """
    if dq_raw.ndim != 4 or dq_raw.shape[-1] != 4 or dq_raw.shape[2] == 0:
        raise ValueError("dq_raw must have shape [batch, steps, heads, 4] with at least one head")
    batch, steps, heads, _ = dq_raw.shape
    if spin_bias.shape != (heads, 4) or initial_spin.shape != (batch, heads, 4):
        raise ValueError("spin_bias and initial_spin must have shapes [heads, 4] and [batch, heads, 4]")
    for tensor in (dq_raw, spin_bias, initial_spin):
        if tensor.device != dq_raw.device or tensor.dtype not in _DTYPES:
            raise TypeError("spin inputs must share a device and use FP32, BF16 or FP16")
    if reset is not None and (reset.shape != (batch, steps) or reset.dtype != torch.bool
                              or reset.device != dq_raw.device):
        raise ValueError("reset must be a boolean [batch, steps] tensor on the same device")
    inputs = (dq_raw, spin_bias, initial_spin, reset)
    if reference or not dq_raw.is_cuda or batch == 0 or steps == 0:
        return _reference_spin(*inputs)
    if triton is None:
        raise RuntimeError("Triton is required for the CUDA spinor scan")
    inputs = _contiguous(inputs)
    if torch.is_grad_enabled() and any(t.requires_grad for t in inputs[:3]):
        return _SpinorScan.apply(*inputs)
    return _launch_spin(*inputs)[:2]


def _cell_equations(q, k, v, alpha, beta, init_M=None, reset=None):
    # Independent FP64 matrix multiplies mirror v5's matrix_read(reference=True).
    B, T, H, d = q.shape
    M = q.new_zeros((B, H, d, d), dtype=torch.float64) if init_M is None else init_M.double()
    reads = []
    for t in range(T):
        if reset is not None:
            M = torch.where(reset[:, t].reshape(B, 1, 1, 1), 0.0, M)
        column_q, column_k = q[:, t, ..., None].double(), k[:, t, ..., None].double()
        reads.append((M @ column_q).squeeze(-1))
        a = alpha[:, t, :, None, None].double()
        b = beta[:, t, :, None, None].double()
        residual = v[:, t, ..., None].double() - a * (M @ column_k)
        scale = (1.0 + residual.square().sum(-2, keepdim=True) / (4 * d)).sqrt()
        M = a * M + (b * residual / scale) @ column_k.transpose(-1, -2)
    return torch.stack(reads, dim=1), M


def _sample_inputs(device, d, *, steps=19, initial=True, cuts=True, batch=3, heads=2):
    generator = torch.Generator(device=device).manual_seed(2026 + d)

    def randn(shape):
        return torch.randn(shape, generator=generator, device=device, dtype=torch.float32)

    shape = (batch, steps, heads, d)
    q = randn(shape) * (0.5 / d**0.5)
    k = randn(shape) * (0.8 / d**0.5)
    v = randn(shape) * 1.5
    alpha = 0.1 + 0.89 * randn(shape[:-1]).sigmoid()
    beta = randn(shape[:-1]).sigmoid()
    alpha[0, steps // 2] = 0.0
    init = 0.3 * randn((batch, heads, d, d)) if initial else None
    reset = None
    if cuts:
        reset = torch.zeros((batch, steps), dtype=torch.bool, device=device)
        reset[0, ::_CHUNK] = True
        reset[1, 5::_CHUNK] = True
        reset[1, 6::_CHUNK] = True
    inputs = tuple(x.requires_grad_() if x is not None else None for x in (q, k, v, alpha, beta, init))
    return inputs, reset


def _outputs_and_grads(scan, inputs, reset, output_indices=(0, 1), grad_scale=1.0):
    outputs = scan(*inputs, reset=reset)
    selected = tuple(outputs[i] for i in output_indices)
    weights = tuple(
        torch.linspace(-0.5 * grad_scale, 0.7 * grad_scale, y.numel(), device=y.device, dtype=y.dtype).reshape(y.shape)
        for y in selected
    )
    grads = torch.autograd.grad(
        selected, tuple(x for x in inputs if x is not None), weights, materialize_grads=True
    )
    return outputs, grads


def _max_abs_error(actual, expected):
    return torch.stack([(a - b).abs().amax() for a, b in zip(actual, expected, strict=True)]).amax().item()


def _run_cpu_checks():
    for d in (1, 8, 12, 16, 20, 24, 31, 32):
        inputs, reset = _sample_inputs("cpu", d)
        expected, expected_grads = _outputs_and_grads(_cell_equations, inputs, reset)
        actual, grads = _outputs_and_grads(reference_damped_delta_scan, inputs, reset)
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want.float(), rtol=1e-5, atol=1e-6)
        for got, want in zip(grads, expected_grads, strict=True):
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
            assert torch.isfinite(got).all() and torch.count_nonzero(got) > 0
        assert torch.equal(actual[0][reset], torch.zeros_like(actual[0][reset]))
        assert torch.equal(grads[0][reset], torch.zeros_like(grads[0][reset]))
        assert torch.equal(grads[-1][0], torch.zeros_like(grads[-1][0]))
        assert torch.count_nonzero(grads[-1][1:]) > 0
        for force_reference in (False, True):
            dispatched = fused_damped_delta_scan(*inputs, reset=reset, reference=force_reference)
            torch.testing.assert_close(dispatched, actual, rtol=0, atol=0)

    # A reset cuts history even within a chunk. The current token still writes.
    for batch, cut in ((0, 16), (1, 14)):
        suffix = tuple(x[batch:batch + 1, cut:] for x in inputs[:5])
        read, final = reference_damped_delta_scan(*suffix)
        torch.testing.assert_close(read[0], actual[0][batch, cut:], rtol=0, atol=0)
        torch.testing.assert_close(final[0], actual[1][batch], rtol=0, atol=0)
    empty = tuple(x[:, :0] for x in inputs[:5])
    read, final = fused_damped_delta_scan(*empty, inputs[-1])
    assert read.shape == empty[0].shape
    torch.testing.assert_close(final, inputs[-1], rtol=0, atol=0)
    print("CPU: 8 head widths matched cell equations and all six gradients; exact mixed resets passed.")


def _compile_offline():
    if triton is None:
        raise RuntimeError("Triton is required for offline kernel compilation")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", 120, 32)
    variants = (
        (1, "fp32", ("Reset",), ("GradRead",)),
        (12, "fp32", (), ()),
        (20, "bf16", ("Initial",), ("GradFinal", "GradInitial")),
        (32, "fp16", (), ()),
    )
    count = 0
    for d, dtype, no_forward, no_backward in variants:
        common = dict(T=19, H=2, D=d, PAD=triton.next_power_of_2(d), CHUNK=_CHUNK)
        fp_inputs = ("Q", "K", "V", "Alpha", "Beta", "Initial")
        fp_grads = ("GradQ", "GradK", "GradV", "GradAlpha", "GradBeta", "GradInitial")
        special = {name: "*" + dtype for name in (*fp_inputs, *fp_grads)}
        special["Reset"] = "*i1"
        kernels = (
            (_scan_forward, no_forward),
            (_scan_backward, no_backward + tuple(name for name in no_forward if name == "Reset")),
        )
        if d == 12:
            kernels += ((_scan_forward, ("Initial", "Boundaries")),)
        for kernel, omitted in kernels:
            constants = dict(common, **dict.fromkeys(omitted))
            if "Boundaries" in omitted:
                constants["CHUNK"] = constants["T"]
            signature = {
                name: "constexpr" if name in constants else special.get(name, "*fp32")
                for name in kernel.arg_names
            }
            compiled = triton.compile(
                ASTSource(kernel, signature, constants),
                target=target, options={"num_warps": _NUM_WARPS, "enable_fp_fusion": False},
            )
            assert compiled.asm["ptx"] and compiled.asm["cubin"]
            count += 1
    print(f"Triton: {count} kernel variants compiled offline to PTX and cubin for sm_{target.arch}.")



def _check_spinor_cuda():
    def reference(*inputs, **kwargs):
        return fused_spinor_scan(*inputs, **kwargs, reference=True)

    def sample(steps, dtype=torch.float32):
        raw = torch.randn((3, steps, 3, 4), device="cuda", dtype=dtype)
        bias = torch.randn((3, 4), device="cuda", dtype=dtype) * .15
        initial = torch.nn.functional.normalize(torch.randn((3, 3, 4), device="cuda"), dim=-1)
        reset = torch.zeros((3, steps), device="cuda", dtype=torch.bool)
        reset[0, 0] = True
        reset[1, 7::8] = True
        return tuple(t.requires_grad_() for t in (raw, bias, initial)), reset

    torch.manual_seed(8117)
    forward_error = norm_error = 0.
    grad_errors = [0., 0., 0.]
    for dtype in _DTYPES:
        for steps in (1, 7, 8, 9, 19, 63, 127, 255, 512):
            inputs, reset = sample(steps, dtype)
            if steps == 19:
                inputs = (inputs[0].transpose(0, 1).contiguous().transpose(0, 1).detach().requires_grad_(),
                          *inputs[1:])
            for selected in ((0, 1), (0,), (1,)):
                scale = .125 / steps ** .5 if dtype == torch.float32 else .125 / steps
                mask = None if selected == (0,) else reset
                measured, actual_grads = _outputs_and_grads(fused_spinor_scan, inputs, mask, selected, scale)
                cpu_inputs = tuple(t.detach().cpu().requires_grad_() for t in inputs)
                cpu_mask = mask.cpu() if mask is not None else None
                expected, expected_grads = _outputs_and_grads(reference, cpu_inputs, cpu_mask, selected, scale)
                forward_error = max(forward_error, _max_abs_error(measured, tuple(t.cuda() for t in expected)))
                norm_error = max(norm_error, (measured[0].norm(dim=-1) - 1.).abs().max().item())
                grad_errors = [max(prior, (a - b.to(a.device)).abs().max().item())
                               for prior, a, b in zip(grad_errors, actual_grads, expected_grads, strict=True)]
                if mask is not None:
                    assert torch.count_nonzero(actual_grads[2][0]).item() == 0
    assert forward_error < _PARITY_LIMIT and max(grad_errors) < _PARITY_LIMIT, (forward_error, grad_errors)
    assert norm_error < 1e-5, norm_error

    print(f"Spinor reference parity passed across {len(_DTYPES)} dtypes", flush=True)

    # e_x * e_y = e_z; a reset discards e_y, and a zero increment preserves e_x.
    basis = torch.eye(4, device="cuda")
    dq = torch.stack((basis[1], basis[1], torch.zeros_like(basis[1]))).reshape(1, 3, 1, 4)
    bias = torch.zeros_like(basis[:1])
    initial = basis[2].reshape(1, 1, 4).requires_grad_()
    reset = torch.tensor([[False, True, False]], device="cuda")
    seq, final = fused_spinor_scan(dq, bias, initial, reset)
    torch.testing.assert_close(seq.flatten(0, 2), basis[[3, 1, 1]], atol=0, rtol=0)
    torch.testing.assert_close(final.flatten(0, 1), basis[1:2], atol=0, rtol=0)
    assert torch.count_nonzero(torch.autograd.grad(final.sum(), initial)[0]).item() == 0

    for steps in range(1, 513):
        inputs, reset = sample(steps, _DTYPES[(steps - 1) % len(_DTYPES)])
        with torch.no_grad():
            fused_spinor_scan(*inputs, reset)
        _outputs_and_grads(fused_spinor_scan, inputs, reset, grad_scale=.125 / steps)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.no_grad():
                inference = fused_spinor_scan(*inputs, reset)
            captured = _outputs_and_grads(fused_spinor_scan, inputs, reset, grad_scale=.125 / steps)
        with torch.no_grad():
            inputs[0].neg_()
            reset[1, -1] = True
        graph.replay()
        with torch.no_grad():
            torch.testing.assert_close(inference, fused_spinor_scan(*inputs, reset), atol=0, rtol=0)
        eager = _outputs_and_grads(fused_spinor_scan, inputs, reset, grad_scale=.125 / steps)
        torch.testing.assert_close(captured, eager, atol=0, rtol=0)
        if steps % 128 == 0:
            print(f"Spinor graph parity passed for T=1..{steps}", flush=True)

    inputs, reset = sample(19)
    directions = tuple(torch.nn.functional.normalize(torch.randn_like(t).flatten(), dim=0).reshape_as(t)
                       for t in inputs)

    def objective(*args):
        seq, final = fused_spinor_scan(*args, reset)
        return seq.sin().mean() + final.cos().mean()

    gradients = torch.autograd.grad(objective(*inputs), inputs)
    centered_errors = []
    epsilon = .002
    with torch.no_grad():
        for i, (direction, gradient) in enumerate(zip(directions, gradients, strict=True)):
            plus, minus = list(inputs), list(inputs)
            plus[i] = plus[i] + epsilon * direction
            minus[i] = minus[i] - epsilon * direction
            centered = (objective(*plus) - objective(*minus)) / (2. * epsilon)
            centered_errors.append(((gradient * direction).sum() - centered).abs().item())
    assert max(centered_errors) < _PARITY_LIMIT, centered_errors

    print(f"Spinor CUDA parity: forward={forward_error:.9g}, dq_raw={grad_errors[0]:.9g}, "
          f"spin_bias={grad_errors[1]:.9g}, initial_spin={grad_errors[2]:.9g}, "
          f"centered={max(centered_errors):.9g}, norm={norm_error:.9g}; "
          "FP32/FP16/BF16; Hamilton order and reset exact; CUDA Graph forward/backward T=1..512.")
    for kernel in (_spin_forward, _spin_backward):
        compiled = tuple(kernel.device_caches[torch.cuda.current_device()][0].values())
        max_spills = max(k.n_spills for k in compiled)
        print(f"  {kernel.__name__}: {len(compiled)} variants, max registers={max(k.n_regs for k in compiled)}, "
              f"max spills={max_spills}")
        assert max_spills == 0, f"{kernel.__name__} has register spills"


def _run_cuda_checks():
    if not torch.cuda.is_available():
        raise RuntimeError("--cuda requires a visible CUDA device")
    _check_spinor_cuda()
    max_forward, max_backward = 0.0, 0.0
    widths = (1, 8, 12, 16, 20, 24, 31, 32)
    for dtype, dims in ((torch.float32, widths), (torch.float16, (12,)), (torch.bfloat16, (20,))):
        grad_scale = 1.0 if dtype == torch.float32 else 1 / 64
        for d in dims:
            forward, backward = _check_device_parity(d, dtype, grad_scale)
            max_forward, max_backward = max(max_forward, forward), max(max_backward, backward)
    print(f"CUDA parity: max abs forward={max_forward:.3g}, backward={max_backward:.3g}.")
    _benchmark_cuda()
    _check_coupled_cuda()


def _check_device_parity(d, dtype, grad_scale):
    max_forward, max_backward = 0.0, 0.0
    for initial, cuts, output_indices in (
        (True, True, (0, 1)), (False, False, (0,)), (True, True, (1,)),
    ):
        inputs, reset = _sample_inputs("cuda", d, initial=initial, cuts=cuts)
        inputs = tuple(x.detach().to(dtype).requires_grad_() if x is not None else None for x in inputs)
        if d == 20:
            inputs = tuple(x.transpose(0, 1).contiguous().transpose(0, 1) if x is not None else None
                           for x in inputs)
        actual, grads = _outputs_and_grads(fused_damped_delta_scan, inputs, reset, output_indices, grad_scale)
        expected, expected_grads = _outputs_and_grads(
            reference_damped_delta_scan, inputs, reset, output_indices, grad_scale
        )
        with torch.no_grad():
            inference = fused_damped_delta_scan(*inputs, reset=reset)
        forward = _max_abs_error((*actual, *inference), (*expected, *expected))
        backward = _max_abs_error(grads, expected_grads)
        if not (forward < _PARITY_LIMIT and backward < _PARITY_LIMIT):
            raise AssertionError(f"d={d}, {dtype}, outputs={output_indices}: forward={forward:g}, backward={backward:g}")
        if reset is not None:
            assert torch.equal(actual[0][reset], torch.zeros_like(actual[0][reset]))
        max_forward, max_backward = max(max_forward, forward), max(max_backward, backward)
    return max_forward, max_backward


def _benchmark_cuda():
    B, T, H, d = 16, 256, 16, 16
    inputs, reset = _sample_inputs("cuda", d, steps=T, batch=B, heads=H)
    read_seed = torch.ones_like(inputs[0])
    state_seed = torch.ones_like(inputs[-1])

    def measure(scan, training):
        def run():
            outputs = scan(*inputs, reset=reset)
            if training:
                torch.autograd.grad(outputs, inputs, (read_seed, state_seed))

        with torch.set_grad_enabled(training):
            for _ in range(3):
                run()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(10):
                run()
            torch.cuda.synchronize()
        return 10 * B * T / (time.perf_counter() - start)

    print(f"{torch.cuda.get_device_name()}: B={B}, T={T}, H={H}, d={d}, FP32, tokens/s")
    for name, training in (("forward", False), ("forward+backward", True)):
        reference = measure(reference_damped_delta_scan, training)
        fused = measure(fused_damped_delta_scan, training)
        print(f"  {name}: Triton {fused:,.0f} | PyTorch {reference:,.0f} | {fused / reference:.2f}x")


def _sample_coupled(d, *, M=True, h=True, cuts=True, steps=19, batch=3, heads=2):
    base, reset = _sample_inputs("cuda", d, steps=steps, initial=M, cuts=cuts, batch=batch, heads=heads)
    q, k, v, alpha, beta, initial_M = base
    generator = torch.Generator(device=q.device).manual_seed(3041 + d)

    def random(shape):
        return torch.randn(shape, device=q.device, generator=generator)

    u = random(q.shape) * 0.4
    z, r_logit = random(q.shape).sigmoid(), random(q.shape)
    recurrent = random((heads, d, d)) * (0.85 / d**0.5)
    gamma_q, gamma_v = .25 + .1 * random((heads,)), .25 + .1 * random((heads,))
    gamma_k = .25 + .1 * random((heads, d))
    initial_h = .3 * random((batch, heads, d)) if h else None
    return (q, k, v, alpha, 2 * beta, u, z, r_logit, recurrent, gamma_q, gamma_v, gamma_k, initial_M, initial_h), reset


def _check_coupled_cuda():
    def reference(*inputs, **kwargs):
        return fused_coupled_field_scan(*inputs, **kwargs, reference=True)

    max_forward = max_grad = max_gamma_k = 0.0
    for dtype, widths in ((torch.float32, range(1, 33)), (torch.float16, (12,)), (torch.bfloat16, (20,))):
        # Exercise padding, the final partial chunk, optional states and unused output adjoints.
        for d in widths:
            for use_M, use_h, cuts, selected in ((True, True, True, (0, 1, 2)), (False, False, False, (0,)),
                                                 (True, False, True, (1,)), (False, True, True, (2,))):
                sample, reset = _sample_coupled(d, M=use_M, h=use_h, cuts=cuts)
                if d == 20:
                    sample = (sample[0].transpose(0, 1).contiguous().transpose(0, 1), *sample[1:])
                inputs = tuple(t.detach().to(dtype).requires_grad_() if t is not None else None for t in sample)
                scale = 1.0 if dtype == torch.float32 else 1 / 1024
                actual, grads = _outputs_and_grads(fused_coupled_field_scan, inputs, reset, selected, scale)
                expected, expected_grads = _outputs_and_grads(reference, inputs, reset, selected, scale)
                case = f"d={d}, {dtype}, initial=({use_M}, {use_h}), outputs={selected}"
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4, msg=lambda msg: f"{case}\n{msg}")
                torch.testing.assert_close(grads, expected_grads, atol=1e-5, rtol=1e-4, msg=lambda msg: f"{case}\n{msg}")
                forward, backward = _max_abs_error(actual, expected), _max_abs_error(grads, expected_grads)
                max_gamma_k = max(max_gamma_k, (grads[11] - expected_grads[11]).abs().max().item())
                if not (forward < _PARITY_LIMIT and backward < _PARITY_LIMIT):
                    names = ("q", "k", "v", "alpha", "beta", "u", "z", "r_logit", "W_h", "gamma_q", "gamma_v", "gamma_k", "init_M", "init_h")
                    used_names = (name for name, tensor in zip(names, inputs, strict=True) if tensor is not None)
                    errors = {name: (a - b).abs().max().item()
                              for name, a, b in zip(used_names, grads, expected_grads, strict=True)}
                    raise AssertionError(f"{case}: forward={forward:g}, gradient errors={errors}")
                if use_M and use_h:
                    assert all(torch.count_nonzero(grad) for grad in grads)
                    assert all(torch.count_nonzero(grad[0]) == 0 for grad in grads[-2:])
                max_forward, max_grad = max(max_forward, forward), max(max_grad, backward)

    with torch.no_grad():
        inputs, reset = _sample_coupled(20)
        whole = fused_coupled_field_scan(*inputs, reset=reset)
        for batch, cut in ((0, 16), (1, 14)):
            tail = tuple(t[batch:batch + 1, cut:] for t in inputs[:8])
            suffix = fused_coupled_field_scan(*tail, *inputs[8:12])
            expected = (whole[0][batch:batch + 1, cut:], *(t[batch:batch + 1] for t in whole[1:]))
            torch.testing.assert_close(suffix, expected, rtol=0, atol=0)
        slow = inputs[-2] * 0.25
        online = online_coupled_field_scan(*inputs, reset, slow)
        frozen = online_coupled_field_scan(*inputs, reset, slow, adapt=False)
        frozen_slow = slow.masked_fill(reset.any(dim=1)[:, None, None, None], 0)
        torch.testing.assert_close(frozen, (*whole, frozen_slow), rtol=0, atol=0)
        online_reference = online_coupled_field_scan(*inputs, reset, slow, reference=True)
        torch.testing.assert_close(online, online_reference, rtol=1e-4, atol=1e-5)

    # Compare the analytic gamma_k derivative against a centered perturbation
    # of a CUDA scalar objective, independently of the reference autograd path.
    gamma_k = inputs[11].detach().requires_grad_()
    direction = torch.linspace(-1., 1., gamma_k.numel(), device=gamma_k.device).reshape_as(gamma_k)

    def objective(gain):
        values = fused_coupled_field_scan(*inputs[:11], gain, *inputs[12:], reset=reset)
        return sum(value.square().mean() for value in values)

    analytic, = torch.autograd.grad(objective(gamma_k), gamma_k)
    with torch.no_grad():
        eps = .002
        centered = (objective(gamma_k + eps * direction) - objective(gamma_k - eps * direction)) / (2 * eps)
        finite_difference_error = ((analytic * direction).sum() - centered).abs().item()
    assert finite_difference_error < _PARITY_LIMIT, finite_difference_error

    print(f"Coupled CUDA parity d=1..32: forward={max_forward:.9g}, gradients={max_grad:.9g}, "
          f"gamma_k={max_gamma_k:.9g}, centered={finite_difference_error:.9g}, "
          f"online={_max_abs_error(online, online_reference):.9g}; "
          "frozen online and mixed resets exact.")
    _benchmark_coupled_cuda(reference)
    for kernel in (_coupled_forward, _coupled_backward):
        compiled = tuple(kernel.device_caches[torch.cuda.current_device()][0].values())
        max_spills = max(k.n_spills for k in compiled)
        max_regs = max(k.n_regs for k in compiled)
        print(f"  {kernel.__name__}: {len(compiled)} variants, max registers={max_regs}, max spills={max_spills}")
        spill_cases = [(k.src.constants, k.n_spills) for k in compiled if k.n_spills]
        assert max_spills == 0, f"{kernel.__name__} has register spills: {spill_cases}"


def _benchmark_coupled_cuda(reference):
    B, T, H, d = 16, 256, 16, 16
    inputs, reset = _sample_coupled(d, steps=T, batch=B, heads=H)
    inputs = tuple(t.detach().requires_grad_() for t in inputs)
    upstream = tuple(torch.ones_like(t) for t in (inputs[0], *inputs[-2:]))

    def measure(scan, training):
        def run():
            outputs = scan(*inputs, reset=reset)
            if training:
                torch.autograd.grad(outputs, inputs, upstream)

        with torch.set_grad_enabled(training):
            for _ in range(3):
                run()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(10):
                run()
            torch.cuda.synchronize()
        return 10 * B * T / (time.perf_counter() - start)

    print(f"Coupled scan: B={B}, T={T}, H={H}, d={d}, FP32, tokens/s")
    for name, training in (("forward", False), ("forward+backward", True)):
        expected = measure(reference, training)
        fused = measure(fused_coupled_field_scan, training)
        print(f"  {name}: Triton {fused:,.0f} | PyTorch {expected:,.0f} | {fused / expected:.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu", action="store_true", help="run CPU checks and offline Triton compilation")
    mode.add_argument("--cuda", action="store_true", help="run real-device parity checks and throughput benchmarks")
    args = parser.parse_args()
    if args.cpu:
        _run_cpu_checks()
        _compile_offline()
    else:
        _run_cuda_checks()


if __name__ == "__main__":
    main()
