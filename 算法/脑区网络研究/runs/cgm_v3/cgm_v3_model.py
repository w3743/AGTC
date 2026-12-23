"""CGM v3 (Co-Moving Gauge-Delta): unified, zero-hack dual-channel sequence model.

Key structural unification over CGM v2 (matching FastGDNNegEigBlock while replacing
h_rot = max(1, H // 8) heads inside H with co-moving smooth SO(4)^4 transport):
1. Post-QKV FastShortConv(3 * width) + SiLU, identical to GDN-NegEig.
2. Log-space exponential decay alpha = exp(-exp(alpha_log) * softplus(a_raw))
   and full negative-eigenvalue beta = 2.0 * sigmoid(b_raw) in (0, 2) across all heads.
3. True RMSNorm(16) + SiLU(gate(h)) on all heads, zero FFN layer_scale damping.
4. Pure smooth SO(4)^4 on h_rot heads (no Z2 cubic polarization, no e1/e2 probes,
   no layer-depth bias hacks), keeping exact same total heads H and state bytes as GDN-NegEig.
"""

from __future__ import annotations

import math
import sys
import types
from typing import NamedTuple

if sys.platform == "win32" and "fcntl" not in sys.modules:
    sys.modules["fcntl"] = types.ModuleType("fcntl")

import torch
from torch import nn
from torch.nn import functional as F

from ortho_bench.sota_baselines_v2 import SwiGLU, initial_decay_rates, inverse_softplus, rms  # noqa: E402
from runs.cgm_v2.cgm_v2_ops import (  # noqa: E402
    CHUNK_SIZE,
    _chunk_slices,
    block_diag_from_4x4,
    fast_safe_l2_norm,
    make_dual_init_M,
    pullback_so4,
    pytorch_cgm_v2_comoving_reference,
    pytorch_cgm_v2_lab_reference,
    quat_pair_to_mat4,
    triton_cgm_v2_scan,
)
from runs.neurofield_audit.exp4_enwik8_fair_scaling import SWABlock  # noqa: E402
from runs.neurofield_v7.cel_core import safe_l2_norm  # noqa: E402
from runs.neurofield_v7.realworld_bench import Config  # noqa: E402
from runs.neurofield_v8.enwik8_50m_baselines import FastShortConv  # noqa: E402


class StateCGMv3(NamedTuple):
    M: torch.Tensor
    step_in_chunk: int


def split_heads_v3(heads: int) -> tuple[int, int]:
    """Allocate h_rot = max(1, heads // 8) gauge heads inside total `heads` (h_mem = heads - h_rot)."""
    h_rot = max(1, heads // 8)
    h_mem = max(0, heads - h_rot)
    return h_mem, h_rot


class CGMv3Layer(nn.Module):
    """Unified Co-Moving Gauge-Delta layer without task-specific hacks."""

    def __init__(
        self,
        width: int,
        inner: int,
        layers: int,
        heads: int,
        depth: int = 0,
        *,
        beta_init_bias: float = -1.0,
        out_scale: float = 0.30,
        linear_v: bool = True,
        min_hl: float | None = None,
    ) -> None:
        super().__init__()
        self.width = width
        self.inner = inner
        self.layers = layers
        self.heads = heads
        self.depth = depth
        self.d_h = 16
        self.beta_init_bias = float(beta_init_bias)
        self.out_scale = float(out_scale)
        self.linear_v = bool(linear_v)
        self.min_hl = min_hl
        assert width == heads * 16, f"width ({width}) must equal heads*16 ({heads*16})"
        self.h_mem, self.h_rot = split_heads_v3(heads)

        self.norm = rms(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.conv = FastShortConv(3 * width)
        self.gates = nn.Linear(width, 2 * heads, bias=True)
        alpha_rates = torch.arange(heads, 0, -1, dtype=torch.float32)
        self.alpha_log = nn.Parameter(alpha_rates.log())
        self.gate = nn.Linear(width, width)

        if self.h_rot > 0:
            if width <= 64:
                self.frame_in = nn.Linear(width, self.h_rot * 32, bias=True)
                self.frame_down = None
                self.frame_up = None
            else:
                self.frame_in = None
                self.frame_down = nn.Linear(width, 32, bias=False)
                self.frame_up = nn.Linear(32, self.h_rot * 32, bias=True)
        else:
            self.frame_in = None
            self.frame_down = None
            self.frame_up = None

        self.read_norm = rms(16)
        self.output = nn.Linear(width, width, bias=False)
        self.ff_norm, self.ff = rms(width), SwiGLU(width, inner)

        self._init_parameters(alpha_rates)

    def _init_parameters(self, alpha_rates: torch.Tensor) -> None:
        with torch.no_grad():
            eff_min_hl = self.min_hl if self.min_hl is not None else (32.0 if self.heads <= 4 else None)
            if eff_min_hl is not None:
                half_lives = torch.logspace(
                    math.log10(eff_min_hl),
                    math.log10(2048.0),
                    self.heads,
                    dtype=torch.float32,
                )
                alpha_steps = (math.log(2.0) / half_lives) / alpha_rates
            else:
                alpha_steps = initial_decay_rates(self.heads, 0.996) / alpha_rates
            self.gates.weight[: self.heads].mul_(0.1)
            self.gates.bias[: self.heads].copy_(inverse_softplus(alpha_steps))
            self.gates.bias[self.heads :].fill_(self.beta_init_bias)
            self.gate.bias.fill_(1.0)
            if self.out_scale != 1.0:
                self.output.weight.mul_(self.out_scale)

            if self.h_rot > 0:
                if self.frame_in is not None:
                    self.frame_in.weight.mul_(0.05)
                    fb = self.frame_in.bias.view(self.h_rot, 4, 2, 4)
                else:
                    self.frame_up.weight.mul_(0.05)
                    fb = self.frame_up.bias.view(self.h_rot, 4, 2, 4)
                fb.zero_()
                fb[..., 0].fill_(2.0)

    def state_bytes(self) -> int:
        return (self.heads * 256 + 3 * self.conv.history_shape[0]) * 4

    def forward(
        self,
        x: torch.Tensor,
        M_init: torch.Tensor | None = None,
        s0: int = 0,
        reset_f: torch.Tensor | None = None,
        mode: str = "triton",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_triton = (mode == "triton") and x.is_cuda
        B, T, _ = x.shape
        H, H_m, H_r = self.heads, self.h_mem, self.h_rot

        h = self.norm(x)
        qkv_proj = self.qkv(h)
        if self.linear_v:
            w = self.conv.conv.weight.to(qkv_proj.dtype)
            b = self.conv.conv.bias.to(qkv_proj.dtype) if self.conv.conv.bias is not None else None
            qkv_raw = F.conv1d(F.pad(qkv_proj.transpose(1, 2), (3, 0)), w, b, groups=3 * self.width).transpose(1, 2)
            q, k, v = qkv_raw.unflatten(-1, (3, H, 16)).unbind(2)
            q, k = F.silu(q), F.silu(k)
        else:
            qkv = self.conv(qkv_proj)
            q, k, v = qkv.unflatten(-1, (3, H, 16)).unbind(2)

        if self.frame_in is not None:
            frame_raw = self.frame_in(h)
        elif self.frame_up is not None:
            frame_raw = self.frame_up(self.frame_down(h))
        else:
            frame_raw = None

        if M_init is None:
            M_init = make_dual_init_M(B, H_m, H_r, torch.float32, x.device)
        if reset_f is None:
            rst_f = x.new_zeros((B, T), dtype=torch.float32)
            rst_arg = None
        else:
            rst_f = reset_f.float()
            rst_arg = rst_f

        with torch.autocast(x.device.type, enabled=False):
            norm_fn = fast_safe_l2_norm if use_triton else safe_l2_norm
            q_hat = norm_fn(q.float())
            k_hat = norm_fn(k.float())
            v_f = v.float()

            a_raw, b_raw = self.gates(h).float().chunk(2, dim=-1)
            alpha = (-self.alpha_log.float().exp() * F.softplus(a_raw)).exp()
            alpha_vec = alpha.unsqueeze(-1).expand(-1, -1, -1, 16)
            beta = 2.0 * torch.sigmoid(b_raw)

            if H_r > 0:
                lr_raw = frame_raw.float().unflatten(-1, (H_r, 4, 2, 4))
                lr_norm = norm_fn(lr_raw)
                l_step, r_step = lr_norm.unbind(-2)
            else:
                l_step = r_step = None

            if mode == "lab_ref":
                if H_r > 0:
                    Q_step_rot = block_diag_from_4x4(quat_pair_to_mat4(l_step, r_step))
                else:
                    Q_step_rot = q_hat.new_empty((B, T, 0, 16, 16))
                y_raw, new_M = pytorch_cgm_v2_lab_reference(
                    k_hat, q_hat, v_f, Q_step_rot, alpha_vec, beta, rst_f,
                    M_init.float(), h_mem=H_m,
                )
            else:
                if H_r > 0:
                    k_rot_tilde, q_rot_tilde, Q_end_T_rot = pullback_so4(
                        k_hat[:, :, H_m:], q_hat[:, :, H_m:], l_step, r_step, rst_arg, s0=s0
                    )
                    if H_m > 0:
                        k_scan = torch.cat((k_hat[:, :, :H_m], k_rot_tilde), dim=2)
                        q_scan = torch.cat((q_hat[:, :, :H_m], q_rot_tilde), dim=2)
                    else:
                        k_scan, q_scan = k_rot_tilde, q_rot_tilde
                else:
                    k_scan, q_scan = k_hat, q_hat
                    n_chunks = len(_chunk_slices(T, s0, CHUNK_SIZE))
                    Q_end_T_rot = q_hat.new_empty((B, n_chunks, 0, 4, 4, 4))

                if mode == "comoving_ref" or not x.is_cuda:
                    y_raw, new_M = pytorch_cgm_v2_comoving_reference(
                        k_scan, q_scan, v_f, alpha_vec, beta, Q_end_T_rot, rst_f,
                        M_init.float(), s0=s0, h_mem=H_m,
                    )
                else:
                    y_raw, new_M = triton_cgm_v2_scan(
                        k_scan, q_scan, v_f, alpha_vec, beta, Q_end_T_rot, rst_arg,
                        M_init.float(), s0=s0, h_mem=H_m,
                    )

        read_n = self.read_norm(y_raw.to(x.dtype)).flatten(-2)
        x = x + self.output(read_n * F.silu(self.gate(h)))
        x = x + self.ff(self.ff_norm(x))
        return x, new_M


class CGMv3Backbone(nn.Module):
    """Multi-layer CGM v3 backbone matching FastGDNNegEigAdapter interface."""

    def __init__(
        self,
        width: int,
        inner: int,
        layers: int = 4,
        heads: int | None = None,
        **layer_kwargs: Any,
    ) -> None:
        super().__init__()
        self.width = width
        self.inner = inner
        self.layers = layers
        self.heads = max(1, width // 16) if heads is None else heads
        self.h_mem, self.h_rot = split_heads_v3(self.heads)
        self.blocks = nn.ModuleList(
            [CGMv3Layer(width, inner, layers, self.heads, depth=i, **layer_kwargs) for i in range(layers)]
        )

    def state_bytes(self) -> int:
        return sum(b.state_bytes() for b in self.blocks)

    def forward(
        self,
        x: torch.Tensor,
        state: StateCGMv3 | None = None,
        reset: torch.Tensor | None = None,
        *,
        mode: str = "triton",
        reference: bool = False,
    ) -> tuple[torch.Tensor, StateCGMv3]:
        if reference and mode == "triton":
            mode = "lab_ref"
        B, T, _ = x.shape
        if state is None:
            M_layer = make_dual_init_M(B, self.h_mem, self.h_rot, torch.float32, x.device)
            M0 = M_layer.unsqueeze(1).expand(B, self.layers, self.heads, 16, 16).clone()
            s0 = 0
        else:
            M0, s0 = state
        rst_f = None if reset is None else reset.float()
        nM = []
        for idx, blk in enumerate(self.blocks):
            x, m_o = blk(x, M0[:, idx], s0=s0, reset_f=rst_f, mode=mode)
            nM.append(m_o)
        return x, StateCGMv3(M=torch.stack(nM, dim=1), step_in_chunk=(s0 + T) % CHUNK_SIZE)


class CGMv3PlusSWAAdapter(nn.Module):
    """Hybrid CGM-v3 + SWA(W=128) adapter matching GDNPlusSWAAdapter (last of 4 layers is SWA)."""

    def __init__(
        self,
        config: Config,
        swa_period: int = 4,
        window: int = 128,
        **layer_kwargs: Any,
    ) -> None:
        super().__init__()
        self.width = config.width
        self.window = window
        self.blocks = nn.ModuleList(
            SWABlock(config, window=window)
            if (i % swa_period == swa_period - 1)
            else CGMv3Layer(config.width, config.inner, config.depth, config.heads, depth=i, **layer_kwargs)
            for i in range(config.depth)
        )

    def state_bytes(self, context: int = 4096) -> int:
        total = 0
        w_ctx = min(context, self.window)
        for b in self.blocks:
            if isinstance(b, SWABlock):
                total += 2 * w_ctx * self.width * 2
            else:
                total += b.state_bytes()
        return total

    def forward(self, x: torch.Tensor, reference: bool = False):
        mode = "lab_ref" if reference else "triton"
        for b in self.blocks:
            if isinstance(b, SWABlock):
                x = b(x, reference=reference)
            else:
                x, _ = b(x, mode=mode)
        return x, ()


class CGMv3SeqModel(nn.Module):
    """Sequence classifier / LM wrapper for synthetic & Chomsky benchmarks."""

    def __init__(
        self,
        vocab: int,
        outputs: int,
        width: int,
        inner: int,
        layers: int,
        heads: int,
        **layer_kwargs: Any,
    ) -> None:
        super().__init__()
        self.input = nn.Embedding(vocab, width)
        self.backbone = CGMv3Backbone(width=width, inner=inner, layers=layers, heads=heads, **layer_kwargs)
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.output = nn.Linear(width, outputs)

    def forward(self, tokens: torch.Tensor, select=None, mode: str = "triton") -> torch.Tensor:
        h, _ = self.backbone(self.input(tokens), mode=mode)
        if select is not None:
            h = h[select]
        return self.output(self.norm(h))
