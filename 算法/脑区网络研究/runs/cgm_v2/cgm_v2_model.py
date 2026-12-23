"""CGM v2 model definitions: CGMv2Layer, CGMv2Backbone, CGMv2PlusSWAAdapter, and CGMv2SeqModel."""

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

from runs.neurofield_audit.exp4_enwik8_fair_scaling import SWABlock  # noqa: E402
from runs.neurofield_v7.backbone import causal_conv_cut_mask  # noqa: E402
from runs.neurofield_v7.cel_core import safe_l2_norm  # noqa: E402
from runs.neurofield_v7.realworld_bench import Config  # noqa: E402
from runs.neurofield_v7.triton_cel import triton_rmsnorm_causal_conv4, triton_swiglu_act  # noqa: E402
from .cgm_v2_ops import (
    CHUNK_SIZE,
    _chunk_slices,
    block_diag_from_4x4,
    fast_safe_l2_norm,
    make_dual_init_M,
    polarize_quat_blocks,
    pullback_so4,
    pytorch_cgm_v2_comoving_reference,
    pytorch_cgm_v2_lab_reference,
    quat_pair_to_mat4,
    triton_cgm_v2_scan,
)


class StateCGMv2(NamedTuple):
    M: torch.Tensor          # [B, L, H, 16, 16]
    conv_tail: torch.Tensor  # [B, L, 3, width]
    step_in_chunk: int


def split_heads(heads: int) -> tuple[int, int]:
    """Full associative width (h_mem = heads) + dedicated SO(4)^4 gauge heads (h_rot = max(1, heads // 8))."""
    return heads, max(1, heads // 8)


class CGMv2Layer(nn.Module):
    """Dual-Channel CGM v2 block:
    - Heads [0, H_mem): non-rotating GDN-NegEig / Delta memory (reset to 0)
    - Heads [H_mem, H): co-moving SO(4)^4 rotating state (2 smooth + 2 polarized blocks, reset to I_16)
    """

    def __init__(
        self,
        width: int,
        inner: int,
        layers: int,
        heads: int,
        depth: int = 0,
    ) -> None:
        super().__init__()
        self.width = width
        self.inner = inner
        self.layers = layers
        self.heads = heads
        self.depth = depth
        self.d_h = 16
        self.h_mem, self.h_rot = split_heads(heads)
        self.total_heads = self.h_mem + self.h_rot

        scale = 1.0 / math.sqrt(layers)
        adim = self.total_heads * 16

        self.conv_norm = nn.RMSNorm(width, eps=1e-6)
        self.conv_weight = nn.Parameter(torch.empty(width, 4))

        self.qkv = nn.Linear(width, 3 * adim, bias=False)
        self.q_bias = nn.Parameter(torch.empty(adim).normal_(std=0.1))
        self.k_bias = nn.Parameter(torch.empty(adim).normal_(std=0.1))

        if self.h_rot > 0:
            if width <= 64:
                self.frame_in = nn.Linear(width, self.h_rot * 32, bias=True)
                self.frame_down = None
                self.frame_up = None
            else:
                self.frame_in = None
                self.frame_down = nn.Linear(width, 64, bias=False)
                self.frame_up = nn.Linear(64, self.h_rot * 32, bias=True)
        else:
            self.frame_in = None
            self.frame_down = None
            self.frame_up = None

        n_gates = 2 * self.h_mem + 5 * self.h_rot
        self.gates = nn.Linear(width, n_gates, bias=True)

        self.read_weight = nn.Parameter(torch.ones(self.total_heads, 16))
        self.out_gate = nn.Linear(width, self.h_mem * 16, bias=True)
        self.out_proj = nn.Linear(adim, width, bias=False)

        self.ffn_norm = nn.RMSNorm(width, eps=1e-6)
        self.w_up = nn.Linear(width, 2 * inner, bias=False)
        self.w_down = nn.Linear(inner, width, bias=False)
        self.layer_scale = nn.Parameter(torch.full((width,), 0.35))

        self._init_parameters(scale)

    def _init_parameters(self, scale: float) -> None:
        with torch.no_grad():
            self.conv_weight[:, :3].zero_()
            self.conv_weight[:, 3].fill_(1.0)

            H_m, H_r = self.h_mem, self.h_rot
            adim = (H_m + H_r) * 16

            if H_r > 0:
                frame_proj = self.frame_in if self.frame_in is not None else self.frame_up
                fb = frame_proj.bias.view(H_r, 4, 2, 4)
                fb.zero_()
                if self.depth == 0:
                    fb[:, :2, :, 0].fill_(0.25)
                    fb[:, 2, :, 0].fill_(0.55)
                    fb[:, 3, :, 0].fill_(0.75)
                else:
                    fb[:, :, :, 0].fill_(2.0)
                qb_rot = self.q_bias[H_m * 16 :].view(H_r, 4, 4)
                qb_rot.zero_()
                qb_rot[:, :2, 0].fill_(1.0)
                qb_rot[:, 2:, 1].fill_(1.0)
                self.qkv.weight[H_m * 16 : adim].mul_(0.20)

            if H_m > 0:
                if H_m == 1:
                    half_lives_mem = torch.tensor([2048.0])
                elif H_m == 2:
                    half_lives_mem = torch.tensor([512.0, 2048.0])
                elif H_m == 3:
                    half_lives_mem = torch.tensor([256.0, 1024.0, 2048.0])
                elif H_m == 4:
                    half_lives_mem = torch.tensor([256.0, 512.0, 1024.0, 2048.0])
                else:
                    half_lives_mem = torch.logspace(math.log10(2.0), math.log10(2048.0), H_m)
                a_mem_bias = (-math.log(2.0) / half_lives_mem).exp().clamp(1e-4, 1.0 - 1e-4).logit()
                self.gates.weight[:H_m].mul_(0.1)
                self.gates.bias[:H_m].copy_(a_mem_bias)
                self.gates.bias[H_m : 2 * H_m].fill_(-0.2)

            if H_r > 0:
                off = 2 * H_m
                n_arot = 4 * H_r
                if H_r == 1:
                    hl_smooth = torch.tensor([16384.0])
                elif H_r == 2:
                    hl_smooth = torch.tensor([2048.0, 8192.0])
                else:
                    hl_smooth = torch.logspace(math.log10(16.0), math.log10(8192.0), H_r)
                hl_rot = torch.empty((H_r, 4), dtype=torch.float32)
                hl_rot[:, :2] = hl_smooth.unsqueeze(-1)
                hl_rot[:, 2:] = 32768.0
                alpha_rot_bias = (-math.log(2.0) / hl_rot).exp().clamp(1e-4, 1.0 - 1e-4).logit()
                self.gates.weight[off : off + n_arot].mul_(0.02)
                self.gates.bias[off : off + n_arot].copy_(alpha_rot_bias.reshape(-1))
                self.gates.weight[off + n_arot :].mul_(0.02)
                self.gates.bias[off + n_arot :].fill_(-5.5)

            self.read_weight.fill_(1.0)
            if H_r > 0:
                if self.depth == 0:
                    self.read_weight[H_m:, :8].fill_(0.35)
                    self.read_weight[H_m:, 8:].fill_(0.50)
                else:
                    self.read_weight[H_m:, :].fill_(0.05)
            if H_m > 0:
                self.out_gate.bias.fill_(0.5)
            self.out_proj.weight.mul_(0.30 * scale)
            if H_r > 1:
                self.out_proj.weight[:, H_m * 16 :].mul_(1.0 / math.sqrt(H_r))
            self.w_down.weight.mul_(scale)

    def causal_conv(
        self,
        x: torch.Tensor,
        tail: torch.Tensor,
        cut_mask: torch.Tensor | None,
        use_triton: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if use_triton and x.is_cuda and cut_mask is None and x.shape[1] >= 4:
            return triton_rmsnorm_causal_conv4(x, self.conv_norm.weight, self.conv_weight, tail, eps=1e-6)
        dtype = x.dtype
        xf = x.float()
        norm_x = F.rms_norm(xf, (xf.shape[-1],), self.conv_norm.weight.float(), 1e-6)
        tape = torch.cat((tail.float(), norm_x), dim=1)
        window = tape.unfold(1, 4, 1)
        new_tail = tape[:, -3:]
        if cut_mask is not None:
            window = window.masked_fill(F.pad(cut_mask, (0, 1)).unsqueeze(-2), 0.0)
            new_tail = new_tail.masked_fill(F.pad(cut_mask[:, -1, 1:], (0, 1)).unsqueeze(-1), 0.0)
        local = (window * self.conv_weight.to(window.dtype)).sum(-1)
        return local.to(dtype), norm_x.to(dtype), new_tail

    def forward(
        self,
        x: torch.Tensor,
        M_init: torch.Tensor,
        tail: torch.Tensor,
        s0: int,
        reset_f: torch.Tensor,
        cut_mask: torch.Tensor | None,
        mode: str = "triton",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """mode in {'triton', 'comoving_ref', 'lab_ref'}."""
        use_triton = (mode == "triton") and x.is_cuda
        B, T, _ = x.shape
        H = self.total_heads
        H_m, H_r = self.h_mem, self.h_rot
        adim = H * 16

        local, norm_x, new_tail = self.causal_conv(x, tail, cut_mask, use_triton=use_triton)

        qkv_raw = self.qkv(local)
        gates_raw = self.gates(norm_x)
        out_gate_raw = self.out_gate(norm_x)
        if H_r > 0:
            if self.frame_in is not None:
                frame_raw = self.frame_in(norm_x)
            else:
                frame_raw = self.frame_up(self.frame_down(norm_x))
        else:
            frame_raw = None

        with torch.autocast(x.device.type, enabled=False):
            norm_fn = fast_safe_l2_norm if use_triton else safe_l2_norm
            q_raw, k_raw, v_raw = qkv_raw.float().split((adim, adim, adim), dim=-1)
            q_hat = norm_fn((q_raw + self.q_bias.float()).unflatten(-1, (H, 16)))
            k_hat = norm_fn((k_raw + self.k_bias.float()).unflatten(-1, (H, 16)))
            v_f = v_raw.unflatten(-1, (H, 16))

            gf = gates_raw.float()
            a_mem_raw, b_mem_raw, a_rot_raw, b_rot_raw = gf.split(
                (H_m, H_m, 4 * H_r, H_r), dim=-1
            )

            alpha_parts = []
            beta_parts = []
            if H_m > 0:
                alpha_mem = torch.sigmoid(a_mem_raw)
                alpha_parts.append(alpha_mem.unsqueeze(-1).expand(-1, -1, -1, 16))
                beta_parts.append(1.5 * torch.sigmoid(b_mem_raw))
            if H_r > 0:
                alpha_rot = torch.sigmoid(a_rot_raw).unflatten(-1, (H_r, 4))
                alpha_parts.append(alpha_rot.unsqueeze(-1).expand(-1, -1, -1, -1, 4).reshape(B, T, H_r, 16))
                beta_parts.append(torch.sigmoid(b_rot_raw))

            alpha_vec = torch.cat(alpha_parts, dim=2) if len(alpha_parts) == 2 else alpha_parts[0]
            beta = torch.cat(beta_parts, dim=2) if len(beta_parts) == 2 else beta_parts[0]
            rst_f = reset_f.float()

            if H_r > 0:
                lr_raw = frame_raw.float().unflatten(-1, (H_r, 4, 2, 4))
                lr_norm = norm_fn(lr_raw)
                lr_pol = polarize_quat_blocks(lr_norm, use_triton=use_triton)
                l_step, r_step = lr_pol.unbind(-2)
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
                    rst_pb = None if cut_mask is None else rst_f
                    k_rot_tilde, q_rot_tilde, Q_end_T_rot = pullback_so4(
                        k_hat[:, :, H_m:], q_hat[:, :, H_m:], l_step, r_step, rst_pb, s0=s0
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
                    rst_scan = None if cut_mask is None else rst_f
                    y_raw, new_M = triton_cgm_v2_scan(
                        k_scan, q_scan, v_f, alpha_vec, beta, Q_end_T_rot, rst_scan,
                        M_init.float(), s0=s0, h_mem=H_m,
                    )

            y_norm = y_raw * torch.rsqrt(1.0 + y_raw.square().mean(dim=-1, keepdim=True))
            y_norm = y_norm * self.read_weight.float()
            if H_m > 0 and H_r > 0:
                comb_mem = y_norm[:, :, :H_m] * F.silu(out_gate_raw.float()).unflatten(-1, (H_m, 16))
                comb = torch.cat((comb_mem, y_norm[:, :, H_m:]), dim=2).flatten(-2)
            elif H_m > 0:
                comb = (y_norm * F.silu(out_gate_raw.float()).unflatten(-1, (H_m, 16))).flatten(-2)
            else:
                comb = y_norm.flatten(-2)

        x = x + self.out_proj(comb.to(x.dtype)).to(x.dtype)

        norm_ff = F.rms_norm(x.float(), (x.shape[-1],), self.ffn_norm.weight.float(), 1e-6).to(x.dtype)
        up_proj = self.w_up(norm_ff)
        if use_triton:
            act_ff = triton_swiglu_act(up_proj)
        else:
            g, val = up_proj.chunk(2, dim=-1)
            act_ff = F.silu(g) * val
        x = x + self.layer_scale.to(x.dtype) * self.w_down(act_ff)
        return x, new_M, new_tail


class CGMv2Backbone(nn.Module):
    """Switchless multi-layer Dual-Channel CGM v2 backbone with streaming state."""

    def __init__(
        self,
        width: int,
        inner: int,
        layers: int = 4,
        heads: int | None = None,
    ) -> None:
        super().__init__()
        self.width = width
        self.inner = inner
        self.layers = layers
        self.heads = max(1, width // 16) if heads is None else heads
        self.h_mem, self.h_rot = split_heads(self.heads)
        self.total_heads = self.h_mem + self.h_rot
        self.blocks = nn.ModuleList(
            [
                CGMv2Layer(
                    width=width,
                    inner=inner,
                    layers=layers,
                    heads=self.heads,
                    depth=i,
                )
                for i in range(layers)
            ]
        )

    def state_bytes(self) -> int:
        per_layer = (self.total_heads * 256 + 3 * self.width) * 4
        return self.layers * per_layer

    def initial(self, batch: int, device: torch.device | str) -> StateCGMv2:
        dev = torch.device(device)
        L, H, W = self.layers, self.total_heads, self.width
        M_layer = make_dual_init_M(batch, self.h_mem, self.h_rot, torch.float32, dev)
        M0 = M_layer.unsqueeze(1).expand(batch, L, H, 16, 16).clone()
        return StateCGMv2(
            M=M0,
            conv_tail=torch.zeros((batch, L, 3, W), dtype=torch.float32, device=dev),
            step_in_chunk=0,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: StateCGMv2 | None = None,
        reset: torch.Tensor | None = None,
        *,
        mode: str = "triton",
        reference: bool = False,
    ) -> tuple[torch.Tensor, StateCGMv2]:
        if reference and mode == "triton":
            mode = "lab_ref"
        single = x.ndim == 2
        if single:
            x = x.unsqueeze(1)
        B, T, _ = x.shape
        if state is None:
            L, H, W = self.layers, self.total_heads, self.width
            M_layer = make_dual_init_M(B, self.h_mem, self.h_rot, torch.float32, x.device)
            M0 = M_layer.unsqueeze(1).expand(B, L, H, 16, 16).clone()
            tail0 = x.new_zeros((B, L, 3, W), dtype=torch.float32)
            s0 = 0
        else:
            M0, tail0, s0 = state

        if reset is None:
            reset_f = x.new_zeros((B, T), dtype=torch.float32)
            cut_mask = None
        else:
            rst = reset.unsqueeze(1) if single else reset
            reset_b = rst > 0.5 if rst.is_floating_point() else rst.bool()
            reset_f = reset_b.to(torch.float32)
            cut_mask = causal_conv_cut_mask(reset_b)

        nM, ntail = [], []
        for idx, block in enumerate(self.blocks):
            x, m_o, t_o = block(
                x, M0[:, idx], tail0[:, idx],
                s0, reset_f, cut_mask, mode=mode,
            )
            nM.append(m_o)
            ntail.append(t_o)

        new_state = StateCGMv2(
            M=torch.stack(nM, dim=1),
            conv_tail=torch.stack(ntail, dim=1),
            step_in_chunk=(s0 + T) % CHUNK_SIZE,
        )
        with torch.autocast(x.device.type, enabled=False):
            x = x * torch.rsqrt(1.0 + (x / 1024.0).square())
        return (x[:, 0] if single else x), new_state


class CGMv2PlusSWAAdapter(nn.Module):
    """Hybrid CGM-v2 + SWA(W=128) adapter matching GDN-NegEig+SWA (last of 4 layers is SWA)."""

    def __init__(self, config: Config, swa_period: int = 4, window: int = 128) -> None:
        super().__init__()
        self.width = config.width
        self.layers = config.depth
        self.heads = config.heads
        self.h_mem, self.h_rot = split_heads(self.heads)
        self.total_heads = self.h_mem + self.h_rot
        self.window = window
        self.blocks = nn.ModuleList(
            SWABlock(config, window=window)
            if (i % swa_period == swa_period - 1)
            else CGMv2Layer(config.width, config.inner, config.depth, config.heads, depth=i)
            for i in range(config.depth)
        )

    def state_bytes(self, context: int = 4096) -> int:
        total = 0
        w_ctx = min(context, self.window)
        for b in self.blocks:
            if isinstance(b, SWABlock):
                total += 2 * w_ctx * self.width * 2  # BF16 ring KV cache
            else:
                total += (b.total_heads * 256 + 3 * self.width) * 4
        return total

    def forward(self, x: torch.Tensor, reference: bool = False):
        B, T, _ = x.shape
        reset_f = x.new_zeros((B, T), dtype=torch.float32)
        for b in self.blocks:
            if isinstance(b, SWABlock):
                x = b(x, reference=reference)
            else:
                M0 = make_dual_init_M(B, b.h_mem, b.h_rot, torch.float32, x.device)
                t0 = x.new_zeros((B, 3, self.width), dtype=torch.float32)
                x, *_ = b(x, M0, t0, 0, reset_f, None, mode="lab_ref" if reference else "triton")
        with torch.autocast(x.device.type, enabled=False):
            x = x * torch.rsqrt(1.0 + (x / 1024.0).square())
        return x, ()


class CGMv2SeqModel(nn.Module):
    """Unified sequence classifier / LM wrapper matching exp3 AblatedSeqModel interface."""

    def __init__(
        self,
        vocab: int,
        outputs: int,
        width: int,
        inner: int,
        layers: int,
        heads: int,
    ) -> None:
        super().__init__()
        self.input = nn.Embedding(vocab, width)
        self.backbone = CGMv2Backbone(
            width=width,
            inner=inner,
            layers=layers,
            heads=heads,
        )
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.output = nn.Linear(width, outputs)

    def forward(self, tokens: torch.Tensor, select=None, mode: str = "triton") -> torch.Tensor:
        h, _ = self.backbone(self.input(tokens), mode=mode)
        if select is not None:
            h = h[select]
        return self.output(self.norm(h))
