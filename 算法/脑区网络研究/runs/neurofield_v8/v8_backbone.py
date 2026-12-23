"""NeuroField v8: switchless minimal unified sequence backbone.

Three state tensors only:
  StateV8(M, S, conv_tail)
Zero task switches, zero width-dependent precision branches.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from runs.neurofield_v7.cel_core import safe_l2_norm
from runs.neurofield_v7.triton_cel import (
    triton_rmsnorm_causal_conv4,
    triton_sinkhorn_8x8,
    triton_swiglu_act,
)
from .v8_kernels import URSM_DRIVE_DIM, pytorch_gdso_scan, pytorch_ursm_scan, triton_gdso_scan, triton_ursm_scan


class StateV8(NamedTuple):
    M: torch.Tensor          # [B, L, H_assoc, 16, 16] GDSO gauge-dissipative matrix state
    S: torch.Tensor          # [B, L, H_slot, 16, 17]  URSM state ([..., 0]=w, [..., 1:]=s)
    conv_tail: torch.Tensor  # [B, L, 3, width]        causal conv tail, oldest first


class TraceV8(NamedTuple):
    mode_probs: torch.Tensor  # [B, T, L, H_slot, 4] mean (PERMUTE, HOLD, PUSH, POP)


def causal_conv_cut_mask(reset: torch.Tensor) -> torch.Tensor:
    """Mark each historical tap crossed by a reset, oldest tap first."""
    cut = F.pad(reset, (2, 0))
    recent = cut[:, 2:]
    previous = recent | cut[:, 1:-1]
    return torch.stack((previous | cut[:, :-2], previous, recent), dim=-1)


def _sinkhorn_8x8_ref(logits: torch.Tensor, tau: float = 0.75, n_iters: int = 6) -> torch.Tensor:
    log_p = logits / tau
    for _ in range(n_iters):
        log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
        log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
    return torch.exp(log_p)


class NeuroFieldV8Layer(nn.Module):
    """Switchless block: CausalConv(k=4) -> [GDSO + URSM] -> SwiGLU."""

    def __init__(
        self,
        width: int,
        inner: int,
        layers: int,
        assoc_heads: int | None = None,
        slot_heads: int | None = None,
        d_h: int = 16,
        depth: int = 0,
    ) -> None:
        super().__init__()
        if d_h != 16:
            raise ValueError("NeuroFieldV8Layer requires d_h=16")
        self.width = width
        self.inner = inner
        self.layers = layers
        self.d_h = d_h
        self.assoc_heads = max(1, width // d_h) if assoc_heads is None else assoc_heads
        self.slot_heads = max(1, width // 128) if slot_heads is None else slot_heads
        self.depth = depth

        scale = 1.0 / math.sqrt(layers)
        self.conv_norm = nn.RMSNorm(width, eps=1e-6)
        self.conv_weight = nn.Parameter(torch.empty(width, 4))

        # 1. GDSO: polar-decomposed Spin(3)/SO(3) gauge rotation + Woodbury-Delta dissipation
        ah = self.assoc_heads
        adim = ah * d_h
        self.gdso_qkv = nn.Linear(width, 3 * adim, bias=False)
        self.q_bias = nn.Parameter(torch.empty(adim).normal_(std=0.1))
        self.k_bias = nn.Parameter(torch.empty(adim).normal_(std=0.1))
        self.gdso_frame = nn.Linear(width, 4 * ah, bias=True)
        self.gdso_gates = nn.Linear(width, 2 * ah, bias=True)
        self.gdso_W0 = nn.Parameter(torch.empty(ah, d_h, d_h).normal_(std=0.02))
        self.gdso_read_weight = nn.Parameter(torch.ones(ah, d_h))
        self.gdso_out_gate = nn.Linear(width, adim, bias=True)
        self.gdso_out = nn.Linear(adim, width, bias=False)

        # 2. URSM: unified 16-slot precision-weighted Sinkhorn permutation + pushdown stack
        sh = self.slot_heads
        # Per slot head: 32 (rank-2 Route-K) + 97 raw drive -> 96 scan drive
        self.ursm_proj_dim = 32 + 97
        self.ursm_in = nn.Linear(width, sh * self.ursm_proj_dim, bias=True)
        self.ursm_action_state = nn.Parameter(torch.empty(sh, 4, 16))
        self.ursm_pop_w1 = nn.Parameter(torch.empty(sh, 32, 32))
        self.ursm_pop_w2 = nn.Parameter(torch.empty(sh, 16, 32))
        self.ursm_mu0 = nn.Parameter(torch.empty(sh, 16, 16).normal_(std=0.02))
        self.ursm_norm = nn.RMSNorm(sh * 16, eps=1e-6)
        self.ursm_out = nn.Linear(sh * 16, width, bias=False)

        # 3. SwiGLU FFN
        self.ffn_norm = nn.RMSNorm(width, eps=1e-6)
        self.w_up = nn.Linear(width, 2 * inner, bias=False)
        self.w_down = nn.Linear(inner, width, bias=False)
        self.layer_scale = nn.Parameter(torch.full((width,), 0.35))

        self.register_buffer("route_diag", torch.eye(8, dtype=torch.float32), persistent=False)
        self.register_buffer("tau_route", torch.tensor(0.75, dtype=torch.float32), persistent=False)
        self.collect_trace = False
        self.last_mode_probs: torch.Tensor | None = None
        self._init_parameters(scale, layers, depth)

    def _init_parameters(self, scale: float, layers: int, depth: int) -> None:
        with torch.no_grad():
            self.conv_weight[:, :3].zero_()
            self.conv_weight[:, 3].fill_(1.0)

            ah = self.assoc_heads
            # Universal continuous log-scale spectrum: half-lives 2 -> 8192 across heads
            if ah == 1:
                half_lives = torch.tensor([2048.0])
            else:
                half_lives = torch.logspace(math.log10(2.0), math.log10(8192.0), ah)
            alpha_init = (-math.log(2.0) / half_lives).exp().clamp(1e-4, 1.0 - 1e-4).logit()
            self.gdso_gates.weight[:ah].mul_(0.1)
            self.gdso_gates.bias[:ah].copy_(alpha_init)
            self.gdso_gates.bias[ah:].fill_(-0.7)

            # Frame quaternion bias: active rotation on slowest polarized heads, identity on fast heads
            n_pol = min(2, ah)
            fb = self.gdso_frame.bias.view(ah, 4)
            fb.zero_()
            fb[:, 0].fill_(2.0)
            if depth == 0:
                fb[-n_pol:, 0].fill_(0.65)
            # Slowest polarized heads start with orthogonal frame W0 = 0.5*I_16 for immediate algebraic transport
            eye16 = torch.eye(16, dtype=torch.float32) * 0.5
            self.gdso_W0[-n_pol:].copy_(eye16.unsqueeze(0).expand(n_pol, -1, -1))

            self.gdso_out_gate.bias.fill_(0.5)
            readout_gain = min(1.0, (8.0 * self.inner / (5.0 * self.width)) ** 2)
            self.gdso_out.weight.mul_(0.30 * scale * readout_gain)

            # URSM parameter init
            for w in (self.ursm_action_state, self.ursm_pop_w1, self.ursm_pop_w2):
                lim = 1.0 / math.sqrt(w.shape[-1])
                nn.init.uniform_(w, -lim, lim)
            ub = self.ursm_in.bias.view(self.slot_heads, self.ursm_proj_dim)
            ub.zero_()
            # mode_base [32:36] -> balanced active probs across PERMUTE/HOLD/PUSH/POP
            ub[:, 32:36].copy_(torch.tensor([0.5, 0.5, -0.5, -0.5]))
            # lam [36:52] -> universal log-scale slot decay 0.50 -> 0.999
            lam_logits = torch.linspace(0.50, 0.999, 16).logit()
            ub[:, 36:52].copy_(lam_logits.unsqueeze(0).expand(self.slot_heads, -1))
            # gamma [52] -> selective write bias -1.5
            ub[:, 52].fill_(-1.5)
            # stack gates [77:81] -> high top retention ah=4.0
            ub[:, 77].fill_(4.0)
            # read logits [113:129] -> slot 0 top visibility + entity slots 1..7 + deep overflow 8..15
            read_bias = torch.tensor([1.5] + [0.0] * 7 + [-2.0] * 8, dtype=torch.float32)
            ub[:, 113:129].copy_(read_bias.unsqueeze(0).expand(self.slot_heads, -1))

            self.ursm_out.weight.mul_(0.5 * scale)
            self.w_down.weight.mul_(scale)

    def causal_conv(
        self,
        x: torch.Tensor,
        tail: torch.Tensor,
        cut_mask: torch.Tensor | None,
        use_triton: bool = True,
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

    def _prepare_ursm(self, raw_ursm: torch.Tensor, use_triton: bool) -> tuple[torch.Tensor, torch.Tensor]:
        # raw_ursm: [B, T, H_slot, 32 + 97] -> P_perm [B, T, H_slot, 8, 8], drive [B, T, H_slot, 96]
        rk_raw = raw_ursm[..., :32].unflatten(-1, (2, 16))
        k_from, k_to = rk_raw.split(8, dim=-1)  # each [B, T, H_slot, 2, 8]
        p_logits = torch.einsum("...ri,...rj->...ij", k_from, k_to) * (1.0 / math.sqrt(2.0))
        p_logits = p_logits + 0.5 * self.route_diag
        if use_triton and raw_ursm.is_cuda:
            P_perm = triton_sinkhorn_8x8(p_logits, tau_route=self.tau_route, n_iters=6)
        else:
            P_perm = _sinkhorn_8x8_ref(p_logits, tau=0.75, n_iters=6)

        mode_base = raw_ursm[..., 32:36]
        lam = torch.sigmoid(raw_ursm[..., 36:52])
        gamma = torch.sigmoid(raw_ursm[..., 52:53])
        p_write = torch.softmax(raw_ursm[..., 53:61], dim=-1)
        g_write = gamma * p_write
        v_write = raw_ursm[..., 61:77]
        gates = torch.sigmoid(raw_ursm[..., 77:81])
        push_in = raw_ursm[..., 81:97]
        hold_in = raw_ursm[..., 97:113]
        r_read = torch.softmax(raw_ursm[..., 113:129], dim=-1)
        drive = torch.cat((mode_base, lam, g_write, v_write, gates, push_in, hold_in, r_read), dim=-1)
        assert drive.shape[-1] == URSM_DRIVE_DIM
        return P_perm, drive

    def forward(
        self,
        x: torch.Tensor,
        M_init: torch.Tensor,
        S_init: torch.Tensor,
        tail: torch.Tensor,
        reset_f: torch.Tensor,
        cut_mask: torch.Tensor | None,
        trace: bool,
        reference: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        use_triton = not reference and x.is_cuda
        B, T, _ = x.shape
        ah, dh = self.assoc_heads, self.d_h
        adim = ah * dh

        local, norm_x, new_tail = self.causal_conv(x, tail, cut_mask, use_triton=use_triton)

        # Linear GEMMs stay in active autocast dtype (e.g. BF16 Tensor Cores when enabled)
        qkv_raw = self.gdso_qkv(local)
        frame_raw = self.gdso_frame(norm_x)
        gates_raw = self.gdso_gates(norm_x)
        out_gate_raw = self.gdso_out_gate(norm_x)
        ursm_raw = self.ursm_in(norm_x).unflatten(-1, (self.slot_heads, self.ursm_proj_dim))

        # Keep recurrent scans, normalizations, and Sinkhorn routing in FP32
        with torch.autocast(x.device.type, enabled=False):
            q_raw, k_raw, v_val = qkv_raw.float().split((adim, adim, adim), dim=-1)
            q_hat = safe_l2_norm((q_raw + self.q_bias.float()).unflatten(-1, (ah, dh)))
            k_hat = safe_l2_norm((k_raw + self.k_bias.float()).unflatten(-1, (ah, dh)))
            v_f = v_val.unflatten(-1, (ah, dh))

            u_raw = frame_raw.float().unflatten(-1, (ah, 4))
            u_norm = safe_l2_norm(u_raw)
            n_pol = min(2, ah)
            # Slowest n_pol heads use 5th-power quaternion polarization
            fast_u = u_norm[:, :, :-n_pol] if n_pol < ah else None
            pol_u = u_norm[:, :, -n_pol:]
            sc, ax = pol_u.split((1, 3), dim=-1)
            ax_sq = ax.square().sum(dim=-1, keepdim=True)
            pol_u = torch.cat((sc.pow(5), ax * (ax_sq * ax_sq)), dim=-1)
            u = pol_u if fast_u is None else torch.cat((fast_u, pol_u), dim=-2)

            a_raw, b_raw = gates_raw.float().chunk(2, dim=-1)
            alpha = torch.sigmoid(a_raw)
            beta = 2.0 * torch.sigmoid(b_raw)

            rst_f = reset_f.float()
            gdso_scan = triton_gdso_scan if use_triton else pytorch_gdso_scan
            y_gdso_raw, new_M = gdso_scan(
                k_hat, q_hat, v_f, u, alpha, beta, self.gdso_W0.float(), M_init.float(), rst_f,
            )
            y_norm = y_gdso_raw * torch.rsqrt(1.0 + y_gdso_raw.square().mean(dim=-1, keepdim=True))
            y_norm = y_norm * self.gdso_read_weight.float()
            gdso_comb = (y_norm * F.silu(out_gate_raw.float()).unflatten(-1, (ah, dh))).flatten(-2)

            # URSM scan
            P_perm, drive = self._prepare_ursm(ursm_raw.float(), use_triton=use_triton)
            init_w = S_init.float()[..., 0]
            init_s = S_init.float()[..., 1:]
            ursm_scan = triton_ursm_scan if use_triton else pytorch_ursm_scan
            collect = trace or self.collect_trace
            y_ursm, end_w, end_s, probs = ursm_scan(
                P_perm, drive,
                self.ursm_action_state.float(),
                self.ursm_pop_w1.float(),
                self.ursm_pop_w2.float(),
                self.ursm_mu0.float(),
                init_w, init_s, rst_f, collect_probs=collect,
            )
            new_S = torch.cat((end_w.unsqueeze(-1), end_s), dim=-1)
            if self.collect_trace and probs is not None:
                self.last_mode_probs = probs.detach().mean(dim=(0, 1)) if T else None
            ursm_flat = self.ursm_norm(y_ursm.flatten(-2))

        delta_gdso = self.gdso_out(gdso_comb.to(x.dtype))
        delta_ursm = self.ursm_out(ursm_flat.to(x.dtype))
        x = x + delta_gdso.to(x.dtype) + delta_ursm.to(x.dtype)

        norm_ff = F.rms_norm(x.float(), (x.shape[-1],), self.ffn_norm.weight.float(), 1e-6).to(x.dtype)
        up_proj = self.w_up(norm_ff)
        if use_triton:
            act_ff = triton_swiglu_act(up_proj)
        else:
            gate, val = up_proj.chunk(2, dim=-1)
            act_ff = F.silu(gate) * val
        x = x + self.layer_scale.to(x.dtype) * self.w_down(act_ff)

        return x, new_M, new_S, new_tail, probs


class NeuroFieldV8Backbone(nn.Module):
    """Switchless multi-layer NeuroField v8 backbone with 3-tensor streaming state."""

    def __init__(
        self,
        width: int,
        inner: int,
        layers: int = 4,
        assoc_heads: int | None = None,
        slot_heads: int | None = None,
        d_h: int = 16,
    ) -> None:
        super().__init__()
        if min(width, inner, layers, d_h) < 1:
            raise ValueError("All backbone dimensions must be positive")
        self.width = width
        self.inner = inner
        self.layers = layers
        self.d_h = d_h
        self.assoc_heads = max(1, width // d_h) if assoc_heads is None else assoc_heads
        self.slot_heads = max(1, width // 128) if slot_heads is None else slot_heads
        self.blocks = nn.ModuleList(
            [
                NeuroFieldV8Layer(
                    width=width,
                    inner=inner,
                    layers=layers,
                    assoc_heads=self.assoc_heads,
                    slot_heads=self.slot_heads,
                    d_h=d_h,
                    depth=depth,
                )
                for depth in range(layers)
            ]
        )

    def initial(self, batch: int, device: torch.device | str) -> StateV8:
        dev = torch.device(device)
        M = torch.stack([b.gdso_W0 for b in self.blocks], dim=0).unsqueeze(0).expand(batch, -1, -1, -1, -1).clone()
        S = torch.zeros((batch, self.layers, self.slot_heads, 16, 17), dtype=torch.float32, device=dev)
        conv_tail = torch.zeros((batch, self.layers, 3, self.width), dtype=torch.float32, device=dev)
        return StateV8(M=M, S=S, conv_tail=conv_tail)

    def forward(
        self,
        x: torch.Tensor,
        state: StateV8 | None = None,
        reset: torch.Tensor | None = None,
        *,
        trace: bool = False,
        reference: bool = False,
    ) -> tuple[torch.Tensor, StateV8, TraceV8 | None]:
        single = x.ndim == 2
        if single:
            x = x.unsqueeze(1)
        B, T, _ = x.shape

        if state is None:
            M0 = torch.stack([b.gdso_W0 for b in self.blocks], dim=0).unsqueeze(0).expand(B, -1, -1, -1, -1)
            S0 = x.new_zeros((B, self.layers, self.slot_heads, 16, 17), dtype=torch.float32)
            tail0 = x.new_zeros((B, self.layers, 3, self.width), dtype=torch.float32)
        else:
            M0, S0, tail0 = state

        if reset is None:
            reset_f = x.new_zeros((B, T), dtype=torch.float32)
            cut_mask = None
        else:
            rst = reset.unsqueeze(1) if single else reset
            reset_b = rst > 0.5 if rst.is_floating_point() else rst.bool()
            reset_f = reset_b.to(torch.float32)
            cut_mask = causal_conv_cut_mask(reset_b)

        next_M, next_S, next_tail, probs_list = [], [], [], []
        for idx, block in enumerate(self.blocks):
            x, m_out, s_out, t_out, probs = block(
                x,
                M_init=M0[:, idx],
                S_init=S0[:, idx],
                tail=tail0[:, idx],
                reset_f=reset_f,
                cut_mask=cut_mask,
                trace=trace,
                reference=reference,
            )
            next_M.append(m_out)
            next_S.append(s_out)
            next_tail.append(t_out)
            if trace and probs is not None:
                probs_list.append(probs)

        new_state = StateV8(
            M=torch.stack(next_M, dim=1),
            S=torch.stack(next_S, dim=1),
            conv_tail=torch.stack(next_tail, dim=1),
        )
        out_trace = TraceV8(mode_probs=torch.stack(probs_list, dim=2)) if trace else None
        return (x[:, 0] if single else x), new_state, out_trace
