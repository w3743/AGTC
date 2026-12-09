"""General-purpose streaming backbone built around NeuroField v7.5.

Combines:
1. Co-Moving Evidence Lattice (CEL + Route-K, J=8, b_a=2) paired with an un-decayed
   L1-simplex self-cleaning co-moving frame G_t tracking exact permutation compositions.
2. Continuous prior-centered Woodbury-Delta associative evidence heads (d_h=16) with
   independent reset-aware SiLU QKV ShortConv, head-wise RMSNorm readout, multiplicative
   SiLU output gating, and configurable decay initialization.
3. Optional SoftStack heads operating on continuous hidden vectors.
"""

from __future__ import annotations

from contextlib import nullcontext
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .cel_core import CELLayer, safe_l2_norm
from .triton_cel import (
    pytorch_assoc_evidence_scan,
    pytorch_rotor_frame_scan,
    pytorch_soft_stack_scan,
    triton_assoc_evidence_scan,
    triton_assoc_post_gate,
    triton_assoc_prep_w0,
    triton_rmsnorm_causal_conv4,
    triton_rotor_frame_scan,
    triton_rotor_prep,
    triton_rotor_readout,
    triton_soft_stack_scan,
    triton_swiglu_act,
)


# Keep the narrow Parity geometry on its established recurrent projection precision.
_MIN_BF16_FUSION_WIDTH = 64


def _cuda_bf16_autocast(x: torch.Tensor, use_triton: bool, reference: bool) -> bool:
    return (
        not reference and use_triton and x.is_cuda
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    )


class StateV7(NamedTuple):
    C: torch.Tensor          # [B, L, H_cel, 8, A, b_a, b_a]
    E: torch.Tensor          # [B, L, H_cel, 8, A, m_a, b_a]
    G: torch.Tensor          # [B, L, frame_heads, 4] (Spin(3) unit rotor)
    M_assoc: torch.Tensor    # [B, L, H_assoc, d_h, d_h]
    conv_tail: torch.Tensor  # [B, L, 3, width], oldest first


class StateV7WithStack(NamedTuple):
    C: torch.Tensor
    E: torch.Tensor
    G: torch.Tensor
    M_assoc: torch.Tensor
    conv_tail: torch.Tensor
    S_stack: torch.Tensor    # [B, L, H_s, channel=16, slot=16], top first


class TraceV7(NamedTuple):
    g_mean: torch.Tensor     # [B, T, L] mean write-gate activity
    u_mean: torch.Tensor     # [B, T, L] mean normalized prior fallback (1 - tilde_gamma)
    route_ent: torch.Tensor  # [B, T, L] mean Birkhoff route softness P*(1-P)


def causal_conv_cut_mask(reset: torch.Tensor) -> torch.Tensor:
    """Mark each historical tap crossed by a reset, oldest tap first."""
    cut = F.pad(reset, (2, 0))
    recent = cut[:, 2:]
    previous = recent | cut[:, 1:-1]
    return torch.stack((previous | cut[:, :-2], previous, recent), dim=-1)


class SoftStackBranch(nn.Module):
    """Project continuous inputs to a bank of differentiable stack heads."""

    def __init__(self, width: int, stack_heads: int) -> None:
        super().__init__()
        if stack_heads < 1:
            raise ValueError("stack_heads must be positive")
        self.heads = stack_heads
        self.drive = nn.Linear(width, stack_heads * 39)
        self.action_state = nn.Parameter(torch.empty(stack_heads, 3, 16))
        self.pop_first = nn.Parameter(torch.empty(stack_heads, 32, 32))
        self.pop_second = nn.Parameter(torch.empty(stack_heads, 16, 32))
        for weight in (self.action_state, self.pop_first, self.pop_second):
            limit = 1.0 / math.sqrt(weight.shape[-1])
            nn.init.uniform_(weight, -limit, limit)
        with torch.no_grad():
            bias = self.drive.bias.view(stack_heads, 39)
            bias[:, :3].zero_()
            bias[:, 3].fill_(4.0)
        self.norm = nn.RMSNorm(stack_heads * 16, eps=1e-6)
        self.out = nn.Linear(stack_heads * 16, width, bias=False)
        self.collect = False
        self.last_summary: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        initial: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        *,
        reference: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scan = pytorch_soft_stack_scan if reference or not x.is_cuda else triton_soft_stack_scan
        with torch.autocast(x.device.type, enabled=False):
            drive = self.drive(x.float()).unflatten(-1, (self.heads, 39))
            if initial is None:
                initial = drive.new_zeros((x.shape[0], self.heads, 16, 16))
            top, state, probs = scan(
                drive, self.action_state, self.pop_first, self.pop_second,
                initial.float(), reset_mask, collect_probs=self.collect,
            )
            if probs is not None:
                self.last_summary = probs.detach().mean(dim=(0, 1)) if x.shape[1] else None
            return self.out(self.norm(top.flatten(-2))), state


class NeuroFieldV7Layer(nn.Module):
    """Residual CausalConv(k=4) -> [CEL + Frame G_t + Woodbury-Delta] -> SwiGLU block."""

    def __init__(
        self,
        width: int,
        inner: int,
        layers: int,
        heads: int = 1,
        assoc_heads: int | None = None,
        d_h: int = 16,
        a_lanes: int = 2,
        b_a: int = 2,
        m_a: int = 4,
        k_props: int = 1,
        route: str = "K",
        mode: str = "S",
        tau: float = 0.25,
        c_a: float = 4.0,
        tau_route: float = 0.75,
        tau_gate: float = 1.0,
        sinkhorn_iters: int = 6,
        eta_init_bias: float = -1.5,
        depth: int = 0,
        use_surprise_gate: bool = False,
        surprise_init: float = 0.25,
        surprise_mode: str = "relative",
        use_soft_stack: bool = False,
        stack_heads: int = 2,
        cel_decay_range: tuple[float, float] = (0.50, 0.95),
        assoc_max_half_life: float = 256.0,
    ) -> None:
        super().__init__()
        self.width = width
        self.inner = inner
        self.layers = layers
        self.heads = heads
        self.assoc_heads = max(1, width // d_h) if assoc_heads is None else assoc_heads
        self.d_h = d_h
        self.use_soft_stack = use_soft_stack

        scale = 1.0 / math.sqrt(layers)
        self.conv_norm = nn.RMSNorm(width, eps=1e-6)
        self.conv_weight = nn.Parameter(torch.empty(width, 4))

        # Branch 1: Co-Moving Evidence Lattice + Self-Cleaning Co-Moving Frame G_t
        self.cel = CELLayer(
            d_model=width,
            n_heads=heads,
            j_slots=8,
            a_lanes=a_lanes,
            b_a=b_a,
            m_a=m_a,
            k_props=k_props,
            tau=tau,
            c_a=c_a,
            mode=mode,
            route=route,
            eta_init_bias=eta_init_bias,
            multi_scale_decay=True,
            decay_range=cel_decay_range,
            sinkhorn_iters=sinkhorn_iters,
            init_tau_route=tau_route,
            init_tau_gate=tau_gate,
            slot_compete_write=True,
            use_state_anchor=False,
            learnable_tau=True,
            route_diag_bias=(0.25, 1.0),
            asymmetric_read_bias=True,
            polarize_route=False,
            route_residual_gate=False,
            use_surprise_gate=use_surprise_gate,
            surprise_init=surprise_init,
            surprise_mode=surprise_mode,
        )
        self.compute_local_w0_loss = False
        self.last_local_w0_loss: torch.Tensor | None = None
        self.frame_heads = 4
        self.frame_in = nn.Linear(width, self.frame_heads * 4, bias=False)
        self.frame_bias = nn.Parameter(torch.zeros(self.frame_heads, 4))
        depth_span = min(1.0, max(1, layers - 1) / 3.0)
        self.rotor_residual_scale = depth_span ** 6
        spin_gain = 0.40 * min(1.0, inner / width)
        gamma_init = torch.full((self.frame_heads,), spin_gain * (0.1 if depth > 0 else 0.5))
        if depth == 0:
            gamma_init[: min(2, self.frame_heads)].fill_(spin_gain)
        self.gamma_frame = nn.Parameter(gamma_init)
        self.rotor_proj = nn.Parameter(torch.empty(self.frame_heads, 16, self.d_h).normal_(std=0.25))
        if self.assoc_heads != self.frame_heads:
            self.rotor_mix = nn.Parameter(torch.zeros(self.frame_heads, self.assoc_heads))
        else:
            self.rotor_mix = None
        self.register_buffer("rotor_eye", torch.eye(4, dtype=torch.float32) * 0.25, persistent=False)

        # Branch 2: Continuous prior-centered Woodbury-Delta evidence heads
        adim = self.assoc_heads * self.d_h
        self.assoc_qkv = nn.Linear(width, 3 * adim, bias=False)
        self.q_bias = nn.Parameter(torch.empty(adim).normal_(std=0.1))
        self.k_bias = nn.Parameter(torch.empty(adim).normal_(std=0.1))
        self.assoc_gates = nn.Linear(width, 2 * self.assoc_heads, bias=True)
        max_half_life = float(assoc_max_half_life)
        half_lives = (
            torch.tensor([min(32.0, max_half_life)])
            if self.assoc_heads == 1
            else torch.logspace(math.log10(2.0), math.log10(max_half_life), self.assoc_heads)
        )
        self.assoc_W0 = nn.Parameter(torch.empty(self.assoc_heads, self.d_h, self.d_h).normal_(std=0.02))
        self.assoc_read_weight = nn.Parameter(torch.ones(self.assoc_heads, self.d_h))
        self.assoc_out_gate = nn.Linear(width, adim, bias=True)
        self.assoc_out = nn.Linear(adim, width, bias=False)

        # SwiGLU FFN
        self.ffn_norm = nn.RMSNorm(width, eps=1e-6)
        self.w_up = nn.Linear(width, 2 * inner, bias=False)
        self.w_down = nn.Linear(inner, width, bias=False)
        self.layer_scale = nn.Parameter(torch.full((width,), 0.35))

        with torch.no_grad():
            self.conv_weight[:, :3].zero_()
            self.conv_weight[:, 3].fill_(1.0)
            self.assoc_gates.weight[: self.assoc_heads].mul_(0.1)
            self.assoc_gates.bias[: self.assoc_heads].copy_(
                (-math.log(2.0) / half_lives).exp().clamp(1e-4, 1.0 - 1e-4).logit()
            )
            self.assoc_gates.bias[self.assoc_heads :].fill_(-0.7)
            self.assoc_out_gate.bias.fill_(0.5)
            readout_gain = min(1.0, (8.0 * inner / (5.0 * width)) ** 2)
            self.cel.W_O.weight.mul_(0.25 * scale * readout_gain)
            self.frame_bias[:, 0].fill_(2.0 if depth > 0 else 0.25)
            if depth == 0:
                self.frame_bias[: min(2, self.frame_heads), 0].fill_(0.65)
            if self.rotor_mix is not None:
                n_direct = min(self.frame_heads, self.assoc_heads)
                for h in range(n_direct):
                    self.rotor_mix[h, h] = 1.0
                if self.frame_heads > n_direct:
                    self.rotor_mix[n_direct:, :] = 1.0 / math.sqrt(self.assoc_heads)
            self.assoc_out.weight.mul_(0.25 * scale * readout_gain)
            self.w_down.weight.mul_(scale)

        self.soft_stack = SoftStackBranch(width, stack_heads) if use_soft_stack else None

    def causal_conv(
        self, x: torch.Tensor, tail: torch.Tensor, cut_mask: torch.Tensor | None, use_triton: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if use_triton and x.is_cuda and cut_mask is None and x.shape[1] >= 4:
            return triton_rmsnorm_causal_conv4(x, self.conv_norm.weight, self.conv_weight, tail, eps=1e-6)
        dtype = x.dtype
        x = x.float()
        norm_x = F.rms_norm(x, (x.shape[-1],), self.conv_norm.weight.float(), 1e-6)
        tape = torch.cat((tail.float(), norm_x), dim=1)
        window = tape.unfold(1, 4, 1)  # [B, T, W, 4]
        new_tail = tape[:, -3:]
        if cut_mask is not None:
            window = window.masked_fill(F.pad(cut_mask, (0, 1)).unsqueeze(-2), 0.0)
            new_tail = new_tail.masked_fill(F.pad(cut_mask[:, -1, 1:], (0, 1)).unsqueeze(-1), 0.0)
        local = (window * self.conv_weight.to(window.dtype)).sum(-1)
        return local.to(dtype), norm_x.to(dtype), new_tail

    def forward(
        self,
        x: torch.Tensor,
        C: torch.Tensor,
        E: torch.Tensor,
        G: torch.Tensor,
        M_assoc: torch.Tensor,
        tail: torch.Tensor,
        reset_f: torch.Tensor,
        cut_mask: torch.Tensor | None,
        trace: bool,
        reference: bool,
        slow_prior_only: bool = False,
        use_triton: bool = True,
        S_stack: torch.Tensor | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, TraceV7 | None]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, TraceV7 | None, torch.Tensor]
    ):
        use_ref = reference or not use_triton or not x.is_cuda
        amp = _cuda_bf16_autocast(x, use_triton, reference)
        mixed = amp and self.width >= _MIN_BF16_FUSION_WIDTH
        x = x.to(torch.get_autocast_dtype("cuda") if mixed else torch.float32)
        local, norm_x, new_tail = self.causal_conv(x, tail, cut_mask, use_triton=not use_ref)
        B, T, _ = x.shape
        ah, dh = self.assoc_heads, self.d_h
        adim = ah * dh

        loss_enabled = self.compute_local_w0_loss
        self.last_local_w0_loss = None
        if not use_ref:
            rst_f = reset_f.float()
            with nullcontext() if mixed else torch.autocast(x.device.type, enabled=False):
                qkv_raw = self.assoc_qkv(local)
                out_gate_raw = self.assoc_out_gate(norm_x)
                delta_cel, (new_C, new_E), aux = self.cel(
                    local,
                    state=(C.float(), E.float()),
                    reset_mask=rst_f,
                    return_aux=trace,
                    use_triton=True,
                    return_p_soft=False,
                    compute_aux_stats=trace,
                    slow_prior_only=slow_prior_only,
                    compute_local_w0_loss=loss_enabled,
                )

            # Keep rotor, decay gates, and evidence accumulation in FP32.
            with torch.autocast(x.device.type, enabled=False):
                q_hat, k_hat, v_err, y_prior = triton_assoc_prep_w0(qkv_raw, self.q_bias, self.k_bias, self.assoc_W0)
                if slow_prior_only:
                    new_G = G.float()
                    new_M = M_assoc.float()
                    y_res = torch.zeros_like(y_prior)
                    rotor_read = None
                else:
                    nx_f = norm_x.float()
                    dq_raw = self.frame_in(nx_f)
                    ab_raw = self.assoc_gates(nx_f)
                    dq = triton_rotor_prep(dq_raw, self.frame_bias, n_pol=min(2, self.frame_heads))
                    G_seq, new_G = triton_rotor_frame_scan(dq, G.float(), rst_f)
                    rotor_head = triton_rotor_readout(G_seq, self.rotor_proj, self.gamma_frame, float(self.rotor_residual_scale))
                    rotor_read = (
                        rotor_head
                        if self.rotor_mix is None
                        else torch.einsum("bthd,ha->btad", rotor_head, self.rotor_mix)
                    )
                    a_raw, b_raw = ab_raw.chunk(2, dim=-1)
                    alpha = torch.sigmoid(a_raw)
                    beta = 2.0 * torch.sigmoid(b_raw)
                    y_res, new_M = triton_assoc_evidence_scan(k_hat=k_hat, q_hat=q_hat, v_err=v_err, alpha=alpha, beta=beta, M_init=M_assoc.float(), reset=rst_f)
                combined_flat = triton_assoc_post_gate(y_prior, y_res, self.assoc_read_weight, out_gate_raw, rotor_read)
            with nullcontext() if mixed else torch.autocast(x.device.type, enabled=False):
                delta_assoc = self.assoc_out(combined_flat)
            x = x + delta_cel.to(x.dtype) + delta_assoc.to(x.dtype)
        else:
            with torch.autocast(x.device.type, enabled=False):
                loc_f = local.float()
                nx_f = norm_x.float()
                delta_cel, (new_C, new_E), aux = self.cel(
                    loc_f,
                    state=(C.float(), E.float()),
                    reset_mask=reset_f.float(),
                    return_aux=trace,
                    use_triton=False,
                    return_p_soft=False,
                    compute_aux_stats=trace,
                    slow_prior_only=slow_prior_only,
                    compute_local_w0_loss=loss_enabled,
                )
                q_raw, k_raw, v_raw = self.assoc_qkv(loc_f).split((adim, adim, adim), dim=-1)
                q_hat = safe_l2_norm((q_raw + self.q_bias).unflatten(-1, (ah, dh)))
                if loss_enabled or not slow_prior_only:
                    k_hat = safe_l2_norm((k_raw + self.k_bias).unflatten(-1, (ah, dh)))
                    v = v_raw.unflatten(-1, (ah, dh))
                    w0_k = torch.einsum("hmn,bthn->bthm", self.assoc_W0, k_hat)
                    v_err = v - w0_k
                if slow_prior_only:
                    new_G = G.float()
                    new_M = M_assoc.float()
                    y_res = torch.zeros((B, T, ah, dh), dtype=torch.float32, device=loc_f.device)
                    rotor_read = 0.0
                else:
                    dq_raw = self.frame_in(nx_f).unflatten(-1, (self.frame_heads, 4))
                    inc = safe_l2_norm(dq_raw + self.frame_bias)
                    n_pol = min(2, self.frame_heads)
                    pol = inc[:, :, :n_pol]
                    sc, ax = pol.split((1, 3), dim=-1)
                    ax_sq = ax.square().sum(dim=-1, keepdim=True)
                    pol = torch.cat((sc.pow(5), ax * (ax_sq * ax_sq)), dim=-1)
                    dq = pol if n_pol == self.frame_heads else torch.cat((pol, inc[:, :, n_pol:]), dim=-2)
                    G_seq, new_G = pytorch_rotor_frame_scan(dq, G.float(), reset_f.float())
                    rotor_outer = (G_seq.unsqueeze(-1) * G_seq.unsqueeze(-2) - self.rotor_eye).flatten(-2)
                    rotor_head = (
                        torch.einsum("bths,hsd->bthd", rotor_outer, self.rotor_proj)
                        * (self.rotor_residual_scale * self.gamma_frame).view(1, 1, self.frame_heads, 1)
                    )
                    rotor_read = (
                        rotor_head
                        if self.rotor_mix is None
                        else torch.einsum("bthd,ha->btad", rotor_head, self.rotor_mix)
                    )
                    a_raw, b_raw = self.assoc_gates(nx_f).chunk(2, dim=-1)
                    alpha = torch.sigmoid(a_raw)
                    beta = 2.0 * torch.sigmoid(b_raw)
                    y_res, new_M = pytorch_assoc_evidence_scan(k_hat, q_hat, v_err, alpha, beta, M_assoc.float(), reset_f.float())
                y_assoc = torch.einsum("hmn,bthn->bthm", self.assoc_W0, q_hat) + y_res
                y_normed = (
                    y_assoc * torch.rsqrt(1.0 + y_assoc.square().mean(dim=-1, keepdim=True)) * self.assoc_read_weight
                )
                out_gate = F.silu(self.assoc_out_gate(nx_f)).unflatten(-1, (ah, dh))
                combined = y_normed * out_gate + rotor_read
                delta_assoc = self.assoc_out(combined.flatten(-2))

                delta_total = delta_cel + delta_assoc
            x = x + delta_total.to(x.dtype)

        if loss_enabled:
            with torch.autocast(x.device.type, enabled=False):
                with torch.no_grad():
                    v_assoc_det = v_err + torch.einsum("hmn,bthn->bthm", self.assoc_W0, k_hat)
                prediction = torch.einsum("hmn,bthn->bthm", self.assoc_W0, k_hat.detach())
                assoc_loss = (v_assoc_det - prediction).square().mean()
            self.last_local_w0_loss = aux["local_w0_loss"] + assoc_loss

        if self.soft_stack is not None:
            stack_delta, S_stack = self.soft_stack(norm_x, S_stack, reset_f, reference=use_ref)
            x = x + stack_delta.to(x.dtype)

        with torch.autocast(x.device.type, enabled=False):
            norm_ff = F.rms_norm(x, (x.shape[-1],), self.ffn_norm.weight.to(x.dtype), 1e-6)
        with nullcontext() if amp else torch.autocast(x.device.type, enabled=False):
            up_proj = self.w_up(norm_ff)
            if not use_ref:
                act_ff = triton_swiglu_act(up_proj)
            else:
                gate, val = up_proj.chunk(2, dim=-1)
                act_ff = F.silu(gate) * val
            x = x + self.layer_scale.to(x.dtype) * self.w_down(act_ff)

        audit = None
        if trace:
            g_mean = aux["g_mask"].mean(dim=(-4, -3, -2, -1))
            tg_weighted = (aux["r_read"].unsqueeze(-1) * aux["tilde_gamma"]).sum(dim=-2).mean(dim=(-3, -2, -1))
            u_mean = 1.0 - tg_weighted
            if self.cel.route in ("K", "S", "KS"):
                p_tr = self.cel._route_probabilities(aux["z_route"], aux.get("r_gate"), self.cel._get_tau_route())
                route_ent = (p_tr * (1.0 - p_tr)).mean(dim=(-3, -2, -1))
            else:
                route_ent = torch.zeros_like(g_mean)
            audit = TraceV7(g_mean, u_mean, route_ent)

        if S_stack is not None and self.soft_stack is not None:
            return x, new_C, new_E, new_G, new_M, new_tail, audit, S_stack
        return x, new_C, new_E, new_G, new_M, new_tail, audit


class NeuroFieldV7Backbone(nn.Module):
    """Multi-layer NeuroField v7.50 backbone with fixed-size streaming state."""

    def __init__(
        self,
        width: int,
        inner: int,
        layers: int = 4,
        heads: int = 1,
        assoc_heads: int | None = None,
        d_h: int = 16,
        a_lanes: int = 2,
        b_a: int = 2,
        m_a: int = 4,
        k_props: int = 1,
        route: str = "K",
        mode: str = "S",
        tau: float = 0.25,
        c_a: float = 4.0,
        tau_route: float = 0.75,
        tau_gate: float = 1.0,
        sinkhorn_iters: int = 6,
        eta_init_bias: float = -1.5,
        depth: int = 0,
        use_surprise_gate: bool = False,
        surprise_init: float = 0.25,
        surprise_mode: str = "relative",
        use_soft_stack: bool = False,
        stack_heads: int = 2,
        cel_decay_range: tuple[float, float] = (0.50, 0.95),
        assoc_max_half_life: float = 256.0,
    ) -> None:
        super().__init__()
        if min(width, inner, layers, heads, a_lanes, b_a, m_a, d_h) < 1:
            raise ValueError("All backbone dimensions must be positive")
        self.width = width
        self.inner = inner
        self.layers = layers
        self.heads = heads
        self.assoc_heads = max(1, width // d_h) if assoc_heads is None else assoc_heads
        self.d_h = d_h
        self.a_lanes = a_lanes
        self.b_a = b_a
        self.m_a = m_a
        self.k_props = k_props
        self.frame_heads = 4
        self.use_soft_stack = use_soft_stack
        self.stack_heads = stack_heads
        self.blocks = nn.ModuleList(
            [
                NeuroFieldV7Layer(
                    width=width,
                    inner=inner,
                    layers=layers,
                    heads=heads,
                    assoc_heads=self.assoc_heads,
                    d_h=d_h,
                    a_lanes=a_lanes,
                    b_a=b_a,
                    m_a=m_a,
                    k_props=k_props,
                    route=route,
                    mode=mode,
                    tau=tau,
                    c_a=c_a,
                    tau_route=tau_route,
                    tau_gate=tau_gate,
                    sinkhorn_iters=sinkhorn_iters,
                    eta_init_bias=eta_init_bias,
                    depth=depth,
                    use_surprise_gate=use_surprise_gate,
                    surprise_init=surprise_init,
                    surprise_mode=surprise_mode,
                    use_soft_stack=use_soft_stack,
                    stack_heads=stack_heads,
                    cel_decay_range=cel_decay_range,
                    assoc_max_half_life=assoc_max_half_life,
                )
                for depth in range(layers)
            ]
        )

    def set_local_w0_loss(self, enabled: bool) -> None:
        """Enable the local prior loss for subsequent forwards."""
        for block in self.blocks:
            block.compute_local_w0_loss = bool(enabled)
            block.last_local_w0_loss = None

    def collect_local_w0_loss(self) -> torch.Tensor:
        """Sum the branch losses from each block's latest forward."""
        losses = [block.last_local_w0_loss for block in self.blocks if block.last_local_w0_loss is not None]
        return torch.stack(losses).sum() if losses else self.blocks[0].conv_weight.new_zeros(())

    def set_stack_action_summary(self, enabled: bool) -> None:
        """Collect per-head mean action probabilities on subsequent forwards."""
        for block in self.blocks:
            if block.soft_stack is not None:
                block.soft_stack.collect = bool(enabled)
                block.soft_stack.last_summary = None

    def stack_action_summary(self) -> torch.Tensor | None:
        """Return the latest detached [L, H_s, 3] means in hold/push/pop order."""
        summaries = [
            block.soft_stack.last_summary for block in self.blocks
            if block.soft_stack is not None and block.soft_stack.last_summary is not None
        ]
        return torch.stack(summaries) if summaries else None

    def initial(self, batch: int, device: torch.device | str) -> StateV7 | StateV7WithStack:
        q0 = torch.zeros((batch, self.layers, self.frame_heads, 4), device=device, dtype=torch.float32)
        q0[..., 0] = 1.0
        state = StateV7(
            C=torch.zeros((batch, self.layers, self.heads, 8, self.a_lanes, self.b_a, self.b_a), device=device, dtype=torch.float32),
            E=torch.zeros((batch, self.layers, self.heads, 8, self.a_lanes, self.m_a, self.b_a), device=device, dtype=torch.float32),
            G=q0,
            M_assoc=torch.zeros((batch, self.layers, self.assoc_heads, self.d_h, self.d_h), device=device, dtype=torch.float32),
            conv_tail=torch.zeros((batch, self.layers, 3, self.width), device=device, dtype=torch.float32),
        )
        if self.use_soft_stack:
            stack = torch.zeros(
                (batch, self.layers, self.stack_heads, 16, 16), device=device, dtype=torch.float32,
            )
            return StateV7WithStack(*state, stack)
        return state

    def state_bytes_per_layer(self) -> int:
        c_bytes = self.heads * 8 * self.a_lanes * self.b_a * self.b_a * 4
        e_bytes = self.heads * 8 * self.a_lanes * self.m_a * self.b_a * 4
        g_bytes = self.frame_heads * 4 * 4
        m_bytes = self.assoc_heads * self.d_h * self.d_h * 4
        t_bytes = 3 * self.width * 4
        s_bytes = self.stack_heads * 16 * 16 * 4 if self.use_soft_stack else 0
        return int(c_bytes + e_bytes + g_bytes + m_bytes + t_bytes + s_bytes)

    def forward(
        self,
        x: torch.Tensor,
        state: StateV7 | StateV7WithStack | tuple[torch.Tensor, ...] | None = None,
        reset: torch.Tensor | None = None,
        trace: bool = False,
        reference: bool = False,
        online_adapt: bool = False,
        slow_prior_only: bool = False,
        use_triton: bool = True,
    ) -> tuple[torch.Tensor, StateV7 | StateV7WithStack, TraceV7 | None]:
        del online_adapt
        tick = x.ndim == 2
        mixed = self.width >= _MIN_BF16_FUSION_WIDTH and _cuda_bf16_autocast(x, use_triton, reference)
        dtype = torch.get_autocast_dtype("cuda") if mixed else torch.float32
        x = (x.unsqueeze(1) if tick else x).to(dtype)
        batch, steps, _ = x.shape
        if state is None:
            state = self.initial(batch, x.device)
        elif self.use_soft_stack:
            if not isinstance(state, StateV7WithStack):
                state = StateV7WithStack(*state)
        elif not isinstance(state, StateV7):
            state = StateV7(*state)

        if steps == 0:
            for block in self.blocks:
                block.last_local_w0_loss = None
                if block.soft_stack is not None:
                    block.soft_stack.last_summary = None
            audit = (
                TraceV7(
                    x.new_empty((batch, 0, self.layers)),
                    x.new_empty((batch, 0, self.layers)),
                    x.new_empty((batch, 0, self.layers)),
                )
                if trace
                else None
            )
            return (x[:, 0] if tick else x), state, audit

        if reset is None:
            reset_b = torch.zeros((batch, steps), device=x.device, dtype=torch.bool)
            cut_mask = None
        else:
            reset_b = reset.to(device=x.device, dtype=torch.bool)
            if reset_b.shape == (batch,):
                reset_b = F.pad(reset_b[:, None], (0, steps - 1))
            if reset_b.shape != (batch, steps):
                raise ValueError(f"Expected reset shape {(batch, steps)} or {(batch,)}, got {tuple(reset_b.shape)}")
            cut_mask = causal_conv_cut_mask(reset_b)
        reset_f = reset_b.to(torch.float32)

        c_list, e_list, g_list, m_list, tail_list, stack_list, traces = [], [], [], [], [], [], []
        stack = state.S_stack if isinstance(state, StateV7WithStack) else None
        for idx, block in enumerate(self.blocks):
            x, c_out, e_out, g_out, m_out, tail_out, audit, *stack_out = block(
                x,
                state.C[:, idx],
                state.E[:, idx],
                state.G[:, idx],
                state.M_assoc[:, idx],
                state.conv_tail[:, idx],
                reset_f,
                cut_mask,
                trace=trace,
                reference=reference,
                slow_prior_only=slow_prior_only,
                use_triton=use_triton,
                S_stack=stack[:, idx] if stack is not None else None,
            )
            c_list.append(c_out)
            e_list.append(e_out)
            g_list.append(g_out)
            m_list.append(m_out)
            tail_list.append(tail_out)
            stack_list.extend(stack_out)
            if trace and audit is not None:
                traces.append(audit)

        out_state = StateV7(
            C=torch.stack(c_list, dim=1),
            E=torch.stack(e_list, dim=1),
            G=torch.stack(g_list, dim=1),
            M_assoc=torch.stack(m_list, dim=1),
            conv_tail=torch.stack(tail_list, dim=1),
        )
        if self.use_soft_stack:
            out_state = StateV7WithStack(*out_state, torch.stack(stack_list, dim=1))
        out_audit = (
            TraceV7(*(torch.stack(parts, dim=2) for parts in zip(*traces, strict=True)))
            if trace
            else None
        )
        with torch.autocast(x.device.type, enabled=False):
            x = x * torch.rsqrt(1.0 + (x / 1024.0).square())
        return (x[:, 0] if tick else x), out_state, out_audit
