"""CGM v1 model definitions: CGMLayer, CGMBackbone, CGMPlusSWABackbone, and CGMSeqModel."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from runs.neurofield_audit.exp4_enwik8_fair_scaling import SWABlock  # noqa: E402
from runs.neurofield_v7.backbone import causal_conv_cut_mask  # noqa: E402
from runs.neurofield_v7.cel_core import safe_l2_norm  # noqa: E402
from runs.neurofield_v7.realworld_bench import Config  # noqa: E402
from runs.neurofield_v7.triton_cel import triton_rmsnorm_causal_conv4, triton_swiglu_act  # noqa: E402
from .cgm_ops import (
    CHUNK_SIZE,
    _chunk_slices,
    block_diag_from_4x4,
    block_diag_from_8x8,
    cayley_so8,
    fast_safe_l2_norm,
    pullback_so4,
    pullback_so8,
    pytorch_cgm_comoving_reference,
    pytorch_cgm_lab_reference,
    quat_pair_to_mat4,
    triton_cgm_scan,
)


class StateCGM(NamedTuple):
    M: torch.Tensor          # [B, L, H, 16, 16]
    h: torch.Tensor          # [B, L, H, 16]
    conv_tail: torch.Tensor  # [B, L, 3, width]
    y_sum: torch.Tensor      # [B, L, H, 16]
    e_sum: torch.Tensor      # [B, L, H, 16]
    cnt: torch.Tensor        # [B, L]
    step_in_chunk: int


class CGMLayer(nn.Module):
    """Switchless CGM block: RMSNorm+CausalConv4 -> Gauge Pullback + KDA + Lie-Observer -> SwiGLU."""

    def __init__(
        self,
        width: int,
        inner: int,
        layers: int,
        heads: int,
        gauge_dim: int = 4,
        enable_observer: bool = True,
    ) -> None:
        super().__init__()
        if gauge_dim not in (4, 8):
            raise ValueError(f"gauge_dim must be 4 or 8, got {gauge_dim}")
        self.width = width
        self.inner = inner
        self.layers = layers
        self.heads = heads
        self.d_h = 16
        self.gauge_dim = gauge_dim
        self.n_blocks = 16 // gauge_dim
        self.enable_observer = enable_observer

        scale = 1.0 / math.sqrt(layers)
        adim = heads * 16

        self.conv_norm = nn.RMSNorm(width, eps=1e-6)
        self.conv_weight = nn.Parameter(torch.empty(width, 4))

        self.qkv = nn.Linear(width, 3 * adim, bias=False)
        self.q_bias = nn.Parameter(torch.empty(adim).normal_(std=0.1))
        self.k_bias = nn.Parameter(torch.empty(adim).normal_(std=0.1))

        if gauge_dim == 4:
            # 4 blocks * 2 quaternions * 4 = 32 per head
            self.frame_in = nn.Linear(width, heads * 32, bias=True)
        else:
            # 2 blocks * 28 skew params = 56 per head
            self.frame_in = nn.Linear(width, heads * 56, bias=True)
            tri = torch.triu_indices(8, 8, offset=1)
            self.register_buffer("tri_r", tri[0], persistent=False)
            self.register_buffer("tri_c", tri[1], persistent=False)

        self.gates = nn.Linear(width, heads * (self.n_blocks + 1), bias=True)
        self.read_weight = nn.Parameter(torch.ones(heads, 16))
        self.out_gate = nn.Linear(width, adim, bias=True)
        self.out_proj = nn.Linear(adim, width, bias=False)

        if enable_observer:
            self.obs_zr = nn.Linear(width, 2 * adim, bias=True)
            self.obs_Wh = nn.Parameter(torch.empty(heads, 16, 16))
            self.obs_Uy = nn.Parameter(torch.empty(heads, 16, 16).normal_(std=0.25))
            self.obs_Ue = nn.Parameter(torch.empty(heads, 16, 16).normal_(std=0.25))
            self.obs_rms_w = nn.Parameter(torch.ones(heads, 16))
            self.obs_Wl = nn.Parameter(torch.zeros(heads, 4, 3, 16))
            self.obs_Wr = nn.Parameter(torch.zeros(heads, 4, 3, 16))
            self.gamma_h = nn.Parameter(torch.full((heads, 16), 0.25))

        self.ffn_norm = nn.RMSNorm(width, eps=1e-6)
        self.w_up = nn.Linear(width, 2 * inner, bias=False)
        self.w_down = nn.Linear(inner, width, bias=False)
        self.layer_scale = nn.Parameter(torch.full((width,), 0.35))

        self._init_parameters(scale)

    def _init_parameters(self, scale: float) -> None:
        with torch.no_grad():
            self.conv_weight[:, :3].zero_()
            self.conv_weight[:, 3].fill_(1.0)

            H = self.heads
            if self.gauge_dim == 4:
                self.frame_in.weight.mul_(0.25)
                fb = self.frame_in.bias.view(H, 4, 2, 4)
                fb.zero_()
                fb[:, :, :, 0].fill_(1.5)
                fb[-1, :, :, 0].fill_(0.65)
            else:
                self.frame_in.weight.mul_(0.10)
                self.frame_in.bias.zero_()

            if H == 1:
                half_lives = torch.tensor([256.0])
            else:
                half_lives = torch.logspace(math.log10(2.0), math.log10(4096.0), H)
            alpha_bias = (-math.log(2.0) / half_lives).exp().clamp(1e-4, 1.0 - 1e-4).logit()
            n_alpha = H * self.n_blocks
            self.gates.weight[:n_alpha].mul_(0.1)
            self.gates.bias[:n_alpha].copy_(alpha_bias.unsqueeze(-1).expand(H, self.n_blocks).reshape(-1))
            self.gates.bias[n_alpha:].fill_(-0.7)

            self.out_gate.bias.fill_(0.5)
            self.out_proj.weight.mul_(0.30 * scale)
            self.w_down.weight.mul_(scale)

            if self.enable_observer:
                self.obs_zr.bias[: H * 16].zero_()
                self.obs_zr.bias[H * 16 :].fill_(0.5)
                for h_mat in self.obs_Wh.unbind(0):
                    nn.init.orthogonal_(h_mat, gain=0.85)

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
        h_init: torch.Tensor,
        tail: torch.Tensor,
        y_sum_init: torch.Tensor,
        e_sum_init: torch.Tensor,
        cnt_init: torch.Tensor,
        s0: int,
        reset_f: torch.Tensor,
        cut_mask: torch.Tensor | None,
        mode: str = "triton",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """mode in {'triton', 'comoving_ref', 'lab_ref'}."""
        use_triton = (mode == "triton") and x.is_cuda
        B, T, _ = x.shape
        H = self.heads
        adim = H * 16

        local, norm_x, new_tail = self.causal_conv(x, tail, cut_mask, use_triton=use_triton)

        qkv_raw = self.qkv(local)
        frame_raw = self.frame_in(norm_x)
        gates_raw = self.gates(norm_x)
        out_gate_raw = self.out_gate(norm_x)
        zr_raw = self.obs_zr(norm_x) if self.enable_observer else None

        with torch.autocast(x.device.type, enabled=False):
            norm_fn = fast_safe_l2_norm if use_triton else safe_l2_norm
            q_raw, k_raw, v_raw = qkv_raw.float().split((adim, adim, adim), dim=-1)
            q_hat = norm_fn((q_raw + self.q_bias.float()).unflatten(-1, (H, 16)))
            k_hat = norm_fn((k_raw + self.k_bias.float()).unflatten(-1, (H, 16)))
            v_f = v_raw.unflatten(-1, (H, 16))

            a_raw, b_raw = gates_raw.float().split((H * self.n_blocks, H), dim=-1)
            alpha_grp = torch.sigmoid(a_raw).unflatten(-1, (H, self.n_blocks))
            alpha_vec = alpha_grp.unsqueeze(-1).expand(-1, -1, -1, -1, self.gauge_dim).reshape(B, T, H, 16)
            beta = 2.0 * torch.sigmoid(b_raw)
            rst_f = reset_f.float()

            if self.gauge_dim == 4:
                lr_raw = frame_raw.float().unflatten(-1, (H, 4, 2, 4))
                lr_norm = norm_fn(lr_raw)
                l_step, r_step = lr_norm.unbind(-2)
                if mode == "lab_ref":
                    Q_step = block_diag_from_4x4(quat_pair_to_mat4(l_step, r_step))
            else:
                skew = frame_raw.float().unflatten(-1, (H, 2, 28))
                Q_step_blocks = cayley_so8(skew, self.tri_r, self.tri_c)
                if mode == "lab_ref":
                    Q_step = block_diag_from_8x8(Q_step_blocks)

            slices = _chunk_slices(T, s0, CHUNK_SIZE)
            if self.enable_observer:
                z_all_raw, r_all_raw = zr_raw.float().chunk(2, dim=-1)
                z_all = torch.sigmoid(z_all_raw).unflatten(-1, (H, 16))
                r_all = torch.tanh(r_all_raw).unflatten(-1, (H, 16))
                b_idx = [stop - 1 for _, stop, _ in slices]
                z_c = z_all[:, b_idx] if T > 0 else z_all.new_empty((B, 0, H, 16))
                r_c = r_all[:, b_idx] if T > 0 else r_all.new_empty((B, 0, H, 16))
                wh = self.obs_Wh.float()
                uy = self.obs_Uy.float()
                ue = self.obs_Ue.float()
                rmsw = self.obs_rms_w.float()
                wobl = self.obs_Wl.float()
                wobr = self.obs_Wr.float()
                gam = self.gamma_h.float()
            else:
                z_all = r_all = None
                z_c = q_hat.new_empty((B, len(slices), H, 16))
                r_c = z_c
                wh = uy = ue = q_hat.new_empty((H, 16, 16))
                rmsw = gam = q_hat.new_empty((H, 16))
                wobl = wobr = q_hat.new_empty((H, 4, 3, 16))

            if mode == "lab_ref":
                y_raw, new_M, new_h, new_ys, new_es, new_cnt, _ = pytorch_cgm_lab_reference(
                    k_hat, q_hat, v_f, Q_step, alpha_vec, beta, rst_f,
                    M_init.float(), h_init.float(), y_sum_init.float(), e_sum_init.float(), cnt_init.float(),
                    s0, self.enable_observer, gam, z_all, r_all, wh, uy, ue, rmsw, wobl, wobr,
                )
            else:
                rst_pb = None if cut_mask is None else rst_f
                if self.gauge_dim == 4:
                    k_tilde, q_tilde, Q_end_T = pullback_so4(k_hat, q_hat, l_step, r_step, rst_pb, s0=s0)
                else:
                    k_tilde, q_tilde, Q_end_T = pullback_so8(k_hat, q_hat, Q_step_blocks, rst_pb, s0=s0)

                if mode == "comoving_ref":
                    y_raw, new_M, new_h, new_ys, new_es, new_cnt, _ = pytorch_cgm_comoving_reference(
                        k_tilde, q_tilde, v_f, alpha_vec, beta, Q_end_T, rst_f,
                        M_init.float(), h_init.float(), y_sum_init.float(), e_sum_init.float(), cnt_init.float(),
                        s0, self.enable_observer, gam, z_c, r_c, wh, uy, ue, rmsw, wobl, wobr,
                    )
                else:
                    y_raw, new_M, new_h, new_ys, new_es, new_cnt = triton_cgm_scan(
                        k_tilde, q_tilde, v_f, alpha_vec, beta, Q_end_T, rst_f,
                        M_init.float(), h_init.float(), y_sum_init.float(), e_sum_init.float(), cnt_init.float(),
                        z_c, r_c, wh, uy, ue, rmsw, wobl, wobr, gam,
                        s0, self.enable_observer,
                    )

            y_norm = y_raw * torch.rsqrt(1.0 + y_raw.square().mean(dim=-1, keepdim=True))
            y_norm = y_norm * self.read_weight.float()
            comb = (y_norm * F.silu(out_gate_raw.float()).unflatten(-1, (H, 16))).flatten(-2)

        x = x + self.out_proj(comb.to(x.dtype)).to(x.dtype)

        norm_ff = F.rms_norm(x.float(), (x.shape[-1],), self.ffn_norm.weight.float(), 1e-6).to(x.dtype)
        up_proj = self.w_up(norm_ff)
        if use_triton:
            act_ff = triton_swiglu_act(up_proj)
        else:
            g, val = up_proj.chunk(2, dim=-1)
            act_ff = F.silu(g) * val
        x = x + self.layer_scale.to(x.dtype) * self.w_down(act_ff)
        return x, new_M, new_h, new_tail, new_ys, new_es, new_cnt


class CGMBackbone(nn.Module):
    """Switchless multi-layer CGM backbone with streaming state."""

    def __init__(
        self,
        width: int,
        inner: int,
        layers: int = 4,
        heads: int | None = None,
        gauge_dim: int = 4,
        enable_observer: bool = True,
    ) -> None:
        super().__init__()
        self.width = width
        self.inner = inner
        self.layers = layers
        self.heads = max(1, width // 16) if heads is None else heads
        self.gauge_dim = gauge_dim
        self.enable_observer = enable_observer
        self.blocks = nn.ModuleList(
            [
                CGMLayer(
                    width=width,
                    inner=inner,
                    layers=layers,
                    heads=self.heads,
                    gauge_dim=gauge_dim,
                    enable_observer=enable_observer,
                )
                for _ in range(layers)
            ]
        )

    def state_bytes(self) -> int:
        per_layer = (
            self.heads * 256
            + self.heads * 16
            + 3 * self.width
            + 2 * self.heads * 16
            + 1
        ) * 4
        return self.layers * per_layer

    def initial(self, batch: int, device: torch.device | str) -> StateCGM:
        dev = torch.device(device)
        L, H, W = self.layers, self.heads, self.width
        return StateCGM(
            M=torch.zeros((batch, L, H, 16, 16), dtype=torch.float32, device=dev),
            h=torch.zeros((batch, L, H, 16), dtype=torch.float32, device=dev),
            conv_tail=torch.zeros((batch, L, 3, W), dtype=torch.float32, device=dev),
            y_sum=torch.zeros((batch, L, H, 16), dtype=torch.float32, device=dev),
            e_sum=torch.zeros((batch, L, H, 16), dtype=torch.float32, device=dev),
            cnt=torch.zeros((batch, L), dtype=torch.float32, device=dev),
            step_in_chunk=0,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: StateCGM | None = None,
        reset: torch.Tensor | None = None,
        *,
        mode: str = "triton",
        reference: bool = False,
    ) -> tuple[torch.Tensor, StateCGM]:
        if reference and mode == "triton":
            mode = "lab_ref"
        single = x.ndim == 2
        if single:
            x = x.unsqueeze(1)
        B, T, _ = x.shape
        if state is None:
            L, H, W = self.layers, self.heads, self.width
            M0 = x.new_zeros((B, L, H, 16, 16), dtype=torch.float32)
            h0 = x.new_zeros((B, L, H, 16), dtype=torch.float32)
            tail0 = x.new_zeros((B, L, 3, W), dtype=torch.float32)
            ys0 = x.new_zeros((B, L, H, 16), dtype=torch.float32)
            es0 = x.new_zeros((B, L, H, 16), dtype=torch.float32)
            cnt0 = x.new_zeros((B, L), dtype=torch.float32)
            s0 = 0
        else:
            M0, h0, tail0, ys0, es0, cnt0, s0 = state

        if reset is None:
            reset_f = x.new_zeros((B, T), dtype=torch.float32)
            cut_mask = None
        else:
            rst = reset.unsqueeze(1) if single else reset
            reset_b = rst > 0.5 if rst.is_floating_point() else rst.bool()
            reset_f = reset_b.to(torch.float32)
            cut_mask = causal_conv_cut_mask(reset_b)

        nM, nh, ntail, nys, nes, ncnt = [], [], [], [], [], []
        for idx, block in enumerate(self.blocks):
            x, m_o, h_o, t_o, ys_o, es_o, c_o = block(
                x, M0[:, idx], h0[:, idx], tail0[:, idx], ys0[:, idx], es0[:, idx], cnt0[:, idx],
                s0, reset_f, cut_mask, mode=mode,
            )
            nM.append(m_o)
            nh.append(h_o)
            ntail.append(t_o)
            nys.append(ys_o)
            nes.append(es_o)
            ncnt.append(c_o)

        new_state = StateCGM(
            M=torch.stack(nM, dim=1),
            h=torch.stack(nh, dim=1),
            conv_tail=torch.stack(ntail, dim=1),
            y_sum=torch.stack(nys, dim=1),
            e_sum=torch.stack(nes, dim=1),
            cnt=torch.stack(ncnt, dim=1),
            step_in_chunk=(s0 + T) % CHUNK_SIZE,
        )
        with torch.autocast(x.device.type, enabled=False):
            x = x * torch.rsqrt(1.0 + (x / 1024.0).square())
        return (x[:, 0] if single else x), new_state


class CGMPlusSWAAdapter(nn.Module):
    """Hybrid CGM-SO4 + SWA(W=128) adapter matching GDN-NegEig+SWA (last of 4 layers is SWA)."""

    def __init__(self, config: Config, swa_period: int = 4, window: int = 128, gauge_dim: int = 4) -> None:
        super().__init__()
        self.width = config.width
        self.layers = config.depth
        self.heads = config.heads
        self.window = window
        self.gauge_dim = gauge_dim
        self.blocks = nn.ModuleList(
            SWABlock(config, window=window)
            if (i % swa_period == swa_period - 1)
            else CGMLayer(config.width, config.inner, config.depth, config.heads, gauge_dim=gauge_dim, enable_observer=True)
            for i in range(config.depth)
        )

    def state_bytes(self, context: int = 4096) -> int:
        total = 0
        w_ctx = min(context, self.window)
        for b in self.blocks:
            if isinstance(b, SWABlock):
                total += 2 * w_ctx * self.width * 2  # BF16 ring KV cache
            else:
                total += (self.heads * 256 + self.heads * 16 + 3 * self.width + 2 * self.heads * 16 + 1) * 4
        return total

    def forward(self, x: torch.Tensor, reference: bool = False):
        B, T, _ = x.shape
        reset_f = x.new_zeros((B, T), dtype=torch.float32)
        for b in self.blocks:
            if isinstance(b, SWABlock):
                x = b(x, reference=reference)
            else:
                M0 = x.new_zeros((B, self.heads, 16, 16), dtype=torch.float32)
                h0 = x.new_zeros((B, self.heads, 16), dtype=torch.float32)
                t0 = x.new_zeros((B, 3, self.width), dtype=torch.float32)
                ys0 = x.new_zeros((B, self.heads, 16), dtype=torch.float32)
                es0 = x.new_zeros((B, self.heads, 16), dtype=torch.float32)
                c0 = x.new_zeros((B,), dtype=torch.float32)
                x, *_ = b(x, M0, h0, t0, ys0, es0, c0, 0, reset_f, None, mode="lab_ref" if reference else "triton")
        with torch.autocast(x.device.type, enabled=False):
            x = x * torch.rsqrt(1.0 + (x / 1024.0).square())
        return x, ()


class CGMSeqModel(nn.Module):
    """Unified sequence classifier / LM wrapper matching exp3 AblatedSeqModel interface."""

    def __init__(
        self,
        vocab: int,
        outputs: int,
        width: int,
        inner: int,
        layers: int,
        heads: int,
        gauge_dim: int = 4,
        enable_observer: bool = True,
    ) -> None:
        super().__init__()
        self.input = nn.Embedding(vocab, width)
        self.backbone = CGMBackbone(
            width=width,
            inner=inner,
            layers=layers,
            heads=heads,
            gauge_dim=gauge_dim,
            enable_observer=enable_observer,
        )
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.output = nn.Linear(width, outputs)

    def forward(self, tokens: torch.Tensor, select=None, mode: str = "triton") -> torch.Tensor:
        h, _ = self.backbone(self.input(tokens), mode=mode)
        if select is not None:
            h = h[select]
        return self.output(self.norm(h))
