"""Gate 2b shared trunk, CEL candidates (Route-B / Route-G), and all 5 named baselines (v7.0-RC15 §3.3).

All models share identical:
- 7-field token embedder (`224 -> d_model`)
- 2-layer pre-RMSNorm residual trunk (`h <- h + Layer_l(RMSNorm(h))`)
- Final `RMSNorm` + dual classification heads (`cls0`, `cls1`)
- Equal offline pure-recurrence state bytes (`16,384 B/layer` vs CEL `16,448 B/layer`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from .cel_core import (
    CELLayer,
    blelloch_matrix_affine_scan,
    radial_l2_clip,
    safe_l2_norm,
)
from .gate2_tasks import NUM_ARGS, NUM_ATTRS, NUM_OPS, NUM_VALS

ALL_GATE2_MODELS = (
    "cel_route_k",
    "cel_route_g",
    "no_transport_cel",
    "fixed_slot_adapter",
    "fixed_gaugefield",
    "gated_deltanet",
    "deltaproduct_nh2",
    "cel_route_b",
)

FORMAL_GATE2_MODELS = (
    "cel_route_k",
    "cel_route_g",
    "no_transport_cel",
    "fixed_slot_adapter",
    "fixed_gaugefield",
    "gated_deltanet",
    "deltaproduct_nh2",
)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class TokenEmbedder(nn.Module):
    """Unified 7-field token embedder (32-dim each -> 224 -> d_model)."""

    def __init__(self, d_model: int = 128, emb_dim: int = 32) -> None:
        super().__init__()
        self.emb_op = nn.Embedding(NUM_OPS, emb_dim)
        self.emb_arg0 = nn.Embedding(NUM_ARGS, emb_dim)
        self.emb_attr0 = nn.Embedding(NUM_ATTRS, emb_dim)
        self.emb_val0 = nn.Embedding(NUM_VALS, emb_dim)
        self.emb_arg1 = nn.Embedding(NUM_ARGS, emb_dim)
        self.emb_attr1 = nn.Embedding(NUM_ATTRS, emb_dim)
        self.emb_val1 = nn.Embedding(NUM_VALS, emb_dim)
        self.proj = nn.Linear(7 * emb_dim, d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [B, T, 7]
        parts = (
            self.emb_op(tokens[..., 0]),
            self.emb_arg0(tokens[..., 1]),
            self.emb_attr0(tokens[..., 2]),
            self.emb_val0(tokens[..., 3]),
            self.emb_arg1(tokens[..., 4]),
            self.emb_attr1(tokens[..., 5]),
            self.emb_val1(tokens[..., 6]),
        )
        return self.proj(torch.cat(parts, dim=-1))


class StatelessMLPAdapterLayer(nn.Module):
    """Baseline #2: No-Transport CEL followed by residual stateless GELU MLP."""

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.cel = CELLayer(
            d_model=d_model, n_heads=8, j_slots=8, a_lanes=4, b_a=2, m_a=6, k_props=2, mode="H", route="none"
        )
        self.norm = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model)
        self.fc2 = nn.Linear(d_model, d_model)

    def forward(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
        reset_mask: torch.Tensor | None = None,
        chunk_size: int | None = None,
        return_aux: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], dict[str, Any]]:
        out, new_state, aux = self.cel(x, state=state, reset_mask=reset_mask, chunk_size=chunk_size, return_aux=return_aux)
        out = out + self.fc2(torch.nn.functional.gelu(self.fc1(self.norm(out))))
        return out, new_state, aux


def rodrigues_so3(phi: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation R(phi) in SO(3) with 2nd-order Taylor fallback for theta < 1e-4.

    phi: [..., 3] -> returns [..., 3, 3]
    """
    theta2 = (phi * phi).sum(dim=-1, keepdim=True)  # [..., 1]
    small = theta2 < 1e-8
    theta = torch.sqrt(torch.where(small, torch.ones_like(theta2), theta2))
    c1 = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    c2 = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / torch.where(small, torch.ones_like(theta2), theta2))

    p0, p1, p2 = phi[..., 0], phi[..., 1], phi[..., 2]
    z = torch.zeros_like(p0)
    K = torch.stack(
        [
            torch.stack([z, -p2, p1], dim=-1),
            torch.stack([p2, z, -p0], dim=-1),
            torch.stack([-p1, p0, z], dim=-1),
        ],
        dim=-2,
    )
    eye3 = torch.eye(3, dtype=phi.dtype, device=phi.device).expand_as(K)
    return eye3 + c1.unsqueeze(-1) * K + c2.unsqueeze(-1) * torch.matmul(K, K)


class FixedGaugeFieldLayer(nn.Module):
    """Baseline #3: H=8, J=8, d_k=4, d_v=16, P_in=1,696, SO(4) blkdiag(1, R(phi)) transport."""

    def __init__(self, d_model: int = 128, n_heads: int = 8, j_slots: int = 8, d_k: int = 4, d_v: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.H = n_heads
        self.J = j_slots
        self.d_k = d_k
        self.d_v = d_v
        self.per_slot_in = d_k + d_v + 1 + 1 + 1 + 3  # 4 + 16 + 1 + 1 + 1 + 3 = 26
        self.p_head_in = j_slots * self.per_slot_in + d_k  # 212
        self.p_in = n_heads * self.p_head_in               # 1,696
        assert self.p_in == 1696

        self.W_in = nn.Linear(d_model, self.p_in)
        self.W_O = nn.Linear(n_heads * d_v, d_model, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.W_in.weight, std=1.0 / math.sqrt(self.d_model))
        nn.init.zeros_(self.W_in.bias)
        nn.init.normal_(self.W_O.weight, std=1.0 / math.sqrt(self.H * self.d_v))

    def forward(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        use_triton: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        B, T, _ = x.shape
        dt, dev = x.dtype, x.device
        if state is None:
            M_init = torch.zeros((B, self.H, self.J, self.d_v, self.d_k), dtype=dt, device=dev)
        else:
            M_init = state
        rst_t = torch.zeros((B, T), dtype=dt, device=dev) if reset_mask is None else reset_mask.to(dt)
        m_mask = (1.0 - rst_t).view(B, T, 1, 1)

        U_all = self.W_in(x).view(B, T, self.H, self.p_head_in)
        slots_raw = U_all[..., : self.J * self.per_slot_in].view(B, T, self.H, self.J, self.per_slot_in)
        q_raw = U_all[..., self.J * self.per_slot_in :]  # [B, T, H, d_k]

        k_hat = safe_l2_norm(slots_raw[..., 0:4])
        v_tilde = radial_l2_clip(slots_raw[..., 4:20])
        lam = torch.sigmoid(slots_raw[..., 20])             # [B, T, H, J]
        beta = torch.sigmoid(slots_raw[..., 21])            # b^write_raw -> beta
        r_read = torch.softmax(slots_raw[..., 22], dim=-1)  # [B, T, H, J]
        phi = slots_raw[..., 23:26]                         # [B, T, H, J, 3]
        q_hat = safe_l2_norm(q_raw)

        R_phi = rodrigues_so3(phi)  # [B, T, H, J, 3, 3]
        U_gauge = torch.zeros((B, T, self.H, self.J, 4, 4), dtype=dt, device=dev)
        U_gauge[..., 0, 0] = 1.0
        U_gauge[..., 1:, 1:] = R_phi

        if use_triton and x.is_cuda and dt == torch.float32 and self.d_k == 4 and self.d_v == 16:
            from .triton_baselines import triton_fixed_gaugefield

            o_per_slot, M_last = triton_fixed_gaugefield(k_hat, v_tilde, q_hat, lam, beta, U_gauge, M_init, rst_t)
            o_head = (r_read.unsqueeze(-1) * o_per_slot).sum(dim=3)
            out = self.W_O(o_head.reshape(B, T, self.H * self.d_v))
            return out, M_last, {}

        # Exact matrix scan on transposed state M^T: [B, T, H, J, d_k, d_v]
        eye4 = torch.eye(self.d_k, dtype=dt, device=dev)
        kkT = k_hat.unsqueeze(-1) * k_hat.unsqueeze(-2)
        H_step = eye4 - beta.unsqueeze(-1).unsqueeze(-1) * kkT
        lam_eff = lam * m_mask
        # M_t = lam_eff * M_{t-1} U^T H + beta v k^T => M_t^T = (lam_eff H U) M_{t-1}^T + beta k v^T
        A_scan = lam_eff.unsqueeze(-1).unsqueeze(-1) * torch.matmul(H_step, U_gauge)  # [B, T, H, J, 4, 4]
        B_scan_T = beta.unsqueeze(-1).unsqueeze(-1) * (k_hat.unsqueeze(-1) * v_tilde.unsqueeze(-2))  # [B, T, H, J, 4, 16]

        M_init_T = M_init.transpose(-1, -2)  # [B, H, J, 4, 16]
        A_pref, B_pref = blelloch_matrix_affine_scan(A_scan, B_scan_T)
        M_T = torch.matmul(A_pref, M_init_T.unsqueeze(1)) + B_pref
        M_prev_T = torch.cat([M_init_T.unsqueeze(1), M_T[:, :-1]], dim=1)
        M_prev = M_prev_T.transpose(-1, -2)

        # Pre-write gauge transport + decay: M_bar = lam_eff * M_{t-1} @ U^T
        M_bar = lam_eff.unsqueeze(-1).unsqueeze(-1) * torch.matmul(M_prev, U_gauge.transpose(-1, -2))
        o_per_slot = torch.einsum("bthjvk,bthk->bthjv", M_bar, q_hat)
        o_head = (r_read.unsqueeze(-1) * o_per_slot).sum(dim=3)  # [B, T, H, d_v]
        out = self.W_O(o_head.reshape(B, T, self.H * self.d_v))
        M_last = M_T[:, -1].transpose(-1, -2)
        return out, M_last, {}


class GatedDeltaNetLayer(nn.Module):
    """Baseline #4: H=8, d_k=16, d_v=32, P_in=528, state S in R^{32 x 16} (16,384 B/layer)."""

    def __init__(self, d_model: int = 128, n_heads: int = 8, d_k: int = 16, d_v: int = 32) -> None:
        super().__init__()
        self.d_model = d_model
        self.H = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.p_head_in = d_k + d_v + d_k + 1 + 1  # 66
        self.p_in = n_heads * self.p_head_in      # 528
        assert self.p_in == 528

        self.W_in = nn.Linear(d_model, self.p_in)
        self.W_O = nn.Linear(n_heads * d_v, d_model, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.W_in.weight, std=1.0 / math.sqrt(self.d_model))
        nn.init.zeros_(self.W_in.bias)
        nn.init.normal_(self.W_O.weight, std=1.0 / math.sqrt(self.H * self.d_v))

    def forward(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        use_triton: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        B, T, _ = x.shape
        dt, dev = x.dtype, x.device
        if state is None:
            S_init = torch.zeros((B, self.H, self.d_v, self.d_k), dtype=dt, device=dev)
        else:
            S_init = state
        rst_t = torch.zeros((B, T), dtype=dt, device=dev) if reset_mask is None else reset_mask.to(dt)
        m_mask = (1.0 - rst_t).view(B, T, 1)

        U = self.W_in(x).view(B, T, self.H, self.p_head_in)
        k_hat = safe_l2_norm(U[..., : self.d_k])
        v_tilde = radial_l2_clip(U[..., self.d_k : self.d_k + self.d_v])
        q_hat = safe_l2_norm(U[..., self.d_k + self.d_v : 2 * self.d_k + self.d_v])
        alpha = torch.sigmoid(U[..., -2])
        beta = torch.sigmoid(U[..., -1])

        if use_triton and x.is_cuda and dt == torch.float32 and self.d_k == 16 and self.d_v == 32:
            from .triton_baselines import triton_gated_deltanet

            o_head, S_last = triton_gated_deltanet(k_hat, v_tilde, q_hat, alpha, beta, S_init, rst_t)
            out = self.W_O(o_head.reshape(B, T, self.H * self.d_v))
            return out, S_last, {}

        alpha_eff = alpha * m_mask
        eye_k = torch.eye(self.d_k, dtype=dt, device=dev)
        kkT = k_hat.unsqueeze(-1) * k_hat.unsqueeze(-2)
        A_scan = (alpha_eff.unsqueeze(-1).unsqueeze(-1) * (eye_k - beta.unsqueeze(-1).unsqueeze(-1) * kkT)).unsqueeze(3)
        B_scan_T = (beta.unsqueeze(-1).unsqueeze(-1) * (k_hat.unsqueeze(-1) * v_tilde.unsqueeze(-2))).unsqueeze(3)

        S_init_T = S_init.transpose(-1, -2).unsqueeze(2)  # [B, H, 1, d_k, d_v]
        A_pref, B_pref = blelloch_matrix_affine_scan(A_scan, B_scan_T)
        S_T = torch.matmul(A_pref, S_init_T.unsqueeze(1)) + B_pref
        S_prev = torch.cat([S_init_T.unsqueeze(1), S_T[:, :-1]], dim=1).squeeze(3).transpose(-1, -2)

        o_head = torch.einsum("bth,bthvk,bthk->bthv", alpha_eff, S_prev, q_hat)
        out = self.W_O(o_head.reshape(B, T, self.H * self.d_v))
        S_last = S_T[:, -1].squeeze(2).transpose(-1, -2)
        return out, S_last, {}


class DeltaProductLayer(nn.Module):
    """Baseline #5: H=8, d_k=16, d_v=32, n_h=2 independent projections, P_in=920 (16,384 B/layer)."""

    def __init__(self, d_model: int = 128, n_heads: int = 8, d_k: int = 16, d_v: int = 32, n_h: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.H = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.n_h = n_h
        self.p_head_in = 1 + d_k + n_h * (d_k + d_v + 1)  # 115
        self.p_in = n_heads * self.p_head_in              # 920
        assert self.p_in == 920

        self.W_in = nn.Linear(d_model, self.p_in)
        self.W_O = nn.Linear(n_heads * d_v, d_model, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.W_in.weight, std=1.0 / math.sqrt(self.d_model))
        nn.init.zeros_(self.W_in.bias)
        nn.init.normal_(self.W_O.weight, std=1.0 / math.sqrt(self.H * self.d_v))

    def forward(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        use_triton: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        B, T, _ = x.shape
        dt, dev = x.dtype, x.device
        if state is None:
            S_init = torch.zeros((B, self.H, self.d_v, self.d_k), dtype=dt, device=dev)
        else:
            S_init = state
        rst_t = torch.zeros((B, T), dtype=dt, device=dev) if reset_mask is None else reset_mask.to(dt)
        m_mask = (1.0 - rst_t).view(B, T, 1)

        U = self.W_in(x).view(B, T, self.H, self.p_head_in)
        alpha = torch.sigmoid(U[..., 0])
        q_hat = safe_l2_norm(U[..., 1 : 1 + self.d_k])
        step_size = self.d_k + self.d_v + 1
        off = 1 + self.d_k
        s0_raw = U[..., off : off + step_size]
        s1_raw = U[..., off + step_size : off + 2 * step_size]

        k0 = safe_l2_norm(s0_raw[..., : self.d_k])
        v0 = radial_l2_clip(s0_raw[..., self.d_k : self.d_k + self.d_v])
        b0 = torch.sigmoid(s0_raw[..., -1])

        k1 = safe_l2_norm(s1_raw[..., : self.d_k])
        v1 = radial_l2_clip(s1_raw[..., self.d_k : self.d_k + self.d_v])
        b1 = torch.sigmoid(s1_raw[..., -1])

        if use_triton and x.is_cuda and dt == torch.float32 and self.d_k == 16 and self.d_v == 32:
            from .triton_baselines import triton_deltaproduct

            o_head, S_last = triton_deltaproduct(k0, v0, b0, k1, v1, b1, q_hat, alpha, S_init, rst_t)
            out = self.W_O(o_head.reshape(B, T, self.H * self.d_v))
            return out, S_last, {}

        eye_k = torch.eye(self.d_k, dtype=dt, device=dev)
        H0 = eye_k - b0.unsqueeze(-1).unsqueeze(-1) * (k0.unsqueeze(-1) * k0.unsqueeze(-2))
        H1 = eye_k - b1.unsqueeze(-1).unsqueeze(-1) * (k1.unsqueeze(-1) * k1.unsqueeze(-2))
        B0_T = b0.unsqueeze(-1).unsqueeze(-1) * (k0.unsqueeze(-1) * v0.unsqueeze(-2))
        B1_T = b1.unsqueeze(-1).unsqueeze(-1) * (k1.unsqueeze(-1) * v1.unsqueeze(-2))

        alpha_eff = alpha * m_mask
        # S_t^T = alpha_eff * (H1 @ H0) S_{t-1}^T + (H1 @ B0^T + B1^T)
        A_scan = (alpha_eff.unsqueeze(-1).unsqueeze(-1) * torch.matmul(H1, H0)).unsqueeze(3)
        B_scan_T = (torch.matmul(H1, B0_T) + B1_T).unsqueeze(3)

        S_init_T = S_init.transpose(-1, -2).unsqueeze(2)
        A_pref, B_pref = blelloch_matrix_affine_scan(A_scan, B_scan_T)
        S_T = torch.matmul(A_pref, S_init_T.unsqueeze(1)) + B_pref
        S_prev = torch.cat([S_init_T.unsqueeze(1), S_T[:, :-1]], dim=1).squeeze(3).transpose(-1, -2)

        o_head = torch.einsum("bth,bthvk,bthk->bthv", alpha_eff, S_prev, q_hat)
        out = self.W_O(o_head.reshape(B, T, self.H * self.d_v))
        S_last = S_T[:, -1].squeeze(2).transpose(-1, -2)
        return out, S_last, {}


def build_gate2_layer(model_name: str, d_model: int = 128) -> nn.Module:
    if model_name == "cel_route_k":
        layer = CELLayer(d_model=d_model, n_heads=8, j_slots=8, a_lanes=4, b_a=2, m_a=6, k_props=2, mode="H", route="K")
        assert layer.p_in == 8 * (64 + 64 + 80 * 2) == 2304
        return layer
    if model_name == "cel_route_b":
        layer = CELLayer(d_model=d_model, n_heads=8, j_slots=8, a_lanes=4, b_a=2, m_a=6, k_props=2, mode="H", route="B")
        assert layer.p_in == 8 * (84 + 80 * 2) == 1952
        return layer
    if model_name == "cel_route_g":
        layer = CELLayer(d_model=d_model, n_heads=8, j_slots=8, a_lanes=4, b_a=2, m_a=6, k_props=2, mode="H", route="G")
        assert layer.p_in == 8 * (184 + 80 * 2) == 2752
        return layer
    if model_name == "no_transport_cel":
        layer = CELLayer(d_model=d_model, n_heads=8, j_slots=8, a_lanes=4, b_a=2, m_a=6, k_props=2, mode="H", route="none")
        assert layer.p_in == 8 * (64 + 80 * 2) == 1792
        return layer
    if model_name == "fixed_slot_adapter":
        layer = StatelessMLPAdapterLayer(d_model=d_model)
        assert layer.cel.p_in == 1792
        return layer
    if model_name == "fixed_gaugefield":
        return FixedGaugeFieldLayer(d_model=d_model)
    if model_name == "gated_deltanet":
        return GatedDeltaNetLayer(d_model=d_model)
    if model_name == "deltaproduct_nh2":
        return DeltaProductLayer(d_model=d_model)
    raise ValueError(f"Unknown model_name={model_name}")


class Gate2SequenceModel(nn.Module):
    """Pre-RMSNorm 2-layer residual sequence model for Gate 2b (v7.0-RC15 §3.3)."""

    def __init__(self, model_name: str, d_model: int = 128, n_layers: int = 2, num_classes: int = 16) -> None:
        super().__init__()
        self.model_name = model_name
        self.d_model = d_model
        self.n_layers = n_layers
        self.is_cel_family = model_name in ("cel_route_k", "cel_route_b", "cel_route_g", "no_transport_cel", "fixed_slot_adapter")

        self.embed = TokenEmbedder(d_model=d_model, emb_dim=32)
        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.layers = nn.ModuleList([build_gate2_layer(model_name, d_model=d_model) for _ in range(n_layers)])
        self.out_norm = RMSNorm(d_model)
        self.cls0 = nn.Linear(d_model, num_classes)
        self.cls1 = nn.Linear(d_model, num_classes)

    def forward(
        self,
        tokens: torch.Tensor,
        states: list[Any] | None = None,
        reset_mask: torch.Tensor | None = None,
        return_last_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, list[Any], dict[str, Any]]:
        h = self.embed(tokens)
        new_states: list[Any] = []
        last_aux: dict[str, Any] = {}
        all_aux: list[dict[str, Any]] = []
        reg_s_hit: torch.Tensor | None = None
        reg_route_ent: torch.Tensor | None = None
        for idx, (norm, layer) in enumerate(zip(self.norms, self.layers)):
            st_in = None if states is None else states[idx]
            need_aux = return_last_aux and self.is_cel_family
            if self.is_cel_family:
                delta, st_out, aux = layer(norm(h), state=st_in, reset_mask=reset_mask, return_aux=need_aux)
                if "s_hit_soft_mean" in aux:
                    reg_s_hit = aux["s_hit_soft_mean"] if reg_s_hit is None else (reg_s_hit + aux["s_hit_soft_mean"])
                if "route_ent_mean" in aux:
                    reg_route_ent = aux["route_ent_mean"] if reg_route_ent is None else (reg_route_ent + aux["route_ent_mean"])
                if need_aux:
                    all_aux.append(aux)
            else:
                delta, st_out, aux = layer(norm(h), state=st_in, reset_mask=reset_mask)
            h = h + delta
            new_states.append(st_out)
        if all_aux:
            last_aux = dict(all_aux[-1])
            last_aux["layers"] = all_aux
        if reg_s_hit is not None:
            last_aux["s_hit_soft_mean"] = reg_s_hit / float(self.n_layers)
        if reg_route_ent is not None:
            last_aux["route_ent_mean"] = reg_route_ent / float(self.n_layers)

        h_out = self.out_norm(h)
        logits0 = self.cls0(h_out)
        logits1 = self.cls1(h_out)
        return logits0, logits1, new_states, last_aux

    def state_bytes_per_layer(self) -> int:
        if self.model_name in ("cel_route_k", "cel_route_b", "cel_route_g"):
            return 16448  # C(4096) + E(12288) + G(64)
        return 16384      # Pure FP32 associative state across all 5 baselines
