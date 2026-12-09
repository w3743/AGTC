"""Online Mode-H + explicit no-write closed-loop controller synced with Stage 4b."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .cel_core import (
    CELLayer,
    _compute_route_hard,
    _WriteGateLocalVJP,
    cel_forward_reference_fp64,
    radial_l2_clip,
    safe_l2_norm,
    spd_ridge_solve,
)
from .online_state_machine import (
    INVALID_OBJ_ID,
    DelayedLabelPacket,
    OnlineCELStateMachine,
    np_radial_l2_clip,
    np_safe_l2_norm,
)


@dataclass
class OnlineStepResult:
    out: torch.Tensor
    y_read: torch.Tensor
    tilde_gamma: torch.Tensor
    u_bar: torch.Tensor
    wrote_mask: torch.Tensor
    obs_tick: int
    session_epoch: int


class OnlineModeHCELHead(nn.Module):
    """Mode-H CEL head with explicit no-write gate synchronized 1:1 with OnlineCELStateMachine."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 1,
        j_slots: int = 8,
        a_lanes: int = 2,
        b_a: int = 2,
        m_a: int = 4,
        k_props: int = 1,
        route: str = "K",
        tau: float = 0.25,
        c_a: float = 4.0,
        eta_init_bias: float = -1.5,
        w_max_ring: int = 256,
    ) -> None:
        super().__init__()
        self.cel = CELLayer(
            d_model=d_model,
            n_heads=n_heads,
            j_slots=j_slots,
            a_lanes=a_lanes,
            b_a=b_a,
            m_a=m_a,
            k_props=k_props,
            tau=tau,
            c_a=c_a,
            mode="H",
            route=route,
            online_single_target=True,
            eta_init_bias=eta_init_bias,
            multi_scale_decay=True,
            decay_range=(0.50, 0.95),
            route_diag_bias=(0.25, 1.0),
            asymmetric_read_bias=True,
        ).double()
        self.sm = OnlineCELStateMachine(
            H=n_heads,
            J=j_slots,
            A=a_lanes,
            b_a=b_a,
            m_a=m_a,
            K=k_props,
            W_max=w_max_ring,
            tau=tau,
            c_a=c_a,
        )
        self.tick_counter: int = 0
        self.sync_w0()

    def sync_w0(self) -> None:
        with torch.no_grad():
            self.sm.W0 = self.cel._clamp_w0().detach().cpu().numpy().copy()

    def reset_session(self) -> None:
        self.sm.reset_session()

    def _compute_step_inputs(
        self,
        x_tick: torch.Tensor,
        override_eta: torch.Tensor | None = None,
        override_k: torch.Tensor | None = None,
        override_q: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        x64 = x_tick.detach().to(dtype=torch.float64)
        if x64.ndim == 1:
            x64 = x64.view(1, 1, -1)
        elif x64.ndim == 2:
            x64 = x64.unsqueeze(1)
        assert x64.shape[0] == 1 and x64.shape[1] == 1, "OnlineModeHCELHead.step expects B=1, T=1"
        U = F.linear(x64, self.cel.W_in.weight.double(), self.cel.W_in.bias.double())
        inp = self.cel._split_inputs(U)
        eta = inp["eta"][:, 0] if override_eta is None else override_eta.double()
        k_in = inp["k"][:, 0] if override_k is None else override_k.double()
        q_in = inp["q"][:, 0] if override_q is None else override_q.double()
        lam, omega, s_hit, g_mask = _WriteGateLocalVJP.apply(
            eta, inp["tilde_lam"][:, 0], inp["rho"][:, 0], self.cel.c_a, True
        )
        k_hat = safe_l2_norm(k_in)
        v_tilde = radial_l2_clip(inp["v"][:, 0])
        q_norm = torch.linalg.norm(q_in, dim=-1)
        q_hat = safe_l2_norm(q_in)
        r_read = torch.softmax(inp["s_read"][:, 0], dim=-1)
        zr = None if inp["z_route"] is None else inp["z_route"][:, 0]
        pi_t, pi_inv_t = _compute_route_hard(zr, self.cel.route, (1, self.cel.H), x64.device)
        return dict(
            pi=pi_t,
            pi_inv=pi_inv_t,
            tilde_lam=inp["tilde_lam"][:, 0],
            rho=inp["rho"][:, 0],
            g_mask=g_mask,
            k_hat=k_hat,
            v_tilde=v_tilde,
            q_hat=q_hat,
            q_norm=q_norm,
            r_read=r_read,
        )

    @torch.no_grad()
    def step(
        self,
        x_tick: torch.Tensor,
        reset: bool = False,
        ext_obj_ids: np.ndarray | None = None,
        tick: int | None = None,
        override_eta: torch.Tensor | None = None,
        override_k: torch.Tensor | None = None,
        override_q: torch.Tensor | None = None,
    ) -> OnlineStepResult:
        tick_id = self.tick_counter if tick is None else int(tick)
        self.tick_counter = tick_id + 1
        d = self._compute_step_inputs(x_tick, override_eta=override_eta, override_k=override_k, override_q=override_q)
        dev = x_tick.device

        res = self.sm.step_stages_0_to_4(
            tick=tick_id,
            reset=reset,
            pi=d["pi"][0].cpu().numpy(),
            pi_inv=d["pi_inv"][0].cpu().numpy(),
            tilde_lam=d["tilde_lam"][0].cpu().numpy(),
            rho=d["rho"][0].cpu().numpy(),
            g_mask=d["g_mask"][0].cpu().numpy(),
            k_hat=d["k_hat"][0].cpu().numpy(),
            v_tilde=d["v_tilde"][0].cpu().numpy(),
            ext_obj_ids=ext_obj_ids,
        )

        # Stage 3 SPD ridge readout directly from sm's logical C_prime / E_prime (incorporates prior Stage 4b edits)
        Cp = torch.from_numpy(res["C_prime"]).to(device=dev, dtype=torch.float64).unsqueeze(0)
        Ep = torch.from_numpy(res["E_prime"]).to(device=dev, dtype=torch.float64).unsqueeze(0)
        W0_eff = torch.from_numpy(self.sm.W0).to(device=dev, dtype=torch.float64)
        y_hat, _gamma, tilde_gamma, u_bar_per_j, _faults = spd_ridge_solve(
            Cp, Ep, d["q_hat"], d["q_norm"], W0_eff, self.cel.tau, self.cel.c_a, track_faults=False
        )
        r_exp = d["r_read"].unsqueeze(-1)  # [1, H, K, J, 1]
        y_read = (r_exp.unsqueeze(-1) * y_hat).sum(dim=-3)  # [1, H, K, A, m_a]
        tg_read = (r_exp * tilde_gamma).sum(dim=-2)  # [1, H, K, A]
        u_bar = (r_exp * u_bar_per_j).sum(dim=-2)  # [1, H, K, A]
        o_pa = torch.cat([y_read, u_bar.unsqueeze(-1)], dim=-1)
        out = F.linear(o_pa.reshape(1, 1, self.cel.H * self.cel.m_head), self.cel.W_O.weight.double()).squeeze(1)

        return OnlineStepResult(
            out=out.float(),
            y_read=y_read.squeeze(0),
            tilde_gamma=tg_read.squeeze(0),
            u_bar=u_bar.squeeze(0),
            wrote_mask=d["g_mask"][0] > 0.5,
            obs_tick=tick_id,
            session_epoch=self.sm.session_epoch,
        )

    def submit_delayed_labels(self, packets: Sequence[DelayedLabelPacket], tick: int | None = None) -> dict[str, int]:
        return self.sm.step_stage_4b(packets, tick=tick)

    def make_packet(
        self,
        tau_obs: int,
        label_obj_id: int,
        label_v: np.ndarray,
        lam_corr: float = 0.85,
        rho_corr: float = 0.90,
        head_h: int = 0,
        prop_p: int = 0,
        session_epoch: int | None = None,
    ) -> DelayedLabelPacket:
        return DelayedLabelPacket(
            label_session_epoch=self.sm.session_epoch if session_epoch is None else int(session_epoch),
            tau_obs=int(tau_obs),
            head_h=int(head_h),
            prop_p=int(prop_p),
            label_obj_id=int(label_obj_id),
            label_v=np.asarray(label_v, dtype=np.float64),
            lam_corr=float(lam_corr),
            rho_corr=float(rho_corr),
        )


class OnlineAdaptV7Controller(nn.Module):
    """Frozen single-column NeuroField v7.20 backbone + Mode-H Stage-4b online adaptation head."""

    def __init__(
        self,
        backbone: nn.Module,
        obs_dim: int = 0,
        m_a: int = 4,
        b_a: int = 2,
        a_lanes: int = 2,
        tau: float = 0.25,
        c_a: float = 4.0,
        w_max_ring: int = 256,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.obs_dim = int(obs_dim)
        self.head = OnlineModeHCELHead(
            d_model=backbone.width + self.obs_dim,
            n_heads=1,
            j_slots=8,
            a_lanes=a_lanes,
            b_a=b_a,
            m_a=m_a,
            k_props=1,
            route="K",
            tau=tau,
            c_a=c_a,
            w_max_ring=w_max_ring,
        )
        # Zero W0 so prior is conservative 0 and corrected online evidence fills in linearly with confidence
        with torch.no_grad():
            self.head.cel.W0.zero_()
            self.head.cel.W_O.weight.zero_()
        self.head.sync_w0()
        self.backbone_state = None
        self.tick = 0

    def reset_session(self, device: torch.device | str = "cpu") -> None:
        self.backbone_state = self.backbone.initial(1, device)
        self.head.reset_session()
        self.tick = 0

    @torch.inference_mode()
    def step_features(
        self,
        backbone_x: torch.Tensor,
        raw_obs: torch.Tensor | None = None,
        reset: bool = False,
        ext_obj_id: int = INVALID_OBJ_ID,
        key_vec: np.ndarray | None = None,
        allow_write: bool = True,
        slot_j: int = 0,
    ) -> tuple[torch.Tensor, OnlineStepResult]:
        if self.backbone_state is None or reset:
            self.backbone_state = self.backbone.initial(1, backbone_x.device)
        bx = backbone_x.view(1, 1, -1)
        rst = torch.tensor([[bool(reset)]], device=backbone_x.device, dtype=torch.bool)
        h_out, self.backbone_state, _ = self.backbone(bx, self.backbone_state, rst)
        h_vec = h_out.reshape(1, 1, -1).double().cpu()
        if self.obs_dim > 0:
            assert raw_obs is not None
            in_vec = torch.cat([h_vec, raw_obs.reshape(1, 1, -1).double().cpu()], dim=-1)
        else:
            in_vec = h_vec

        # Explicit no-write or deterministic slot assignment + normalized key
        eta_ov = torch.full((1, 1, 8, self.head.cel.A, 1), -4.0, dtype=torch.float64)
        if allow_write and ext_obj_id != INVALID_OBJ_ID:
            eta_ov[0, 0, int(slot_j) % 8, 0, 0] = 4.0

        k_ov = q_ov = None
        if key_vec is not None:
            kv = torch.as_tensor(key_vec, dtype=torch.float64).view(1, 1, 1, 1, -1)
            k_ov = kv.expand(1, 1, 1, self.head.cel.A, -1)
            q_ov = k_ov

        ids = np.array([[int(ext_obj_id)]], dtype=np.int64)
        res = self.head.step(
            in_vec,
            reset=reset,
            ext_obj_ids=ids,
            tick=self.tick,
            override_eta=eta_ov,
            override_k=k_ov,
            override_q=q_ov,
        )
        self.tick += 1
        return h_out.squeeze(0).squeeze(0), res


def run_selftest() -> None:
    rng = np.random.default_rng(2026)

    # 1. Exact equivalence between OnlineModeHCELHead.sm and cel_forward_reference_fp64 (including explicit no-write)
    head = OnlineModeHCELHead(d_model=16, n_heads=1, j_slots=8, a_lanes=2, b_a=2, m_a=4, k_props=1, route="K")
    # Negative eta -> triggers explicit no-write on half the ticks!
    with torch.no_grad():
        head.cel.W_in.bias[-24:-8] = -2.0
    head.sync_w0()
    x_seq = torch.from_numpy(rng.normal(size=(1, 12, 16))).double()
    rst_seq = torch.zeros((1, 12), dtype=torch.float64)
    rst_seq[0, 5] = 1.0
    _out_ref, (C_ref, E_ref) = cel_forward_reference_fp64(head.cel, x_seq, reset_mask=rst_seq)

    no_write_ticks = 0
    for t in range(12):
        r = head.step(x_seq[:, t : t + 1], reset=bool(rst_seq[0, t].item() > 0.5), tick=t)
        if not bool(r.wrote_mask.any().item()):
            no_write_ticks += 1
    C_sm, E_sm = head.sm.snapshot_logical_state()
    eq_err = float(
        max(
            np.max(np.abs(C_sm - C_ref[0].detach().numpy())),
            np.max(np.abs(E_sm - E_ref[0].detach().numpy())),
        )
    )
    assert eq_err < 1e-12, f"Parity failed: {eq_err}"
    assert no_write_ticks > 0, "Expected explicit no-write triggers when eta <= 0"

    # 2. Adversarial Stage 4b verification (0 miswrites) + valid next-tick readout change
    head2 = OnlineModeHCELHead(d_model=8, n_heads=1, j_slots=8, a_lanes=2, b_a=2, m_a=4, k_props=1, route="K")
    with torch.no_grad():
        head2.cel.W0.zero_()
    head2.sync_w0()
    x_probe = torch.zeros((1, 1, 8), dtype=torch.float64)
    k_vec = np_safe_l2_norm(np.array([[1.0, 0.2]], dtype=np.float64))[0]
    k_t = torch.from_numpy(k_vec).view(1, 1, 1, 1, 2).expand(1, 1, 1, 2, 2)

    # Tick 0: negative eta -> no-write (must NOT record trackable proposal)
    eta_neg = torch.full((1, 1, 8, 2, 1), -1.0, dtype=torch.float64)
    r0 = head2.step(x_probe, reset=True, ext_obj_ids=np.array([[77]]), tick=0, override_eta=eta_neg, override_k=k_t, override_q=k_t)
    assert not bool(r0.wrote_mask.any().item())
    p_nw = head2.make_packet(tau_obs=0, label_obj_id=77, label_v=np.array([3.0, 0.0, 0.0, 0.0]))
    st = head2.submit_delayed_labels([p_nw], tick=0)
    assert st["apply_count"] == 0 and st["drop_count"] == 1, f"no-write miswrite! {st}"

    # Tick 1: valid write for obj_id=42 at slot 0 -> before Stage 4b, query is ~0; after Stage 4b, tick 2 readout jumps to target!
    eta_pos = torch.full((1, 1, 8, 2, 1), -4.0, dtype=torch.float64)
    eta_pos[0, 0, 0, 0, 0] = 3.0
    r1 = head2.step(x_probe, reset=False, ext_obj_ids=np.array([[42]]), tick=1, override_eta=eta_pos, override_k=k_t, override_q=k_t)
    y_before = r1.y_read[0, 0, 0].numpy().copy()

    # Submit wrong-object, wrong-epoch, out-of-order (delta=0), and duplicate/conflict checks -> all 0 applies
    p_wrong_obj = head2.make_packet(tau_obs=1, label_obj_id=99, label_v=np.array([2.0, 0.0, 0.0, 0.0]))
    p_wrong_ep = head2.make_packet(tau_obs=1, label_obj_id=42, label_v=np.array([2.0, 0.0, 0.0, 0.0]), session_epoch=999)
    p_too_early = head2.make_packet(tau_obs=1, label_obj_id=42, label_v=np.array([2.0, 0.0, 0.0, 0.0]))
    st = head2.submit_delayed_labels([p_wrong_obj, p_wrong_ep, p_too_early], tick=1)
    assert st["apply_count"] == 0, f"Adversarial leak: {st}"

    # At tick 2 (delta = 1 >= 1), submit valid delayed label -> must apply once, and duplicate at tick 3 drops cleanly
    target_v = np.array([2.5, -1.0, 0.5, 0.0])
    p_valid = head2.make_packet(tau_obs=1, label_obj_id=42, label_v=target_v, lam_corr=0.0, rho_corr=1.0)
    st = head2.submit_delayed_labels([p_valid], tick=2)
    assert st["apply_count"] == 1, f"Expected valid apply: {st}"
    st_dup = head2.submit_delayed_labels([p_valid], tick=3)
    assert st_dup["apply_count"] == 1, f"Duplicate packet applied twice: {st_dup}"

    # Next tick read (query with same k_vec, no write)
    r2 = head2.step(x_probe, reset=False, ext_obj_ids=np.array([[INVALID_OBJ_ID]]), tick=2, override_eta=eta_neg, override_k=k_t, override_q=k_t)
    y_after = r2.y_read[0, 0, 0].numpy().copy()
    assert float(np.linalg.norm(y_after - y_before)) > 0.5 and float(r2.tilde_gamma[0, 0, 0]) > 0.3, (
        f"Next-tick readout did not adapt: before={y_before}, after={y_after}, tg={r2.tilde_gamma[0,0,0]}"
    )

    print(
        f"[OnlineLoop Selftest] PASS | eq_err={eq_err:.2e} | no_write_ticks={no_write_ticks}/12 | "
        f"drops={head2.sm.drop_count} | applies={head2.sm.apply_count} | "
        f"y_before[0]={y_before[0]:.3f} -> y_after[0]={y_after[0]:.3f} (tilde_gamma={float(r2.tilde_gamma[0,0,0]):.3f})"
    )


if __name__ == "__main__":
    run_selftest()
