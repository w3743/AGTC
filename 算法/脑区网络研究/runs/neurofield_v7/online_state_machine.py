"""NeuroField v7: Online Delayed-Label Verified State Machine (v7.0-RC15 §2).

Implements physical-slot stationary online execution without online tensor reordering:
- Ring buffer of capacity W_max + 1 (default 257) storing G_tau, G_tau_inv, and proposal records
- Per-physical-channel metadata (bound_obj_id, slot_gen_id, last_applied_obs_tick)
- Session epoch isolation across Stage 0 resets
- Stage 4b strict 3-step execution:
    4b-1 Read-only pre-check (zero mutation on failure)
    4b-2 Within-batch conflict resolution across (session_epoch, tau_obs, h, p) and (h, a_phys, a_attr, tau_obs)
    4b-3 Strict lexicographic (tau_obs, head_h, prop_p) atomic trace-preserving injection
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

INVALID_OBJ_ID = 0xFFFFFFFF
EPS_NORM = 1e-6
V_MAX_CLIP = 8.0


def np_safe_l2_norm(x: np.ndarray, eps: float = EPS_NORM) -> np.ndarray:
    """NumPy/FP64 safe L2 normalization matching §1.1."""
    x = np.asarray(x, dtype=np.float64)
    s = np.max(np.abs(x), axis=-1, keepdims=True)
    out = np.zeros_like(x, dtype=np.float64)
    nz = s[..., 0] != 0
    if np.any(nz):
        d = np.maximum(s[nz], eps)
        u = x[nz] / d
        e = eps / d
        denom = np.sqrt(np.sum(u * u, axis=-1, keepdims=True) + e * e)
        out[nz] = u / denom
    return out


def np_radial_l2_clip(v: np.ndarray, v_max: float = V_MAX_CLIP) -> np.ndarray:
    """NumPy/FP64 radial L2 clip matching §1.1."""
    v = np.asarray(v, dtype=np.float64)
    s_v = np.max(np.abs(v), axis=-1, keepdims=True)
    out = np.zeros_like(v, dtype=np.float64)
    nz = s_v[..., 0] != 0
    if np.any(nz):
        d_v = np.maximum(s_v[nz], v_max)
        u_v = v[nz] / d_v
        e_v = v_max / d_v
        denom = np.sqrt(np.sum(u_v * u_v, axis=-1, keepdims=True) + e_v * e_v)
        out[nz] = (v_max / denom) * u_v
    return out


@dataclass
class LiveChannelMeta:
    bound_obj_id: int = INVALID_OBJ_ID
    slot_gen_id: int = 0
    last_applied_obs_tick: int = -1


@dataclass
class ProposalRecord:
    obs_j: int = 0
    obs_a: int = 0
    consumed: int = 1
    trackable: int = 0
    obs_obj_id: int = INVALID_OBJ_ID
    obs_slot_gen: int = 0
    obs_k_hat: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))


@dataclass
class RingSlotRecord:
    H: int
    K: int
    b_a: int
    tick_id: int = -1
    session_epoch: int = 0
    valid: int = 0
    G_tau: np.ndarray = field(init=False)
    G_tau_inv: np.ndarray = field(init=False)
    props: list[list[ProposalRecord]] = field(init=False)

    def __post_init__(self) -> None:
        base = np.arange(8, dtype=np.int64)
        self.G_tau = np.broadcast_to(base, (self.H, 8)).copy()
        self.G_tau_inv = np.broadcast_to(base, (self.H, 8)).copy()
        self.props = [
            [ProposalRecord(obs_k_hat=np.zeros(self.b_a, dtype=np.float64)) for _ in range(self.K)]
            for _ in range(self.H)
        ]


@dataclass
class DelayedLabelPacket:
    label_session_epoch: int
    tau_obs: int
    head_h: int
    prop_p: int
    label_obj_id: int
    label_v: np.ndarray
    lam_corr: float
    rho_corr: float


class OnlineCELStateMachine:
    """Reference physical-slot state machine & ring buffer for CEL Mode H (§2)."""

    def __init__(
        self,
        H: int = 8,
        J: int = 8,
        A: int = 4,
        b_a: int = 2,
        m_a: int = 6,
        K: int = 2,
        W_max: int = 256,
        tau: float = 0.25,
        c_a: float = 4.0,
        W0: np.ndarray | None = None,
    ) -> None:
        self.H = H
        self.J = J
        self.A = A
        self.b_a = b_a
        self.m_a = m_a
        self.K = K
        self.W_max = W_max
        self.ring_cap = W_max + 1
        self.tau = float(tau)
        self.c_a = float(c_a)

        if W0 is None:
            self.W0 = np.zeros((H, A, m_a, b_a), dtype=np.float64)
        else:
            self.W0 = np.asarray(W0, dtype=np.float64).copy()

        self.C_phys = np.zeros((H, J, A, b_a, b_a), dtype=np.float64)
        self.E_phys = np.zeros((H, J, A, m_a, b_a), dtype=np.float64)

        base = np.arange(J, dtype=np.int64)
        self.G = np.broadcast_to(base, (H, J)).copy()
        self.G_inv = np.broadcast_to(base, (H, J)).copy()

        self.session_epoch: int = 0
        self.current_tick: int = -1

        self.live: list[list[list[LiveChannelMeta]]] = [
            [[LiveChannelMeta() for _ in range(A)] for _ in range(J)]
            for _ in range(H)
        ]
        self.ring: list[RingSlotRecord] = [RingSlotRecord(H=H, K=K, b_a=b_a) for _ in range(self.ring_cap)]

        self.drop_count: int = 0
        self.conflict_count: int = 0
        self.apply_count: int = 0
        self.write_reject_count: int = 0

    def reset_session(self) -> None:
        self.C_phys.fill(0.0)
        self.E_phys.fill(0.0)
        base = np.arange(self.J, dtype=np.int64)
        self.G = np.broadcast_to(base, (self.H, self.J)).copy()
        self.G_inv = np.broadcast_to(base, (self.H, self.J)).copy()
        self.session_epoch += 1
        for h in range(self.H):
            for i in range(self.J):
                for a in range(self.A):
                    meta = self.live[h][i][a]
                    meta.bound_obj_id = INVALID_OBJ_ID
                    meta.slot_gen_id += 1
                    meta.last_applied_obs_tick = -1
        for slot in self.ring:
            slot.valid = 0

    def step_stages_0_to_4(
        self,
        tick: int,
        reset: bool,
        pi: np.ndarray,
        pi_inv: np.ndarray,
        tilde_lam: np.ndarray,
        rho: np.ndarray,
        g_mask: np.ndarray,
        k_hat: np.ndarray,
        v_tilde: np.ndarray,
        ext_obj_ids: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Execute Stages 0..4 for a single tick using exact stationary physical slots.

        Shapes:
          pi, pi_inv: [H, J]
          tilde_lam, rho: [H, J, A]
          g_mask: [H, J, A, K] (binary 0/1)
          k_hat: [H, K, A, b_a]
          v_tilde: [H, K, A, m_a]
          ext_obj_ids: [H, K] uint32/int64 (defaults to all INVALID_OBJ_ID)
        """
        self.current_tick = int(tick)
        if ext_obj_ids is None:
            ext_obj_ids = np.full((self.H, self.K), INVALID_OBJ_ID, dtype=np.int64)

        # Stage 0: Reset
        if reset:
            self.reset_session()

        # Stage 1: Transport (updates G, G_inv ONLY; zero C/E reordering!)
        new_G = np.empty_like(self.G)
        new_G_inv = np.empty_like(self.G_inv)
        for h in range(self.H):
            new_G[h] = pi[h, self.G[h]]
            new_G_inv[h] = self.G_inv[h, pi_inv[h]]
        self.G = new_G
        self.G_inv = new_G_inv

        # Stage 2: Decay (in logical space -> pull back to stationary physical slots)
        g_arr = np.asarray(g_mask, dtype=np.float64)
        s_hit = 1.0 - np.prod(1.0 - g_arr, axis=-1)
        lam = 1.0 - s_hit * (1.0 - np.asarray(tilde_lam, dtype=np.float64))
        W_tot = np.asarray(rho, dtype=np.float64) * self.c_a * (1.0 - lam)
        g_sum = np.sum(g_arr, axis=-1, keepdims=True)
        denom = g_sum + (g_sum == 0).astype(np.float64)
        omega = W_tot[..., None] * (g_arr / denom)  # [H, J, A, K]

        C_prime_phys = np.empty_like(self.C_phys)
        E_prime_phys = np.empty_like(self.E_phys)
        for h in range(self.H):
            for i in range(self.J):
                j = int(self.G[h, i])
                C_prime_phys[h, i] = lam[h, j, :, None, None] * self.C_phys[h, i]
                E_prime_phys[h, i] = lam[h, j, :, None, None] * self.E_phys[h, i]

        # Build logical views of pre-write decayed state (for Stage 3 readout callers)
        C_prime_log = np.empty_like(self.C_phys)
        E_prime_log = np.empty_like(self.E_phys)
        for h in range(self.H):
            for j in range(self.J):
                i = int(self.G_inv[h, j])
                C_prime_log[h, j] = C_prime_phys[h, i]
                E_prime_log[h, j] = E_prime_phys[h, i]

        # Stage 4: Normal Write & Live Metadata & Ring Recording
        self.C_phys = C_prime_phys.copy()
        self.E_phys = E_prime_phys.copy()

        # Track per-(h, p) hits to determine unique trackability
        hit_counts_hp = np.sum(g_arr > 0.5, axis=(1, 2))  # [H, K]
        channel_unique_trackable = np.zeros((self.H, self.J, self.A), dtype=bool)
        channel_hits_count = np.sum(g_arr > 0.5, axis=-1)  # [H, J, A]

        for h in range(self.H):
            for i in range(self.J):
                j = int(self.G[h, i])
                for a in range(self.A):
                    hits = [p for p in range(self.K) if g_arr[h, j, a, p] > 0.5]
                    dC = np.zeros((self.b_a, self.b_a), dtype=np.float64)
                    dE = np.zeros((self.m_a, self.b_a), dtype=np.float64)
                    for p in hits:
                        om_val = omega[h, j, a, p]
                        kh = k_hat[h, p, a]
                        vt = v_tilde[h, p, a]
                        dC += om_val * np.outer(kh, kh)
                        dE += om_val * np.outer(vt - self.W0[h, a] @ kh, kh)

                    if not (np.all(np.isfinite(dC)) and np.all(np.isfinite(dE))):
                        if len(hits) > 0:
                            self.write_reject_count += 1
                        continue

                    self.C_phys[h, i, a] += dC
                    self.E_phys[h, i, a] += dE

                    if not hits:
                        continue

                    meta = self.live[h][i][a]
                    hit_ids = [int(ext_obj_ids[h, p]) for p in hits]
                    has_invalid = any(oid == INVALID_OBJ_ID for oid in hit_ids)
                    distinct_ids = set(hit_ids)

                    if has_invalid or len(distinct_ids) > 1:
                        meta.bound_obj_id = INVALID_OBJ_ID
                        meta.slot_gen_id += 1
                        meta.last_applied_obs_tick = -1
                    else:
                        obj_id = hit_ids[0]
                        if meta.bound_obj_id != obj_id:
                            meta.bound_obj_id = obj_id
                            meta.slot_gen_id += 1
                            meta.last_applied_obs_tick = -1
                        channel_unique_trackable[h, j, a] = True

        # Populate ring buffer slot at tick % (W_max + 1)
        rec = self.ring[tick % self.ring_cap]
        rec.tick_id = int(tick)
        rec.session_epoch = self.session_epoch
        rec.valid = 1
        rec.G_tau = self.G.copy()
        rec.G_tau_inv = self.G_inv.copy()

        for h in range(self.H):
            for p in range(self.K):
                pr = rec.props[h][p]
                pr.obs_j = 0
                pr.obs_a = 0
                pr.consumed = 1
                pr.trackable = 0
                pr.obs_obj_id = INVALID_OBJ_ID
                pr.obs_slot_gen = 0
                pr.obs_k_hat.fill(0.0)

                if hit_counts_hp[h, p] != 1:
                    continue
                coords = np.argwhere(g_arr[h, :, :, p] > 0.5)
                j_star, a_star = int(coords[0, 0]), int(coords[0, 1])
                if channel_hits_count[h, j_star, a_star] != 1:
                    continue
                if not channel_unique_trackable[h, j_star, a_star]:
                    continue
                i_phys = int(self.G_inv[h, j_star])
                meta = self.live[h][i_phys][a_star]
                pr.obs_j = j_star
                pr.obs_a = a_star
                pr.consumed = 0
                pr.trackable = 1
                pr.obs_obj_id = meta.bound_obj_id
                pr.obs_slot_gen = meta.slot_gen_id
                pr.obs_k_hat = np.asarray(k_hat[h, p, a_star], dtype=np.float64).copy()

        return {"C_prime": C_prime_log, "E_prime": E_prime_log}

    def step_stage_4b(self, packets: Sequence[DelayedLabelPacket], tick: int | None = None) -> dict[str, int]:
        """Execute Stage 4b 3-step delayed-label verification & atomic trace-preserving update."""
        t = self.current_tick if tick is None else int(tick)

        # --- Step 4b-1: Read-only pre-check ---
        survivors: list[DelayedLabelPacket] = []
        for pkt in packets:
            tau_obs = int(pkt.tau_obs)
            delta = t - tau_obs
            if (
                tau_obs < 0
                or delta < 1
                or delta > self.W_max
                or int(pkt.label_session_epoch) != self.session_epoch
                or not (0 <= int(pkt.head_h) < self.H)
                or not (0 <= int(pkt.prop_p) < self.K)
                or not np.isfinite(pkt.lam_corr)
                or not np.isfinite(pkt.rho_corr)
                or not (0.0 <= float(pkt.lam_corr) <= 1.0)
                or not (0.0 <= float(pkt.rho_corr) <= 1.0)
                or not np.all(np.isfinite(pkt.label_v))
            ):
                self.drop_count += 1
                continue

            rec = self.ring[tau_obs % self.ring_cap]
            if (
                rec.valid != 1
                or rec.tick_id != tau_obs
                or rec.session_epoch != int(pkt.label_session_epoch)
            ):
                self.drop_count += 1
                continue

            pr = rec.props[int(pkt.head_h)][int(pkt.prop_p)]
            if (
                pr.trackable != 1
                or pr.consumed != 0
                or pr.obs_obj_id != int(pkt.label_obj_id)
            ):
                self.drop_count += 1
                continue

            survivors.append(pkt)

        if not survivors:
            return {
                "drop_count": self.drop_count,
                "conflict_count": self.conflict_count,
                "apply_count": self.apply_count,
            }

        # --- Step 4b-2: Within-batch live-packet conflict resolution ---
        key1_list = []
        key2_list = []
        for pkt in survivors:
            tau_obs = int(pkt.tau_obs)
            h = int(pkt.head_h)
            p = int(pkt.prop_p)
            rec = self.ring[tau_obs % self.ring_cap]
            pr = rec.props[h][p]
            a_phys = int(rec.G_tau_inv[h, pr.obs_j])
            key1_list.append((int(pkt.label_session_epoch), tau_obs, h, p))
            key2_list.append((h, a_phys, int(pr.obs_a), tau_obs))

        c1 = Counter(key1_list)
        c2 = Counter(key2_list)

        non_conflicted: list[DelayedLabelPacket] = []
        for pkt, k1, k2 in zip(survivors, key1_list, key2_list):
            if c1[k1] > 1 or c2[k2] > 1:
                self.conflict_count += 1
                rec = self.ring[int(pkt.tau_obs) % self.ring_cap]
                rec.props[int(pkt.head_h)][int(pkt.prop_p)].consumed = 1
            else:
                non_conflicted.append(pkt)

        # --- Step 4b-3: Strict lexicographic (tau_obs, head_h, prop_p) atomic execution ---
        ordered = sorted(non_conflicted, key=lambda x: (int(x.tau_obs), int(x.head_h), int(x.prop_p)))
        for pkt in ordered:
            tau_obs = int(pkt.tau_obs)
            h = int(pkt.head_h)
            p = int(pkt.prop_p)
            rec = self.ring[tau_obs % self.ring_cap]
            pr = rec.props[h][p]
            a_phys = int(rec.G_tau_inv[h, pr.obs_j])
            a_attr = int(pr.obs_a)
            meta = self.live[h][a_phys][a_attr]

            if (
                meta.bound_obj_id != int(pkt.label_obj_id)
                or meta.slot_gen_id != pr.obs_slot_gen
                or tau_obs <= meta.last_applied_obs_tick
                or not np.all(np.isfinite(pr.obs_k_hat))
            ):
                self.drop_count += 1
                continue

            v_tilde_corr = np_radial_l2_clip(np.asarray(pkt.label_v, dtype=np.float64))
            lam_c = float(pkt.lam_corr)
            rho_c = float(pkt.rho_corr)
            omega_corr = rho_c * self.c_a * (1.0 - lam_c)
            k = pr.obs_k_hat
            W0_slice = self.W0[h, a_attr]

            C_next = lam_c * self.C_phys[h, a_phys, a_attr] + omega_corr * np.outer(k, k)
            E_next = lam_c * self.E_phys[h, a_phys, a_attr] + omega_corr * np.outer(v_tilde_corr - W0_slice @ k, k)
            if not (np.all(np.isfinite(C_next)) and np.all(np.isfinite(E_next))):
                self.drop_count += 1
                continue

            self.C_phys[h, a_phys, a_attr] = C_next
            self.E_phys[h, a_phys, a_attr] = E_next
            pr.consumed = 1
            meta.last_applied_obs_tick = tau_obs
            self.apply_count += 1

        return {
            "drop_count": self.drop_count,
            "conflict_count": self.conflict_count,
            "apply_count": self.apply_count,
        }

    def snapshot_logical_state(self) -> tuple[np.ndarray, np.ndarray]:
        C_log = np.empty_like(self.C_phys)
        E_log = np.empty_like(self.E_phys)
        for h in range(self.H):
            for j in range(self.J):
                i = int(self.G_inv[h, j])
                C_log[h, j] = self.C_phys[h, i]
                E_log[h, j] = self.E_phys[h, i]
        return C_log, E_log
