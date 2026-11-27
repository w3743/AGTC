"""Offline Optdigits cores for fixed-K5 within-step message refresh."""

import torch
from torch import Tensor

from freetopo_can import CANState, StepOutput
from optdigits_k_schedule_study import build_optdigits_freetopo
from public_sequence_bench import SequenceFreeTopo


class TwoPhaseSequenceFreeTopo(SequenceFreeTopo):
    """Use route ranks 1–2 as early senders and ranks 3–5 as late receivers."""

    refresh_messages = False

    def _message_context(self, q: Tensor, messages: Tensor, edges: Tensor) -> Tensor:
        dynamic = self._dynamic(q, self._keys(messages))
        packed = torch.bmm(dynamic * edges, messages) * self.message_scale
        return torch.bmm(packed.transpose(0, 1), self.U.transpose(1, 2))

    def _publish_step(self, state, gate, delta):
        h = state.h + gate * delta.transpose(0, 1)
        candidate = torch.bmm(h.transpose(0, 1), self.V.transpose(1, 2)).transpose(0, 1)
        m = state.m + gate * (candidate - state.m)
        return h, m

    def step(self, obs, state: CANState, lesion_mask=None, *, noise=None,
             route_indices: Tensor | None = None) -> StepOutput:
        z, state, error_scores, (delta_thresh, delta_beta, delta_lam, read_gain) = self._inputs(obs, state)
        state, hard, probs, indices, hard_det = self._route(
            z, state, lesion_mask, error_scores, route_indices, delta_thresh)
        gate = hard.to(z.dtype)
        if self.training:
            p_st = (probs * self.K).clamp(max=1.0)
            gate = gate + (p_st - p_st.detach())
        gate = gate.unsqueeze(-1)

        sensory = z.unsqueeze(0) * self.E.T[:, None, :, None]
        x = torch.bmm(sensory.flatten(2), self.P.transpose(1, 2))
        previous = state.h.transpose(0, 1)
        query_input = torch.cat((x, previous), dim=-1)
        q = torch.bmm(query_input, self.W_q.transpose(1, 2)).transpose(0, 1)
        edges, alpha = self.A, self.alpha
        fast_w, read = self._fast_weight_step(
            query_input, state.fast_w, gate=gate, delta_beta=delta_beta, delta_lam=delta_lam)

        c = self._message_context(q, state.m, edges) + read
        delta = self._cell(x, c, previous, self.W_cell, self.b_cell, alpha)
        base_h, base_m = self._publish_step(state, gate, delta)

        early = torch.zeros_like(hard).scatter(1, indices[:, :2], True) & hard
        late = torch.zeros_like(hard).scatter(1, indices[:, 2:], True) & hard
        sender_messages = torch.where((early & self.refresh_messages).unsqueeze(-1), base_m, state.m)
        late_c = self._message_context(q, sender_messages, edges) + read
        late_delta = self._cell(x, late_c, previous, self.W_cell, self.b_cell, alpha)
        late_h, late_m = self._publish_step(state, gate, late_delta)

        # Commit one candidate per module. Sleeping modules keep the baseline straight-through gradient.
        h = torch.where(late.unsqueeze(-1), late_h, base_h)
        m = torch.where(late.unsqueeze(-1), late_m, base_m)
        return self._read(CANState(h, m, state.ema, fast_w), hard, probs, noise, hard_det, read_gain)

    @torch.no_grad()
    def step_sparse_cpu(self, obs, state: CANState, lesion_mask=None) -> StepOutput:
        if self.training or state.h.device.type != "cpu" or state.h.shape[0] != 1:
            raise ValueError("step_sparse_cpu requires eval() and a single CPU sample")
        return self.step(obs, state, lesion_mask)


def build_core(arm: str, classes: int, patch_size: int) -> SequenceFreeTopo:
    if arm == "old":
        return build_optdigits_freetopo(5, classes, patch_size)
    if arm not in ("stale", "fresh"):
        raise ValueError(f"Unknown two-phase arm: {arm}")
    model = build_optdigits_freetopo(5, classes, patch_size, model_class=TwoPhaseSequenceFreeTopo)
    model.refresh_messages = arm == "fresh"
    return model
