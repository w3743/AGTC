"""Offline Optdigits routing with sparsemax support and fixed-count controls."""

from typing import NamedTuple

import torch
from torch import Tensor

from freetopo_can import CANState, StepOutput
from optdigits_k_schedule_study import build_optdigits_freetopo
from public_sequence_bench import SequenceFreeTopo


def sparsemax(scores: Tensor) -> Tensor:
    """Project each row of scores onto the probability simplex along its last axis."""
    shifted = scores - scores.amax(dim=-1, keepdim=True)
    ordered = shifted.sort(dim=-1, descending=True).values
    ranks = torch.arange(1, scores.shape[-1] + 1, device=scores.device)
    cumulative = ordered.cumsum(dim=-1) - 1
    support_size = (ranks * ordered > cumulative).sum(dim=-1, keepdim=True)
    threshold = cumulative.gather(-1, support_size - 1) / support_size
    return (shifted - threshold).clamp_min(0)


class _EvalCardinality(NamedTuple):
    counts: Tensor


class CardinalitySequenceFreeTopo(SequenceFreeTopo):
    """Change the hard mask while inheriting the original K5 surrogate and recurrence."""

    fixed_route_k: int | None = None

    def step(self, obs, state: CANState, lesion_mask=None, *, noise=None,
             route_indices: Tensor | None = None, override_k: int | Tensor | None = None) -> StepOutput:
        route = route_indices
        if override_k is not None:
            if self.training or self.fixed_route_k is not None or route_indices is not None:
                raise ValueError("override_k requires free routing in eval() without route_indices")
            if type(override_k) is int:
                if not 1 <= override_k <= self.M:
                    raise ValueError(f"override_k must be in [1, {self.M}]")
                counts = state.h.new_full((), override_k, dtype=torch.long)
            elif isinstance(override_k, Tensor) and override_k.dtype in (
                    torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
                if override_k.shape not in (torch.Size(), torch.Size([state.h.shape[0]])):
                    raise ValueError("override_k must be scalar or have shape [batch]")
                if bool(((override_k < 1) | (override_k > self.M)).any()):
                    raise ValueError(f"override_k must be in [1, {self.M}]")
                counts = override_k.to(device=state.h.device, dtype=torch.long)
            else:
                raise TypeError("override_k must contain integers")
            route = _EvalCardinality(counts.reshape(-1, 1))
        return super().step(obs, state, lesion_mask, noise=noise, route_indices=route)

    def _hard_route(self, scores, cardinality):
        hard = torch.zeros_like(scores, dtype=torch.bool)
        if cardinality is not None:
            indices = scores.argsort(dim=-1, descending=True, stable=True)
            keep = torch.arange(self.M, device=scores.device) < cardinality.counts
            return hard.scatter(1, indices, keep.expand_as(hard)), indices
        if self.fixed_route_k is not None:
            indices = scores.topk(self.fixed_route_k, dim=-1).indices
            return hard.scatter(1, indices, True), indices
        return sparsemax(scores) > 0, None

    def _route(self, z, state, lesion_mask, error_scores=None, route_indices=None,
               delta_thresh=None):
        if isinstance(route_indices, Tensor):
            return super()._route(z, state, lesion_mask, error_scores, route_indices, delta_thresh)

        scores = self._scores(z, state.m)
        if error_scores is not None:
            scores = scores + error_scores
        probs = scores.softmax(dim=-1)
        hard_det, indices = self._hard_route(scores, route_indices)
        hard = hard_det
        if self.training and self.route_noise_std:
            routed_scores = scores + self.route_noise_std * torch.randn_like(scores)
            hard, indices = self._hard_route(routed_scores, None)

        # Match the parent route's post-selection lesion handling with no backfill.
        if lesion_mask is not None:
            lesion_mask = lesion_mask.to(device=z.device, dtype=torch.bool)
            hard = hard & ~lesion_mask
            hard_det = hard_det & ~lesion_mask
            probs = probs.masked_fill(lesion_mask, 0)
            fast_w = state.fast_w
            if fast_w is not None:
                fast_w = fast_w.masked_fill(lesion_mask[:, None, None], 0)
            state = state._replace(h=state.h.masked_fill(lesion_mask[:, None], 0),
                                   m=state.m.masked_fill(lesion_mask[:, None], 0), fast_w=fast_w)
        return state, hard, probs, indices, hard_det

    @torch.no_grad()
    def step_sparse_cpu(self, obs, state: CANState, lesion_mask=None) -> StepOutput:
        if self.fixed_route_k is not None:
            return super().step_sparse_cpu(obs, state, lesion_mask)
        if self.training or state.h.device.type != "cpu" or state.h.shape[0] != 1:
            raise ValueError("step_sparse_cpu requires eval() and a single CPU sample")
        return self.step(obs, state, lesion_mask)


def build_core(arm: str, classes: int, patch_size: int, *,
               fixed_k: int | None = None) -> SequenceFreeTopo:
    if arm == "fixed_matched":
        if type(fixed_k) is not int or not 1 <= fixed_k <= 16:
            raise ValueError("fixed_matched requires fixed_k in [1, 16]")
    elif fixed_k is not None:
        raise ValueError("fixed_k is only supported for fixed_matched")
    if arm in ("old5", "match5") or (arm == "fixed_matched" and fixed_k == 5):
        return build_optdigits_freetopo(5, classes, patch_size)
    if arm not in ("free", "fixed_matched"):
        raise ValueError(f"Unknown free-K arm: {arm}")
    model = build_optdigits_freetopo(5, classes, patch_size, model_class=CardinalitySequenceFreeTopo)
    model.fixed_route_k = fixed_k
    return model
