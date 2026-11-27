"""Paired sparse hidden-to-cell connectivity for the FreeTopo experiments."""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn.utils import parametrize


ARMS = ("dense", "fixed", "random", "gradient")


def _cpu_generator(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def _source_order(shape, generator):
    return torch.rand(shape, generator=generator, device="cpu").argsort(dim=-1)


def _both_branches(indices):
    return torch.cat((indices, indices), dim=1)


class _HiddenMask(nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.register_buffer("mask", mask)
        self.capture = False
        self.probe_gradient = None

    def _save_gradient(self, gradient):
        if self.probe_gradient is None:
            self.probe_gradient = gradient.detach().clone()
        else:
            self.probe_gradient.add_(gradient.detach())

    def forward(self, weight):
        hidden_start = 2 * self.mask.shape[-1]
        hidden = weight[..., hidden_start:].masked_fill(~_both_branches(self.mask), 0)
        # The effective weight derivative also covers currently zero edges. The
        # masked_fill backward still sends zero gradients to their raw weights.
        if self.capture and hidden.requires_grad:
            hidden.register_hook(self._save_gradient)
        return torch.cat((weight[..., :hidden_start], hidden), dim=-1)


class InternalRewire:
    def __init__(self, model, arm, masking, generator):
        self.model = model
        self.arm = arm
        self._masking = masking
        self._generator = generator
        self._probe_step = None

    @property
    def mask(self):
        """Live [module, receiver, source] Boolean support, or None for dense."""
        return None if self._masking is None else self._masking.mask

    @property
    def _parameter(self):
        return self.model.parametrizations.W_cell.original

    def _scheduled(self, step, interval):
        if step < 1 or interval < 1:
            raise ValueError("Expected a positive 1-based optimizer step and interval")
        return self.arm in ("random", "gradient") and step % interval == 0

    @contextmanager
    def capture_gradients(self, step, interval):
        """Cache the effective weight over one forward/backward pass and probe on schedule."""
        scheduled = self._scheduled(step, interval)
        if self._masking is None:
            yield
            return
        capture = scheduled and self.arm == "gradient"
        self._probe_step = step if capture else None
        self._masking.probe_gradient = None
        self._masking.capture = capture
        try:
            with parametrize.cached():
                yield
        finally:
            self._masking.capture = False

    @torch.no_grad()
    def maybe_rewire(self, optimizer, step, interval):
        """After the optimizer step, replace one incoming edge per row when scheduled."""
        if not self._scheduled(step, interval):
            return 0
        mask = self.mask
        d = mask.shape[-1]
        hidden_weight = self._parameter[..., -d:]
        # Permuting the order makes tied scores and uniform selections use
        # the same private random stream across devices.
        order = _source_order(mask.shape, self._generator).to(mask.device)
        ordered_mask = mask.gather(-1, order)
        strength = (hidden_weight[:, :d].abs() + hidden_weight[:, d:].abs()).gather(-1, order)
        drop_position = strength.masked_fill(~ordered_mask, torch.inf).argmin(-1, keepdim=True)
        if self.arm == "gradient":
            probe = self._masking.probe_gradient
            if self._probe_step != step or probe is None:
                raise RuntimeError("Capture the current forward and backward before gradient rewiring")
            self._probe_step = None
            self._masking.probe_gradient = None
            growth = (probe[:, :d].abs() + probe[:, d:].abs()).gather(-1, order)
            grow_position = growth.masked_fill(ordered_mask, -torch.inf).argmax(-1, keepdim=True)
        else:
            grow_position = (~ordered_mask).int().argmax(-1, keepdim=True)
        drop = order.gather(-1, drop_position)
        grow = order.gather(-1, grow_position)
        changed = torch.zeros_like(mask).scatter_(-1, drop, True).scatter_(-1, grow, True)
        changed = _both_branches(changed)
        hidden_weight.masked_fill_(changed, 0)
        state = optimizer.state.get(self._parameter, {})
        for value in state.values():
            # Adam's step is a scalar. Its moments have the parameter's layout.
            if isinstance(value, torch.Tensor) and value.shape == self._parameter.shape:
                value[..., -d:].masked_fill_(changed, 0)
        mask.scatter_(-1, drop, False).scatter_(-1, grow, True)
        return mask.shape[0] * d

    @contextmanager
    def shuffled(self, seed):
        """Temporarily permute sources in every row, carrying the two weights together."""
        mask = self.mask
        if mask is None:
            raise ValueError("The wiring intervention requires a sparse arm")
        generator = _cpu_generator(seed)
        original_mask = mask.detach().cpu().clone()
        order = _source_order(mask.shape, generator)
        same_support = original_mask.gather(-1, order).eq(original_mask).all(-1)
        while same_support.any():
            retry_mask = original_mask[same_support]
            order[same_support] = _source_order(retry_mask.shape, generator)
            same_support = original_mask.gather(-1, order).eq(original_mask).all(-1)
        order = order.to(mask.device)
        hidden_weight = self._parameter[..., -mask.shape[-1]:]
        with torch.no_grad():
            saved_mask = mask.clone()
            saved_weight = hidden_weight.clone()
            hidden_weight.copy_(saved_weight.gather(-1, _both_branches(order)))
            mask.copy_(saved_mask.gather(-1, order))
        try:
            with parametrize.cached():
                yield
        finally:
            with torch.no_grad():
                hidden_weight.copy_(saved_weight)
                mask.copy_(saved_mask)


def attach_rewire(model, arm, seed, degree=4):
    """Attach to FreeTopo W_cell after checkpoint loading and before training."""
    if arm not in ARMS:
        raise ValueError(f"Unknown internal wiring arm {arm!r}")
    if parametrize.is_parametrized(model, "W_cell"):
        raise ValueError("W_cell already has a parametrization")
    if arm == "dense":
        return InternalRewire(model, arm, None, None)
    weight = model.W_cell
    d = model.d
    if not 1 <= degree < d or weight.shape != (model.M, 2 * d, 3 * d):
        raise ValueError("Expected W_cell [M, 2*d, 3*d] and 1 <= degree < d")
    # Equal seeds give all sparse arms identical starting support and leave the
    # process generator (minibatches, routing and model initialization) untouched.
    mask = torch.zeros((model.M, d, d), dtype=torch.bool, device="cpu")
    initial_order = _source_order(mask.shape, _cpu_generator(seed))
    mask.scatter_(-1, initial_order[..., :degree], True)
    mask = mask.to(weight.device)
    with torch.no_grad():
        weight[..., -d:].masked_fill_(~_both_branches(mask), 0)
    masking = _HiddenMask(mask)
    parametrize.register_parametrization(model, "W_cell", masking)
    return InternalRewire(model, arm, masking, _cpu_generator(seed + 1))
