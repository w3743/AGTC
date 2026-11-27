"""CPU checks of forward masking, gradient probing and paired rewiring."""

import unittest

import torch
from torch.nn.utils import parametrize

from internal_rewire import attach_rewire
from optdigits_k_schedule_study import build_optdigits_freetopo, forward


def build(arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        model = build_optdigits_freetopo(5, 10, 4)
    rng = torch.random.get_rng_state()
    controller = attach_rewire(model, arm, seed=24)
    assert torch.equal(torch.random.get_rng_state(), rng)
    return model, controller


def both(mask):
    return mask.repeat(1, 2, 1)


class InternalRewireTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_common_initialization_and_untouched_paths(self):
        dense, control = build("dense")
        self.assertIsNone(control.mask)
        self.assertFalse(parametrize.is_parametrized(dense))
        original = dense.state_dict()
        new_dense, _ = build("dense")
        new_dense.load_state_dict(original, strict=True)
        reference = None
        for arm in ("fixed", "random", "gradient"):
            model, control = build(arm)
            mask = control.mask
            d = model.d
            self.assertEqual(mask.shape, (16, 12, 12))
            self.assertTrue(mask.sum(-1).eq(4).all())
            if reference is None:
                reference = mask.clone()
            self.assertTrue(torch.equal(reference, mask))
            self.assertTrue(torch.equal(model.W_cell[..., :-d], dense.W_cell[..., :-d]))
            expected = dense.W_cell[..., -d:].masked_fill(~both(mask), 0)
            self.assertTrue(torch.equal(expected, model.W_cell[..., -d:]))
            state = model.state_dict()
            for key in original.keys() - {"W_cell"}:
                self.assertTrue(torch.equal(state[key], original[key]), key)

    def test_gradient_growth_and_adam_slots(self):
        model, control = build("gradient")
        raw = model.parametrizations.W_cell.original
        d = model.d
        optimizer = torch.optim.AdamW(model.parameters(), lr=0, amsgrad=True)
        before = control.mask.clone()
        # This linear objective gives an exactly known derivative at every
        # effective weight, including both branches of dormant edges.
        score = torch.arange(1, raw.numel() + 1, dtype=raw.dtype).reshape_as(raw)
        with control.capture_gradients(2, 2):
            (model.W_cell * score).sum().backward()
        self.assertTrue(torch.equal(raw.grad[..., :-d], score[..., :-d]))
        expected_grad = score[..., -d:].masked_fill(~both(before), 0)
        self.assertTrue(torch.equal(raw.grad[..., -d:], expected_grad))
        optimizer.step()
        self.assertEqual(control.maybe_rewire(optimizer, 1, 2), 0)
        self.assertTrue(torch.equal(before, control.mask))
        before_weight = raw.detach().clone()
        before_state = {key: value.clone() for key, value in optimizer.state[raw].items()}
        rng = torch.random.get_rng_state()
        self.assertEqual(control.maybe_rewire(optimizer, 2, 2), 16 * 12)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        dropped = before & ~control.mask
        grown = control.mask & ~before
        self.assertTrue(dropped.sum(-1).eq(1).all())
        self.assertTrue(grown.sum(-1).eq(1).all())
        self.assertTrue(control.mask.sum(-1).eq(4).all())
        hidden = before_weight[..., -d:]
        strength = (hidden[:, :d].abs() + hidden[:, d:].abs()).masked_fill(~before, torch.inf)
        self.assertTrue(dropped.gather(-1, strength.argmin(-1, keepdim=True)).all())
        expected_grown = (~before).long() * torch.arange(1, d + 1)
        self.assertTrue(grown.gather(-1, expected_grown.argmax(-1, keepdim=True)).all())
        reset = both(dropped | grown)
        self.assertTrue(torch.equal(raw[..., -d:], hidden.masked_fill(reset, 0)))
        for key, value in optimizer.state[raw].items():
            expected = before_state[key].clone()
            if expected.ndim:
                expected[..., -d:].masked_fill_(reset, 0)
            self.assertTrue(torch.equal(value, expected), key)

    def test_random_replays_and_deletes_the_same_weak_edges(self):
        first, first_control = build("random")
        second, second_control = build("random")
        initial = first_control.mask.clone()
        d = first.d
        weights = first.W_cell[..., -d:]
        strength = (weights[:, :d].abs() + weights[:, d:].abs()).masked_fill(~initial, torch.inf)
        rng = torch.random.get_rng_state()
        for model, control in ((first, first_control), (second, second_control)):
            optimizer = torch.optim.AdamW(model.parameters())
            self.assertEqual(control.maybe_rewire(optimizer, 2, 2), 16 * 12)
            dropped = initial & ~control.mask
            grown = ~initial & control.mask
            self.assertTrue(dropped.gather(-1, strength.argmin(-1, keepdim=True)).all())
            self.assertTrue(grown.sum(-1).eq(1).all())
        self.assertTrue(torch.equal(first_control.mask, second_control.mask))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))

    def test_sequence_gradient_probe_has_no_forward_or_gradient_leakage(self):
        fixed, _ = build("fixed")
        model, control = build("gradient")
        x = torch.randn(3, 8, 4, generator=torch.Generator().manual_seed(103))
        fixed.route_noise_std = model.route_noise_std = 0
        fixed_logits = forward(fixed, x)[0]
        fixed_logits.square().mean().backward()
        with control.capture_gradients(1, 1):
            logits = forward(model, x)[0]
            logits.square().mean().backward()
        self.assertTrue(torch.equal(fixed_logits, logits))
        for (first_name, first), (second_name, second) in zip(fixed.named_parameters(), model.named_parameters()):
            self.assertEqual(first_name, second_name)
            if first.grad is None:
                self.assertIsNone(second.grad)
            else:
                self.assertTrue(torch.equal(first.grad, second.grad), first_name)
        probe = control._masking.probe_gradient
        self.assertTrue(probe.masked_select(~both(control.mask)).abs().sum() > 0)

    def test_shuffle_preserves_paired_weights_and_restores_after_exception(self):
        model, control = build("fixed")
        model.eval()
        d = model.d
        x = torch.randn(3, 8, 4, generator=torch.Generator().manual_seed(57))
        rng = torch.random.get_rng_state()
        before_mask = control.mask.clone()
        before_weight = model.W_cell.detach().clone()
        with torch.no_grad():
            before_logits = forward(model, x)[0]
            with self.assertRaisesRegex(RuntimeError, "intentional exit"):
                with control.shuffled(seed=4):
                    mask = control.mask
                    self.assertTrue((mask != before_mask).any(-1).all())
                    self.assertTrue(mask.sum(-1).eq(4).all())
                    weight = model.W_cell
                    self.assertTrue(torch.equal(before_weight[..., :-d], weight[..., :-d]))
                    for module in range(model.M):
                        for row in range(d):
                            slot = [row, row + d]
                            before = before_weight[module, slot, -d:][:, before_mask[module, row]]
                            after = weight[module, slot, -d:][:, mask[module, row]]
                            self.assertCountEqual(before.T.tolist(), after.T.tolist())
                    self.assertFalse(torch.equal(before_logits, forward(model, x)[0]))
                    raise RuntimeError("intentional exit")
            self.assertTrue(torch.equal(before_logits, forward(model, x)[0]))
        self.assertTrue(torch.equal(before_mask, control.mask))
        self.assertTrue(torch.equal(before_weight, model.W_cell))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))


if __name__ == "__main__":
    unittest.main()
