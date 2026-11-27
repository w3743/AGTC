"""Checks for the offline Optdigits variable-cardinality route."""

import math
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from optdigits_freek_core import build_core, sparsemax
from optdigits_k_schedule_study import build_optdigits_freetopo
from public_sequence_bench import forward


def setUpModule():
    torch.set_num_threads(1)


class FreeKCoreTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(29)
        self.sequence = self.randn(3, 4, 8)
        self.obs = {"patch": self.sequence[:, 0]}

    def randn(self, *size):
        return torch.randn(*size, dtype=torch.float64, generator=self.rng)

    @staticmethod
    def build(arm, **kwargs):
        torch.manual_seed(5)
        return build_core(arm, 3, 8, **kwargs).double()

    def test_sparsemax_simplex_support_and_shift(self):
        scores = torch.full((3, 16), -2.0, dtype=torch.float64)
        scores[0].fill_(0.0)
        scores[1, :2] = torch.tensor([1.0, 0.0])
        scores[2, :3] = torch.tensor([0.5, 0.25, 0.0])
        probs = sparsemax(scores)
        torch.testing.assert_close(probs.sum(-1), torch.ones(3, dtype=scores.dtype))
        torch.testing.assert_close((probs > 0).sum(-1), torch.tensor([16, 1, 3]))
        torch.testing.assert_close(probs[0], torch.full_like(probs[0], 1 / 16))
        torch.testing.assert_close(probs[1, :2], torch.tensor([1.0, 0.0], dtype=scores.dtype))
        torch.testing.assert_close(probs[2, :3], torch.tensor([7, 4, 1], dtype=scores.dtype) / 12)
        torch.testing.assert_close(sparsemax(scores + 1024.0), probs, rtol=0, atol=0)

    def checked_train(self, model):
        torch.manual_seed(31)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        logits, next_loss, route_loss, mean_k = forward(model.train(), self.sequence)
        loss = F.cross_entropy(logits, torch.tensor([0, 1, 2])) + 0.1 * next_loss + 0.1 * route_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        return logits.detach(), loss.detach(), mean_k, torch.get_rng_state()

    def test_old_and_matched_k5_equal_original_update(self):
        torch.manual_seed(5)
        original = build_optdigits_freetopo(5, 3, 8).double()
        models = (self.build("old5"), self.build("match5"), self.build("fixed_matched", fixed_k=5))
        expected = self.checked_train(original)
        for model in models:
            torch.testing.assert_close(self.checked_train(model), expected, rtol=0, atol=0)
            torch.testing.assert_close(model.state_dict(), original.state_dict(), rtol=0, atol=0)

    def test_free_only_changes_forward_mask_and_leaves_shared_gradients(self):
        old, free = (self.build(arm) for arm in ("old5", "free"))
        torch.testing.assert_close(old.state_dict(), free.state_dict(), rtol=0, atol=0)
        self.assertEqual(free.A.diag().count_nonzero().item(), 0)
        self.assertFalse(free.use_adaptive_k)
        self.assertEqual(free.message_scale, 1 / math.sqrt(5))
        state = free.initial_state(3)
        indices = torch.arange(5).unsqueeze(0)
        with torch.no_grad():
            for model in (old, free):
                model.router[-1].weight.zero_()
                model.router[-1].bias[5:].fill_(-1.0)
        noise_std = free.route_noise_std
        free.route_noise_std = 0
        reference = old.step(self.obs, state, route_indices=indices)
        actual = free.step(self.obs, state)
        free.route_noise_std = noise_std
        torch.testing.assert_close(reference, actual, rtol=0, atol=0)
        gradient = torch.autograd.grad(actual.state.h[~actual.awake].sum(), free.router[-1].bias)[0]
        expected_gradient = torch.autograd.grad(reference.state.h[~reference.awake].sum(), old.router[-1].bias)[0]
        self.assertGreater(gradient.abs().amax().item(), 0)
        torch.testing.assert_close(gradient, expected_gradient, rtol=0, atol=0)

        for key in ("h", "m", "fast_w"):
            changed = getattr(actual.state, key).ne(getattr(state, key)).flatten(2).any(-1)
            torch.testing.assert_close(changed, actual.awake)
        free_train = self.checked_train(free)
        old_train = self.checked_train(old)
        self.assertTrue(free_train[1].isfinite())
        torch.testing.assert_close(free_train[-1], old_train[-1], rtol=0, atol=0)

    def test_training_uses_one_noise_draw_and_eval_uses_clean_scores(self):
        model = self.build("free")
        state = model.initial_state(3)
        scores = torch.zeros_like(state.m[:, :, 0])
        noise = torch.zeros_like(scores)
        noise[:, 7] = 1.25 / model.route_noise_std
        with patch.object(model, "_scores", return_value=scores), patch.object(
                torch, "randn_like", return_value=noise) as draw:
            actual = model.step(self.obs, state)
            self.assertTrue(actual.hard_det.all())
            self.assertTrue(actual.awake[:, 7].all())
            self.assertEqual(actual.awake.sum().item(), 3)
            torch.testing.assert_close(actual.wake_probs, scores.softmax(-1))
            draw.assert_called_once_with(scores)
            model.eval()
            clean = model.step(self.obs, state)
            self.assertTrue(clean.awake.all())
            torch.testing.assert_close(clean.awake, clean.hard_det)
            draw.assert_called_once()

    @torch.no_grad()
    def test_eval_override_keeps_rank_and_lesions_do_not_backfill(self):
        model = self.build("free")
        state = model.initial_state(3)
        with self.assertRaises(ValueError):
            model.step(self.obs, state, override_k=5)
        model.eval()
        scores = torch.arange(16, dtype=state.h.dtype).roll(shifts=3).unsqueeze(0).expand(3, -1)
        scores = scores * 0.1
        ranks = scores.argsort(descending=True)
        counts = torch.tensor([1, 5, 16])
        expected = torch.zeros_like(scores, dtype=torch.bool).scatter(
            1, ranks, torch.arange(16) < counts[:, None])
        lesion = torch.zeros(16, dtype=torch.bool)
        lesion[ranks[0, 0]] = True
        with patch.object(model, "_scores", return_value=scores):
            actual = model.step(self.obs, state, override_k=counts)
            torch.testing.assert_close(actual.awake, expected)
            torch.testing.assert_close(actual.hard_det, expected)
            self.assertTrue((model.step(self.obs, state, override_k=4).awake.sum(-1) == 4).all())
            muted = model.step(self.obs, state, lesion, override_k=counts)
            torch.testing.assert_close(muted.awake, expected & ~lesion)
            torch.testing.assert_close(muted.wake_probs, scores.softmax(-1).masked_fill(lesion, 0))
            expected_free = sparsemax(scores) > 0
            torch.testing.assert_close(model.step(self.obs, state).awake, expected_free)
        for invalid in (0, 17, torch.tensor([1, 2]), torch.tensor([0, 2, 3])):
            with self.assertRaises(ValueError):
                model.step(self.obs, state, override_k=invalid)
        with self.assertRaises(TypeError):
            model.step(self.obs, state, override_k=torch.tensor(2.1))

    @torch.no_grad()
    def test_single_sample_sparse_cpu_uses_selected_modules(self):
        model = self.build("free").eval()
        obs = {"patch": self.sequence[:1, 0]}
        state = model.step(obs, model.initial_state(1)).state
        scores = torch.zeros(1, 16, dtype=state.h.dtype)
        scores[0, 0] = 1.0
        lesion = torch.arange(16) == 0
        for mask, count in ((None, 1), (lesion, 0)):
            with patch.object(model, "_scores", return_value=scores):
                dense = model.step(obs, state, mask)
                with patch.object(model, "_cell", wraps=model._cell) as cell:
                    sparse = model.step_sparse_cpu(obs, state, mask)
                    if count:
                        self.assertEqual(cell.call_args.args[0].shape[0], count)
                    else:
                        cell.assert_not_called()
                self.assertEqual(sparse.awake.sum().item(), count)
                torch.testing.assert_close(sparse, dense)

    def test_matched_fixed_counts_and_same_surrogate(self):
        old = self.build("old5")
        for k in (1, 8, 16):
            with self.subTest(k=k):
                fixed = self.build("fixed_matched", fixed_k=k)
                self.assertEqual(fixed.K, old.K)
                self.assertEqual(fixed.message_scale, old.message_scale)
                self.assertFalse(fixed.use_adaptive_k)
                state = fixed.initial_state(3)
                z, next_state, errors, _ = fixed._inputs(self.obs, state)
                scores = fixed._scores(z, next_state.m)
                self.assertIsNone(errors)
                noise = self.randn(*scores.shape)
                rank = (scores + fixed.route_noise_std * noise).topk(k, dim=-1).indices
                with patch.object(torch, "randn_like", return_value=noise) as draw:
                    actual = fixed.step(self.obs, state)
                    draw.assert_called_once()
                expected = old.step(self.obs, state, route_indices=rank)
                torch.testing.assert_close(actual.awake, expected.awake)
                torch.testing.assert_close(actual.wake_probs, expected.wake_probs)
                torch.testing.assert_close(actual.state, expected.state, rtol=0, atol=0)
                torch.testing.assert_close(actual.hard_det.sum(-1), torch.full((3,), k))
                actual_grad = torch.autograd.grad(actual.state.h.sum(), fixed.router[-1].bias)[0]
                expected_grad = torch.autograd.grad(expected.state.h.sum(), old.router[-1].bias)[0]
                torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
