"""Causal and straight-through gradient checks for the two-phase Optdigits cores."""

import unittest
from unittest.mock import patch

import torch

from freetopo_can import CANState
from optdigits_twophase_core import build_core
from public_sequence_bench import forward


def setUpModule():
    torch.set_num_threads(1)


class TwoPhaseCoreTests(unittest.TestCase):
    def setUp(self):
        self.models = {}
        for arm in ("old", "stale", "fresh"):
            torch.manual_seed(7)
            self.models[arm] = build_core(arm, classes=3, patch_size=8).double()
        self.rng = torch.Generator().manual_seed(59)

    def random(self, *shape):
        return torch.randn(*shape, dtype=torch.float64, generator=self.rng)

    def nonzero_state(self, batch_size):
        state = self.models["old"].initial_state(batch_size)
        return CANState(*(self.random(*tensor.shape) for tensor in state[:-1]),
                        self.random(batch_size, 8))

    def test_stale_matches_old_forward_and_unselected_router_gradient(self):
        old, stale = (self.models[arm].train() for arm in ("old", "stale"))
        for name, value in old.state_dict().items():
            for arm in ("stale", "fresh"):
                torch.testing.assert_close(self.models[arm].state_dict()[name], value, rtol=0, atol=0)
        self.assertEqual(tuple(old.state_dict()), tuple(self.models["fresh"].state_dict()))
        self.assertEqual(old.A.diagonal().count_nonzero().item(), 0)

        obs = {"patch": self.random(2, 8)}
        state = self.nonzero_state(2)
        rank = torch.tensor([[12, 3, 8, 2, 15], [4, 11, 9, 7, 14]])
        # A sleeping-only loss can reach the router only through the dense straight-through gate.
        gradients = []
        outputs = []
        for model in (old, stale):
            out = model.step(obs, state, route_indices=rank)
            outputs.append(out)
            loss = (out.state.h[~out.awake].sum() + out.state.m[~out.awake].sum()
                    + out.state.fast_w[~out.awake].sum())
            gradients.append(torch.autograd.grad(loss, model.router[-1].bias)[0])
        self.assertGreater(gradients[0].abs().max().item(), 0)
        torch.testing.assert_close(*gradients, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(*outputs, rtol=0, atol=0)

        sequence = self.random(3, 4, 8)
        results, rng_states = [], []
        for model in (old, stale):
            torch.manual_seed(23)
            result = forward(model, sequence)
            results.append(result)
            rng_states.append(torch.get_rng_state())
            logits, next_loss, route_loss, _ = result
            (logits.square().sum() + 0.1 * next_loss + 0.1 * route_loss).backward()
        torch.testing.assert_close(*results, rtol=0, atol=0)
        torch.testing.assert_close(*rng_states, rtol=0, atol=0)
        for (name, parameter), (_, reference) in zip(stale.named_parameters(), old.named_parameters()):
            torch.testing.assert_close(parameter.grad, reference.grad, rtol=1e-10, atol=1e-12, msg=name)

    def test_fresh_changes_late_receivers_only_and_matches_manual_two_pass(self):
        old, stale, fresh = (self.models[arm].eval() for arm in ("old", "stale", "fresh"))
        obs = {"patch": self.random(2, 8)}
        state = self.nonzero_state(2)
        rank = torch.tensor([[12, 3, 8, 2, 15], [4, 11, 9, 7, 14]])
        stale_out = stale.step(obs, state, route_indices=rank)
        fresh_out = fresh.step(obs, state, route_indices=rank)
        torch.testing.assert_close(fresh_out.awake, stale_out.awake)
        torch.testing.assert_close(fresh_out.wake_probs, stale_out.wake_probs, rtol=0, atol=0)
        torch.testing.assert_close(fresh_out.state.ema, stale_out.state.ema, rtol=0, atol=0)
        torch.testing.assert_close(fresh_out.state.fast_w, stale_out.state.fast_w, rtol=0, atol=0)

        first = old.step(obs, state, route_indices=rank[:, :2])
        second = old.step(obs, state._replace(m=first.state.m), route_indices=rank[:, 2:])
        for name in ("h", "m"):
            actual, previous = getattr(fresh_out.state, name), getattr(state, name)
            sync = getattr(stale_out.state, name)
            torch.testing.assert_close(actual[~fresh_out.awake], previous[~fresh_out.awake], rtol=0, atol=0)
            torch.testing.assert_close(actual[~second.awake], sync[~second.awake], rtol=0, atol=0)
            torch.testing.assert_close(actual[first.awake], getattr(first.state, name)[first.awake])
            torch.testing.assert_close(actual[second.awake], getattr(second.state, name)[second.awake])
            self.assertGreater((actual - sync).abs().amax(dim=-1)[second.awake].min().item(), 1e-6)

        late_mask = second.awake
        actual_grad = torch.autograd.grad(fresh_out.state.h[late_mask].sum(), fresh.V)[0]
        expected_grad = torch.autograd.grad(second.state.h[late_mask].sum(), old.V)[0]
        self.assertGreater(actual_grad.abs().max().item(), 0)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-10, atol=1e-12)

        fresh.refresh_messages = False
        torch.testing.assert_close(fresh.step(obs, state, route_indices=rank), stale_out, rtol=0, atol=0)

    @torch.no_grad()
    def test_training_groups_follow_actual_noisy_rank(self):
        fresh = self.models["fresh"].train()
        state, obs = self.nonzero_state(1), {"patch": self.random(1, 8)}
        scores = torch.cat((torch.linspace(0, 0.4, 11, dtype=torch.float64),
                            torch.linspace(0.8, 1, 5, dtype=torch.float64))).unsqueeze(0)
        # Reverse rank inside the same five chosen modules without changing the active set.
        noise = torch.zeros_like(scores)
        noise[:, -5:] = torch.linspace(4, -4, 5, dtype=torch.float64)
        actual_rank = (scores + fresh.route_noise_std * noise).topk(5).indices
        clean_rank = scores.topk(5).indices
        self.assertFalse(torch.equal(actual_rank[:, :2], clean_rank[:, :2]))
        with patch.object(fresh, "_scores", return_value=scores), patch.object(
                torch, "randn_like", return_value=noise) as draw:
            routed = fresh.step(obs, state)
            expected = fresh.step(obs, state, route_indices=actual_rank)
            clean = fresh.step(obs, state, route_indices=clean_rank)
        draw.assert_called_once()
        torch.testing.assert_close(routed, expected, rtol=0, atol=0)
        torch.testing.assert_close(routed.awake, clean.awake)
        self.assertFalse(torch.allclose(routed.state.h, clean.state.h))


if __name__ == "__main__":
    unittest.main()
