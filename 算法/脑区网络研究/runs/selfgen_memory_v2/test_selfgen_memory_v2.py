import hashlib
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from selfgen_memory_v2_audit import boot_interval, switches, verify_protection
from selfgen_memory_v2_core import (
    ARMS, CLASSES, CONDITIONS, EVENT, K, N_STREAMS, RULE, VALID,
    build, episode, freeze_exact, grow_count, scan,
)


class TestSelfgenMemoryV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_channel_and_last_arrival_labels(self):
        for length in (64, 128, 1024):
            paired = [episode(length, 24, 109, c) for c in CONDITIONS]
            for index, item in enumerate(paired):
                frames = index % 2 + 1
                self.assertTrue((item.sensor[..., VALID].sum(1) == 12 * frames).all())
                self.assertTrue((np.diff(item.receives.reshape(24, -1)) > 0).all())
                self.assertEqual(item.receives.shape, (24, 12, frames))
                self.assertTrue(np.array_equal(item.packets, paired[0].packets))
                self.assertTrue(np.array_equal(item.ids, paired[0].ids))
                for b in range(24):
                    value = np.zeros(N_STREAMS, dtype=int)
                    time = np.zeros(N_STREAMS, dtype=int)
                    for (stream, payload), times in zip(item.packets[b], item.receives[b]):
                        value[stream], time[stream] = payload, times[-1]
                    np.testing.assert_array_equal(value[item.ids[b]], item.answer[b])
                    np.testing.assert_array_equal(length - 1 - time[item.ids[b]], item.ages[b])
            self.assertGreater(paired[2].receives[:, 8:].mean(), paired[0].receives[:, 8:].mean())

    def test_rule_and_sha(self):
        base = episode(128, 12, 7, CONDITIONS[0])
        same = episode(128, 12, 7, CONDITIONS[0])
        shifted = episode(128, 12, 7, CONDITIONS[0], new_rule=True)
        np.testing.assert_array_equal(base.sensor, shifted.sensor)
        np.testing.assert_array_equal(shifted.answer,
                                      ((2 * (base.ids % 4) + 1) * base.answer + 2 * base.ids + 1) % CLASSES)
        self.assertTrue((shifted.query[..., RULE] == 1).all())
        x, y = hashlib.sha256(), hashlib.sha256()
        base.update_hash(x)
        same.update_hash(y)
        self.assertEqual(x.digest(), y.digest())

    def test_scan_and_bit_exact_sleep(self):
        rng = torch.Generator().manual_seed(23)
        update = torch.rand(2, 52, 4, generator=rng) > .65
        keep = torch.where(update, .35, 1.).unsqueeze(-1).expand(-1, -1, -1, 5)
        drive = update.unsqueeze(-1) * torch.randn(2, 52, 4, 5, generator=rng)
        state, wanted = torch.zeros_like(drive[:, 0]), []
        for a, b in zip(keep.unbind(1), drive.unbind(1)):
            state = a * state + b
            wanted.append(state)
        batch = freeze_exact(scan(keep, drive), update)
        torch.testing.assert_close(batch, torch.stack(wanted, 1), atol=1e-6, rtol=1e-5)
        self.assertTrue(torch.equal(batch[:, 1:][~update[:, 1:]], batch[:, :-1][~update[:, 1:]]))

    def test_causal_k_and_sleep_in_model(self):
        x, q, _ = episode(128, 2, 7, CONDITIONS[0]).tensors("cpu")
        for arm in ARMS[:4]:
            model = build(arm, 0)
            state, route, _ = model.memory(x)
            self.assertEqual(route.shape, (2, 128, K))
            awake = torch.zeros(state.shape[:-1], dtype=torch.bool).scatter_(2, route, True)
            self.assertTrue((awake.sum(-1) == K).all())
            self.assertTrue(torch.equal(state[:, 1:][~awake[:, 1:]], state[:, :-1][~awake[:, 1:]]))
            prefix, early, _ = model.memory(x[:, :64])
            self.assertTrue(torch.equal(early, route[:, :64]))
            torch.testing.assert_close(prefix, state[:, :64])
            self.assertEqual(model(x, q).shape, (2, 3, CLASSES))
        clock = build("devgrow_clock", 0)
        self.assertTrue((clock.clock.flatten().bincount() == K).all())
        model = build("devgrow_ondemand", 0)
        before = model.routing(x)[0]
        expected_changed = x.clone()
        expected_changed[..., EVENT] += 0.4
        self.assertTrue((before != model.routing(expected_changed)[0]).any())

    def test_growth_is_monotone_exact_and_zero_shock(self):
        model = build("devgrow_ondemand", 0)
        x, q, answer = episode(64, 2, 19, CONDITIONS[1]).tensors("cpu")
        initial = {key: int(mask.sum()) for key, _, mask, _ in model.pools()}
        opt = torch.optim.AdamW(model.parameters(), weight_decay=0)
        F.cross_entropy(model(x, q, probe=True).flatten(0, 1), answer.flatten()).backward()
        gradients = {key: weight.grad.clone() for key, weight, _, _ in model.pools()}
        self.assertTrue(all((gradient[~mask] != 0).any()
                            for (key, _, mask, _), gradient in zip(model.pools(), gradients.values())))
        model.grad_mask()
        opt.step()
        before = model(x, q).detach()
        for index in range(1, 9):
            goals = {key: grow_count(count, 4 * count, index) for key, count in initial.items()}
            old = {key: mask.clone() for key, _, mask, _ in model.pools()}
            model.grow(goals, gradients, opt)
            for key, weight, mask, legal in model.pools():
                self.assertTrue((mask | ~old[key]).all())
                self.assertTrue((legal | ~mask).all())
                self.assertTrue((mask.sum(-1) >= 1).all())
                self.assertEqual(int(mask.sum()), goals[key])
                self.assertTrue((weight[mask & ~old[key]] == 0).all())
            torch.testing.assert_close(model(x, q), before, rtol=0, atol=0)

    def test_baselines_and_query_independence(self):
        x, q, _ = episode(64, 2, 23, CONDITIONS[0]).tensors("cpu")
        ref = build("static_ondemand", 0).cost()
        for arm in ARMS:
            model = build(arm, 0)
            self.assertLess(abs(model.cost() - ref) / ref, .04)
            joined = model(x, q)
            self.assertTrue(torch.isfinite(joined).all())
            separate = torch.cat([model(x, part) for part in q.split(1, dim=1)], 1)
            torch.testing.assert_close(joined, separate, atol=2e-6, rtol=1e-4)

    def test_degree_preserving_rewire(self):
        model = build("static_ondemand", 1)
        _, raw, support, legal = model.pools()[1]
        mask, weight = support.numpy(), raw.detach().numpy()
        changed, moved, count = switches(mask, weight, legal.numpy(), np.random.default_rng(6))
        self.assertGreater(count, 0)
        self.assertTrue((mask & ~changed).any())
        self.assertTrue((legal.numpy() | ~changed).all())
        for axis in (-1, -2):
            np.testing.assert_array_equal(mask.sum(axis), changed.sum(axis))
        np.testing.assert_array_equal(np.sort(weight, -1), np.sort(moved, -1))
        bounds = boot_interval(np.tile((-.1, .3), (20, 1)), 4)
        np.testing.assert_allclose(bounds, [[-.1, .3], [-.1, .3]])

    def test_frozen_parameters_and_plastic_growth(self):
        model = build("devgrow_ondemand", 1)
        original = {key: value.clone() for key, value in model.state_dict().items()}
        plastic = torch.arange(model.modules_count) < 8
        x, q, y = episode(64, 2, 37, CONDITIONS[1], new_rule=True).tensors("cpu")
        opt = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=0)
        F.cross_entropy(model(x, q, probe=True).flatten(0, 1), y.flatten()).backward()
        gradients = {key: weight.grad.clone() for key, weight, _, _ in model.pools()}
        model.grad_mask(plastic)
        opt.step()
        target = {key: int(mask.sum()) + 4 for key, _, mask, _ in model.pools()}
        self.assertEqual(model.grow(target, gradients, opt, plastic), {"internal": 4, "cross": 4})
        verify_protection(model, original, plastic)
        self.assertTrue((model.rule_decoder[plastic] != 0).any())


if __name__ == "__main__":
    unittest.main()
