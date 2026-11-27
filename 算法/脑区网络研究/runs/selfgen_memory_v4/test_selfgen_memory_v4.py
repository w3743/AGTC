"""CPU guarantees for blind data, matched budgets, and protected adaptation."""

import itertools
import unittest

import numpy as np
import torch

from selfgen_memory_v4_data import ALL, CONDITIONS, NEW, OLD, SensorWorld, training_batch
from selfgen_memory_v4_models import ARMS, M, MACS, MAMBA_GATED, build
from selfgen_memory_v4_continual import configure_protected, protected_tensors, verify_frozen
from selfgen_memory_v4_continual_gate import expanded_model
from selfgen_memory_v4_study import hash_episode, update

torch.set_num_threads(1)


class SelfgenMemoryV4Test(unittest.TestCase):
    def setUp(self):
        self.world = SensorWorld(0)

    def test_dense_orthogonal_mixing(self):
        q = self.world.q
        np.testing.assert_allclose(q.T @ q, np.eye(32), atol=3e-7)
        mixed = self.world.stream @ q
        self.assertTrue((np.abs(mixed) > 1e-6).all())
        self.assertTrue((np.abs(mixed[:, 8:]).sum(-1) > 2).all())
        basis = self.world.payload.reshape(8, 16, 32)
        old = np.concatenate((self.world.stream[:6], basis[:6].reshape(-1, 32))) @ q
        new = np.concatenate((self.world.stream[6:], basis[6:].reshape(-1, 32))) @ q
        np.testing.assert_allclose(old @ new.T, 0, atol=2e-7)

    def test_continuous_model_boundary_and_causal_routing(self):
        e = self.world.episode(64, 4, 29, CONDITIONS[0])
        x, q, y = e.tensors("cpu")
        self.assertEqual((4, 64, 32), tuple(x.shape))
        self.assertEqual((4, 3), tuple(q.shape))
        self.assertEqual((4, 3), tuple(y.shape))
        self.assertTrue((np.std(e.sensor[e.event == -1], axis=0) > .06).all())
        self.assertTrue(all(len(np.unique(e.sensor[..., f])) > 250 for f in range(32)))
        energy = np.linalg.norm(e.sensor, axis=-1)
        heavy = self.world.episode(512, 64, 19, CONDITIONS[2])
        heavy_energy = np.linalg.norm(heavy.sensor, axis=-1)
        self.assertTrue(len(energy[e.event >= 0]) > 0)
        self.assertLess(heavy_energy[heavy.event >= 0].min(), heavy_energy[heavy.event == -1].max())
        model = build(ARMS[0], 0).eval()
        with torch.no_grad():
            a = model(x, q, details=True)
            b = model(x, (q + 1) % 8, details=True)
            self.assertTrue(torch.equal(a[1], b[1]))
            self.assertTrue(torch.equal(a[2], b[2]))
            later = x.clone()
            later[:, 32:] += 5
            state = model.memory(x)
            changed = model.memory(later)
            for index in (0, 1, 2, 4, 5):
                torch.testing.assert_close(state[index][:, :32], changed[index][:, :32],
                                           atol=0, rtol=0)
            e.event.fill(0)
            self.assertTrue(torch.equal(a[0], model(*e.tensors("cpu")[:2])))

    def test_schedule_delivered_values_and_no_replay(self):
        for subset, setting in itertools.product((ALL, OLD, NEW), CONDITIONS):
            e = self.world.episode(64, 16, 324, setting, subset)
            keep = 1 if setting.endswith("1of8") else 2
            self.assertTrue((np.sum(e.event >= 0, -1) == (len(subset) + 4) * keep).all())
            self.assertTrue(np.isin(e.packets, subset).all())
            self.assertTrue(np.isin(e.query, subset).all())
            for row in range(len(e.sensor)):
                for qi, stream in enumerate(e.query[row]):
                    packet = np.where(e.packets[row] == stream)[0][-1]
                    self.assertEqual(e.answer[row, qi], e.payload[row, packet])
                    self.assertEqual(e.ages[row, qi], 63 - e.arrivals[row, packet, -1])
            repeat = self.world.episode(64, 16, 324, setting, subset)
            self.assertEqual(hash_episode(e), hash_episode(repeat))

    def test_growth_conservation_and_matching(self):
        model = build(ARMS[0], 0)
        opt = torch.optim.AdamW(model.parameters(), weight_decay=0.)
        data = training_batch(self.world, 0, 1, "pilot", ALL, 2).tensors("cpu")
        prior = {name: getattr(model, name).clone() for name in ("mask_internal", "mask_cross")}
        for stage in range(1, 9):
            update(model, opt, data, probe=True)
            model.grow(stage, opt, model.eligible)
            for name, previous in prior.items():
                live = getattr(model, name)
                self.assertTrue((live | ~previous).all())
                prior[name] = live.clone()
            self.assertFalse(torch.diagonal(model.mask_cross).any())
        every_pair = torch.tensor(list(itertools.combinations(range(M), 2)))
        self.assertTrue((model.realized_macs(every_pair) == MACS).all())
        self.assertTrue((build(ARMS[1], 0).realized_macs(every_pair) == MACS).all())
        for arm in (*ARMS[2:], MAMBA_GATED):
            self.assertEqual(MACS, build(arm, 0).cost())

    def test_protection_is_bitwise_during_write_adaptation(self):
        model = build(ARMS[0], 2, old_only=True)
        opt = torch.optim.AdamW(model.parameters(), weight_decay=0.)
        old = training_batch(self.world, 0, 1, "pretrain", OLD, 2).tensors("cpu")
        update(model, opt, old, probe=True)
        model.grow(8, opt, model.eligible)
        axes = torch.from_numpy(self.world.stream[6:] @ self.world.q).T.repeat(1, 2)
        protect = configure_protected(model, axes, torch.tensor(.70))
        frozen = protected_tensors(model, protect)
        opt = torch.optim.AdamW(model.parameters(), weight_decay=0.)
        novel = training_batch(self.world, 0, 1, "adapt", NEW, 3)
        x, asks, y = novel.tensors("cpu")
        self.assertTrue(np.isin(novel.event, [-1, 6, 7]).all())
        old_decoder = model.decoder[:6].clone()
        update(model, opt, (x, asks, y), probe=True, protect=protect)
        model.grow(8, opt, model.reserve)
        self.assertGreater(verify_frozen(model, protect, frozen), 100_000)
        self.assertTrue(torch.equal(model.decoder[:6], old_decoder))
        _, _, route, _, _, _ = model.memory(x)
        self.assertGreater((route[novel.event >= 0] >= 12).float().mean(), .95)
        self.assertTrue((model.realized_macs(route) == MACS).all())
        self.assertFalse(model.mask_cross[:12, 12:].any())

    def test_independent_novel_write_gate(self):
        base = build(ARMS[0], 0, old_only=True).eval()
        axes = torch.from_numpy(self.world.q[[6, 7, 20, 21, 22, 23, 24], :].T.copy())
        model, masks = expanded_model(base, 0, axes, torch.tensor(.41))
        data = training_batch(self.world, 0, 1, "adapt", NEW, 4)
        x, asks, y = data.tensors("cpu")
        frozen = protected_tensors(model, masks)
        scores, gates, _, _ = model.scores_and_gate(x)
        novel = scores[..., 12:].isfinite().all(-1)
        self.assertGreater(novel[data.event >= 0].float().mean(), .90)
        opt = torch.optim.AdamW(model.parameters(), weight_decay=0.)
        update(model, opt, (x, asks, y), probe=True, protect=masks)
        model.grow(8, opt, model.reserve)
        self.assertGreater(verify_frozen(model, masks, frozen), 100_000)
        _, after, _, _ = model.scores_and_gate(x)
        self.assertTrue(torch.equal(gates[~novel], after[~novel]))
        self.assertGreater((after[novel] - gates[novel]).abs().max(), 0.)


if __name__ == "__main__":
    unittest.main()
