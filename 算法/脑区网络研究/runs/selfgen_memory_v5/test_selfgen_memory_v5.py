"""CPU checks for the v5 dataset, isolation, novelty, and on-route MAC budget."""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import copy
import unittest

import numpy as np
import torch

from selfgen_memory_v5_audit import trace_sparse
from selfgen_memory_v5_data import ALL, CONDITIONS, MID, NEW, OLD, FLEETS, SensorWorld, case, hash_episode, train_batch
from selfgen_memory_v5_baselines import GatedMamba, Mamba, Transformer
from selfgen_memory_v5_models import Columns, Dispatcher, MACS, protected_hashes
from selfgen_memory_v5_novelty import candidates, spherical_modes
from selfgen_memory_v5_followup.selfgen_memory_v5_followup import CompetingColumns


class DataTest(unittest.TestCase):
    def test_nonorthogonal_overlap_both_hops_and_both_components(self):
        for rho in (0., .35, .6):
            world = SensorWorld(1, rho)
            for group, old_address, old_value_end in ((MID, 6, 20), (NEW, 8, 24)):
                stream = world.stream[list(group)]
                payload = world.payload[list(group)]
                np.testing.assert_allclose(np.linalg.norm(stream[:, :old_address], axis=-1), rho,
                                           atol=1e-7)
                np.testing.assert_allclose(np.linalg.norm(payload[..., 10:old_value_end], axis=-1),
                                           rho, atol=1e-7)
                np.testing.assert_allclose(np.linalg.norm(payload, axis=-1), 1., atol=1e-7)
                np.testing.assert_allclose(np.linalg.norm(stream @ world.q, axis=-1), 1., atol=1e-7)

    def test_vehicle_non_linearity_dropout_asynchrony_drift_and_impulse(self):
        world = SensorWorld(2)
        clean = np.random.default_rng(42).normal(0, 2, (64, 256, 32)).astype("f4")
        x, d = world.observe(clean, 9, "heldout", True)
        y, _ = world.observe(2 * clean, 9, "heldout", True)
        z, _ = world.observe(np.zeros_like(clean), 9, "heldout", True)
        self.assertGreater(float(np.max(np.abs(y - 2 * x + z))), .2)
        self.assertGreater(d["thermal_rms"], .02)
        for key in ("async_count", "pulse_count", "clipped"):
            self.assertGreater(d[key], 0)
        drop = (x == 0.).all(1).sum(1)
        self.assertTrue(np.isin(drop, (4, 5)).all())
        self.assertEqual(int(drop.sum()), d["dropped"])
        self.assertLess(abs(drop.mean() / 32 - .15), .01)
        self.assertFalse(set(d["vehicles"]) & set(FLEETS["train"]))
        self.assertGreater(d["saturation_rms"], .3)

    def test_same_prefix_answers_inputs_and_degraded_clean_pair(self):
        world = SensorWorld(2)
        args = (world, 2, "test", 128, CONDITIONS[2], 24, ALL)
        a = case(*args, all_queries=True)
        b = case(*args, all_queries=True, impair=False)
        np.testing.assert_array_equal(a.query, np.broadcast_to(ALL, a.query.shape))
        np.testing.assert_array_equal(a.event, b.event)
        np.testing.assert_array_equal(a.answer, b.answer)
        np.testing.assert_array_equal(a.arrivals, b.arrivals)
        for row in range(24):
            last = {s: p for s, p in zip(a.packets[row], a.payload[row])}
            self.assertEqual(a.answer[row].tolist(), [last[i] for i in ALL])
        self.assertEqual(a.sensor.shape, (24, 128, 32))
        self.assertEqual(hash_episode(a), hash_episode(case(*args, all_queries=True)))
        self.assertNotEqual(hash_episode(a), hash_episode(b))
        self.assertEqual(len(a.tensors("cpu")), 3)


def mature(model):
    with torch.no_grad():
        for bank in model.banks:
            missing = bank.final_edges - int(bank.mask[0].sum())
            for row in bank.mask.flatten(1):
                row[(~row).nonzero().flatten()[:missing]] = True


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(15)

    def test_residual_and_prototype_are_both_active(self):
        router = Dispatcher("residual")
        router.centers[0, 0] = 1.
        router.thresholds[0] = .5
        router.residual_cut[0] = .15
        x = torch.zeros(1, 3, 32)
        x[0, :, 0] = torch.tensor([1., 2., -1.])
        x[0, :, 1] = torch.tensor([.2, .5, 0.])
        groups, _ = router(x, x.square().sum(-1), 2)
        self.assertEqual(groups.tolist(), [[0, 1, 1]])

    def test_spherical_initializer_recovers_two_blind_directions(self):
        rng = torch.Generator().manual_seed(55)
        points = .12 * torch.randn(1, 200, 32, generator=rng)
        points[:, :100, :4] += .85
        points[:, 100:, 4:8] += .85
        x, w = candidates(points)
        self.assertGreater(len(x), 100)
        centers = spherical_modes(x, w, 2, 55)
        self.assertTrue((centers[:, :8].reshape(2, 2, 4).sum(-1).amax(0) > 1.8).all())

    def test_incoming_prototypes_only_fill_new_slots(self):
        model = CompetingColumns(0)
        model.dispatch.centers[:8].copy_(torch.randn(8, 32))
        old = {name: value[:8].clone() for name, value in model.dispatch.state_dict().items()
               if name in ("centers", "owners", "thresholds", "residual_cut")}
        model.collect = True
        world = SensorWorld(0, .60)
        for step in range(1, 17):
            trace = train_batch(world, 0, "B1", step, MID, 24)
            model.consume(torch.from_numpy(trace.sensor))
        self.assertIsNotNone(model.incoming)
        self.assertFalse(model.collect)
        self.assertEqual(model.observations, [])
        self.assertEqual(model.dispatch.owners[8:].tolist(), [1, 1, 1, 1])
        for name, value in old.items():
            self.assertTrue(torch.equal(value, getattr(model.dispatch, name)[:8]))

    def test_growth_masks_only_add(self):
        model = Columns(0, "none")
        bank = model.banks[0]
        opt = torch.optim.AdamW(model.parameters(), lr=.004)
        x, q = 1.5 * torch.randn(2, 10, 32), torch.tensor([[0, 1, 2], [1, 2, 3]])
        model(x, q, probe=True).square().mean().backward()
        opt.step()
        before = bank.mask.clone()
        bank.grow(8, opt)
        self.assertTrue(bank.mask[before].all())
        self.assertEqual(bank.mask[0].sum(), bank.final_edges)

    def test_two_stage_frozen_bits_and_saturated_readout(self):
        model = Columns(2, "residual", size=12)
        for stage, new in enumerate((MID, NEW), start=1):
            model.append_stage(new, expand=stage == 2)
            model.train()
            frozen = protected_hashes(model)
            self.assertEqual(len(frozen), stage)
            self.assertTrue(all(not p.requires_grad for bank in model.banks[:stage] for p in bank.parameters()))
            self.assertTrue(all(not bank.training for bank in model.banks[:stage]))
            opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.004)
            query = torch.tensor([(*new, new[0])] * 2)
            before = model.banks[-1].decoder.detach().clone()
            x = 1.3 * torch.randn(2, 12, 32)
            loss = model(x, query, probe=True).square().mean()
            loss.backward()
            opt.step()
            self.assertEqual(frozen, protected_hashes(model))
            self.assertFalse(torch.equal(before, model.banks[-1].decoder))
        self.assertEqual(model.pool, 20)
        fixed = Columns(2, "residual", size=12)
        fixed.append_stage(MID)
        fixed.append_stage(NEW)
        self.assertEqual(fixed.pool, 16)
        self.assertEqual(sum(p.requires_grad for p in fixed.parameters()), 1)
        self.assertTrue(fixed.overflow[0].requires_grad)

    def test_active_macs_and_sparse_frame_equivalence_before_after_expansion(self):
        x = torch.randn(17, 32) * .72
        q = torch.tensor([0, 6, 9])
        for mode in ("none", "cov", "residual7", "residual"):
            model = Columns(3, mode, size=12)
            expanded = copy.deepcopy(model)
            if mode != "none":
                expanded.append_stage(MID)
            if mode == "residual":
                expanded.append_stage(NEW, expand=True)
            for tested in (model, expanded):
                mature(tested)
                tested.eval()
                with torch.inference_mode():
                    batched, route, *_ = tested(x[None], q[None], details=True)
                    sparse, costs, picks = trace_sparse(tested, x, q)
                    shortcut, closed_costs, _ = trace_sparse(tested, x, q, nominal_open=False)
                torch.testing.assert_close(batched[0], sparse, rtol=2e-5, atol=1e-6)
                torch.testing.assert_close(shortcut, sparse, rtol=2e-5, atol=1e-6)
                self.assertEqual(costs, [MACS] * len(x))
                self.assertTrue(all(cost <= MACS for cost in closed_costs))
                self.assertEqual(picks, route[0].tolist())
        self.assertEqual([class_.cost() for class_ in (Mamba, GatedMamba, Transformer)], [MACS] * 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
