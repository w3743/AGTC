import unittest

import numpy as np
import torch

from selfgen_memory_v3_core import (
    BASELINES, MAX_MACS, MODULES, SHAPES, build, inclusion_distribution, route_statistics,
    routing_entropies, verify_v2, write_scan,
)
from selfgen_memory_v3_audit import (
    LateRuleReadout, capped_null, configure_early_route, plastic_capacity,
    stream_labels, verify_adaptation,
)
from selfgen_memory_v3_study import update
from selfgen_memory_v2_core import EVENT, RULE, VALID, build as build_v2, episode


class SelfgenMemoryV3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.item = episode(64, 4, 891, "late_2of8")
        self.x, self.q, self.y = self.item.tensors("cpu")

    def test_paired_source_inputs_and_baselines(self):
        self.assertGreaterEqual(len(verify_v2()), 3)
        for arm, legacy in BASELINES.items():
            model, old = build(arm, 2).eval(), build_v2(legacy, 2).eval()
            torch.testing.assert_close(model(self.x, self.q), old(self.x, self.q), rtol=0, atol=0)
        labels = stream_labels(self.item)
        self.assertEqual(int((labels >= 0).sum()), 4 * 24)
        np.testing.assert_array_equal(labels >= 0, self.item.sensor[..., VALID] == 1)
        b = np.arange(len(labels))[:, None, None]
        np.testing.assert_array_equal(labels[b, self.item.receives],
                                      np.broadcast_to(self.item.packets[..., 0, None], self.item.receives.shape))

    def test_mutual_information_and_soft_topk(self):
        unique = torch.eye(16).view(1, 8, 2, 16).mean(2)
        collapsed = unique[:, :1].expand_as(unique)
        uniform = torch.full_like(unique, 1 / 16)
        valid = torch.ones(1, 8, dtype=torch.bool)
        hc, hm = routing_entropies(unique, valid)
        self.assertAlmostEqual(float(hm - hc), np.log(8), places=6)
        for p in (collapsed, uniform):
            c, m = routing_entropies(p, valid)
            self.assertAlmostEqual(float(m - c), 0., places=6)
        scores = torch.tensor([[[16., 14., 0., -1.]]], requires_grad=True)
        p = inclusion_distribution(scores, scores.topk(2).indices)
        torch.testing.assert_close(p[0, 0], torch.tensor([.5, .5, 0., 0.]), atol=.0001, rtol=0)
        p[0, 0, 0].backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        result = route_statistics(unique[0].numpy())
        self.assertAlmostEqual(result["conditional_stream_bits"], 1.)
        self.assertAlmostEqual(result["marginal_bits"], 4.)
        self.assertAlmostEqual(result["mi_stream_bits"], 3.)

    def test_homeostasis_training_only_and_valid_only(self):
        model = build("mi_homeo_k2_wide", 0)
        model.set_progress(10, 100)
        old = model.ema_usage.clone()
        model.routing(self.x, self.q)
        self.assertFalse(torch.equal(model.ema_usage, old))
        old = model.ema_usage.clone()
        invalid = self.x.clone()
        invalid[..., VALID] = 0
        model.routing(invalid, self.q)
        # A completely dropped batch has zero measured valid usage.
        torch.testing.assert_close(model.ema_usage, old * .95)
        model.eval()
        old = model.ema_usage.clone()
        route, _, _ = model.routing(self.x, self.q)
        self.assertTrue(torch.equal(route, model.score_routes(self.x, self.q).topk(model.k).indices))
        self.assertTrue(torch.equal(model.ema_usage, old))
        model.train()
        model.set_progress(50, 100)
        self.assertEqual(model.homeo, 0)

    def test_sleep_is_exact_and_queries_do_not_change_main_memory(self):
        model = build("mi_homeo_k2_wide", 0).eval()
        sensor = self.x.clone()
        sensor[..., VALID] = 0
        state, _, _ = model.memory(sensor, self.q, False)
        self.assertEqual(int(torch.count_nonzero(state)), 0)
        sensor[:, 1, VALID] = 1
        state, _, _ = model.memory(sensor, self.q, False)
        torch.testing.assert_close(state[:, 1:2].expand_as(state[:, 1:]), state[:, 1:], rtol=0, atol=0)
        query = self.q.roll(1, 1).clone()
        query[..., RULE] = 1
        torch.testing.assert_close(model.memory(sensor, query, False)[0], state, rtol=0, atol=0)

    def test_overwrite_scan_with_saturated_gates_has_finite_gradients(self):
        keep = torch.full((2, 64, 3, 2), .005, requires_grad=True)
        drive = torch.randn(keep.shape, generator=torch.Generator().manual_seed(15)).requires_grad_()
        written = torch.ones(keep.shape[:-1], dtype=torch.bool)
        output = write_scan(keep, drive, written)
        step = torch.zeros_like(drive[:, 0])
        reference = []
        for k, b in zip(keep.unbind(1), drive.unbind(1)):
            step = k * step + b
            reference.append(step)
        torch.testing.assert_close(output, torch.stack(reference, dim=1), atol=3e-6, rtol=1e-5)
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(keep.grad).all())
        self.assertTrue(torch.isfinite(drive.grad).all())

    def test_all_growth_budgets_are_pure_nested_and_bounded(self):
        for arm in SHAPES:
            with self.subTest(arm=arm):
                model = build(arm, 0)
                opt = torch.optim.AdamW(model.parameters(), weight_decay=0)
                initial = {name: mask.clone() for name, _, mask, _ in model.pools()}
                totals = {name: int(mask.sum()) * 4 for name, mask in initial.items()}
                grads = {name: torch.randn_like(weight) for name, weight, _, _ in model.pools()}
                change = model.grow(totals, grads, opt)
                for name, weight, mask, legal in model.pools():
                    self.assertEqual(int(mask.sum()), totals[name])
                    self.assertTrue((mask | ~initial[name]).all())
                    self.assertTrue((legal | ~mask).all())
                    self.assertLessEqual(int(mask.flatten(1).sum(1).max()), model.caps[name])
                    self.assertEqual(int(torch.count_nonzero(weight[~initial[name]])), 0)
                maximum = (model.mask_internal.sum((1, 2)) +
                           model.width * model.mask_cross.sum(1)).topk(model.k).indices
                self.assertLessEqual(int(model.cost_for(maximum)), model.upper_bound())
                self.assertLessEqual(model.upper_bound(), MAX_MACS)
                result = capped_null(model, 0, [{"added": change}], draws=8)
                self.assertEqual(len(result["null"]["gini"]), 8)

    def test_rule_context_scope_and_protection(self):
        model = build("mi_homeo_k2_wide", 1)
        plastic = torch.arange(MODULES) % 2 == 0
        old_state = {name: value.clone() for name, value in model.state_dict().items()}
        old_routes = model.routing(self.x, self.q)[0]
        configure_early_route(model, plastic)
        torch.testing.assert_close(model.routing(self.x, self.q)[0], old_routes)
        q = self.q.clone()
        q[..., RULE] = 1
        route = model.routing(self.x, q)[0]
        self.assertTrue(plastic[route].all())
        opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=0.)
        update(model, opt, (self.x, q, self.y), plastic=plastic)
        self.assertGreater(int(torch.count_nonzero(model.rule_bias)), 0)
        self.assertGreaterEqual(plastic_capacity(model, plastic)["cross"], 0)
        verify_adaptation(model, old_state, plastic)

    def test_late_rule_head_freezes_old_logits(self):
        base = build("mamba_matched", 0).eval()
        model = LateRuleReadout(base)
        q = self.q.clone()
        q[..., RULE] = 1
        with torch.inference_mode():
            raw = base(self.x, self.q)
            self.assertTrue(torch.equal(model(self.x, self.q), raw))
        opt = torch.optim.SGD([model.remap], lr=.1)
        torch.nn.functional.cross_entropy(model(self.x, q).flatten(0, 1), self.y.flatten()).backward()
        self.assertIsNotNone(model.remap.grad)
        opt.step()
        self.assertGreater(int(torch.count_nonzero(model.remap)), 0)
        self.assertTrue(all(p.grad is None for p in base.parameters()))
        with torch.inference_mode():
            self.assertTrue(torch.equal(model(self.x, self.q), raw))


if __name__ == "__main__":
    unittest.main()
