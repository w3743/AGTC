"""Independent checks for the full reverse pass, topology and evaluator."""

import unittest

import numpy as np
import torch

import selfgen_vehicle_env as env
import selfgen_vehicle_study as base
from selfgen_vehicle_model import FreeTopo
from selfgen_vehicle_v3_audit import degree_statistics, holm, plastic_mask
from selfgen_vehicle_v3_eval import evaluate, intervene
from selfgen_vehicle_v3_model import MODELS, export_state, make_model, make_probe, routing_loss
from selfgen_vehicle_v3_objective import FullBPTT, Objective, clearance, guided_control, pack, paired_training_scene
from selfgen_vehicle_v3_study import Protocol, grow, milestones


class FullTrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_checkpointed_vjp_matches_monolithic(self):
        scene = paired_training_scene(4, "cpu", 47, 0.0)
        model = make_model("mamba_stable", 0)
        probe = make_probe(model)
        obj = Objective(model, probe, Protocol())
        mix = torch.full((12, 4), 0.52)
        runner = FullBPTT(obj, scene, 12, 3, use_graph=False)
        actual, _ = runner(scene, mix, 0.37)
        gradients = [p.grad.clone() for p in runner.weights]
        _, expected, _ = obj(obj.initial(scene), scene, torch.tensor(0), 12, mix, torch.tensor(0.37))
        reference = torch.autograd.grad(expected[0], runner.weights, allow_unused=True)
        torch.testing.assert_close(actual, expected.detach(), atol=2e-6, rtol=2e-6)
        for value, target in zip(gradients, reference, strict=True):
            torch.testing.assert_close(value, torch.zeros_like(value) if target is None else target,
                                       atol=2e-5, rtol=3e-4)

    def test_terminal_credit_crosses_every_segment(self):
        scene = paired_training_scene(2, "cpu", 9, 0.0)
        model = torch.nn.Linear(1, 1, bias=False)
        probe = torch.nn.Identity()

        class Delayed:
            def initial(self, scene):
                state = env.reset(scene)
                return pack(state, state, (state.x.new_zeros(2, 1),))

            def __call__(self, carry, scene, tick, length, mix, physics):
                (state,) = carry[-1]
                costs = []
                for i in range(length):
                    state = state + (tick + i == 0) * model(torch.ones(2, 1))
                    costs.append(state.mean() * (tick + i == 159))
                mean = torch.stack(costs).mean()
                return (*carry[:-1], (state,)), mean.expand(8), state.new_zeros(1)

        delayed = Delayed()
        delayed.model, delayed.probe = model, probe
        FullBPTT(delayed, scene, 160, 10, False)(scene, torch.zeros(160, 2), 0.0)
        torch.testing.assert_close(model.weight.grad, torch.tensor([[1 / 160]]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for graph parity")
    def test_cuda_graph_replay_matches_eager_on_changed_batch(self):
        model = make_model(MODELS[0], 1).cuda().train()
        probe = make_probe(model)
        obj = Objective(model, probe, Protocol())
        initial = paired_training_scene(4, "cuda", 831, 0.16)
        captured = FullBPTT(obj, initial, 8, 4)
        eager = FullBPTT(obj, initial, 8, 4, use_graph=False)
        for seed, teacher_fraction in ((831, 0.68), (1019, 0.35)):
            scene = paired_training_scene(4, "cuda", seed, 0.16)
            mix = torch.full((8, 4), teacher_fraction, device="cuda")
            result, usage = captured(scene, mix, 0.28)
            gradients = [param.grad.clone() for param in captured.weights]
            expected, expected_usage = eager(scene, mix, 0.28)
            torch.testing.assert_close(result, expected)
            torch.testing.assert_close(usage, expected_usage)
            for gradient, weight in zip(gradients, captured.weights, strict=True):
                torch.testing.assert_close(gradient, weight.grad, atol=2e-5, rtol=2e-4)

    def test_four_models_read_raw_42_and_expose_recurrent_probe(self):
        scene = paired_training_scene(4, "cpu", 682, 0.15)
        observations = env.observe(env.reset(scene), scene, 9)
        self.assertEqual(observations.shape, (4, 42))
        for name in MODELS:
            model = make_model(name, 2)
            probe = make_probe(model)
            objective = Objective(model.train(), probe, Protocol())
            mix = torch.ones(10, 4)
            _, loss, usage = objective(objective.initial(scene), scene, torch.tensor(8), 10, mix, torch.tensor(0.25))
            loss[0].backward()
            self.assertTrue(bool(torch.isfinite(loss).all()))
            self.assertGreater(float(probe.weight.grad.norm()), 0)
            if name in MODELS[:2]:
                self.assertAlmostEqual(float(usage.sum()), 5.0, places=5)

    def test_wall_barrier_has_inward_gradient(self):
        scene = base.one_scenario(2, 160, "train", "cpu", 19)
        state = base.modify(env.reset(scene), x=torch.full((2,), 6.5),
                            y=(scene.row_y + scene.half_row_width - 0.20).requires_grad_(),
                            heading=torch.zeros(2))
        gap, wall, inside = clearance(state, scene)
        self.assertTrue(bool(inside.all()))
        self.assertTrue(bool((wall < 0).all()))
        ((0.045 - gap).relu().square()).sum().backward()
        self.assertTrue(bool((state.y.grad > 0).all()))

    def test_phase_guidance_preserves_pure_policy_and_autograd(self):
        scene = paired_training_scene(4, "cpu", 63, 0.0)
        state = base.modify(env.reset(scene), x=torch.full((4,), 7.1))
        action = torch.tensor([[0.15, 0.21]] * 4, requires_grad=True)
        expert = torch.tensor([[0.32, 0.37]] * 4)
        mix = torch.tensor([0.0, 0.0, 0.60, 0.60])
        cohort = torch.tensor([1, 2, 2, 3])
        results = guided_control(action, expert, mix, state, scene, cohort, 0.75)
        torch.testing.assert_close(results[:2], action[:2], atol=0, rtol=0)
        results.sum().backward()
        self.assertTrue(bool((action.grad > 0).all()))


class RoutingAndEvaluationTests(unittest.TestCase):
    def test_pair_randomizes_only_query_and_repeats_layout(self):
        scene = paired_training_scene(8, "cpu", 249, 0.35)
        torch.testing.assert_close(scene.obstacles[:4], scene.obstacles[4:])
        self.assertTrue(bool((scene.query[:4] != scene.query[4:]).all()))
        before = env.observe(env.reset(scene), scene, 8)
        after = env.observe(env.reset(scene), scene, 9)
        torch.testing.assert_close(before[:4], before[4:])
        self.assertTrue(bool(((after[:4] - after[4:]).abs().sum(-1) > 0).all()))

    def test_grow_is_pure_exact_and_zero_impact(self):
        model = make_model(MODELS[0], 0)
        optimizer = torch.optim.AdamW(model.parameters())
        scene = paired_training_scene(4, "cpu", 418, 0.0)
        fixed = set(milestones(800))
        self.assertEqual(len(fixed), 7)
        self.assertEqual(max(fixed), 400)
        for event in range(1, 8):
            old = model.hidden_mask.clone(), model.adjacency_mask.clone()
            model.hidden_score.uniform_()
            model.white_score.uniform_()
            for parameter in (model.w_h, model.a_base):
                optimizer.state[parameter]["exp_avg"] = torch.ones_like(parameter)
                optimizer.state[parameter]["exp_avg_sq"] = torch.ones_like(parameter)
            self.assertEqual(grow(model, optimizer, scene, event, 7)["max_forward_jump"], 0)
            for before, after, parameter in zip(old, (model.hidden_mask, model.adjacency_mask),
                                                (model.w_h, model.a_base), strict=True):
                added = after & ~before
                self.assertTrue(bool(added.any()))
                self.assertFalse(bool((before & ~after).any()))
                self.assertTrue(bool((optimizer.state[parameter]["exp_avg"][added] == 0).all()))
                self.assertTrue(bool((optimizer.state[parameter]["exp_avg_sq"][added] == 0).all()))
        self.assertEqual(int(model.hidden_mask.sum()), 73728)
        self.assertEqual(int(model.adjacency_mask.sum()), 160)
        frozen = plastic_mask(model, list(range(4)), list(range(4, 12)))
        self.assertTrue(bool(frozen["w_h"][:4].all()))
        self.assertFalse(bool(frozen["w_h"][4:12].any()))
        self.assertTrue(bool(frozen["a_base"][:4].all()))
        self.assertTrue(bool(frozen["a_base"][:, :4].all()))

    def test_export_fold_is_inference_equivalent(self):
        model = make_model(MODELS[1], 0).eval()
        model.ema_usage.copy_(torch.linspace(0, 0.5, model.M))
        native = FreeTopo(env.OBS_DIM, env.OBS_GROUPS, modules=32, width=96, k=5).eval()
        native.load_state_dict(export_state(model))
        observations = torch.randn(2, 16, 42)
        with torch.no_grad():
            expected, expected_state = model(observations)
            actual, actual_state = native(observations)
        self.assertEqual(expected.keys(), actual.keys())
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
        for a, b in zip(actual_state, expected_state, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_mi_penalizes_collapse_and_homogeneity(self):
        different = 0.08 / 4 + 0.92 * torch.eye(4)
        uniform = torch.full((4, 4), 0.25)
        collapsed = different[:1].expand(4, -1)
        a = routing_loss(different, 0.02, 0.03)
        self.assertLess(a, routing_loss(uniform, 0.02, 0.03))
        self.assertLess(a, routing_loss(collapsed, 0.02, 0.03))

    def test_oracle_metrics_and_counterfactual_scene(self):
        scene = base.one_scenario(24, 256, "unseen", "cpu", 302)
        summary, _ = evaluate(None, scene, 256, graph=False)
        self.assertGreater(summary["safe_arrival"]["rate"], 0.85)
        self.assertEqual(summary["first_stop_correct_side"]["rate"], 1.0)
        self.assertEqual(summary["row_clear"]["n"], summary["row_entered"]["count"])
        self.assertTrue(intervene(scene, "swap_cues_only").swap_cues_only)
        self.assertTrue(intervene(scene, "swap_decoy_charger").swap_decoy_charger)
        torch.testing.assert_close(intervene(scene, "relocate_decoy_charger").charger, scene.decoy)

    def test_degree_metrics_and_multiple_testing(self):
        degrees = np.array([[2, 2, 2, 2, 2, 2, 2, 2], [16, 0, 0, 0, 0, 0, 0, 0]])
        gini, share = degree_statistics(degrees)
        np.testing.assert_allclose(gini, [0.0, 0.875])
        np.testing.assert_allclose(share, [0.5, 1.0])
        entries = [{"p_raw": 0.01}, {"p_raw": 0.015}, {"p_raw": 0.04}]
        holm(entries)
        np.testing.assert_allclose([row["p_holm"] for row in entries], [0.03, 0.03, 0.04])


if __name__ == "__main__":
    unittest.main()
