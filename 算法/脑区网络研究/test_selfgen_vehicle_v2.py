import unittest

import numpy as np
import torch

import selfgen_vehicle_env as env
import selfgen_vehicle_study as v1
from selfgen_vehicle_v2_audit import distribution, protected_parameters, retention, switch_edges, wiring
from selfgen_vehicle_v2_closed import ClosedLoop, CueRehearsal, gather, jitter_obstacles
from selfgen_vehicle_v2_model import DevGrow, make_model
from selfgen_vehicle_v2_objective import navigation_labels, objective
from selfgen_vehicle_v2_study import Protocol, collect, draw_batch


class GrowthTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(490)
        self.model = DevGrow(obs_dim=42, group_sizes=env.OBS_GROUPS, modules=8, k=4, width=32)

    def test_start_covers_every_receiver_and_is_subset_of_static(self):
        model = make_model("devgrow_freetopo", 0)
        static = make_model("static_freetopo", 0)
        self.assertEqual((model.M, model.k), (32, 5))
        self.assertEqual((static.hidden_budget, static.adjacency_budget), (73728, 160))
        for mask, wide, budget in (
            (model.hidden_mask, static.hidden_mask, static.hidden_budget),
            (model.adjacency_mask, static.adjacency_mask, static.adjacency_budget),
        ):
            self.assertEqual(int(mask.sum()), round(budget * 0.275))
            self.assertTrue(mask.any(-1).all())
            self.assertFalse((mask & ~wide).any())
            self.assertLessEqual(int(mask.sum(-1).max() - mask.sum(-1).min()), 1)
        for name, value in model.named_parameters():
            if name not in ("w_h", "a_base"):
                torch.testing.assert_close(value, dict(static.named_parameters())[name], rtol=0, atol=0)

    def test_grows_to_exact_budget_with_zero_shock_and_zero_moments(self):
        model = self.model
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        x = torch.randn(3, 8, 42)
        for current in range(1, 8):
            optimizer.zero_grad(set_to_none=True)
            out, _ = model(x)
            out["action"].square().mean().backward()
            mask_pairs = [(model.hidden_mask, model.w_h), (model.adjacency_mask, model.a_base)]
            model.growing = True
            model.collect_gradients()
            for mask, parameter in mask_pairs:
                self.assertEqual(float(parameter.grad[~mask].abs().max()), 0)
            optimizer.step()
            before_masks = [mask.clone() for mask, _ in mask_pairs]
            before_weights = [weight.detach().clone() for _, weight in mask_pairs]
            with torch.no_grad():
                expected, state0 = model(x)
                model.grow(optimizer, current, 7)
                actual, state1 = model(x)
            for name, value in actual.items():
                torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
            for a, b in zip(state0, state1, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            for (mask, parameter), before, old in zip(mask_pairs, before_masks, before_weights, strict=True):
                self.assertFalse((before & ~mask).any())
                self.assertTrue(torch.equal(parameter[before], old[before]))
                added = mask & ~before
                for key in ("exp_avg", "exp_avg_sq"):
                    self.assertFalse(optimizer.state[parameter][key][added].any())
        self.assertEqual(int(model.hidden_mask.sum()), model.hidden_budget)
        self.assertEqual(int(model.adjacency_mask.sum()), model.adjacency_budget)
        self.assertFalse(model.adjacency_mask.diag().any())

    def test_gradient_probe_does_not_update_shared_white_factors_for_dormant_edges(self):
        model = self.model
        _, white = model._slow_weights(None)
        objective = white[~model.adjacency_mask].sum()
        objective.backward()
        self.assertTrue(model.a_base.grad[~model.adjacency_mask].all())
        self.assertFalse(model.a_left.grad.any())
        self.assertFalse(model.a_right.grad.any())

    def test_random_null_only_changes_growth_selection(self):
        trained = make_model("devgrow_freetopo", 1)
        random = make_model("random_freetopo", 1)
        for name, tensor in trained.state_dict().items():
            self.assertTrue(torch.equal(tensor, random.state_dict()[name]), name)
        with torch.no_grad():
            trained.hidden_score.copy_(torch.arange(trained.hidden_score.numel()).reshape_as(trained.hidden_score))
            trained.white_score.copy_(torch.arange(trained.white_score.numel()).reshape_as(trained.white_score))
        train_growth = trained.grow(torch.optim.AdamW(trained.parameters()), 1, 7)
        random_growth = random.grow(torch.optim.AdamW(random.parameters()), 1, 7)
        self.assertEqual(train_growth, random_growth)
        self.assertFalse(torch.equal(trained.hidden_mask, random.hidden_mask))
        self.assertFalse(torch.equal(trained.adjacency_mask, random.adjacency_mask))

    def test_degree_preserving_rewiring_preserves_each_weight_row(self):
        model = self.model
        changed, moved = wiring(model, 835, "joint")
        self.assertGreater(min(moved), 0)
        for mask, permuted in ((model.adjacency_mask, changed[1]), (model.hidden_mask, changed[3])):
            self.assertTrue(torch.equal(mask.sum(-1), permuted.sum(-1)))
            self.assertTrue(torch.equal(mask.sum(-2), permuted.sum(-2)))
        self.assertFalse(changed[1].diag().any())
        old_h, old_a = model.eval()._slow_weights(None)
        new_h, new_a = model._slow_weights(changed)
        for old, new in ((old_h, new_h), (old_a, new_a)):
            torch.testing.assert_close(old.sort(-1).values, new.sort(-1).values)

    def test_switch_performs_no_moves_on_empty_support(self):
        mask = np.zeros((4, 4), dtype=bool)
        _, new = switch_edges(mask, np.random.default_rng(8), 10)
        self.assertTrue(np.array_equal(mask, new))

    def test_hub_protection_includes_both_ends_of_white_edges(self):
        masks = protected_parameters(self.model, [3, 5])
        self.assertTrue(masks["w_h"][[3, 5]].all())
        self.assertFalse(masks["w_h"][[2, 4]].any())
        self.assertTrue(masks["a_base"][[3, 5]].all())
        self.assertTrue(masks["a_base"][:, [3, 5]].all())
        self.assertFalse(masks["a_base"][1, 2])
        self.assertTrue(masks["a_left"].all() and masks["a_right"].all())
        self.assertAlmostEqual(sum(distribution(self.model)["joint"]["per_module"]),
                               int(self.model.hidden_mask.sum() + self.model.adjacency_mask.sum()))


class DaggerTest(unittest.TestCase):
    def run_policy_trace(self, device, graph):
        torch.manual_seed(84)
        model = DevGrow(obs_dim=42, group_sizes=env.OBS_GROUPS, modules=8, k=4, width=32).to(device).eval()
        scene = env.sample_scenario(4, 160, device=device, seed=192)
        pool, metrics, captured = collect(
            model, scene, 160, seed=53, mode="policy", near_weight=2, graph=graph, navigation=True,
        )
        state = env.reset(scene)
        memory = model.initial_state(4)
        with torch.no_grad():
            for t in range(160):
                x = env.observe(state, scene, t)
                target = env.teacher_action(state, scene, t)
                labels = navigation_labels(state, scene, t)
                torch.testing.assert_close(pool[0][:, t], x, rtol=0, atol=0)
                torch.testing.assert_close(pool[1][:, t], target, rtol=0, atol=0)
                torch.testing.assert_close(pool[3][:, t], labels, rtol=0, atol=0)
                output, memory = model.step(x, memory)
                state = env.step(state, output["action"], scene, t)
        self.assertEqual(metrics, v1.summarize(v1.raw_metrics(state, scene)))
        self.assertEqual(captured, graph)

    def test_dagger_relabels_learner_states_without_teacher_takeover(self):
        self.run_policy_trace("cpu", False)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_graph_dagger_matches_explicit_policy_trace(self):
        self.run_policy_trace("cuda", True)

    def test_batch_has_declared_replay_proportions(self):
        protocol = Protocol(batch=20)
        def pool(value):
            return (torch.full((9, 2), value), torch.full((9, 1), value), torch.ones(9))
        x, y, _ = draw_batch(pool(0), pool(1), pool(2), protocol, torch.Generator().manual_seed(4))
        self.assertEqual(x[:, 0].bincount().tolist(), [5, 10, 5])
        self.assertTrue(torch.equal(x[:, 0], y[:, 0]))

    def test_navigation_loss_has_finite_backward(self):
        model = make_model("mamba_stable", 1)
        scene = env.sample_scenario(3, 160, seed=38)
        x, y, w, labels = collect(None, scene, 160, seed=95, mode="teacher", near_weight=2,
                                  graph=False, navigation=True)[0]
        out, _ = model(x[:, 8:24])
        loss, *other = objective(out, x[:, 8:25], y[:, 8:24], w[:, 8:24], labels[:, 8:24], 0.1, 0.3)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(value) for value in other))
        self.assertGreater(model.embedding.weight.grad.abs().sum().item(), 0)

    def test_differentiable_physics_segment_uses_recorded_state(self):
        model = make_model("mamba_stable", 1)
        scene = env.sample_scenario(8, 160, seed=38)
        alternate = jitter_obstacles(scene, 28, 0.23)
        self.assertTrue(torch.equal(scene.obstacles[..., 1:], alternate.obstacles[..., 1:]))
        self.assertLessEqual(float((scene.obstacles - alternate.obstacles).abs().max()), 0.231)
        trace = {}
        collect(None, scene, 160, seed=95, mode="teacher", near_weight=2, graph=False, trace=trace)
        x, state, scenario = gather(trace, 48, 3, torch.Generator().manual_seed(13))
        self.assertEqual(x.shape, (3, 48, 42))
        runner = ClosedLoop(model, horizon=8, use_graph=False)
        loss = runner.backward(x, state, scenario, 48)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(model.action.weight.grad).all())
        self.assertGreater(model.action.weight.grad.abs().sum().item(), 0)

    def test_factorized_cue_rehearsal_updates_action_and_latent_heads(self):
        model = make_model("mamba_stable", 1)
        generator = torch.Generator().manual_seed(148)
        obs = torch.rand(4, 20, 42, generator=generator)
        action = torch.rand(4, 19, 2, generator=generator) - 0.5
        concepts = torch.tensor([[0., 0., 0.], [1., 0., 1.], [1., 1., 0.], [0., 1., 1.]])
        rehearsal = CueRehearsal(model, graph=False, coefficient=0.4, factorized=True)
        self.assertTrue(torch.isfinite(rehearsal.backward(obs, action, concepts)))
        self.assertGreater(model.action.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.embedding.weight.grad.abs().sum().item(), 0)

    def test_retention_denominator_is_success_before_intervention(self):
        raw = {"safe_reached": torch.tensor([True, True, False]), "safe": torch.tensor([True, True, True]),
               "charged": torch.tensor([True, False, False]), "low": torch.tensor([True, False, True]),
               "low_charged": torch.tensor([True, False, False]),
               "departed": torch.tensor([True, False, False]), "resumed": torch.tensor([True, False, False])}
        after = raw | {"safe_reached": torch.tensor([False, True, True]), "charged": torch.tensor([False, False, True])}
        result = retention(raw, after)
        self.assertEqual(result["safe_arrival"], {"count": 1, "n": 2, "rate": 0.5})
        self.assertEqual(result["low_charge"], {"count": 0, "n": 1, "rate": 0})


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
