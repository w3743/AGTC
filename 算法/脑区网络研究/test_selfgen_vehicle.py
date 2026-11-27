"""Unit and short integration tests for the independent vehicle study."""

import unittest

import torch
from torch.utils._pytree import tree_map

import selfgen_vehicle_env as env
import selfgen_vehicle_study as study
from selfgen_vehicle_model import build_model


torch.set_num_threads(1)


def policy(name="selfgen_freetopo", **kwargs):
    return build_model(name, env.OBS_DIM, env.OBS_GROUPS, **kwargs)


class EnvironmentTests(unittest.TestCase):
    def test_split_and_camera_contract(self):
        train = env.sample_scenario(64, 160, "train", seed=19)
        holdout = env.sample_scenario(64, 160, "unseen", seed=19)
        self.assertTrue(set(train.layout.tolist()).isdisjoint(holdout.layout.tolist()))
        self.assertFalse(torch.equal(train.obstacles, holdout.obstacles))
        state = env.reset(train)
        seen = env.observe(state, train, 0)
        blackout = env.observe(state, train, 48)
        self.assertEqual(seen.shape, (64, env.OBS_DIM))
        self.assertTrue((train.blackout_end - train.blackout_start).ge(60).all())
        self.assertTrue((train.blackout_end - train.blackout_start).le(110).all())
        camera_dim = env.OBS_GROUPS["camera"]
        self.assertGreater(seen[:, :camera_dim].abs().sum().item(), 0)
        self.assertFalse(blackout[:, :camera_dim].any())
        torch.testing.assert_close(seen[:, camera_dim:], blackout[:, camera_dim:])

    def test_inertia_differential_fault_and_gradients(self):
        scene = env.sample_scenario(8, 160, seed=25)
        scene = study.modify(
            scene,
            initial_heading=torch.zeros(8), mu=torch.full((8,), 0.7),
            has_fault=torch.ones(8, dtype=torch.bool), fault_step=torch.full((8,), 60),
        )
        start = env.reset(scene)
        action = torch.full((8, 2), 0.10, requires_grad=True)
        first = env.step(start, action, scene, 59)
        faulty = env.step(start, action, scene, 60)
        self.assertTrue((first.left < 0.10 * env.MAX_SPEED).all())
        torch.testing.assert_close(first.omega, torch.zeros_like(first.omega))
        self.assertTrue((faulty.omega > first.omega).all())
        self.assertTrue((faulty.v < first.v).all())
        faulty.x.sum().backward()
        self.assertTrue(torch.isfinite(action.grad).all())
        self.assertGreater(action.grad.abs().sum().item(), 0)

    def test_counterfactuals_keep_non_camera_inputs(self):
        scene = env.sample_scenario(32, 160, seed=5)
        state = env.reset(scene)
        plain = env.observe(state, scene, 0)
        for intervention in ("swap_cues_only", "swap_decoy_charger"):
            altered = env.observe(state, study.modify(scene, **{intervention: True}), 0)
            camera_dim = env.OBS_GROUPS["camera"]
            self.assertGreater((plain[:, :camera_dim] - altered[:, :camera_dim]).abs().max().item(), 0)
            torch.testing.assert_close(plain[:, camera_dim:], altered[:, camera_dim:])

    def test_oracle_can_complete_the_multistage_task(self):
        scene = env.sample_scenario(48, 256, "unseen", seed=396)
        raw, _ = study.rollout(None, scene, 256)
        groups = study.summarize(raw)
        self.assertGreater(groups["normal_arrival"]["rate"], 0.75)
        self.assertGreater(groups["low_charge"]["rate"], 0.75)
        self.assertGreater(groups["charged_resume"]["rate"], 0.75)
        self.assertGreater(groups["fault_arrival"]["rate"], 0.40)
        self.assertGreater(groups["no_collision"]["rate"], 0.75)


class TopologyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        self.model = policy(modules=8, width=16, block_size=4, rank=4, k=3)

    def test_rewire_exact_global_budgets_and_moments(self):
        model = self.model
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        pre_h = model.hidden_mask.clone()
        pre_a = model.adjacency_mask.clone()
        for weight, mask in ((model.w_h, pre_h), (model.a_base, pre_a)):
            weight.grad = torch.ones_like(weight)
            weight.grad[~mask] = 0.01
            weight.grad[0].masked_fill_(~mask[0], 100)
            with torch.no_grad():
                weight[-1].masked_fill_(mask[-1], 0.00001)
        opt.step()
        result = model.rewire(opt, fraction=0.12)
        for key, old, new, weight in (
            ("hidden", pre_h, model.hidden_mask, model.w_h),
            ("adjacency", pre_a, model.adjacency_mask, model.a_base),
        ):
            self.assertEqual(old.sum().item(), new.sum().item())
            self.assertEqual((old & ~new).sum().item(), result[key])
            self.assertEqual((~old & new).sum().item(), result[key])
            self.assertGreater(result[key], 0)
            self.assertGreater(new.flatten(1).sum(1).max().item(), new.flatten(1).sum(1).min().item())
            for slot in ("exp_avg", "exp_avg_sq"):
                self.assertFalse(opt.state[weight][slot][old ^ new].any())
        self.assertFalse(model.adjacency_mask.diag().any())
        self.assertGreater(model.hidden_mask[0].sum().item(), pre_h[0].sum().item())

    def test_dynamic_and_static_are_initially_equivalent(self):
        torch.manual_seed(8)
        static = policy("static_freetopo", modules=8, width=16, block_size=4, rank=4, k=3)
        self.assertTrue(torch.equal(self.model.hidden_mask, static.hidden_mask))
        x = torch.randn(2, 4, env.OBS_DIM)
        y, _ = self.model(x)
        s, _ = static(x)
        torch.testing.assert_close(y["action"], s["action"], atol=1e-6, rtol=1e-6)
        self.assertEqual(static.rewire(torch.optim.AdamW(static.parameters())), {"hidden": 0, "adjacency": 0})

    def test_dormant_edge_gradient_and_state_freezing(self):
        model = self.model
        x = torch.rand(5, 5, env.OBS_DIM)
        out, _ = model(x)
        out["action"].square().mean().backward()
        self.assertGreater(model.w_h.grad[~model.hidden_mask].abs().sum().item(), 0)
        self.assertGreater(model.a_base.grad[~model.adjacency_mask].abs().sum().item(), 0)
        with torch.no_grad():
            state = model.initial_state(5)
            out, next_state = model.step(x[:, 0], state)
            blocked = ~out["route"].bool()
            self.assertTrue(out["route"].sum(-1).eq(3).all())
            torch.testing.assert_close(next_state[0][blocked], state[0][blocked], rtol=0, atol=0)
            torch.testing.assert_close(next_state[1][blocked], state[1][blocked], rtol=0, atol=0)
            self.assertTrue((out["readout"][:, 0][blocked] == 0).all())
            chosen = out["route"][0].argmax()
            lesion = torch.nn.functional.one_hot(chosen, model.M).bool()
            removed, removed_state = model.step(x[:, 0], state, freeze_mask=lesion)
            self.assertEqual(removed["route"][0].sum().item(), model.k - 1)
            torch.testing.assert_close(removed_state[0][:, chosen], state[0][:, chosen])

    def test_row_degree_weight_preserving_shuffle_and_sparse_reference(self):
        model = self.model.eval()
        reference_h, reference_a = model._slow_weights(None)
        shuffled = model.shuffled_wiring(17)
        perm, mask = shuffled[:2]
        _, new_a = model._slow_weights(shuffled)
        self.assertTrue(torch.equal(mask.sum(1), model.adjacency_mask.sum(1)))
        self.assertFalse(mask.diag().any())
        for row in range(8):
            torch.testing.assert_close(
                new_a[row][mask[row]].sort().values,
                reference_a[row][model.adjacency_mask[row]].sort().values,
            )
        self.assertTrue(torch.equal(new_a, reference_a.gather(1, perm)))
        _, _, hidden_sources, hidden_mask = model.shuffled(7, scope="hidden")
        hidden, still_a = model._slow_weights(model.shuffled(7, scope="hidden"))
        self.assertTrue(torch.equal(hidden_mask.sum(-1), model.hidden_mask.sum(-1)))
        self.assertTrue(torch.equal(hidden, reference_h.gather(-1, hidden_sources)))
        self.assertTrue(torch.equal(still_a, reference_a))
        h = torch.randn(3, 8, 16)
        dense = torch.einsum("moi,bmi->bmo", reference_h, h)
        sparse = torch.zeros_like(dense)
        for module, output, source in model.hidden_mask.nonzero():
            sparse[:, module, output] += reference_h[module, output, source] * h[:, module, source]
        torch.testing.assert_close(sparse, dense, atol=1e-6, rtol=1e-5)


class TrainingTests(unittest.TestCase):
    def test_training_chunks_smoke(self):
        for name in study.MODELS:
            with self.subTest(name=name):
                model = policy(name).train()
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
                x = torch.randn(3, 5, env.OBS_DIM)
                y = torch.randn(3, 4, 2).tanh()
                before = model.action.weight.detach().clone()
                state = model.initial_state(3)
                runner = study.TrainChunk(model, x, y, state, graph=False)
                state, imitation, world = runner(x, y, state)
                optimizer.step()
                self.assertTrue(torch.isfinite(imitation))
                self.assertTrue(torch.isfinite(world))
                self.assertFalse(torch.equal(before, model.action.weight))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA Graph check requires CUDA")
    def test_eager_cuda_graph_agree(self):
        model = policy("static_freetopo", modules=8, width=16, block_size=4, rank=4, k=3).cuda()
        other = policy("static_freetopo", modules=8, width=16, block_size=4, rank=4, k=3).cuda()
        other.load_state_dict(model.state_dict())
        o = torch.randn(3, 5, env.OBS_DIM, device="cuda")
        a = torch.randn(3, 4, 2, device="cuda").tanh()
        state = model.initial_state(3)
        eager = study.TrainChunk(other, o, a, state, graph=False)
        expected = eager(o, a, state)
        expected_grad = other.action.weight.grad.clone()
        graph = study.TrainChunk(model, o, a, state, graph=True)
        self.assertIsNotNone(graph.graph, graph.graph_error)
        actual = graph(o, a, state)
        torch.testing.assert_close(actual[0][0], expected[0][0])
        torch.testing.assert_close(actual[1], expected[1])
        torch.testing.assert_close(model.action.weight.grad, expected_grad)
        next_o = torch.randn_like(o)
        carry = tree_map(lambda v: v.clone(), actual[0])
        repeated = graph(next_o, a, carry)
        uncaptured = eager(next_o, a, carry)
        torch.testing.assert_close(repeated[1], uncaptured[1])
        torch.testing.assert_close(repeated[0][0], uncaptured[0][0])
        torch.testing.assert_close(model.action.weight.grad, other.action.weight.grad)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA Graph check requires CUDA")
    def test_captured_and_eager_rollout_agree(self):
        scene = env.sample_scenario(16, 160, "unseen", "cuda", seed=19)
        state = env.reset(scene)
        with torch.inference_mode():
            captured, _ = study.capture_rollout(None, scene, state, None, {}, False, 160)
            for t in range(160):
                state = env.step(state, env.teacher_action(state, scene, t), scene, t)
        torch.testing.assert_close(captured.x, state.x)
        torch.testing.assert_close(captured.arrival_step, state.arrival_step)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA Graph check requires CUDA")
    def test_captured_policy_rollout_and_recovery_match_contract(self):
        model = policy("selfgen_freetopo", modules=8, width=16, block_size=4, rank=4, k=3).cuda().eval()
        scene = env.sample_scenario(12, 160, "unseen", "cuda", seed=19)
        state = env.reset(scene)
        with torch.inference_mode():
            memory = model.initial_state(12)
            result, _ = study.capture_rollout(model, scene, state, memory, {}, True, 160)
            memory = model.initial_state(12)
            for t in range(160):
                observation = env.observe(state, scene, t)
                output, memory = model.step(observation, memory)
                state = env.step(state, output["action"], scene, t)
        torch.testing.assert_close(result.x, state.x)
        torch.testing.assert_close(result.collisions, state.collisions)
        observations, controls, _ = study.recovery_batch(model, scene, 160, 42)
        self.assertEqual(observations.shape, (12, 161, env.OBS_DIM))
        self.assertEqual(controls.shape, (12, 160, 2))
        self.assertTrue(torch.isfinite(observations).all())


if __name__ == "__main__":
    unittest.main()
