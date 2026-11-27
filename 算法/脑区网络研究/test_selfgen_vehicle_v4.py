"""Regression checks for the V4 protocol, growth and online interventions."""

from dataclasses import replace
import unittest

import torch

import selfgen_vehicle_env as env
import selfgen_vehicle_study as base
from selfgen_vehicle_v3_study import grow
from selfgen_vehicle_v4_audit import growth_null, reserve_masks
from selfgen_vehicle_v4_model import MODELS, SHAPES, make_model
from selfgen_vehicle_v4_native import static_budgets
from selfgen_vehicle_v4_novelty import NoveltyFreeTopo, new_command, strong_fault
from selfgen_vehicle_v4_objective import FullBPTT, Objective, blend_schedule, realized_motion, teacher_weight
from selfgen_vehicle_v4_study import LIMITS, Protocol, make_probe, passes, record_metrics


class SelfgenVehicleV4Test(unittest.TestCase):
    def test_pure_trajectories_remain_majority_with_teacher_labels(self):
        protocol = Protocol()
        for update in (1, 400, protocol.updates):
            policy_mix = blend_schedule(protocol, update, 1982, "cpu")
            self.assertEqual(tuple(policy_mix.shape), (160, protocol.batch))
            self.assertTrue(torch.equal(*policy_mix[0].chunk(2)))
            self.assertGreater((policy_mix == 0).float().mean().item(), 0.5)
            self.assertGreaterEqual(teacher_weight(protocol, (update - 1) / (protocol.updates - 1)),
                                    protocol.teacher_floor)
        with self.assertRaises(ValueError):
            replace(protocol, teacher_floor=0).validate()

    def test_configurations_preserve_equal_final_budgets_and_initial_weights(self):
        for shape, (m, width, k) in SHAPES.items():
            dynamic = make_model(MODELS[0], 0, shape)
            static = make_model(MODELS[1], 0, shape)
            self.assertEqual((dynamic.M, dynamic.width, dynamic.k), (m, width, k))
            self.assertEqual((static.hidden_budget, static.adjacency_budget),
                             (dynamic.hidden_budget, dynamic.adjacency_budget))
            self.assertTrue(torch.equal(dynamic.w_in, static.w_in))
            self.assertTrue(torch.equal(dynamic.w_h[dynamic.hidden_mask], static.w_h[dynamic.hidden_mask]))
            self.assertEqual(int(static.hidden_mask.sum()), static.hidden_budget)
            self.assertLessEqual(int(dynamic.hidden_mask.sum()), 0.28 * dynamic.hidden_budget)
        costs = static_budgets()
        self.assertLess(costs["B"]["structural_mac_exact_mask_max"], costs["A"]["structural_mac_exact_mask_max"])

    def test_growth_preserves_outputs_edges_and_masked_moments(self):
        model = make_model(MODELS[0], 1, "B")
        before = model.hidden_mask.clone()
        before_white = model.adjacency_mask.clone()
        optimizer = torch.optim.AdamW(model.parameters())
        for weight in (model.w_h, model.a_base):
            weight.grad = torch.ones_like(weight)
        optimizer.step()
        scene = env.sample_scenario(4, 160)
        for event in range(1, 3):
            result = grow(model, optimizer, scene, event, 2)
            self.assertEqual(result["max_forward_jump"], 0)
        self.assertTrue((model.hidden_mask | ~before).all())
        self.assertEqual(int(model.hidden_mask.sum()), model.hidden_budget)
        self.assertEqual(int(model.adjacency_mask.sum()), model.adjacency_budget)
        for weight, added in ((model.w_h, model.hidden_mask & ~before),
                              (model.a_base, model.adjacency_mask & ~before_white)):
            self.assertFalse(optimizer.state[weight]["exp_avg"][added].any())
            self.assertFalse(optimizer.state[weight]["exp_avg_sq"][added].any())
        null = growth_null(model, 1, draws=16)
        self.assertEqual(len(null["tests"]), 6)
        self.assertTrue(all(len(row["null_values"]) == 16 for row in null["tests"].values()))

    def test_auxiliary_and_policy_gradients_full_carry(self):
        cfg = replace(Protocol(), batch=4, chunk=4, pose_aux=0.4, entry_safety=0.6, paired_turn=0.3)
        model = make_model(MODELS[0], 0, "B")
        probe = make_probe(model, cfg)
        scene = base.one_scenario(4, 160, "train", "cpu", 37)
        runner = FullBPTT(Objective(model, probe, cfg), scene, 16, 4, False)
        loss, _ = runner(scene, torch.zeros(16, 4), 0.4)
        self.assertTrue(loss.isfinite().all())
        self.assertTrue(any(p.grad.abs().sum() > 0 for p in model.parameters()))
        self.assertGreater(probe.weight.grad.abs().sum().item(), 0)

    def test_teacher_is_safe_and_gate_checks_all_defined_metrics(self):
        scene = base.one_scenario(16, 256, "unseen", "cpu", 53)
        stats, _ = record_metrics(None, None, scene, 256, False)
        self.assertTrue(passes(stats))
        for key in LIMITS:
            changed = {**stats, key: {"rate": None}}
            self.assertFalse(passes(changed))

    def test_local_track_projection_matches_environment(self):
        scene = env.sample_scenario(12, 160, seed=71)
        current = env.reset(scene)
        generator = torch.Generator().manual_seed(6784)
        for tick in (0, 1, 2, 47, 54, 60):
            action = 2 * torch.rand(12, 2, generator=generator) - 1
            speed, omega = realized_motion(current, action, scene, tick)
            next_state = env.step(current, action, scene, tick)
            self.assertTrue(torch.equal(speed, next_state.v))
            self.assertTrue(torch.equal(omega, next_state.omega))
            current = next_state

    def test_novelty_open_preserves_base_route_until_visible_event(self):
        source = make_model(MODELS[0], 0, "B").eval()
        wrapper = NoveltyFreeTopo(0, "B", "rule", list(range(7, 15))).eval()
        wrapper.load_state_dict(source.state_dict())
        x = torch.rand(3, 42)
        state = wrapper.initial_state(3)
        base_output, _ = source.step(x, source.initial_state(3))
        wrapped_output, _ = wrapper.step(x, state)
        self.assertTrue(torch.equal(base_output["action"], wrapped_output["action"]))
        observed_command = torch.zeros(3, 42)
        observed_command[:, [8, 12]] = 0.57
        self.assertFalse(new_command(observed_command, torch.tensor(10)).any())
        self.assertTrue(new_command(observed_command, torch.tensor(110)).all())
        result, advanced = wrapper.step(observed_command, (*state[:-1], torch.tensor(110)))
        self.assertTrue(advanced[-2].all())
        self.assertTrue(torch.all(result["route"][:, wrapper.reserve].sum(-1) == wrapper.k - 1))
        protected = reserve_masks(wrapper, [0, 1, 2, 3], list(range(7, 15)), True)
        self.assertTrue(protected["route_input"][:4].all())
        self.assertFalse(protected["route_input"][7:15].any())
        self.assertTrue(strong_fault(torch.zeros(3, 42)).logical_not().all())

    def test_novelty_signals_are_present_in_shifted_raw_observations(self):
        for shift in (None, "fault", "rule"):
            scene = base.one_scenario(24, 160, "unseen", "cpu", 53, shift)
            state = env.reset(scene)
            detected_fault = torch.zeros_like(scene.has_fault)
            detected_rule = torch.zeros_like(scene.has_fault)
            early_fault = torch.zeros_like(detected_fault)
            early_rule = torch.zeros_like(detected_rule)
            for tick in range(160):
                observations = env.observe(state, scene, tick)
                fault = strong_fault(observations)
                rule = new_command(observations, torch.tensor(tick))
                detected_fault |= fault
                detected_rule |= rule
                early_fault |= fault & (tick <= scene.fault_step)
                early_rule |= rule & (tick < scene.rule_step)
                state = env.step(state, env.teacher_action(state, scene, tick), scene, tick)
            self.assertFalse(early_fault.any() or early_rule.any())
            self.assertEqual(detected_rule.float().mean().item(), 1 if shift == "rule" else 0)
            self.assertGreaterEqual(detected_fault.float().mean().item(), 0.85 if shift == "fault" else 0)
            if shift != "fault":
                self.assertFalse(detected_fault.any())


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
