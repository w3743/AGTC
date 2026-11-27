"""Contract tests for the Micro-AGTC and FreeTopo-CAN prototype."""

import io
import itertools
import json
import math
import struct
import unittest
from collections import OrderedDict
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from baselines import CausalTransformer, DenseGRU, FixedRandomSparseCAN, MambaSSM, parameter_count
from brain_audit import (BENCH_STEPS, benchmark_setup, counterfactual_routing_audit, eval_task,
                         export_native_input, gimbal_comparison, load_model, make_batch,
                         online_fwp_probe, protected_adapt, report_html, timing_rows)
from compare_ablations import TRAINING_METRICS, main as compare_ablations_main
from freetopo_can import CANState, FreeTopoCAN, FreeTopoRNN
from micro_agtc import (MicroAGTC, Scene, WorldState, drive_losses, flatten_observation,
                        next_observation_target, stack_transitions, wrap_pi)
from render_ablation_report import load_results, main as render_ablation_report_main
from micro_agtc import (ALL_PERMUTATIONS, ASYMMETRIC_ANGLES, TRAIN_OBSTACLE_INDICES,
                        TRAIN_PERMUTATIONS, UNSEEN_OBSTACLE_INDICES, UNSEEN_PERMUTATIONS,
                        swap_decoy_charger_objects)
from train_compare import LOSS_WEIGHTS, _lr_scheduler, main as train_main, rollout, swap_invariance_audit


def setUpModule():
    torch.set_num_threads(1)


class MicroAGTCTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.env = MicroAGTC()

    def test_vectorized_shapes_fov_occlusion_and_battery_stall(self):
        scene, state = self.env.reset(3, generator=torch.Generator().manual_seed(4))
        obs = self.env.observe(scene, state)
        self.assertEqual(obs["gimbal_cam"].shape, (3, 32))
        self.assertEqual(obs["lidar"].shape, (3, 8))
        self.assertEqual(obs["proprio"].shape, (3, 6))
        self.assertEqual(obs["context"].shape, (3, 4))

        # A target exactly outside the smooth camera window contributes no signal;
        # centered target is visible at the FOV boundary's inside edge.
        objects = state.position[:, None] + torch.tensor(
            [[[3.0, 0.0], [-3.0, 0.0], [0.0, 3.0]]]).expand(3, -1, -1)
        test_scene = Scene(objects, scene.obstacles, scene.radii, scene.mu,
                           scene.left_drag, scene.rule, torch.full((3,), 10, dtype=torch.long),
                           torch.full((3,), 20, dtype=torch.long))
        facing = WorldState(state.position, torch.zeros(3), state.tracks, torch.zeros(3),
                            state.battery, state.omega, 0)
        cam_in = self.env.observe(test_scene, facing)["gimbal_cam"].reshape(3, 8, 4)
        turned = facing._replace(psi=torch.full((3,), 2.0))
        cam_out = self.env.observe(test_scene, turned)["gimbal_cam"].reshape(3, 8, 4)
        self.assertGreater(cam_in[..., 1:3].amax().item(), 0.1)
        self.assertLess(cam_out[..., 1:3].amax().item(), 1e-3)

        occluded_scene = test_scene._replace(occ_start=torch.zeros(3, dtype=torch.long),
                                             occ_end=torch.full((3,), 2, dtype=torch.long))
        cam_occ = self.env.observe(occluded_scene, facing)["gimbal_cam"].reshape(3, 8, 4)
        self.assertTrue(torch.equal(cam_occ[..., 1:3], torch.zeros_like(cam_occ[..., 1:3])))

        depleted = facing._replace(battery=torch.zeros(3))
        next_state, _, _ = self.env.step(test_scene, depleted, torch.ones(3, 3), 0.0)
        charged = depleted._replace(battery=torch.full((3,), 0.5))
        charged_next, _, _ = self.env.step(test_scene, charged, torch.ones(3, 3), 0.0)
        depleted_motion = (next_state.position - depleted.position).norm(dim=-1)
        normal_motion = (charged_next.position - charged.position).norm(dim=-1)
        self.assertTrue((depleted_motion < normal_motion * 0.2).all())

    def test_power_drain_recharge_and_homeostatic_gradient(self):
        scene, world = self.env.reset(2, generator=torch.Generator().manual_seed(21))
        world = world._replace(theta=torch.zeros_like(world.theta),
                               battery=torch.full_like(world.battery, 0.40))
        objects = scene.objects.clone()
        objects[:, 2] = world.position + torch.tensor([[5.0, 0.0], [0.0, 0.0]])
        scene = scene._replace(objects=objects)
        action = torch.tensor([[0.5, 0.5, 1.0], [0.5, 0.5, 1.0]])
        updated, _, tr = self.env.step(scene, world, action, 5 / 16)
        expected = world.battery + self.env.dt * (
            0.60 * torch.sigmoid((0.85 - tr.charger_distance) / 0.20)
            - (0.018 + 0.004 * 0.5 + 0.004 * 5 / 16))
        torch.testing.assert_close(updated.battery, expected)
        torch.testing.assert_close(updated.psi, torch.full_like(updated.psi, 0.35))
        self.assertEqual(tr.charged.tolist(), [False, True])

        goal = torch.tensor([[0.5, 1.0], [1.5, 0.5], [1.0, 1.5]], requires_grad=True)
        charger = torch.tensor([[2.0, 2.0], [2.0, 2.0], [0.0, 2.0]], requires_grad=True)
        battery = torch.tensor([[0.25, 0.42], [0.10, 0.46], [0.20, 0.70]], requires_grad=True)
        trace = stack_transitions([
            tr._replace(goal_distance=g, charger_distance=c, battery=b)
            for g, c, b in zip(goal, charger, battery)
        ])
        losses = drive_losses(trace, torch.tensor(0.0))
        d_goal, d_charger, d_battery = torch.autograd.grad(
            losses["goal_loss"] + losses["battery_loss"], (goal, charger, battery))

        urgency = 0.17 / 0.22
        gated_weights = torch.tensor([[1.0 - 0.85 * urgency, 1.0], [0.225, 1.5], [0.30, 2.0]])
        goal_capture = (-0.5 * (goal.detach() / 0.55).square()).exp()
        expected_goal = ((goal.detach() / 5.0 - goal_capture) * gated_weights).sum() / 9.0
        expected_goal_grad = (0.2 + goal_capture * goal.detach() / 0.55**2) * gated_weights / 9.0
        torch.testing.assert_close(losses["goal_loss"], expected_goal)
        torch.testing.assert_close(d_goal, expected_goal_grad)

        charger_capture = math.exp(-0.5 * (2.0 / 0.70)**2)
        far_charger_slope = 0.2 + charger_capture * 2.0 / 0.70**2
        expected_battery = (3.0 * 0.06**2 + 2.0 * ((urgency + 1.0) * (0.4 - charger_capture) - 1.0)) / 6.0
        expected_charger_grad = (2.0 / 6.0) * torch.tensor([
            [urgency * far_charger_slope, 0.0], [far_charger_slope, 0.0], [0.2, 0.0],
        ])
        torch.testing.assert_close(losses["battery_loss"], torch.tensor(expected_battery))
        torch.testing.assert_close(d_charger, expected_charger_grad)
        torch.testing.assert_close(d_battery, torch.tensor([[0.0, 0.0], [-0.06, 0.0], [0.0, 0.0]]))

    def test_initial_battery_mixture_and_forced_low_range(self):
        for low_battery in (False, True):
            _, world = self.env.reset(1024, generator=torch.Generator().manual_seed(9),
                                      low_battery=low_battery)
            low = (world.battery >= 0.18) & (world.battery <= 0.28)
            normal = (world.battery >= 0.68) & (world.battery <= 0.95)
            self.assertTrue((low | normal).all())
            if low_battery:
                self.assertTrue(low.all())
            else:
                self.assertAlmostEqual(low.float().mean().item(), 0.30, delta=0.04)

    def test_occlusion_ranges_and_rear_gimbal_probe(self):
        for evaluation, start, length in (
                (False, (18, 28), (34, 46)), (True, (22, 34), (40, 56))):
            scene, _ = self.env.reset(128, generator=torch.Generator().manual_seed(12),
                                      evaluation=evaluation)
            self.assertTrue(((scene.occ_start >= start[0]) & (scene.occ_start <= start[1])).all())
            duration = scene.occ_end - scene.occ_start
            self.assertTrue(((duration >= length[0]) & (duration <= length[1])).all())

        scene, world = make_batch(self.env, "gimbal_scan", 32, 12)
        delta = scene.objects[torch.arange(32), scene.rule] - world.position
        bearing = torch.atan2(delta[:, 1], delta[:, 0])
        self.assertTrue((wrap_pi(bearing - world.theta - math.pi).abs() <= 0.5).all())

        class ScanInPlace(DenseGRU):
            def step(self, obs, state, lesion_mask=None):
                out = super().step(obs, state, lesion_mask)
                action = state.new_tensor([0, 0, 1]).expand(len(state), -1)
                return out._replace(action=action)

        audit = gimbal_comparison(ScanInPlace().eval(), 32, 12)
        self.assertEqual(audit["locked"], 0)
        self.assertGreater(audit["active"], 0.8)
        self.assertTrue(audit["active_significantly_better"])

    @torch.no_grad()
    def test_heading_curriculum_does_not_change_evaluation(self):
        self.env.T_eval = 3
        model = DenseGRU().eval()
        full = self.env.reset(8, generator=torch.Generator().manual_seed(0), evaluation=True)
        discounted = self.env.reset(8, generator=torch.Generator().manual_seed(0),
                                    evaluation=True, curriculum=0.0)
        torch.testing.assert_close(discounted, full, rtol=0, atol=0)
        scene, _ = discounted
        self.assertTrue((scene.occ_end > scene.occ_start).all())
        _, reference = rollout(self.env, model, 8, torch.Generator().manual_seed(0),
                               evaluation=True)
        _, with_curriculum = rollout(self.env, model, 8, torch.Generator().manual_seed(0),
                                     evaluation=True, curriculum=0.0)
        torch.testing.assert_close(with_curriculum, reference, rtol=0, atol=0)

    def test_training_curriculum_mixes_spawn_yaw_and_occlusion(self):
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            env = MicroAGTC(device=device)
            for difficulty in (0.0, 0.5, 1.0):
                with self.subTest(device=device, curriculum=difficulty):
                    gen = torch.Generator(device=env.device).manual_seed(23)
                    scene, world = env.reset(2048, generator=gen, curriculum=difficulty)
                    low = world.battery < 0.45
                    index = torch.where(low, 2, scene.rule)
                    delta = scene.objects.gather(1, index[:, None, None].expand(-1, 1, 2))[:, 0] - world.position
                    bearing = torch.atan2(delta[:, 1], delta[:, 0])
                    error = wrap_pi(world.theta - bearing).abs()
                    mean_difficulty = (1 + difficulty) / 2
                    mean_span = 0.25 + (math.pi - 0.25) * mean_difficulty
                    enabled = scene.occ_end > scene.occ_start
                    for eligible in (low, ~low):
                        self.assertAlmostEqual(error[eligible].mean().item(), mean_span / 2,
                                               delta=0.045 * mean_span)
                    self.assertAlmostEqual(enabled.float().mean().item(), mean_difficulty, delta=0.04)
                    if difficulty == 0:
                        self.assertTrue((error > 2.0).any())
                        cam = env.observe(scene, world)["gimbal_cam"].reshape(-1, 8, 4)
                        signal = cam.amax(dim=1).gather(1, (index + 1)[:, None])
                        self.assertTrue((signal > 0.025).any())
                        self.assertTrue((signal < 0.001).any())
                    elif difficulty == 1:
                        self.assertTrue(enabled.all())

    def test_rollout_penalizes_pre_action_across_steps_with_or_without_noise(self):
        self.env.T_train = 2
        batch = 4
        model = DenseGRU()
        bias = model.action_head.bias
        with torch.no_grad():
            model.action_head.weight.zero_()
            bias.copy_(torch.tensor([12.0, -12.0, 0.5]))

        legacy_weights = {name: 0.0 for name in LOSS_WEIGHTS if name != "pre_action_reg"}
        for noisy in (False, True):
            with self.subTest(noisy=noisy):
                noise_rng = torch.Generator().manual_seed(4) if noisy else None
                expected_pre_action = bias.detach().expand(self.env.T_train, batch, 3)
                if noisy:
                    noise = torch.randn(expected_pre_action.shape, generator=noise_rng.clone_state())
                    expected_pre_action = expected_pre_action + model.log_std.detach().exp() * noise
                excess = (expected_pre_action.abs() - 2.0).clamp_min(0)
                total, stats = rollout(self.env, model, batch, torch.Generator().manual_seed(3),
                                       noise_rng=noise_rng, loss_weights=legacy_weights)
                torch.testing.assert_close(model.pre_action, expected_pre_action[-1])
                torch.testing.assert_close(stats["pre_action_reg"], 2e-3 * excess.square().mean())
                torch.testing.assert_close(total, stats["pre_action_reg"])
                grad, = torch.autograd.grad(total, bias)
                expected_grad = (4e-3 / 3) * (excess * expected_pre_action.sign()).mean(dim=(0, 1))
                torch.testing.assert_close(grad, expected_grad)

    def test_rollout_models_share_environment_device(self):
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            env = MicroAGTC(device=device)
            env.T_train = env.T_eval = 3
            for factory in (FreeTopoCAN, DenseGRU, FixedRandomSparseCAN, MambaSSM, CausalTransformer):
                with self.subTest(device=device, model=factory.__name__):
                    model = factory().to(device)
                    scene_rng = torch.Generator(device=env.device).manual_seed(3)
                    noise_rng = torch.Generator(device=env.device).manual_seed(4)
                    loss, _ = rollout(env, model, 4, scene_rng, noise_rng=noise_rng, curriculum=0.5)
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    model.eval()
                    with torch.no_grad():
                        _, stats = rollout(env, model, 4, scene_rng, evaluation=True, curriculum=0.0)
                    self.assertEqual(stats["reached_goal"].device.type, device)
                    mask = torch.zeros(model.M, dtype=torch.bool, device=env.device)
                    mask[0] = True
                    obs = env.observe(*env.reset(4, generator=scene_rng))
                    with torch.no_grad():
                        out = model.step(obs, model.initial_state(4), lesion_mask=mask)
                    self.assertFalse(out.awake[:, 0].any())

    def test_full_rollout_backward_has_finite_gradients(self):
        scene, world = self.env.reset(2, generator=torch.Generator().manual_seed(12))
        model = FreeTopoCAN()
        state = CANState(torch.randn(2, 16, 48), torch.randn(2, 16, 8))
        obs = self.env.observe(scene, world)
        transitions, errors = [], []
        for _ in range(4):
            out = model.step(obs, state)
            state = out.state
            world, obs, transition = self.env.step(scene, world, out.action,
                                                   out.awake.float().mean())
            transitions.append(transition)
            errors.append(out.world_pred.square().mean())
        losses = drive_losses(stack_transitions(transitions), torch.stack(errors).mean())
        sum(losses.values()).backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))


class FreeTopoTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.model = FreeTopoCAN().eval()
        self.obs = MicroAGTC().observe(*MicroAGTC().reset(1, generator=torch.Generator().manual_seed(2)))

    def test_shapes_exact_k_sleep_freeze_and_lesion_silence(self):
        model = self.model
        state = CANState(torch.randn(2, model.M, model.d), torch.randn(2, model.M, model.r))
        obs = {k: v.expand(2, -1) for k, v in self.obs.items()}
        out = model.step(obs, state)
        self.assertEqual(out.action.shape, (2, 3))
        self.assertEqual(out.world_pred.shape, (2, 16))
        self.assertEqual(out.state.h.shape, (2, 16, 48))
        self.assertTrue(torch.equal(out.awake.sum(dim=-1), torch.full((2,), model.K)))
        asleep = ~out.awake
        self.assertTrue(torch.equal(out.state.h[asleep], state.h[asleep]))
        self.assertTrue(torch.equal(out.state.m[asleep], state.m[asleep]))

        lesion = torch.zeros(16, dtype=torch.bool)
        lesion[3] = True
        lesioned = model.step(obs, model.initial_state(2), lesion_mask=lesion)
        self.assertFalse(lesioned.awake[:, 3].any())
        self.assertTrue(torch.equal(lesioned.state.h[:, 3], torch.zeros_like(lesioned.state.h[:, 3])))
        self.assertTrue(torch.equal(lesioned.state.m[:, 3], torch.zeros_like(lesioned.state.m[:, 3])))

    @torch.no_grad()
    def test_sparse_cpu_matches_dense_step_through_160_steps(self):
        for d in (48, 192):
            for lesion in (False, True):
                with self.subTest(d=d, lesion=lesion):
                    self.check_sparse_rollout(FreeTopoCAN(d=d).eval(), lesion)

    def check_sparse_rollout(self, model, lesion):
        # Single-step comparison starts from identical state.
        initial = model.initial_state(1)
        full = model.step(self.obs, initial)
        sparse = model.step_sparse_cpu(self.obs, initial)
        lesion_mask = F.one_hot(full.awake[0].nonzero()[0, 0], model.M).bool() if lesion else None
        self.assertLess(max((full.action - sparse.action).abs().max().item(),
                            (full.state.h - sparse.state.h).abs().max().item(),
                            (full.state.m - sparse.state.m).abs().max().item()), 1e-5)
        s_full, s_sparse = initial, initial
        env = MicroAGTC()
        scene, world = env.reset(1, generator=torch.Generator().manual_seed(5), evaluation=True)
        obs = env.observe(scene, world)
        for i in range(160):
            mask = lesion_mask if i >= 16 else None
            full = model.step(obs, s_full, lesion_mask=mask)
            sparse = model.step_sparse_cpu(obs, s_sparse, lesion_mask=mask)
            self.assertTrue(torch.equal(full.awake, sparse.awake))
            self.assertTrue(torch.equal(full.hard_det, sparse.hard_det))
            diff = max((full.action - sparse.action).abs().max().item(),
                       (full.state.h - sparse.state.h).abs().max().item(),
                       (full.state.m - sparse.state.m).abs().max().item(),
                       (full.world_pred - sparse.world_pred).abs().max().item(),
                       (full.wake_probs - sparse.wake_probs).abs().max().item())
            self.assertLess(diff, 1e-5)
            s_full, s_sparse = full.state, sparse.state
            world, obs, _ = env.step(scene, world, full.action, full.awake.float().mean(-1))

    def test_load_legacy_weights_without_read_norm(self):
        current = self.model.state_dict()
        d = self.model.d
        expected = {**current, "W_q": F.pad(current["W_q"][..., d:], (d, 0))}
        for version in (1, 2):
            with self.subTest(version=version):
                legacy = OrderedDict(current)
                legacy["W_q"] = current["W_q"][..., d:].contiguous()
                if version == 1:
                    for name in ("P", "W_q", "W_k", "U", "W_cell", "V"):
                        legacy[name] = legacy[name].transpose(1, 2).contiguous()
                else:
                    legacy["read_norm.weight"] = torch.ones(d)
                    legacy["read_norm.bias"] = torch.zeros(d)
                restored = FreeTopoCAN()
                restored.load_state_dict(legacy)
                for name, weight in restored.state_dict().items():
                    self.assertTrue(torch.equal(weight, expected[name]), name)

    def test_dense_parameter_match(self):
        for d in (48, 192):
            a = parameter_count(FreeTopoCAN(d=d))
            b = parameter_count(DenseGRU(target_params=a))
            self.assertLessEqual(abs(a - b) / a, 0.05)
            self.assertEqual(parameter_count(FixedRandomSparseCAN(d=d)), a)

    def test_modern_baseline_parameter_match_and_rng(self):
        target = parameter_count(self.model)
        counts = {"FreeTopoCAN": target, "DenseGRU": parameter_count(DenseGRU()),
                  "FixedRandomSparseCAN": parameter_count(FixedRandomSparseCAN())}
        for factory in (MambaSSM, CausalTransformer):
            with self.subTest(model=factory.__name__):
                with torch.random.fork_rng(devices=[]):
                    automatic = factory()
                    auto_rng = torch.get_rng_state()
                with torch.random.fork_rng(devices=[]):
                    explicit = factory(target_params=target)
                    torch.testing.assert_close(torch.get_rng_state(), auto_rng)
                torch.testing.assert_close(automatic.state_dict(), explicit.state_dict())
                actual = parameter_count(automatic)
                if isinstance(automatic, MambaSSM):
                    # Two independent layers and M-aligned widths leave a gap at the
                    # current FreeTopoCAN budget. Verify the closest legal width.
                    for width in (automatic.d_model - automatic.M, automatic.d_model + automatic.M):
                        alternative = parameter_count(MambaSSM(d_model=width))
                        self.assertLess(abs(actual - target), abs(alternative - target))
                    for block in automatic.blocks:
                        dt = F.softplus(block.dt_proj.bias)
                        self.assertTrue(((0.05 <= dt) & (dt <= 0.30)).all())
                else:
                    self.assertLess(abs(actual - target) / target, 0.03)
                counts[factory.__name__] = actual
        print(f"\nDefault parameter counts: {counts}", flush=True)

    @torch.no_grad()
    def test_modern_baseline_cpu_streaming_and_audit(self):
        env = MicroAGTC()
        for name, model in (("mamba_ssm", MambaSSM()), ("causal_transformer", CausalTransformer())):
            with self.subTest(model=name):
                model.eval()
                scene, world = env.reset(1, generator=torch.Generator().manual_seed(5), evaluation=True)
                obs = env.observe(scene, world)
                metadata, funcs = benchmark_setup(model, env, scene, world, obs)
                path = f"{type(model).__name__}.step"
                self.assertEqual(tuple(funcs), (path,))
                self.assertEqual(metadata["parameter_count"], parameter_count(model))
                self.assertEqual(metadata["d_model"], model.d_model)
                self.assertEqual(metadata["n_layers"], model.n_layers)
                macs = (model.core_macs_per_step(BENCH_STEPS) if isinstance(model, CausalTransformer)
                        else model.core_macs_per_step())
                self.assertEqual(metadata["recurrent_core_macs_per_step"], {path: macs})
                timing = {"median_ms_per_step": 1.0}
                rows = list(timing_rows({name: {"timings": {path: timing}}}, {}, {}))
                self.assertEqual(rows, [(f"d48 · {name} · {path}", timing, None)])
                state = model.initial_state(1)
                for i in range(256):
                    out = funcs[path](obs, state)
                    self.assertEqual(out.action.shape, (1, 3))
                    self.assertTrue(torch.isfinite(out.action).all())
                    self.assertTrue(torch.isfinite(out.world_pred).all())
                    self.assertTrue(out.awake.all())
                    state = out.state
                    if isinstance(model, CausalTransformer):
                        self.assertEqual(state.step_idx, i + 1)
                        shape = (model.n_layers, 1, model.n_heads, i + 1, model.head_dim)
                        self.assertEqual(state.k_cache.shape, shape)
                        self.assertEqual(state.v_cache.shape, shape)
                    world, obs, _ = env.step(scene, world, out.action, out.awake.float().mean(-1))
                if isinstance(model, MambaSSM):
                    self.assertEqual(state.shape, (1, model.n_layers, model.d_inner, model.d_state))
                    self.assertTrue(torch.isfinite(state).all())
                    mask = torch.arange(model.M) == 3
                    lesioned = model.step(obs, state, lesion_mask=mask)
                    inner_mask = mask.repeat_interleave(model.d_inner // model.M)
                    self.assertEqual(lesioned.state[:, :, inner_mask, :].count_nonzero().item(), 0)

    def test_modern_baseline_96_step_backward(self):
        for model in (MambaSSM(), CausalTransformer()):
            with self.subTest(model=type(model).__name__):
                state = model.initial_state(1)
                losses = []
                for _ in range(96):
                    out = model.step(self.obs, state)
                    state = out.state
                    losses.append(out.world_pred.square().mean())
                torch.stack(losses).mean().backward()
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                    for p in model.parameters()))
                self.assertGreater(model.blocks[0].out_proj.weight.grad.norm().item()
                                   if isinstance(model, MambaSSM)
                                   else model.blocks[0].qkv_proj.weight.grad.norm().item(), 0)

    def test_audit_loads_explicit_checkpoint_widths(self):
        models = {"dense_gru": DenseGRU(hidden_size=32), "mamba_ssm": MambaSSM(d_model=32),
                  "causal_transformer": CausalTransformer(d_model=32, mlp_hidden=96)}
        for name, model in models.items():
            with self.subTest(model=name):
                checkpoint = io.BytesIO()
                torch.save({"model_state_dict": model.state_dict()}, checkpoint)
                checkpoint.seek(0)
                restored = load_model(name, checkpoint)
                self.assertFalse(restored.training)
                torch.testing.assert_close(restored.state_dict(), model.state_dict())

    def test_routing_exploration_and_regularizer_gradients(self):
        model = self.model
        with torch.no_grad():
            for param in model.router.parameters():
                param.zero_()
        obs = {k: v.expand(32, -1) for k, v in self.obs.items()}
        state = model.initial_state(32)
        out = model.step(obs, state)
        self.assertTrue(torch.equal(out.awake, model.step(obs, state).awake))
        torch.testing.assert_close(out.wake_probs.sum(-1), torch.ones(32))
        model.train()
        explored = model.step(obs, state)
        self.assertTrue((explored.awake.sum(dim=-1) == model.K).all())
        self.assertTrue(explored.awake.any(dim=0).all())
        self.assertFalse(torch.equal(out.awake, explored.awake))
        self.assertTrue(torch.equal(out.awake, out.hard_det))
        self.assertTrue(torch.equal(out.hard_det, explored.hard_det))

        logits = torch.zeros(2, 3, model.M, requires_grad=True)
        hard = torch.zeros_like(logits, dtype=torch.bool)
        hard[..., :model.K] = True
        model.routing_regularizer(hard, logits.softmax(-1)).backward()
        self.assertTrue((logits.grad[..., :model.K] > 0).all())
        self.assertTrue((logits.grad[..., model.K:] < 0).all())

        in_bounds = torch.stack([torch.roll(hard[0, 0], i) for i in range(model.M)]
                                + [hard[0, 0]] * 8)
        probs = (10 * hard[0, 0].float()).softmax(-1).expand(1, len(in_bounds), -1)
        reg = model.routing_regularizer(in_bounds.unsqueeze(0), probs)
        self.assertEqual(reg.item(), 0)

    def test_dead_column_keeps_wake_gradient_at_tiny_probability(self):
        model = FreeTopoCAN(M=2, K=1)
        logits = torch.tensor([0.0, -13.5], requires_grad=True)
        p = logits.softmax(-1)
        hard = torch.tensor([True, False]).view(1, 1, 2)
        self.assertGreater(p[1].item(), 1e-6)
        self.assertLess(p[1].item(), 2e-6)
        reg = model.routing_regularizer(hard, p.view_as(hard))
        grad, = torch.autograd.grad(reg, logits)
        dead_grad = -(0.12 + 2.0 * (1.0 - 0.60) * p[1]) * p[0]
        torch.testing.assert_close(grad, torch.stack((-dead_grad, dead_grad)))

    def test_rollout_regularizes_deterministic_routes(self):
        model = self.model.train()
        with torch.no_grad():
            for parameter in model.router.parameters():
                parameter.zero_()
        env = MicroAGTC()
        env.T_train = 2
        with patch.object(model, "routing_regularizer", wraps=model.routing_regularizer) as regularize:
            _, stats = rollout(env, model, 32, torch.Generator().manual_seed(0))
        hard_det, _ = regularize.call_args.args
        self.assertEqual(hard_det.shape, (2, 32, model.M))
        self.assertEqual(hard_det.any(dim=(0, 1)).sum().item(), model.K)
        self.assertEqual(stats["min_usage"].item(), 0)
        self.assertEqual(stats["max_usage"].item(), 1)

    def test_dynamic_queries_and_keys_receive_gradients_after_first_write(self):
        model = self.model
        state = model.step(self.obs, model.initial_state(1)).state
        out = model.step(self.obs, state)
        q_grad, k_grad = torch.autograd.grad(out.state.h.square().sum(), (model.W_q, model.W_k))
        for grad in (q_grad[..., :model.d], k_grad):
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(grad.norm().item(), 0)

    def test_fixed_random_routing_is_stable(self):
        fixed = FixedRandomSparseCAN()
        obs = {k: v.expand(32, -1) for k, v in self.obs.items()}
        state = fixed.initial_state(32)
        self.assertTrue(torch.equal(fixed.step(obs, state).awake, fixed.step(obs, state).awake))

    def test_ten_step_training_smoke(self):
        model = FreeTopoCAN()
        env = MicroAGTC()
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
        before = [p.detach().clone() for p in model.parameters()]
        scene_rng = torch.Generator().manual_seed(123)
        for _ in range(10):
            scene, world = env.reset(2, generator=scene_rng)
            state = model.initial_state(2)
            obs = env.observe(scene, world)
            out = model.step(obs, state)
            world, next_obs, tr = env.step(scene, world, out.action, out.awake.float().mean())
            world_loss = F.mse_loss(out.world_pred,
                torch.cat((next_obs["lidar"], next_obs["proprio"], next_obs["context"][:, (0, 3)]), -1))
            losses = drive_losses(stack_transitions([tr]), world_loss)
            loss = sum(losses.values()) + model.routing_regularizer(
                out.hard_det.unsqueeze(0), out.wake_probs.unsqueeze(0))
            self.assertTrue(torch.isfinite(loss))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.parameters())))
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))


FULL_KWARGS = dict(use_input_ema=True, use_block_fwp=True, use_pred_err=True, use_signed_graph=True)


class FreeTopoExtensionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)
        self.env = MicroAGTC()
        self.scene, self.world = self.env.reset(1, generator=torch.Generator().manual_seed(5),
                                                evaluation=True)
        self.obs = self.env.observe(self.scene, self.world)

    def test_base_alias_and_full_parameter_counts(self):
        self.assertIs(FreeTopoRNN, FreeTopoCAN)
        base, full = FreeTopoCAN(), FreeTopoRNN(**FULL_KWARGS)
        self.assertEqual(base.initial_state(1)[2:], (None, None, None))
        self.assertEqual(parameter_count(base), 326_694)
        self.assertEqual(parameter_count(full), 418_070)

    def test_input_ema_feeds_router_and_sensory_projection(self):
        model = FreeTopoRNN(use_input_ema=True).eval()
        rho = model.ema_logits.sigmoid()
        expected_rho = torch.linspace(math.log(0.50), math.log(0.96), model.mod_dim).exp()
        torch.testing.assert_close(rho, expected_rho.expand(4, -1))
        torch.testing.assert_close(model.ema_mix, torch.full_like(rho, 0.2))
        state = model.initial_state(1)._replace(ema=torch.rand(1, 4, model.mod_dim))
        z = model.encoder(self.obs)
        expected_ema = rho * state.ema + (1 - rho) * z
        effective = z + model.ema_mix * expected_ema
        with (patch.object(model, "_scores", wraps=model._scores) as scores,
              patch.object(model, "_cell", wraps=model._cell) as cell):
            out = model.step(self.obs, state)
        torch.testing.assert_close(out.state.ema, expected_ema)
        torch.testing.assert_close(scores.call_args.args[0], effective)
        sensory = (effective.unsqueeze(0) * model.E.T[:, None, :, None]).flatten(2)
        torch.testing.assert_close(cell.call_args.args[0], sensory @ model.P.transpose(1, 2))
        self.assertIsNone(out.state.fast_w)
        self.assertIsNone(out.state.prev_pred)

    def test_block_fwp_gated_delta_and_readout(self):
        model = FreeTopoRNN(M=2, K=1, fwp_dim=1, use_block_fwp=True).eval()
        self.assertEqual(model.W_fwp_in.shape, (2, 5, 2 * model.d))
        self.assertEqual(model.W_fwp_out.shape, (2, model.d, 1))
        torch.testing.assert_close(model.b_fwp_in[:, -1].sigmoid(), torch.full((2,), 0.85))
        state = model.initial_state(1)
        self.assertEqual(state.fast_w.shape, (1, 2, 1, 1))
        self.assertEqual(state.fast_w.count_nonzero(), 0)
        with torch.no_grad():
            model.W_fwp_in.zero_()
            model.b_fwp_in[:, :3].fill_(1)
            model.W_fwp_out.fill_(0.02)
            state = state._replace(fast_w=torch.full_like(state.fast_w, 0.4))
            with patch.object(model, "_cell", wraps=model._cell) as cell:
                out = model.step(self.obs, state)
            expected = 0.85 * 0.4 + 0.5 * (math.tanh(1) - 0.4)
            torch.testing.assert_close(out.state.fast_w[out.awake], torch.full((1, 1, 1), expected))
            awake_context = cell.call_args.args[1].transpose(0, 1)[out.awake]
            torch.testing.assert_close(awake_context, torch.full((1, model.d), 0.02 * expected))
            large_state = state._replace(fast_w=torch.full_like(state.fast_w, 100))
            clipped = model.step(self.obs, large_state)
            torch.testing.assert_close(clipped.state.fast_w[clipped.awake], torch.full((1, 1, 1), 4.0))
        self.assertIsNone(out.state.ema)
        self.assertIsNone(out.state.prev_pred)

    def test_fast_weight_dormant_freeze_and_sparse_selection(self):
        model = FreeTopoRNN(use_block_fwp=True, fwp_dim=4)
        state = model.initial_state(1)
        state = state._replace(fast_w=torch.randn_like(state.fast_w))
        dense = model.step(self.obs, state)
        asleep = ~dense.awake
        self.assertTrue(torch.equal(dense.state.fast_w[asleep].view(torch.int32),
                                    state.fast_w[asleep].view(torch.int32)))
        model.eval()
        intact = model.step_sparse_cpu(self.obs, state)
        lesion = intact.awake[0].clone()
        lesion[intact.awake[0].nonzero()[0]] = False
        with patch.object(model, "_fast_weight_step", wraps=model._fast_weight_step) as fwp:
            sparse = model.step_sparse_cpu(self.obs, state, lesion_mask=lesion)
        selected = fwp.call_args.kwargs["idx"]
        self.assertEqual(selected.numel(), 1)
        self.assertEqual(fwp.call_args.args[0].shape[0], selected.numel())
        self.assertTrue(sparse.awake[0, selected].all())
        asleep = ~sparse.awake & ~lesion
        self.assertTrue(torch.equal(sparse.state.fast_w[asleep].view(torch.int32),
                                    state.fast_w[asleep].view(torch.int32)))
        self.assertEqual(sparse.state.fast_w[:, lesion].count_nonzero(), 0)
        with patch.object(model, "_fast_weight_step", wraps=model._fast_weight_step) as fwp:
            silent = model.step_sparse_cpu(self.obs, state, lesion_mask=intact.awake[0])
        fwp.assert_not_called()
        self.assertFalse(silent.awake.any())

    def test_prediction_error_detach_clamp_and_both_projections(self):
        model = FreeTopoRNN(use_pred_err=True).eval()
        state = model.initial_state(1)
        self.assertIsNone(state.prev_pred)
        self.assertEqual(model.err_router.weight.count_nonzero(), 0)
        self.assertEqual(model.err_router.bias.count_nonzero(), 0)
        with torch.no_grad():
            model.err_router.weight[0].fill_(0.1)
            model.err_proj.bias.fill_(0.1)
        flat = flatten_observation(self.obs)
        z = model.encoder(self.obs)
        with patch.object(model, "_scores", wraps=model._scores) as scores:
            first = model.step(flat, state)
        torch.testing.assert_close(scores.call_args.args[0], z)
        self.assertIsNone(first.state.prev_pred.grad_fn)
        torch.testing.assert_close(first.state.prev_pred, first.world_pred)
        target = next_observation_target(self.obs)
        previous = (target + torch.linspace(-6, 6, 16)).requires_grad_()
        state = first.state._replace(prev_pred=previous)
        error = (previous - target).detach().clamp(-3, 3)
        effective = z + model.err_proj(error).reshape_as(z)
        with patch.object(model, "_cell", wraps=model._cell) as cell:
            out = model.step(flat, state)
        torch.testing.assert_close(out.action, model.step(self.obs, state).action)
        torch.testing.assert_close(out.wake_probs, (model._scores(effective, state.m)
                                                   + model.err_router(error)).softmax(-1))
        sensory = (effective.unsqueeze(0) * model.E.T[:, None, :, None]).flatten(2)
        torch.testing.assert_close(cell.call_args.args[0], sensory @ model.P.transpose(1, 2))
        grad, = torch.autograd.grad(out.action.sum(), previous, allow_unused=True)
        self.assertIsNone(grad)
        self.assertIsNone(out.state.ema)
        self.assertIsNone(out.state.fast_w)

    def test_signed_graph_preserves_sign_and_measures_absolute_density(self):
        model = FreeTopoRNN(M=2, K=2, use_signed_graph=True).eval()
        with torch.no_grad():
            model.A_logits.copy_(torch.tensor([[5.0, -0.7], [0.7, -5.0]]))
        expected = torch.tensor([[0.0, -0.7], [0.7, 0.0]]).tanh()
        torch.testing.assert_close(model.A, expected)
        torch.testing.assert_close(model.topology_densities()["A_density"], expected.abs().mean() * 2)
        state = model.initial_state(1)._replace(m=torch.ones(1, 2, model.r))
        with patch.object(model, "_cell", wraps=model._cell) as signed:
            out = model.step(self.obs, state)
        with torch.no_grad():
            model.A_logits.neg_()
        with patch.object(model, "_cell", wraps=model._cell) as reversed_sign:
            model.step(self.obs, state)
        torch.testing.assert_close(signed.call_args.args[1], -reversed_sign.call_args.args[1])
        self.assertEqual(out.state[2:], (None, None, None))

    def test_full_160_step_sparse_equivalence_and_mac_count(self):
        for d in (48, 192):
            with self.subTest(d=d):
                model = FreeTopoRNN(d=d, **FULL_KWARGS).eval()
                with torch.no_grad():
                    model.err_router.weight.normal_(std=0.02)
                result, _ = benchmark_setup(model, self.env, self.scene, self.world, self.obs)
                for case in ("160_intact", "160_lesion"):
                    self.assertLess(result["equivalence"][case], 1e-5)
                    self.assertEqual(result["route_disagreement_steps"][case], 0)
                self.assertTrue(result["passed"], result)
                f = model.fwp_dim
                per_receiver = 4 * model.mod_dim * d + 4 * d * model.r + 6 * d**2 + 2 * model.M * model.r
                per_receiver += 2 * d * (3 * f + 2) + d * f + 3 * f**2
                macs = result["recurrent_core_macs_per_step"]
                self.assertEqual(macs["step_sparse_cpu"], model.K * per_receiver + model.M * model.r**2)
                self.assertEqual(macs["step"], model.M * per_receiver + model.M * model.r**2)

    def test_full_96_step_backward(self):
        model = FreeTopoRNN(**FULL_KWARGS)
        self.assertEqual(self.env.T_train, 96)
        loss, _ = rollout(self.env, model, 2, torch.Generator().manual_seed(21),
                          noise_rng=torch.Generator().manual_seed(22))
        self.assertTrue(loss.isfinite())
        loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(param.grad.isfinite().all(), name)
        for name in ("ema_logits", "W_fwp_in", "W_fwp_out", "err_router.weight", "err_proj.weight", "A_logits"):
            self.assertGreater(dict(model.named_parameters())[name].grad.abs().sum().item(), 0, name)

    def test_warmup_and_cosine_learning_rates(self):
        for warmup, expected in (
            (0, [1.0, 0.2 + 0.4 * (1 + math.cos(math.pi / 3)),
                 0.2 + 0.4 * (1 + math.cos(2 * math.pi / 3)), 0.2]),
            (2, [0.5, 1.0, 0.6, 0.2]),
            (4, [0.25, 0.5, 0.75, 1.0]),
        ):
            with self.subTest(warmup=warmup):
                optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
                scheduler = _lr_scheduler(optimizer, SimpleNamespace(
                    warmup_steps=warmup, steps=4, lr=1.0, min_lr=0.2))
                rates = []
                for step in range(4):
                    rates.append(optimizer.param_groups[0]["lr"])
                    optimizer.step()
                    if step < 3:
                        scheduler.step()
                torch.testing.assert_close(torch.tensor(rates), torch.tensor(expected))

    def test_extension_checkpoint_roundtrip(self):
        kwargs = {**FULL_KWARGS, "fwp_dim": 7}
        for name, cls in (("freetopo", FreeTopoRNN), ("fixed_sparse", FixedRandomSparseCAN)):
            with self.subTest(model=name):
                model = cls(**kwargs).eval()
                checkpoint = io.BytesIO()
                torch.save({"model_state_dict": model.state_dict(), "meta": {"model_kwargs": kwargs}},
                           checkpoint)
                checkpoint.seek(0)
                restored = load_model(name, checkpoint)
                self.assertFalse(restored.training)
                for key, value in kwargs.items():
                    self.assertEqual(getattr(restored, key), value)
                torch.testing.assert_close(restored.state_dict(), model.state_dict())
                torch.testing.assert_close(restored.A, model.A)
                if name == "fixed_sparse":
                    self.assertTrue((restored.A < 0).any())
                state = model.initial_state(1)
                restored_state = restored.initial_state(1)
                for _ in range(2):
                    out, loaded = model.step(self.obs, state), restored.step(self.obs, restored_state)
                    torch.testing.assert_close(loaded, out)
                    state, restored_state = out.state, loaded.state

    def test_cfr_audit_forces_routes_and_preserves_model(self):
        model = FreeTopoRNN(**FULL_KWARGS)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        forced = []
        original_step = model.step

        def record_step(obs, state, **kwargs):
            out = original_step(obs, state, **kwargs)
            if kwargs.get("route_indices") is not None:
                self.assertFalse(model.training)
                self.assertFalse(torch.is_grad_enabled())
                forced.append(out.awake.tolist())
            return out

        with patch.object(model, "step", side_effect=record_step):
            result = counterfactual_routing_audit(model, episodes=2, seed=7)
        self.assertTrue(model.training)
        torch.testing.assert_close(dict(model.named_parameters()), before)
        self.assertAlmostEqual(sum(result["normal_battery_mean_awake"]), model.K, places=6)
        self.assertEqual(sum(result["fixed_route_mask"]), model.K)
        self.assertEqual(len(forced), 2 * result["horizon"])
        self.assertTrue(all(awake == [result["fixed_route_mask"]] * 2 for awake in forced))
        self.assertEqual(set(result["probes"]), {"low_bat_charge", "occluded_memory"})
        for probe in result["probes"].values():
            self.assertEqual(probe["eligible_episodes"], 2)
            self.assertEqual(probe["drop"], probe["baseline"] - probe["fixed_route"])
        html = report_html({"figures": [], "benchmarks": {}, "synthetic_scaling": {},
                            "native_cpp": {"available": False}, "benchmark_host": {"architecture": "CPU"},
                            "run_dir": ".", "device": "cpu", "checkpoint_count": 1,
                            "cfr_audit": {"freetopo": result}})
        self.assertIn("CFR-Audit", html)
        self.assertIn("low_bat_charge", html)
        self.assertIn("occluded_memory", html)


class FreeTopoV2Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)
        self.env = MicroAGTC()
        self.scene, self.world = self.env.reset(1, generator=torch.Generator().manual_seed(5),
                                                evaluation=True)
        self.obs = self.env.observe(self.scene, self.world)
        self.kwargs = {**FULL_KWARGS, "use_adaptive_k": True, "use_global_mod": True}

    def test_adaptive_bounds_probabilities_noise_and_forced_routes(self):
        for kwargs in ({"k_min": 0}, {"k_max": 17}, {"k_target": 1.0}, {"k_target": 9.0}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                FreeTopoCAN(use_adaptive_k=True, **kwargs)
        model = FreeTopoCAN(M=6, K=5, use_adaptive_k=True, k_max=4).train()
        scores = torch.tensor([[0.8, 0.6, 0.4, 0.2, -0.3, -0.5]]).expand(3, -1)
        delta_thresh = torch.tensor([[1.0], [0.2], [-1.0]])
        z = torch.zeros(3, 4, model.mod_dim)
        state = model.initial_state(3)
        lesion = torch.tensor([True, False, False, False, False, False])
        jitter = torch.tensor([0.0, 0.0, 0.0, 0.1, 0.0, 0.0]).expand_as(scores)
        with patch.object(model, "_scores", return_value=scores), patch(
                "torch.randn_like", return_value=jitter / model.route_noise_std):
            _, hard, probs, _, hard_det = model._route(z, state, lesion, delta_thresh=delta_thresh)
            self.assertEqual(hard_det.sum(1).tolist(), [1, 2, 3])
            self.assertEqual(hard.sum(1).tolist(), [1, 3, 3])
            torch.testing.assert_close(probs, (scores - delta_thresh).sigmoid().masked_fill(lesion, 0))
            indices = torch.tensor([1, 2, 3, 4, 5])
            _, forced, _, _, forced_det = model._route(z, state, lesion, route_indices=indices,
                                                      delta_thresh=delta_thresh)
            self.assertTrue(torch.equal(forced, forced_det))
            self.assertTrue(torch.equal(forced, (~lesion).expand(3, -1)))
            fixed_loss = FreeTopoCAN(M=6, K=5).routing_regularizer(hard_det[None], probs[None])
            soft_k = probs.sum(-1)
            k_ste = hard_det.float().sum(-1) + (soft_k - soft_k.detach())
            budget_loss = 0.15 * (k_ste.mean() - model.k_target).square()
            loss = model.routing_regularizer(hard_det[None], probs[None])
            torch.testing.assert_close(loss, fixed_loss + budget_loss)
            loss.backward()
            self.assertGreater(model.route_threshold.grad.abs().item(), 0)

    def test_adaptive_budget_lowers_threshold_when_soft_count_matches_target(self):
        model = FreeTopoCAN(use_adaptive_k=True, k_min=2, k_target=4.0).eval()
        scores = torch.full((1, model.M), 0.25).logit()
        z = torch.zeros(1, 4, model.mod_dim)
        with patch.object(model, "_scores", return_value=scores):
            _, _, probs, _, hard_det = model._route(z, model.initial_state(1), None)

        self.assertEqual(probs.sum().item(), 4.0)
        self.assertEqual(hard_det.sum().item(), 2)
        loss = model.routing_regularizer(hard_det[None], probs[None])
        loss.backward()
        self.assertGreater(model.route_threshold.grad.item(), 0.0)

    def test_film_zero_init_and_prediction_error_without_feedback(self):
        base = FreeTopoCAN(use_block_fwp=True).eval()
        mod = FreeTopoCAN(use_block_fwp=True, use_global_mod=True).eval()
        incompatible = mod.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(incompatible.missing_keys, ["global_mod.weight", "global_mod.bias"])
        original = base.step(self.obs, base.initial_state(1))
        with patch.object(mod.global_mod, "forward", wraps=mod.global_mod.forward) as film:
            actual = mod.step(self.obs, mod.initial_state(1))
            torch.testing.assert_close(actual.action, original.action, rtol=0, atol=0)
            torch.testing.assert_close(actual.state.fast_w, original.state.fast_w, rtol=0, atol=0)
            battery = self.obs["context"][:, 0]
            expected = torch.stack((
                battery, ((0.42 - battery).relu() / 0.22).clamp(max=1),
                self.obs["lidar"].amax(-1), self.obs["context"][:, 3],
                self.obs["proprio"][:, :2].abs().mean(-1), torch.zeros_like(battery),
            ), dim=-1)
            torch.testing.assert_close(film.call_args.args[0], expected)
            mod.step(flatten_observation(self.obs), actual.state)
            error = (actual.world_pred - next_observation_target(self.obs)).clamp(-3, 3)
            torch.testing.assert_close(film.call_args.args[0][:, -1], error.square().mean(-1).sqrt())

    def test_v2_160_step_sparse_equivalence_and_mac_count(self):
        for d in (48, 192):
            with self.subTest(d=d):
                model = FreeTopoCAN(d=d, **self.kwargs).eval()
                with torch.no_grad():
                    model.global_mod.weight.normal_(std=0.3)
                    model.global_mod.bias.normal_(std=0.2)
                    model.err_router.weight.normal_(std=0.02)
                result, _ = benchmark_setup(model, self.env, self.scene, self.world, self.obs)
                self.assertTrue(result["passed"], result)
                self.assertLess(result["equivalence"]["160_intact"], 1e-5)
                self.assertLess(result["equivalence"]["160_lesion"], 1e-5)
                k = result["mean_awake_k"]
                self.assertTrue(model.k_min <= k <= model.k_max)
                sender = model.M * model.r**2
                macs = result["recurrent_core_macs_per_step"]
                self.assertAlmostEqual(macs["step_sparse_cpu"],
                                       k * (macs["step"] - sender) / model.M + sender)

    def test_v2_sparse_cpu_only_updates_awake_non_lesioned_modules(self):
        model = FreeTopoCAN(**self.kwargs).eval()
        with torch.no_grad():
            model.route_threshold.fill_(10.0)
        base = torch.randn_like(model.initial_state(1).fast_w)
        state = model.initial_state(1, fast_w_base=base)
        intact = model.step_sparse_cpu(self.obs, state)
        self.assertEqual(intact.awake.sum().item(), model.k_min)
        lesion = intact.awake[0].clone()
        lesion[intact.awake[0].nonzero()[0]] = False
        with patch.object(model, "_fast_weight_step", wraps=model._fast_weight_step) as fwp:
            sparse = model.step_sparse_cpu(self.obs, state, lesion_mask=lesion)
        self.assertEqual(fwp.call_args.args[0].shape[0], 1)
        torch.testing.assert_close(fwp.call_args.kwargs["idx"], sparse.awake[0].nonzero().flatten())
        self.assertTrue(torch.equal(sparse.state.fast_w[:, ~intact.awake[0]], base[:, ~intact.awake[0]]))
        with patch.object(model, "_fast_weight_step", wraps=model._fast_weight_step) as fwp:
            silent = model.step_sparse_cpu(self.obs, state, lesion_mask=intact.awake[0])
        fwp.assert_not_called()
        self.assertFalse(silent.awake.any())

    def test_v2_96_step_backward(self):
        model = FreeTopoCAN(**self.kwargs)
        self.assertEqual(self.env.T_train, 96)
        loss, stats = rollout(self.env, model, 2, torch.Generator().manual_seed(21),
                              noise_rng=torch.Generator().manual_seed(22))
        self.assertTrue(loss.isfinite())
        self.assertTrue(model.k_min <= stats["mean_awake_k"] <= model.k_max)
        loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(param.grad.isfinite().all(), name)
        self.assertGreater(model.route_threshold.grad.abs().item(), 0)
        for block in model.global_mod.weight.grad.split((1, model.M, model.M, model.M)):
            self.assertGreater(block.abs().sum().item(), 0)

    def test_v2_checkpoint_roundtrip(self):
        for name, cls in (("freetopo", FreeTopoCAN), ("fixed_sparse", FixedRandomSparseCAN)):
            with self.subTest(model=name):
                model = cls(**self.kwargs).eval()
                with torch.no_grad():
                    model.global_mod.bias.normal_(std=0.2)
                    model.route_threshold.fill_(0.4)
                checkpoint = io.BytesIO()
                torch.save({"model_state_dict": model.state_dict(),
                            "meta": {"model_kwargs": self.kwargs}}, checkpoint)
                checkpoint.seek(0)
                restored = load_model(name, checkpoint)
                torch.testing.assert_close(restored.step(self.obs, restored.initial_state(1)),
                                           model.step(self.obs, model.initial_state(1)))

    def test_consolidate_fast_weights_detaches_and_initial_state_copies(self):
        model = FreeTopoCAN(M=3, d=8, K=2, fwp_dim=2, use_block_fwp=True)
        episodes = torch.stack((torch.full((3, 2, 2), -12.), torch.full((3, 2, 2), 16.)))
        episodes.requires_grad_()
        first = model.consolidate_fast_weights(None, episodes)
        self.assertFalse(first.requires_grad)
        torch.testing.assert_close(first, torch.full((1, 3, 2, 2), 0.5))
        blended = model.consolidate_fast_weights(first, episodes * 10, decay=0.5)
        torch.testing.assert_close(blended, torch.full_like(first, 4.0))
        state = model.initial_state(3, fast_w_base=first.double())
        self.assertEqual(state.fast_w.dtype, model.P.dtype)
        torch.testing.assert_close(state.fast_w, first.expand_as(state.fast_w))
        state.fast_w[0].zero_()
        torch.testing.assert_close(state.fast_w[1:], first.expand_as(state.fast_w[1:]))
        self.assertIsNone(FreeTopoCAN().initial_state(1, fast_w_base=first).fast_w)

    def test_online_fwp_probe_carries_state_without_parameter_updates(self):
        model = FreeTopoCAN(M=4, d=8, K=2, fwp_dim=3, use_block_fwp=True)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        with patch.object(model, "consolidate_fast_weights", wraps=model.consolidate_fast_weights) as carry:
            result = online_fwp_probe(model, episodes=2, seed=17)
        torch.testing.assert_close(dict(model.named_parameters()), before)
        self.assertTrue(model.training)
        self.assertEqual(carry.call_count, 5)
        self.assertIsNone(carry.call_args_list[0].args[0])
        for previous, current in zip(carry.call_args_list, carry.call_args_list[1:]):
            expected = model.consolidate_fast_weights(*previous.args)
            self.assertGreater(expected.abs().sum().item(), 0)
            torch.testing.assert_close(current.args[0], expected)
        self.assertEqual(result["round_1_charge"], result["history"][0]["charge"])
        self.assertEqual(result["round_5_goal"], result["history"][4]["goal"])
        self.assertEqual(result["goal_gain"], result["round_5_goal"] - result["round_1_goal"])
        with self.assertRaises(ValueError):
            online_fwp_probe(FreeTopoCAN())

    def test_eval_task_resets_battery_for_each_rule(self):
        model = FreeTopoCAN(M=8, d=8, K=2, r=3, mod_dim=4, k_max=4, **self.kwargs).eval()
        env = MicroAGTC()
        for swapped, low_battery in ((True, False), (False, True)):
            with self.subTest(swapped=swapped), patch.object(env, "reset", wraps=env.reset) as reset:
                eval_task(env, model, episodes=2, seed=11, swapped=swapped)
                reset.assert_called_once()
                self.assertIs(reset.call_args.kwargs["low_battery"], low_battery)

    def test_protected_adapt_uses_paired_probes_without_mutating_checkpoint(self):
        model = FreeTopoCAN(M=8, d=8, K=2, r=3, mod_dim=4, k_max=4, **self.kwargs)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        low = (torch.tensor([0.88, 0.25, 0.65, 0.125, 0.0, 0.0, 0.0, 0.0]), None, 0, 0)
        floor = 0.2
        with patch("brain_audit._audit_episode", return_value=low) as profiles, patch(
                "brain_audit.eval_task", wraps=eval_task) as probes:
            result = protected_adapt(model, "freetopo", steps=2, seed=11, episodes=2, floor=floor)
        torch.testing.assert_close(dict(model.named_parameters()), before)
        self.assertTrue(model.training)
        profiles.assert_called_once()
        self.assertEqual(profiles.call_args.args[2:], (16, 211))
        self.assertEqual(profiles.call_args.kwargs, {"low_battery": True, "record_steps": 48})
        self.assertEqual([call.args[3] for call in probes.call_args_list], [311, 411, 311, 411])
        self.assertAlmostEqual(result["mean_specialist_protection"], 1 - floor)
        adapted = dict(probes.call_args.args[1].named_parameters())
        core_columns = (low[0] >= 0.25).repeat_interleave(model.d)
        self.assertFalse(torch.equal(adapted["action_head.weight"][:, core_columns],
                                     before["action_head.weight"][:, core_columns]))
        for name, param in adapted.items():
            if name.startswith(("encoder.", "ema_", "err_", "router.", "world_head.", "global_mod.")) or (
                    name in ("action_head.bias", "log_std", "route_threshold")):
                with self.subTest(parameter=name):
                    self.assertFalse(param.requires_grad)
                    self.assertTrue(torch.equal(param, before[name]))
        self.assertEqual(result["old_skill_retention"],
                         (result["avoidance_retention"] + result["low_battery_charge_retention"]) / 2)

        # Prescribed optimizer deltas isolate the per-module update gate.
        importance = torch.tensor([1, 1, 1, 0.5, 0, 0, 0, 0])
        weights = {"A_logits": torch.maximum(importance[:, None], importance[None, :]),
                   "E_logits": importance[None, :], "b_cell": importance[:, None],
                   "action_head.weight": importance.repeat_interleave(model.d)[None, :]}
        def unit_step(optimizer):
            for group in optimizer.param_groups:
                for param in group["params"]:
                    param.add_(0.01)

        with patch("brain_audit._audit_episode", return_value=low), patch(
                "brain_audit.eval_task", return_value=(0, 0, 0)) as paired, patch.object(
                torch.optim.AdamW, "step", unit_step):
            protected_adapt(model, "freetopo", steps=2, seed=11, episodes=2, floor=floor)
        updated = paired.call_args.args[1]
        for key, weight in weights.items():
            gate = 1 - (1 - floor) * weight
            torch.testing.assert_close(updated.get_parameter(key), before[key] + 0.02 * gate)
        online = {"history": [{"round": 1, "goal": 0.5, "charge": 0.25}]}
        report = report_html({"figures": [], "benchmarks": {}, "synthetic_scaling": {},
                              "native_cpp": {"available": False}, "benchmark_host": {"architecture": "CPU"},
                              "run_dir": ".", "device": "cpu", "checkpoint_count": 1,
                              "protected_adaptation": {"freetopo": result}, "online_fwp": {"freetopo": online}})
        self.assertIn("休眠保护可塑性", report)
        self.assertIn("跨回合快权重延续", report)
        self.assertIn("25.0%", report)

    def test_low_battery_replay_records_and_distills_paired_actions(self):
        from brain_audit import _audit_episode, _low_battery_replay_loss, model_env

        model = FreeTopoCAN(M=8, d=8, K=2, r=3, mod_dim=4, k_max=4, **self.kwargs).eval()
        env = model_env(model)
        plain = _audit_episode(model, env, 16, 211, low_battery=True)
        recorded = _audit_episode(model, env, 16, 211, low_battery=True, record_steps=48)
        self.assertEqual(len(plain), 4)
        torch.testing.assert_close(plain, recorded[:4])
        obs, targets = recorded[4:]
        self.assertEqual(obs.shape, (48, 16, 50))
        self.assertEqual(targets.shape, (48, 16, 3))
        self.assertFalse(obs.requires_grad or targets.requires_grad)
        for i in range(5):
            offset = torch.arange(16).view(1, 16, 1) / 16
            loss = _low_battery_replay_loss(model, obs, targets + offset, i)
            start = i * 4 % 16
            torch.testing.assert_close(loss, offset[:, start:start + 4].square().mean())
        loss.backward()
        self.assertGreater(model.action_head.weight.grad.abs().sum().item(), 0)

        before = {name: value.clone() for name, value in model.state_dict().items()}
        copies = []
        for weight in (0.0, 4.0):
            with patch("brain_audit.eval_task", return_value=(0, 0, 0)) as probes:
                protected_adapt(model, "freetopo", steps=2, seed=11, episodes=2, distill_w=weight)
                copies.append(probes.call_args.args[1].action_head.weight.detach())
        self.assertFalse(torch.equal(*copies))
        torch.testing.assert_close(model.state_dict(), before)


class NativeInputTests(unittest.TestCase):
    def check_layout(self, model, header, weights):
        inputs = torch.arange(BENCH_STEPS * 50, dtype=torch.float32).reshape(BENCH_STEPS, 50) / 256
        with TemporaryDirectory(dir=Path(__file__).parent) as temp:
            path = Path(temp) / "input.bin"
            export_native_input(path, model, inputs)
            data = path.read_bytes()
        layout = struct.Struct("<8s15If")
        magic, *dims, scale = layout.unpack_from(data)
        self.assertEqual((magic, *dims), (b"AGTCBN03", *header))
        self.assertEqual(struct.pack("<f", scale), struct.pack("<f", getattr(model, "message_scale", 0.0)))
        self.assertEqual(len(data), layout.size + 4 * sum(t.numel() for t in (*weights, inputs)))
        offset = layout.size
        for tensor in (*weights, inputs):
            unpacker = struct.Struct(f"<{tensor.numel()}f")
            self.assertEqual(unpacker.unpack_from(data, offset),
                             tuple(tensor.detach().flatten().tolist()))
            offset += unpacker.size

    @staticmethod
    def policy_weights(model):
        layers = [model.encoder.encoders[name][0]
                  for name in ("gimbal_cam", "lidar", "proprio", "context")]
        return [tensor for layer in (*layers, model.action_head, model.world_head)
                for tensor in (layer.weight, layer.bias)]

    def freetopo_weights(self, model):
        return [*self.policy_weights(model),
                model.router[0].weight, model.router[0].bias,
                model.router[2].weight, model.router[2].bias,
                model.E_logits.sigmoid(),
                (model.A_logits.tanh() if model.use_signed_graph else model.A_logits.sigmoid())
                * model.off_diagonal,
                model.R_logits.sigmoid(), model.tau_logits.sigmoid().clamp(0.01, 0.95),
                model.P, model.W_q, model.W_k, model.U, model.W_cell, model.b_cell, model.V]

    def test_freetopo_base_binary_layout(self):
        model = FreeTopoRNN(M=3, d=5, K=2, r=2, mod_dim=3)
        self.check_layout(model, (0, 3, 3, 5, 2, 2, 0, 0, 0, 0, 16, 0, 2, 8, 0),
                          self.freetopo_weights(model))

    def test_freetopo_full_binary_layout(self):
        model = FreeTopoRNN(M=3, d=5, K=2, r=2, mod_dim=3, fwp_dim=7, use_input_ema=True,
                           use_block_fwp=True, use_pred_err=True, use_signed_graph=True)
        with torch.no_grad():
            model.A_logits.copy_(torch.tensor([[3, -2, 1], [1, 2, -3], [-1, 3, 2]]))
            model.err_router.weight.fill_(0.125)
            model.err_router.bias.fill_(0.25)
            model.err_proj.bias.fill_(0.375)
        weights = [*self.freetopo_weights(model), model.ema_logits, model.ema_mix,
                   model.W_fwp_in, model.b_fwp_in, model.W_fwp_out, model.err_router.weight,
                   model.err_router.bias, model.err_proj.weight, model.err_proj.bias]
        self.check_layout(model, (0, 3, 3, 5, 2, 2, 1, 1, 1, 1, 7, 0, 2, 8, 0), weights)

    def test_freetopo_v2_binary_layout(self):
        model = FreeTopoCAN(M=4, d=5, K=2, r=2, mod_dim=3, fwp_dim=7, **FULL_KWARGS,
                            use_adaptive_k=True, k_max=4, k_target=3.5, use_global_mod=True)
        with torch.no_grad():
            model.route_threshold.fill_(0.125)
            model.global_mod.weight.normal_()
            model.global_mod.bias.normal_()
        self.assertEqual(model.message_scale, 1 / math.sqrt(3.5))
        weights = [*self.freetopo_weights(model), model.ema_logits, model.ema_mix,
                   model.W_fwp_in, model.b_fwp_in, model.W_fwp_out, model.err_router.weight,
                   model.err_router.bias, model.err_proj.weight, model.err_proj.bias,
                   model.route_threshold, model.global_mod.weight, model.global_mod.bias]
        self.check_layout(model, (0, 3, 4, 5, 2, 2, 1, 1, 1, 1, 7, 1, 2, 4, 1), weights)

    def test_dense_gru_binary_layout(self):
        model = DenseGRU(M=1, hidden_size=5, mod_dim=3)
        weights = [*self.policy_weights(model), model.gru.weight_ih, model.gru.bias_ih,
                   model.gru.weight_hh, model.gru.bias_hh]
        self.check_layout(model, (1, 3, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), weights)


class AblationComparisonTests(unittest.TestCase):
    @staticmethod
    def write_json(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def test_seed_aggregation_audits_and_cli_outputs(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as temp:
            base, ablations = Path(temp) / "pilot", Path(temp) / "ablations"
            full, ema = ablations / "full", ablations / "ema"
            for seed in range(2):
                evaluation = {key: (index + seed) / 16
                              for index, key in enumerate(TRAINING_METRICS[:-2])}
                meta = {"model": "freetopo", "seed": seed, "evaluation": evaluation,
                        "parameter_count": 100 + 20 * seed, "training_seconds": 2 + 4 * seed}
                for directory in (base, full, ema):
                    self.write_json(directory / f"freetopo_seed{seed}" / "meta.json", meta)
            self.write_json(base / "dense_gru_seed0" / "meta.json", {"parameter_count": 999})
            self.write_json(base / "summary.json", {
                "lesion_audit": {"freetopo": {"specialization_index": 0.125}},
            })
            self.write_json(full / "summary.json", {
                "lesion_audit": {"freetopo": {"specialization_index": 0.25}},
                "cfr_audit": {"freetopo": {"probes": {
                    "low_bat_charge": {"drop": 0.125}, "occluded_memory": {"drop": -0.25},
                }}},
                "adaptation": {
                    "freetopo_seed0": {"new_rule_recovery_before": 0.125,
                                       "new_rule_recovery_after": 0.25,
                                       "new_rule_recovery_gain": 0.125, "old_skill_retention": 0.5},
                    "freetopo_seed1": {"new_rule_recovery_before": 0.25,
                                       "new_rule_recovery_after": 0.5,
                                       "new_rule_recovery_gain": 0.25, "old_skill_retention": 0.75},
                    "dense_gru_seed0": {"old_skill_retention": 0.0},
                },
                "native_cpp": {"groups": {
                    "d48": {"freetopo": {"median_ms_per_step": 0.0625}},
                    "d192": {"freetopo": {"median_ms_per_step": 1.0}},
                }},
            })
            stdout = io.StringIO()
            args = ["--base-dir", str(base), "--ablation-dir", str(ablations)]
            with redirect_stdout(stdout):
                self.assertEqual(compare_ablations_main(args), 0)
            markdown = (ablations / "comparison.md").read_text(encoding="utf-8")
            self.assertEqual(stdout.getvalue(), markdown)
            self.assertIn("| Metric | FreeTopo-RNN-Base | ema | full |", markdown)
            self.assertIn("| reached_goal | 0.0312 ± 0.0312 |", markdown)
            self.assertIn("| native_cpp_p50_ms_per_step | — | — | 0.0625 ± 0.0000 |", markdown)
            results = json.loads((ablations / "comparison.json").read_text(encoding="utf-8"))["variants"]
            baseline, ema_result, full_result = results
            self.assertEqual([result["seed_count"] for result in results], [2, 2, 2])
            self.assertEqual(baseline["metrics"]["specialization_index"]["mean"], 0.125)
            self.assertNotIn("specialization_index", ema_result["metrics"])
            metrics = full_result["metrics"]
            for index, name in enumerate(TRAINING_METRICS[:-2]):
                self.assertEqual(metrics[name], {"mean": (index + 0.5) / 16, "std": 1 / 32, "n": 2})
            self.assertEqual(metrics["parameter_count"], {"mean": 110.0, "std": 10.0, "n": 2})
            self.assertEqual(metrics["training_seconds"], {"mean": 4.0, "std": 2.0, "n": 2})
            for name, expected_mean, expected_std, count in (
                ("specialization_index", 0.25, 0.0, 1),
                ("cfr_low_bat_charge_drop", 0.125, 0.0, 1),
                ("cfr_occluded_memory_drop", -0.25, 0.0, 1),
                ("new_rule_recovery_before", 0.1875, 0.0625, 2),
                ("new_rule_recovery_after", 0.375, 0.125, 2),
                ("new_rule_recovery_gain", 0.1875, 0.0625, 2),
                ("old_skill_retention", 0.625, 0.125, 2),
                ("native_cpp_p50_ms_per_step", 0.0625, 0.0, 1),
            ):
                self.assertEqual(metrics[name], {"mean": expected_mean, "std": expected_std, "n": count})

            custom = Path(temp) / "reports" / "custom.md"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(compare_ablations_main([*args, "--output", str(custom)]), 0)
            self.assertEqual(custom.read_text(encoding="utf-8"), markdown)
            self.assertEqual(custom.with_suffix(".json").read_bytes(),
                             (ablations / "comparison.json").read_bytes())


class ReportRenderingTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.pilot, self.ablations = root / "pilot", root / "ablations"
        self.fair, self.output = root / "fair", root / "report"

    def write_seed(self, directory, model, seed, goal):
        AblationComparisonTests.write_json(directory / f"{model}_seed{seed}" / "meta.json", {
            "model": model, "seed": seed, "parameter_count": 326694,
            "evaluation": {
                "normal_reached_goal": goal, "low_bat_charge_rate": 0.625,
                "survived_battery": 0.875, "avoided_collision": 1.0,
            },
        })

    def run_report(self):
        self.assertEqual(render_ablation_report_main([
            "--pilot-dir", str(self.pilot), "--ablation-dir", str(self.ablations),
            "--fair-baselines-dir", str(self.fair), "--output-dir", str(self.output),
        ]), 0)
        for filename in ("ablation_tasks.png", "ablation_mechanism.png"):
            png = (self.output / filename).read_bytes()
            self.assertGreater(len(png), 8)
            self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        return (self.output / "ablation-report-cn.html").read_text(encoding="utf-8")

    def test_renders_all_models_and_audits(self):
        directories = [self.pilot, *(self.ablations / tag for tag in ("ema", "fwp", "pred_err", "full"))]
        for directory in directories:
            for seed, goal in enumerate((0.5, 0.75)):
                self.write_seed(directory, "freetopo", seed, goal)
            AblationComparisonTests.write_json(directory / "summary.json", {
                "lesion_audit": {"freetopo": {
                    "specialization_index": 0.25, "row_gini": 0.625,
                    "selectivity_by_capability": {"low_bat_charge": 0.375},
                }},
                "cfr_audit": {"freetopo": {"probes": {
                    "low_bat_charge": {"drop": 0.1875},
                    "occluded_memory": {"drop": -0.125},
                }}},
                "adaptation": {
                    "freetopo_seed0": {"new_rule_recovery_gain": 0.125, "old_skill_retention": 0.5},
                    "freetopo_seed1": {"new_rule_recovery_gain": 0.375, "old_skill_retention": 0.75},
                    "dense_gru_seed0": {"new_rule_recovery_gain": 1.0},
                },
                "native_cpp": {"groups": {
                    "d48": {
                        "freetopo": {"median_ms_per_step": 0.04, "max_abs_diff": 1.2e-6},
                        "dense_gru": {"median_ms_per_step": 0.154, "max_abs_diff": 2e-7},
                    },
                    "d192": {"freetopo": {"median_ms_per_step": 1.0}},
                }},
                "benchmark_checkpoints": {"d48_dense_gru": "synthetic_parameter_match"},
            })
        for seed in range(2):
            self.write_seed(self.pilot, "fixed_sparse", seed, 0.25)
        for tag, model in (("tf_lr5e4", "causal_transformer"), ("mamba_lr6e4", "mamba_ssm"),
                           ("gru_lr6e4", "dense_gru")):
            self.write_seed(self.fair / tag, model, 0, 0.375)

        report = self.run_report()
        for value in (
            "FreeTopo-RNN-Base", "+Input-EMA", "+Block-FWP", "+PredErr", "FreeTopo-RNN-Full",
            "FixedSparse", "CausalTransformer (lr=5e-4)", "MambaSSM (lr=6e-4)", "DenseGRU (lr=6e-4)",
            "正常电量到达目标率", "低电量主动充电率", "电量存活率", "无碰撞避障率",
            "62.5 ± 12.5%", "326,694", "37.5%</td>", "0.250", "0.625", "0.375",
            "-12.5", "25.0 ± 12.5", "0.04000", "0.15400", "3.85×", "1.20e-06", "2.00e-07",
            "合成权重", 'src="ablation_tasks.png"', 'src="ablation_mechanism.png"',
            "Micro-AGTC 离线仿真与本机 ARM64 单线程 C++ 实测结果",
            "不代表 RK3588 实车板端验收通过，板端实测仍待后续验证",
        ):
            with self.subTest(value=value):
                self.assertIn(value, report)

    def test_missing_optional_runs_and_audits(self):
        self.write_seed(self.pilot, "freetopo", 0, 0.5)
        self.write_seed(self.ablations / "ema", "freetopo", 0, 0.0)
        variants, baselines = load_results(self.pilot, self.ablations, self.fair)
        self.assertEqual([model.seed_count for model in variants], [1, 1, 0, 0, 0])
        self.assertEqual([model.seed_count for model in baselines], [0, 0, 0, 0])
        self.assertEqual(variants[1].mean("normal_reached_goal"), 0.0)
        self.assertIsNone(variants[-1].mean("normal_reached_goal"))
        self.assertIsNone(variants[0].speedup())
        self.assertIn("「—」表示缺少数据", self.run_report())


class V2ReportTests(unittest.TestCase):
    def setUp(self):
        import render_v2_report
        self.report = render_v2_report
        temp = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "runs/ablation_v2_diag"

    def write(self, relative, data):
        path = self.root / "runs" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    def render(self):
        self.assertEqual(self.report.main(["--root-dir", str(self.root),
                                           "--output-dir", str(self.output)]), 0)
        for filename in ("v2_tasks.png", "v2_protection_and_speed.png"):
            png = (self.output / filename).read_bytes()
            self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(png[12:16], b"IHDR")
            self.assertGreater(min(struct.unpack(">II", png[16:24])), 1000)
        return (self.output / "v2-report-cn.html").read_text(encoding="utf-8")

    def test_comparison_and_platforms(self):
        for model, folder in self.report.VARIANTS:
            baseline = model.startswith("Causal")
            for seed in range(1 if baseline else 2):
                directory = "causal_transformer_seed0" if baseline else f"freetopo_seed{seed}"
                metrics = dict.fromkeys(self.report.TASKS, .5 + .25 * seed)
                self.write(f"{folder}/{directory}/meta.json", {"evaluation": metrics, "seed": seed})
        sparse = {"median_ms_per_step": .125, "mean_awake_k": 5.75,
                  "max_abs_diff": 3e-7, "passed": True}
        dense = {"median_ms_per_step": .375, "max_abs_diff": 0, "passed": True}
        summary = {"benchmark_host": {"architecture": "aarch64"},
                   "native_cpp": {"groups": {"d48": {"freetopo": sparse, "dense_gru": dense}}}}
        for i, mode in enumerate(self.report.MODES):
            summary[mode] = {f"freetopo_seed{s}": dict.fromkeys(self.report.ADAPT, .25*(i+s))
                             for s in (0, 1)}
        self.write("ablation_v1/full/summary.json", summary)
        summary["benchmark_host"]["architecture"] = "AMD64"
        self.write("ablation_v2_5070ti/full_v2_ste/summary.json", summary)
        self.write("ablation_v2_5070ti/x86_native_v2.json", {"groups": {"d48": {
            "freetopo_v2_ste": sparse, "dense_gru_match_film": dict(dense, median_ms_per_step=.5)}}})
        html = self.render()
        for text in ("62.5 ± 12.5%", "12.50 ± 12.50", "37.50 ± 12.50", "3.00×", "4.00×",
                     "3.000e-07", "5.75", "CFR-Audit", "EMA+PredErr", "Global-Mod FiLM",
                     "protected_adapt", "Adaptive-K", "Block-FWP", "Micro-AGTC 离线仿真",
                     "AGENTS.md", "RK3588 实板", "仍待验证", 'src="v2_tasks.png"',
                     'src="v2_protection_and_speed.png"'):
            self.assertIn(text, html)
        self.assertEqual(html.count("<table>"), 4)
        self.assertEqual(html.count("3.00×"), 1)
        for name, _ in self.report.VARIANTS:
            self.assertIn(name, html)

    def test_missing_optional_summaries(self):
        self.write("pilot_v1/freetopo_seed0/meta.json", {"evaluation": {"avoided_collision": 0}})
        html = self.render()
        self.assertIn("<td>0.0%</td>", html)
        self.assertIn("<td>—</td>", html)
        self.assertNotIn("0.00×", html)


class ProtocolOneTests(unittest.TestCase):
    def test_split_tables(self):
        all_perms = set(itertools.permutations(range(3)))
        train, unseen = set(TRAIN_PERMUTATIONS), set(UNSEEN_PERMUTATIONS)
        ccw = {(0, 1, 2), (1, 2, 0), (2, 0, 1)}
        self.assertEqual(set(ALL_PERMUTATIONS), all_perms)
        self.assertEqual(len(ALL_PERMUTATIONS), 6)
        self.assertEqual(train | unseen, all_perms)
        self.assertTrue(train.isdisjoint(unseen))
        self.assertEqual(unseen, {(2, 0, 1), (1, 0, 2)})
        for group in (train, unseen):
            self.assertEqual(len(group & ccw), len(group - ccw))
        for parity, indices in enumerate((TRAIN_OBSTACLE_INDICES, UNSEEN_OBSTACLE_INDICES)):
            self.assertEqual(len(indices), 18)
            self.assertEqual(set(indices), {i for i in range(36) if (i // 6 + i % 6) % 2 == parity})

    def test_sampled_splits_and_clearance(self):
        n = 2048
        env = MicroAGTC()
        for split, table, cells in (("train", TRAIN_PERMUTATIONS, TRAIN_OBSTACLE_INDICES),
                                    ("unseen", UNSEEN_PERMUTATIONS, UNSEEN_OBSTACLE_INDICES),
                                    ("all", ALL_PERMUTATIONS, tuple(range(36)))):
            with self.subTest(split=split):
                seed = 127
                scene, world = env.reset(n, generator=torch.Generator().manual_seed(seed), layout_split=split)
                # Replay the rotation and jitter draws so cyclic shifts can be distinguished
                # even where their jittered, rotation-normalized geometries overlap.
                rng = torch.Generator().manual_seed(seed)
                torch.rand(n, 2, generator=rng)
                ids = torch.randint(len(table), (n,), generator=rng)
                self.assertEqual(len(ids.unique()), len(table))
                slots = torch.tensor(ASYMMETRIC_ANGLES)[torch.tensor(table)[ids]]
                rotation = 2 * math.pi * torch.rand(n, 1, generator=rng)
                angles = rotation + slots + 0.36 * torch.rand(n, 3, generator=rng) - 0.18
                relative = scene.objects - world.position[:, None]
                bearings = torch.atan2(relative[..., 1], relative[..., 0])
                self.assertLess(wrap_pi(bearings - angles).abs().max().item(), 2e-6)
                ccw = ((bearings[:, 1] - bearings[:, 0]) % (2 * math.pi)
                       < (bearings[:, 2] - bearings[:, 0]) % (2 * math.pi))
                self.assertTrue(ccw.any() and (~ccw).any())

                torch.rand(n, 3, 1, generator=rng)
                grid = env.obstacle_grid[list(cells)]
                candidates = grid + 0.24 * torch.rand(n, len(cells), 2, generator=rng) - 0.12
                protected = torch.cat((world.position[:, None], scene.objects), dim=1)
                clearance = (candidates[:, :, None] - protected[:, None]).norm(dim=-1).amin(-1)
                self.assertTrue(((clearance >= 1.1).sum(-1) >= 6).all())
                matches = (scene.obstacles[:, :, None] == candidates[:, None]).all(-1)
                self.assertTrue((matches.sum(-1) == 1).all())
                self.assertTrue((matches.sum(1) <= 1).all())
                self.assertTrue(((scene.obstacles[:, :, None] - protected[:, None]).norm(dim=-1) >= 1.1).all())

    def test_legacy_override_and_validation(self):
        env = MicroAGTC(layout_split="train")
        for other, override in ((MicroAGTC(), "legacy"), (MicroAGTC(layout_split="train"), None)):
            g1, g2 = (torch.Generator().manual_seed(19) for _ in range(2))
            actual = env.reset(12, generator=g1, layout_split=override, curriculum=0.3)
            expected = other.reset(12, generator=g2, curriculum=0.3)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertTrue(torch.equal(g1.get_state(), g2.get_state()))
        with self.assertRaises(ValueError):
            MicroAGTC(layout_split="invalid")
        with self.assertRaises(ValueError):
            env.reset(1, layout_split="invalid")

    def test_swap_preserves_goal(self):
        scene, _ = MicroAGTC().reset(32, generator=torch.Generator().manual_seed(310))
        original = scene.objects.clone()
        rows = torch.arange(32)
        self.assertEqual(len(scene.rule.unique()), 2)
        objects = swap_decoy_charger_objects(scene)
        self.assertTrue(torch.equal(objects[rows, scene.rule], original[rows, scene.rule]))
        self.assertTrue(torch.equal(objects[rows, 1-scene.rule], original[:, 2]))
        self.assertTrue(torch.equal(objects[:, 2], original[rows, 1-scene.rule]))
        self.assertTrue(torch.equal(original, scene.objects))

    def test_paired_audit_models_and_mode(self):
        env = MicroAGTC()
        for cls, training in ((FreeTopoCAN, True), (CausalTransformer, False), (MambaSSM, True)):
            with self.subTest(cls=cls):
                model = cls().train(training)
                seed, n = 42, 8
                _, initial = env.reset(n, generator=torch.Generator().manual_seed(seed),
                                       evaluation=True, layout_split="train")
                audit = swap_invariance_audit(env, model, n, seed)
                self.assertEqual(model.training, training)
                self.assertEqual(audit["n_high_battery"], int((initial.battery >= 0.45).sum()))
                model.eval()
                with torch.no_grad():
                    _, stats = rollout(env, model, n, torch.Generator().manual_seed(seed),
                                       evaluation=True, layout_split="train")
                self.assertAlmostEqual(audit["standard_late_rate"], float(stats["normal_reached_goal"]))
                for variant in ("standard", "swap_cues_only", "swap_decoy_charger"):
                    self.assertLessEqual(0, audit[f"{variant}_safe_late_rate"])
                    self.assertLessEqual(audit[f"{variant}_safe_late_rate"], audit[f"{variant}_late_rate"])
                    self.assertLessEqual(audit[f"{variant}_late_rate"], 1)
                for swap in ("cues_only", "decoy_charger"):
                    self.assertEqual(audit[f"drop_{swap}"], audit["standard_late_rate"] - audit[f"swap_{swap}_late_rate"])

    def test_training_cli_train_split(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as temp:
            args = ["train_compare.py", "--output", temp, "--models", "freetopo", "--layout-split", "train",
                    "--steps", "2", "--batch-size", "16", "--eval-episodes", "16", "--device", "cpu",
                    "--threads", "1"]
            with patch("sys.argv", args), redirect_stdout(io.StringIO()) as output:
                train_main()
            meta = json.loads((Path(temp) / "freetopo_seed0" / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["layout_split"], "train")
            for key in ("evaluation", "evaluation_unseen"):
                self.assertIn("normal_reached_goal", meta[key])
                self.assertEqual(meta[key]["normal_episodes"] + meta[key]["low_battery_episodes"], 16)
            for label, split, seed in (("seen", "train", 3_000_000), ("unseen", "unseen", 4_000_000)):
                report = meta[f"swap_invariance_{label}"]
                self.assertEqual((report["layout_split"], report["seed"], report["episodes"]), (split, seed, 16))
            self.assertIn("eval_unseen", output.getvalue())
            self.assertIn("swap_invariance", output.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
