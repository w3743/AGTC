"""Regression tests for optional P0 modules and the CUDA training path."""

import copy
import unittest

from p0_micro_agtc_study import RolloutGraph

import torch

from baselines import CausalTransformer, MambaSSM
from freetopo_can import FreeTopoCAN
from micro_agtc import MicroAGTC, flatten_observation, swap_decoy_charger_objects
from train_compare import LOSS_WEIGHTS, rollout


class P0Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_default_checkpoint_is_strictly_compatible(self):
        default = FreeTopoCAN()
        explicit = FreeTopoCAN(use_task_query_readout=False)
        explicit.load_state_dict(default.state_dict(), strict=True)
        self.assertFalse(any(key.startswith("task_query.") for key in default.state_dict()))

    def test_readout_and_route_are_trainable_and_observation_conditioned(self):
        env = MicroAGTC()
        scene, world = env.reset(4, generator=torch.Generator().manual_seed(4))
        obs = env.observe(scene, world)
        model = FreeTopoCAN(M=4, d=8, K=2, use_task_query_readout=True, task_query_mode="route")
        total = 0.0
        state = model.initial_state(4)
        for _ in range(3):
            out = model.step(obs, state)
            state = out.state
            total = total + out.action.square().mean() + out.wake_probs[:, 0].mean()
        total.backward()
        for layer in (model.task_query.read_gain, model.task_query.route_bias):
            self.assertTrue(layer.weight.grad.isfinite().all())
            self.assertGreater(float(layer.weight.grad.abs().sum()), 0)
        with torch.no_grad():
            model.task_query.read_gain.weight[0, 0] = 1.0
            model.task_query.route_bias.weight[0, 1] = 1.0
            model.eval()
            context = obs["context"].clone()
            context[:, 0] = 1.0
            other = {**obs, "context": context[:, [0, 2, 1, 3]]}
            _, g1, r1 = model.task_query({**obs, "context": context})
            _, g2, r2 = model.task_query(other)
            self.assertFalse(torch.equal(g1, g2))
            self.assertFalse(torch.equal(r1, r2))

    def test_binding_ignores_visual_swap_at_full_battery(self):
        env = MicroAGTC(layout_split="train", navigation_only=True)
        scene, world = env.reset(8, generator=torch.Generator().manual_seed(1))
        swapped = scene._replace(objects=swap_decoy_charger_objects(scene))
        policy = FreeTopoCAN(use_task_query_readout=True, use_pred_err=True).eval()
        with torch.no_grad():
            original = env.observe(scene, world)
            changed = env.observe(swapped, world)
            self.assertFalse(torch.equal(original["gimbal_cam"], changed["gimbal_cam"]))
            state = policy.initial_state(8)
            a = policy.step(original, state)
            b = policy.step(flatten_observation(changed), state)
            torch.testing.assert_close(a.action, b.action, atol=0, rtol=0)
            torch.testing.assert_close(a.state.h, b.state.h, atol=0, rtol=0)
            torch.testing.assert_close(a.state.prev_pred, b.state.prev_pred, atol=0, rtol=0)
            low = world._replace(battery=world.battery * 0.20)
            first, _, _ = policy.task_query(env.observe(scene, low))
            second, _, _ = policy.task_query(env.observe(swapped, low))
            self.assertFalse(torch.equal(first["gimbal_cam"], second["gimbal_cam"]))

    def test_query_checkpoint_and_sparse_path_with_lesions(self):
        kwargs = dict(use_task_query_readout=True, use_signed_graph=True, use_global_mod=True,
                      use_block_fwp=True, use_input_ema=True, use_pred_err=True)
        trained = FreeTopoCAN(**kwargs).eval()
        with torch.no_grad():
            trained.task_query.read_gain.weight.normal_()
            trained.task_query.route_bias.weight.normal_()
        model = FreeTopoCAN(**kwargs).eval()
        model.load_state_dict(trained.state_dict(), strict=True)
        env = MicroAGTC()
        scene, world = env.reset(1, generator=torch.Generator().manual_seed(11))
        obs = env.observe(scene, world)
        for lesion in (torch.arange(model.M) < 5, torch.ones(model.M, dtype=torch.bool)):
            with torch.no_grad():
                state = model.initial_state(1)
                for _ in range(2):
                    dense = model.step(obs, state, lesion)
                    sparse = model.step_sparse_cpu(obs, state, lesion)
                    torch.testing.assert_close(dense.action, sparse.action)
                    torch.testing.assert_close(dense.state.h, sparse.state.h)
                    self.assertTrue(torch.equal(dense.awake, sparse.awake))
                    state = dense.state

    def test_navigation_only_preserves_train_and_unseen_protocol(self):
        env = MicroAGTC(navigation_only=True)
        for split in ("train", "unseen"):
            scene, world = env.reset(64, layout_split=split, curriculum=0.1,
                                     generator=torch.Generator().manual_seed(9))
            self.assertTrue(torch.equal(scene.occ_start, scene.occ_end))
            self.assertEqual(scene.rule.unique().tolist(), [0, 1])
            self.assertTrue((world.battery == 1).all())
            for _ in range(3):
                world, _, trace = env.step(scene, world, torch.ones(64, 3), 1.0)
                self.assertTrue((world.battery == 1).all())
                self.assertFalse(trace.charged.any())
                self.assertFalse(trace.occluded.any())

    def test_stable_mamba_matches_checkpoint_schema_and_has_finite_gradients(self):
        kwargs = dict(M=4, d_model=8, n_layers=2, d_state=4, dt_rank=4)
        ordinary = MambaSSM(**kwargs)
        model = MambaSSM(**kwargs, stable_discretization=True)
        model.load_state_dict(ordinary.state_dict(), strict=True)
        env = MicroAGTC()
        loss, _ = rollout(env, model, 8, torch.Generator().manual_seed(2),
                          noise_rng=torch.Generator().manual_seed(39), layout_split="train")
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))

    def test_observation_gradient_attenuation_preserves_forward_pass(self):
        model = MambaSSM(M=4, d_model=8, n_layers=2, d_state=4, dt_rank=4)
        env = MicroAGTC()
        env.T_train = 24
        grads, stats = [], []
        for scale in (1.0, 0.25):
            model.zero_grad(set_to_none=True)
            loss, stat = rollout(env, model, 8, torch.Generator().manual_seed(11),
                                 noise_rng=torch.Generator().manual_seed(23), layout_split="train",
                                 observation_gradient_scale=scale)
            loss.backward()
            grads.append(model.in_embed.weight.grad.clone())
            stats.append(stat)
        for key, value in stats[0].items():
            torch.testing.assert_close(value, stats[1][key], rtol=0, atol=0, msg=key)
        self.assertFalse(torch.allclose(*grads))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph test requires CUDA")
    def test_cuda_graph_matches_eager_rollout_and_backward_on_replay(self):
        env = MicroAGTC("cuda")
        env.T_train = 8
        factories = (
            lambda: FreeTopoCAN(M=4, d=8, K=2, r=4, fwp_dim=4, use_pred_err=True,
                                use_block_fwp=True, use_task_query_readout=True),
            lambda: MambaSSM(M=4, d_model=8, n_layers=2, d_state=4, dt_rank=4,
                             stable_discretization=True),
            lambda: CausalTransformer(M=4, d_model=8, mlp_hidden=12, n_heads=2),
        )
        for factory in factories:
            torch.manual_seed(30)
            eager = factory().cuda()
            captured = copy.deepcopy(eager)
            graph = RolloutGraph(env, captured, 8, LOSS_WEIGHTS, "train")
            eager_opt = torch.optim.AdamW(eager.parameters(), lr=1e-3)
            graph_opt = torch.optim.AdamW(captured.parameters(), lr=1e-3)
            for seed, curriculum in ((7, 0.25), (15, 1.0), (55, 1.0)):
                def seed_gen(offset):
                    return torch.Generator(device="cuda").manual_seed(seed + offset)
                torch.manual_seed(seed)
                eager_opt.zero_grad(set_to_none=True)
                loss, a = rollout(env, eager, 8, seed_gen(0), noise_rng=seed_gen(83),
                                  layout_split="train", curriculum=curriculum)
                loss.backward()
                torch.manual_seed(seed)
                b = graph(seed_gen(0), seed_gen(83), curriculum)
                for key in a:
                    torch.testing.assert_close(a[key], b[key], msg=key)
                for (name, p), q in zip(eager.named_parameters(), captured.parameters()):
                    torch.testing.assert_close(p.grad, q.grad, rtol=5e-4, atol=2e-6, msg=name)
                eager_opt.step()
                graph_opt.step()


if __name__ == "__main__":
    unittest.main()
