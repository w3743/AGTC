"""Contract tests for the v5 simulator and development schedule."""

from dataclasses import replace
import math
import unittest

import torch

from selfgen_vehicle_v5_adapt import Extension, calibrate_palette, parameter_digest
import selfgen_vehicle_v5_env as env
from selfgen_vehicle_v5_models import K, LOCAL_EDGES, LONG_EDGES, MODELS, make
from selfgen_vehicle_v5_study import evaluate, objective


class Vehicle(unittest.TestCase):
    def setUp(self):
        self.s = env.sample(32, 137)
        self.q = env.reset(self.s)

    def test_lidar_aperture_and_side_walls(self):
        q = self.q._replace(x=torch.full_like(self.q.x, 3.0), y=self.s.row,
                            heading=torch.zeros_like(self.q.heading))
        ray = env.lidar_ranges(q, self.s)
        self.assertEqual(ray.shape, (32, 16))
        self.assertTrue((ray[:, 5:7] > 3.).all())
        self.assertTrue((ray[:, (3, 8)] < 2.).all())
        q = q._replace(x=q.x + 2)
        ray = env.lidar_ranges(q, self.s)
        self.assertTrue((ray[:, (0, 11)] < .42).all())
        self.assertTrue((ray[:, (5, 6)] > 4.).all())

    def test_imu_encoder_and_traction(self):
        q = self.q._replace(heading=torch.full_like(self.q.x, math.pi / 4))
        n = env.advance(q, torch.ones((32, 2)), self.s, 0)
        x = env.observe(n, self.s, 1)
        self.assertEqual(x.shape[-1], env.OBS_DIM)
        torch.testing.assert_close(x[:, 44:46], torch.full((32, 2), math.sqrt(.5)))
        torch.testing.assert_close(x[:, 48], torch.full((32,), .44 * env.DT))
        torch.testing.assert_close(x[:, 49], torch.zeros(32))
        torch.testing.assert_close(n.x - q.x, n.y - q.y)

    def test_blackout_geometry_and_duration(self):
        q = self.q._replace(x=torch.full_like(self.q.x, env.ENTRY + .38), y=self.s.row,
                            heading=torch.zeros_like(self.q.x))
        self.assertFalse(env.camera_blackout(q, self.s, 49).any())
        q = env.advance(q, torch.ones((32, 2)), self.s, 49)
        self.assertTrue(env.camera_blackout(q, self.s, 50).all())
        self.assertTrue(env.camera_blackout(q, self.s, 49 + self.s.duration).all())
        self.assertFalse(env.camera_blackout(q, self.s, 50 + self.s.duration).any())
        torch.testing.assert_close(env.observe(q, self.s, 50)[:, :24], torch.zeros((32, 24)))

    def test_cue_and_pad_counterfactuals(self):
        c = env.sample(32, 137, intervention="swap_cues_only")
        p = env.sample(32, 137, intervention="swap_decoy_charger")
        torch.testing.assert_close(c.cues, 1 - self.s.cues)
        torch.testing.assert_close(p.cues, self.s.cues)
        torch.testing.assert_close(p.pads, self.s.pads.flip(1))
        torch.testing.assert_close(env.observe(self.q, self.s, 0)[:, 24:],
                                   env.observe(self.q, c, 0)[:, 24:])
        q = self.q._replace(shade=torch.zeros_like(self.q.shade))
        torch.testing.assert_close(env.observe(q, s=c, t=2), env.observe(q, s=self.s, t=2))

    def test_swept_body_clearance(self):
        q = self.q._replace(x=torch.full_like(self.q.x, 5), y=self.s.row)
        g = env.clearance(q.x, q.y, 0 * q.heading, self.s)
        torch.testing.assert_close(g, torch.full_like(g, .165))
        g = env.clearance(q.x, q.y + .25, 0 * q.heading, self.s)
        self.assertTrue((g < 0).all())

    def test_teacher_smoke(self):
        q = self.q
        for t in range(415):
            q = env.advance(q, env.teacher(q, self.s), self.s, t)
        self.assertTrue(env.outcomes(q, self.s)["safe_arrival"].all())


class Models(unittest.TestCase):
    def test_growth_budget_zero_jump_and_rest(self):
        model = make(MODELS[0], 0)
        x = torch.randn(8, env.OBS_DIM)
        state = torch.randn(8, 16, 112), torch.zeros_like(x)
        optim = torch.optim.AdamW(model.parameters())
        self.assertEqual(int(model.local_mask.sum()), LOCAL_EDGES // 4)
        self.assertEqual(int(model.long_mask.sum()), LONG_EDGES // 4)
        for i in range(1, 9):
            a, h = model(x, state, model.prepare())
            torch.testing.assert_close(h[0][~a.route.bool()], state[0][~a.route.bool()], atol=0, rtol=0)
            self.assertTrue((a.route.sum(-1) == K).all())
            local, long = model.local_mask.clone(), model.long_mask.clone()
            model.grow(optim, i)
            self.assertTrue((model.local_mask | ~local).all())
            self.assertTrue((model.long_mask | ~long).all())
            b, hb = model(x, state, model.prepare())
            for p, q in zip((*a, *h), (*b, *hb), strict=True):
                torch.testing.assert_close(p, q, atol=0, rtol=0)
        static = make(MODELS[1], 0)
        self.assertEqual(int(model.local_mask.sum()), int(static.local_mask.sum()))
        self.assertEqual(int(model.long_mask.sum()), int(static.long_mask.sum()))
        self.assertEqual(model.macs() < make(MODELS[2], 0).macs(), True)

    def test_closed_objective_autograd(self):
        s = env.sample(4, 15)
        for name in MODELS:
            with self.subTest(name=name):
                model = make(name, 0)
                stats, _ = objective(model, s, horizon=8)
                stats[0].backward()
                self.assertTrue(torch.isfinite(stats).all())
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()
                                    if p.grad is not None))

    def test_protected_extension_initial_equivalence(self):
        base = make(MODELS[0], 1).eval()
        before = parameter_digest(base)
        x = env.observe(env.reset(s := env.sample(16, 18, shift="rule")), s, 0)
        adapter = Extension(base, calibrate_palette(11_603).clone()).eval()
        expected, _ = base(x, base.initial(x), base.prepare())
        actual, _ = adapter(x, adapter.initial(x), adapter.prepare())
        for key in ("goal", "aux", "residual", "predict"):
            torch.testing.assert_close(getattr(actual, key), getattr(expected, key), rtol=0, atol=0)
        self.assertEqual(before, parameter_digest(adapter.base))
        self.assertFalse(any(p.requires_grad for p in adapter.base.parameters()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_captured_rollout_matches_eager_and_keeps_scene_immutable(self):
        model = make(MODELS[0], 2).cuda().eval()
        s = env.sample(8, 672, "cuda", duration=80)
        initial = s.initial.clone()
        a, b = (evaluate(model, s, graph=g, details=True) for g in (False, True))
        self.assertEqual(a["counts"], b["counts"])
        self.assertEqual(a["stop_class"], b["stop_class"])
        torch.testing.assert_close(s.initial, initial, rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
