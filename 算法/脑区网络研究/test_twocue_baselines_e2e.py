import os
import unittest

import torch
from torch.nn.utils import parametrize

from internal_rewire_twocue import read_queries
from p1p2_serial_cuda import BackwardReplay
from twocue_baselines_e2e import (
    A_ARMS, B_ARMS, TARGET, QueryReadout, branch_state, build, case_stream, curriculum, diagnose,
    dissociation, objective, prepare, response,
)


class TwoCueStudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        _, x, y = next(case_stream(17, (0,), 2))
        cls.batch = prepare(x, y, "cpu")

    def test_curriculum_boundaries_and_budget(self):
        self.assertTrue(all(curriculum(step, 0) == 0 for step in range(1, 121)))
        self.assertEqual(set(curriculum(step, 0) for step in range(121, 361)), {0, 4})
        self.assertEqual(set(curriculum(step, 0) for step in range(361, 961)), {0, 4, 16, 32})
        for arm in A_ARMS + B_ARMS:
            with self.subTest(arm=arm):
                model, decoder, ctl, wide = build(arm, 0)
                n = sum(p.numel() for p in (*model.parameters(), *decoder.parameters()))
                self.assertLessEqual(abs(n / TARGET - 1), .05)
                if arm == "freetopo_hetero":
                    self.assertEqual(len(wide), 4)
                    self.assertEqual(int(ctl.mask.sum()), 960)
                    self.assertEqual(set(ctl.mask[wide].sum(-1).flatten().tolist()), {8})
                if arm in B_ARMS:
                    self.assertEqual(int(ctl.mask.sum()), 768)

    def test_historical_dense_query_objective_inputs_and_outputs_match(self):
        model, decoder, _, _ = build("freetopo_dense", 0)
        model.eval()
        prefix, query, _, _ = self.batch
        expected, old_aux, old_route = read_queries(model, decoder, prefix, query)
        new, aux, route, _ = response(model, decoder, prefix, query, routing=True)
        torch.testing.assert_close(new.reshape(-1, 4), expected, rtol=0, atol=0)
        torch.testing.assert_close(aux, old_aux, rtol=0, atol=0)
        torch.testing.assert_close(route, old_route, rtol=0, atol=0)

    def test_all_arms_backward_and_sparse_selector_gradients(self):
        for arm in A_ARMS + B_ARMS:
            with self.subTest(arm=arm):
                model, decoder, _, _ = build(arm, 1)
                loss = objective(model, decoder, *self.batch)
                loss.backward()
                self.assertTrue(loss.isfinite())
                self.assertTrue(all(p.grad is None or p.grad.isfinite().all()
                                    for p in (*model.parameters(), *decoder.parameters())))
                if arm in B_ARMS:
                    self.assertGreater(model.P.grad.abs().sum(), 0)
                    self.assertGreater(model.reader.projection.weight.grad.abs().sum(), 0)
                    if model.reader.scores is not None:
                        self.assertGreater(model.reader.scores.grad.abs().sum(), 0)

    def test_exact_budget_and_shared_invariance(self):
        for k in (2, 4):
            for conditioned in (False, True):
                reader = QueryReadout(16, 12, k, conditioned)
                mask = reader.mask()
                self.assertTrue(((mask == 0) | (mask == 1)).all())
                torch.testing.assert_close(mask.sum(-1), torch.tensor([k, k], dtype=mask.dtype))
                if not conditioned:
                    torch.testing.assert_close(mask[0], mask[1])

    @torch.inference_mode()
    def test_full_512_prefix_and_exact_transformer_branching(self):
        _, x, y = next(case_stream(21, (512,), 1))
        prefix, query, _, _ = prepare(x, y, "cpu")
        for arm in ("causal_transformer", "mamba_ssm"):
            model, decoder, _, _ = build(arm, 0)
            model.eval()
            logits, _, _, prefix_state = response(model, decoder, prefix, query)
            self.assertEqual(tuple(logits.shape), (3, 2, 4))
            self.assertTrue(logits.isfinite().all())
            if arm == "causal_transformer":
                branch = branch_state(prefix_state)
                self.assertEqual(prefix_state.step_idx, 518)
                self.assertEqual(branch.k_cache.shape[1:4], (6, 4, 518))
                for i in (0, 1):
                    separate = model.step({"patch": query[i::2]}, prefix_state)
                    self.assertEqual(separate.state.step_idx, 519)
                    self.assertEqual(separate.state.k_cache.shape[3], 519)
                    torch.testing.assert_close(model.pre_action, logits[:, i])

    def test_swap_and_single_column_dissociation_measure(self):
        values = torch.zeros(3, 2, 16, 4)
        bias = torch.zeros(2, 4)
        bias[:, 0] = .1
        targets = torch.ones(3, 2, dtype=torch.long)
        mask = torch.zeros(2, 16)
        mask[0, 0] = mask[1, 1] = 1
        values[:, 0, 0, 1] = values[:, 1, 1, 1] = 1
        audit = diagnose(values, mask, bias, targets)
        self.assertEqual(audit["joint"], 1)
        self.assertEqual(audit["swapped"]["joint"], 0)
        self.assertEqual(audit["module_drops"][:2], [[1., 0.], [0., 1.]])
        self.assertEqual(dissociation([audit], [audit])["test_strength"], 1.)

    @unittest.skipUnless(os.getenv("FREETOPO_TEST_CUDA") == "1", "CUDA opt-in on the remote host")
    def test_graph_replay_matches_eager_with_live_inputs_and_weights(self):
        for arm in ("freetopo_hetero", "causal_transformer", "mamba_ssm", "e2e_query_2"):
            with self.subTest(arm=arm):
                eager, eag_dec, _, _ = build(arm, 1)
                graph, gra_dec, _, _ = build(arm, 1)
                for model in (eager, graph):
                    model.route_noise_std = 0.0
                for obj in (eager, graph, eag_dec, gra_dec):
                    obj.cuda()
                params = [tuple((*m.parameters(), *d.parameters()))
                          for m, d in ((eager, eag_dec), (graph, gra_dec))]
                optimizers = [torch.optim.AdamW(p, lr=.001, fused=True) for p in params]
                batches = [prepare(tokens, targets, "cuda")
                           for _, tokens, targets in case_stream(49, (0,), 4)]
                static = batches[0]
                replay = BackwardReplay(lambda *batch: objective(graph, gra_dec, *batch),
                                        static, params[1], optimizers[1])
                long = next(case_stream(51, (4,), 4))
                long_batch = prepare(*long[1:], "cuda")
                replay_long = BackwardReplay(lambda *batch: objective(graph, gra_dec, *batch),
                                             long_batch, params[1], optimizers[1])
                for gpu_graph, batch in ((replay, static), (replay_long, long_batch),
                                         (replay, tuple(t.roll(1, 1 if i == 0 else 0)
                                                        for i, t in enumerate(static)))):
                    for optimizer in optimizers:
                        optimizer.zero_grad(set_to_none=True)
                    expected = objective(eager, eag_dec, *batch)
                    expected.backward()
                    actual = gpu_graph.run(batch)
                    torch.testing.assert_close(actual, expected)
                    for a, b in zip(*params, strict=True):
                        if a.grad is None:
                            self.assertIsNone(b.grad)
                        else:
                            torch.testing.assert_close(a.grad, b.grad, atol=2e-5, rtol=2e-4)
                    for optimizer in optimizers:
                        optimizer.step()


if __name__ == "__main__":
    unittest.main()
