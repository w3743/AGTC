import unittest

import torch

from optdigits_k_schedule_study import build_optdigits_freetopo, make_batch_schedule
from optdigits_structure_study import ARMS, TARGET, build_model, loss_for, parameter_count, summarize
from public_sequence_bench import forward


class OptdigitsStructureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_arms_match_budget_and_train_on_cpu(self):
        x, y = torch.randn(3, 8, 8), torch.tensor([3, 0, 8])
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = build_model(arm)
                self.assertLessEqual(abs(parameter_count(model) / TARGET - 1), .05)
                loss_for(model, x, y).backward()
                self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in model.parameters()))
                if arm.endswith("norm_res"):
                    for p in (model.cell_norm.weight, model.residual_logits):
                        self.assertGreater(p.grad.abs().sum().item(), 0)
                if "wide" in arm:
                    self.assertEqual((model.M, model.d, model.K), (4, 29, 2))

    def test_unmodified_base_matches_existing_mean_readout(self):
        torch.manual_seed(7)
        model = build_model("base_m16_d12").eval()
        torch.manual_seed(7)
        prior = build_optdigits_freetopo(5, 10, 8).eval()
        inputs = torch.randn(2, 8, 8)
        torch.testing.assert_close(forward(model, inputs), forward(prior, inputs), rtol=0, atol=0)

    def test_schedule_reproducible_and_threshold_not_interpolated(self):
        ids, digest = make_batch_schedule(0, 40, 20, 4)
        again, repeated = make_batch_schedule(0, 40, 20, 4)
        torch.testing.assert_close(ids, again)
        self.assertEqual(digest, repeated)
        self.assertNotEqual(digest, make_batch_schedule(1, 40, 20, 4)[1])
        test = {"accuracy": .5}
        run = dict(arm=ARMS[0], seed=0, parameters=37490, model={}, final_test=test,
                   best_val_test=test, curve=[dict(step=20, val_correct=65, val_count=100,
                                                  val_acc=.65, train_seconds=1)])
        _, _, times = summarize([run])
        self.assertEqual(times[ARMS[0]]["65"]["per_seed"]["0"]["step"], 20)
        self.assertIsNone(times[ARMS[0]]["68"]["per_seed"]["0"])


if __name__ == "__main__":
    unittest.main()
