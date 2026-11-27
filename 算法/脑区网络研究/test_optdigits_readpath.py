import unittest

import torch

from optdigits_k_schedule_study import build_optdigits_freetopo
from optdigits_readpath_study import ARMS, ReadPathModel, evaluate_path, shared_init_digest
from public_sequence_bench import forward


class ReadPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        rng = torch.Generator().manual_seed(95)
        self.x = torch.randn(9, 8, 8, generator=rng)
        self.y = torch.randint(10, (len(self.x),), generator=rng)

    def test_pairing_and_exact_baseline(self):
        torch.manual_seed(17)
        reference = build_optdigits_freetopo(5, 10, 8)
        post_init = torch.get_rng_state().clone()
        scores, prediction_loss, route_loss, _ = forward(reference, self.x)
        for arm in ARMS:
            torch.manual_seed(17)
            model = ReadPathModel(arm, 10, 8)
            self.assertTrue(torch.equal(torch.get_rng_state(), post_init))
            self.assertEqual(shared_init_digest(model.core), shared_init_digest(reference))
            output, disabled, masks, losses = model.scan(self.x)
            self.assertTrue(torch.equal(output, scores))
            self.assertTrue(torch.equal(disabled, scores))
            self.assertTrue(torch.equal(losses[0], prediction_loss))
            self.assertTrue(torch.equal(losses[1], route_loss))
            self.assertTrue((masks.sum(-1) == 5).all())

    def test_common_gate_replacement_and_joint_intervention(self):
        torch.manual_seed(73)
        model = ReadPathModel("learned", 10, 8)
        with torch.no_grad():
            model.read_weight.normal_()
            model.gate_logits.copy_(torch.tensor([-0.5, 0.1, 0.4, 0.9]).expand_as(model.gate_logits))
        metrics = evaluate_path(model, (self.x, self.y), full=True)
        self.assertEqual(metrics["gate_mean_prediction_change"], 0.)
        self.assertEqual(metrics["gate_mean_replacement"], metrics["normal"])
        self.assertAlmostEqual(sum(metrics["usage"]), 5., places=5)
        with torch.no_grad():
            model.read_weight.zero_()
        disabled = evaluate_path(model, (self.x, self.y), full=True)
        self.assertEqual(disabled["normal"], metrics["no_direct"])
        self.assertEqual(disabled["reset_history"], metrics["reset_no_direct"])


if __name__ == "__main__":
    unittest.main()
