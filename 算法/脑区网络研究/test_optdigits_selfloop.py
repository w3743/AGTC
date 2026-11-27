"""Regressions for signed self-loop training, masking and checkpoint migration."""
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path

import torch

from freetopo_can import FreeTopoCAN
from micro_agtc import MODALITY_DIMS
from optdigits_k_schedule_study import build_optdigits_freetopo
from optdigits_selfloop_study import parse_args, run_study


def setUpModule():
    torch.set_num_threads(1)


class SelfLoopTests(unittest.TestCase):
    def test_checkpoint_migration_and_signed_mode(self):
        with self.assertRaisesRegex(ValueError, "signed"):
            FreeTopoCAN(allow_self_loops=True)
        old = FreeTopoCAN(M=6, use_signed_graph=True)
        with torch.no_grad():
            old.A_logits.fill_diagonal_(0.8)
        masked = old.state_dict()
        legacy = OrderedDict(masked)
        legacy._metadata = {"": {"version": 3}}
        learned = FreeTopoCAN(M=6, use_signed_graph=True, allow_self_loops=True)
        for checkpoint in (legacy, masked):
            learned.load_state_dict(checkpoint)
            torch.testing.assert_close(learned.A, old.A)
            self.assertEqual(learned.A_logits.diagonal().count_nonzero().item(), 0)
            torch.testing.assert_close(checkpoint["A_logits"].diagonal(), torch.full((6,), 0.8))

        old.load_state_dict(legacy)
        torch.testing.assert_close(old.A_logits.diagonal(), torch.full((6,), 0.8))
        with torch.no_grad():
            learned.A_logits.diagonal().copy_(torch.linspace(-1, 1, 6))
        restored = FreeTopoCAN(M=6, use_signed_graph=True, allow_self_loops=True)
        restored.load_state_dict(learned.state_dict())
        torch.testing.assert_close(restored.A, learned.A)
        self.assertLess(restored.A[0, 0].item(), 0)
        self.assertGreater(restored.A[-1, -1].item(), 0)

    def test_mask_affects_only_graph_self_loops_in_dense_and_sparse_paths(self):
        torch.manual_seed(19)
        obs = {name: torch.randn(1, width) for name, width in MODALITY_DIMS.items()}
        for width in (12, 96):
            with self.subTest(width=width), torch.no_grad():
                model = FreeTopoCAN(M=6, d=width, use_signed_graph=True, allow_self_loops=True,
                                    use_input_ema=True, use_pred_err=True, use_block_fwp=True).eval()
                baseline = FreeTopoCAN(M=6, d=width, use_signed_graph=True, use_input_ema=True,
                                       use_pred_err=True, use_block_fwp=True).eval()
                model.A_logits.diagonal().copy_(torch.linspace(-1.4, 1.4, model.M))
                baseline.load_state_dict(model.state_dict())
                first = model.step(obs, model.initial_state(1)).state
                full = model.step(obs, first)
                self.assertGreater(first.h.abs().max().item(), 0.0)
                torch.testing.assert_close(model.step_sparse_cpu(obs, first).state.h, full.state.h)
                torch.testing.assert_close(model.topology_densities(), baseline.topology_densities())
                model.allow_self_loops = False
                masked = model.step(obs, first)
                sparse_masked = model.step_sparse_cpu(obs, first)
                expected = baseline.step(obs, first)
                self.assertFalse(torch.allclose(full.state.h, masked.state.h))
                torch.testing.assert_close(masked.state, expected.state)
                torch.testing.assert_close(sparse_masked.state, masked.state)

    def test_paired_training_moves_only_enabled_diagonal_and_saves_weights(self):
        rng = torch.Generator().manual_seed(197)
        data = [(torch.randn(n, 8, 8, generator=rng), torch.randint(3, (n,), generator=rng))
                for n in (40, 18, 22)]
        with tempfile.TemporaryDirectory() as tmp:
            args = parse_args(["--out", tmp, "--device", "cpu", "--threads", "1",
                               "--steps", "3", "--eval-every", "1", "--seeds", "0"])
            old, enabled = run_study(args, (data, 3))
            for name in ("initial_shared_parameters_sha256", "initial_route_rng_sha256",
                         "final_route_rng_sha256", "batch_schedule_sha256"):
                self.assertEqual(old[name], enabled[name])
            self.assertNotEqual(old["initial_parameters_sha256"], enabled["initial_parameters_sha256"])
            self.assertEqual(old["curve"][0]["train_batch_loss"], enabled["curve"][0]["train_batch_loss"])
            self.assertFalse(any(enabled["initial_self_loop_weights"]))
            self.assertFalse(any(old["curve"][0]["self_loop_gradients"]))
            self.assertTrue(any(enabled["curve"][0]["self_loop_gradients"]))
            self.assertFalse(any(old["curve"][-1]["self_loop_weights"]))
            self.assertTrue(any(enabled["curve"][-1]["self_loop_weights"]))
            self.assertEqual(enabled["test_net_correct_change"],
                             enabled["final_test_without_self_loops"]["correct"] - enabled["final_test"]["correct"])
            self.assertTrue((Path(tmp) / "old_seed0.json").is_file())
            self.assertTrue((Path(tmp) / "self_seed0.json").is_file())
            checkpoint = torch.load(Path(tmp) / enabled["checkpoint"], weights_only=True)
            restored = build_optdigits_freetopo(**checkpoint["model_kwargs"])
            restored.load_state_dict(checkpoint["model_state_dict"])
            self.assertEqual(restored.A.diagonal().tolist(), enabled["curve"][-1]["self_loop_weights"])


if __name__ == "__main__":
    unittest.main()
