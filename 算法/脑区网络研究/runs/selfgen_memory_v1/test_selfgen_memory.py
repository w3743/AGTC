import unittest

import torch

from selfgen_memory_core import (
    ARMS, CLASSES, EVENT_PREFIX, K, QUERY, RULE, TEST_GAPS, VALID,
    WIDTH, FreeTopoMemory, global_exchange, make_model, mamba_cost, route_table,
    scan, transformer_cost, vehicle_batch,
)


class MemoryTest(unittest.TestCase):
    def test_global_budget_and_differentiation(self):
        model = make_model("selfgen_global", 0)
        for weight, mask, allowed in model.masks():
            count = mask.sum()
            prior = mask.clone()
            donors = torch.ones_like(weight)
            donors[6:] = 10
            gradients = torch.zeros_like(weight)
            gradients[6:] = 10
            changed = global_exchange(mask, donors, gradients, .15, allowed)
            self.assertTrue(torch.equal(changed, mask ^ prior))
            self.assertEqual(mask.sum(), count)
            self.assertGreater(mask.sum(-1).min(), 0)
            column_counts = mask.flatten(1).sum(1).float()
            self.assertGreater(column_counts.var(), 0)
            self.assertLess(column_counts[0], column_counts[6])
        self.assertFalse(model.mask_cross.diagonal().any())

    def test_actual_dormant_gradients_and_frozen_edges(self):
        model = make_model("selfgen_global", 0)
        sensor, query, _ = vehicle_batch(0, 4, 88).tensors("cpu")
        model(sensor, query, probe=True).square().mean().backward()
        model.protected[[1, 3, 5, 7]] = True
        gradients = []
        for weights, mask, allowed in model.masks():
            self.assertGreater(weights.grad[~mask & allowed].abs().max(), 0)
            gradients.append(weights.grad.detach().clone())
        model.mask_gradients()
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0)
        before = [p.detach().clone() for p in model.parameters()]
        opt.step()
        for name, p, previous in zip(dict(model.named_parameters()), model.parameters(), before):
            self.assertTrue(torch.equal(p[model.protected], previous[model.protected]), name)
        before = [(mask.clone(), allowed.clone()) for _, mask, allowed in model.masks()]
        moved = model.rewire(opt, gradients, .1)
        for (_, mask, _), (previous, allowed) in zip(model.masks(), before):
            self.assertTrue(torch.equal(mask[~allowed], previous[~allowed]))
        self.assertGreater(min(moved.values()), 0)

    def test_dataset_no_leakage_and_last_write(self):
        for gap in (0, 64, 1024):
            episode = vehicle_batch(gap, 40, 76)
            new = vehicle_batch(gap, 40, 76, 1)
            self.assertTrue(torch.equal(new.sensor, episode.sensor))
            self.assertTrue(torch.equal(new.query[..., :RULE], episode.query[..., :RULE]))
            self.assertTrue(torch.equal(new.query[..., RULE + 1:], episode.query[..., RULE + 1:]))
            self.assertTrue((episode.written.sum(1) >= 3).all())
            self.assertTrue((episode.written.sum(1) == 3).any())
            self.assertTrue((episode.written.sum(1) == 4).any())
            self.assertTrue((episode.overwritten.sum(1) == 2).any())
            ids = episode.query[..., 12:16].argmax(-1)
            self.assertTrue((ids[:, 0] != ids[:, 1]).all())
            self.assertTrue((episode.query[..., QUERY] == 1).all())
            self.assertFalse(episode.query[..., :12].any())
            self.assertFalse(episode.query[..., 19:].any())
            self.assertFalse(episode.sensor[..., 12:16].any())
            self.assertFalse(episode.sensor[..., QUERY:RULE + 1].any())
            self.assertFalse(episode.sensor[:, EVENT_PREFIX:, VALID].any())
            self.assertTrue(episode.sensor[:, EVENT_PREFIX - 1, VALID].all())
            self.assertTrue(episode.sensor[:, :, 19:].std() > .3)
            for row in range(episode.sensor.shape[0]):
                truth = {}
                for token in episode.sensor[row, :EVENT_PREFIX]:
                    if token[VALID]:
                        truth[int(token[:4].argmax())] = int(token[4:12].argmax())
                want = [truth[int(cue)] for cue in ids[row]]
                self.assertEqual(episode.answer[row].tolist(), want)
                self.assertEqual(new.answer[row].tolist(),
                                 [(y + 2 * (int(i) % 3) + 1) % CLASSES
                                  for i, y in zip(ids[row], want)])
            self.assertTrue((episode.last_value[episode.overwritten] !=
                             episode.initial_value[episode.overwritten]).all())

    def test_batch_sha256(self):
        first = vehicle_batch(64, 8, 605)
        self.assertEqual(first.digest(), vehicle_batch(64, 8, 605).digest())
        self.assertRegex(first.digest(), r"^[0-9a-f]{64}$")
        self.assertNotEqual(first.digest(), vehicle_batch(64, 8, 606).digest())
        self.assertNotEqual(first.digest(), vehicle_batch(64, 8, 605, 1).digest())
        first.sensor[0, -1, -1] += 1
        self.assertNotEqual(first.digest(), vehicle_batch(64, 8, 605).digest())

    def test_macs_and_coverage(self):
        target = K * WIDTH * (2 * 28 + 8)
        for arm in ("selfgen_global", "static_uniform", "static_hetero", "selfgen_scaled"):
            model = make_model(arm, 4)
            self.assertEqual(model.mask_internal.sum(), model.modules_count * WIDTH * 4)
            self.assertEqual(model.mask_cross.sum(), model.modules_count * 4)
            active = model.route
            self.assertTrue((torch.bincount(active.flatten()) == K).all())
            self.assertTrue(all(len(phase.unique()) == K for phase in active))
            self.assertTrue(all(len(set(active[(torch.arange(8) + p) %
                                                      len(active)].flatten().tolist())) ==
                                model.modules_count for p in range(len(active))))
            for phase, columns in enumerate(active):
                exact = K * WIDTH * 28 * 2
                exact += int(model.mask_internal[columns].sum())
                exact += WIDTH * int(model.mask_cross[columns].sum())
                self.assertEqual(exact, int(model.active_macs()[phase]))
            self.assertEqual(model.active_macs().float().mean(), target)
        ssm = make_model("mamba_matched", 0)
        self.assertLess(abs(mamba_cost(ssm.width) / target - 1), .05)
        transformer = make_model("transformer_matched", 0)
        base = transformer_cost(transformer.width, transformer.ff, (512 + 64 + 1) / 2)
        self.assertLess(abs(base / target - 1), .01)
        self.assertGreater(transformer_cost(transformer.width, transformer.ff, 1088), 2 * target)

    def test_scan_equivalence_loss_and_gradient(self):
        torch.manual_seed(42)
        keep = (.27 + .72 * torch.rand(2, 79, 4)).requires_grad_()
        drive = torch.randn_like(keep).requires_grad_()
        actual = scan(keep, drive)
        recurrent = torch.zeros_like(drive[:, 0])
        expected = []
        for a, b in zip(keep.unbind(1), drive.unbind(1)):
            recurrent = a * recurrent + b
            expected.append(recurrent)
        expected = torch.stack(expected, dim=1)
        self.assertTrue(torch.allclose(actual, expected, atol=2e-6, rtol=2e-6))
        for a, b in zip(torch.autograd.grad(actual.square().mean(), (keep, drive)),
                        torch.autograd.grad(expected.square().mean(), (keep, drive))):
            self.assertTrue(torch.isfinite(a).all())
            self.assertTrue(torch.allclose(a, b, atol=2e-6, rtol=2e-5))

    @torch.inference_mode()
    def test_all_models_stream_equivalence(self):
        sensor, query, _ = vehicle_batch(64, 1, 111, 1).tensors("cpu")
        for arm in ARMS:
            model = make_model(arm, 0).eval()
            expected = model(sensor, query)
            if isinstance(model, FreeTopoMemory):
                state = tuple(torch.zeros(model.modules_count, model.width) for _ in range(3))
                packed = model.pack_stream()
                for tick, token in enumerate(sensor[0]):
                    model.stream_step(token, state, packed[tick % len(packed)])
                actual = model.read_stream(state[-1], query)
            elif arm == "mamba_matched":
                state = torch.zeros(1, 2 * model.width, model.states)
                for token in sensor.unbind(1):
                    state = model.stream_step(token, state)
                actual = model.stream_query(query, state[:, None])
            else:
                cache = [torch.empty(1, model.heads, len(sensor[0]) + 1, model.dim)
                         for _ in range(2)]
                for tick, token in enumerate(sensor.split(1, 1)):
                    model.stream_step(token, *cache, tick)
                actual = model.stream_query(query, *cache, len(sensor[0]))
            self.assertEqual(actual.shape, (1, 2, CLASSES))
            self.assertTrue(torch.allclose(actual, expected, rtol=3e-4, atol=3e-5),
                            f"{arm}: {(actual - expected).abs().max()}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
