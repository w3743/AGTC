"""Offline protocol checks. The three-arm fixture trains once for the whole suite."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

import optdigits_k_schedule_study as study


def synthetic_data():
    rng = torch.Generator().manual_seed(731)
    splits = []
    for count in (30, 20, 10):
        x = torch.randn(count, 8, 8, generator=rng)
        # Embed a reversible row ID so the test can audit the actual optimizer inputs.
        x[:, 0, 0] = torch.arange(count) / 32
        splits.append((x, torch.arange(count) % 10))
    return splits, 10


class ProtocolTwoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.out = Path(directory.name)
        cls.args = study.parse_args([
            "--out", str(cls.out), "--device", "cpu", "--threads", "1",
            "--seeds", "0", "1", "--steps", "20", "--warmup-steps", "5",
            "--anneal-end", "12", "--eval-every", "5", "--batch-size", "4",
            "--arms", *study.CORE_ARMS,
        ])
        cls.seen = []
        real_update = study.update

        def observe(model, optimizer, arm, x, y):
            cls.seen.append((arm, (x[:, 0, 0] * 32).long().tolist()))
            return real_update(model, optimizer, arm, x, y)

        with patch.object(study, "load_data", side_effect=AssertionError("offline test")), \
                patch.object(study, "update", side_effect=observe):
            study.run_study(cls.args, custom=synthetic_data())
        cls.results = json.loads((cls.out / "results.json").read_text(encoding="utf-8"))

    def test_schedule(self):
        for step in range(1, 481):
            self.assertEqual(study.active_k_for_step("hard_k5", step, 80, 200), 5)
            self.assertEqual(study.active_k_for_step("dense_k16", step, 80, 200), 16)
        values = [study.active_k_for_step("warmup_to_k5", s, 80, 200) for s in range(1, 481)]
        self.assertEqual(values[:80], [16] * 80)
        self.assertEqual(values[79:200], [round(16-i/120*11) for i in range(121)])
        self.assertEqual(values[199:], [5] * 281)
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertEqual([study.active_k_for_step("warmup_to_k5", s, 5, 5) for s in (5, 6)],
                         [16, 5])

    def test_parameter_matching(self):
        counts = {run["parameters"] for runs in self.results["runs"].values() for run in runs}
        target = study.parameter_count(study.build_optdigits_freetopo(5, 10, 8))
        self.assertEqual(counts, {target})
        for arch in ("transformer", "mamba"):
            actual = study.parameter_count(study.baseline(arch, 10, target, 8))
            self.assertLessEqual(abs(actual - target), target * 0.05)

    def test_identical_minibatches(self):
        self.assertEqual(len(self.seen), 5 + 2 * 3 * 20)
        offset = 5  # discard independent device warmup
        for seed in self.args.seeds:
            rng = torch.Generator().manual_seed(10000 + seed)
            expected = torch.stack([torch.randint(30, (4,), generator=rng) for _ in range(20)])
            digest = hashlib.sha256(expected.numpy().tobytes()).hexdigest()
            self.assertEqual(self.results["batch_schedule_sha256"][str(seed)], digest)
            for arm in self.args.arms:
                self.assertEqual(self.seen[offset:offset+20], [(arm, ids) for ids in expected.tolist()])
                offset += 20
                run = self.results["runs"][arm][seed]
                self.assertEqual(run["batch_schedule_sha256"], digest)

    def test_post_anneal(self):
        for run in self.results["runs"]["warmup_to_k5"]:
            eligible = []
            for row in run["curve"]:
                self.assertEqual(row["mean_k_at_k5"], 5.0)
                self.assertEqual(row["mean_k"], row["active_k"])
                if row["step"] >= 12:
                    self.assertEqual(row["active_k"], 5)
                    self.assertEqual(row["val_acc"], row["val_acc_at_k5"])
                    self.assertEqual(row["val_correct"], row["val_correct_at_k5"])
                    eligible.append(row)
            best = max(eligible, key=lambda r: r["val_correct"])
            self.assertEqual(run["best_val_step"], best["step"])
            self.assertEqual(run["best_val_acc"], best["val_acc"])
            self.assertEqual(run["best_val_train_seconds"], best["train_seconds"])
            for key in ("best_val_test", "final_test"):
                self.assertEqual(run[key]["mean_k"], 5.0)

    def test_study_artifacts(self):
        steps = [5, 10, 12, 15, 20]
        self.assertEqual(self.results["checkpoint_steps"], steps)
        self.assertEqual(set(self.results["runs"]), set(study.CORE_ARMS))
        with (self.out / "curves.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, list(study.CSV_FIELDS))
            csv_rows = list(reader)
        self.assertEqual(len(csv_rows), 6 * len(steps))
        times = json.loads((self.out / "time_to_accuracy.json").read_text(encoding="utf-8"))
        summary = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        for arm, runs in self.results["runs"].items():
            self.assertEqual([run["seed"] for run in runs], [0, 1])
            for run in runs:
                self.assertEqual([r["step"] for r in run["curve"]], steps)
                durations = [r["train_seconds"] for r in run["curve"]]
                self.assertTrue(all(b > a for a, b in zip([0] + durations, durations)))
                self.assertEqual(run["final_test"]["count"], 10)
            self.assertEqual(summary[arm]["final_test"]["count"], 2)
            self.assertEqual(summary[arm]["milestones"], {})
            for metric, table in times[arm].items():
                self.assertEqual(set(table), {"0.60", "0.70", "0.80", "0.85", "0.88", "0.90", "0.92"})
                for threshold, record in table.items():
                    for run in runs:
                        hit = next((r for r in run["curve"] if r[metric] + 1e-7 >= float(threshold)), None)
                        self.assertEqual(record["per_seed"][str(run["seed"])],
                                         hit and {k: hit[k] for k in ("step", "train_seconds")})
        with Image.open(self.out / "optdigits_k_schedule.png") as img:
            self.assertEqual(img.format, "PNG")
            img.verify()


if __name__ == "__main__":
    unittest.main()
