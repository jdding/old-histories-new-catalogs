"""Small oracle checks for date prefixes, exclusion, ties and frozen replay."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from evaluate import ROOT, evaluate_batch, load_model_module, popularity, resolve_checkpoint, sha256_file, validate_training_lineage
from prepare_time import count_daily, day, prefix_counts


class SensitivityTests(unittest.TestCase):
    def test_source_metadata_digest(self):
        import evaluate
        import prepare_time
        for module in (evaluate, prepare_time):
            self.assertEqual(len(sha256_file(Path(module.__file__))), 64)
            self.assertNotIn("sha256_file(__file__)", Path(module.__file__).read_text())

    def test_strict_date_prefix_and_interval_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.csv"
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["t_dat", "article_id"])
                writer.writerows([(d, a) for d, a in [("2020-02-01", "0001"), ("2020-02-02", "0001"),
                                                       ("2020-02-02", "0002"), ("2020-02-03", "0002")]])
            daily, rows = count_daily(path, {"test": np.array([1, 2])}, {"test": ("2020-02-01", "2020-02-03")})
            self.assertEqual(rows, 4)
            prefix = prefix_counts(daily["test"])
            np.testing.assert_array_equal(prefix, [[0, 0], [1, 0], [2, 1]])
            self.assertEqual(day("2018-01-01"), 0)
            # A Feb 2 return sees Feb 1 only, never its own return-day events.
            np.testing.assert_array_equal(prefix[day("2020-02-02") - day("2020-02-01")], [1, 0])

    def test_zero_popularity(self):
        for values in popularity(np.zeros((2, 12), np.int32)):
            np.testing.assert_array_equal(values, np.zeros((2, 12)))
        with self.assertRaises(ValueError):
            popularity(np.array([[-1, 2]]))

    def test_chunked_rank_dominance_and_missing_target_oracle(self):
        history = torch.tensor([[[1., 0.], [0., 0.]], [[1., 0.], [0., 0.]]])
        valid = torch.tensor([[True, False], [True, False]])
        cosine = np.tile([0., .5, 1.], 8).astype(np.float32)
        catalog = torch.tensor(np.stack((cosine, np.sqrt(1 - cosine**2)), axis=1))
        targets = np.array([0, 23])
        full = np.tile(np.arange(1, 25, dtype=np.int32), (2, 1))
        prior = full.copy()
        prior[0] = 0
        prior[1, targets[1]] = 0
        counts = {"window": full, "prior_pop": prior, "prior_seen": prior}
        eligibility = {arm: (c > 0 if arm == "prior_seen" else np.ones_like(c, bool)) for arm, c in counts.items()}
        with torch.inference_mode():
            output = evaluate_batch(history, valid, catalog, torch.tensor(targets), counts, eligibility, 5)
        for arm, current in counts.items():
            linear, p = popularity(current)
            for u, target in enumerate(targets):
                if not eligibility[arm][u, target]:
                    self.assertEqual(output[arm]["dominators"][u], -1)
                    np.testing.assert_array_equal(output[arm]["ranks"][u], [25, 25])
                    continue
                keys = np.rint(np.stack((cosine, cosine, p[u]), axis=1) * np.float32(1e6)).astype(np.int64)
                dom = eligibility[arm][u] & (keys >= keys[target]).all(1) & (keys > keys[target]).any(1)
                self.assertEqual(output[arm]["dominators"][u], dom.sum())
                for s, score in enumerate((np.rint((.5 * cosine + .5 * linear[u]) * np.float32(1e6)).astype(np.int64), keys.sum(1))):
                    rank = 1 + (eligibility[arm][u] & ((score > score[target]) |
                                ((score == score[target]) & (np.arange(24) < target)))).sum()
                    self.assertEqual(output[arm]["ranks"][u, s], rank)
        self.assertGreaterEqual(output["window"]["dominators"][0], 10)
        self.assertGreater(output["window"]["ranks"][0, 1], 10)
        self.assertEqual(output["prior_seen"]["candidate_n"][0], 0)

    def test_real_selected_checkpoints_load_without_training(self):
        neural = ROOT / "experiments/anchor_inclusive_neural_retrain_20260912"
        if not all((neural / f"results/train/seed{seed}/gru4rec_sbert_seed{seed}.json").is_file() for seed in (42, 43, 44)):
            self.skipTest("Optional original-checkpoint test: receipts and weights are omitted from the reviewer artifact")
        module = load_model_module(neural / "model.py")
        em = ROOT / "experiments/rich_text_representation_sensitivity/assets/r006_rich_reserialized_embeddings.json"
        for seed in (42, 43, 44):
            path = neural / f"results/train/seed{seed}/gru4rec_sbert_seed{seed}.json"
            receipt = json.loads(path.read_text())
            checkpoint_path = resolve_checkpoint(path, receipt)
            self.assertEqual(sha256_file(checkpoint_path), receipt["checkpoint_sha256"])
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            validate_training_lineage(checkpoint, receipt, sha256_file(em), sha256_file(neural / "model.py"), True)
            model = module.build_model(checkpoint["model_family"], **checkpoint["model_config"])
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model.eval()
            with torch.inference_mode():
                projected = model.project_items(torch.ones(3, 384))
            self.assertEqual(tuple(projected.shape), (3, 128))
            self.assertTrue(torch.isfinite(projected).all())
            np.testing.assert_allclose(projected.norm(dim=1).numpy(), np.ones(3), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
