import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from experiments.dominance_margins.diagnose import (
    decompose_keys, evaluate_batch, popularity_keys, profile, require_hash, sha256_file,
)


class DiagnosisTests(unittest.TestCase):
    def test_exact_and_near_are_distinct(self):
        target = torch.tensor([[10000, 10000, 10000]], dtype=torch.int64)
        keys = torch.tensor([[[10000, 10000, 10001], [10001, 10000, 10001],
                              [10000, 10001, 10000], [9999, 10000, 20000],
                              [10000, 10000, 10000], [11001, 10000, 10001]]], dtype=torch.int64)
        total, patterns, near = decompose_keys(keys, target)
        self.assertEqual(total.tolist(), [4])
        self.assertEqual(patterns.tolist(), [[0, 1, 0, 1, 2, 0, 0]])
        self.assertEqual(near.tolist(), [[1, 2, 2, 3]])

    def test_target_and_pair_denominators(self):
        arrays = {"dominators": np.array([10, 100, 2]),
                  "strict_patterns": np.array([[0, 0, 0, 10, 0, 0, 0],
                                                [99, 0, 0, 1, 0, 0, 0],
                                                [2, 0, 0, 0, 0, 0, 0]]),
                  "near_p_advantage": np.array([[10] * 4, [1] * 4, [0] * 4])}
        result = profile(arrays)["near_p_advantage"][0]
        self.assertAlmostEqual(result["pair_fraction_on_blocked"], 11 / 110)
        self.assertAlmostEqual(result["mean_per_blocked_target_fraction"], .505)
        self.assertEqual(result["blocked_target_fraction_with_at_least_K"], .5)
        self.assertEqual(result["blocked_target_fraction_below_K_after_removal"], .5)

    def test_cpu_scoring_and_chunk_invariance(self):
        history = torch.tensor([[[1., 0.], [0., 1.]]])
        valid = torch.ones((1, 2), dtype=torch.bool)
        catalog = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [-1., 0.]])
        target = torch.tensor([0])
        p = torch.tensor([100, 90, 101, 200], dtype=torch.int64)
        a = evaluate_batch(history, valid, catalog, target, p, 1)
        b = evaluate_batch(history, valid, catalog, target, p, 3)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        self.assertEqual(a["dominators"].tolist(), [1])
        self.assertEqual(a["strict_patterns"][0, 3], 1)

    def test_invalid_keys_fail(self):
        with self.assertRaises(ValueError):
            decompose_keys(torch.zeros((1, 2, 3)), torch.zeros((1, 3)))

    def test_random_integer_scalar_reference(self):
        rng = np.random.default_rng(42)
        candidates = rng.integers(-3, 4, (3, 31, 3), dtype=np.int64)
        targets = rng.integers(-2, 3, (3, 3), dtype=np.int64)
        total, patterns, near = decompose_keys(torch.from_numpy(candidates), torch.from_numpy(targets))
        expected = np.zeros((3, 7), dtype=np.int64)
        for row in range(3):
            for candidate in candidates[row]:
                delta = candidate - targets[row]
                if (delta >= 0).all() and (delta > 0).any():
                    bit = int(delta[0] > 0) + 2 * int(delta[1] > 0) + 4 * int(delta[2] > 0)
                    expected[row, bit - 1] += 1
        np.testing.assert_array_equal(patterns.numpy(), expected)
        np.testing.assert_array_equal(total.numpy(), expected.sum(1))
        np.testing.assert_array_equal(near[:, 0].numpy(), expected[:, 3])

    def test_source_hash_mismatch_fails(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "fixture"
            source.write_bytes(b"checksum fixture")
            digest = sha256_file(source)
            self.assertEqual(require_hash(source, digest), digest)
            with self.assertRaises(ValueError):
                require_hash(source, "0" * 64)

    def test_nonfinite_counts_and_popularity_fail(self):
        for counts in (np.array([np.nan, 1.]), np.array([np.inf, 1.]), np.array([-1, 1])):
            with self.assertRaises(ValueError):
                popularity_keys(counts, "cpu")
        with patch("experiments.dominance_margins.diagnose.popularity",
                   return_value=(None, np.array([[np.nan, 1.]]))):
            with self.assertRaises(ValueError):
                popularity_keys(np.array([1, 2]), "cpu")

    def test_nonfinite_target_fails_before_quantization(self):
        with patch("experiments.dominance_margins.diagnose.semantic_scores",
                   return_value=({}, torch.tensor([[float("nan")]]), torch.tensor([[0.]]))):
            with self.assertRaises(ValueError):
                evaluate_batch(torch.ones((1, 1, 2)), torch.ones((1, 1), dtype=torch.bool),
                               torch.ones((1, 2)), torch.tensor([0]), torch.tensor([1]), 1)


if __name__ == "__main__":
    unittest.main()
