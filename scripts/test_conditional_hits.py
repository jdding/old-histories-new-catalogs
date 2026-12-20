import unittest

import numpy as np

from conditional_hits import conditioned


class TestConditionalHits(unittest.TestCase):
    def compare(self, strata, reachable, hits):
        return conditioned(np.array(strata), np.array(reachable, bool), np.array(hits, bool),
                           np.random.default_rng(42), draws=20, permutations=19)

    def test_disjoint_groups(self):
        result = self.compare([1, 2], [1, 0], [1, 0])
        self.assertEqual(result["support_n"], 0)
        self.assertIsNone(result["weighted_rd_pp"])
        self.assertIsNone(result["permutation_p_two_sided"])

    def test_only_common_strata_enter_contrast(self):
        result = self.compare([1, 1, 2], [1, 0, 1], [1, 0, 0])
        self.assertEqual(result["weighted_rd_pp"], 100)
        self.assertEqual(result["support_n"], 2)
        self.assertEqual(result["permutation_p_two_sided"], 1)

    def test_overlap_weights(self):
        result = self.compare([1, 1, 2, 2, 2, 2], [1, 0, 1, 0, 1, 0], [1, 0, 0, 1, 0, 1])
        self.assertAlmostEqual(result["weighted_rd_pp"], -100 / 3)
