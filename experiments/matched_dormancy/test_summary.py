"""Synthetic checks for whole-pair binary-difference accounting."""
import unittest

import numpy as np

from check_summary import paired_summary


class PairSummaryTest(unittest.TestCase):
    def test_all_long_only(self):
        delta, ci = paired_summary(5, 5, 0)
        self.assertEqual(delta, 100)
        np.testing.assert_array_equal(ci, [100, 100])

    def test_all_concordant(self):
        delta, ci = paired_summary(20, 0, 0)
        self.assertEqual(delta, 0)
        np.testing.assert_array_equal(ci, [0, 0])

    def test_discordant_net_and_invalid_counts(self):
        self.assertEqual(paired_summary(10, 5, 1)[0], 40)
        with self.assertRaises(ValueError):
            paired_summary(3, 2, 2)


if __name__ == "__main__":
    unittest.main()
