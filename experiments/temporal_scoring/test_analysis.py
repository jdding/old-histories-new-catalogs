import unittest

import numpy as np

from analyze import learned_gain, paired_time, profile


def receipt(dom, rank, present):
    return {"user_ids": np.array(["a", "b", "c", "d"]), "target_indices": np.arange(4),
            "catalog_articles": np.arange(24), "dominators": np.array(dom),
            "ranks": np.repeat(np.array(rank)[:, None], 2, axis=1),
            "target_present": np.array(present), "candidate_n": np.full(4, 24),
            "zero_count": np.zeros(4, bool)}


class AnalysisTests(unittest.TestCase):
    def test_unavailable_targets_stay_in_gain_denominator(self):
        base = receipt([12, 0, 12, -1], [11, 11, 11, 25], [True, True, True, False])
        learned = receipt([0, 0, 12, -1], [1, 1, 11, 25], [True, True, True, False])
        result = learned_gain(base, [learned, learned, learned], 0, 123)
        self.assertEqual(result["mean_hit10_delta_pp"], 50.)
        self.assertEqual(result["unavailable_targets_n"], 1)
        self.assertEqual(result["groups"]["B->R"]["contribution_pp"], 25.)
        self.assertEqual(result["groups"]["R->R"]["contribution_pp"], 25.)
        self.assertEqual(sum(r["contribution_pp"] for r in result["groups"].values()), 50.)
        self.assertEqual(profile(learned, 1)["hit10_full_cohort"], .5)
        self.assertEqual(result["blocked_difference_full_cohort_pp"], -25.)
        self.assertAlmostEqual(result["blocked_difference_eligible_pp"], -100 / 3)
        self.assertEqual(result["blocked_difference_eligible_ci95_pp"], [-100., 0.])

    def test_availability_comparison_uses_same_eligible_subset(self):
        base = receipt([12, 0, 12, 0], [11, 1, 11, 11], [True, True, True, True])
        arm = receipt([12, 0, 12, -1], [11, 1, 11, 25], [True, True, True, False])
        result = paired_time(base, arm, 0, 321)
        self.assertEqual(result["eligible_pair_n"], 3)
        self.assertAlmostEqual(result["window_baseline_on_eligible"]["blocked_percent"], 200 / 3)
        self.assertEqual(result["eligible_mean_difference"], [0., 0., 0.])
        self.assertEqual(profile(arm, 0)["target_coverage_percent"], 75.)


if __name__ == "__main__":
    unittest.main()
