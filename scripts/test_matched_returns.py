import unittest
import numpy as np

from matched_returns import exact_pairs, match, measure, STARTS


class MatchingTest(unittest.TestCase):
    def test_common_support(self):
        long = {1: ["a", "b"], 2: ["c"]}
        short = {1: ["x"], 3: ["y"]}
        pairs = exact_pairs(long, short, 20260912)
        self.assertEqual(len(pairs), 1)
        self.assertIn(pairs[0][0], long[1])
        self.assertEqual(pairs[0][1], "x")

    def test_exclude_previous_controls_in_september(self):
        b = dict(catalog_articles=np.array([38]), counts=np.array([7]),
                 user_ids=np.array(["u"]), last50_history_offsets=np.array([0, 1]),
                 target_indices=np.array([0]), return_days=np.array([STARTS[2]]))
        c = {k: (38, STARTS[2], [1]) for k in ("old", "new")}
        pairs, _ = match(b, np.array([True]), c, 2, {"old"})
        for row in pairs.values():
            self.assertEqual(row, [("u", "new")])
        for row in measure(pairs, {"u": True, "new": False}).values():
            self.assertEqual(row["delta_pp"], 100.)
