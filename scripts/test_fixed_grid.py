"""Small tests for direction, tie handling, grid selection and hit accounting."""
import unittest
import numpy as np
from paper_results import recovery_counts
from fixed_grid import choose_config, ranks_and_dom, coordinate_keys, report, pair_counts, same_article_pairs


class GridTest(unittest.TestCase):
    def test_recovery_counts_distinct_misses(self):
        hits = [2, 3, 4, 3, 1]
        self.assertEqual(recovery_counts(10, hits, 6), (2, 6))
        self.assertEqual(recovery_counts(4, hits, 4), (0, 0))
        for bad in (3, 11):
            with self.assertRaises(ValueError):
                recovery_counts(10, hits, bad)

    def test_strict_and_tied(self):
        keys = np.array([[3, 1, 1], [1, 1, 1], [1, 1, 1], [0, 1, 1]])
        ranks, dom = ranks_and_dom(keys, 2)
        self.assertEqual(dom, 1)
        np.testing.assert_array_equal(ranks, [3] * 5)

    def test_identical_items(self):
        keys, _ = coordinate_keys(np.array([[1., 0.]]), np.array([[1., 0.]] * 12),
                                  np.array([2] * 11 + [1]))
        ranks, dom = ranks_and_dom(keys, 11)
        self.assertEqual(dom, 11)
        np.testing.assert_array_equal(ranks, [12] * 5)

    def test_repeated_selection_users(self):
        ranks = np.array([[1, 20, 20, 20, 20]] * 2 + [[20, 1, 20, 20, 20]])
        choice, stats = choose_config(np.array([1, 1, 2]), ranks)
        self.assertEqual(stats["weighted_hit10"][:2], [.5, .5])
        self.assertEqual(choice, 1)

    def test_pair_weighting_and_ties(self):
        scores = np.array([1., 1., 0., 2., 3., 99.])
        hit = np.array([True, False, False, True, False, True])
        counts = np.array([5, 5, 5, 1, 1, 8])
        result = pair_counts(scores, hit, counts)
        self.assertEqual(result, dict(pairs=3, higher=1, tied=1, auc=0.5))
        self.assertEqual(pair_counts(scores, hit)["pairs"], 9)
        self.assertIsNone(pair_counts(scores, hit, np.arange(6))["auc"])

    def test_cross_shopper_pairs(self):
        users = np.arange(8)
        targets = np.array([7, 7, 7, 7, 9, 9, 11, 7])
        hit = np.array([True, False, True, False, True, False, True, False])
        reachable = users < 7
        # Two hits times two misses for item 7, plus one pair for item 9.
        # Item 11 can tie on count but has no same-item miss.
        self.assertEqual(same_article_pairs(users, targets, hit, reachable), 5)
        self.assertEqual(same_article_pairs(users, targets, hit, users < 0), 0)
        self.assertEqual(same_article_pairs(users, targets, hit, hit), 0)
        with self.assertRaises(ValueError):
            same_article_pairs(users, targets[1:], hit, reachable)
        users[2] = users[1]
        with self.assertRaises(ValueError):
            same_article_pairs(users, targets, hit, reachable)

    def test_coverage_and_disagreement(self):
        f = dict(subset_names=["CP", "DP", "CDP"], method_names=np.array(["popularity"]),
                 dominators=np.array([[10, 0, 0], [10, 10, 10], [0, 0, 0]]),
                 matched_knn_ranks=np.array([2, 1, 12]), ranks=np.array([[2], [1], [15]]))
        grid = np.full((3, 5), 12)
        grid[0, 2] = grid[2, 3] = 1
        dom = np.array([0, 10, 0])
        keep = np.ones(3, bool)
        row = report(f, keep, grid, dom, 3)
        self.assertEqual([row[x] for x in ("any_weight", "selected_hits", "lost", "gained")], [2, 1, 1, 1])
        self.assertEqual(row["CP"]["hits_added"], 1)
        self.assertEqual(row["through"]["common_hits"], 1)
        self.assertEqual(row["through"]["equal_hits"], 1)
        self.assertEqual(row["through"]["equal_outside"], 0)
        self.assertEqual(row["CP"]["grid_hits_added"], 1)
        grid[2, 2] = 2
        row = report(f, keep, grid, dom, 3)
        self.assertEqual(row["through"]["equal_outside"], 1)
        grid[1, 0] = 1
        with self.assertRaises(ValueError):
            report(f, keep, grid, dom, 3)
