"""Check the reported direct sequence baseline, including its denominator."""
import unittest

from paper_results import direct_gru


class DirectGRUTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(catalog_size=40860, excluded_users=11067,
                        hits_by_seed={"42": 112, "43": 106, "44": 117},
                        mean_hit10=335/(3*19444))

    def test_three_checkpoints(self):
        self.assertEqual(f"{direct_gru(19444, self.row):.3%}", "0.574%")

    def test_unfiltered_window(self):
        with self.assertRaises(ValueError):
            direct_gru(30511, self.row)

    def test_missing_seed(self):
        self.row["hits_by_seed"].pop("43")
        with self.assertRaises(ValueError):
            direct_gru(19444, self.row)

    def test_hit_count_mismatch(self):
        self.row["hits_by_seed"]["44"] += 1
        with self.assertRaises(ValueError):
            direct_gru(19444, self.row)
