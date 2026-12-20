"""Small examples of return-day aggregation, ties and changes of evidence."""

import datetime
import hashlib
from pathlib import Path
import tempfile
import unittest
import numpy as np
from return_day import baskets, compare, fast, q, summarize
from fixed_grid import coordinate_keys


class ReturnDayTest(unittest.TestCase):
    def test_order_duplicates_end_date_and_missing_item(self):
        uid = "a" * 64
        log = "t_dat,customer_id,article_id,price,sales_channel_id\n"
        for date, item in [("06-03", 9), ("09-01", 9), ("09-01", 9), ("09-01", 3)]:
            log += f"2020-{date},{uid},{item},1,1\n"
        day = (datetime.date(2020, 9, 1) - datetime.date(2018, 1, 1)).days
        b = dict(
            user_ids=np.array([uid]),
            return_days=[day],
            counts=[1],
            catalog_articles=np.array([9]),
            target_indices=np.array([0]),
        )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "transactions.csv"
            p.write_bytes(log.encode())
            source = dict(
                transactions=str(p),
                extract_rows_per_pass=4,
                transactions_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            )
            a = baskets(b, np.array([0]), source)
            np.testing.assert_array_equal(a["events"], [3])
            np.testing.assert_array_equal(a["targets"], [0, -1])
            source["transactions_sha256"] = "wrong"
            with self.assertRaises(ValueError):
                baskets(b, np.array([0]), source)

    def test_different_evidence(self):
        c = np.array([1] * 10 + [0])
        p = np.ones(11, np.float32)
        m = np.array([0.0] * 10 + [1.0], np.float32)
        row = compare(c, c, q(p), m, p, [10])[0]
        self.assertEqual(row[:2].tolist(), [10, 0])
        self.assertEqual(row[7:9].tolist(), [1, 11])
        row = compare(1 - c, 1 - c, q(p), 1 - m, p, [10])[0]
        self.assertEqual(row[:2].tolist(), [0, 10])
        self.assertEqual(row[7:9].tolist(), [11, 1])

    def test_final_rounding_is_separate(self):
        m = np.array([0.0, 0.000001], np.float32)
        p = np.zeros(2, np.float32)
        keys = q(p)
        row = compare(keys, keys, keys, m, p, [0])[0]
        self.assertEqual(row[[1, 3, 5, 7]].tolist(), [1, 1, 0, 1])

    def test_batch_agrees_with_scalar_reference(self):
        cat = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], np.float32)
        history = cat[[0, 0, 1]]
        c, d, m = fast(history[None], cat)
        _, values = coordinate_keys(history, cat, np.arange(1, 4))
        np.testing.assert_allclose(c[0], values[:, 0], atol=1e-6)
        np.testing.assert_allclose(d[0], values[:, 1], atol=1e-6)
        np.testing.assert_array_equal(m[0], [1, 1, 0])

    def test_user_weighting_and_unavailable_denominator(self):
        a = dict(
            offsets=np.array([0, 1, 4]), targets=np.array([0, 1, 2, -1]), events=np.array([1, 3])
        )
        out = np.zeros((4, 10), dtype=int)
        out[0:2, 0:2] = 11
        out[0:2, 7:9] = 12
        out[2, 7:9] = 1
        out[3] = -1
        r = summarize(a, out)
        m = r["all_users"]["metrics"]
        self.assertEqual(r["reachable_elsewhere"], 1)
        self.assertEqual(r["eligible_items"]["n"], 3)
        self.assertEqual(m["share_blocked"]["pct"], 75.0)
        self.assertEqual(m["all_blocked"]["pct"], 50.0)
        self.assertEqual(m["any_knn"]["pct"], 50.0)
        self.assertAlmostEqual(m["recall_knn"]["pct"], 100 / 6)
