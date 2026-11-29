import unittest

import pandas as pd

from build_item_mapping import core_articles
from encode_articles import RICH_FIELDS, serialized_text


class PreparationTests(unittest.TestCase):
    def test_repeated_purchases_and_cascading_deletions_across_chunks(self):
        events = pd.DataFrame([("a", 11), ("c", 8), ("a", 11), ("b", 8), ("b", 9)],
                              columns=["customer_id", "article_id"])
        self.assertEqual(core_articles([events[:2], events[2:]], minimum=2).tolist(), [11])

    def test_text_omits_missing_values_and_case_insensitive_duplicates(self):
        item = pd.Series({"prod_name": "  BLUE   shirt ", "product_type_name": "blue shirt",
                          "section_name": float("nan"), "detail_desc": " Linen  blend "})
        self.assertEqual(serialized_text(item, RICH_FIELDS), "product: BLUE shirt; description: Linen blend")
        with self.assertRaises(ValueError):
            serialized_text(pd.Series({"article_id": 1}), RICH_FIELDS)


if __name__ == "__main__":
    unittest.main()
