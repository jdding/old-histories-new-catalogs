# Reachability with frozen item vectors

The [frozen stage](../../REPRODUCING.md#rebuild-cohorts-and-frozen-scores-from-hm) builds purchase histories, scores the full catalog and counts dominators. Each history includes all mapped purchases on the last day before the gap. The similarity calculations use up to 50 recent items, including repeats.

| Analysis | Included data | Local output after running the stage |
| --- | --- | --- |
| Blockage and retrieval | [Window summaries](results/frozen_reachability_summary.json) | `outputs/hm/frozen_summary.json` |
| Coordinate AUC among reachable purchases | [Hit–miss pairs](results/reachable_pairs.csv) | `outputs/hm/reachable_pairs.csv` |
| Weight selection and popularity coverage | [Five settings](results/grid.json) | `outputs/grid.json` from the separate [grid stage](../../REPRODUCING.md#analyses-with-frozen-vectors) |

Use the same article mapping and 384-dimensional MiniLM embeddings for every stage. The [temporal profiles](../temporal_scoring/README.md) reuse this cohort to measure the effect of restricting purchase counts or catalog membership.
