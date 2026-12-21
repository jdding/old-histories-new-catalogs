# Frozen Reachability Pipeline

Use the [frozen stage](../../ARTIFACT_QUICKSTART.md#rebuild-cohorts-and-frozen-scores-from-hm) to build purchase histories, score the full catalog and count dominators. Each history ends with the last purchase date before the gap.

The [window summaries](results/frozen_reachability_summary.json) report results for frozen item vectors. The [five-setting comparison](results/grid.json) records the hit counts, their union and the gains and losses from selecting one setting on earlier windows.

The full run expects the public H&M transaction/article files and the mapped
384-dimensional item embedding matrix. Large inputs and user-level receipts
are not redistributed.
