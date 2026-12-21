# When are popularity and catalog membership measured?

All three protocols start with the same returning shoppers. A purchase outside the candidate set counts as a miss in full-cohort retrieval. Only in-catalog targets receive a reachability label.

| Protocol | Popularity counts | Candidate items |
| --- | --- | --- |
| `window` | Entire window | Entire window |
| `prior_pop` | Before the return day | Entire window |
| `prior_seen` | Before the return day | Purchased before the return day in the window |

## Frozen and learned scores

The [frozen stage](../../REPRODUCING.md#rebuild-cohorts-and-frozen-scores-from-hm) generates the profiles for Table 1. [prepare_time.py](prepare_time.py) verifies that daily counts sum to the completed-window totals. [frozen_profiles.py](frozen_profiles.py) and [evaluate.py](evaluate.py) share the scoring rules and September exclusion.

After the [learned stage](../anchor_inclusive_neural_retrain_20260912/README.md), run `bash scripts/reproduce.sh temporal` on CUDA. [analyze.py](analyze.py) averages three checkpoints per shopper and draws 2,000 paired-user bootstrap samples. The resulting file is `outputs/hm/time_results/analysis.json`. Use model outputs and per-user files from the same run.

## Reading the included results

[The aggregate analysis](results/analysis_complete.json) contains the two scorers, three protocols and per-seed transition counts. Run `python3 scripts/paper_results.py` to reproduce Figure 2b contributions from these counts. The [frozen](results/frozen_summary.json) and [learned](results/learned_summary.json) summaries record the original input hashes and the numbers of discrepancies in blocked labels, hits and hit ranks. All three counts must be zero for a successful replay.
