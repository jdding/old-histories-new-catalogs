# Time protocols and scoring rules

The three arms share the same return targets. `window` uses the completed catalog and counts. `prior_pop` changes the counts to those observed strictly before each return day. `prior_seen` also restricts candidates to items already purchased. Unavailable targets contribute a miss to full-cohort retrieval and have no certificate label.

To recompute Table 1 from a rebuilt cohort, follow the [H&M commands](../../ARTIFACT_QUICKSTART.md). [prepare_time.py](prepare_time.py) checks that the daily purchases add up to the completed-window counts. [frozen_profiles.py](frozen_profiles.py) uses the same scorer as [evaluate.py](evaluate.py), including the September user exclusion.

The archived summaries preserve the original source hashes. The field `reference_admission_pass` records exact agreement of blocked labels, hits and hit ranks with the reference run. When recomputing results, use summaries and per-user files from the same run of the current evaluator.

For the learned analysis, [analyze.py](analyze.py) verifies the input files, averages the three checkpoints per user and draws 2,000 paired-user bootstrap samples. [analysis_complete.json](results/analysis_complete.json) records both scoring rules, all three arms and the per-seed transition counts. To check Figure 2b with the aggregate data alone, run `python scripts/paper_results.py` from the repository root.
