# Old Histories, New Catalogs

Anonymous reviewer artifact for the WSDM 2027 short paper **Old Histories,
New Catalogs: Diagnosing Target Reachability in Dormant Recommendation**.

Anonymous project page:
https://anonymous.4open.science/r/old-histories-new-catalogs-EB20/

A dormant user returns with an old purchase history, while the target is the
first item bought from a later catalog. This repository supports a diagnostic
question: can the available evidence place that target within reach of the top
ten before scorer tuning begins?

For strictly coordinate-increasing fusion over centroid similarity,
density-based history similarity, and popularity, the paper gives an exact coordinatewise dominance
certificate. Across three full-catalog H&M windows, 92.05--92.96% of targets
are blocked, while the reachable minority contains 97.92--99.38% of observed
kNN--popularity hits. Within exactly matched returns, blockage after gaps of
at least 365 days exceeds that after 1--30-day gaps by 10.20--14.80 percentage
points; matched coverage is 19.47--25.83% of dormant users.
Within-family positive fusion produces no blocked hits in any of five fixed
weight settings. A fixed September sensitivity check retains the population
pattern across three density bandwidths, a second encoder, and a second
external scorer, while individual reachability labels vary by encoder.
Protocol-matched learned geometry lowers blockage by
2.28--2.67 percentage points. In selection-disjoint September, it improves
Hit@10 by 0.737 percentage points through both newly reachable targets and better ranking
among targets that remain reachable.

## Contents

- `paper/`: anonymous PDF, LaTeX source, figures, source tables, and claim map.
- `experiments/anchor_inclusive_rebuild/`: frozen reachability and diagnostic
  implementation with synthetic unit tests.
- `experiments/anchor_inclusive_neural_retrain_20260912/`: protocol-matched
  projection training, full-catalog evaluation, analysis, and compact results.
- `experiments/matched_dormancy/`: matched-comparison aggregates, paired
  interval reconstruction, and synthetic tests.
- `experiments/review_robustness_20260923/`: fixed September scorer,
  bandwidth, and encoder checks, including synthetic tests and aggregate results.
- `artifacts/wsdm2027_short_submission.zip`: verified minimal paper-source ZIP.
- `ARTIFACT_QUICKSTART.md`: setup, checks, expected output, and data boundary.

Raw transactions, user-level arrays, text embeddings, and model checkpoints
are omitted for licensing, privacy, and repository-size reasons. The compact
JSON files retain the paper-facing geometry and matched comparison values
and intervals; the unit tests use synthetic data only.

## Quick Check

```bash
python3 -m unittest discover experiments/anchor_inclusive_rebuild -p 'test_*.py'
python3 -m unittest discover experiments/anchor_inclusive_neural_retrain_20260912 -p 'test_*.py'
python3 experiments/matched_dormancy/check_summary.py
python3 -m unittest discover experiments/matched_dormancy -p 'test_*.py'
python3 -m unittest discover experiments/review_robustness_20260923 -p 'test_*.py'

cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error \
  wsdm2027_target_reachability_short.tex
```

See `ARTIFACT_QUICKSTART.md` for expected output and the full-catalog replay
inputs required to reproduce the retained aggregate results.
