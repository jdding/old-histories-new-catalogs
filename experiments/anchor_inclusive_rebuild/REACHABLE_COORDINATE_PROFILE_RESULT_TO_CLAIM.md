# Reachable Coordinate Profile: Result to Claim

Date: 2026-08-14

## Decision

`COMPLETE_DESCRIPTIVE_GO`

## Contract

- Population: CDP-reachable targets under the ordered, duplicate-retaining
  `t_dat <= g_u` protocol.
- Outcome: Hit@10 from the matched frozen-rich kNN+Pop scorer.
- Analysis: target-coordinate AUC with 2,000 stratified bootstrap resamples
  (seed `20260814`).
- September scope: users disjoint from the May/July selection cohorts.

## Result

Across May, July, and selection-disjoint September, target popularity predicts
Hit@10 with AUC 0.939--0.944. Centroid and density coordinates have AUC
0.315--0.361, and their medians are higher for misses than for hits. Reachable
misses are therefore not uniformly weak in the semantic coordinates; under the
matched scorer, they receive less popularity support.

## Supported Claim

After evidence-order failures are removed, the remaining misses form a
structured scoring population. This identifies a concrete question for fusion
or user modeling without claiming that popularity is causal, that the current
blend is optimal, or that a particular replacement method has been established.

## Provenance

- Script: `analyze_reachable_coordinate_profile.py`
- Result: `results/remote_20260813/results/reachable_coordinate_profile.json`
- Script SHA-256: `15ddabf2e8aaef166c07384dc6fcb5764fe187d59ba964d927ffb50dcab8a6e4`
- Result SHA-256: `8c296f36fac4524baa6a126c671d5cd3c2ad341658879b38961ff86f2fd9ea9f`
