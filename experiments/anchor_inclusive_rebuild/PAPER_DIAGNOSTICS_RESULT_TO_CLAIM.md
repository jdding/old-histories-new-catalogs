# AIR-01 Paper Diagnostics

Date: 2026-08-13

Status: complete, anchor-inclusive artifacts only.

## Decision

The refreshed data strengthen the target-reachability interpretation. High
dominance is not created by the newly admitted cohort, exact repeats remain
rare, and user-level changes in dominance track changes in full-catalog rank.
These analyses support a diagnostic contribution; they do not authorize a new
method claim.

## Main results

- Frozen `CDP>=10` differs by less than 0.4 percentage points between
  strict-retained and newly admitted users within each reported window:
  92.26% vs 91.93% (May), 92.65% vs 92.71% (July), and 92.95% vs 92.98%
  (selection-disjoint September).
- Exact target repeats under `t<=g_u` are 0.380%, 0.392%, and 0.442%.
- Across all nine window--seed pairs, the Spearman correlation between log
  dominator reduction and normalized rank response is 0.642--0.687.
- Targets that cross from `CDP>=10` to `CDP<10` gain 4.04--5.22 Hit@10
  percentage points. Targets that remain dominated gain 0.000--0.024 points.
- The selected kNN--MeanPool difference is positive in May, smaller in July,
  and indistinguishable from zero with a negative point estimate on
  selection-disjoint September. This supports a changing scorer order rather
  than a stable winner.

## Claim boundary

- Supported: reachability is stable across protocol-defined cohort components.
- Supported: moving the reachability boundary identifies where the fixed
  learned representation gains top-10 hits.
- Supported: exact repurchase does not explain the aggregate pattern.
- Not supported: dominance reduction is a causal mediator of representation
  learning.
- Not supported: the fixed GRU checkpoints are protocol-matched baselines.
- Not supported: a new recommendation method or a general neural-model result.

## Evidence

- `results/remote_20260813/results/paper_diagnostics.json`
- `analyze_paper_diagnostics.py`
- AIR-01 frozen and learned per-user receipts in the same result directory.
