# AIR-01 Result-to-Claim Decision

Date: 2026-08-13

Status: full remote CPU run complete; local artifact, reanalysis, and
independent result audits pass.

## Decision

The registered verdict is `HEADROOM_CONFIRMED_MATCHED_RETRAIN_WARRANTED`.
Replacing `t < g_u` with the fully observed `t <= g_u` history does not remove
the measured bottleneck. It enlarges the valid cohorts and preserves a stable,
high target-reachability barrier. A separately registered anchor-inclusive
representation-training gate is therefore warranted.

This result does **not** restore KDE as the paper's method. Validation-selected
KDE+Pop improves over popularity, but it is not the strongest zero-training
scorer: kNN+Pop leads May and July, while MeanPool+Pop is marginally highest on
selection-disjoint September. KDE remains a useful audited baseline.

## Primary Evidence

| Window | Evaluation users | Frozen `CDP>=10` | Reachable targets | Misses within reachable | Frozen matched Hit@10 | Learned-geometry Hit@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020-05 | 18,437 | 92.05% | 7.95% | 74.33% | 2.083% | 2.238% |
| 2020-07 | 27,774 | 92.68% | 7.32% | 76.53% | 1.728% | 1.986% |
| 2020-09 disjoint | 19,444 | 92.96% | 7.04% | 81.80% | 1.296% | 1.953% |

The reachable set captures 97.92%, 99.38%, and 98.81% of observed frozen
hits. The certificate therefore remains informative after correcting the
history boundary, while the high miss rate inside that set identifies
additional ranking headroom.

On selection-disjoint September, fixed GRU geometry improves matched Hit@10 by
`0.00657` (95% paired bootstrap CI `[0.00516, 0.00801]`) and NDCG@10 by
`0.00335` (`[0.00269, 0.00402]`). It reduces `CDP>=10` by `0.0221`
(`[-0.0251, -0.0190]`). May Hit@10 includes zero in its interval, but May
NDCG@10 and both July metrics are positive; dominance falls in all windows.

The bootstrap samples users after each user's outcomes are averaged across the
three fixed seeds. Its intervals therefore describe user/cohort uncertainty
conditional on these checkpoints, not uncertainty across training runs,
windows, or datasets.

## Claim Boundary

- Supported: the corrected protocol retains stable representation and
  retrieval headroom.
- Supported: an existing learned item projection is a positive intervention
  probe on the corrected cohort.
- Supported: matched anchor-inclusive retraining is worth a new frozen gate.
- Not supported: the fixed checkpoint is a fair paper-facing learned baseline;
  it was trained under the old strict-history calibration contract.
- Not supported: KDE is the best aggregation mechanism or a sufficient method
  contribution.
- Not supported: the current ECIR/WSDM manuscript can be patched with these
  numbers. Its protocol-dependent evidence must be rebuilt coherently.

## Next Gate

Register a matched anchor-inclusive training gate before touching manuscript
claims. Train/validate on `t <= g_u` calibration histories, keep September
excluded from model and hyperparameter selection, and compare direct sequence
ranking plus representation-matched kNN+Pop against the frozen rich space. The
fixed-checkpoint AIR-01 result is the authorization signal, not the final
baseline.

## Evidence

- `prepared_v2/manifest.json`
- `results/remote_20260813/results/frozen_summary.json`
- `results/remote_20260813/results/learned_summary.json`
- `results/remote_20260813/results/headroom_decision.json`
- `results/remote_20260813/LOCAL_RESULT_MANIFEST.sha256`
- `EXPERIMENT_CODE_REVIEW.json`
