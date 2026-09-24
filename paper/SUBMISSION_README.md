# WSDM 2027 Short Paper Source

Compile with:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error \
  wsdm2027_target_reachability_short.tex
```

The source uses the ACM `sigconf,anonymous,review` format. The included PDF is
the compiled anonymous manuscript.

## Fixed Diagnostic Checks

Equal CDP fusion has Hit@10 .019580/.018110/.016869 in May/July/September.
All five fixed positive CDP weight settings have zero blocked hits. The
certificate extends to every fusion strictly increasing in each coordinate;
merely nondecreasing functions can tie dominators and depend on tie-breaking.
The external scorer uses a maximum history-item similarity absent from CDP.

September sensitivity uses the same 19,444 users, 40,860 candidates, targets,
inclusive duplicate-retaining last-50 histories, and score/tie conventions.
The second external scorer replaces maximum cosine with the mean of the top
min(3, history length) history-item cosine similarities, keeping weights .5/.5.

| Encoder | Sigma | Blocked | Max-sim hit capture | Top3 hit capture |
| --- | ---: | ---: | ---: | ---: |
| MiniLM | .125 | 91.20% | 100.00% | 100.00% |
| MiniLM | .25 | 92.96% | 98.81% | 99.59% |
| MiniLM | .5 | 93.30% | 98.81% | 99.59% |
| BGE-small-en-v1.5 | .25 | 93.33% | 99.16% | 99.58% |

Overall Hit@10 for max-sim/top3 is .012960/.012395 with MiniLM and
.012292/.012137 with BGE. These are fixed robustness checks, not scorer or
encoder selection. BGE uses the exact same 13-field text serialization,
384-dimensional normalized vectors, no prefix, and a 512-token maximum.
Its pinned revision is `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.
Between encoders, 332 targets become reachable and 403 become blocked;
965 remain reachable and 17,744 remain blocked. The population-level pattern
persists, while reachable membership is representation-specific.

## Matched Experiment

- Task: first raw source-row purchase on a return day after a gap of at
  least 365 days, retained when the target belongs to the mapped catalog and
  the gap-start date contains a mapped purchase. Evaluation histories retain duplicates and source order,
  include the gap-start event, and use the most recent 50 events.
- Candidate catalogs: mapped articles purchased in [2020-02-01, 2020-05-01),
  [2020-04-01, 2020-07-01), and [2020-06-03, 2020-09-01): 90 / 91 / 90 days;
  sizes 39,260 / 37,834 / 40,860. Return-date intervals have the same start
  and end dates but include both endpoints.
- Evaluation users: 18,437 / 27,774 / 19,444. September excludes all users
  appearing in either May/July checkpoint-selection cohort.
- Item input: normalized 384-dimensional MiniLM embeddings of 13 product
  text/categorical fields. Frozen centroid and density coordinates
  use these embeddings; density bandwidth is 0.25.
- External matched scorer in Tables 1--3 and Figure 2:
  `0.5 * max_history_cosine + 0.5 * count / max_catalog_count`.
  This is maximum similarity to a past item, not a tuned blend or the GRU user
  score. Popularity, candidate catalogs, and history limits stay fixed when
  item geometry changes. The certificate uses log-scaled purchase count;
  it induces the same popularity order.
- Score comparisons and dominance coordinates are rounded at precision
  1e-6. Full-catalog rank ties use ascending catalog index (article-ID order).
  Coordinate ties are weak comparisons with at least one strictly greater
  coordinate required for dominance. The mathematical certificate applies
  to the declared coordinates and strictly increasing, positive-weight fusion.

## Fixed Projection Training

The three GRU4Rec-SBERT checkpoints use seeds 42, 43, and 44. Each learns a
shared item projection from 384 to 128 dimensions, followed by LayerNorm and
L2 normalization. Sequence training uses one GRU layer, dropout 0.2, and
normalized user-item logits at temperature 0.1.

Training examples are next-item prefixes drawn from ordered histories through
each user's gap-start event (`t <= g`) in the May/July calibration cohorts;
duplicates are retained. At most four examples per user are retained. The 10%
validation split uses a deterministic hash of the user ID, keeping users
disjoint: 28,518 training users / 86,117 examples and 3,195 validation users /
9,704 examples. Return targets and
September outcomes are excluded from training and checkpoint selection.

Loss: in-batch cross-entropy, with other unique target items in the minibatch
as negatives and the first occurrence retained for duplicate target items.
Optimizer: AdamW, learning rate 0.001, weight decay 0.0001, batch size 256,
gradient-norm clipping 5. Maximum 100 epochs, patience 10. Checkpoint selection
uses NDCG@10, then Hit@10, then mean rank against 1,000 fixed uniformly sampled
negative items; exact ties retain the earliest epoch. These validation
candidates are separate from the full-catalog paper evaluation.

The saved item projection is applied to both catalog and inclusive-history
embeddings. It is a fixed geometry intervention, not retraining on the
inclusive evaluation cohorts.

## Four-Way Gain Accounting

At K=10, B means at least ten C/D/P dominators and R means fewer than ten.
Group labels indicate frozen-to-learned status. For each seed, compute gained
minus lost hits within each group, divide by all users in that window, and
average across the three seeds. The four contributions exhaust the overall
matched Hit@10 change, in percentage points:

| Window | B->B | B->R | R->B | R->R | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| May | +0.012656 | +0.175372 | -0.007232 | -0.094014 | +0.086782 |
| July | +0.013202 | +0.205228 | -0.003600 | +0.045606 | +0.260435 |
| September | 0.000000 | +0.200576 | -0.005143 | +0.541727 | +0.737160 |

Figure 2 intervals resample users after seed averaging, with 2,000 resamples.
Counts are seed means, not distinct users pooled
across seeds. Group contributions describe where the fixed representation
intervention benefits retrieval; unchanged group membership does not imply
unchanged candidate order. The external kNN scorer is outside the certified
additive family, so blocked groups can contain hits.

In September, all three seeds improve Hit@10 (+0.735 / +0.766 / +0.710
percentage points), and R->R contributes more than B->R in each seed.

## Matched Dormancy Comparison

Compare >=365-day with 1--30-day returns under the frozen geometry, pairing
users one-to-one within window by capped mapped-history length (at most 50),
target catalog purchase count, and return week. Matching precedes blockage
evaluation. The primary pairing seed is 20260912; 20260913/14 are sensitivity
pairings, not independent replications. September controls exclude the union
of selected May/July control users across these seeds.

| Window | Pairs | Dormant coverage | Long blocked | Short blocked | Difference (pp) | Paired 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| May | 4,762 | 25.83% | 90.82% | 76.02% | +14.80 | [13.57,16.04] |
| July | 6,816 | 24.54% | 91.31% | 78.65% | +12.66 | [11.69,13.64] |
| September | 3,786 | 19.47% | 93.24% | 83.04% | +10.20 | [9.03,11.44] |

Intervals use 2,000 whole-pair bootstrap draws, conditional on the selected
pairs and fixed catalog. These are associations within matched returns;
they do not estimate a causal inactivity effect or outcomes for unmatched users.

## Popularity-Conditioned Comparison

Within each reporting window, group targets by exact catalog purchase count.
Keep strata with both blocked and reachable targets and average reachable-minus-
blocked Hit@10 differences with weights `n_R*n_B/(n_R+n_B)`. Common support is
42.95% / 43.77% / 37.43% of users; weighted differences are +5.921 / +5.831 /
+3.667 percentage points. Exact target-article strata are the fixed sensitivity
analysis, not an alternative selected after seeing the outcome.

Significance uses 9,999 fixed-margin within-stratum hypergeometric draws,
absolute-statistic two-sided tails, and plus-one Monte Carlo correction
(seed 20260909); each reported p is below .001. This is a retrospective
conditional association on common support, not a causal or population-wide
effect. The optional descriptive bootstrap is not used as a calibrated CI.

This source ZIP contains no raw transactions, user-level outputs, embeddings,
or model checkpoints. The anonymous code artifact is linked in the manuscript.
