# WSDM 2027 Short Paper Claim Audit

Date: 2026-09-12

Verdict: `PASS_MATCHED_PROTOCOL_AND_MATCHED_DORMANCY_OBSERVATION`

The current revision adds a conditional exact-matched comparison of >=365-day
and 1--30-day returns. All-window coverage and differences, September's 3,786
pairs and interval, and the three-seed contributor ordering were independently
reconstructed from saved outputs. Aggregate matched reconstruction is available
in `experiments/matched_dormancy/`; its claims apply to matched returns.

The frozen/learned profile scope, density similarity scale and popularity's
scoring role were checked against the manuscript definitions. Existing table
values, formulas, citations and figure assets remain unchanged.

The manuscript's learned-geometry results now use protocol-matched histories
through the gap-start event (`t <= g_u`), with duplicate events retained.
Training and validation users are disjoint; return targets and September
outcomes are excluded from training and checkpoint selection. Three seeds were
trained and evaluated against the same frozen full-catalog scorer.

## Verified Paper Claims

- Learned geometry reduces the blocked-target share by 2.28--2.67 percentage
  points in all three windows; every paired confidence interval excludes zero.
- Hit@10 changes by +0.087, +0.260, and +0.737 percentage points in May, July,
  and the selection-disjoint September cohort. The July and September intervals
  exclude zero; the May interval does not, as shown by the table emphasis.
- NDCG@10 rises from .0103 to .0117, .0085 to .0105, and .0066 to .0107.
- Four-way transition accounting exactly reconstructs each aggregate Hit@10
  change. In September, newly reachable targets contribute +0.201 points and
  persistently reachable targets +0.542 points; the latter is the larger
  positive contribution.
- Figure 2 source tables, Table 2, the abstract, Sections 4--5, and the
  conclusion use the same protocol-matched values and scope.

## Evidence

- Geometry values and seed-wise gain accounting:
  `../experiments/anchor_inclusive_neural_retrain_20260912/results/paper_results.json`
- Matched dormancy counts and paired intervals:
  `../experiments/matched_dormancy/matched_summary.json`
- Claim-to-result map: `CLAIM_SOURCE_LEDGER.json`.
- Current source/PDF compilation: `COMPILE_REPORT.json`.

## Residual Scope

The empirical evidence comes from one public fashion purchase log and three
overlapping calendar windows. Purchase-derived catalogs are an observation
proxy rather than user-time inventory. The learned projection is a controlled
geometry intervention supporting the diagnostic mechanism, not a claim of a
new recommender or broad neural superiority.
