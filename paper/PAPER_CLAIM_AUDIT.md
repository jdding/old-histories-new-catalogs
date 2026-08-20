# WSDM 2027 Short Paper Claim Audit

Date: 2026-08-20

Verdict: `DETERMINISTIC_PASS`

## Checked claims

- Frozen and learned blocked rates, hit capture, reachable miss, confidence
  intervals, cutoff sensitivity, cohort-component sensitivity, and exact
  repeat rates agree with the rebuilt decision and diagnostics artifacts.
- The reachable-set coordinate profile agrees with
  `reachable_coordinate_profile.json`: popularity AUC is 0.939--0.944 and
  centroid/density AUC is 0.315--0.361 for matched frozen-rich kNN+Pop hits.
- The representation experiment is described as a fixed item-order
  intervention trained under the former strict cohorts, not protocol-matched
  retraining or a broad neural baseline comparison.
- The exact certificate is limited to positive-weight monotone fusion of the
  measured centroid, anchor-density, and popularity coordinates.
- The rewritten abstract, contribution list, and table captions preserve the
  same numeric ranges, scorer-family boundary, and intervention scope.
- The user-level response is described as an association, not causal
  mediation.
- The exactly-one-distinct-item, coordinate/cutoff, and as-of-return checks
  agree with their reviewer-sensitivity and temporal-validity artifacts. The
  as-of-return candidate set remains a purchase-event proxy, not inventory.

## Residual scientific risks

1. External validity is limited to one public fashion purchase log and three
   overlapping calendar windows.
2. Purchase-derived candidate sets cannot reconstruct user-time inventory.
3. The fixed learned checkpoints validate sensitivity to item order but do not
   establish a new method.
4. A reviewer may value the exact diagnostic less than a new recommender, even
   in the short-paper track.

No additional experiment is required to support the current short-paper
claims. A new dataset or protocol-matched retraining would constitute a new
scope decision rather than completion of this manuscript.
