# WSDM 2027 Short Formula QA

Date: 2026-09-12

Status: `PASS`

## Coverage

- September 12 submission correction: Figure 1's malformed centroid expression
  is replaced by `C(u,z)`. Its cosine-of-mean body definition, the density
  equation and the certificate equation are unchanged. The revised schematic
  is separately checked in `.aris/submission_fixes_20260912/ISSUE3_RECHECK.json`.
- September 12 clarification: the dominance relation and exact positive
  fusion guarantee both use coordinates rounded to `1e-6`. Rounded dominance
  need not imply dominance of unrounded coordinates; the text now makes the
  common domain explicit. This closes the independent review finding in
  `../../experiments/dormancy_matched_control_20260912/INDEPENDENT_RESULT_VERIFICATION.md`.
- This update checks the definition and rendered equations, not a new
  independent proof or a complete numerical rerun of the original experiment.
- The unnumbered history display defines the observable anchor-inclusive
  boundary. It is not referenced later and therefore does not need a number.
- Centroid similarity is defined inline over the most recent 50 history
  embeddings.
- Equation (1) defines the anchor-density coordinate used by the certificate.
- Ranking popularity `p_T` is max-scaled purchase count. Reachability popularity
  `P_T` is log-normalized purchase count. The text states that both preserve the
  same candidate order; the blend correctly uses `p_T` and dominance uses `P_T`.
- The positive monotone score family is defined inline. Equation (2) keeps only
  the central one-line reachability implication and is referenced immediately.

## Layout

- Equation (1) needs display treatment because the Gaussian density definition
  is not readable inline; it fits one column without overflow.
- Equation (2) no longer uses a two-line aligned block. The one-line implication
  is visually central and leaves the score-family definition in prose.
- No additional displayed formula is needed for the dominator count: the text
  defines the three coordinate inequalities, the strictness condition, the
  catalog scope, and `d(y)` as their count.
- Final compilation has no overfull formula or unresolved equation reference.
