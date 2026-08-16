# WSDM 2027 Short Formula QA

Date: 2026-08-14

Status: `PASS`

## Coverage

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
