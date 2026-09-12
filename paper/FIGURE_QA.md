# Figure and Table Checks

Date: 2026-09-12
Status: PASS_LOCAL_RENDERED_CHECKS

- Figure 1 is on page 2. Continuous steps 1--5 connect the certificate to
  the full-cohort population partition. Step 5 is generated from
  `figures/source_data/fig1_population_partition.csv`.
- Figure 2 and Table 2 are on page 3, right column. All four transition
  contributions and their intervals are visible. Their source rows are in
  `figures/source_data/fig2_transition_contributions.csv` and
  `figures/source_data/fig2_target_reachability_intervention.csv`.
- Table 1 is on page 3, left column; Table 3 is on page 4, left column.
  All three table bodies share one font definition. Table 3 explicitly uses
  frozen geometry, while Table 2 labels frozen/learned rows separately.
- The three figure assets and all numerical table rows are unchanged by the
  current wording revision. No labels overlap or are clipped in the final PDF.
- The body and conclusion end on page 4. Ethics and references follow
  naturally, with references continuing on page 5. Fonts are embedded and
  the compile has no overfull boxes or unresolved citations/references.

The compile receipt binds the source and PDF. This is a display and source-data
check, not a new full-catalog inference run.
