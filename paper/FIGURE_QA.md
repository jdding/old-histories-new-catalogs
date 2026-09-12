# WSDM 2027 Short Figure and Table QA

Date: 2026-09-12

Status: `PASS_POST_FIX`

Latest source-bound check: `.aris/submission_fixes_20260912/ISSUE3_RECHECK.json`.
This supersedes the earlier centroid-label and Table 2 emphasis assertions;
it is not a full submission gate or a migration of the legacy QA schema.

## Figure 1

- Step 5 replaces the A/B presentation, using a matching navy numbered badge
  and light/medium/dark blue categories. Its three full-cohort stacked bars have blocked
  targets including any external hits, followed by reachable misses and hits.
  Hit-capture labels have all external hits as their denominator. Exact integer
  counts independently match Table 1. The step's 29 measured text/bar boxes
  have no geometry findings. `figures/FIG1_PANEL_DELIVERY.json` passes.
  This automated gate covers step 5, not a retroactive regeneration
  or numerical re-audit of the unchanged legacy assets.
- Role: show the complete diagnostic computation from an old history and
  current catalog to the coordinatewise top-K reachability certificate.
- Image 2 revisions replaced the earlier outcome branches with the actual
  coordinate construction, full-catalog matrix, dominance mask, and dominator
  count. The final revision places the count below the mask and reduces the
  certificate formula so that the computation remains the visual focus. The
  certificate panel now defines the generic positive monotone scorer before
  stating the ranking implication.
- Uses two-column width at the top of page 2. The LaTeX include trims only
  external whitespace; no panel content is clipped.
- All labels remain inside their panels, arrows do not cross, the target stays
  inside the current catalog, and the dormant gap contains no observed events.
- The 1,942-pixel source provides approximately 277 dpi at final paper width.
- The centroid block now displays `C(u,z)`, matching the coordinate-only D/P
  blocks. The full correct formula remains in the body. A built-in image edit
  preserved the canvas and visually checked diagram semantics; nonlocal raster
  differences mean pixel identity is not claimed. Prompt and hashes are in
  `.aris/submission_fixes_20260912/REVISION_SCOPE.md`.
- Historical Image 2 review score: `9/10`; not a score assigned to this revision.
- Asset SHA-256:
  `b09399068fae1b1bcf8cc39fea37b1e340296a13c77c76a6fd7ded0694f685a7`

## Figure 2

- Role: connect a representation intervention to both certificate movement
  and the observed top-10 response.
- Panel (a) reports frozen/learned blocked shares from the matched intervention
  table; panel (b) reports all four reachability-transition contributions to
  full-cohort Hit@10 change after seed averaging, with paired-user intervals.
- Image 2 supplied the visual hierarchy, but its raster point locations failed
  numerical QA. The paper asset is therefore a deterministic vector rendering
  of the exact source CSV values.
- Panel (a) labels each blocked-share change; panel (b) uses separate markers
  and colors for all four groups and a legend above the plotting area.
  The zero baseline, negative contributions, and all confidence intervals are
  retained. Labels, markers, and caption remain
  legible at one-column width with no overlap or clipping.
- Protocol-matched values are -2.28/-2.67/-2.67 pp blockage change.
  Newly reachable contributions are +.175/+.205/+.201 pp, and the
  persistently reachable September contribution is +.542 pp.
- Asset SHA-256:
  `dc66da754eaccc2e5fb4b835cfdb08fddd7eac2a29b620890caddfd340165dc5`

## Tables

- All three tables remain single-column and fill the available width.
- All three use `\small` type with modest row spacing; no table relies on
  `\footnotesize` to fit.
- Table 2 uses six columns and explicit Frozen/Learned rows. `Delta Hit` and
  its 95% confidence interval remain separate, and every heading stays on one
  line.
- Table 1 opens the left column of page 3. Table 2 and Figure 2 form the page 3
  right-column intervention group. Table 3 opens the left column of page 4.
- July and September deltas use math-aware emphasis because their Hit@10
  intervals exclude zero; May remains regular. All three remain 7.9701 PDF pt.
- Captions define the displayed quantities; detailed cohort definitions stay
  in the text.

## Page-Level QA

- The counted scientific body and conclusion occupy pages 1--4.
- Ethical Considerations and references naturally follow the conclusion on
  page 4; references continue onto page 5 with balanced columns. Neither counts
  toward the body limit. The area after the conclusion reserves 0.118 body page.
- The final log has no overfull boxes, undefined citations, or undefined
  references.
- Figure 1 provenance:
  `figures/ai_generated/`
- Figure 2 generator:
  `figures/generate_short_figures.py`
- Figure 2 source tables:
  `figures/source_data/fig2_target_reachability_intervention.csv` and
  `figures/source_data/fig2_transition_contributions.csv`

The prior two-group strict-checkpoint source table is archived under
`figures/history/strict_checkpoint_20260814/` and is not an active generator
input. The active Figure 2 source is derived from the protocol-matched
retraining; its four contributions sum to each current Table 2 delta.
