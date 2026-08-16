# WSDM 2027 Short Figure and Table QA

Date: 2026-08-14

Status: `PASS`

## Figure 1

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
- Image 2 review score: `9/10`; helper verification: `PASS`.
- Asset SHA-256:
  `c1ceea0bb5ec906dff716f25fb0b412ab553658aed0955106f8e2b49f97969a6`

## Figure 2

- Role: connect a representation intervention to both certificate movement
  and the observed top-10 response.
- Panel (a) reports frozen/learned blocked shares from the matched intervention
  table; panel (b) reports all three fixed seeds for boundary crossers and
  targets that remain blocked.
- Image 2 supplied the visual hierarchy, but its raster point locations failed
  numerical QA. The paper asset is therefore a deterministic vector rendering
  of the exact source CSV values.
- Both panel titles are conclusion-led. Panel (a) labels each blocked-share
  change; panel (b) uses a wider x layout and an in-panel legend to avoid the
  previous crowding near the upper points. Labels, markers, and caption remain
  legible at one-column width with no overlap or clipping.
- Asset SHA-256:
  `c3455e2fffb9253c119d2f312ef3d5bd91b87af2170e6d6043b9af4ce196221a`

## Tables

- Both tables remain single-column and fill the available width.
- Both now use `\small` type with modest row spacing; no table relies on
  `\footnotesize` to fit.
- Table 2 uses five columns, with `Delta Hit` and its 95% confidence interval
  separated; every column heading stays on one line.
- Table 1 appears at the top of page 3. Table 2 follows its first protocol
  description in the upper half of page 3's right column. Section 5 continues
  naturally in the remaining space; Figure 2 opens page 4.
- Captions remain short; denominator and cohort definitions stay in the text.

## Page-Level QA

- The counted scientific body and conclusion occupy pages 1--4.
- Ethical Considerations and references follow the conclusion on page 4;
  neither is part of the four-page short-paper body limit.
- The final log has no overfull boxes, undefined citations, or undefined
  references.
- Figure 1 provenance:
  `figures/ai_generated/`
- Figure 2 generator:
  `figures/generate_short_figures.py`
- Figure 2 source tables:
  `figures/source_data/fig2_target_reachability_intervention.csv` and
  `figures/source_data/fig2_reachability_response.csv`
