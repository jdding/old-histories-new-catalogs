# Old Histories, New Catalogs

Anonymous reviewer artifact for the WSDM 2027 short paper **Old Histories,
New Catalogs: Target Reachability in Dormant Recommendation**.

The paper asks whether a dormant user's next item is even reachable by a
declared recommendation family before aggregate Hit@10 is interpreted. For
positive monotone fusion over centroid similarity, anchor density, and
popularity, an exact dominance certificate finds that 92.05--92.96% of return
targets are blocked. The reachable minority contains 97.92--99.38% of observed
hits, and a learned-geometry intervention reduces blockage by 2.14--2.32
percentage points.

## Repository Map

- `paper/`: anonymous manuscript, source, bibliography, figures, and audits.
- `experiments/anchor_inclusive_rebuild/`: split, scoring, certificate,
  intervention, analysis, and synthetic unit tests.
- `experiments/anchor_inclusive_rebuild/results/`: compact paper-facing results.
- `experiments/reviewer_sensitivity_closure/` and
  `experiments/temporal_validity_audit/`: compact robustness evidence.
- `artifacts/wsdm2027_short_submission.zip`: minimal submission-source bundle.

Raw H&M data, user-level arrays, embeddings, and checkpoints are omitted for
size, licensing, and anonymity. The included synthetic tests require none of
these files.

## Quick Checks

```bash
python3 -m unittest discover \
  -s experiments/anchor_inclusive_rebuild -p 'test_*.py'

cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error \
  wsdm2027_target_reachability_short.tex
```

The main result summaries are `headroom_decision.json`,
`paper_diagnostics.json`, and `reachable_coordinate_profile.json` under
`experiments/anchor_inclusive_rebuild/results/`. Claim-to-source mappings are
recorded in `paper/CLAIM_SOURCE_LEDGER.json`.
