# Old Histories, New Catalogs

Anonymous reviewer artifact for the WSDM 2027 short paper **Old Histories, New Catalogs: Target Reachability in Dormant Recommendation**.

## What is here

- `paper/`: anonymous PDF, LaTeX source, bibliography, figure files, figure source data, and audit summaries.
- `experiments/anchor_inclusive_rebuild/`: core split, scoring, reachability, learned-geometry replay, analysis, and unit-test code.
- `experiments/anchor_inclusive_rebuild/results/`: compact JSON summaries used by the paper.
- `artifacts/wsdm2027_short_submission.zip`: the minimal paper-source package.

Large raw data, user-level arrays, embeddings, and model checkpoints are intentionally omitted. The paper uses the public H&M Personalized Fashion Recommendations data; local paths in manifests are sanitized.

## Quick Checks

Compile the paper:

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error \
  wsdm2027_target_reachability_short.tex
```

Run the lightweight unit tests:

```bash
python3 -m unittest discover -s experiments/anchor_inclusive_rebuild -p 'test_*.py'
```

The unit tests use synthetic data and do not require the H&M dataset.

## Main Evidence Files

- `paper/COMPILE_REPORT.json`
- `paper/CLAIM_SOURCE_LEDGER.json`
- `paper/PAPER_CLAIM_AUDIT.md`
- `paper/CITATION_AUDIT.md`
- `experiments/anchor_inclusive_rebuild/results/headroom_decision.json`
- `experiments/anchor_inclusive_rebuild/results/paper_diagnostics.json`
- `experiments/anchor_inclusive_rebuild/results/reachable_coordinate_profile.json`

