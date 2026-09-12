# Artifact Quickstart

## Environment

Python 3.10 or newer is recommended. Install the lightweight reviewer
dependencies with:

```bash
python3 -m pip install -r requirements.txt
```

LaTeX compilation requires `latexmk` and an ACM-compatible TeX installation.

## Data-Free Checks

Run the synthetic test suites and aggregate check from the repository root:

```bash
python3 -m unittest discover experiments/anchor_inclusive_rebuild -p 'test_*.py'
python3 -m unittest discover experiments/anchor_inclusive_neural_retrain_20260912 -p 'test_*.py'
python3 -m unittest discover experiments/matched_dormancy -p 'test_*.py'
python3 experiments/matched_dormancy/check_summary.py
```

Expected result: the suites finish with `OK` (15 tests total); the summary
check reports nine passing matched comparisons and intervals. On a CPU laptop, the combined
runtime is typically under one minute.

Regenerate the aggregate population panel and Figure 2 from their paper-facing
source tables:

```bash
MPLBACKEND=Agg python3 paper/figures/generate_population_panel.py
MPLBACKEND=Agg python3 paper/figures/generate_short_figures.py
```

Compile the anonymous paper:

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error \
  wsdm2027_target_reachability_short.tex
```

The expected output is a five-page PDF: the scientific body, conclusion, and
Ethical Considerations finish on page 4; references begin on page 4 and
continue on page 5.

## Result Map

- `experiments/anchor_inclusive_rebuild/results/frozen_reachability_summary.json`
  supports Table 1, Table 3, and Figure 1 step 5.
- `experiments/anchor_inclusive_neural_retrain_20260912/results/paper_results.json`
  supports Table 2, Figure 2, and the learned-geometry discussion.
- `experiments/matched_dormancy/matched_summary.json` supports the matched
  long-gap/short-gap paragraph, including coverage and conditional uncertainty.
- `paper/figures/source_data/` contains the exact rows consumed by the two
  deterministic figure generators.
- `paper/CLAIM_SOURCE_LEDGER.json` maps manuscript claims to these public
  reviewer files.

## Full Replay Boundary

Full replay requires the public H&M Personalized Fashion Recommendations
transactions and article metadata, normalized 384-dimensional product
embeddings in the article-index order expected by the scripts, and the
registered cohort artifacts. These large inputs and user-level outputs are not
redistributed. The code exposes the history boundary, candidate construction,
training objective, ranking rule, seed handling, bootstrap procedure, and
transition accounting used for the retained summaries.

For the matched dormancy comparison, the included executable check reconstructs
aggregate statistics and intervals; it does not regenerate user-level matches
or full-catalog certificates. Its README states the exact pairing procedure
and the additional input boundary.
