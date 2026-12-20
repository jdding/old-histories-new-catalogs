# Matched Dormancy Comparison

This directory provides aggregate counts and an executable check for the
paper's dormant-versus-short-gap comparison. It does not redistribute
user-level pair lists or replace full-catalog evaluation.

## Matching

Within each H&M catalog window, pair >=365-day returns with 1--30-day returns
one-to-one without replacement. Match exactly on mapped-history length capped
at 50 events, target catalog purchase count, and return week. Weeks are
seven-day bins from each window's start. Use the same mapped-first-raw-target,
gap-start purchase, duplicate-retaining history, frozen embeddings, coordinate
precision and full-catalog definitions as the paper.

Pairing is outcome-blind. Within each stratum, order dormant users by
SHA-256(`20260912:user_id`) and controls by SHA-256(`seed:user_id`), resolving
hash ties by user ID; pair up to the smaller stratum count. The primary seed
is 20260912. Seeds 20260913 and 20260914 vary controls, retaining the same
dormant subset. September dormant users exclude May/July selection users;
September controls exclude the union of selected earlier controls across seeds.

## Rebuild pairs from transactions

After the [frozen stage](../../ARTIFACT_QUICKSTART.md), run
`bash scripts/reproduce.sh matched > outputs/matched.json` from the repository root.
The [extractor](extract_short.cpp) finds short-gap candidates in the original log.
The [matching script](../../scripts/matched_returns.py) reconstructs the pairings,
scores the selected controls and reports the contrasts. The original log yielded
19,611 candidates across windows. Keep the mapping, input log and all intermediate
files local.

## Summary Check

From the repository root:

```bash
python3 experiments/matched_dormancy/check_summary.py
python3 -m unittest discover experiments/matched_dormancy -p 'test_*.py'
```

Expected: nine aggregate comparisons and intervals at paper precision pass, followed by
three passing synthetic tests. This takes seconds and requires only NumPy.

`matched_summary.json` contains the exact group and discordant-pair counts,
coverage, and all three pairing seeds. The intervals use 2,000 whole-pair
bootstrap resamples conditional on the selected pairs and catalog. A multinomial
draw over differences -1, 0 and +1 reproduces this empirical bootstrap exactly
for the binary blockage contrast.

Point estimates are checked to numerical precision; interval endpoints are
checked at the paper's two decimal places. NumPy 1.26.4 reproduces the retained
full-precision intervals. With NumPy 2.3.5, one July upper endpoint differed by 0.00037
percentage points. Both values round to 13.64 at paper precision. Full-precision original results remain in the JSON.

The reported differences are conditional associations in the matched samples,
not causal effects or estimates for unmatched users. Pairing sensitivities
share users and are not independent replications. The aggregate check verifies
statistics and uncertainty; rebuilding matches and certificates additionally
requires the non-redistributed H&M input/cohort artifacts.
