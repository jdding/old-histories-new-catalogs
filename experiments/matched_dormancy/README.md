# Comparing long and short purchase gaps

The [matched results](matched_summary.json) compare returns after at least 365 days with returns after 1–30 days. Long-gap shoppers have a higher blocked share in the matched pairs. The comparison covers only the shoppers who could be matched. It cannot isolate the causal effect of inactivity.

## Matching protocol

Within each window, match one long-gap shopper to one short-gap shopper without replacement. Both must have the same mapped history length (capped at 50), target purchase count and week of return. Weeks are seven-day intervals measured from the start of the catalog window. The two groups use the same first-item rule, histories through the last pre-gap purchase, repeated events, embeddings and rounding precision.

Matching uses no retrieval outcomes. Within a stratum, sort long-gap shoppers by the SHA-256 digest of `20260912:user_id` and controls by the digest of `seed:user_id`. Resolve ties by user ID and pair up to the smaller group size. The main seed is 20260912. Seeds 20260913 and 20260914 vary the control ordering while keeping the same long-gap shoppers. The resulting samples overlap.

The September long-gap cohort excludes May and July users. September controls exclude shoppers selected as controls in either earlier window under any of the three seeds.

## Rebuild from transactions

After the [frozen stage](../../REPRODUCING.md#rebuild-cohorts-and-frozen-scores-from-hm), run this command from the repository root.

```sh
bash scripts/reproduce.sh matched > outputs/matched.json
```

The [extractor](extract_short.cpp) found 19,611 short-gap candidates across windows in the original log. The [matching script](../../scripts/matched_returns.py) reconstructs the pairs and evaluates the selected controls. Keep the raw data and intermediate files local.

## Recompute the intervals from counts

```sh
python3 experiments/matched_dormancy/check_summary.py
python3 -m unittest discover experiments/matched_dormancy -p 'test_*.py'
```

The [calculation](check_summary.py) uses only NumPy and the aggregate pair counts. It checks all nine window–seed combinations. For each pair the difference in blockage is −1, 0 or +1. Multinomial sampling over these three values reproduces a whole-pair bootstrap conditional on the matched sample and catalog. Each interval uses 2,000 draws.

The calculation checks point estimates at numerical precision and interval endpoints at two decimal places. NumPy 1.26.4 reproduces the archived intervals at full precision. Under NumPy 2.3.5 one July upper endpoint differed by 0.00037 percentage points. Both round to 13.64.
