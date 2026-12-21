# First purchases and full return-day baskets

The [September results](september.json) compare the first source-ordered purchase with every distinct article bought that day. Run `python3 scripts/paper_results.py` to inspect the included counts.

To recompute them from transactions, complete the [frozen stage](../../REPRODUCING.md#rebuild-cohorts-and-frozen-scores-from-hm), keep the original transaction file in place and run the following command from the repository root.

```sh
bash scripts/reproduce.sh return-day > outputs/return_day.json
```

This CPU command requires only NumPy and SciPy after the frozen stage. It reads the log in source order, rechecks its SHA-256, reconstructs catalog counts and verifies every first purchase. It scores both diagnostics on each full catalog using the same frozen MiniLM vectors. No training or checkpoint is needed. The output contains aggregate quantities and rank counts, with no customer or article IDs.

## Table 2

The cohort consists of 19,444 September users absent in May and July. Each ranking uses 40,860 candidates, the completed window, and up to 50 mapped history events. In `first.cdp_then_mp`, B means at least 10 dominators and R means fewer. The first letter refers to centroid similarity, density similarity and log popularity. The second refers to maximum history cosine and purchase count divided by the largest count.

The two tests disagree on 610 targets. For example, BR contains 332 targets, including three kNN hits. The array `blocked_knn_hits` gives their ranks and dominator counts. The reverse group contains 278 targets, including ten equal-fusion hits.

Coordinates are rounded to millionths for dominance. Equal fusion sums the three integer keys. kNN averages two unrounded inputs, then rounds the score. Ties favor the lower article ID. We also count raw-input dominators and dominators with a strictly higher final score. For the first items neither alternative changes a label. One additional basket item changes its M/p label with raw inputs. Floating-point implementations may differ near ties. The script checks first-item labels and kNN hit masks against the saved frozen rankings.

## Basket comparison

The first source-ordered item must be in the catalog for the user to enter the cohort. The sensitivity analysis follows exactly those users. We collapse repeated purchases of the same article within each return day, preserving order. Of 65,007 distinct user–article pairs, 34 lack a catalog entry. These count as misses and enter the recall denominator. They have no certificate.

- `eligible_items` pools the 64,973 in-catalog pairs. Large baskets contribute more items.
- `all_users.metrics.share_blocked` averages the in-catalog blocked fraction within each user, then across users. The corresponding percentage is 92.95%, compared with 92.96% for the first item.
- `all_blocked` counts users for whom every in-catalog purchase is blocked. There are 16,102 such users (82.81%). Another 1,974 have a blocked first item and a reachable alternative.
- `any_knn` and `any_equal` count at least one hit. Recall divides hit counts by distinct basket size before averaging across users. A larger set of positives gives more opportunities for a hit.
- `multi_users` restricts the same summaries to users with at least two distinct purchases. Intervals use 2,000 paired user resamples (seed 20261220) within each cohort. All changes are in percentage points.

These retrospective comparisons concern frozen representations. The separate temporal evaluation uses the original single target.
