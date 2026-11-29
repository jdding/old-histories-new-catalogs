# Old Histories, New Catalogs

Can changing the weights on a returning shopper's old purchase history bring a missed item into the top ten? This repository contains the code and aggregate results for *Old Histories, New Catalogs: Diagnosing Target Reachability in Dormant Recommendation*.

We compare the purchased target with every catalog item on centroid similarity, density similarity and popularity. Ten items that dominate the target rule it out for every strictly increasing fusion of these three measures. The kNN–popularity scorer uses maximum similarity, so its hits provide a separate empirical comparison.

## Reproduce the paper tables

From the extracted repository, run the following with Python 3. No dataset, GPU or third-party package is needed for this command.

```sh
python3 scripts/paper_results.py
```

The output follows Tables 1–3 and Figure 2. For the 19,444 September returns, the four transition groups sum to **+0.737 percentage points** for kNN–popularity and **+0.209** for equal fusion. The largest positive contributions come from targets that stay reachable (+0.542) and targets that become reachable (+0.360), respectively.

| Paper result | Inputs and calculation |
| --- | --- |
| Table 1 and Figure 1 | [Target counts](figures/data/target_partition.csv) give the completed-window partition. [Temporal evaluation](experiments/temporal_scoring/analyze.py) reports the fixed-catalog pre-return comparison and the event-seen control. |
| Table 2 and Figure 2a | [Three-seed geometry comparison](experiments/anchor_inclusive_neural_retrain_20260912/analyze.py) computes the blocked shares, Hit@10 changes and paired intervals. [Plot data](figures/data/blocked_shares.csv) are checked against the geometry summary. |
| Table 3 | The [coordinate profile](experiments/anchor_inclusive_rebuild/analyze_reachable_coordinate_profile.py) compares reachable hits with reachable misses. The table command computes each AUC from [counts of concordant and tied pairs](experiments/anchor_inclusive_rebuild/results/reachable_pairs.csv). |
| Figure 2b | [September transition accounting](experiments/temporal_scoring/analyze.py) follows the same targets across geometries. The table command recomputes all eight contributions from the gained and lost hits in each seed. The [plot](figures/plot_gains.py) uses their paired intervals. |
| Section 4 controls | [Matched dormancy](experiments/matched_dormancy/README.md), [encoder and scoring variants](experiments/encoder_sensitivity/README.md), and [similarity near-ties](experiments/dominance_margins/README.md). |

## Run the evaluators

The [reproduction guide](ARTIFACT_QUICKSTART.md) covers installation, plotting Figure 2, a small end-to-end CPU example, and rebuilding the cohort and frozen scores from the H&M data. It also identifies the inputs used by the learned and temporal analyses. The downloadable artifact contains code and aggregate counts. Customer records and trained weights are outside the download.
