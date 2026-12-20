# Old Histories, New Catalogs: Diagnosing Target Reachability in Dormant-User Recommendation

**Jiandong Ding** · Fudan University · Accepted at **WSDM 2027** (Short Paper)

Can changing the weights on a returning shopper's old purchase history bring a missed item into the top ten?

We compare the purchased target with every catalog item on centroid similarity, density similarity and popularity. Ten items that dominate the target rule it out for every strictly increasing fusion of these three measures. The kNN–popularity scorer uses maximum similarity, so its hits provide a separate empirical comparison.

## Check the published aggregates

From the repository root, run the following with Python 3. No dataset, GPU or third-party package is needed for this command.

```sh
python3 scripts/paper_results.py
```

The output follows Tables 1–3 and Figure 2. For the 19,444 held-out users in the September window, the four transition groups sum to **+0.737 percentage points** for kNN–popularity and **+0.209** for equal fusion. The largest positive contributions come from targets that stay reachable (+0.542) and targets that become reachable (+0.360), respectively.

| Paper result | Inputs and calculation |
| --- | --- |
| Table 1 and Figure 1 | [Target counts](figures/data/target_partition.csv) give the completed-window partition. [Temporal evaluation](experiments/temporal_scoring/analyze.py) reports the fixed-catalog pre-return comparison and the event-seen control. |
| Table 2 and Figure 2a | [Three-seed geometry comparison](experiments/anchor_inclusive_neural_retrain_20260912/analyze.py) computes the blocked shares, Hit@10 changes and paired intervals. [Plot data](figures/data/blocked_shares.csv) are checked against the geometry summary. |
| Table 3 and return-day baskets | [September counts and paired intervals](experiments/return_day/september.json) compare the two exclusion tests and the first item with the full basket. [Recompute from frozen scores](experiments/return_day/README.md). |
| Section 4, popularity | The [coordinate profile](experiments/anchor_inclusive_rebuild/analyze_reachable_coordinate_profile.py) compares reachable hits with reachable misses. The table command computes each AUC from [counts of concordant and tied pairs](experiments/anchor_inclusive_rebuild/results/reachable_pairs.csv). |
| Section 5, direct sequence scoring | [GRU4Rec-SBERT](experiments/anchor_inclusive_neural_retrain_20260912/README.md#direct-sequence-scoring) ranks the same 40,860 candidates without explicit popularity. The three checkpoints yield 112, 106 and 117 hits, averaging **0.574% Hit@10**. |
| Figure 2b | [September transition accounting](experiments/temporal_scoring/analyze.py) follows the same targets across geometries. The table command recomputes all eight contributions from the gained and lost hits in each seed. The [plot](figures/plot_gains.py) uses their paired intervals. |
| Section 4 controls | [Matched dormancy](experiments/matched_dormancy/README.md), [encoder and scoring variants](experiments/encoder_sensitivity/README.md), and [similarity near-ties](experiments/dominance_margins/README.md). |

The window names refer to their end dates. The September evaluation excludes users in either earlier cohort. We build a fixed vocabulary of 91,511 items by iteratively removing customers and articles with fewer than five remaining purchase events from the full log. Cohorts and counts use the original transactions. The pre-return checks vary count timing and candidate availability within this retrospective design.

## Run the evaluators

The [reproduction guide](ARTIFACT_QUICKSTART.md) explains how to install the dependencies, check the pipeline on synthetic data and rebuild the experiments. With an activated Python environment, the following command runs the aggregate checks, regenerates Figure 2 and tests the implementation on CPU.

```sh
python -m pip install -r requirements.txt
bash scripts/reproduce.sh check
```

For a fresh H&M run, start with `frozen`. Use `grid` to compare shared weights with the union of five settings, `conditioned` for comparisons within popularity or item strata, `matched` for the long- and short-gap pairs, and `return-day` for both September diagnostics. The `learned` and `temporal` stages train three seeds and replay the time protocols. These stages require separate access to H&M. Only code and aggregate results are included. Keep raw data, per-user outputs and checkpoints private.

## Citation

```bibtex
@inproceedings{ding2027old,
  author = {Ding, Jiandong},
  title = {Old Histories, New Catalogs: Diagnosing Target Reachability in Dormant-User Recommendation},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining},
  year = {2027},
  note = {Short paper, accepted}
}
```
