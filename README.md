# Old Histories, New Catalogs: Diagnosing Target Reachability in Dormant Recommendation

**Jiandong Ding** · Fudan University · Accepted at **WSDM 2027** (Short Paper)

Can changing the weights on a returning shopper's old purchase history bring a missed item into the top ten?

We compare the purchased target with every catalog item on centroid similarity, density similarity and popularity. Ten items that dominate the target rule it out for every strictly increasing fusion of these three measures. The kNN–popularity scorer uses maximum similarity, so its hits provide a separate empirical comparison.

## Check the published aggregates

From the repository root, run the following with Python 3. No dataset, GPU or third-party package is needed for this command.

```sh
python3 scripts/paper_results.py
```

The output follows Tables 1–3 and Figure 2. It reports the share of kNN hits on reachable targets separately for completed-window counts (Table 1) and pre-return counts (Section 4). For the 19,444 held-out users in the September window, the four transition groups sum to **+0.737 percentage points** for kNN–popularity and **+0.209** for equal fusion. The largest positive contributions come from targets that stay reachable (+0.542) and targets that become reachable (+0.360), respectively.

| Paper result | Inputs and calculation |
| --- | --- |
| Table 1 and Figure 1 | [Target counts](figures/data/target_partition.csv) give the completed-window partition. [Temporal evaluation](experiments/temporal_scoring/analyze.py) reports the fixed-catalog pre-return comparison and the event-seen control. |
| Table 2 and return-day baskets | [September counts and paired intervals](experiments/return_day/september.json) compare the two exclusion tests and the first item with the full basket. [Recompute from frozen scores](experiments/return_day/README.md). |
| Table 3 and Figure 2a | [Three-seed geometry comparison](experiments/anchor_inclusive_neural_retrain_20260912/analyze.py) computes the blocked shares, Hit@10 changes and paired intervals. [Plot data](figures/data/blocked_shares.csv) are checked against the geometry summary. |
| Section 4, popularity | The [coordinate profile](experiments/anchor_inclusive_rebuild/analyze_reachable_coordinate_profile.py) compares reachable hits with reachable misses. The table command computes each AUC from [counts of concordant and tied pairs](experiments/anchor_inclusive_rebuild/results/reachable_pairs.csv). |
| Section 5, direct sequence scoring | [GRU4Rec-SBERT](experiments/anchor_inclusive_neural_retrain_20260912/README.md#direct-sequence-scoring) ranks the same 40,860 candidates without explicit popularity. The three checkpoints yield 112, 106 and 117 hits, averaging **0.574% Hit@10**. |
| Figure 2b | [September transition accounting](experiments/temporal_scoring/analyze.py) follows the same targets across geometries. The table command recomputes all eight contributions from the gained and lost hits in each seed. The [plot](figures/plot_gains.py) uses their paired intervals. |
| Section 4, reweighting and conditional AUC | [Grid and pair counts](experiments/anchor_inclusive_rebuild/results/grid.json) include the same-count comparisons, rank correlations and joint hit coverage. [Rebuild the statistics](scripts/fixed_grid.py) with the grid stage. |
| Section 4 controls | [Matched dormancy](experiments/matched_dormancy/README.md) and the [BGE encoder comparison](experiments/encoder_sensitivity/README.md). |
| Supplementary analyses | [Density bandwidth and scorer variants](experiments/encoder_sensitivity/README.md) and [similarity near-ties](experiments/dominance_margins/README.md) extend the four-page paper. |

The window names refer to their end dates. Only September excludes all training and validation users. Its 19,444 shoppers appear in neither the May nor the July cohort. We build a fixed vocabulary of 91,511 items by iteratively removing customers and articles with fewer than five remaining purchase events from the full log. Cohorts and counts use the original transactions. The pre-return checks vary count timing and candidate availability within this retrospective design.

## What the popularity comparison measures

The 85 most popular articles account for 1,372 September targets, close to the 1,368 CDP-reachable targets. Each set contains 249 of 252 kNN hits, with 247 in common. Of 328 equal-fusion hits, 152 fall inside that popularity cutoff and **176 fall outside**. The cutoff uses the observed reachable count retrospectively. Its hit coverage depends on the scorer.

Across the three windows, the AUC of centroid or density similarity for identifying kNN hits ranges from 0.649 to 0.687 overall and from 0.315 to 0.361 among reachable targets. In the latter set, restricting comparisons to hit–miss pairs with equal purchase counts gives 0.766 to 0.879. In 5,473 of the 5,483 eligible pairs across windows, different shoppers bought the same article. The comparison therefore mostly measures how the same item matches different purchase histories. See the [definitions and reproduction steps](ARTIFACT_QUICKSTART.md#conditional-auc-and-popularity-coverage).

## Repository terminology

| Code | Meaning in the paper |
| --- | --- |
| window / prior_pop / prior_seen | Completed window / pre-return counts / event-seen catalog |
| knn / cdp in scoring outputs | kNN–popularity / equal fusion of centroid similarity, density similarity and log popularity |
| CDP / MP in exclusion tests | Centroid, density and log popularity / maximum similarity and linear popularity |
| anchor_inclusive | Purchase history includes the last purchase day before the gap and retains repeated articles. |
| --hm-phase2-data | Local item mapping produced by the data preparation stage |

## Run the evaluators

The [reproduction guide](ARTIFACT_QUICKSTART.md) explains how to install the dependencies, check the pipeline on synthetic data and rebuild the experiments. From a fresh checkout, use Python 3.12 and a C++17 compiler. The following commands create an isolated environment, run the aggregate checks, regenerate Figure 2 and test the implementation on CPU.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/reproduce.sh check
```

For a fresh H&M run, start with `frozen`. Use `grid` to compare shared weights with the union of five settings, `conditioned` for comparisons within popularity or item strata, `matched` for the long- and short-gap pairs, and `return-day` for both September diagnostics. The `learned` and `temporal` stages train three seeds and replay the time protocols. These stages require separate access to H&M. Only code and aggregate results are included. Keep raw data, per-user outputs and checkpoints private.

## Citation

```bibtex
@inproceedings{ding2027old,
  author = {Ding, Jiandong},
  title = {Old Histories, New Catalogs: Diagnosing Target Reachability in Dormant Recommendation},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining},
  year = {2027},
  note = {Short paper, accepted}
}
```

## License

The original reproduction code is available under the [MIT License](LICENSE). The H&M data, pretrained models and paper retain their own terms.
