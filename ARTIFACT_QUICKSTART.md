# Reproducing the results

Run commands from the repository root. The [table command](scripts/paper_results.py) uses only the Python standard library. To plot the figure and run the evaluators, install the numerical dependencies in a virtual environment.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/paper_results.py
python figures/plot_gains.py
```

Figure 2 is written to `outputs/figure2.pdf`. Panel (a) compares frozen and learned blockage in all three windows. Panel (b) uses the completed-window protocol in September. For each scorer, the contribution of a group is its gained hits minus lost hits, divided by **all 19,444 returns** and averaged over seeds 42–44. The intervals in panel (b) use 2,000 paired-user resamples. Table 3 uses 1,000, so its September interval can differ even when its overall point estimate agrees.

## Recorded experiment environments

| Stage | Versions recorded for that run |
| --- | --- |
| CPU aggregate and synthetic checks | Python 3.12.13, NumPy 2.5.5, PyTorch 2.15.0 |
| GRU4Rec-SBERT training, seeds 42–44 | Python 3.13.11, NumPy 2.3.5, PyTorch 2.7.1+cu118 |
| September BGE encoder comparison | Sentence Transformers 5.4.1, PyTorch 2.7.0+cu128, NumPy 1.26.4 |

The original frozen MiniLM manifest records the model and the embedding digest but omits the Sentence Transformers version. The BGE versions above apply only to the encoder comparison. For each new encoding run, keep the dependency versions with the embeddings.

## Reading the tables

With fixed catalogs, hit capture is the fraction of kNN hits on reachable targets. Both the hits and the reachability labels are evaluated under the same counting rule. The last two columns of Table 1 use completed-window counts. Section 4 also reports pre-return counts. The table command checks the latter against total hits and hits on blocked targets in each window.

For Table 2, a target and an item that dominates it on maximum similarity and popularity can tie after rounding the final kNN score. The September first-item analysis checks whether any labels change when only dominators with strictly higher scores count. For Table 3, September excludes all May and July users, including everyone used to train or validate the projection.

## Conditional AUC and popularity coverage

Run the frozen and grid stages below, then use the local grid output in the paper check.

~~~sh
python scripts/paper_results.py --grid outputs/grid.json
~~~

The grid stage uses full catalog ranks for each first purchase, frozen vectors and completed-window counts. It excludes May and July users from September. The five weight triples and all counts are in [grid.json](experiments/anchor_inclusive_rebuild/results/grid.json).

In September, equal fusion retrieves 328 of 1,368 reachable targets. The union across the five settings contains 531 distinct targets. Subtract the equal-fusion hits from both counts to obtain the fraction of reachable misses recovered by any alternative, **(531 − 328) / (1,368 − 328) = 19.52%**. A target hit by several settings counts once. Selecting a single setting on May and July gives a different comparison, **328 + 73 − 82 = 319** September hits.

In each window, sort the targets by their articles’ popularity ranks, breaking article ties by ascending article ID. With R reachable targets, the R-th sorted rank defines the cutoff. Include all targets through that rank, including repeated purchases of the same article by different shoppers. In September the 1,368th rank is 85. The inclusive set contains 1,372 targets, with 152 of the 328 equal-fusion hits. The other 176 hits have ranks above 85. The cutoff was chosen for this retrospective comparison.

For each window and each of C and D, take the saved unrounded target coordinate as the score and a kNN–popularity top-ten hit as positive. Reachability uses the rounded CDP certificate. Compare all hit–miss pairs, then only pairs in which both targets are reachable, then only reachable pairs with exactly equal raw article purchase counts. Each pair contributes one for a higher score on the hit and half for a tie. Pool pairs across counts before dividing by the number of eligible pairs. A shopper may appear in multiple pairs, so pair counts do not give an independent sample size. Spearman correlations use average ranks for ties. The reversal across subsets describes the selected pairs and cannot establish a causal effect.

### How many pairs compare the same article?

Within each window, each shopper contributes one first purchase. Among reachable targets, multiply the number of kNN hits by the number of misses for each article, then sum these products. Every resulting pair compares two shoppers with the same article and hence the same completed-window count. The denominator also includes different articles whose purchase counts happen to tie. Count each pair once, even though both similarity coordinates are evaluated on it.

| Window | Same article | Same purchase count |
| --- | ---: | ---: |
| May | 1,435 | 1,444 |
| July | 2,494 | 2,494 |
| September | 1,544 | 1,545 |
| Total | 5,473 | 5,483 |

The fraction (99.82%) pools counts from within-window pairs. AUCs are computed separately by window and coordinate. This comparison mainly reflects differences between shoppers' histories for the same article. Only ten pairs span different articles.

## Stage commands

Use Python 3.12 and a C++17 compiler. For training, install a CUDA-enabled PyTorch build compatible with your driver and check that torch.cuda.is_available() returns True. The aggregate and synthetic checks run on CPU. From an activated environment, run `bash scripts/reproduce.sh check` for the data-free checks below. Recomputing the paper tables from released aggregates does not train a model or regenerate H&M predictions.

For the data-dependent stages, obtain the [H&M competition data](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) separately. Use an absolute path to the directory containing the original CSVs. The first stage writes to a fresh `outputs/hm` directory. Keep the input and output paths stable across stages. The stage commands replace the individual commands below for the same run.

```sh
export HM_DATA=/absolute/path/to/hm
python -m pip install -r requirements-full.txt
bash scripts/reproduce.sh frozen
bash scripts/reproduce.sh conditioned > outputs/conditioned.json
bash scripts/reproduce.sh grid > outputs/grid.json
bash scripts/reproduce.sh return-day > outputs/return_day.json
bash scripts/reproduce.sh matched > outputs/matched.json
# The remaining stages require the training setup and a CUDA GPU.
bash scripts/reproduce.sh learned
bash scripts/reproduce.sh temporal
```

- **frozen** builds the mapping and text embeddings, extracts cohorts, ranks the full catalog and prepares pre-return counts. The encoder needs access to the MiniLM model. Independent embedding builds may differ numerically.
- **conditioned** restricts each contrast to strata containing both reachable and blocked targets. It uses 9,999 within-stratum permutations. The bootstrap summaries are descriptive.
- **grid** rescans each full catalog on CPU. It selects one shared setting on May and July by Hit@10, giving each distinct user total weight one (one half per appearance for the 8,167 users in both windows), then breaks ties by NDCG@10, proximity to equal weights and grid order. On the original September evaluation the selected weights (1,1,2) hit 319 of 1,368 reachable targets, equal weights hit 328 and the union hit 531. The union allows a different choice per target. It cannot establish impossibility outside this grid. The two popularity screens bracket the size of the reachable set at the cutoff rank.
- **return-day** computes [Table 2 and the basket comparison](experiments/return_day/README.md). It reads the raw transactions again and uses the frozen stage only.
- **matched** reads the transaction log again and rebuilds the [nine comparisons](experiments/matched_dormancy/README.md). Both this stage and the grid scan can be expensive. The JSON outputs contain aggregate counts only.
- **learned** trains seeds 42, 43 and 44 and writes `outputs/hm/geometry.json`. It prints the [direct GRU check](experiments/anchor_inclusive_neural_retrain_20260912/README.md#direct-sequence-scoring) after excluding May/July users. To print it again, run `python scripts/paper_results.py --geometry outputs/hm/geometry.json`. **temporal** consumes these runs and writes `outputs/hm/time_results/analysis.json`. See the [training setup](experiments/anchor_inclusive_neural_retrain_20260912/README.md) before allocating compute.

## Check the implementation on CPU

```sh
python data_prep/test_pipeline.py
python -m unittest discover data_prep -p test_preparation.py
for suite in experiments/*; do
    python -m unittest discover "$suite" -p 'test_*.py' || exit 1
done
python experiments/matched_dormancy/check_summary.py
```

The first command needs a C++17 compiler (`c++`, or set `CXX`). It writes synthetic purchases to a temporary directory and runs the same extractor, history preparation and full-catalog frozen scorer used for H&M. In each window, one purchased target has 11 dominators and ranks 12th. The other has none and ranks first. The matched comparison checks nine aggregate contrasts. One optional test loads the three original checkpoints when available.

## Rebuild cohorts and frozen scores from H&M

Obtain `transactions_train.csv` and `articles.csv` from [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data). Set `HM_DATA` to their directory. The commands below write to a new local output directory. Text encoding needs the MiniLM checkpoint and `sentence-transformers`.

```sh
python -m pip install -r requirements-full.txt
out=outputs/hm
mkdir -p "$out"
python data_prep/build_item_mapping.py --transactions "$HM_DATA/transactions_train.csv" --output "$out/mapping.pkl"
python data_prep/encode_articles.py --articles "$HM_DATA/articles.csv" --hm-phase2-data "$out/mapping.pkl" --output "$out/embeddings.npy"
c++ -std=c++17 -O2 data_prep/extract_anchor_inclusive.cpp -o "$out/extract"
"$out/extract" "$HM_DATA/transactions_train.csv" "$out/users.tsv" "$out/catalog.tsv" "$out/extraction.json"
python data_prep/prepare_anchor_gate.py --users-tsv "$out/users.tsv" --catalog-tsv "$out/catalog.tsv" \
    --hm-phase2-data "$out/mapping.pkl" --embeddings "$out/embeddings.npy" --output-dir "$out/anchors"
frozen=experiments/anchor_inclusive_rebuild
python "$frozen/prepare_rebuild.py" --anchor-manifest "$out/anchors/manifest.json" \
    --users-tsv "$out/users.tsv" --catalog-tsv "$out/catalog.tsv" --hm-phase2-data "$out/mapping.pkl" \
    --embeddings "$out/embeddings.npy" --embedding-manifest "$out/embeddings.json" \
    --transactions "$HM_DATA/transactions_train.csv" --extractor-source data_prep/extract_anchor_inclusive.cpp \
    --expected-transactions-sha256 fff5e3b35c1b26016aa0bf2231be9525bc766eed32c94f1653420b465aef84fa \
    --extract-summary "$out/extraction.json" --output-dir "$out/prepared"
python "$frozen/run_frozen_rebuild.py" --manifest "$out/prepared/manifest.json" \
    --embeddings "$out/embeddings.npy" --embedding-manifest "$out/embeddings.json" \
    --device auto --output-dir "$out/frozen" --summary "$out/frozen_summary.json"
python "$frozen/analyze_reachable_coordinate_profile.py" --receipts "$out/frozen" \
    --output "$out/coordinate_profile.json" --counts-csv "$out/reachable_pairs.csv"
python experiments/temporal_scoring/prepare_time.py --manifest "$out/prepared/manifest.json" --output "$out/prefixes"
python experiments/temporal_scoring/frozen_profiles.py --manifest "$out/prepared/manifest.json" \
    --prefix-dir "$out/prefixes" --output "$out/frozen_protocols.json"
```

The mapping builder repeatedly removes customers and articles with fewer than five remaining purchase events. It sorts the surviving article IDs, assigns rows starting at one, and checks the digest of all 91,511 rows. This determines the embedding vocabulary. The cohort extractor scans the **original transaction log**, including the gap-start day. The reporting cohort includes 18,437 May and 27,774 July returns. Excluding all May/July users leaves 19,444 September returns.

The saved frozen receipts contain the rank, dominator count and target coordinates per return. The coordinate profile in Section 4 uses reachable targets only. Its AUC is the fraction of hit–miss pairs where the hit has a higher coordinate value, with half credit for ties. The public counts contain one row per window and coordinate.

## Learned representations and time protocols

The [training and scoring commands](experiments/anchor_inclusive_neural_retrain_20260912/README.md) rebuild the May/July training examples, train seeds 42–44, and evaluate the two scorers on the held-out September users. Independent runs record their own embedding and checkpoint hashes. Original weights and user-level receipts stay with the original evaluation.

For existing frozen and three-seed learned receipts, the following commands recompute the Table 3 intervals and Figure 2b. Set `FROZEN_SUMMARY` and `LEARNED_SUMMARY` to the corresponding evaluation JSON files. Set `TIME_RESULTS` to the directory containing `frozen/summary.json`, `learned/summary.json` and their referenced NPZ files.

```sh
python experiments/anchor_inclusive_neural_retrain_20260912/analyze.py \
    --frozen-summary "$FROZEN_SUMMARY" --learned-summary "$LEARNED_SUMMARY" --output outputs/geometry.json
python experiments/temporal_scoring/analyze.py --results "$TIME_RESULTS" --output outputs/time_and_scoring.json
```

The temporal evaluator covers whole-window counts, strictly pre-return counts on the fixed catalog, and items seen in purchases before return. For the event-seen catalog, full-cohort retrieval counts an unavailable target as a miss. Certificate rates use available targets. The [released analysis](experiments/temporal_scoring/results/analysis_complete.json) includes both denominators and per-seed transition counts.
