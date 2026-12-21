# Reproducing Old Histories, New Catalogs

[Paper and results](README.md) · [Experiment commands](scripts/reproduce.sh) · [Citation](CITATION.cff)

Run all commands from the repository root. Choose the starting point that matches the data you have.

| Goal | Inputs | Output |
| --- | --- | --- |
| [Read the results](#results-from-aggregate-data) | Python 3 and the files in this repository | Tables and diagnostic counts in the terminal |
| [Run the CPU tests](#cpu-tests-and-figure-2) | Python 3.12, numerical packages and a C++17 compiler | Test results and `outputs/figure2.pdf` |
| [Rebuild the cohorts](#rebuild-cohorts-and-frozen-scores-from-hm) | H&M transaction and article files, MiniLM | Ranked candidates and diagnostics for three windows |
| [Measure representation changes](#learned-representations-and-time-protocols) | Rebuilt cohorts, CUDA and PyTorch | Three checkpoints, paired gains and intervals |

## Results from aggregate data

```sh
python3 scripts/paper_results.py
```

The equivalent stage command is `bash scripts/reproduce.sh results`. Both commands use the Python standard library to reconstruct the reported statistics, check the denominators and print the results. For example, the September grid covers 531 reachable purchases across five settings. Equal fusion covers 328. See [how the recovery rate is calculated](#conditional-auc-and-popularity-coverage).

## CPU tests and Figure 2

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/reproduce.sh check
```

The [synthetic purchase test](data_prep/test_pipeline.py) compiles the extractor with `c++` or the compiler set in `CXX`. In each window the two synthetic targets have 11 and zero dominators and rank 12th and first, respectively. The suite also tests the scoring and matching code. One optional test loads the original training checkpoints and skips when they are absent.

To generate just Figure 2, run `python figures/plot_gains.py`. Panel (a) compares blockage under frozen and learned representations. Panel (b) shows completed-window results for September. For each group the plotted contribution is the number of hits gained minus hits lost, divided by **all 19,444 returns** and averaged over seeds 42–44. Panel (b) uses 2,000 paired-user bootstrap samples. Table 3 uses 1,000, so the interval endpoints can differ.

## Rebuild cohorts and frozen scores from H&M

Obtain `transactions_train.csv` and `articles.csv` from [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data). Set `HM_DATA` to the absolute path of their directory. Activate the environment above. The frozen stage creates `outputs/hm` and stops if that directory already exists.

```sh
export HM_DATA=/absolute/path/to/hm
python -m pip install -r requirements-full.txt
bash scripts/reproduce.sh frozen
```

The [mapping builder](data_prep/build_item_mapping.py) repeatedly removes customers and articles with fewer than five remaining purchase events. It sorts the 91,511 surviving article IDs, assigns rows starting at one and verifies the mapping digest. The [cohort extractor](data_prep/extract_anchor_inclusive.cpp) then scans the **original transaction log**, including purchases on the last day before the gap. The cohorts include 18,437 May and 27,774 July returns. Excluding May and July users leaves 19,444 September returns.

The [frozen pipeline](experiments/anchor_inclusive_rebuild/README.md) uses the MiniLM checkpoint to encode item descriptions. It saves per-user ranks, dominator counts and target coordinates locally. Keep these files and the input CSVs at the same paths across stages. Encoding on different hardware can change individual ranks.

### Analyses with frozen vectors

Each command below depends only on the frozen stage. The grid and matched comparisons rescore full catalogs and can take substantially longer than the aggregate checks.

```sh
bash scripts/reproduce.sh conditioned > outputs/conditioned.json
bash scripts/reproduce.sh grid > outputs/grid.json
bash scripts/reproduce.sh return-day > outputs/return_day.json
bash scripts/reproduce.sh matched > outputs/matched.json
```

| Stage | Question | Method |
| --- | --- | --- |
| [conditioned](scripts/conditional_hits.py) | Does reachability distinguish hits at equal demand? | Compare strata containing both reachable and blocked targets with 9,999 within-stratum permutations. |
| [grid](scripts/fixed_grid.py) | Which missed purchases can a different weighting retrieve? | Rank the full catalog at five settings. Compare the union with one setting chosen on May and July. |
| [return-day](experiments/return_day/README.md) | How do first purchases compare with full baskets? | Reconstruct each shopper’s distinct articles on the return day from the original log. |
| [matched](experiments/matched_dormancy/README.md) | How does blockage differ by gap length? | Match long and short gaps within each window and repeat for three pairing seeds. |

## Learned representations and time protocols

Use a CUDA-enabled PyTorch build compatible with your driver. The learned stage trains seeds 42, 43 and 44 on the May and July histories. The temporal stage then evaluates both scorers under three catalog and popularity protocols.

```sh
python -c 'import torch; assert torch.cuda.is_available()'
bash scripts/reproduce.sh learned
bash scripts/reproduce.sh temporal
```

| File | Contents |
| --- | --- |
| `outputs/hm/geometry.json` | [Frozen and learned scores](experiments/anchor_inclusive_neural_retrain_20260912/README.md) including the direct GRU result and Table 3 intervals |
| `outputs/hm/time_results/analysis.json` | [Timing comparisons](experiments/temporal_scoring/README.md) and Figure 2b contributions by reachability transition |

Run `python scripts/paper_results.py --geometry outputs/hm/geometry.json` to read the direct GRU result again. The original checkpoints, transaction logs and per-user predictions remain outside this repository. New runs record their own input and checkpoint hashes.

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

After the grid stage, compare the new output with the included September counts.

```sh
python scripts/paper_results.py --grid outputs/grid.json
```

We select one setting by Hit@10 across May and July with equal total weight per distinct shopper. The 8,167 shoppers in both windows contribute half per appearance. Ties are resolved by NDCG@10, proximity to equal weights and grid order.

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
