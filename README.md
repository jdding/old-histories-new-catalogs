# Old Histories, New Catalogs: Diagnosing Target Reachability in Dormant Recommendation

**[Jiandong Ding](https://jdding.github.io/)** · Fudan University (paper affiliation)

**[WSDM 2027](https://wsdm-conference.org/2027/)** · Accepted short paper

[arXiv preprint](https://arxiv.org/abs/2612.34130) · [Research digest](https://jdding.github.io/onhc/) · [CPU quickstart](https://jdding.github.io/resources/#onhc) · [Citation](#citation)

Research guide: [Can a different weighting bring the target into the top ten?](https://jdding.github.io/research/returning-users/)

[Results](#key-findings) · [Reproduction guide](REPRODUCING.md) · [MITNC-1.0](LICENSE)

A shopper returns after a year away. The catalog has changed, and the item they buy falls outside the recommender’s top ten. **Could a different balance of similarity and popularity have recovered that purchase?**

**ONHC** checks each purchase against the catalog the shopper faced. This repository contains the implementation, aggregate results and figure data for the paper.

## How the diagnosis works

We compare the purchased item with every candidate on three signals. **Centroid similarity** compares the item with the average embedding of past purchases. **Density similarity** gives more weight to close matches in that history. **Popularity** measures demand in the catalog window.

A candidate dominates the purchase if it matches or exceeds it on all three signals and exceeds it on at least one. With ten such candidates, the purchase is **blocked** under every scoring rule strictly increasing in each signal. We call other purchases **reachable**. For these purchases, the test leaves open whether changing the weights will help.

## Key findings

Across three H&M windows, **91.91–93.80%** of first purchases after a gap of at least one year are blocked with a fixed catalog and popularity measured before return.

For the **19,444 held-out September shoppers**, we also compare frozen and learned item representations using completed-window catalogs and counts. Tracking the same purchases across the update reveals where the gains come from.

| Scorer | Change in Hit@10 | Largest positive contribution |
| --- | ---: | --- |
| kNN–popularity | +0.737 pp | Purchases that stayed reachable (+0.542 pp) |
| Equal fusion of the three signals | +0.209 pp | Purchases that became reachable (+0.360 pp) |

Changes are in percentage points. The certificate covers equal fusion. kNN uses the closest past purchase and can retrieve items that the three-signal test blocks. With pre-return counts and the same catalog, the equal-fusion gain falls to +0.147 pp (95% CI −0.021 to +0.326).

**How much can reweighting recover?** With frozen representations and completed-window counts, 1,368 September targets are reachable. Equal fusion hits 328. Of the 1,040 misses, **203 (19.52%)** appear in the top ten under at least one of four other settings. This gives 531 hits if we can choose separately for each purchase in hindsight. The one setting selected on May and July hits **319** in September, gaining 73 and losing 82 relative to equal fusion.

## Using the repository

To explore the reported results, run this command from the repository root with Python 3. It reads the included aggregates and requires only the standard library.

```sh
python3 scripts/paper_results.py
```

| Goal | Start here |
| --- | --- |
| Regenerate Figure 2 and run the CPU tests | [Environment and setup](REPRODUCING.md#cpu-tests-and-figure-2) · [Plotting code](figures/plot_gains.py) |
| Rebuild the cohorts and score the full catalog | [H&M data preparation](REPRODUCING.md#rebuild-cohorts-and-frozen-scores-from-hm) |
| Compare first purchases with full return-day baskets | [Return-day analysis](experiments/return_day/README.md) |
| Examine popularity, conditional AUC and the five weight settings | [Definitions and calculations](REPRODUCING.md#conditional-auc-and-popularity-coverage) |
| Compare long and short purchase gaps | [Matching protocol](experiments/matched_dormancy/README.md) |
| Explore encoder choice and near-ties | [Encoder sensitivity](experiments/encoder_sensitivity/README.md) · [Dominance margins](experiments/dominance_margins/README.md) |
| Train the projection and reproduce the transition analysis | [Learned representations and time protocols](REPRODUCING.md#learned-representations-and-time-protocols) |

Run `bash scripts/reproduce.sh --help` for the available stages and their prerequisites. Full experiments require separate access to [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations). The repository excludes transaction logs, per-user predictions and trained checkpoints.

## Citation

Assigned DOI `10.1145/3862322.3877426` is pending activation. Read the [preprint on arXiv](https://arxiv.org/abs/2612.34130).

```bibtex
@inproceedings{ding2027old,
  author = {Ding, Jiandong},
  title = {Old Histories, New Catalogs: Diagnosing Target Reachability in Dormant Recommendation},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining},
  year = {2027},
  note = {Short paper, accepted},
  url = {https://arxiv.org/abs/2612.34130}
}
```

Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff).

## License

The code is released under the [MITNC-1.0 license](LICENSE). The dataset, pretrained models and paper retain their respective terms.
