# Learning the item representation

GRU4Rec learns a shared projection from 384 to 128 dimensions for history and candidate items. Training and checkpoint selection use May/July histories through each user's gap-start event. The learned item vectors are then used by both scoring rules. September reporting excludes every May/July user.

## Train and evaluate

After the [frozen stage](../../REPRODUCING.md#rebuild-cohorts-and-frozen-scores-from-hm), run the following command from the repository root in the same environment.

```sh
bash scripts/reproduce.sh learned
```

| Step | What it does |
| --- | --- |
| [Prepare histories](prepare_sequences.py) | Split users into training and validation groups. Build up to four next-item examples per shopper, with up to 50 events per history. |
| [Sample candidates](make_validation_candidates.py) | Draw 1,000 validation negatives per target and share the candidate sets across seeds. |
| [Train](train.py) | Fit the item projection and GRU with seeds 42, 43 and 44. |
| [Score](evaluate.py) | Rank every candidate with the selected checkpoints. |
| [Compare](analyze.py) | Compute paired changes from frozen to projected vectors and write `outputs/hm/geometry.json`. |

The [stage script](../../scripts/reproduce.sh) contains the full command lines. It supplies `--rebuilt-inputs` for new runs. Training uses 86,117 examples from 28,518 users and validation uses 9,704 examples from 3,195 users. Each run verifies the split, training sequences and ordered article texts and records the input hashes.

The field `checks.joint_improvement` requires both a reduction in blockage across all three windows and an increase in both September retrieval metrics, evaluated using paired intervals. The stored experiment identifiers distinguish cohort preparation, item encoding and model training. They allow the evaluator to check that a checkpoint and its training metadata belong to the same run.

## Direct sequence scoring

For each selected checkpoint, the direct scorer uses the normalized final GRU state and normalized projected item vectors. Their dot product contains no explicit popularity term. The two scoring rules in Figure 2 instead use only the item side of the trained model. All three rules use the same histories, candidates and targets.

The evaluator stores one-based ranks for the first source-ordered target in each return. Its September files include 30,511 users. The analysis excludes all 11,067 users seen in either the May or July cohort before counting hits. In the resulting 19,444-user cohort there are 40,860 candidates. Reading the unfiltered summary gives a different denominator.

After the learned stage, print your own result without retraining.

```sh
python scripts/paper_results.py --geometry outputs/hm/geometry.json
```

The [September results](results/paper_results.json) report 112, 106 and 117 hits for seeds 42, 43 and 44. Compute the mean as (112 + 106 + 117) / (3 × 19,444), or 0.5743%. This is a descriptive checkpoint comparison. The GRU was trained for next-item prediction on pre-gap histories and received no additional tuning for the return task.

## September gains by scorer

After training, run the [temporal comparison](../temporal_scoring/README.md) on CUDA.

```sh
bash scripts/reproduce.sh temporal
```

This evaluates kNN–popularity and equal fusion, checks each completed-window result against the corresponding reference ranking, and writes the paired analysis to `outputs/hm/time_results/analysis.json`. The September contributions are under `learned_september.window`. Training or text encoding on different hardware can change individual ranks. The [original checkpoint results](../temporal_scoring/results/analysis_complete.json) retains the original per-seed counts and intervals.
