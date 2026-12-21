# Learning the item representation

The GRU4Rec training objective learns one 384-to-128 projection shared by history and candidate items. Training and checkpoint selection use May/July histories through each user's gap-start event. The learned item vectors are then used by both scoring rules. September reporting excludes every May/July user.

The paired analysis reports separate checks for a drop in blockage across all windows and an increase in both September retrieval metrics. In the version 2 analysis output, `checks.joint_improvement` requires both checks to pass. The underlying per-window metrics and interval calculations are unchanged.

## From rebuilt H&M inputs

Run the frozen steps in the [reproduction guide](../../ARTIFACT_QUICKSTART.md) first. Use the same virtual environment, the prepared cohort, and the embeddings from that run.

```sh
out=outputs/hm
nn=experiments/anchor_inclusive_neural_retrain_20260912
python "$nn/prepare_sequences.py" --air-manifest "$out/prepared/manifest.json" \
    --output-npz "$out/training/sequences.npz" --output-json "$out/training/manifest.json"
python "$nn/make_validation_candidates.py" --rebuilt-inputs \
    --prepared-npz "$out/training/sequences.npz" --prepared-manifest "$out/training/manifest.json" \
    --output-npz "$out/training/validation_candidates.npz" --output-json "$out/training/validation_candidates.json"
for seed in 42 43 44; do
    python "$nn/train.py" --rebuilt-inputs --model-family gru4rec-sbert --seed "$seed" \
        --prepared-npz "$out/training/sequences.npz" --prepared-manifest "$out/training/manifest.json" \
        --embeddings "$out/embeddings.npy" --embedding-manifest "$out/embeddings.json" \
        --validation-candidates "$out/training/validation_candidates.npz" --output-dir "$out/train/seed$seed" || exit 1
done
python "$nn/evaluate.py" --manifest "$out/prepared/manifest.json" --embeddings "$out/embeddings.npy" \
    --embedding-manifest "$out/embeddings.json" --model-py "$nn/model.py" \
    --training-receipt "$out/train/seed42/gru4rec_sbert_seed42.json" \
    --training-receipt "$out/train/seed43/gru4rec_sbert_seed43.json" \
    --training-receipt "$out/train/seed44/gru4rec_sbert_seed44.json" \
    --output-dir "$out/learned" --summary "$out/learned/learned_summary.json"
python "$nn/analyze.py" --frozen-summary "$out/frozen_summary.json" \
    --learned-summary "$out/learned/learned_summary.json" --output "$out/geometry.json"
```

The rebuilt-input check verifies the user split, the numerical contents of the training and validation sequences, and the ordered article texts before training. The checkpoint records the actual embedding and input hashes for this run. The original input checks remain available for replay with the archived files. Training uses 86,117 examples from 28,518 users and validates on 9,704 examples from 3,195 users. Every validation target has 1,000 fixed negatives.

## Direct sequence scoring

For each selected checkpoint, the direct scorer uses the normalized final GRU state and normalized projected item vectors. Their dot product contains no explicit popularity term. The two scoring rules in Figure 2 instead use only the item side of the trained model. All three rules use the same histories, candidates and targets.

The evaluator stores one-based ranks for the first source-ordered target in each return. Its September files include 30,511 users. The analysis excludes all 11,067 users seen in either the May or July cohort before counting hits. In the resulting 19,444-user cohort there are 40,860 candidates. Reading the unfiltered summary gives a different denominator.

After the learned stage, print your own result without retraining.

```sh
python scripts/paper_results.py --geometry outputs/hm/geometry.json
```

The [paper aggregates](results/paper_results.json) report 112, 106 and 117 hits for seeds 42, 43 and 44. Compute the mean as (112 + 106 + 117) / (3 × 19,444), or 0.5743%. This is a descriptive checkpoint comparison. The GRU was trained for next-item prediction on pre-gap histories and received no additional tuning for the return task.

## September gains by scorer

On a CUDA machine, use the frozen receipts, learned checkpoints and purchase prefixes from the commands above.

```sh
python experiments/temporal_scoring/replay_gains.py --run-dir outputs/hm
```

This runs the archived evaluators for kNN–popularity and equal fusion, checks each completed-window result against the corresponding reference ranking, and writes the paired analysis to `outputs/hm/time_results/analysis.json`. The September contributions are under `learned_september.window`. Training or text encoding on different hardware can change individual ranks. The [published fixed-checkpoint analysis](../temporal_scoring/results/analysis_complete.json) retains the original per-seed counts and intervals.
