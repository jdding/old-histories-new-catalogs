#!/usr/bin/env bash
# Run from any working directory with an activated Python environment.
set -euo pipefail
cd "$(dirname "$0")/.."
out=outputs/hm
usage() {
    cat <<'HELP'
Usage: bash scripts/reproduce.sh STAGE

Local results (no H&M download)
  results      Print the tables and diagnostics using standard Python 3
  check        Regenerate Figure 2 and run the CPU tests (requires C++17)

H&M data
  frozen       Build cohorts and rank items under outputs/hm (set HM_DATA)

After frozen, each of these stages writes aggregate JSON to stdout
  conditioned  Compare hits at equal popularity or for the same article
  grid         Compare five weight settings and compute conditional AUC
  return-day   Compare the first purchase with the full return-day basket
  matched      Compare shoppers with long and short gaps

Model training and evaluation
  learned      Train and score three seeds after frozen
  temporal     Compare time protocols after learned (requires CUDA)

The default stage is check. See REPRODUCING.md for dependencies and outputs.
HELP
}

case "${1:-check}" in
-h|--help|help)
    usage
    ;;
results)
    python3 scripts/paper_results.py
    ;;
check)
    python scripts/paper_results.py
    python figures/plot_gains.py
    test -s outputs/figure2.pdf
    python data_prep/test_pipeline.py
    python -m unittest discover data_prep -p 'test_preparation.py'
    for suite in experiments/*/; do
        if compgen -G "${suite}test_*.py" >/dev/null; then
            python -m unittest discover "$suite" -p 'test_*.py'
        fi
    done
    python -m unittest discover scripts -p 'test_*.py'
    python experiments/matched_dormancy/check_summary.py
    ;;
frozen)
    : "${HM_DATA:?Set HM_DATA to the absolute path of the H&M data directory}"
    [[ "$HM_DATA" = /* && -r "$HM_DATA/articles.csv" && -r "$HM_DATA/transactions_train.csv" ]] ||
        { echo "Expected articles.csv and transactions_train.csv under an absolute HM_DATA path" >&2; exit 1; }
    [[ ! -e "$out" ]] || { echo "$out exists. Choose a fresh checkout for a new run." >&2; exit 1; }
    python -c 'import sentence_transformers'

    mkdir -p "$out"
    python data_prep/build_item_mapping.py --transactions "$HM_DATA/transactions_train.csv" --output "$out/mapping.pkl"
    python data_prep/encode_articles.py --articles "$HM_DATA/articles.csv" --hm-phase2-data "$out/mapping.pkl" --output "$out/embeddings.npy"
    "${CXX:-c++}" -std=c++17 -O2 data_prep/extract_anchor_inclusive.cpp -o "$out/extract"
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
    ;;
return-day)
    python scripts/return_day.py --run-dir "$out"
    ;;
conditioned)
    python scripts/conditional_hits.py --run-dir "$out"
    ;;
matched)
    python scripts/matched_returns.py --run-dir "$out"
    ;;
grid)
    python scripts/fixed_grid.py --run-dir "$out"
    ;;
learned)
    test -s "$out/frozen_summary.json" || { echo "Run the frozen stage before learned." >&2; exit 1; }
    [[ ! -e "$out/training" && ! -e "$out/train" ]] || { echo "Training output exists" >&2; exit 1; }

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
    python scripts/paper_results.py --geometry "$out/geometry.json"
    ;;
temporal)
    test -s "$out/learned/learned_summary.json" || { echo "Run the learned stage before temporal." >&2; exit 1; }
    python experiments/temporal_scoring/replay_gains.py --run-dir "$out"
    ;;
*)
    usage >&2
    exit 2
    ;;
esac
