# How much does the item encoder matter?

The September comparison holds the 19,444 returning shoppers, 40,860 candidates and completed-window purchase counts fixed. Replacing MiniLM with BGE changes 735 reachability labels at the main bandwidth of 0.25. The [paired results](results/analysis.json) also report the effect of varying the bandwidth and scoring rule.

| Results | Interpretation |
| --- | --- |
| [MiniLM](results/minilm_verified/summary.json) and [BGE](results/bge/summary.json) | Blockage, ranks and hit rates with each encoder |
| [Five positive fusions](results/within_family_summary.json) | With frozen MiniLM vectors, none of the five weight settings retrieves a blocked target in any of the three windows. |
| [Grid comparison](../anchor_inclusive_rebuild/results/grid.json) | Counts of purchases recovered by at least one setting or by the setting chosen on earlier windows |

## Running the comparison

[encode.py](encode.py) encodes the 13 product fields with `sentence-transformers`. [provenance.py](provenance.py) verifies the BGE revision and [model files](model_tree.json). [evaluate.py](evaluate.py) scores the full catalog and counts dominators. [analyze.py](analyze.py) pairs each shopper’s results across encoders.

Replaying the original comparison requires the H&M data and the exact September cohort, serialized item texts and embeddings identified by the input hashes. The repository distributes aggregate results. The [standard frozen stage](../../REPRODUCING.md#rebuild-cohorts-and-frozen-scores-from-hm) regenerates MiniLM inputs, which can differ from the original files.

Run the synthetic scoring and file-integrity tests on CPU from the repository root.

```sh
python3 -m unittest discover experiments/encoder_sensitivity -p 'test_*.py'
```
