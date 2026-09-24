# Fixed September Robustness Checks

This directory contains the paper-facing code and aggregate evidence for the
fixed scorer, density-bandwidth, and encoder comparisons. It also records the
five positive C/D/P fusion settings evaluated in May, July, and September.

Run the data-free synthetic and integrity tests from the repository root:

```bash
python3 -m unittest discover experiments/review_robustness_20260923 -p 'test_*.py'
```

`evaluate.py` computes full-catalog C/D/P dominance and two external rankings
on the same September cohort. `encode.py` implements the pinned BGE encoding;
`provenance.py` and `model_tree.json` bind its model revision and assets.
`analyze.py` reconstructs the aggregate arm metrics and paired transitions
from user-level receipts. The encoder additionally requires
`sentence-transformers` for a full run.

The released `results/` files contain only aggregate rows:

- `within_family_summary.json`: five fixed positive fusion settings and the
  equal-weight Hit@10, with zero blocked hits in every setting/window.
- `minilm_verified/summary.json` and `bge/summary.json`: all prespecified
  bandwidth and scorer arms, including score denominators and source hashes.
- `analysis.json`: reconstructed arm rows and MiniLM/BGE reachability
  transitions.

Full replay needs the public H&M data, the original 13-field serialization,
the registered September cohort bundle, and the specified item embeddings.
The bundle, product texts, user-level arrays, and model weights are not
redistributed. The aggregate JSON files support checking the reported values,
but do not independently reconstruct user-level transitions without those
inputs. The provided tests exercise computation and input-integrity checks
with synthetic data only.
