# How often do similarity near-ties determine blockage?

This check uses the frozen September MiniLM vectors and the completed-window catalog. Among all item–target dominance pairs on blocked targets, it counts pairs with higher popularity and gains of at most a specified tolerance on **both** similarity coordinates. For each target, it then counts the dominators left after dropping those pairs.

The paper rounds coordinates to millionths. This supplementary sensitivity check examines near-ties separately. At a tolerance of 0.001, the primary run counts **60,811 of 34,386,235 pairs (0.177%)**. Removing these pairs leaves **5 of 18,076 blocked targets** with fewer than ten dominators. The [tolerance sweep](results/popularity_near_tie_sensitivity.csv) gives both denominators. A [second catalog chunk size](results/summary_chunk2048.json) gives 60,809 pairs and the same five targets.

[The evaluator](diagnose.py) checks the original cohort, embeddings and reference ranks before the full CUDA computation. The archived summaries record the source hashes from the original runs. The current script verifies its dependencies against the versions in this release. To test the counting rules on CPU, run the following command from the repository root.

```sh
python -m unittest discover experiments/dominance_margins -p 'test_*.py'
```
