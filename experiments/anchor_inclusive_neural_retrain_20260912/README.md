# Protocol-Matched Geometry Intervention

The active intervention trains three GRU4Rec-SBERT projections on ordered,
duplicate-retaining May/July histories through each user's gap-start event
(`t <= g_u`). Return targets and September outcomes are not used for training
or checkpoint selection. The fixed item projections are evaluated with the
same full-catalog kNN--popularity scorer as the frozen geometry.

Core files:

- `prepare_sequences.py`: user-disjoint calibration sequences.
- `model.py` and `train.py`: shared 384-to-128 item projection and training.
- `evaluate.py`: full-catalog frozen-scorer evaluation.
- `analyze.py`: paired metrics, confidence intervals, and admission checks.
- `analyze_transitions.py`: complete B/R transition accounting.
- `results/paper_results.json`: compact paper-facing three-seed results.

The retained aggregate summary excludes user-level arrays and checkpoints.
