#!/usr/bin/env python3
"""Profile which measured coordinates separate hits within the reachable set."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


WINDOWS = ("2020-05", "2020-07", "2020-09")
COORDINATES = ("centroid", "density", "popularity")


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and scores[order[end]] == scores[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    positives = labels.astype(bool)
    n_pos = int(positives.sum())
    n_neg = int(len(labels) - n_pos)
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_auc(
    scores: np.ndarray, labels: np.ndarray, rng: np.random.Generator, n_boot: int
) -> list[float]:
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    draws = np.empty(n_boot, dtype=np.float64)
    for index in range(n_boot):
        sample = np.concatenate(
            [
                rng.choice(positive, len(positive), replace=True),
                rng.choice(negative, len(negative), replace=True),
            ]
        )
        draws[index] = auc(scores[sample], labels[sample])
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--receipts", type=Path, help="Directory containing the three frozen_YYYY-MM.npz files")
    parser.add_argument("--counts-csv", type=Path, help="Export aggregate hit/miss comparisons for the Section 4 AUC analysis")
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260814)
    args = parser.parse_args()

    project = Path(args.project).resolve()
    root = args.receipts or (
        project
        / "experiments/anchor_inclusive_rebuild/results/remote_20260813/results/frozen"
    )
    selection_users: set[str] = set()
    for window in WINDOWS[:2]:
        with np.load(root / f"frozen_{window}.npz", allow_pickle=False) as bundle:
            selection_users.update(bundle["user_ids"].astype(str).tolist())

    report: dict[str, object] = {
        "schema": "hm_air01_reachable_coordinate_profile.v1",
        "history_contract": "ordered duplicate-retaining t<=g_u",
        "definition": "AUC predicts matched frozen-rich kNN+Pop Hit@10 among CDP-reachable targets",
        "bootstrap_resamples": args.bootstrap_resamples,
        "bootstrap_seed": args.seed,
        "windows": {},
    }
    rng = np.random.default_rng(args.seed)
    pair_counts = []
    for window in WINDOWS:
        with np.load(root / f"frozen_{window}.npz", allow_pickle=False) as bundle:
            user_ids = bundle["user_ids"].astype(str)
            report_mask = np.ones(len(user_ids), dtype=bool)
            if window == "2020-09":
                report_mask = np.asarray(
                    [user_id not in selection_users for user_id in user_ids], dtype=bool
                )
            subsets = bundle["subset_names"].astype(str).tolist()
            dominators = bundle["dominators"][:, subsets.index("CDP")]
            ranks = bundle["matched_knn_ranks"]
            coordinates = bundle["target_coordinates"]

        reachable = report_mask & (dominators < 10)
        labels = (ranks[reachable] <= 10).astype(np.int8)
        values = coordinates[reachable]
        coordinate_report = {}
        for index, name in enumerate(COORDINATES):
            scores = values[:, index].astype(np.float64)
            coordinate_report[name] = {
                "hit_median": float(np.median(scores[labels == 1])),
                "miss_median": float(np.median(scores[labels == 0])),
                "hit_auc": auc(scores, labels),
                "hit_auc_ci95": bootstrap_auc(
                    scores, labels, rng, args.bootstrap_resamples
                ),
            }
            if args.counts_csv:
                hits = scores[labels == 1]
                misses = np.sort(scores[labels == 0])
                lower = np.searchsorted(misses, hits, side="left")
                upper = np.searchsorted(misses, hits, side="right")
                pair_counts.append((window, name, len(hits), len(misses), int(lower.sum()),
                                    int((upper - lower).sum()), np.median(hits), np.median(misses)))
        report["windows"][window] = {
            "scope": "selection_disjoint" if window == "2020-09" else "full",
            "reachable_n": int(reachable.sum()),
            "reachable_hits": int(labels.sum()),
            "reachable_misses": int((labels == 0).sum()),
            "coordinates": coordinate_report,
        }

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.counts_csv:
        args.counts_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.counts_csv.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("window", "coordinate", "hits", "misses", "higher_pairs", "tied_pairs", "hit_median", "miss_median"))
            writer.writerows(pair_counts)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
