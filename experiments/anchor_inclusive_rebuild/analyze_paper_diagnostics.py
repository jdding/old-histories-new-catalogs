#!/usr/bin/env python3
"""Measure reachability and retrieval using histories through the last pre-gap purchase."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


WINDOWS = ("2020-05", "2020-07", "2020-09")


def metric_arrays(ranks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hit = (ranks <= 10).astype(np.float64)
    ndcg = np.where(hit > 0, 1.0 / np.log2(ranks.astype(np.float64) + 1.0), 0.0)
    return hit, ndcg


def summary(ranks: np.ndarray, mask: np.ndarray) -> dict[str, float | int]:
    hit, ndcg = metric_arrays(ranks)
    return {
        "n": int(mask.sum()),
        "hit10": float(hit[mask].mean()),
        "ndcg10": float(ndcg[mask].mean()),
    }


def paired_interval(values: np.ndarray, seed: int, n_boot: int = 2000) -> dict:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for index in range(n_boot):
        sample = rng.integers(0, len(values), size=len(values))
        draws[index] = values[sample].mean()
    return {
        "mean": float(values.mean()),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "n": int(len(values)),
        "bootstrap_resamples": n_boot,
    }


def average_ranks(rank_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hits = []
    ndcgs = []
    for column in range(rank_matrix.shape[1]):
        hit, ndcg = metric_arrays(rank_matrix[:, column])
        hits.append(hit)
        ndcgs.append(ndcg)
    return np.mean(hits, axis=0), np.mean(ndcgs, axis=0)


def average_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = average_rank(np.asarray(x))
    ry = average_rank(np.asarray(y))
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as bundle:
        return {name: np.asarray(bundle[name]) for name in bundle.files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    project = Path(args.project).resolve()
    experiment = project / "experiments/anchor_inclusive_rebuild"
    result_root = experiment / "results/remote_20260813/results"

    selection_users: set[str] = set()
    for window in ("2020-05", "2020-07"):
        frozen = load_npz(result_root / "frozen" / f"frozen_{window}.npz")
        selection_users.update(frozen["user_ids"].astype(str).tolist())

    report: dict[str, object] = {
        "schema": "hm_air01_paper_diagnostics.v1",
        "history_contract": "ordered duplicate-retaining t<=g_u",
        "september_used_for_selection": False,
        "windows": {},
    }

    for window_index, window in enumerate(WINDOWS):
        prepared = load_npz(experiment / "prepared_v2" / f"air01_{window}.npz")
        frozen = load_npz(result_root / "frozen" / f"frozen_{window}.npz")
        uids = frozen["user_ids"].astype(str)
        report_mask = np.ones(len(uids), dtype=bool)
        if window == "2020-09":
            report_mask = np.asarray([uid not in selection_users for uid in uids], dtype=bool)
        strict = frozen["strict_with_mapped_boundary"].astype(bool)
        groups = {
            "report": report_mask,
            "strict_retained": report_mask & strict,
            "newly_admitted": report_mask & ~strict,
        }

        target_rows = prepared["catalog_rows"][prepared["target_indices"]]
        repeat = np.zeros(len(uids), dtype=bool)
        offsets = prepared["full_history_offsets"]
        rows = prepared["full_history_rows"]
        for user_index, target_row in enumerate(target_rows):
            repeat[user_index] = bool(
                np.any(rows[offsets[user_index] : offsets[user_index + 1]] == target_row)
            )

        names = frozen["method_names"].astype(str).tolist()
        subsets = frozen["subset_names"].astype(str).tolist()
        cdp = frozen["dominators"][:, subsets.index("CDP")].astype(np.int64)
        frozen_rank = frozen["matched_knn_ranks"].astype(np.int64)
        frozen_hit, frozen_ndcg = metric_arrays(frozen_rank)
        reachable = cdp < 10

        learned = []
        for seed in (42, 43, 44):
            row = load_npz(result_root / "learned" / f"learned_seed{seed}_{window}.npz")
            if not np.array_equal(row["user_ids"].astype(str), uids):
                raise ValueError(f"user mismatch for {window}/seed{seed}")
            learned.append(row)
        learned_ranks = np.stack([row["geometry_ranks"] for row in learned], axis=1)
        learned_dominators = np.stack([row["dominators"] for row in learned], axis=1)
        learned_hit, learned_ndcg = average_ranks(learned_ranks)
        learned_dom_indicator = (learned_dominators >= 10).mean(axis=1)

        group_report = {}
        for name, mask in groups.items():
            hit_mask = (frozen_rank <= 10) & mask
            reachable_mask = reachable & mask
            group_report[name] = {
                "n": int(mask.sum()),
                "share": float(mask.sum() / report_mask.sum()),
                "exact_repeat_rate": float(repeat[mask].mean()),
                "frozen_cdp_ge_10": float((cdp[mask] >= 10).mean()),
                "frozen_reachable_hit_capture": float(
                    ((reachable & (frozen_rank <= 10) & mask).sum() / hit_mask.sum())
                    if hit_mask.any() else 0.0
                ),
                "frozen_reachable_miss_rate": float(
                    ((frozen_rank[reachable_mask] > 10).mean()) if reachable_mask.any() else 0.0
                ),
                "frozen_matched": summary(frozen_rank, mask),
                "learned_geometry": {
                    "hit10": float(learned_hit[mask].mean()),
                    "ndcg10": float(learned_ndcg[mask].mean()),
                    "cdp_ge_10": float(learned_dom_indicator[mask].mean()),
                },
                "learned_minus_frozen": {
                    "hit10": paired_interval(learned_hit[mask] - frozen_hit[mask], 11000 + window_index * 10 + len(name)),
                    "ndcg10": paired_interval(learned_ndcg[mask] - frozen_ndcg[mask], 12000 + window_index * 10 + len(name)),
                    "cdp_ge_10": paired_interval(learned_dom_indicator[mask] - (cdp[mask] >= 10), 13000 + window_index * 10 + len(name)),
                },
            }

        selected = {"mean": "mean:a=0.75", "knn": "knn:a=0.6", "kde": "kde:a=0.6"}
        scorer_pairs = {}
        for left, right in (("knn", "mean"), ("knn", "kde")):
            left_rank = frozen["ranks"][:, names.index(selected[left])]
            right_rank = frozen["ranks"][:, names.index(selected[right])]
            left_hit, left_ndcg = metric_arrays(left_rank)
            right_hit, right_ndcg = metric_arrays(right_rank)
            scorer_pairs[f"{left}_minus_{right}"] = {
                "hit10": paired_interval((left_hit - right_hit)[report_mask], 14000 + window_index * 10 + len(right)),
                "ndcg10": paired_interval((left_ndcg - right_ndcg)[report_mask], 15000 + window_index * 10 + len(right)),
            }

        seed_response = []
        catalog_size = len(frozen["catalog_articles"])
        for seed, row in zip((42, 43, 44), learned):
            learned_rank = row["geometry_ranks"].astype(np.int64)
            learned_dom = row["dominators"].astype(np.int64)
            log_dom_reduction = np.log1p(cdp) - np.log1p(learned_dom)
            normalized_rank_response = (frozen_rank - learned_rank) / max(catalog_size - 1, 1)
            mask = report_mask
            cross = mask & (cdp >= 10) & (learned_dom < 10)
            stay_dominated = mask & (cdp >= 10) & (learned_dom >= 10)
            seed_response.append(
                {
                    "seed": seed,
                    "spearman_log_dominator_vs_rank_response": spearman(
                        log_dom_reduction[mask], normalized_rank_response[mask]
                    ),
                    "crossed_to_reachable_n": int(cross.sum()),
                    "crossed_to_reachable_hit_delta": float(
                        (
                            (learned_rank[cross] <= 10).astype(np.float64)
                            - (frozen_rank[cross] <= 10).astype(np.float64)
                        ).mean()
                    ) if cross.any() else 0.0,
                    "stay_dominated_n": int(stay_dominated.sum()),
                    "stay_dominated_hit_delta": float(
                        (
                            (learned_rank[stay_dominated] <= 10).astype(np.float64)
                            - (frozen_rank[stay_dominated] <= 10).astype(np.float64)
                        ).mean()
                    ) if stay_dominated.any() else 0.0,
                }
            )

        report["windows"][window] = {
            "scope": "selection_disjoint" if window == "2020-09" else "full",
            "groups": group_report,
            "scorer_pairs": scorer_pairs,
            "representation_response_by_seed": seed_response,
        }

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
