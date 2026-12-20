#!/usr/bin/env python3
"""Audit AIR-01 paired outcomes and issue the registered headroom decision."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


WINDOWS = ("2020-05", "2020-07", "2020-09")
SELECTION_WINDOWS = ("2020-05", "2020-07")
TEST_WINDOW = "2020-09"
K_VALUES = (1, 5, 10, 20)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def metric_arrays(ranks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hit = (ranks <= 10).astype(np.float64)
    ndcg = np.where(hit > 0, 1.0 / np.log2(ranks.astype(np.float64) + 1.0), 0.0)
    return hit, ndcg


def metrics(ranks: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float | int]:
    if mask is not None:
        ranks = ranks[mask]
    hit, ndcg = metric_arrays(ranks)
    return {"n": int(len(ranks)), "hit10": float(hit.mean()), "ndcg10": float(ndcg.mean())}


def paired_interval(values: np.ndarray, seed: int, n_boot: int = 1000) -> dict[str, Any]:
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


def interval_strictly_positive(result: dict[str, Any]) -> bool:
    return float(result["ci95"][0]) > 0.0


def interval_strictly_negative(result: dict[str, Any]) -> bool:
    return float(result["ci95"][1]) < 0.0


def select_baselines(frozen: dict[str, dict[str, Any]]) -> dict[str, Any]:
    method_names = frozen[SELECTION_WINDOWS[0]]["method_names"]
    families = ("mean", "knn", "kde", "ckernel")
    selections = {}
    for family in families:
        candidates = [name for name in method_names if name.startswith(f"{family}:")]
        ranking = []
        for name in candidates:
            per_window = []
            for window in SELECTION_WINDOWS:
                index = frozen[window]["method_names"].index(name)
                per_window.append(metrics(frozen[window]["ranks"][:, index]))
            ranking.append({
                "method": name,
                "macro_ndcg10": float(np.mean([row["ndcg10"] for row in per_window])),
                "macro_hit10": float(np.mean([row["hit10"] for row in per_window])),
            })
        ranking.sort(key=lambda row: (-row["macro_ndcg10"], -row["macro_hit10"], row["method"]))
        selections[family] = {"selected": ranking[0], "ranking": ranking}
    return selections


def load_frozen(summary_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("run_scope") != "full":
        raise ValueError("frozen summary is not full")
    windows = {}
    for window in WINDOWS:
        receipt = Path(summary["windows"][window]["receipt"])
        if not receipt.is_absolute():
            receipt = summary_path.parent / receipt
        if sha256_file(receipt) != summary["windows"][window]["receipt_sha256"]:
            raise ValueError(f"frozen receipt hash mismatch: {window}")
        with np.load(receipt, allow_pickle=False) as bundle:
            windows[window] = {name: np.asarray(bundle[name]) for name in bundle.files}
        windows[window]["method_names"] = windows[window]["method_names"].astype(str).tolist()
        windows[window]["subset_names"] = windows[window]["subset_names"].astype(str).tolist()
    return summary, windows


def load_learned(summary_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]]]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("run_scope") != "full":
        raise ValueError("learned summary is not full")
    if set(summary["seeds"]) != {"42", "43", "44"}:
        raise ValueError("Expected three learned seeds (42, 43, 44)")
    seeds = {}
    for seed, seed_row in summary["seeds"].items():
        seeds[seed] = {}
        for window in WINDOWS:
            receipt = Path(seed_row["windows"][window]["receipt"])
            if not receipt.is_absolute():
                receipt = summary_path.parent / receipt
            if sha256_file(receipt) != seed_row["windows"][window]["receipt_sha256"]:
                raise ValueError(f"learned receipt hash mismatch: {seed}/{window}")
            with np.load(receipt, allow_pickle=False) as bundle:
                seeds[seed][window] = {name: np.asarray(bundle[name]) for name in bundle.files}
    return summary, seeds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen-summary", required=True)
    parser.add_argument("--learned-summary", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    frozen_summary_path = Path(args.frozen_summary).resolve()
    learned_summary_path = Path(args.learned_summary).resolve()
    frozen_summary, frozen = load_frozen(frozen_summary_path)
    learned_summary, learned = load_learned(learned_summary_path)
    if frozen_summary["manifest_sha256"] != learned_summary["manifest_sha256"]:
        raise ValueError("frozen and learned runs use different prepared manifests")
    selections = select_baselines(frozen)
    selection_users = set(frozen["2020-05"]["user_ids"].astype(str)) | set(frozen["2020-07"]["user_ids"].astype(str))
    report: dict[str, Any] = {}
    all_frozen_bottleneck = True
    all_retrieval_headroom = True
    learned_reduces_all = True

    for window_index, window in enumerate(WINDOWS):
        f = frozen[window]
        uids = f["user_ids"].astype(str)
        mask = np.ones(len(uids), dtype=bool)
        if window == TEST_WINDOW:
            mask = np.asarray([uid not in selection_users for uid in uids], dtype=bool)
        cdp = f["dominators"][:, f["subset_names"].index("CDP")]
        frozen_dominance = {str(k): float((cdp[mask] >= k).mean()) for k in K_VALUES}
        frozen_rank = f["matched_knn_ranks"]
        reachable = cdp < 10
        hits = frozen_rank <= 10
        reachable_masked = reachable & mask
        hit_masked = hits & mask
        reachable_miss = float((~hits[reachable_masked]).mean()) if reachable_masked.any() else 0.0
        hit_coverage = float((reachable & hits & mask).sum() / hit_masked.sum()) if hit_masked.any() else 0.0
        baseline_metrics = {"popularity": metrics(f["ranks"][:, f["method_names"].index("popularity")], mask)}
        for family, selection in selections.items():
            name = selection["selected"]["method"]
            baseline_metrics[family] = {"config": name, **metrics(f["ranks"][:, f["method_names"].index(name)], mask)}

        learned_rows = []
        learned_geometry_ranks = []
        learned_direct_ranks = []
        learned_counts = []
        for seed in sorted(learned, key=int):
            row = learned[seed][window]
            if not np.array_equal(row["user_ids"].astype(str), uids):
                raise ValueError(f"learned/frozen user mismatch: {seed}/{window}")
            if not np.array_equal(row["catalog_articles"], f["catalog_articles"]):
                raise ValueError(f"learned/frozen catalog mismatch: {seed}/{window}")
            if not np.array_equal(row["target_indices"], f["target_indices"]):
                raise ValueError(f"learned/frozen target mismatch: {seed}/{window}")
            if (row["direct_ranks"].shape != uids.shape
                    or not np.issubdtype(row["direct_ranks"].dtype, np.integer)
                    or not np.all((row["direct_ranks"] >= 1) &
                                  (row["direct_ranks"] <= len(f["catalog_articles"])))):
                raise ValueError(f"Invalid one-based direct ranks: {seed}/{window}")
            learned_geometry_ranks.append(row["geometry_ranks"].astype(np.int64))
            learned_direct_ranks.append(row["direct_ranks"].astype(np.int64))
            learned_counts.append(row["dominators"].astype(np.int64))
            learned_rows.append({
                "seed": int(seed),
                "direct": metrics(row["direct_ranks"], mask),
                "direct_hits": int(np.count_nonzero(row["direct_ranks"][mask] <= 10)),
                "geometry": metrics(row["geometry_ranks"], mask),
                "cdp_ge_10": float((row["dominators"][mask] >= 10).mean()),
            })
        geometry = np.stack(learned_geometry_ranks, axis=1)
        direct = np.stack(learned_direct_ranks, axis=1)
        learned_cdp = np.stack(learned_counts, axis=1)
        frozen_hit, frozen_ndcg = metric_arrays(frozen_rank)
        learned_hit = np.mean([metric_arrays(geometry[:, index])[0] for index in range(geometry.shape[1])], axis=0)
        learned_ndcg = np.mean([metric_arrays(geometry[:, index])[1] for index in range(geometry.shape[1])], axis=0)
        dominance_delta = (learned_cdp >= 10).mean(axis=1) - (cdp >= 10).astype(float)
        paired = {
            "geometry_minus_frozen_hit10": paired_interval((learned_hit - frozen_hit)[mask], 7100 + window_index),
            "geometry_minus_frozen_ndcg10": paired_interval((learned_ndcg - frozen_ndcg)[mask], 7200 + window_index),
            "learned_minus_frozen_cdp_ge_10": paired_interval(dominance_delta[mask], 7300 + window_index),
        }
        direct_hit = np.mean([metric_arrays(direct[:, index])[0] for index in range(direct.shape[1])], axis=0)
        direct_ndcg = np.mean([metric_arrays(direct[:, index])[1] for index in range(direct.shape[1])], axis=0)
        learned_reduces = interval_strictly_negative(
            paired["learned_minus_frozen_cdp_ge_10"]
        )
        learned_reduces_all &= learned_reduces
        all_frozen_bottleneck &= frozen_dominance["10"] > 0.80
        all_retrieval_headroom &= reachable_miss > 0.50
        report[window] = {
            "report_scope": "selection_disjoint" if window == TEST_WINDOW else "full",
            "n": int(mask.sum()),
            "catalog_size": len(f["catalog_articles"]),
            "excluded_users": int((~mask).sum()),
            "frozen_cdp_dominance": frozen_dominance,
            "frozen_reachable": {
                "fraction": float(reachable[mask].mean()),
                "observed_hits_captured": hit_coverage,
                "miss_rate_within_reachable": reachable_miss,
            },
            "selected_baselines": baseline_metrics,
            "learned_by_seed": learned_rows,
            "learned_mean": {
                "direct": {
                    "n": int(mask.sum()),
                    "hit10": float(direct_hit[mask].mean()),
                    "ndcg10": float(direct_ndcg[mask].mean()),
                },
                "geometry": {
                    "n": int(mask.sum()),
                    "hit10": float(learned_hit[mask].mean()),
                    "ndcg10": float(learned_ndcg[mask].mean()),
                },
                "cdp_ge_10": float((learned_cdp[mask] >= 10).mean()),
            },
            "paired": paired,
        }

    september = report[TEST_WINDOW]["paired"]
    september_retrieval_positive = (
        interval_strictly_positive(september["geometry_minus_frozen_hit10"])
        and interval_strictly_positive(september["geometry_minus_frozen_ndcg10"])
    )
    retrain_warranted = learned_reduces_all and september_retrieval_positive
    if all_frozen_bottleneck and all_retrieval_headroom and retrain_warranted:
        verdict = "MATCHED_RETRAIN_POSITIVE"
    elif all_frozen_bottleneck and all_retrieval_headroom:
        verdict = "MATCHED_RETRAIN_NO_PROMOTION"
    else:
        verdict = "FROZEN_DIAGNOSTIC_NOT_STABLE"
    payload = {
        "schema": "ohnc_aigru02_decision.v1",
        "verdict": verdict,
        "checks": {
            "representation_headroom": all_frozen_bottleneck,
            "retrieval_headroom": all_retrieval_headroom,
            "matched_gru_reduces_dominance_all_windows_ci95_below_zero": learned_reduces_all,
            "matched_gru_selection_disjoint_september_retrieval_ci95_above_zero": september_retrieval_positive,
            "paper_admission_gate": retrain_warranted,
        },
        "selection": selections,
        "windows": report,
        "inputs": {
            "frozen_summary": str(frozen_summary_path),
            "frozen_summary_sha256": sha256_file(frozen_summary_path),
            "learned_summary": str(learned_summary_path),
            "learned_summary_sha256": sha256_file(learned_summary_path),
        },
        "claim_boundary": "This fixed-family anchor-inclusive retraining supports a paper-facing geometry intervention only when the paper-admission gate passes; it is not a new method or a broad neural comparison.",
    }
    atomic_json(Path(args.output).resolve(), payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
