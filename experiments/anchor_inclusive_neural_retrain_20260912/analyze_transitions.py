#!/usr/bin/env python3
"""Break down the change in Hit@10 by reachability before and after training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


WINDOWS = ("2020-05", "2020-07", "2020-09")
SEEDS = (42, 43, 44)
GROUPS = ("B->B", "B->R", "R->B", "R->R")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: np.asarray(data[name]) for name in data.files}


def transition_masks(frozen_dom: np.ndarray, learned_dom: np.ndarray) -> dict[str, np.ndarray]:
    frozen_blocked = frozen_dom >= 10
    learned_blocked = learned_dom >= 10
    masks = {
        "B->B": frozen_blocked & learned_blocked,
        "B->R": frozen_blocked & ~learned_blocked,
        "R->B": ~frozen_blocked & learned_blocked,
        "R->R": ~frozen_blocked & ~learned_blocked,
    }
    if not np.all(np.stack(list(masks.values())).sum(axis=0) == 1):
        raise ValueError("transition partition is not exhaustive")
    return masks


def account(
    frozen_rank: np.ndarray,
    learned_rank: np.ndarray,
    frozen_dom: np.ndarray,
    learned_dom: np.ndarray,
) -> tuple[dict[str, dict[str, float | int | None]], dict[str, np.ndarray]]:
    frozen_hit = frozen_rank <= 10
    learned_hit = learned_rank <= 10
    delta = learned_hit.astype(float) - frozen_hit.astype(float)
    rows: dict[str, dict[str, float | int | None]] = {}
    contributions: dict[str, np.ndarray] = {}
    for group, mask in transition_masks(frozen_dom, learned_dom).items():
        n = int(mask.sum())
        gained = int((mask & ~frozen_hit & learned_hit).sum())
        lost = int((mask & frozen_hit & ~learned_hit).sum())
        rows[group] = {
            "n": n,
            "gained": gained,
            "lost": lost,
            "retained": int((mask & frozen_hit & learned_hit).sum()),
            "net": gained - lost,
            "within_delta_pp": 100 * (gained - lost) / n if n else None,
            "contribution_pp": 100 * (gained - lost) / len(frozen_hit),
        }
        contributions[group] = np.where(mask, delta, 0.0)
    if sum(int(row["net"]) for row in rows.values()) != int(delta.sum()):
        raise ValueError("net accounting does not recover total hit change")
    return rows, contributions


def bootstrap(values: np.ndarray, seed: int, draws: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    means = np.empty((draws, values.shape[1]), dtype=float)
    for index in range(draws):
        means[index] = values[rng.integers(0, len(values), len(values))].mean(axis=0)
    return np.quantile(means, [0.025, 0.975], axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-dir", required=True)
    parser.add_argument("--learned-dir", required=True)
    parser.add_argument("--decision", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = parser.parse_args()
    frozen_dir = Path(args.frozen_dir).resolve()
    learned_dir = Path(args.learned_dir).resolve()
    decision_path = Path(args.decision).resolve()
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(output_dir)

    frozen = {window: load_npz(frozen_dir / f"frozen_{window}.npz") for window in WINDOWS}
    selection_users = set(frozen["2020-05"]["user_ids"].astype(str)) | set(frozen["2020-07"]["user_ids"].astype(str))
    report = {
        "schema": "ohnc_aigru02_transition_analysis.v1",
        "seeds": list(SEEDS),
        "bootstrap_unit": "user after seed averaging",
        "bootstrap_resamples": args.bootstrap_resamples,
        "windows": {},
        "inputs": {"decision": str(decision_path), "decision_sha256": sha256_file(decision_path)},
    }
    summary_rows: list[dict] = []
    seed_rows: list[dict] = []
    for window_index, window in enumerate(WINDOWS):
        base = frozen[window]
        mask = np.ones(len(base["user_ids"]), dtype=bool)
        if window == "2020-09":
            mask = np.asarray([uid not in selection_users for uid in base["user_ids"].astype(str)])
        subset_names = base["subset_names"].astype(str).tolist()
        frozen_dom = base["dominators"][:, subset_names.index("CDP")][mask]
        frozen_rank = base["matched_knn_ranks"][mask]
        per_seed_vectors = []
        grouped = {group: [] for group in GROUPS}
        for seed in SEEDS:
            learned_path = learned_dir / f"learned_seed{seed}_{window}.npz"
            learned = load_npz(learned_path)
            for field in ("user_ids", "catalog_articles", "target_indices"):
                if not np.array_equal(base[field], learned[field]):
                    raise ValueError(f"identity mismatch: {seed}/{window}/{field}")
            rows, contributions = account(
                frozen_rank,
                learned["geometry_ranks"][mask],
                frozen_dom,
                learned["dominators"][mask],
            )
            per_seed_vectors.append(np.column_stack([contributions[group] for group in GROUPS]))
            for group in GROUPS:
                grouped[group].append(rows[group])
                seed_rows.append({"window": window, "seed": seed, "group": group, **rows[group]})
        per_user = np.mean(per_seed_vectors, axis=0)
        intervals = 100 * bootstrap(per_user, 20260912 + window_index, args.bootstrap_resamples)
        recovered = 100 * per_user.sum(axis=1).mean()
        expected = 100 * decision["windows"][window]["paired"]["geometry_minus_frozen_hit10"]["mean"]
        if not np.isclose(recovered, expected, atol=1e-12):
            raise ValueError(f"decision reconciliation failed: {window}")
        window_report = {"n": int(mask.sum()), "groups": {}, "delta_hit_pp": recovered}
        for index, group in enumerate(GROUPS):
            rows = grouped[group]
            means = {field: float(np.mean([float(row[field]) for row in rows])) for field in ("n", "gained", "lost", "retained", "net", "contribution_pp")}
            means["population_percent"] = 100 * means["n"] / mask.sum()
            means["within_delta_pp"] = 100 * means["net"] / means["n"] if means["n"] else None
            means["ci95_contribution_pp"] = intervals[:, index].tolist()
            window_report["groups"][group] = means
            summary_rows.append({
                "window": window,
                "group": group,
                **{field: means[field] for field in ("n", "gained", "lost", "retained", "net", "contribution_pp")},
                "ci_low_pp": float(intervals[0, index]),
                "ci_high_pp": float(intervals[1, index]),
            })
        report["windows"][window] = window_report

    output_dir.mkdir(parents=True)
    for filename, rows in (("transition_summary.csv", summary_rows), ("transition_by_seed.csv", seed_rows)):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output_dir / "analysis.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["windows"], indent=2))


if __name__ == "__main__":
    main()
