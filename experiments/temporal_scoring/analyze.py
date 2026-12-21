"""Source-bound paired analysis of time/scorer diagnostic sensitivity."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.anchor_inclusive_neural_retrain_20260912.analyze_transitions import account, bootstrap, load_npz, sha256_file
from experiments.anchor_inclusive_rebuild.run_frozen_rebuild import atomic_json

ARMS = ("window", "prior_pop", "prior_seen")
SCORERS = ("knn", "cdp")
WINDOWS = ("2020-05", "2020-07", "2020-09")
SEEDS = (42, 43, 44)
GROUPS = ("B->B", "B->R", "R->B", "R->R")


def outcomes(ranks):
    hit = ranks <= 10
    ndcg = np.where(hit, 1 / np.log2(ranks.astype(float) + 1), 0.)
    return hit.astype(float), ndcg


def profile(data, scorer):
    rank = data["ranks"][:, scorer]
    hit, ndcg = outcomes(rank)
    present = data["target_present"]
    if np.any(hit[~present]) or np.any(data["dominators"][~present] != -1):
        raise ValueError("unavailable target is not an undefined-certificate miss")
    reachable = present & (data["dominators"] < 10)
    blocked = present & (data["dominators"] >= 10)
    if scorer == 1 and np.any(hit[blocked]):
        raise ValueError("equal CDP has a blocked hit")
    return {"n": len(rank), "available_targets_n": int(present.sum()),
            "target_coverage_percent": float(100 * present.mean()),
            "unavailable_targets_n": int((~present).sum()),
            "zero_count_users_percent": float(100 * data["zero_count"].mean()),
            "candidate_count_min_median_max": [int(data["candidate_n"].min()), float(np.median(data["candidate_n"])), int(data["candidate_n"].max())],
            "blocked_percent_among_available": float(100 * blocked.sum() / present.sum()) if present.any() else None,
            "hit10_full_cohort": float(hit.mean()), "ndcg10_full_cohort": float(ndcg.mean()),
            "hit_capture_percent": float(100 * hit[reachable].sum() / hit.sum()) if hit.any() else None,
            "reachable_miss_percent": float(100 * (1 - hit[reachable].mean())) if reachable.any() else None,
            "blocked_hits": int(hit[blocked].sum())}


def paired_time(base, arm, scorer, seed):
    if not np.array_equal(base["user_ids"], arm["user_ids"]) or not np.array_equal(base["target_indices"], arm["target_indices"]):
        raise ValueError("temporal arm changes reporting identities")
    eligible = arm["target_present"]
    before_hit, before_ndcg = outcomes(base["ranks"][:, scorer])
    after_hit, after_ndcg = outcomes(arm["ranks"][:, scorer])
    full = np.column_stack((100 * (after_hit - before_hit), after_ndcg - before_ndcg))
    matched = np.column_stack((100 * ((arm["dominators"] >= 10).astype(float) - (base["dominators"] >= 10)),
                               full[:, 0], full[:, 1]))[eligible]
    return {"eligible_pair_n": int(eligible.sum()),
            "window_baseline_on_eligible": {"blocked_percent": float(100 * (base["dominators"][eligible] >= 10).mean()) if eligible.any() else None,
                                           "hit10": float(before_hit[eligible].mean()) if eligible.any() else None},
            "eligible_difference_columns": ["blocked_pp", "hit10_pp", "ndcg10"],
            "eligible_mean_difference": matched.mean(0).tolist() if len(matched) else None,
            "eligible_ci95": bootstrap(matched, seed, 2000).T.tolist() if len(matched) else None,
            "full_cohort_difference_columns": ["hit10_pp", "ndcg10"],
            "full_cohort_mean_difference": full.mean(0).tolist(),
            "full_cohort_ci95": bootstrap(full, seed + 1, 2000).T.tolist()}


def learned_gain(base, learned, scorer, seed):
    n = len(base["user_ids"])
    eligible = base["target_present"]
    if not eligible.any():
        raise ValueError("no eligible targets for a certificate transition comparison")
    grouped = {g: [] for g in GROUPS}
    per_seed, vectors = [], []
    for item in learned:
        for key in ("user_ids", "target_indices", "target_present", "catalog_articles"):
            if not np.array_equal(base[key], item[key]):
                raise ValueError(f"learned comparison changes {key}")
        rows, contribution = account(base["ranks"][eligible, scorer], item["ranks"][eligible, scorer],
                                     base["dominators"][eligible], item["dominators"][eligible])
        vec = np.zeros((n, 4))
        for index, g in enumerate(GROUPS):
            row = rows[g]
            row["contribution_pp"] = 100 * row["net"] / n
            grouped[g].append(row)
            vec[eligible, index] = contribution[g]
        old_hit, old_ndcg = outcomes(base["ranks"][:, scorer])
        new_hit, new_ndcg = outcomes(item["ranks"][:, scorer])
        if not np.isclose(vec.sum(1).mean(), (new_hit - old_hit).mean(), atol=1e-12, rtol=0):
            raise ValueError("four-way contributions do not recover full-cohort gain")
        vectors.append(np.column_stack((100 * (new_hit - old_hit), new_ndcg - old_ndcg,
                                        100 * vec, 100 * ((item["dominators"] >= 10).astype(float) - (base["dominators"] >= 10)))))
        per_seed.append({"profile": profile(item, scorer), "groups": rows,
                         "hit10_delta_pp": float(100 * (new_hit - old_hit).mean())})
    user_means = np.mean(vectors, axis=0)
    intervals = bootstrap(user_means, seed, 2000).T
    groups = {}
    for index, g in enumerate(GROUPS):
        rows = grouped[g]
        values = {key: float(np.mean([row[key] for row in rows])) for key in ("n", "gained", "lost", "retained", "net", "contribution_pp")}
        values["population_percent_full_cohort"] = 100 * values["n"] / n
        values["within_group_delta_pp"] = 100 * values["net"] / values["n"] if values["n"] else None
        values["ci95_contribution_pp"] = intervals[index + 2].tolist()
        groups[g] = values
    profiles = [row["profile"] for row in per_seed]
    misses = [row["reachable_miss_percent"] for row in profiles]
    return {"n": n, "eligible_targets_n": int(eligible.sum()), "unavailable_targets_n": int((~eligible).sum()),
            "unavailable_contribution_pp": 0., "per_seed_order": list(SEEDS), "per_seed": per_seed,
            "mean_hit10_delta_pp": float(user_means[:, 0].mean()), "ci95_hit10_delta_pp": intervals[0].tolist(),
            "mean_ndcg10_delta": float(user_means[:, 1].mean()), "ci95_ndcg10_delta": intervals[1].tolist(),
            "groups": groups,
            "mean_learned_reachable_miss_percent": float(np.mean(misses)) if all(v is not None for v in misses) else None,
            "mean_learned_blocked_percent_among_available": float(np.mean([row["blocked_percent_among_available"] for row in profiles])),
            "blocked_difference_full_cohort_pp": float(user_means[:, 6].mean()),
            "blocked_difference_ci95_pp": intervals[6].tolist(),
            "blocked_difference_eligible_pp": float(user_means[eligible, 6].mean()),
            "blocked_difference_eligible_ci95_pp": bootstrap(user_means[eligible, 6:7], seed, 2000)[:, 0].tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data, sources, replay = {}, {}, []
    for kind in ("frozen", "learned"):
        summary_path = args.results / kind / "summary.json"
        summary = json.loads(summary_path.read_text())
        if summary["code_sha256"] != sha256_file(Path(__file__).with_name("evaluate.py")):
            raise ValueError("evaluation summary and evaluate.py have different source checksums")
        sources[str(summary_path)] = sha256_file(summary_path)
        replay.extend(summary["reference_reconciliation"])
        for row in summary["rows"]:
            path = summary_path.parent / row["path"]
            if sha256_file(path) != row["sha256"]:
                raise ValueError("result receipt hash mismatch")
            item = load_npz(path)
            if len(item["user_ids"]) != row["n"] or len(np.unique(item["user_ids"])) != row["n"]:
                raise ValueError("invalid result user cardinality")
            sources[str(path)] = row["sha256"]
            data[(row["seed"], row["window"], row["arm"])] = item
    report = {"schema": "ohnc.time_scorer_analysis.v1", "source_hashes": sources,
              "baseline_replay": replay, "bootstrap": "2000 paired users; learned outcomes averaged per user over seeds42/43/44",
              "frozen": {}, "temporal_pairs": {}, "learned_september": {}}
    for wi, w in enumerate(WINDOWS):
        report["frozen"][w] = {}
        report["temporal_pairs"][w] = {}
        for ai, arm in enumerate(ARMS):
            item = data[(0, w, arm)]
            report["frozen"][w][arm] = {s: profile(item, si) for si, s in enumerate(SCORERS)}
            if arm != "window":
                report["temporal_pairs"][w][arm] = {s: paired_time(data[(0, w, "window")], item, si, 20261008 + 100 * wi + 10 * ai + si)
                                                    for si, s in enumerate(SCORERS)}
    for ai, arm in enumerate(ARMS):
        report["learned_september"][arm] = {s: learned_gain(data[(0, "2020-09", arm)],
            [data[(seed, "2020-09", arm)] for seed in SEEDS], si, 20261009 + 10 * ai + si) for si, s in enumerate(SCORERS)}
    report["baseline_replay_pass"] = all(r["blocked_label_mismatches"] == r["hit_mismatches"] == r["hit_rank_mismatches"] == 0 for r in replay)
    report["status"] = "PASS" if report["baseline_replay_pass"] else "BASELINE_REPLAY_REQUIRES_INVESTIGATION"
    report["claim_scope"] = "Within one H&M log and declared fixed scorer/representations; pre-return popularity versus completed-window diagnostic, and event-seen candidates rather than actual inventory. Missing targets remain in unconditional retrieval denominators."
    atomic_json(args.output, report)
    print(json.dumps({"status": report["status"], "frozen": report["frozen"],
                      "september_hit_deltas": {a: {s: r["mean_hit10_delta_pp"] for s, r in v.items()} for a, v in report["learned_september"].items()}}, indent=2))


if __name__ == "__main__":
    main()
