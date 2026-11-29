"""Reconstruct the paper tables and verify the inputs to Figures 1 and 2."""

import csv
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
DATA = ROOT / "figures" / "data"
WINDOWS = ("2020-05", "2020-07", "2020-09")
GROUPS = ("B->B", "B->R", "R->B", "R->R")


def rows(name):
    with name.open(newline="") as source:
        return list(csv.DictReader(source))


def check(actual, expected, label):
    if not isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"{label}: calculated {actual}, expected {expected}")


def main():
    frozen = json.loads((EXPERIMENTS / "anchor_inclusive_rebuild/results/frozen_reachability_summary.json").read_text())
    geometry = json.loads((EXPERIMENTS / "anchor_inclusive_neural_retrain_20260912/results/paper_results.json").read_text())["windows"]
    temporal = json.loads((EXPERIMENTS / "temporal_scoring/results/analysis_complete.json").read_text())
    partition = rows(DATA / "target_partition.csv")
    blockage = rows(DATA / "blocked_shares.csv")
    for series in (partition, blockage):
        if tuple(row["window"] for row in series) != WINDOWS:
            raise ValueError("Figure windows must be May, July and September, in that order")

    print("Table 1 and Figure 1. Blocked targets and completed-window kNN–popularity hits (%)")
    print("Window    Users   Completed  Pre-return  Hit capture  Reachable miss")
    for row in partition:
        w = row["window"]
        n, blocked, miss, hit, blocked_hit, all_hits = (int(row[key]) for key in
            ("n", "blocked", "reachable_miss", "reachable_hit", "blocked_hit", "all_hits"))
        check(n, blocked + miss + hit, w)
        check(all_hits, hit + blocked_hit, w)
        complete = temporal["frozen"][w]["window"]["knn"]
        prior = temporal["frozen"][w]["prior_pop"]["knn"]
        check(n, prior["available_targets_n"], w)
        rates = [100 * blocked / n, 100 * hit / all_hits, 100 * miss / (miss + hit)]
        for value, key in zip(rates, ("blocked_percent_among_available", "hit_capture_percent", "reachable_miss_percent")):
            check(value, complete[key], f"{w} {key}")
        print(f"{w}  {n:>6,}  {rates[0]:9.2f}  {prior['blocked_percent_among_available']:10.2f}  {rates[1]:11.2f}  {rates[2]:14.2f}")

    print("\nTable 2 and Figure 2a. Completed-window kNN–popularity")
    print("Window    Blocked (%) F/L     Hit@10 (%) F/L     Delta (pp)   95% CI (pp)")
    for row in blockage:
        w = row["window"]
        result = geometry[w]
        blocked, hit = result["blocked"], result["hit10"]
        check(int(row["n"]), result["users"], w)
        for key, column in (("frozen", "frozen_rate"), ("learned_mean", "learned_rate")):
            check(blocked[key], float(row[column]), f"{w} blocked {key}")
        check(hit["learned_mean"] - hit["frozen"], hit["delta"], f"{w} Hit@10 change")
        lo, hi = hit["ci95"]
        print(f"{w}   {100*blocked['frozen']:.2f} / {100*blocked['learned_mean']:.2f}"
              f"          {100*hit['frozen']:.2f} / {100*hit['learned_mean']:.2f}"
              f"         {100*hit['delta']:+.3f}      [{100*lo:.3f}, {100*hi:.3f}]")

    print("\nTable 3. Coordinate AUC and median popularity among reachable targets")
    print("Window       C      D      P    P median (hit/miss)")
    pairs = rows(EXPERIMENTS / "anchor_inclusive_rebuild/results/reachable_pairs.csv")
    by_key = {(p["window"], p["coordinate"]): p for p in pairs}
    coords = ("centroid", "density", "popularity")
    if len(pairs) != 9 or set(by_key) != {(w, c) for w in WINDOWS for c in coords}:
        raise ValueError("Table 3 needs all three coordinates in every window")
    for w in WINDOWS:
        profile = frozen["reachable_coordinate_auc"][w]
        values = []
        for c in coords:
            row = by_key[w, c]
            auc = (int(row["higher_pairs"]) + 0.5 * int(row["tied_pairs"])) / (int(row["hits"]) * int(row["misses"]))
            check(round(auc, 3), profile[c], f"{w} {c} AUC")
            values.append(auc)
        pop = by_key[w, "popularity"]
        medians = [float(pop[k + "_median"]) for k in ("hit", "miss")]
        for k, median in zip(("hit", "miss"), medians):
            check(round(median, 3), profile["popularity_median_" + k], f"{w} {k} median")
        print(f"{w}   " + "  ".join(f"{v:.3f}" for v in values) + f"   {medians[0]:.3f} / {medians[1]:.3f}")

    print("\nFigure 2b. September Hit@10 contributions (percentage points)")
    print("Scorer     B->B     B->R     R->B     R->R    Total")
    plotted = rows(DATA / "september_contributions.csv")
    expected = {(s, g) for s in ("knn", "cdp") for g in GROUPS}
    indexed = {(row["scorer"], row["group"]): row for row in plotted}
    if len(plotted) != len(expected) or set(indexed) != expected:
        raise ValueError("Figure 2b needs one row per scorer and transition")
    for scorer in ("knn", "cdp"):
        result = temporal["learned_september"]["window"][scorer]
        seeds = result["per_seed"]
        values = []
        for g in GROUPS:
            net = sum(seed["groups"][g]["gained"] - seed["groups"][g]["lost"] for seed in seeds)
            values.append(100 * net / (len(seeds) * result["n"]))
            row = indexed[scorer, g]
            check(values[-1], float(row["contribution_pp"]), f"{scorer} {g}")
            for key, endpoint in zip(("ci_low_pp", "ci_high_pp"), result["groups"][g]["ci95_contribution_pp"]):
                check(float(row[key]), endpoint, f"{scorer} {g} {key}")
        total = sum(values)
        check(total, result["mean_hit10_delta_pp"], scorer)
        print(f"{scorer:<7}" + "".join(f"{v:+9.3f}" for v in values + [total]))


if __name__ == "__main__":
    main()
