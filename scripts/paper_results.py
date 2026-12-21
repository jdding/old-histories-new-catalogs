"""Reconstruct the paper tables and verify the inputs to Figures 1 and 2."""

import argparse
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


def recovery_counts(reachable, hits, union):
    """Count distinct equal-fusion misses recovered anywhere on the five-setting grid."""
    if len(hits) != 5 or not all(type(n) is int and n >= 0 for n in (reachable, union, *hits)):
        raise ValueError("Expected five nonnegative integer hit counts and valid cohort sizes")
    if not max(hits) <= union <= min(reachable, sum(hits)):
        raise ValueError("Inconsistent union of reachable hits")
    return union - hits[2], reachable - hits[2]


def direct_gru(users, data):
    """Recompute the seed mean on the user-disjoint cohort, never the raw September cohort."""
    if (users, data["catalog_size"], data["excluded_users"]) != (19444, 40860, 11067):
        raise ValueError("Expected the held-out September window and the full catalog")
    hits = data["hits_by_seed"]
    if set(hits) != {"42", "43", "44"} or any(
        type(count) is not int or not 0 <= count <= users for count in hits.values()
    ):
        raise ValueError("Expected one valid hit count for each of seeds 42, 43, 44")
    rate = sum(hits.values()) / (users * len(hits))
    check(rate, data["mean_hit10"], "direct GRU Hit@10")
    return rate


def show_direct(users, data):
    rate = direct_gru(users, data)
    counts = " / ".join(str(data["hits_by_seed"][s]) for s in ("42", "43", "44"))
    print(f"Section 5. Direct GRU without explicit popularity, {users:,} held-out users, "
          f"{data['catalog_size']:,} items\nHits (42 / 43 / 44) = {counts}. Mean Hit@10 = {rate:.3%}")


def show_rebuilt(path):
    window = json.loads(path.read_text())["windows"]["2020-09"]
    seeds = window["learned_by_seed"]
    n = window["n"]
    if window["report_scope"] != "selection_disjoint" or len(seeds) != 3:
        raise ValueError("Use the user-disjoint September window with three checkpoints")
    for row in seeds:
        check(row["direct"]["n"], n, "direct GRU seed denominator")
        check(row["direct"]["hit10"], row["direct_hits"] / n, "direct GRU seed Hit@10")
    check(window["learned_mean"]["direct"]["n"], n, "direct GRU mean denominator")
    show_direct(n, dict(catalog_size=window["catalog_size"], excluded_users=window["excluded_users"],
                        hits_by_seed={str(r["seed"]): r["direct_hits"] for r in seeds},
                        mean_hit10=window["learned_mean"]["direct"]["hit10"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, help="Show only the direct GRU result from a local analyze.py run")
    parser.add_argument("--grid", type=Path,
                        default=EXPERIMENTS / "anchor_inclusive_rebuild/results/grid.json",
                        help="Use the output of the grid stage for Section 4 checks against the released results")
    args = parser.parse_args()
    if args.geometry:
        show_rebuilt(args.geometry)
        return
    frozen = json.loads((EXPERIMENTS / "anchor_inclusive_rebuild/results/frozen_reachability_summary.json").read_text())
    geometry = json.loads((EXPERIMENTS / "anchor_inclusive_neural_retrain_20260912/results/paper_results.json").read_text())["windows"]
    temporal = json.loads((EXPERIMENTS / "temporal_scoring/results/analysis_complete.json").read_text())
    partition = rows(DATA / "target_partition.csv")
    blockage = rows(DATA / "blocked_shares.csv")
    for series in (partition, blockage):
        if tuple(row["window"] for row in series) != WINDOWS:
            raise ValueError("Figure windows must be May, July and September, in that order")

    print("Table 1, Figure 1 and Section 4. Frozen kNN–popularity with fixed catalogs (%)")
    print("Window    Users   Blocked (win / pre)    Hit capture (win / pre)    Reachable miss (win)")
    print("win = completed-window counts, pre = pre-return counts")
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
        prior_hits = round(prior["hit10_full_cohort"] * n)
        check(prior_hits / n, prior["hit10_full_cohort"], f"{w} pre-return hit rate")
        if not 0 <= prior["blocked_hits"] <= prior_hits or prior_hits == 0:
            raise ValueError(f"{w}: invalid pre-return hit counts")
        prior_capture = 100 * (prior_hits - prior["blocked_hits"]) / prior_hits
        check(prior_capture, prior["hit_capture_percent"], f"{w} pre-return hit capture")
        print(f"{w}  {n:>6,}     {rates[0]:5.2f} / {prior['blocked_percent_among_available']:5.2f}"
              f"              {rates[1]:5.2f} / {prior_capture:5.2f}                 {rates[2]:5.2f}")

    print("\nTable 2. September first items, by exclusion test")
    day = json.loads((EXPERIMENTS / "return_day/september.json").read_text())
    cells = day["first"]["cdp_then_mp"]
    print("CDP   M/p    Targets    kNN hits    Equal hits")
    for a, b in ("BB", "BR", "RB", "RR"):
        cell = cells[a + b]
        print(f"{a}      {b}    {cell['n']:8,d}    {cell['knn_hits']:8d}    {cell['equal_hits']:10d}")
    for field in ("n", "knn_hits", "equal_hits"):
        check(sum(c[field] for c in cells.values()), day["first"][field], field)
    sep = partition[-1]
    check(day["users"], int(sep["n"]), "September users")
    check(day["first"]["n"], day["users"], "first items")
    check(cells["BB"]["n"] + cells["BR"]["n"], int(sep["blocked"]), "CDP blocked")
    check(day["first"]["knn_hits"], int(sep["all_hits"]), "kNN hits")
    check(cells["BR"]["n"] + cells["RB"]["n"], day["first"]["changed"], "label changes")
    check(cells["BB"]["knn_hits"] + cells["RB"]["knn_hits"], 0, "M/p blocked hits")
    check(cells["BB"]["equal_hits"] + cells["BR"]["equal_hits"], 0, "CDP blocked hits")
    check(cells["BR"]["knn_hits"], len(day["blocked_knn_hits"]), "cross-family hits")
    check(day["distinct"], day["eligible_items"]["n"] + day["unavailable_items"], "basket size")
    m = day["all_users"]["metrics"]
    check(int(sep["blocked"]) - day["reachable_elsewhere"], m["all_blocked"]["n"], "all blocked")
    check(m["share_blocked"]["pct"] - m["first_blocked"]["pct"],
          m["share_blocked_minus_first_blocked"]["delta_pp"], "basket shift")
    check(day["first"]["strict_changes"], 0, "strict M/p labels on first items")
    print(f"Rounded kNN ties with M/p dominators: {day['first']['mp_tied_pairs']} pairs, "
          f"{day['first']['strict_changes']} first-item labels change under strict scoring.")
    print("Return-day user means (%)")
    for name in ("first_blocked", "share_blocked", "all_blocked", "any_knn", "any_equal",
                 "recall_knn", "recall_equal"):
        print(f"{name:>16}  {m[name]['pct']:.3f}")
    print("\nSection 4. Coordinate AUC and median popularity among reachable targets")
    print("Window       C      D      P    P median (hit/miss)")
    pairs = rows(EXPERIMENTS / "anchor_inclusive_rebuild/results/reachable_pairs.csv")
    by_key = {(p["window"], p["coordinate"]): p for p in pairs}
    coords = ("centroid", "density", "popularity")
    if len(pairs) != 9 or set(by_key) != {(w, c) for w in WINDOWS for c in coords}:
        raise ValueError("The AUC analysis needs all three coordinates in every window")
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

    grid = json.loads(args.grid.read_text())
    print("\nSection 4. Similarity AUC for kNN hits, by sampling rule (half credit for ties)")
    print("Window   Score   Overall  Reachable  Same count  Pairs  Spearman with count (all / reachable)")
    for w, partition_row in zip(WINDOWS, partition):
        result = grid[w]
        n, hit, miss = (int(partition_row[k]) for k in ("n", "all_hits", "reachable_miss"))
        check(result["users"], n, "grid cohort")
        check(result["knn_hits"], hit, "grid kNN hits")
        check(result["reachable"], miss + int(partition_row["reachable_hit"]), "grid reachable")
        for c, coord in (("C", "centroid"), ("D", "density")):
            profile = result["profile"][c]
            pair = by_key[w, coord]
            check(profile["reachable"]["higher"], int(pair["higher_pairs"]), "reachable wins")
            check(profile["reachable"]["tied"], int(pair["tied_pairs"]), "reachable ties")
            sizes = (hit * (n - hit), int(pair["hits"]) * int(pair["misses"]),
                     int(by_key[w, "popularity"]["tied_pairs"]))
            aucs = []
            for scope, size in zip(("all", "reachable", "same_count"), sizes):
                stats = profile[scope]
                check(stats["pairs"], size, f"{w} {scope} denominator")
                if min(stats["higher"], stats["tied"]) < 0 or stats["higher"] + stats["tied"] > size:
                    raise ValueError("Invalid hit–miss pair counts")
                aucs.append((stats["higher"] + 0.5 * stats["tied"]) / size)
                check(aucs[-1], stats["auc"], f"{w} {scope} AUC")
            print(f"{w}    {c}     " + "    ".join(f"{a:.3f}" for a in aucs)
                  + f"     {sizes[-1]:,}      {profile['spearman_all']:+.3f} / {profile['spearman_reachable']:+.3f}")
    print("\nSection 4. Reachable kNN hit–miss pairs matched on purchase count")
    same_article = matched = 0
    for w in WINDOWS:
        within = grid[w]["same_article_pairs"]
        total = grid[w]["profile"]["C"]["same_count"]["pairs"]
        if type(within) is not int or not 0 <= within <= total:
            raise ValueError(f"{w}: invalid number of same-article pairs")
        same_article += within
        matched += total
        print(f"{w}  same article: {within:,}/{total:,}")
    print(f"Different shoppers, same article: {same_article:,}/{matched:,} ({same_article / matched:.2%})")
    sept = grid["2020-09"]
    top, reachable = sept["through"], sept["reachable"]
    if not sept["below"]["targets"] < reachable <= top["targets"]:
        raise ValueError("Cutoff must bracket the September reachable count")
    if grid["weights"] != [[4, 4, 1], [2, 2, 1], [1, 1, 1], [1, 1, 2], [1, 1, 4]]:
        raise ValueError("Unexpected fusion grid or order")
    recovered, misses = recovery_counts(reachable, sept["hits_by_weight"], sept["any_weight"])
    selected = grid["weights"].index(grid["selection"]["weights"])
    check(sept["selected_hits"], sept["hits_by_weight"][selected], "selected setting")
    if not (0 <= sept["gained"] <= recovered and 0 <= sept["lost"] <= sept["hits_by_weight"][2]):
        raise ValueError("Invalid gains or losses relative to equal fusion")
    check(sept["hits_by_weight"][2], day["first"]["equal_hits"], "equal hits")
    outside = day["first"]["equal_hits"] - top["equal_hits"]
    check(outside, top["equal_outside"], "equal hits outside the popularity cutoff")
    check(sept["CDP"]["knn_hits"], int(sep["reachable_hit"]), "CDP hit coverage")
    check(sept["selected_hits"], day["first"]["equal_hits"] + sept["gained"] - sept["lost"], "grid selection")
    print(f"September top {sept['popularity_rank_cutoff']} by popularity vs CDP reachable: "
          f"{top['targets']:,} vs {reachable:,} targets, {top['knn_hits']} vs {sept['CDP']['knn_hits']} "
          f"of {sept['knn_hits']} kNN hits ({top['common_hits']} shared).")
    print(f"Equal fusion: {top['equal_hits']} inside and {outside}/{day['first']['equal_hits']} outside.")
    for name in ("CP", "DP"):
        arm = sept[name]
        check(arm["reachable"] + arm["added_by_cdp"] - arm["lost_by_cdp"], reachable, name)
        print(f"CDP vs {name}: {arm['added_by_cdp']} newly admitted, "
              f"{arm['hits_added']} kNN hits and {arm['grid_hits_added']} hits in the five-setting union.")
    distinct = grid["selection"]["distinct_users"]
    repeated = grid["2020-05"]["users"] + grid["2020-07"]["users"] - distinct
    if not 0 <= repeated <= min(grid["2020-05"]["users"], grid["2020-07"]["users"]):
        raise ValueError("Inconsistent May/July cohort sizes")
    print(f"May/July selection: {distinct:,} distinct users, {repeated:,} in both windows, "
          "equal total weight per user.")
    fraction = f"{recovered / misses:.2%}" if misses else "no misses"
    print(f"Reachable equal-fusion misses recovered by any alternative: {recovered:,}/{misses:,} ({fraction}).")
    print(f"Shared setting vs equal fusion: {sept['gained']} gained, {sept['lost']} lost.")
    print(f"Shared weights {grid['selection']['weights']}: {sept['selected_hits']} hits. "
          f"Union: {sept['any_weight']} of {reachable:,} reachable targets.")

    print("\nTable 3 and Figure 2a. Completed-window kNN–popularity")
    print("Only September excludes all training and validation users.")
    print("Window    CDP blocked (%) F/L     Hit@10 (%) F/L     Delta (pp)   95% CI (pp)")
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

    print()
    show_direct(int(partition[-1]["n"]), geometry["2020-09"]["direct_gru"])

    print("September representation gains (pp), paired 95% intervals")
    for protocol in ("window", "prior_pop", "prior_seen"):
        for scorer in ("knn", "cdp"):
            gain = temporal["learned_september"][protocol][scorer]
            lo, hi = gain["ci95_hit10_delta_pp"]
            print(f"{protocol:>10}  {scorer}  {gain['mean_hit10_delta_pp']:+.3f}  [{lo:.3f}, {hi:.3f}]")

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
