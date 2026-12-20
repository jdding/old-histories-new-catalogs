"""Section 4 fixed fusions on locally rebuilt embeddings and full catalogs."""
import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import spearmanr

WEIGHTS = np.array([(4, 4, 1), (2, 2, 1), (1, 1, 1), (1, 1, 2), (1, 1, 4)], dtype=np.int64)

def coordinate_keys(history, catalog, counts):
    """Return the same C/D/P coordinates on the certificate's 1e-6 lattice."""
    mean = history.mean(axis=0)
    centroid = mean / max(float(np.linalg.norm(mean)), 1e-12)
    c = np.clip(centroid @ catalog.T, -1.0, 1.0)
    anchors = np.clip(history @ catalog.T, -1.0, 1.0)
    log_votes = -((1 - anchors) ** 2) / (2 * .25**2)
    log_density = logsumexp(log_votes, axis=0) - np.log(np.float32(len(history)))
    d = 1 - .25 * np.sqrt(np.maximum(-2 * log_density, 0))
    p = (np.log1p(counts.astype(np.float64)) / np.log1p(counts.max())).astype(np.float32)
    values = np.stack([c, d, p], axis=1)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite coordinate")
    return np.rint(values * np.float32(1e6)).astype(np.int64), values


def ranks_and_dom(keys, target):
    target_key = keys[target]
    dominates = (keys >= target_key).all(axis=1) & (keys > target_key).any(axis=1)
    scores = keys @ WEIGHTS.T
    ranks = 1 + (scores > scores[target]).sum(axis=0) + ((scores == scores[target]) & (np.arange(len(keys))[:, None] < target)).sum(axis=0)
    count = int(dominates.sum())
    if np.any(ranks <= count):
        raise AssertionError("positive fusion violates dominance certificate")
    return ranks, count


def ndcg(ranks):
    return np.where(ranks <= 10, 1 / np.log2(ranks + 1), 0)


def choose_config(ids, ranks):
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weights = 1 / counts[inverse]
    hit = np.average(ranks <= 10, weights=weights, axis=0)
    gain = np.average(ndcg(ranks), weights=weights, axis=0)
    distance = np.abs(np.log2(WEIGHTS[:, 2] / WEIGHTS[:, 0]))
    best = min(range(len(WEIGHTS)), key=lambda i: (-hit[i], -gain[i], distance[i], i))
    return best, {"weighted_hit10": hit.tolist(), "weighted_ndcg10": gain.tolist(), "distinct_users": len(counts)}


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def check_file(path, digest):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"source mismatch: {path.name}")


def inputs(base):
    manifest = base / "prepared/manifest.json"
    frozen = json.loads((base / "frozen_summary.json").read_text())
    check_file(manifest, frozen["manifest_sha256"])
    if frozen["run_scope"] != "full":
        raise ValueError("expected a full frozen run")
    prepared = json.loads(manifest.read_text())
    check_file(base / "embeddings.npy", prepared["sources"]["embeddings_sha256"])
    for w in ("2020-05", "2020-07", "2020-09"):
        bp = base / "prepared" / prepared["windows"][w]["bundle"]
        fp = base / "frozen" / f"frozen_{w}.npz"
        check_file(bp, prepared["windows"][w]["bundle_sha256"])
        check_file(fp, frozen["windows"][w]["receipt_sha256"])
        b, f = read(bp), read(fp)
        for name in ("user_ids", "target_indices", "catalog_articles"):
            np.testing.assert_array_equal(f[name], b[name])
        yield w, b, f


def pair_counts(values, hit, counts=None):
    """Pool hit–miss pairs, optionally within exact article purchase counts."""
    if counts is None:
        groups = [np.arange(len(hit))]
    else:
        order = np.argsort(counts)
        groups = np.split(order, 1 + np.flatnonzero(np.diff(counts[order])))
    total = higher = ties = 0
    for index in groups:
        pos = values[index[hit[index]]]
        neg = np.sort(values[index[~hit[index]]])
        if not len(pos) or not len(neg):
            continue
        left = np.searchsorted(neg, pos, side="left")
        right = np.searchsorted(neg, pos, side="right")
        total += len(pos) * len(neg)
        higher += int(left.sum())
        ties += int((right - left).sum())
    return dict(pairs=total, higher=higher, tied=ties,
                auc=(higher + 0.5 * ties) / total if total else None)


def same_article_pairs(users, targets, hit, reachable):
    """Count cross-shopper hit–miss pairs by article within one window.

    One target per shopper makes the two sides disjoint. Article identity
    implies identical purchase counts in the completed-window catalog.
    """
    if not (users.shape == targets.shape == hit.shape == reachable.shape):
        raise ValueError("misaligned target data")
    if len(np.unique(users)) != len(users):
        raise ValueError("expected one first purchase per shopper per window")
    _, group = np.unique(targets[reachable], return_inverse=True)
    chosen = hit[reachable]
    n = np.bincount(group)
    positives = np.bincount(group[chosen], minlength=len(n))
    return int(positives @ (n - positives))


def coordinate_profile(coords, hit, reachable, counts):
    """Use the saved C,D scores before rounding, as in reachable_pairs.csv."""
    if coords.shape != (len(hit), 3) or counts.shape != hit.shape or not np.isfinite(coords).all():
        raise ValueError("invalid target scores or counts")
    result = {}
    for name, values in zip(("C", "D"), coords.T[:2]):
        result[name] = {
            "all": pair_counts(values, hit),
            "reachable": pair_counts(values[reachable], hit[reachable]),
            "same_count": pair_counts(values[reachable], hit[reachable], counts[reachable]),
            "spearman_all": float(spearmanr(values, counts).statistic),
            "spearman_reachable": float(spearmanr(values[reachable], counts[reachable]).statistic),
        }
    return result


def report(frozen, keep, ranks, dom, choice):
    if np.any(ranks <= dom[:, None]) or np.any(ranks < 1):
        raise ValueError("fusion rank violates the dominance bound")
    columns = dict(zip(frozen["subset_names"], frozen["dominators"][keep].T))
    reachable = dom < 10
    if not np.array_equal(reachable, columns["CDP"] < 10):
        raise ValueError("CDP labels differ between CPU and frozen receipts")
    hit = frozen["matched_knn_ranks"][keep] <= 10
    pop = frozen["ranks"][keep, frozen["method_names"].tolist().index("popularity")]
    grid = ranks <= 10
    selected, equal = grid[:, choice], grid[:, 2]
    summary = dict(users=len(dom), reachable=int(reachable.sum()),
                   hits_by_weight=grid.sum(0).tolist(), any_weight=int(grid.any(1).sum()),
                   selected_hits=int(selected.sum()), gained=int((selected & ~equal).sum()),
                   lost=int((equal & ~selected).sum()), knn_hits=int(hit.sum()))
    for key in ("CP", "DP", "CDP"):
        mask = columns[key] < 10
        summary[key] = dict(reachable=int(mask.sum()), knn_hits=int((hit & mask).sum()),
                            added_by_cdp=int((reachable & ~mask).sum()),
                            lost_by_cdp=int((~reachable & mask).sum()),
                            hits_added=int((hit & reachable & ~mask).sum()),
                            grid_hits_added=int((grid.any(1) & reachable & ~mask).sum()))
    if reachable.any():
        threshold = int(np.sort(pop)[reachable.sum() - 1])
        summary["popularity_rank_cutoff"] = threshold
        for key, mask in (("top10", pop <= 10), ("below", pop < threshold),
                          ("through", pop <= threshold)):
            summary[key] = dict(targets=int(mask.sum()), knn_hits=int((hit & mask).sum()),
                                common_hits=int((hit & mask & reachable).sum()),
                                equal_hits=int((equal & mask).sum()),
                                equal_outside=int((equal & ~mask).sum()))
    return summary


def run(base):
    em = np.asarray(np.load(base / "embeddings.npy", allow_pickle=False), dtype=np.float32)
    norms = np.linalg.norm(em, axis=1, keepdims=True)
    em /= np.where(norms > 1e-10, norms, 1)
    early_ids, early_ranks = [], []
    result = {"weights": WEIGHTS.tolist()}
    for window, b, f in inputs(base):
        month = window[-2:]
        ids = b["user_ids"]
        keep = np.ones(len(ids), dtype=bool)
        choice = 2
        if month == "09":
            pool = np.concatenate(early_ids)
            keep = ~np.isin(ids, pool)
            choice, stats = choose_config(pool, np.concatenate(early_ranks))
            result["selection"] = dict(stats, weights=WEIGHTS[choice].tolist())
        indices = np.flatnonzero(keep)
        if len(indices) != {"05":18437, "07":27774, "09":19444}[month]:
            raise ValueError(f"unexpected cohort size for {window}")
        rows, offsets = b["last50_history_rows"], b["last50_history_offsets"]
        catalog = em[b["catalog_rows"]]
        if np.any(norms[b["catalog_rows"]] <= 1e-10) or np.any(norms[rows] <= 1e-10):
            raise ValueError("zero embedding in use")
        ranks = np.empty((len(indices), len(WEIGHTS)), dtype=np.int32)
        dom = np.empty(len(indices), dtype=np.int32)
        for i, j in enumerate(indices):
            hist = em[rows[offsets[j]:offsets[j+1]]]
            keys, _ = coordinate_keys(hist, catalog, b["counts"])
            ranks[i], dom[i] = ranks_and_dom(keys, b["target_indices"][j])
        if month != "09":
            early_ids.append(ids[keep])
            early_ranks.append(ranks)
        row = report(f, keep, ranks, dom, choice)
        row["profile"] = coordinate_profile(
            f["target_coordinates"][keep], f["matched_knn_ranks"][keep] <= 10,
            dom < 10, b["counts"][b["target_indices"][keep]])
        row["same_article_pairs"] = same_article_pairs(
            ids[keep], b["target_indices"][keep], f["matched_knn_ranks"][keep] <= 10, dom < 10)
        if month != "09":
            for key in ("selected_hits", "gained", "lost"):
                del row[key]
        result[window] = row
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/hm"))
    args = parser.parse_args()
    print(json.dumps(run(args.run_dir), indent=2, allow_nan=False))
