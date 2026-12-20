"""Section 4 comparisons within purchase-count and target-article strata."""
import argparse
import json
from pathlib import Path
import numpy as np
from fixed_grid import inputs


def conditioned(strata, reachable, hit, rng, draws=2000, permutations=9999):
    keys, inverse = np.unique(strata, return_inverse=True)
    nr = np.bincount(inverse, weights=reachable, minlength=len(keys)).astype(int)
    nb = np.bincount(inverse, weights=~reachable, minlength=len(keys)).astype(int)
    hr = np.bincount(inverse, weights=reachable & hit, minlength=len(keys)).astype(int)
    hb = np.bincount(inverse, weights=(~reachable) & hit, minlength=len(keys)).astype(int)
    common = (nr > 0) & (nb > 0)
    support = common[inverse]
    result = {"n": len(hit), "strata_total": len(keys), "strata_common": int(common.sum()),
              "support_n": int(support.sum()), "support_fraction": float(support.mean()),
              "support_r": int(nr[common].sum()), "support_b": int(nb[common].sum()),
              "excluded_n": int((~support).sum())}
    if not common.any():
        return {**result, "weighted_rd_pp": None, "descriptive_bootstrap_interval_pp": None, "permutation_p_two_sided": None}
    a, b, c, d = nr[common], nb[common], hr[common], hb[common]
    weights = a.astype(float) * b / (a + b)
    weights /= weights.sum()
    pr, pb = c / a, d / b
    boot = np.empty(draws)
    for index in range(draws):
        boot[index] = weights @ (rng.binomial(a, pr) / a - rng.binomial(b, pb) / b)
    observed = float(weights @ (pr - pb))
    extreme = 0
    for _ in range(permutations):
        perm_r = rng.hypergeometric(c + d, a + b - c - d, a)
        perm_stat = float(weights @ (perm_r / a - (c + d - perm_r) / b))
        extreme += abs(perm_stat) >= abs(observed) - 1e-14
    return {**result, "weighted_rd_pp": float(100 * (weights @ (pr - pb))),
            "descriptive_bootstrap_interval_pp": (100 * np.quantile(boot, [.025, .975])).tolist(),
            "permutation_p_two_sided": (1 + extreme) / (1 + permutations),
            "permutations": permutations,
            "support_raw_hit_r": float(c.sum() / a.sum()),
            "support_raw_hit_b": float(d.sum() / b.sum()),
            "bootstrap": "descriptive plug-in only; sparse cells can be degenerate, not a calibrated confidence interval",
            "test": "conditional permutation of reachable labels within strata, fixed group sizes and hits; exchangeability null, not a causal test"}


def run(base):
    earlier = set()
    rng = np.random.default_rng(20260909)
    result = {}
    for w, b, f in inputs(base):
        ids = f["user_ids"]
        mask = ~np.isin(ids, list(earlier)) if w == "2020-09" else np.ones(len(ids), bool)
        earlier.update(ids)
        dom = f["dominators"][:, f["subset_names"].tolist().index("CDP")][mask]
        r, hit = dom < 10, f["matched_knn_ranks"][mask] <= 10
        target = b["target_indices"][mask]
        result[w] = {
            "purchase_count": conditioned(b["counts"][target], r, hit, rng),
            "article_id": conditioned(b["catalog_articles"][target], r, hit, rng),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/hm"))
    print(json.dumps(run(parser.parse_args().run_dir), indent=2))
