"""September first-item and entire-basket diagnostics from the public frozen run."""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
from fixed_grid import inputs


def q(x):
    return np.rint(x * np.float32(1e6)).astype(np.int32)


def cohort(base):
    earlier = set()
    for month, b, f in inputs(base):
        if month != "2020-09":
            earlier.update(b["user_ids"])
            continue
        ix = np.flatnonzero(~np.isin(b["user_ids"], list(earlier)))
        if len(earlier) != 38044 or len(ix) != 19444 or len(set(b["user_ids"][ix])) != len(ix):
            raise ValueError("unexpected September user selection")
        if not np.all(np.diff(b["catalog_articles"]) > 0):
            raise ValueError("catalog must be sorted by article ID")
        np.testing.assert_array_equal(
            b["popularity"], (b["counts"] / b["counts"].max()).astype(np.float32)
        )
        return b, f, ix
    raise ValueError("missing September inputs")


def baskets(b, ix, source):
    """Check the raw file, source order and all catalog counts in a single pass."""
    epoch = dt.date(2018, 1, 1)
    selected = {
        b["user_ids"][i].encode(): (
            j,
            (epoch + dt.timedelta(days=int(b["return_days"][i]))).isoformat().encode(),
        )
        for j, i in enumerate(ix)
    }
    articles = [[] for i in ix]
    counts = np.zeros(len(b["counts"]), int)
    lookup = {int(a): j for j, a in enumerate(b["catalog_articles"])}
    h = hashlib.sha256()
    n = 0
    with open(source["transactions"], "rb", buffering=2**22) as stream:
        header = stream.readline()
        if not header.startswith(b"t_dat,customer_id,article_id,"):
            raise ValueError("unexpected CSV header")
        h.update(header)
        for n, line in enumerate(stream, 1):
            h.update(line)
            day = line[:10]
            if b"2020-06-03" <= day <= b"2020-09-01":
                if line[10] != 44 or line[75] != 44:
                    raise ValueError("expected a 64-character customer ID")
                item = int(line[76 : line.index(b",", 76)])
                if day < b"2020-09-01" and item in lookup:
                    counts[lookup[item]] += 1
                rec = selected.get(line[11:75])
                if rec is not None and rec[1] == day:
                    articles[rec[0]].append(item)
    if n != source["extract_rows_per_pass"] or h.hexdigest() != source["transactions_sha256"]:
        raise ValueError("transaction count or digest mismatch")
    np.testing.assert_array_equal(counts, b["counts"])
    if not all(articles):
        raise ValueError("empty return day")
    days = [list(dict.fromkeys(a)) for a in articles]
    np.testing.assert_array_equal(
        [a[0] for a in days], b["catalog_articles"][b["target_indices"][ix]]
    )
    targets = np.array([lookup.get(a, -1) for v in days for a in v], np.int32)
    offsets = np.r_[0, np.cumsum(list(map(len, days)))]
    return dict(offsets=offsets, targets=targets, events=np.array(list(map(len, articles))))


def fast(h, catalog):
    # Histories grouped by length. Use one matrix multiply for all similarities in a block.
    u, l, k = h.shape
    mean = h.mean(axis=1)
    cent = mean / np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)
    sims = np.vstack([cent, h.reshape(-1, k)]) @ catalog.T
    np.clip(sims, -1.0, 1.0, out=sims)
    c = sims[:u]
    anchors = sims[u:].reshape(u, l, -1)
    m = anchors.max(axis=1)
    # log of the mean kernel value is safe: exp(-32) through 1.
    np.subtract(1.0, anchors, out=anchors)
    np.square(anchors, out=anchors)
    anchors *= -8.0
    np.exp(anchors, out=anchors)
    d = 1 - 0.25 * np.sqrt(np.maximum(-2 * np.log(anchors.mean(axis=1)), 0))
    if not (np.isfinite(d).all() and np.isfinite(m).all()):
        raise ValueError("nonfinite similarity")
    return c, d, m


def compare(C, D, P, M, p, targets):
    """Count dominators and actual ranks. Rows outside the catalog stay undefined."""
    mq, pq = q(M), q(p)
    score = q(0.5 * M + 0.5 * p)
    equal = C + D + P
    rows = np.full((len(targets), 10), -1, np.int32)
    for row, t in zip(rows, targets):
        if t < 0:
            continue
        cd = (C >= C[t]) & (D >= D[t]) & (P >= P[t]) & (equal > equal[t])
        mp = (mq >= mq[t]) & (pq >= pq[t]) & ((mq > mq[t]) | (pq > pq[t]))
        raw = (M >= M[t]) & (p >= p[t]) & ((M > M[t]) | (p > p[t]))
        tie = score == score[t]
        count = np.count_nonzero
        kn = 1 + count(score > score[t]) + count(tie[:t])
        eq = 1 + count(equal > equal[t]) + count(equal[:t] == equal[t])
        row[:] = [
            count(cd),
            count(mp),
            count(raw),
            count(tie & mp),
            count(tie & raw),
            count(mp & (score > score[t])),
            count(tie[:t] & mp[:t]),
            kn,
            eq,
            count(tie) - 1,
        ]
        if eq <= row[0] or kn <= row[5] + row[6] or kn <= row[2] - row[4]:
            raise ValueError("violated dominance/rank invariant")
    return rows


def score(b, f, ix, a, e):
    norms = np.linalg.norm(e, axis=1, keepdims=True)
    used = np.r_[b["last50_history_rows"], b["catalog_rows"]]
    if not np.isfinite(e).all() or (norms[used] <= 1e-10).any():
        raise ValueError("invalid embedding")
    e /= np.where(norms > 1e-10, norms, 1)
    lengths = np.diff(b["last50_history_offsets"])[ix]
    counts = b["counts"]
    p = b["popularity"]
    P = q((np.log1p(counts.astype("float64")) / np.log1p(counts.max())).astype(np.float32))
    ca = e[b["catalog_rows"]]
    offsets = a["offsets"]
    cats = a["targets"]
    out = np.full((len(cats), 10), -1, np.int32)
    starts = b["last50_history_offsets"][ix]
    for length in np.unique(lengths):
        group = np.flatnonzero(lengths == length)
        size = min(48, max(2, 192 // length))
        for start in range(0, len(group), size):
            ids = group[start : start + size]
            h = e[b["last50_history_rows"][starts[ids, None] + np.arange(length)]]
            c, d, m = fast(h, ca)
            for pos, i in enumerate(ids):
                left, right = offsets[i : i + 2]
                out[left:right] = compare(q(c[pos]), q(d[pos]), P, m[pos], p, cats[left:right])
    if (out[cats >= 0] < 0).any():
        raise ValueError("incomplete scores")
    first = out[offsets[:-1]]
    original = f["dominators"][ix, f["subset_names"].tolist().index("CDP")]
    np.testing.assert_array_equal(first[:, 0] >= 10, original >= 10)
    np.testing.assert_array_equal(first[:, 7] <= 10, f["matched_knn_ranks"][ix] <= 10)
    return out


def table(x):
    cd, mp, raw, tie, rtie, strict, before, kn, eq, same = x.T
    c = cd >= 10
    m = mp >= 10
    assert np.all(cd >= 0)
    cells = {}
    for u in [True, False]:
        for v in [True, False]:
            mask = (c == u) & (m == v)
            cells[("B" if u else "R") + ("B" if v else "R")] = dict(
                n=mask.sum(), knn_hits=(kn[mask] <= 10).sum(), equal_hits=(eq[mask] <= 10).sum()
            )
    return dict(
        n=len(c),
        cdp_blocked=c.sum(),
        mp_blocked=m.sum(),
        cdp_pct=c.mean() * 100,
        mp_pct=m.mean() * 100,
        changed=(c != m).sum(),
        changed_pct=(c != m).mean() * 100,
        knn_hits=(kn <= 10).sum(),
        equal_hits=(eq <= 10).sum(),
        cdp_then_mp=cells,
        mp_raw_blocked=(raw >= 10).sum(),
        raw_changes=(m != (raw >= 10)).sum(),
        strict_changes=(m != (strict >= 10)).sum(),
        raw_strict_changes=((raw >= 10) != ((raw - rtie) >= 10)).sum(),
        mp_tied_pairs=tie.sum(),
        mp_tied_targets=(tie > 0).sum(),
        mp_tied_pairs_ahead=before.sum(),
        mp_inversions=(mp - tie - strict).sum(),
        raw_tied_pairs=rtie.sum(),
        raw_tied_targets=(rtie > 0).sum(),
    )


def boot(data, subset):
    keys = list(data)
    z = np.stack(list(data.values()), axis=1)[subset].astype(float)
    n = len(z)
    means = z.mean(0)
    draws = np.empty((2000, len(keys)))
    rng = np.random.default_rng(20261220)
    for start in range(0, 2000, 50):
        ix = rng.integers(0, n, size=(50, n))
        w = np.bincount((ix + np.arange(50)[:, None] * n).ravel(), minlength=50 * n).reshape(50, n)
        draws[start : start + 50] = w @ z / n

    def ci(x):
        return (100 * np.quantile(x, [0.025, 0.975])).tolist()

    ans = {}
    for j, key in enumerate(keys):
        y = dict(pct=100 * means[j], CI95=ci(draws[:, j]))
        if np.all((z[:, j] == 1) | (z[:, j] == 0)):
            y["n"] = int(z[:, j].sum())
        ans[key] = y
    for field, ref in [
        ("share_blocked", "first_blocked"),
        ("all_blocked", "first_blocked"),
        ("share_mp", "first_mp"),
        ("all_mp", "first_mp"),
        ("any_knn", "first_knn"),
        ("recall_knn", "first_knn"),
        ("any_equal", "first_equal"),
        ("recall_equal", "first_equal"),
        ("first_mp", "first_blocked"),
        ("first_equal", "first_knn"),
        ("any_equal", "any_knn"),
        ("recall_equal", "recall_knn"),
    ]:
        j, k = keys.index(field), keys.index(ref)
        ans[field + "_minus_" + ref] = dict(
            delta_pp=100 * (means[j] - means[k]),
            CI95_pp=ci(draws[:, j] - draws[:, k]),
            relative_pct=100 * (means[j] / means[k] - 1) if means[k] else None,
        )
    return dict(users=n, metrics=ans)


def summarize(a, out):
    starts = a["offsets"][:-1]

    def sums(x):
        return np.add.reduceat(x.astype(int), starts)

    valid = a["targets"] >= 0
    sizes = np.diff(a["offsets"])
    denom = sums(valid)
    assert (denom > 0).all() and valid[starts].all()
    c, m = out[:, 0] >= 10, out[:, 1] >= 10
    k, e = valid & (out[:, 7] <= 10), valid & (out[:, 8] <= 10)
    data = dict(
        first_blocked=c[starts],
        share_blocked=sums(c) / denom,
        all_blocked=sums(c) == denom,
        first_mp=m[starts],
        share_mp=sums(m) / denom,
        all_mp=sums(m) == denom,
        first_knn=k[starts],
        any_knn=sums(k) > 0,
        recall_knn=sums(k) / sizes,
        first_equal=e[starts],
        any_equal=sums(e) > 0,
        recall_equal=sums(e) / sizes,
        unavailable=1 - denom / sizes,
    )
    first = np.zeros(len(valid), bool)
    first[starts] = True
    extra = valid & ~first
    res = dict(
        bootstrap={"B": 2000, "seed": 20261220, "unit": "user", "interval": "percentile"},
        users=len(starts),
        distinct=len(valid),
        unavailable_items=(~valid).sum(),
        unavailable_users=(denom < sizes).sum(),
        multi_eligible=(denom >= 2).sum(),
        single=(sizes == 1).sum(),
        multi=(sizes >= 2).sum(),
        max_size=sizes.max(),
        raw_events=a["events"].sum(),
        first=table(out[first]),
        eligible_items=table(out[valid]),
        extra_eligible=table(out[extra]),
        reachable_elsewhere=(c[starts] & (sums(c) < denom)).sum(),
        first_blocked_any_knn=(c[starts] & (sums(k) > 0)).sum(),
        first_blocked_any_equal=(c[starts] & (sums(e) > 0)).sum(),
        any_knn_no_reachable=((sums(c) == denom) & (sums(k) > 0)).sum(),
        all_users=boot(data, sizes > 0),
        multi_users=boot(data, sizes > 1),
    )

    exceptions = out[first & (out[:, 0] >= 10) & k]
    res["blocked_knn_hits"] = sorted(
        [dict(cdp=x[0], mp=x[1], knn_rank=x[7], equal_rank=x[8]) for x in exceptions],
        key=lambda x: x["knn_rank"],
    )
    return res


def run(base):
    b, f, ix = cohort(base)
    source = json.loads((base / "prepared/manifest.json").read_text())["sources"]
    a = baskets(b, ix, source)
    e = np.load(base / "embeddings.npy", allow_pickle=False).astype(np.float32, copy=False)
    return summarize(a, score(b, f, ix, a, e))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/hm"))
    print(json.dumps(run(parser.parse_args().run_dir), indent=2, default=lambda x: x.item()))
