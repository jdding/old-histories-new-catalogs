"""Rebuild the short-gap comparison on the same H&M inputs as the frozen run."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from collections import defaultdict

import numpy as np

from fixed_grid import coordinate_keys, inputs, check_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.matched_dormancy.check_summary import paired_summary


WINDOWS = ("2020-05", "2020-07", "2020-09")
SEEDS = (20260912, 20260913, 20260914)
STARTS = (761, 821, 884)

def key(n, count, returned, wi):
    return int(n), int(count), (int(returned) - STARTS[wi]) // 7

def order(uid, seed):
    return hashlib.sha256(f'{seed}:{uid}'.encode()).digest()

def exact_pairs(long, short, seed):
    pairs = []
    for cell in sorted(long.keys() & short.keys()):
        a = sorted(long[cell], key=lambda x: (order(x, SEEDS[0]), x))
        b = sorted(short[cell], key=lambda x: (order(x, seed), x))
        pairs.extend(zip(a[:len(b)], b[:len(a)]))
    return pairs


def extract(base, work, bundles, raw):
    # Only load the locally created mapping whose digest was verified by run().
    with (base / "mapping.pkl").open("rb") as stream:
        mapping = pickle.load(stream)["item2idx"]
    with (work / "mapping.tsv").open("w") as f:
        for article, row in mapping.items():
            if int(row) > 0:
                print(int(article), int(row), sep="\t", file=f)
    exclude, strata = set(), set()
    with (work / "catalog.tsv").open("w") as f:
        for wi, (b, mask, _) in enumerate(bundles):
            exclude.update(b["user_ids"][mask])
            for a, c in zip(b["catalog_articles"], b["counts"]):
                print(wi, a, c, sep="\t", file=f)
            for i in np.flatnonzero(mask):
                strata.add(":".join(map(str, (wi, *cell(b, i, wi)))))
    for filename, values in [("excluded.txt", exclude), ("strata.txt", strata)]:
        (work / filename).write_text("\n".join(sorted(values)) + "\n")
    binary = work / "extract"
    source = ROOT / "experiments/matched_dormancy/extract_short.cpp"
    subprocess.run([os.getenv("CXX", "c++"), "-std=c++17", "-O3", source, "-o", binary], check=True)
    tsv = work / "candidates.tsv"
    log = json.loads(subprocess.check_output([binary, raw, work, tsv]))
    if log["rows"] != 31788324 or log["malformed"]:
        raise ValueError("unexpected raw record count")
    candidates = [dict() for _ in WINDOWS]
    with tsv.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            wi, uid = int(r["window"]), r["user_id"]
            if uid in exclude or uid in candidates[wi] or not 1 <= int(r["gap"]) <= 30:
                raise ValueError("invalid or overlapping short-gap user")
            candidates[wi][uid] = (int(r["article"]), int(r["return_day"]),
                                   list(map(int, r["history"].split(","))))
    if sum(map(len, candidates)) != log["emitted"]:
        raise ValueError("incomplete short-gap extraction")
    return candidates


def cell(b, i, wi):
    offsets = b["last50_history_offsets"]
    return key(offsets[i+1]-offsets[i], b["counts"][b["target_indices"][i]], b["return_days"][i], wi)


def match(b, mask, candidates, wi, earlier):
    long, short = defaultdict(list), defaultdict(list)
    lookup = {int(a): i for i, a in enumerate(b["catalog_articles"])}
    for i in np.flatnonzero(mask):
        long[cell(b, i, wi)].append(str(b["user_ids"][i]))
    for uid, (article, day, history) in candidates.items():
        if wi != 2 or uid not in earlier:
            short[key(len(history), b["counts"][lookup[article]], day, wi)].append(uid)
    pairs = {seed: exact_pairs(long, short, seed) for seed in SEEDS}
    if wi < 2:
        earlier.update(u for group in pairs.values() for _, u in group)
    return pairs, lookup


def measure(pairs, labels):
    result = {}
    for seed, group in pairs.items():
        a, b = np.array([(labels[u], labels[v]) for u, v in group], bool).T
        plus, minus = int(sum(a & ~b)), int(sum(b & ~a))
        delta, ci = paired_summary(len(a), plus, minus)
        result[str(seed)] = dict(n=len(a), blocked_long_n=int(a.sum()), blocked_short_n=int(b.sum()),
                                 discordant_long_only=plus, discordant_short_only=minus,
                                 delta_pp=delta, paired_bootstrap_ci95_pp=ci.tolist())
    return result


def run(base):
    manifest = json.loads((base / "prepared/manifest.json").read_text())
    sources = manifest["sources"]
    raw = Path(sources["transactions"])
    check_file(raw, sources["transactions_sha256"])
    check_file(base / "mapping.pkl", sources["hm_phase2_data_sha256"])
    bundles, early = [], set()
    for wi, (w, b, f) in enumerate(inputs(base)):
        ids = b["user_ids"]
        mask = np.ones(len(ids), bool) if wi < 2 else ~np.isin(ids, list(early))
        early.update(ids)
        labels = f["dominators"][:, f["subset_names"].tolist().index("CDP")] >= 10
        bundles.append((b, mask, dict(zip(ids[mask], labels[mask]))))
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        candidates = extract(base, Path(tmp), bundles, raw)
    em = np.asarray(np.load(base / "embeddings.npy"), np.float32)
    norms = np.linalg.norm(em, axis=1, keepdims=True)
    em /= np.where(norms > 1e-10, norms, 1)
    earlier, output = set(), {}
    for wi, (b, mask, labels) in enumerate(bundles):
        pairs, lookup = match(b, mask, candidates[wi], wi, earlier)
        catalog = em[b["catalog_rows"]]
        for uid in sorted({u for group in pairs.values() for _, u in group}):
            article, _, history = candidates[wi][uid]
            keys, _ = coordinate_keys(em[history], catalog, b["counts"])
            target = keys[lookup[article]]
            labels[uid] = ((keys >= target).all(1) & (keys > target).any(1)).sum() >= 10
        output[WINDOWS[wi]] = measure(pairs, labels)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/hm"))
    print(json.dumps(run(parser.parse_args().run_dir), indent=2))
