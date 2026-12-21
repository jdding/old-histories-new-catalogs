"""Build strict pre-return purchase-count prefixes for the fixed catalogs."""

import argparse
import csv
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.anchor_inclusive_rebuild.run_frozen_rebuild import atomic_json, atomic_npz, sha256_file

WINDOWS = {
    "2020-05": ("2020-02-01", "2020-05-01"),
    "2020-07": ("2020-04-01", "2020-07-01"),
    "2020-09": ("2020-06-03", "2020-09-01"),
}
EPOCH = dt.date(2018, 1, 1)


def day(value):
    return (dt.date.fromisoformat(value) - EPOCH).days


def count_daily(path, catalogs, intervals=WINDOWS):
    daily = {w: np.zeros((day(end) - day(start), len(catalogs[w])), np.int32)
             for w, (start, end) in intervals.items()}
    lookup = {w: {int(a): i for i, a in enumerate(items)} for w, items in catalogs.items()}
    rows = 0
    previous_date = None
    active = []
    with Path(path).open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        date_i, article_i = header.index("t_dat"), header.index("article_id")
        for row in reader:
            rows += 1
            if len(row) != len(header):
                raise ValueError(f"malformed row {rows}")
            date = row[date_i]
            if date != previous_date:
                current_day = day(date)
                active = [(w, current_day - day(start)) for w, (start, end) in intervals.items()
                          if start <= date < end]
                previous_date = date
            if active:
                article = int(row[article_i])
                for w, index in active:
                    column = lookup[w].get(article)
                    if column is not None:
                        daily[w][index, column] += 1
    return daily, rows


def prefix_counts(daily):
    prefix = np.concatenate((np.zeros((1, daily.shape[1]), np.int64),
                             np.cumsum(daily, axis=0, dtype=np.int64)))
    if prefix.max(initial=0) > np.iinfo(np.int32).max:
        raise OverflowError("purchase prefix does not fit int32")
    return prefix.astype(np.int32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--workspace", type=Path, help="Original evaluation workspace")
    source.add_argument("--manifest", type=Path, help="Manifest from prepare_rebuild.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.workspace:
        staging = json.loads((args.workspace / "STAGING_MANIFEST.json").read_text())
        manifest_path = args.workspace / "experiments/anchor_inclusive_rebuild/prepared_v2/manifest.json"
        raw = Path(next(x["remote_path"] for x in staging["reused_existing_assets"] if x["role"] == "transactions"))
    else:
        manifest_path = args.manifest
    manifest = json.loads(manifest_path.read_text())
    if args.manifest:
        raw = Path(manifest["sources"]["transactions"])
    if sha256_file(raw) != manifest["sources"]["transactions_sha256"]:
        raise ValueError("raw transaction hash mismatch")
    bundles = {}
    for w, record in manifest["windows"].items():
        path = manifest_path.parent / record["bundle"]
        if sha256_file(path) != record["bundle_sha256"]:
            raise ValueError(f"bundle hash mismatch: {w}")
        with np.load(path, allow_pickle=False) as data:
            bundles[w] = {k: data[k] for k in ("catalog_articles", "counts", "return_days")}
    started = time.monotonic()
    daily, rows = count_daily(raw, {w: b["catalog_articles"] for w, b in bundles.items()})
    if rows != manifest["sources"]["extract_rows_per_pass"]:
        raise ValueError(f"raw row count mismatch: {rows}")
    report = {"schema": "ohnc.strict_time_prefix.v1", "rows": rows,
              "raw_sha256": manifest["sources"]["transactions_sha256"],
              "manifest_sha256": sha256_file(manifest_path), "code_sha256": sha256_file(Path(__file__)), "windows": {}}
    for w, b in bundles.items():
        prefix = prefix_counts(daily[w])
        if not np.array_equal(prefix[-1], b["counts"]):
            raise ValueError(f"full-window counts do not reconcile: {w}")
        start, end = WINDOWS[w]
        if np.any(b["return_days"] < day(start)) or np.any(b["return_days"] > day(end)):
            raise ValueError(f"return days outside declared interval: {w}")
        path = args.output / f"counts_{w}.npz"
        atomic_npz(path, prefix=prefix, catalog_articles=b["catalog_articles"], start_day=np.array(day(start)))
        report["windows"][w] = {"path": path.name, "sha256": sha256_file(path),
                                 "interval": [start, end], "catalog_n": len(b["catalog_articles"])}
    report["elapsed_seconds"] = time.monotonic() - started
    atomic_json(args.output / "manifest.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
