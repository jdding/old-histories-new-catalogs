"""Run the frozen evaluator on a synthetic catalog with one blocked and one reachable target per window."""

import csv
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent / "experiments" / "anchor_inclusive_rebuild"


def run_python(script, *arguments):
    subprocess.run([sys.executable, script, *arguments], check=True, stdout=subprocess.DEVNULL)


def main():
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        transactions = tmp / "transactions.csv"
        events = []
        for date, first, second in (("2020-02-10", "a", "b"), ("2020-05-15", "c", "d"), ("2020-08-10", "e", "f")):
            events.extend([("2018-03-01", first, 1), ("2019-01-01", first, 2), ("2019-01-01", second, 3),
                           (date, first, 4), (date, second, 5)])
            events.extend((date, "0", item) for item in range(6, 16))
        with transactions.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("t_dat", "customer_id", "article_id", "price", "sales_channel_id"))
            for date, user, item in sorted(events):
                writer.writerow((date, user * 64, f"{item:010d}", 0.1, 1))

        users, catalog, extraction = (tmp / name for name in ("users.tsv", "catalog.tsv", "extraction.json"))
        extractor = tmp / "extract"
        source = HERE / "extract_anchor_inclusive.cpp"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", source, "-o", extractor], check=True)
        subprocess.run([extractor, transactions, users, catalog, extraction], check=True, stdout=subprocess.DEVNULL)

        mapping = tmp / "mapping.pkl"
        with mapping.open("wb") as stream:
            pickle.dump({"item2idx": {i: i for i in range(1, 16)}}, stream)
        embeddings = np.zeros((16, 384), dtype=np.float32)
        embeddings[1:, 0] = 1
        embeddings[4, :2] = [0, 1]
        vectors = tmp / "embeddings.npy"
        np.save(vectors, embeddings)
        metadata = tmp / "embeddings.json"
        metadata.write_text(json.dumps({"representation": "rich-reserialized", "embedding_shape": list(embeddings.shape),
                                        "embedding_sha256": hashlib.sha256(vectors.read_bytes()).hexdigest()}))

        anchors, prepared, scores = tmp / "anchors", tmp / "prepared", tmp / "scores"
        shared = ["--users-tsv", users, "--catalog-tsv", catalog, "--hm-phase2-data", mapping, "--embeddings", vectors]
        run_python(HERE / "prepare_anchor_gate.py", *shared, "--output-dir", anchors)
        run_python(FROZEN / "prepare_rebuild.py", *shared, "--anchor-manifest", anchors / "manifest.json",
                   "--embedding-manifest", metadata, "--transactions", transactions,
                   "--expected-transactions-sha256", hashlib.sha256(transactions.read_bytes()).hexdigest(),
                   "--extractor-source", source, "--extract-summary", extraction, "--output-dir", prepared)
        run_python(FROZEN / "run_frozen_rebuild.py", "--manifest", prepared / "manifest.json",
                   "--embeddings", vectors, "--embedding-manifest", metadata, "--device", "cpu",
                   "--output-dir", scores, "--summary", tmp / "summary.json")

        for window in ("2020-05", "2020-07", "2020-09"):
            with np.load(scores / f"frozen_{window}.npz", allow_pickle=False) as result:
                col = result["subset_names"].tolist().index("CDP")
                articles = result["catalog_articles"][result["target_indices"]]
                order = np.argsort(articles)
                np.testing.assert_array_equal(articles[order], [4, 5])
                np.testing.assert_array_equal(result["dominators"][order, col], [11, 0])
                np.testing.assert_array_equal(result["matched_knn_ranks"][order], [12, 1])
                np.testing.assert_array_equal(result["strict_with_mapped_boundary"][order], [True, False])
        temporal = HERE.parent / "experiments" / "temporal_scoring"
        prefixes = tmp / "prefixes"
        run_python(temporal / "prepare_time.py", "--manifest", prepared / "manifest.json", "--output", prefixes)
        profiles = tmp / "profiles.json"
        run_python(temporal / "frozen_profiles.py", "--manifest", prepared / "manifest.json",
                   "--prefix-dir", prefixes, "--output", profiles)
        for arms in json.loads(profiles.read_text()).values():
            assert arms["window"]["knn"]["blocked_percent_among_available"] == 50
            assert arms["prior_pop"]["knn"]["hit10_full_cohort"] == 0.5
            assert arms["prior_seen"]["knn"]["available_targets_n"] == 0
            assert arms["prior_seen"]["knn"]["hit10_full_cohort"] == 0
        print("PASS: all three windows recover the expected dominator counts (11, 0), ranks (12, 1) and temporal profiles.")


if __name__ == "__main__":
    main()
