"""Compute the three frozen temporal profiles from a rebuilt H&M cohort."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analyze import SCORERS, WINDOWS, profile
from evaluate import load_npz, score_window
from experiments.anchor_inclusive_rebuild.run_frozen_rebuild import atomic_json, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--prefix-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    prefix_manifest = json.loads((args.prefix_dir / "manifest.json").read_text())
    if prefix_manifest["manifest_sha256"] != sha256_file(args.manifest):
        raise ValueError("Count prefixes refer to a different cohort")
    embeddings_path = Path(manifest["sources"]["embeddings"])
    if sha256_file(embeddings_path) != manifest["sources"]["embeddings_sha256"]:
        raise ValueError("Embedding checksum differs from cohort manifest")
    embeddings = np.load(embeddings_path, mmap_mode="r")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    earlier_users = set()
    results = {}
    with torch.inference_mode():
        for w in WINDOWS:
            data = manifest["windows"][w]
            count = prefix_manifest["windows"][w]
            path = args.manifest.parent / data["bundle"]
            prefix = args.prefix_dir / count["path"]
            if sha256_file(path) != data["bundle_sha256"] or sha256_file(prefix) != count["sha256"]:
                raise ValueError(f"{w}: cohort or count prefix checksum differs")
            bundle, counts = load_npz(path), load_npz(prefix)
            if not np.array_equal(bundle["catalog_articles"], counts["catalog_articles"]):
                raise ValueError(f"{w}: catalog rows differ")
            users = bundle["user_ids"]
            if w == "2020-09":
                mask = np.array([u not in earlier_users for u in users], dtype=bool)
            else:
                mask = np.ones(len(users), dtype=bool)
                earlier_users.update(users)
            arms, _ = score_window(bundle, embeddings, None, counts)
            results[w] = {}
            for arm, arrays in arms.items():
                cohort = {k: v[mask] for k, v in arrays.items()}
                results[w][arm] = {s: profile(cohort, i) for i, s in enumerate(SCORERS)}
    atomic_json(args.output, results)


if __name__ == "__main__":
    main()
