"""Rebuild the paper's item-to-embedding rows from H&M transactions."""

import argparse
import hashlib
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ARTICLE_SHA256 = "049a2d14fcacca855e82036770e031e77517f9376f8bd82530498d123df496cc"


def encode_ids(values, lookup):
    local_codes, unique = pd.factorize(values)
    if np.any(local_codes < 0):
        raise ValueError(f"Missing ID in {values.name}")
    indices = np.fromiter((lookup.setdefault(v, len(lookup)) for v in unique), dtype=np.int32, count=len(unique))
    return indices[local_codes]


def core_articles(chunks, minimum=5):
    user_index, item_index = {}, {}
    user_chunks, item_chunks = [], []
    for frame in chunks:
        user_chunks.append(encode_ids(frame["customer_id"], user_index))
        item_chunks.append(encode_ids(frame["article_id"], item_index))
    users = np.concatenate(user_chunks)
    items = np.concatenate(item_chunks)
    del user_chunks, item_chunks, user_index
    while users.size:
        keep = (np.bincount(users)[users] >= minimum) & (np.bincount(items)[items] >= minimum)
        if keep.all():
            break
        users, items = users[keep], items[keep]
    articles = np.fromiter(item_index, dtype=np.int64, count=len(item_index))
    return np.sort(articles[np.unique(items)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transactions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    chunks = pd.read_csv(args.transactions, usecols=["customer_id", "article_id"],
                         dtype={"customer_id": str, "article_id": np.int64}, chunksize=500_000)
    articles = core_articles(chunks)
    digest = hashlib.sha256(articles.astype("<i8", copy=False).tobytes()).hexdigest()
    if digest != ARTICLE_SHA256:
        raise ValueError(f"Article universe differs from the paper ({len(articles)} rows, SHA-256 {digest})")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        pickle.dump({"item2idx": {int(article): index for index, article in enumerate(articles, 1)}}, stream)
    print(f"{len(articles):,} article rows, SHA-256 {digest}")


if __name__ == "__main__":
    main()
