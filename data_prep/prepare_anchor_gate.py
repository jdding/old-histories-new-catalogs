#!/usr/bin/env python3
"""Convert the streamed H&M extraction into compact scorer bundles."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np


WINDOWS = ("2020-05", "2020-07", "2020-09")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users-tsv", required=True)
    parser.add_argument("--catalog-tsv", required=True)
    parser.add_argument("--hm-phase2-data", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_item_mapping(path: Path) -> dict[int, int]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    return {int(key): int(value) for key, value in payload["item2idx"].items()}


def parse_items(value: str, item2idx: dict[int, int], n_embeddings: int) -> list[int]:
    if not value:
        return []
    rows: list[int] = []
    seen: set[int] = set()
    for token in value.split(","):
        article = int(token)
        row = item2idx.get(article)
        if row is None or row <= 0 or row >= n_embeddings or row in seen:
            continue
        seen.add(row)
        rows.append(row)
    return rows


def csr(lists: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(lists) + 1, dtype=np.int64)
    for index, values in enumerate(lists, start=1):
        offsets[index] = offsets[index - 1] + len(values)
    values = np.fromiter((value for row in lists for value in row), dtype=np.int32)
    return offsets, values


def main() -> None:
    args = parse_args()
    users_path = Path(args.users_tsv).resolve()
    catalog_path = Path(args.catalog_tsv).resolve()
    mapping_path = Path(args.hm_phase2_data).resolve()
    embeddings_path = Path(args.embeddings).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    embeddings = np.load(embeddings_path, mmap_mode="r")
    if embeddings.ndim != 2 or embeddings.shape[1] != 384:
        raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")
    if float(np.linalg.norm(np.asarray(embeddings[0], dtype=np.float32))) > 1e-8:
        raise ValueError("Expected zero padding at embedding row 0")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain non-finite values")
    item2idx = load_item_mapping(mapping_path)

    raw_catalogs: dict[str, dict[int, int]] = {window: {} for window in WINDOWS}
    with catalog_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            window = row["window"]
            if window not in raw_catalogs:
                raise ValueError(f"Unexpected window: {window}")
            raw_catalogs[window][int(row["article_id"])] = int(row["count"])

    records: dict[str, list[dict[str, object]]] = defaultdict(list)
    with users_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            window = row["window"]
            stable = parse_items(row["stable_article_ids"], item2idx, len(embeddings))
            boundary = parse_items(row["boundary_article_ids"], item2idx, len(embeddings))
            target_article = int(row["target_article_id"])
            records[window].append(
                {
                    "user_id": row["customer_id"],
                    "gap_start_day": int(row["gap_start_day"]),
                    "return_day": int(row["return_day"]),
                    "max_gap_days": int(row["max_gap_days"]),
                    "strict_event_eligible": bool(int(row["strict_event_eligible"])),
                    "stable": stable,
                    "boundary": boundary,
                    "target_article": target_article,
                }
            )

    manifest: dict[str, object] = {
        "schema": "hm_anchor_inclusive_bundle.v1",
        "protocol": {
            "gap_days": 365,
            "gap_selection": "global_longest",
            "history": "transactions at or before the selected gap-start day",
            "boundary_component": "distinct mapped items purchased on the gap-start day",
            "stable_component": "distinct mapped items purchased strictly before the gap-start day",
            "candidate_catalog": "mapped items purchased in the fixed 90-day half-open window",
            "target": "first raw transaction row on the return day",
        },
        "sources": {
            "users_tsv": str(users_path),
            "users_tsv_sha256": sha256(users_path),
            "catalog_tsv": str(catalog_path),
            "catalog_tsv_sha256": sha256(catalog_path),
            "hm_phase2_data": str(mapping_path),
            "hm_phase2_data_sha256": sha256(mapping_path),
            "embeddings": str(embeddings_path),
            "embeddings_sha256": sha256(embeddings_path),
        },
        "windows": {},
    }

    for window in WINDOWS:
        mapped_catalog = [
            (article, item2idx[article], count)
            for article, count in raw_catalogs[window].items()
            if article in item2idx and 0 < item2idx[article] < len(embeddings)
        ]
        mapped_catalog.sort()
        catalog_articles = np.asarray([row[0] for row in mapped_catalog], dtype=np.int64)
        catalog_rows = np.asarray([row[1] for row in mapped_catalog], dtype=np.int32)
        counts = np.asarray([row[2] for row in mapped_catalog], dtype=np.float32)
        popularity = counts / counts.max() if len(counts) else counts
        article_to_catalog = {
            int(article): index for index, article in enumerate(catalog_articles.tolist())
        }

        kept: list[dict[str, object]] = []
        exclusions = defaultdict(int)
        for record in records[window]:
            if not record["boundary"]:
                exclusions["no_mapped_boundary"] += 1
                continue
            target = int(record["target_article"])
            if target not in article_to_catalog:
                exclusions["target_not_in_current_catalog"] += 1
                continue
            kept.append(record)

        stable_lists = [record["stable"] for record in kept]
        boundary_lists = [record["boundary"] for record in kept]
        stable_offsets, stable_rows = csr(stable_lists)
        boundary_offsets, boundary_rows = csr(boundary_lists)
        bundle_path = output_dir / f"hm_anchor_inclusive_{window}.npz"
        np.savez_compressed(
            bundle_path,
            catalog_articles=catalog_articles,
            catalog_rows=catalog_rows,
            popularity=popularity.astype(np.float32),
            user_ids=np.asarray([record["user_id"] for record in kept], dtype="U64"),
            target_indices=np.asarray(
                [article_to_catalog[int(record["target_article"])] for record in kept],
                dtype=np.int32,
            ),
            strict_event_mask=np.asarray(
                [record["strict_event_eligible"] for record in kept], dtype=np.bool_
            ),
            strict_with_mapped_boundary=np.asarray(
                [bool(record["stable"]) for record in kept], dtype=np.bool_
            ),
            gap_start_days=np.asarray([record["gap_start_day"] for record in kept], dtype=np.int16),
            return_days=np.asarray([record["return_day"] for record in kept], dtype=np.int16),
            max_gap_days=np.asarray([record["max_gap_days"] for record in kept], dtype=np.int16),
            stable_offsets=stable_offsets,
            stable_rows=stable_rows,
            boundary_offsets=boundary_offsets,
            boundary_rows=boundary_rows,
        )
        window_report = {
            "bundle": bundle_path.name,
            "bundle_sha256": sha256(bundle_path),
            "selected_before_mapping": len(records[window]),
            "n_eval": len(kept),
            "n_catalog": len(catalog_articles),
            "strict_event_subset": int(sum(bool(record["strict_event_eligible"]) for record in kept)),
            "strict_with_mapped_boundary": int(
                sum(bool(record["stable"]) for record in kept)
            ),
            "newly_admitted": int(sum(not bool(record["stable"]) for record in kept)),
            "stable_anchor_count": int(len(stable_rows)),
            "boundary_anchor_count": int(len(boundary_rows)),
            "exclusions": dict(exclusions),
        }
        manifest["windows"][window] = window_report
        print(json.dumps({"window": window, **window_report}, sort_keys=True), flush=True)

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "sha256": sha256(manifest_path)}))


if __name__ == "__main__":
    main()
