#!/usr/bin/env python3
"""Build ordered purchase histories through the last purchase date before each gap."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np


WINDOWS = ("2020-05", "2020-07", "2020-09")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_strings(values: np.ndarray) -> str:
    digest = hashlib.sha256()
    for value in np.asarray(values).astype(str):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def hash_ints(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def hash_sequences(sequences: list[list[int]]) -> str:
    digest = hashlib.sha256()
    for sequence in sequences:
        values = np.asarray(sequence, dtype="<i8")
        digest.update(np.asarray([len(values)], dtype="<i8").tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_mapping(path: Path) -> dict[int, int]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    return {int(key): int(value) for key, value in payload["item2idx"].items()}


def map_events(value: str, mapping: dict[int, int], n_embeddings: int) -> list[int]:
    if not value:
        return []
    result = []
    for token in value.split(","):
        row = mapping.get(int(token))
        if row is not None and 0 < row < n_embeddings:
            result.append(row)
    return result


def flatten(sequences: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(sequences) + 1, dtype=np.int64)
    for index, sequence in enumerate(sequences):
        offsets[index + 1] = offsets[index] + len(sequence)
    rows = np.fromiter((row for sequence in sequences for row in sequence), dtype=np.int32)
    return rows, offsets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-manifest", required=True)
    parser.add_argument("--users-tsv", required=True)
    parser.add_argument("--catalog-tsv", required=True)
    parser.add_argument("--hm-phase2-data", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--embedding-manifest", required=True)
    parser.add_argument("--transactions", required=True)
    parser.add_argument("--expected-transactions-sha256", required=True)
    parser.add_argument("--extractor-source", required=True)
    parser.add_argument("--extract-summary", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    anchor_manifest_path = Path(args.anchor_manifest).resolve()
    anchor_manifest = json.loads(anchor_manifest_path.read_text(encoding="utf-8"))
    users_path = Path(args.users_tsv).resolve()
    catalog_path = Path(args.catalog_tsv).resolve()
    mapping_path = Path(args.hm_phase2_data).resolve()
    embedding_path = Path(args.embeddings).resolve()
    embedding_manifest_path = Path(args.embedding_manifest).resolve()
    transactions_path = Path(args.transactions).resolve()
    extractor_source_path = Path(args.extractor_source).resolve()
    extract_summary_path = Path(args.extract_summary).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if anchor_manifest.get("schema") != "hm_anchor_inclusive_bundle.v1":
        raise ValueError("unexpected anchor manifest schema")
    transactions_sha256 = sha256_file(transactions_path)
    if transactions_sha256 != args.expected_transactions_sha256:
        raise ValueError("raw transaction hash mismatch")
    extract_summary = json.loads(extract_summary_path.read_text(encoding="utf-8"))
    if extract_summary.get("schema") != "hm_anchor_inclusive_extract.v1":
        raise ValueError("unexpected extraction summary schema")
    if Path(extract_summary.get("source", "")).resolve() != transactions_path:
        raise ValueError("extract summary binds another transaction file")
    if extract_summary.get("rows_first_pass") != extract_summary.get("rows_second_pass"):
        raise ValueError("extractor passes scanned different row counts")
    if int(extract_summary.get("rows_first_pass", -1)) <= 0:
        raise ValueError("extract summary has no input rows")
    if extract_summary.get("malformed_first_pass") != 0 or extract_summary.get("malformed_second_pass") != 0:
        raise ValueError("extractor reported malformed rows")
    expected_sources = anchor_manifest["sources"]
    for path, field in (
        (users_path, "users_tsv_sha256"),
        (catalog_path, "catalog_tsv_sha256"),
        (mapping_path, "hm_phase2_data_sha256"),
    ):
        if sha256_file(path) != expected_sources[field]:
            raise ValueError(f"source hash mismatch: {field}")

    embedding_manifest = json.loads(embedding_manifest_path.read_text(encoding="utf-8"))
    if embedding_manifest.get("representation") != "rich-reserialized":
        raise ValueError("rebuild requires rich-reserialized embeddings")
    if embedding_manifest.get("embedding_sha256") != sha256_file(embedding_path):
        raise ValueError("embedding hash mismatch")
    embeddings = np.load(embedding_path, mmap_mode="r")
    if list(embeddings.shape) != embedding_manifest.get("embedding_shape"):
        raise ValueError("embedding shape mismatch")
    mapping = load_mapping(mapping_path)

    records: dict[tuple[str, str], list[int]] = {}
    raw_targets: dict[tuple[str, str], int] = {}
    with users_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            key = (row["window"], row["customer_id"])
            stable = map_events(row["stable_article_ids"], mapping, len(embeddings))
            boundary = map_events(row["boundary_article_ids"], mapping, len(embeddings))
            sequence = stable + boundary
            if key in records:
                raise ValueError(f"duplicate user/window record: {key}")
            records[key] = sequence
            raw_targets[key] = int(row["target_article_id"])

    raw_counts: dict[str, dict[int, int]] = {window: {} for window in WINDOWS}
    with catalog_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            raw_counts[row["window"]][int(row["article_id"])] = int(row["count"])

    output_manifest: dict[str, Any] = {
        "schema": "hm_anchor_inclusive_rebuild_input.v1",
        "protocol": {
            "history": "ordered mapped transaction events with t_dat <= g_u; duplicates retained",
            "full_history_use": "zero-training scorer screen",
            "last50_use": "matched reachability and GRU intervention",
            "candidate_catalog": anchor_manifest["protocol"]["candidate_catalog"],
            "target": anchor_manifest["protocol"]["target"],
        },
        "sources": {
            "anchor_manifest": str(anchor_manifest_path),
            "anchor_manifest_sha256": sha256_file(anchor_manifest_path),
            "users_tsv": str(users_path),
            "users_tsv_sha256": sha256_file(users_path),
            "catalog_tsv": str(catalog_path),
            "catalog_tsv_sha256": sha256_file(catalog_path),
            "hm_phase2_data": str(mapping_path),
            "hm_phase2_data_sha256": sha256_file(mapping_path),
            "embeddings": str(embedding_path),
            "embeddings_sha256": sha256_file(embedding_path),
            "embedding_manifest": str(embedding_manifest_path),
            "embedding_manifest_sha256": sha256_file(embedding_manifest_path),
            "transactions": str(transactions_path),
            "transactions_sha256": transactions_sha256,
            "extractor_source": str(extractor_source_path),
            "extractor_source_sha256": sha256_file(extractor_source_path),
            "extract_summary": str(extract_summary_path),
            "extract_summary_sha256": sha256_file(extract_summary_path),
            "extract_rows_per_pass": int(extract_summary["rows_first_pass"]),
            "extract_malformed_rows_per_pass": 0,
        },
        "windows": {},
    }

    for window in WINDOWS:
        source_bundle_path = anchor_manifest_path.parent / anchor_manifest["windows"][window]["bundle"]
        if sha256_file(source_bundle_path) != anchor_manifest["windows"][window]["bundle_sha256"]:
            raise ValueError(f"anchor bundle hash mismatch: {window}")
        with np.load(source_bundle_path, allow_pickle=False) as source:
            arrays = {name: np.asarray(source[name]) for name in source.files}
        user_ids = arrays["user_ids"].astype(str)
        catalog_articles = arrays["catalog_articles"].astype(np.int64)
        target_articles = catalog_articles[arrays["target_indices"].astype(np.int64)]
        sequences: list[list[int]] = []
        for uid, target in zip(user_ids, target_articles):
            key = (window, uid)
            sequence = records.get(key)
            if not sequence:
                raise ValueError(f"missing mapped ordered history: {key}")
            if raw_targets.get(key) != int(target):
                raise ValueError(f"target mismatch: {key}")
            sequences.append(sequence)
        full_rows, full_offsets = flatten(sequences)
        last50_rows, last50_offsets = flatten([sequence[-50:] for sequence in sequences])
        counts = np.asarray([raw_counts[window][int(item)] for item in catalog_articles], dtype=np.int32)
        if not np.allclose(arrays["popularity"], counts / counts.max(), atol=1e-7):
            raise ValueError(f"catalog count/popularity mismatch: {window}")
        output_path = output_dir / f"air01_{window}.npz"
        if output_path.exists():
            raise FileExistsError(output_path)
        temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp.npz")
        np.savez_compressed(
            temporary,
            **arrays,
            counts=counts,
            full_history_rows=full_rows,
            full_history_offsets=full_offsets,
            last50_history_rows=last50_rows,
            last50_history_offsets=last50_offsets,
        )
        temporary.replace(output_path)
        lengths = np.diff(full_offsets)
        distinct_lengths = np.asarray([len(set(sequence)) for sequence in sequences], dtype=np.int64)
        duplicate_events = lengths - distinct_lengths
        output_manifest["windows"][window] = {
            "bundle": output_path.name,
            "bundle_sha256": sha256_file(output_path),
            "source_bundle_sha256": sha256_file(source_bundle_path),
            "n_eval": int(len(user_ids)),
            "n_catalog": int(len(catalog_articles)),
            "eval_uids_sha256": hash_strings(user_ids),
            "target_articles_sha256": hash_ints(target_articles),
            "catalog_articles_sha256": hash_ints(catalog_articles),
            "full_history_events": int(len(full_rows)),
            "last50_history_events": int(len(last50_rows)),
            "ordered_full_history_sha256": hash_sequences(sequences),
            "users_with_duplicate_events": int((duplicate_events > 0).sum()),
            "duplicate_event_occurrences": int(duplicate_events.sum()),
            "history_length": {
                "mean": float(lengths.mean()),
                "p95": float(np.quantile(lengths, 0.95)),
                "max": int(lengths.max()),
            },
        }

    atomic_json(output_dir / "manifest.json", output_manifest)
    print(json.dumps(output_manifest, indent=2))


if __name__ == "__main__":
    main()
