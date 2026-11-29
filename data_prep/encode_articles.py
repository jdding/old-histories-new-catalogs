"""Encode the 13 product fields used by the frozen MiniLM representation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from build_item_mapping import ARTICLE_SHA256


RICH_FIELDS = (
    "prod_name",
    "product_type_name",
    "product_group_name",
    "graphical_appearance_name",
    "colour_group_name",
    "perceived_colour_value_name",
    "perceived_colour_master_name",
    "department_name",
    "index_name",
    "index_group_name",
    "section_name",
    "garment_group_name",
    "detail_desc",
)


FIELD_LABELS = {
    "prod_name": "product",
    "product_type_name": "type",
    "product_group_name": "group",
    "graphical_appearance_name": "appearance",
    "colour_group_name": "color",
    "perceived_colour_value_name": "color value",
    "perceived_colour_master_name": "color family",
    "department_name": "department",
    "index_name": "index",
    "index_group_name": "index group",
    "section_name": "section",
    "garment_group_name": "garment group",
    "detail_desc": "description",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def clean_value(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return " ".join(str(value).strip().split())


def serialized_text(row: pd.Series, fields: tuple[str, ...]) -> str:
    parts = []
    seen = set()
    for field in fields:
        value = clean_value(row.get(field))
        if not value:
            continue
        key = value.casefold()
        if key in seen:
            continue
        seen.add(key)
        parts.append(f"{FIELD_LABELS[field]}: {value}")
    if not parts:
        raise ValueError(f"article {row.get('article_id')} has no rich text")
    return "; ".join(parts)


def load_item2idx(path: Path) -> dict[int, int]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    mapping = {int(key): int(value) for key, value in payload["item2idx"].items()}
    ordered = sorted(mapping, key=mapping.get)
    digest = hashlib.sha256(np.asarray(ordered, dtype="<i8").tobytes()).hexdigest()
    if digest != ARTICLE_SHA256 or any(mapping[key] != i for i, key in enumerate(ordered, 1)):
        raise ValueError("The article mapping differs from the paper")
    return mapping


def encode(args: argparse.Namespace) -> None:
    from sentence_transformers import SentenceTransformer

    articles_path = Path(args.articles)
    phase2_path = Path(args.hm_phase2_data)
    output = Path(args.output)
    manifest_path = output.with_suffix(".json")
    if output.exists() or manifest_path.exists():
        raise FileExistsError(output)
    item2idx = load_item2idx(phase2_path)
    fields = RICH_FIELDS
    articles = pd.read_csv(articles_path, usecols=("article_id",) + fields)
    articles["article_id"] = articles["article_id"].astype(np.int64)
    articles = articles[articles["article_id"].isin(item2idx)].copy()
    if len(articles) != len(item2idx) or articles["article_id"].nunique() != len(item2idx):
        raise ValueError("article metadata does not cover the locked mapped universe")
    articles["embedding_row"] = articles["article_id"].map(item2idx)
    articles.sort_values("embedding_row", inplace=True)
    expected_rows = np.arange(1, len(item2idx) + 1, dtype=np.int64)
    if not np.array_equal(articles["embedding_row"].to_numpy(), expected_rows):
        raise ValueError("item mapping is not contiguous after metadata join")
    texts = [serialized_text(row, fields) for _, row in articles.iterrows()]
    text_digest = hashlib.sha256()
    for text in texts:
        text_digest.update(text.encode("utf-8") + b"\0")
    if text_digest.hexdigest() != "9e01075f43ed03e69b180a07b3c4d4c00c3712645d0346ce5c85cf5aee31adb2":
        raise ValueError("The ordered product texts differ from the paper")
    model = SentenceTransformer(args.model, device=args.device)
    vectors = model.encode(
        texts,
        batch_size=args.batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)
    if vectors.shape != (len(texts), 384) or not np.isfinite(vectors).all():
        raise ValueError(f"unexpected rich embedding array: {vectors.shape}")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, rtol=0.0, atol=2e-5):
        raise ValueError("rich embeddings are not normalized")
    matrix = np.zeros((len(item2idx) + 1, 384), dtype=np.float32)
    matrix[expected_rows] = vectors
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp.npy")
    try:
        np.save(temporary, matrix)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    manifest = {
        "schema": "kde_r006_embedding.v2",
        "contract": "R006-SAME-UNIVERSE-SHARED-TEMPLATE",
        "representation": "rich-reserialized",
        "model": args.model,
        "device": args.device,
        "text_fields": list(fields),
        "ordered_text_sha256": text_digest.hexdigest(),
        "article_order_sha256": ARTICLE_SHA256,
        "text_template": "semicolon-separated labeled nonempty fields with case-insensitive duplicate suppression",
        "articles_sha256": sha256_file(articles_path),
        "hm_phase2_data_sha256": sha256_file(phase2_path),
        "mapped_items": len(item2idx),
        "encoded_items": len(texts),
        "embedding_shape": list(matrix.shape),
        "embedding_sha256": sha256_file(output),
        "row0_norm": float(np.linalg.norm(matrix[0])),
    }
    atomic_json(manifest_path, manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", required=True)
    parser.add_argument("--hm-phase2-data", required=True, help="Mapping written by build_item_mapping.py")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", required=True)
    encode(parser.parse_args())
