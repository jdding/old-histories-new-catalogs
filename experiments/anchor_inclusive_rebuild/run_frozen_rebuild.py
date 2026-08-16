#!/usr/bin/env python3
"""Frozen rich-text scorer and reachability rebuild for t<=g_u histories."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


SIGMA = 0.25
ALPHAS = (0.25, 0.5, 0.6, 0.75, 0.9)
METHODS = ("mean", "knn", "kde", "ckernel")
SUBSETS = ("C", "D", "P", "CD", "CP", "DP", "CDP")
EPSILON = 1e-10
SCORE_QUANTIZATION = 1_000_000.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--embedding-manifest", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--catalog-chunk-size", type=int, default=4096)
    parser.add_argument("--max-users", type=int)
    parser.add_argument("--max-candidates", type=int)
    parser.add_argument("--progress-every-users", type=int, default=256)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--summary", required=True)
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    return device


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def config_names() -> list[str]:
    return ["popularity"] + [f"{method}:a={alpha:g}" for method in METHODS for alpha in ALPHAS]


def metric_summary(ranks: np.ndarray) -> dict[str, float]:
    hit = ranks <= 10
    ndcg = np.where(hit, 1.0 / np.log2(ranks.astype(float) + 1.0), 0.0)
    return {"hit10": float(hit.mean()), "ndcg10": float(ndcg.mean())}


def padded_history(
    rows: np.ndarray,
    offsets: np.ndarray,
    embeddings: np.ndarray,
    indices: list[int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    sequences = [rows[offsets[index] : offsets[index + 1]] for index in indices]
    width = max(len(sequence) for sequence in sequences)
    matrix = np.zeros((len(indices), width, embeddings.shape[1]), dtype=np.float32)
    mask = np.zeros((len(indices), width), dtype=np.bool_)
    for local, sequence in enumerate(sequences):
        values = np.asarray(embeddings[sequence], dtype=np.float32)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if not np.isfinite(values).all() or bool((norms <= EPSILON).any()):
            raise ValueError("history contains invalid embedding")
        matrix[local, : len(sequence)] = values / norms
        mask[local, : len(sequence)] = True
    return torch.as_tensor(matrix, device=device), torch.as_tensor(mask, device=device)


def target_rank_update(
    score: torch.Tensor,
    target_score: torch.Tensor,
    candidate_indices: torch.Tensor,
    target_indices: torch.Tensor,
) -> torch.Tensor:
    score_key = torch.round(score * SCORE_QUANTIZATION).to(torch.int64)
    target_key = torch.round(target_score * SCORE_QUANTIZATION).to(torch.int64)
    return (score_key > target_key[:, None]).sum(dim=1) + (
        (score_key == target_key[:, None]) & (candidate_indices[None, :] < target_indices[:, None])
    ).sum(dim=1)


def semantic_scores(
    history: torch.Tensor,
    mask: torch.Tensor,
    catalog: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    lengths = mask.sum(dim=1).float()
    mean = history.sum(dim=1) / lengths[:, None]
    centroid = torch.nn.functional.normalize(mean, dim=1)
    cosine = torch.clamp(centroid @ catalog.T, -1.0, 1.0)
    anchors = torch.clamp(torch.einsum("bld,md->blm", history, catalog), -1.0, 1.0)
    anchors = anchors.masked_fill(~mask[:, :, None], -torch.inf)
    knn = anchors.max(dim=1).values
    log_votes = -((1.0 - anchors) ** 2) / (2.0 * SIGMA**2)
    log_density = torch.logsumexp(log_votes, dim=1) - torch.log(lengths)[:, None]
    kde = torch.exp(log_density)
    density_identity = 1.0 - SIGMA * torch.sqrt(torch.clamp(-2.0 * log_density, min=0.0))
    ckernel = torch.exp(-((1.0 - cosine) ** 2) / (2.0 * SIGMA**2))
    return {"mean": cosine, "knn": knn, "kde": kde, "ckernel": ckernel}, cosine, density_identity


def chunk_scores(
    full_history: torch.Tensor,
    full_mask: torch.Tensor,
    last_history: torch.Tensor,
    last_mask: torch.Tensor,
    catalog: torch.Tensor,
    pop_chunk: torch.Tensor,
    p_chunk: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
    full_scores, _, _ = semantic_scores(full_history, full_mask, catalog)
    last_scores, c_score, d_score = semantic_scores(last_history, last_mask, catalog)
    candidates: dict[str, torch.Tensor] = {
        "popularity": pop_chunk[None].expand(len(full_history), -1)
    }
    for method in METHODS:
        for alpha in ALPHAS:
            candidates[f"{method}:a={alpha:g}"] = (
                alpha * full_scores[method] + (1.0 - alpha) * pop_chunk[None]
            )
    matched = 0.5 * last_scores["knn"] + 0.5 * pop_chunk[None]
    coordinates = {
        "C": c_score,
        "D": d_score,
        "P": p_chunk[None].expand(len(full_history), -1),
    }
    return candidates, matched, coordinates


def restrict_catalog(arrays: dict[str, np.ndarray], max_candidates: int | None) -> dict[str, np.ndarray]:
    if max_candidates is None or max_candidates >= len(arrays["catalog_rows"]):
        return arrays
    target_indices = arrays["target_indices"].astype(np.int64)
    selected = set(range(min(max_candidates, len(arrays["catalog_rows"]))))
    selected.update(int(value) for value in target_indices)
    selected_array = np.asarray(sorted(selected), dtype=np.int64)
    remap = np.full(len(arrays["catalog_rows"]), -1, dtype=np.int64)
    remap[selected_array] = np.arange(len(selected_array), dtype=np.int64)
    output = dict(arrays)
    for name in ("catalog_articles", "catalog_rows", "popularity", "counts"):
        output[name] = arrays[name][selected_array]
    output["target_indices"] = remap[target_indices]
    return output


def score_window(
    window: str,
    bundle_path: Path,
    embeddings: np.ndarray,
    device: torch.device,
    batch_size: int,
    chunk_size: int,
    max_users: int | None,
    max_candidates: int | None,
    progress_every_users: int,
    output_dir: Path,
) -> dict[str, Any]:
    with np.load(bundle_path, allow_pickle=False) as bundle:
        arrays = {name: np.asarray(bundle[name]) for name in bundle.files}
    n_users = len(arrays["user_ids"]) if max_users is None else min(max_users, len(arrays["user_ids"]))
    for name in ("user_ids", "target_indices", "strict_with_mapped_boundary"):
        arrays[name] = arrays[name][:n_users]
    for prefix in ("full_history", "last50_history"):
        end = int(arrays[f"{prefix}_offsets"][n_users])
        arrays[f"{prefix}_rows"] = arrays[f"{prefix}_rows"][:end]
        arrays[f"{prefix}_offsets"] = arrays[f"{prefix}_offsets"][: n_users + 1]
    arrays = restrict_catalog(arrays, max_candidates)
    names = config_names()
    ranks = np.empty((n_users, len(names)), dtype=np.int32)
    matched_ranks = np.empty(n_users, dtype=np.int32)
    dominators = np.empty((n_users, len(SUBSETS)), dtype=np.int32)
    target_coordinates = np.empty((n_users, 3), dtype=np.float32)

    catalog_np = np.asarray(embeddings[arrays["catalog_rows"]], dtype=np.float32)
    norms = np.linalg.norm(catalog_np, axis=1, keepdims=True)
    if not np.isfinite(catalog_np).all() or bool((norms <= EPSILON).any()):
        raise ValueError("catalog contains invalid embedding")
    catalog_np /= norms
    max_pop = torch.as_tensor(arrays["popularity"], dtype=torch.float32, device=device)
    counts = arrays["counts"].astype(np.float64)
    log_pop_np = np.log1p(counts) / np.log1p(counts.max())
    log_pop = torch.as_tensor(log_pop_np, dtype=torch.float32, device=device)
    target_indices_np = arrays["target_indices"].astype(np.int64)
    order = sorted(range(n_users), key=lambda index: int(arrays["full_history_offsets"][index + 1] - arrays["full_history_offsets"][index]))
    started = time.perf_counter()

    with torch.no_grad():
        for start in range(0, n_users, batch_size):
            batch_indices = order[start : start + batch_size]
            target_indices = torch.as_tensor(target_indices_np[batch_indices], device=device)
            full_history, full_mask = padded_history(
                arrays["full_history_rows"], arrays["full_history_offsets"], embeddings, batch_indices, device
            )
            last_history, last_mask = padded_history(
                arrays["last50_history_rows"], arrays["last50_history_offsets"], embeddings, batch_indices, device
            )
            rank_counts = torch.zeros((len(batch_indices), len(names)), dtype=torch.int64, device=device)
            matched_counts = torch.zeros(len(batch_indices), dtype=torch.int64, device=device)
            dominance_counts = torch.zeros((len(batch_indices), len(SUBSETS)), dtype=torch.int64, device=device)
            target_base_scores = {
                name: torch.empty(len(batch_indices), dtype=torch.float32, device=device) for name in names
            }
            target_matched = torch.empty(len(batch_indices), dtype=torch.float32, device=device)
            target_coordinate = {
                name: torch.empty(len(batch_indices), dtype=torch.float32, device=device) for name in "CDP"
            }
            target_seen = torch.zeros(len(batch_indices), dtype=torch.bool, device=device)

            # Pass 1 obtains each target from the exact candidate chunk computation.
            for chunk_start in range(0, len(catalog_np), chunk_size):
                chunk_end = min(chunk_start + chunk_size, len(catalog_np))
                in_chunk = (target_indices >= chunk_start) & (target_indices < chunk_end)
                if not bool(in_chunk.any()):
                    continue
                catalog = torch.as_tensor(catalog_np[chunk_start:chunk_end], device=device)
                candidates, matched_score, coordinates = chunk_scores(
                    full_history, full_mask, last_history, last_mask, catalog,
                    max_pop[chunk_start:chunk_end], log_pop[chunk_start:chunk_end],
                )
                rows = torch.nonzero(in_chunk, as_tuple=False).squeeze(1)
                columns = target_indices[rows] - chunk_start
                for name in names:
                    target_base_scores[name][rows] = candidates[name][rows, columns]
                target_matched[rows] = matched_score[rows, columns]
                for name in "CDP":
                    target_coordinate[name][rows] = coordinates[name][rows, columns]
                target_seen[rows] = True
            if not bool(target_seen.all()):
                raise RuntimeError("target was not scored in candidate chunks")

            # Pass 2 computes ranks and dominance against those chunk-identical targets.
            for chunk_start in range(0, len(catalog_np), chunk_size):
                chunk_end = min(chunk_start + chunk_size, len(catalog_np))
                candidate_indices = torch.arange(chunk_start, chunk_end, device=device)
                catalog = torch.as_tensor(catalog_np[chunk_start:chunk_end], device=device)
                pop_chunk = max_pop[chunk_start:chunk_end]
                candidates, matched_score, coordinates = chunk_scores(
                    full_history, full_mask, last_history, last_mask, catalog,
                    pop_chunk, log_pop[chunk_start:chunk_end],
                )
                for method_index, name in enumerate(names):
                    rank_counts[:, method_index] += target_rank_update(
                        candidates[name], target_base_scores[name], candidate_indices, target_indices
                    )
                matched_counts += target_rank_update(
                    matched_score, target_matched, candidate_indices, target_indices
                )
                for subset_index, subset in enumerate(SUBSETS):
                    weak = torch.ones_like(coordinates["C"], dtype=torch.bool)
                    strict = torch.zeros_like(coordinates["C"], dtype=torch.bool)
                    for coordinate in subset:
                        candidate_key = torch.round(
                            coordinates[coordinate] * SCORE_QUANTIZATION
                        ).to(torch.int64)
                        target_key = torch.round(
                            target_coordinate[coordinate] * SCORE_QUANTIZATION
                        ).to(torch.int64)
                        weak &= candidate_key >= target_key[:, None]
                        strict |= candidate_key > target_key[:, None]
                    dominance_counts[:, subset_index] += (weak & strict).sum(dim=1)

            idx = np.asarray(batch_indices)
            ranks[idx] = (rank_counts + 1).cpu().numpy().astype(np.int32)
            matched_ranks[idx] = (matched_counts + 1).cpu().numpy().astype(np.int32)
            dominators[idx] = dominance_counts.cpu().numpy().astype(np.int32)
            target_coordinates[idx] = torch.stack(tuple(target_coordinate[name] for name in "CDP"), dim=1).cpu().numpy()
            completed = min(start + len(batch_indices), n_users)
            if completed == n_users or completed % progress_every_users < len(batch_indices):
                print(json.dumps({"phase": "air01_frozen", "window": window, "users": completed, "total": n_users, "elapsed_s": round(time.perf_counter() - started, 2)}), flush=True)

    output_path = output_dir / f"frozen_{window}.npz"
    atomic_npz(
        output_path,
        user_ids=arrays["user_ids"].astype("U64"),
        catalog_articles=arrays["catalog_articles"].astype(np.int64),
        target_indices=target_indices_np.astype(np.int32),
        strict_with_mapped_boundary=arrays["strict_with_mapped_boundary"].astype(np.bool_),
        ranks=ranks,
        method_names=np.asarray(names),
        matched_knn_ranks=matched_ranks,
        dominators=dominators,
        subset_names=np.asarray(SUBSETS),
        target_coordinates=target_coordinates,
    )
    return {
        "window": window,
        "n_eval": n_users,
        "n_catalog": int(len(catalog_np)),
        "run_scope": "full" if max_users is None and max_candidates is None else "smoke",
        "bundle": str(bundle_path),
        "bundle_sha256": sha256_file(bundle_path),
        "receipt": str(output_path),
        "receipt_sha256": sha256_file(output_path),
        "metrics": {name: metric_summary(ranks[:, index]) for index, name in enumerate(names)},
        "matched_last50_knn_pop": metric_summary(matched_ranks),
        "cdp_dominance": {str(k): float((dominators[:, SUBSETS.index("CDP")] >= k).mean()) for k in (1, 5, 10, 20)},
        "elapsed_seconds": float(time.perf_counter() - started),
    }


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.catalog_chunk_size < 10:
        raise ValueError("invalid batch or chunk size")
    device = resolve_device(args.device)
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "hm_anchor_inclusive_rebuild_input.v1":
        raise ValueError("unexpected rebuild manifest schema")
    embedding_path = Path(args.embeddings).resolve()
    embedding_manifest_path = Path(args.embedding_manifest).resolve()
    embedding_manifest = json.loads(embedding_manifest_path.read_text(encoding="utf-8"))
    if embedding_manifest.get("embedding_sha256") != sha256_file(embedding_path):
        raise ValueError("embedding hash mismatch")
    if manifest["sources"]["embeddings_sha256"] != sha256_file(embedding_path):
        raise ValueError("prepared manifest binds another embedding")
    embeddings = np.load(embedding_path, mmap_mode="r")
    output_dir = Path(args.output_dir).resolve()
    windows = {}
    for window, row in manifest["windows"].items():
        bundle_path = manifest_path.parent / row["bundle"]
        if sha256_file(bundle_path) != row["bundle_sha256"]:
            raise ValueError(f"prepared bundle hash mismatch: {window}")
        windows[window] = score_window(
            window, bundle_path, embeddings, device, args.batch_size,
            args.catalog_chunk_size, args.max_users, args.max_candidates,
            args.progress_every_users, output_dir,
        )
    summary_path = Path(args.summary).resolve()
    for row in windows.values():
        row["receipt"] = os.path.relpath(Path(row["receipt"]), summary_path.parent)
    payload = {
        "schema": "hm_air01_frozen_rebuild.v1",
        "run_scope": "full" if args.max_users is None and args.max_candidates is None else "smoke",
        "device": str(device),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "embedding_manifest_sha256": sha256_file(embedding_manifest_path),
        "history_contract": {"baseline": "all ordered t<=g_u events", "certificate": "last 50 ordered t<=g_u events"},
        "sigma": SIGMA,
        "alphas": list(ALPHAS),
        "score_comparison": "round to 1e-6, then score descending and catalog index ascending",
        "windows": windows,
        "september_used_for_selection": False,
    }
    atomic_json(summary_path, payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
