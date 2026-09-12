#!/usr/bin/env python3
"""Fixed GRU checkpoint replay on ordered t<=g_u histories."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


SIGMA = 0.25
ALPHA = 0.5
EPSILON = 1e-10
SCORE_QUANTIZATION = 1_000_000.0
EXPERIMENT_ID = "AIGRU-02"
CHECKPOINT_SCHEMA = "ohnc_aigru02_checkpoint.v1"
TRAINING_RECEIPT_SCHEMA = "ohnc_aigru02_training_receipt.v1"
EXPECTED_SEEDS = {42, 43, 44}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--embedding-manifest", required=True)
    parser.add_argument("--model-py", required=True)
    parser.add_argument("--training-receipt", action="append", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--catalog-chunk-size", type=int, default=4096)
    parser.add_argument("--max-users", type=int)
    parser.add_argument("--max-candidates", type=int)
    parser.add_argument("--progress-every-users", type=int, default=256)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--summary", required=True)
    return parser.parse_args()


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


def load_model_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("air01_nb_model", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(name)


def resolve_checkpoint(receipt_path: Path, receipt: dict[str, Any]) -> Path:
    recorded = Path(receipt["checkpoint"])
    candidates = [recorded, receipt_path.parent / recorded.name]
    if not recorded.is_absolute():
        candidates.insert(1, receipt_path.parent / recorded)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(recorded)


def validate_training_lineage(
    checkpoint: dict[str, Any],
    receipt: dict[str, Any],
    evaluation_embedding_manifest_sha256: str,
    model_py_sha256: str,
    full_requested: bool,
) -> None:
    if checkpoint.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unexpected checkpoint schema")
    if receipt.get("schema") != TRAINING_RECEIPT_SCHEMA:
        raise ValueError("unexpected training receipt schema")
    if checkpoint.get("experiment_id") != EXPERIMENT_ID or receipt.get("experiment_id") != EXPERIMENT_ID:
        raise ValueError("checkpoint or receipt belongs to another experiment")
    for field in ("model_family", "seed", "run_scope"):
        if checkpoint.get(field) != receipt.get(field):
            raise ValueError(f"checkpoint and training receipt {field} differ")
    if checkpoint.get("selected_epoch") != receipt.get("selected", {}).get("epoch"):
        raise ValueError("checkpoint and training receipt selected epoch differ")
    for field in (
        "prepared_manifest_sha256",
        "embedding_manifest_sha256",
        "validation_candidate_content_sha256",
        "validation_candidate_sampling",
        "run_contract",
        "seed44_authorization_sha256",
    ):
        if checkpoint.get(field) != receipt.get(field):
            raise ValueError(f"checkpoint and training receipt {field} differ")
    if receipt.get("embedding_manifest_sha256") != evaluation_embedding_manifest_sha256:
        raise ValueError("training and evaluation embedding manifests differ")
    if receipt.get("code_sha256", {}).get("model.py") != model_py_sha256:
        raise ValueError("evaluation model.py differs from the training implementation")
    if receipt.get("september_outcomes_used_for_training_or_selection") is not False:
        raise ValueError("training receipt does not prove September exclusion")
    if full_requested and receipt.get("run_scope") != "full":
        raise ValueError("smoke checkpoint cannot produce a paper-facing full result")
    if full_requested and not receipt.get("run_contract"):
        raise ValueError("full training receipt lacks registered run contract")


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
    matrix_rows = np.zeros((len(indices), width), dtype=np.int64)
    valid = np.zeros((len(indices), width), dtype=np.bool_)
    for local, sequence in enumerate(sequences):
        matrix_rows[local, : len(sequence)] = sequence
        valid[local, : len(sequence)] = True
    values = np.asarray(embeddings[matrix_rows], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("history contains non-finite embedding")
    return torch.as_tensor(values, device=device), torch.as_tensor(valid, device=device)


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


def chunk_scores(
    users: torch.Tensor,
    projected_history: torch.Tensor,
    valid: torch.Tensor,
    centroid: torch.Tensor,
    lengths: torch.Tensor,
    catalog: torch.Tensor,
    pop_chunk: torch.Tensor,
    p_chunk: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    direct = users @ catalog.T
    anchors = torch.clamp(torch.einsum("bld,md->blm", projected_history, catalog), -1.0, 1.0)
    anchors = anchors.masked_fill(~valid[:, :, None], -torch.inf)
    knn = anchors.max(dim=1).values
    geometry = ALPHA * knn + (1.0 - ALPHA) * pop_chunk[None]
    c_score = torch.clamp(centroid @ catalog.T, -1.0, 1.0)
    log_votes = -((1.0 - anchors) ** 2) / (2.0 * SIGMA**2)
    log_density = torch.logsumexp(log_votes, dim=1) - torch.log(lengths)[:, None]
    d_score = 1.0 - SIGMA * torch.sqrt(torch.clamp(-2.0 * log_density, min=0.0))
    return direct, geometry, {"C": c_score, "D": d_score, "P": p_chunk[None].expand(len(users), -1)}


def score_window(
    window: str,
    bundle_path: Path,
    embeddings: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    chunk_size: int,
    max_users: int | None,
    max_candidates: int | None,
    progress_every_users: int,
    seed: int,
    output_dir: Path,
) -> dict[str, Any]:
    with np.load(bundle_path, allow_pickle=False) as bundle:
        arrays = {name: np.asarray(bundle[name]) for name in bundle.files}
    n_users = len(arrays["user_ids"]) if max_users is None else min(max_users, len(arrays["user_ids"]))
    for name in ("user_ids", "target_indices", "strict_with_mapped_boundary"):
        arrays[name] = arrays[name][:n_users]
    end = int(arrays["last50_history_offsets"][n_users])
    arrays["last50_history_rows"] = arrays["last50_history_rows"][:end]
    arrays["last50_history_offsets"] = arrays["last50_history_offsets"][: n_users + 1]
    arrays = restrict_catalog(arrays, max_candidates)
    target_indices_np = arrays["target_indices"].astype(np.int64)
    catalog_base = torch.as_tensor(np.asarray(embeddings[arrays["catalog_rows"]], dtype=np.float32), device=device)
    with torch.no_grad():
        projected_catalog = model.project_items(catalog_base)
    max_pop = torch.as_tensor(arrays["popularity"], dtype=torch.float32, device=device)
    counts = arrays["counts"].astype(np.float64)
    log_pop = torch.as_tensor(np.log1p(counts) / np.log1p(counts.max()), dtype=torch.float32, device=device)
    direct_ranks = np.empty(n_users, dtype=np.int32)
    geometry_ranks = np.empty(n_users, dtype=np.int32)
    dominators = np.empty(n_users, dtype=np.int32)
    target_coordinates = np.empty((n_users, 3), dtype=np.float32)
    order = sorted(range(n_users), key=lambda index: int(arrays["last50_history_offsets"][index + 1] - arrays["last50_history_offsets"][index]))
    started = time.perf_counter()

    with torch.no_grad():
        for start in range(0, n_users, batch_size):
            batch_indices = order[start : start + batch_size]
            sequence, valid = padded_history(
                arrays["last50_history_rows"], arrays["last50_history_offsets"], embeddings, batch_indices, device
            )
            users = model.encode_sequences(sequence, valid)
            projected_history = model.project_items(sequence)
            projected_history = projected_history.masked_fill(~valid[:, :, None], 0.0)
            lengths = valid.sum(dim=1).float()
            centroid = torch.nn.functional.normalize(projected_history.sum(dim=1) / lengths[:, None], dim=1)
            target_indices = torch.as_tensor(target_indices_np[batch_indices], device=device)
            direct_count = torch.zeros(len(batch_indices), dtype=torch.int64, device=device)
            geometry_count = torch.zeros(len(batch_indices), dtype=torch.int64, device=device)
            dominance_count = torch.zeros(len(batch_indices), dtype=torch.int64, device=device)
            direct_target = torch.empty(len(batch_indices), dtype=torch.float32, device=device)
            target_geometry = torch.empty(len(batch_indices), dtype=torch.float32, device=device)
            target_coordinate = {
                name: torch.empty(len(batch_indices), dtype=torch.float32, device=device) for name in "CDP"
            }
            target_seen = torch.zeros(len(batch_indices), dtype=torch.bool, device=device)

            for chunk_start in range(0, len(projected_catalog), chunk_size):
                chunk_end = min(chunk_start + chunk_size, len(projected_catalog))
                in_chunk = (target_indices >= chunk_start) & (target_indices < chunk_end)
                if not bool(in_chunk.any()):
                    continue
                direct, geometry, coordinates = chunk_scores(
                    users, projected_history, valid, centroid, lengths,
                    projected_catalog[chunk_start:chunk_end], max_pop[chunk_start:chunk_end],
                    log_pop[chunk_start:chunk_end],
                )
                rows = torch.nonzero(in_chunk, as_tuple=False).squeeze(1)
                columns = target_indices[rows] - chunk_start
                direct_target[rows] = direct[rows, columns]
                target_geometry[rows] = geometry[rows, columns]
                for name in "CDP":
                    target_coordinate[name][rows] = coordinates[name][rows, columns]
                target_seen[rows] = True
            if not bool(target_seen.all()):
                raise RuntimeError("target was not scored in candidate chunks")

            for chunk_start in range(0, len(projected_catalog), chunk_size):
                chunk_end = min(chunk_start + chunk_size, len(projected_catalog))
                candidate_indices = torch.arange(chunk_start, chunk_end, device=device)
                catalog = projected_catalog[chunk_start:chunk_end]
                direct, geometry, coordinates = chunk_scores(
                    users, projected_history, valid, centroid, lengths, catalog,
                    max_pop[chunk_start:chunk_end], log_pop[chunk_start:chunk_end],
                )
                direct_count += target_rank_update(direct, direct_target, candidate_indices, target_indices)
                geometry_count += target_rank_update(geometry, target_geometry, candidate_indices, target_indices)
                weak = torch.ones_like(coordinates["C"], dtype=torch.bool)
                strict = torch.zeros_like(coordinates["C"], dtype=torch.bool)
                for name in "CDP":
                    candidate_key = torch.round(coordinates[name] * SCORE_QUANTIZATION).to(torch.int64)
                    target_key = torch.round(target_coordinate[name] * SCORE_QUANTIZATION).to(torch.int64)
                    weak &= candidate_key >= target_key[:, None]
                    strict |= candidate_key > target_key[:, None]
                dominance_count += (weak & strict).sum(dim=1)

            idx = np.asarray(batch_indices)
            direct_ranks[idx] = (direct_count + 1).cpu().numpy().astype(np.int32)
            geometry_ranks[idx] = (geometry_count + 1).cpu().numpy().astype(np.int32)
            dominators[idx] = dominance_count.cpu().numpy().astype(np.int32)
            target_coordinates[idx] = torch.stack(tuple(target_coordinate[name] for name in "CDP"), dim=1).cpu().numpy()
            completed = min(start + len(batch_indices), n_users)
            if completed == n_users or completed % progress_every_users < len(batch_indices):
                print(json.dumps({"phase": "air01_learned", "seed": seed, "window": window, "users": completed, "total": n_users, "elapsed_s": round(time.perf_counter() - started, 2)}), flush=True)

    output_path = output_dir / f"learned_seed{seed}_{window}.npz"
    atomic_npz(
        output_path,
        user_ids=arrays["user_ids"].astype("U64"),
        catalog_articles=arrays["catalog_articles"].astype(np.int64),
        target_indices=target_indices_np.astype(np.int32),
        direct_ranks=direct_ranks,
        geometry_ranks=geometry_ranks,
        dominators=dominators,
        target_coordinates=target_coordinates,
    )
    return {
        "window": window,
        "n_eval": n_users,
        "n_catalog": int(len(projected_catalog)),
        "run_scope": "full" if max_users is None and max_candidates is None else "smoke",
        "receipt": str(output_path),
        "receipt_sha256": sha256_file(output_path),
        "direct": metric_summary(direct_ranks),
        "matched_knn_pop": metric_summary(geometry_ranks),
        "cdp_dominance": {str(k): float((dominators >= k).mean()) for k in (1, 5, 10, 20)},
        "elapsed_seconds": float(time.perf_counter() - started),
    }


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model_py_path = Path(args.model_py).resolve()
    model_py_sha256 = sha256_file(model_py_path)
    model_module = load_model_module(model_py_path)
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "hm_anchor_inclusive_rebuild_input.v1":
        raise ValueError("unexpected rebuild manifest schema")
    embedding_path = Path(args.embeddings).resolve()
    embedding_manifest_path = Path(args.embedding_manifest).resolve()
    embedding_manifest = json.loads(embedding_manifest_path.read_text(encoding="utf-8"))
    embedding_hash = sha256_file(embedding_path)
    embedding_manifest_sha256 = sha256_file(embedding_manifest_path)
    if embedding_manifest.get("embedding_sha256") != embedding_hash or manifest["sources"]["embeddings_sha256"] != embedding_hash:
        raise ValueError("embedding lineage mismatch")
    embeddings = np.load(embedding_path, mmap_mode="r")
    output_dir = Path(args.output_dir).resolve()
    seeds: dict[str, Any] = {}
    full_requested = args.max_users is None and args.max_candidates is None
    validated: list[tuple[Path, dict[str, Any], Path, dict[str, Any]]] = []

    for receipt_value in args.training_receipt:
        receipt_path = Path(receipt_value).resolve()
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        checkpoint_path = resolve_checkpoint(receipt_path, receipt)
        if sha256_file(checkpoint_path) != receipt.get("checkpoint_sha256"):
            raise ValueError("checkpoint hash mismatch")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        validate_training_lineage(
            checkpoint, receipt, embedding_manifest_sha256, model_py_sha256, full_requested
        )
        if receipt.get("model_family") != "gru4rec-sbert":
            raise ValueError("AIGRU-02 requires GRU4Rec-SBERT checkpoints")
        if full_requested and receipt.get("run_scope") != "full":
            raise ValueError("full AIGRU-02 evaluation requires full training receipts")
        validated.append((receipt_path, receipt, checkpoint_path, checkpoint))

    observed_seeds = [int(checkpoint["seed"]) for _, _, _, checkpoint in validated]
    if len(observed_seeds) != len(set(observed_seeds)) or set(observed_seeds) != EXPECTED_SEEDS:
        raise ValueError(f"AIGRU-02 requires exact seed set {sorted(EXPECTED_SEEDS)}")

    for receipt_path, receipt, checkpoint_path, checkpoint in validated:
        model = model_module.build_model(checkpoint["model_family"], **checkpoint["model_config"])
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.to(device).eval()
        seed = int(checkpoint["seed"])
        windows = {}
        for window, row in manifest["windows"].items():
            bundle_path = manifest_path.parent / row["bundle"]
            if sha256_file(bundle_path) != row["bundle_sha256"]:
                raise ValueError(f"bundle hash mismatch: {window}")
            windows[window] = score_window(
                window, bundle_path, embeddings, model, device, args.batch_size,
                args.catalog_chunk_size, args.max_users, args.max_candidates,
                args.progress_every_users,
                seed, output_dir,
            )
        seeds[str(seed)] = {
            "training_receipt": str(receipt_path),
            "training_receipt_sha256": sha256_file(receipt_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "selected_epoch": checkpoint["selected_epoch"],
            "training_history_contract": "ordered t<=g_u May/July calibration histories",
            "evaluation_history_contract": "last 50 ordered t<=g_u events",
            "windows": windows,
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary_path = Path(args.summary).resolve()
    for seed_row in seeds.values():
        for row in seed_row["windows"].values():
            row["receipt"] = os.path.relpath(Path(row["receipt"]), summary_path.parent)
    payload = {
        "schema": "ohnc_aigru02_evaluation.v1",
        "run_scope": "full" if args.max_users is None and args.max_candidates is None else "smoke",
        "device": str(device),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "embedding_manifest_sha256": sha256_file(embedding_manifest_path),
        "model_py_sha256": model_py_sha256,
        "score_comparison": "round to 1e-6, then score descending and catalog index ascending",
        "seeds": seeds,
        "claim_boundary": "Protocol-matched fixed-family representation intervention; conclusions remain conditional on this geometry, scorer, and dataset.",
        "september_used_for_model_or_checkpoint_selection": False,
    }
    atomic_json(summary_path, payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
