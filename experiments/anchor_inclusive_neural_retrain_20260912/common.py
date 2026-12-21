#!/usr/bin/env python3
"""Read training inputs and check their identities against the GRU experiment configuration."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


PREPARED_SCHEMA = "ohnc_aigru02_prepared.v1"
PREPARED_CONTRACT = "MAY_JULY_ANCHOR_INCLUSIVE_SELF_SUPERVISION_SEPTEMBER_OUTCOMES_UNUSED"
EMBEDDING_REPRESENTATION = "rich-reserialized"
LOCKED_PREPARED_MANIFEST_SHA256 = "aec382f09f3680399ac78eb0f1699b5bebfa792333c68a36b6d4e0401fdefb63"
LOCKED_PREPARED_NPZ_SHA256 = "a7f7eb520e4fa0b5bca326eadb907e24eb679c298bacfa7c0799e05a709d9b87"
LOCKED_EMBEDDING_MANIFEST_SHA256 = "91eb70835ce1dbc18eb9666c41522ef4d45f64b46ab9e873ad76cd4ec5d97454"
LOCKED_EMBEDDING_SHA256 = "be2835e3491b207e6b01da479118069d5678bda382fca31027a910294612da42"
LOCKED_PREPARED_FIELDS: dict[str, Any] = {
    "source_windows": ["2020-05", "2020-07"],
    "source_manifest_sha256": "bd2f9933e4ca8fb40c33a88f2307991970cd4d95b45eb23ee1e3b62376e26537",
    "source_bundle_sha256": {
        "2020-05": "1417a5e80651571be6acbca972b7b2cf0388926b40ac13e35c747425788631f4",
        "2020-07": "f514e891ec8a7329bead3f5d3cfd4ffa966db0f9e43bfd092917e867b1c4bcef",
    },
    "history_boundary": "ordered mapped transaction events with t_dat <= g_u; duplicates retained",
    "return_targets_used": False,
    "september_outcomes_used": False,
    "train_uid_sha256": "6f2205f309813ca783ed62a7d0c11304a11f921580296a8cc469517584c7e3d5",
    "validation_uid_sha256": "4da19877723aebaf15ae4164697392d743f3fbf27bfd8f9dd42da239529d12ef",
    "train_validation_uid_intersection": 0,
    "validation_split": "sha256(customer_id) mod 100",
    "validation_percent": 10,
    "max_seq_len": 50,
    "examples_per_user": 4,
    "users": {"train": 28518, "validation": 3195, "too_short": 6331},
    "examples": {"train": 86117, "validation": 9704},
    "prepared_npz": "sequences.npz",
    "prepared_npz_sha256": LOCKED_PREPARED_NPZ_SHA256,
}
LOCKED_EMBEDDING_FIELDS: dict[str, Any] = {
    "schema": "kde_r006_embedding.v2",
    "contract": "R006-SAME-UNIVERSE-SHARED-TEMPLATE",
    "representation": EMBEDDING_REPRESENTATION,
    "model": "sentence-transformers/all-MiniLM-L6-v2",
    "articles_sha256": "25f21882053517f7684ea43f524225a9481a7bb9aab9cf0abfc7fe8c4576a72b",
    "hm_phase2_data_sha256": "a9f50a69c6dd5dcf10c48386b8bcb86e3c14074b9542f3c290d32e7ac8de9210",
    "mapped_items": 91511,
    "encoded_items": 91511,
    "embedding_shape": [91512, 384],
    "embedding_sha256": LOCKED_EMBEDDING_SHA256,
    "row0_norm": 0.0,
}
REGISTERED_SHARED_PROTOCOL: dict[str, Any] = {
        "schema": "ohnc_aigru02_registered_protocol.v1",
    "input": {
        "prepared_manifest_sha256": LOCKED_PREPARED_MANIFEST_SHA256,
        "prepared_npz_sha256": LOCKED_PREPARED_NPZ_SHA256,
        "embedding_manifest_sha256": LOCKED_EMBEDDING_MANIFEST_SHA256,
        "embedding_sha256": LOCKED_EMBEDDING_SHA256,
        "input_dim": 384,
        "max_seq_len": 50,
    },
    "architecture_common": {
        "model_dim": 128,
        "dropout": 0.2,
        "temperature": 0.1,
        "item_projection": "shared_input_and_catalog_output",
        "item_normalization": "layernorm_then_l2",
        "user_normalization": "layernorm_then_l2",
    },
    "loss": {
        "name": "in_batch_cross_entropy",
        "logits": "normalized_user_dot_shared_projected_positive_div_temperature",
        "duplicate_target_policy": "keep_first_per_minibatch",
        "negative_source": "other_unique_targets_in_minibatch",
    },
    "optimizer": {
        "name": "AdamW",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "gradient_clip_norm": 5.0,
        "batch_size": 256,
    },
    "validation": {
        "maximum_epochs": 100,
        "patience": 10,
        "negatives": 1000,
        "candidate_seed": 20260912,
        "sampling": "uniform_without_replacement_rows_1_to_n_minus_1_excluding_target",
        "selection_metric": "sampled_ndcg10_then_hit10_then_mean_rank",
        "exact_metric_tie_policy": "retain_earliest_epoch",
        "target_column": 0,
        "candidate_universe": "embedding_rows_1_through_91511",
        "rank_tie_break": "smaller_embedding_row_first",
        "validation_batch_size": 128,
    },
    "training_order": {
        "epoch_shuffle_seed": "model_seed_plus_epoch",
        "gradient_accumulation": False,
    },
    "determinism": {"torch_deterministic_algorithms": True},
}
REGISTERED_FAMILY_PROTOCOLS: dict[str, dict[str, Any]] = {
    "sasrec-sbert": {
        "encoder": "causal_transformer",
        "layers": 2,
        "heads": 4,
        "feedforward_multiplier": 4,
        "activation": "gelu",
        "position_embedding": "learned_absolute",
    },
    "gru4rec-sbert": {
        "encoder": "packed_gru",
        "layers": 1,
        "padding": "contiguous_right_padding",
        "length_handling": "pack_padded_sequence_enforce_sorted_false",
    },
}
REGISTERED_GATE_SEEDS = (42, 43, 44)
LOCKED_R006_WINDOWS: dict[str, dict[str, Any]] = {
    "2020-05-01": {
        "manifest_sha256": "26b58e5b8a2a053a77bd9c4d0bd0db1522f010f74698b8d626badcce84093977",
        "bundle_sha256": "88091627490ed9c57067dfc09df1d5ac068a98b3014db065dc97be162d744417",
        "history_sha256": "635a5b3353fa1e262c6fea1f853810d7b2c4e42f4e11664602da9c859551ee3b",
        "eval_uids_nul_sha256": "158dd0d34d81ef0e3508cafeb03e871e6c322c93aa09f6b6eaaec059393242a3",
        "catalog_ids_sha256": "03b7f75fc6d008d324d3f3e925f4f2c4bc6927c6f5b292ad180cd0e1cd42dcc1",
        "candidate_rows_sha256": "37860e5598a27d8192b681236229b895f0f235597bc090693a463f06c8a4e7e3",
        "target_ids_sha256": "9ec98061bce52435ccbda8c2f8678293cd9cd63a902c8820325cccef8a34b9f3",
        "gt_indices_sha256": "7bc95c8b4f4fd89c76f7c6c78cb6caf727c8cd20b4e86830df678bdb3f7b211e",
        "n_eval": 7057,
        "n_catalog": 39260,
    },
    "2020-07-01": {
        "manifest_sha256": "59bdd8bc20cee85705f261807811fa8076735c92d72c4465e7dda64faf27c602",
        "bundle_sha256": "bf681b3e2dd218a337707102016160859e162c897403e9402975b124557d108e",
        "history_sha256": "e66000c109ecb1277854b6d386c308f7f626cba17f24fc6327f627f73dbfb206",
        "eval_uids_nul_sha256": "7f439adc3018a0e1ef17bcf638e67a3e5e4917d49f009904d7342420f7a6b83c",
        "catalog_ids_sha256": "1df17972d3115565ccc81a1fbfd78e71d4299144f0426e26d6a780feb9b12d0e",
        "candidate_rows_sha256": "000ebe8129efd3e4919df78ad47a03e21d7ec027c9bd525f4cf571ddac5be6de",
        "target_ids_sha256": "0a4b2cff2f793eda7ce0978e041ef63c64d19ac5c9032c6db68a85f84a33023f",
        "gt_indices_sha256": "e0325cf8c7a7a0c78ea4f423e13785ffaa1d32244957276074afb24d7c4bd01b",
        "n_eval": 12813,
        "n_catalog": 37834,
    },
    "2020-09-01": {
        "manifest_sha256": "a8c522cd623d9358ed3fb05924c913b46f8ac0ac2c56e2a65e2f58743ea9c2ed",
        "bundle_sha256": "ea5f7774928b3029fd46734a382b215a189f6305ad4bd03c52759622a0dd31c6",
        "history_sha256": "2358bbe5f0db3ab8f48ad3b2b5220cacece0cc676223edc41ebf00163532c469",
        "eval_uids_nul_sha256": "74dcd4233bb719aeb9ab345deb1b25645ca0ee3c65d0438434a453dae2931af1",
        "catalog_ids_sha256": "68326c52b6fdf861c6b44b4fff3d3a3af832a3308b1add764b31dd86f4e98d79",
        "candidate_rows_sha256": "3f2c414a797d867ae1590b707b1ecae26ce8cd824fbc64630a887513f86d1af9",
        "target_ids_sha256": "8ef6be37b3981879dbeec7e0b4c2fd4617877fd3c09d63b6e04337af0c516636",
        "gt_indices_sha256": "b9d8213e9f230d01851f5ca16e5aea6d0826e1f7cb59488cb02e01fb448d1804",
        "n_eval": 16861,
        "n_catalog": 40860,
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ndarray_bundle_sha256(arrays: Iterable[tuple[str, np.ndarray]]) -> str:
    """Hash array content independently of NPZ container timestamps/compression."""
    digest = hashlib.sha256()
    for name, value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(name.encode("ascii"))
        digest.update(b"\0")
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def require_exact_fields(actual: dict[str, Any], expected: dict[str, Any], label: str) -> None:
    for field, value in expected.items():
        if actual.get(field) != value:
            raise ValueError(f"{label} lock mismatch: {field}")


def registered_run_contract(family: str, seed: int, rebuilt_hashes: dict[str, str] | None = None) -> dict[str, Any]:
    if family not in REGISTERED_FAMILY_PROTOCOLS:
        raise ValueError(f"unsupported model family: {family}")
    if seed not in REGISTERED_GATE_SEEDS:
        raise ValueError(f"unsupported training seed: {seed}")
    shared = json.loads(json.dumps(REGISTERED_SHARED_PROTOCOL))
    if rebuilt_hashes is not None:
        shared["input"].update(rebuilt_hashes)
        shared["input"]["origin"] = "independent_rebuild"
    family_contract = json.loads(json.dumps(REGISTERED_FAMILY_PROTOCOLS[family]))
    return {
        "shared": shared,
        "shared_sha256": canonical_json_sha256(shared),
        "family": family_contract,
        "family_sha256": canonical_json_sha256(family_contract),
        "model_family": family,
        "seed": seed,
        "seed_role": "fixed_family_replication",
    }


def validate_catalog_identity(
    candidate_rows: np.ndarray, catalog_ids: np.ndarray | None = None
) -> None:
    rows = np.asarray(candidate_rows, dtype=np.int64)
    if rows.ndim != 1 or len(rows) == 0:
        raise ValueError("catalog rows must be a nonempty vector")
    if bool((rows == 0).any()):
        raise ValueError("catalog row zero is forbidden")
    if len(np.unique(rows)) != len(rows):
        raise ValueError("catalog contains duplicate embedding rows")
    if catalog_ids is not None:
        ids = np.asarray(catalog_ids, dtype=np.int64)
        if ids.shape != rows.shape:
            raise ValueError("catalog IDs and embedding rows differ in shape")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("catalog contains duplicate item IDs")


def string_sequence_nul_sha256(values: np.ndarray) -> str:
    digest = hashlib.sha256()
    for value in np.asarray(values).astype(str):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def little_endian_int64_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def validate_locked_r006_window(
    ref_date: str,
    manifest_path: Path,
    manifest: dict[str, Any],
    bundle_path: Path,
    history_path: Path,
    eval_uids: np.ndarray,
    catalog_ids: np.ndarray,
    candidate_rows: np.ndarray,
    gt_indices: np.ndarray,
) -> dict[str, Any]:
    lock = LOCKED_R006_WINDOWS.get(ref_date)
    if lock is None:
        raise ValueError("reference date is outside the three evaluation windows")
    observed = {
        "manifest_sha256": sha256_file(manifest_path),
        "bundle_sha256": sha256_file(bundle_path),
        "history_sha256": sha256_file(history_path),
        "eval_uids_nul_sha256": string_sequence_nul_sha256(eval_uids),
        "catalog_ids_sha256": little_endian_int64_sha256(catalog_ids),
        "candidate_rows_sha256": little_endian_int64_sha256(candidate_rows),
        "target_ids_sha256": little_endian_int64_sha256(catalog_ids[gt_indices]),
        "gt_indices_sha256": little_endian_int64_sha256(gt_indices),
        "n_eval": int(len(eval_uids)),
        "n_catalog": int(len(catalog_ids)),
    }
    if observed != lock:
        differing = sorted(key for key in lock if observed.get(key) != lock[key])
        raise ValueError(f"catalog window differs from the reference: {','.join(differing)}")
    expected_manifest = {
        "schema": "kde_r006_window_input.v1",
        "contract": "R006-LOCKED-COHORT-CATALOG-TARGET-HISTORY",
        "ref_date": ref_date,
        "n_eval": lock["n_eval"],
        "n_catalog": lock["n_catalog"],
        "catalog_ids_sha256": lock["catalog_ids_sha256"],
        "candidate_rows_sha256": lock["candidate_rows_sha256"],
        "target_ids_sha256": lock["target_ids_sha256"],
        "bundle_sha256": lock["bundle_sha256"],
        "history_sha256": lock["history_sha256"],
    }
    require_exact_fields(manifest, expected_manifest, "R006 window manifest")
    return dict(lock)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    name = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return device


def executable_provenance(code_paths: list[Path], device: torch.device) -> dict[str, Any]:
    repo = Path(__file__).resolve().parents[2]
    git_commit, git_dirty = os.environ.get("SOURCE_GIT_COMMIT"), None
    if (repo / ".git").exists():
        try:
            git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip())
        except (OSError, subprocess.CalledProcessError):
            git_commit, git_dirty = os.environ.get("SOURCE_GIT_COMMIT"), None
    return {
        "code_sha256": {path.name: sha256_file(path) for path in code_paths},
        "runtime": {
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
        },
        "argv": sys.argv,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }


def load_embedding_assets(
    embedding_path: Path,
    embedding_manifest_path: Path,
    *,
    smoke: bool,
    rebuilt_inputs: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    manifest = json.loads(embedding_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("representation") != EMBEDDING_REPRESENTATION:
        raise ValueError("expected the rich-reserialized MiniLM item representation")
    if manifest.get("embedding_sha256") != sha256_file(embedding_path):
        raise ValueError("embedding hash mismatch")
    embeddings = np.load(embedding_path, mmap_mode="r")
    if embeddings.ndim != 2 or embeddings.shape[0] < 2:
        raise ValueError("embedding matrix must contain padding plus item rows")
    if not smoke and embeddings.shape != (91512, 384):
        raise ValueError("expected an embedding matrix with 91,512 rows and 384 columns")
    if rebuilt_inputs:
        fields = {k: v for k, v in LOCKED_EMBEDDING_FIELDS.items() if k not in {"hm_phase2_data_sha256", "embedding_sha256"}}
        fields.update(article_order_sha256="049a2d14fcacca855e82036770e031e77517f9376f8bd82530498d123df496cc",
                      ordered_text_sha256="9e01075f43ed03e69b180a07b3c4d4c00c3712645d0346ce5c85cf5aee31adb2")
        require_exact_fields(manifest, fields, "rebuilt product embeddings")
        if embeddings.dtype != np.float32 or not np.allclose(np.linalg.norm(embeddings[1:], axis=1), 1.0, rtol=0, atol=2e-5):
            raise ValueError("Rebuilt product embeddings must be normalized float32 rows")
    elif not smoke:
        if sha256_file(embedding_manifest_path) != LOCKED_EMBEDDING_MANIFEST_SHA256:
            raise ValueError("rich embedding manifest file hash differs from the original run. Use --rebuilt-inputs for local data")
        if sha256_file(embedding_path) != LOCKED_EMBEDDING_SHA256:
            raise ValueError("rich embedding content hash differs from the original run. Use --rebuilt-inputs for local data")
        require_exact_fields(manifest, LOCKED_EMBEDDING_FIELDS, "rich embedding manifest")
    if not np.allclose(np.asarray(embeddings[0]), 0.0):
        raise ValueError("embedding row zero must be padding")
    return embeddings, manifest


def load_prepared_sequences(
    prepared_path: Path,
    prepared_manifest_path: Path,
    *,
    smoke: bool = False,
    rebuilt_inputs: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    manifest = json.loads(prepared_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != PREPARED_SCHEMA:
        raise ValueError("unexpected prepared-sequence schema")
    if manifest.get("contract") != PREPARED_CONTRACT:
        raise ValueError("prepared data does not exclude September outcomes")
    if manifest.get("train_validation_uid_intersection") != 0:
        raise ValueError("training and validation users overlap")
    if manifest.get("prepared_npz_sha256") != sha256_file(prepared_path):
        raise ValueError("prepared sequence hash mismatch")
    if rebuilt_inputs:
        portable = {k: v for k, v in LOCKED_PREPARED_FIELDS.items() if k not in
                    {"source_manifest_sha256", "source_bundle_sha256", "prepared_npz", "prepared_npz_sha256"}}
        require_exact_fields(manifest, portable, "rebuilt training cohort")
    elif not smoke:
        if sha256_file(prepared_manifest_path) != LOCKED_PREPARED_MANIFEST_SHA256:
            raise ValueError("prepared manifest file hash differs from the original run. Use --rebuilt-inputs for local data")
        if sha256_file(prepared_path) != LOCKED_PREPARED_NPZ_SHA256:
            raise ValueError("prepared NPZ hash differs from the original run. Use --rebuilt-inputs for local data")
        require_exact_fields(manifest, LOCKED_PREPARED_FIELDS, "prepared manifest")
    with np.load(prepared_path) as data:
        arrays = {
            "train_flat": np.asarray(data["train_flat"], dtype=np.int32),
            "train_offsets": np.asarray(data["train_offsets"], dtype=np.int64),
            "train_targets": np.asarray(data["train_targets"], dtype=np.int64),
            "validation_flat": np.asarray(data["validation_flat"], dtype=np.int32),
            "validation_offsets": np.asarray(data["validation_offsets"], dtype=np.int64),
            "validation_targets": np.asarray(data["validation_targets"], dtype=np.int64),
        }
    if rebuilt_inputs and ndarray_bundle_sha256(sorted(arrays.items())) != "20ddaf224d106971835a41e58922d9162d965deddaf114f6e8c4ddcfa2f44385":
        raise ValueError("Training or validation sequence content differs from the paper")
    for split in ("train", "validation"):
        targets = arrays[f"{split}_targets"]
        offsets = arrays[f"{split}_offsets"]
        flat = arrays[f"{split}_flat"]
        if len(offsets) != len(targets) + 1 or offsets[0] != 0 or offsets[-1] != len(flat):
            raise ValueError(f"invalid {split} flattened-sequence offsets")
        lengths = np.diff(offsets)
        if bool((lengths <= 0).any()) or bool((lengths > int(manifest["max_seq_len"])).any()):
            raise ValueError(f"invalid {split} sequence lengths")
    return arrays, manifest


def unpack(flat: np.ndarray, offsets: np.ndarray, index: int) -> np.ndarray:
    return np.asarray(flat[offsets[index] : offsets[index + 1]], dtype=np.int64)


def sequence_batch(
    indices: np.ndarray,
    flat: np.ndarray,
    offsets: np.ndarray,
    targets: np.ndarray,
    embeddings: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sequences = [unpack(flat, offsets, int(index)) for index in indices]
    length = max(len(sequence) for sequence in sequences)
    rows = np.zeros((len(indices), length), dtype=np.int64)
    valid = np.zeros((len(indices), length), dtype=bool)
    for local, sequence in enumerate(sequences):
        rows[local, : len(sequence)] = sequence
        valid[local, : len(sequence)] = True
    return (
        torch.as_tensor(np.asarray(embeddings[rows], dtype=np.float32), device=device),
        torch.as_tensor(valid, device=device),
        torch.as_tensor(np.asarray(embeddings[targets[indices]], dtype=np.float32), device=device),
    )


def unique_target_indices(indices: np.ndarray, targets: np.ndarray) -> np.ndarray:
    seen: set[int] = set()
    kept: list[int] = []
    for index in indices:
        target = int(targets[index])
        if target not in seen:
            seen.add(target)
            kept.append(int(index))
    return np.asarray(kept, dtype=np.int64)
