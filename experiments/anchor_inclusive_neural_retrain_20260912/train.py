#!/usr/bin/env python3
"""Train GRU4Rec on pre-gap histories. Use --rebuilt-inputs with locally generated data."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from common import (
    REGISTERED_GATE_SEEDS,
    REGISTERED_SHARED_PROTOCOL,
    atomic_json,
    atomic_npz,
    canonical_json_sha256,
    executable_provenance,
    load_embedding_assets,
    load_prepared_sequences,
    ndarray_bundle_sha256,
    resolve_device,
    registered_run_contract,
    seed_everything,
    sequence_batch,
    sha256_file,
    unique_target_indices,
)
from model import SharedContentSequential, build_model


EXPERIMENT_ID = "AIGRU-02"
CHECKPOINT_SCHEMA = "ohnc_aigru02_checkpoint.v1"
TRAINING_RECEIPT_SCHEMA = "ohnc_aigru02_training_receipt.v1"
VALIDATION_CANDIDATE_SCHEMA = "ohnc_aigru02_validation_candidates.v1"
SELECTION_METRIC = "sampled_ndcg10_then_hit10_then_mean_rank"
VALIDATION_SAMPLING = "uniform_without_replacement_rows_1_to_n_minus_1_excluding_target"
CODE_PATHS = (
    Path(__file__).resolve(),
    Path(__file__).with_name("model.py").resolve(),
    Path(__file__).with_name("common.py").resolve(),
)


def build_resume_lineage(
    *,
    args: argparse.Namespace,
    prepared_path: Path,
    prepared_manifest_path: Path,
    embedding_path: Path,
    embedding_manifest_path: Path,
    candidate_path: Path,
    candidate_content_hash: str,
    run_contract: dict[str, Any] | None,
) -> dict[str, Any]:
    bundle_hash = os.environ.get("AIGRU02_BUNDLE_CONTENT_SHA256")
    control_hash = os.environ.get("AIGRU02_LAUNCH_CONTROL_SHA256")
    manifest_hash = os.environ.get("AIGRU02_RUN_MANIFEST_SHA256")
    rebuilt = getattr(args, "rebuilt_inputs", False)
    if not args.smoke and not rebuilt and not all((bundle_hash, control_hash, manifest_hash)):
        raise ValueError("original-run metadata missing. For locally rebuilt data, use --rebuilt-inputs")
    protocol = run_contract or {
        "scope": "smoke",
        "model_family": args.model_family,
        "seed": args.seed,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "model_dim": args.model_dim,
        "dropout": args.dropout,
        "temperature": args.temperature,
        "gru_layers": args.gru_layers,
        "validation_negatives": args.validation_negatives,
        "validation_candidate_seed": args.validation_candidate_seed,
    }
    return {
        "prepared_manifest_sha256": sha256_file(prepared_manifest_path),
        "prepared_npz_sha256": sha256_file(prepared_path),
        "embedding_manifest_sha256": sha256_file(embedding_manifest_path),
        "embedding_sha256": sha256_file(embedding_path),
        "validation_candidates_file_sha256": sha256_file(candidate_path),
        "validation_candidate_content_sha256": candidate_content_hash,
        "code_sha256": {path.name: sha256_file(path) for path in CODE_PATHS},
        "run_contract_sha256": canonical_json_sha256(protocol),
        "bundle_content_sha256": None if rebuilt else bundle_hash or "LOCAL_SMOKE",
        "launch_control_content_sha256": None if rebuilt else control_hash or "LOCAL_SMOKE",
        "run_manifest_sha256": None if rebuilt else manifest_hash or "LOCAL_SMOKE",
    }


def validate_resume_state_lineage(state: dict[str, Any], expected: dict[str, Any]) -> None:
    for field, value in expected.items():
        if state.get(field) != value:
            raise ValueError(f"resume-state lineage mismatch: {field}")


def build_validation_candidates(
    targets: np.ndarray,
    n_items: int,
    negatives: int,
    seed: int,
) -> np.ndarray:
    if negatives <= 0 or negatives >= n_items - 1:
        raise ValueError("validation negatives must be in [1, n_items - 2]")
    targets = np.asarray(targets, dtype=np.int64)
    if bool((targets < 1).any()) or bool((targets >= n_items).any()):
        raise ValueError("validation target outside non-padding item rows")
    rng = np.random.default_rng(seed)
    candidates = np.empty((len(targets), negatives + 1), dtype=np.int32)
    candidates[:, 0] = targets
    for index, target in enumerate(targets):
        # Sample indices in a compact universe, then skip over the excluded target row.
        draws = rng.choice(n_items - 2, size=negatives, replace=False).astype(np.int64)
        rows = draws + 1
        rows[rows >= target] += 1
        candidates[index, 1:] = rows.astype(np.int32)
    return candidates


def validation_candidate_content_sha256(
    targets: np.ndarray, candidates: np.ndarray, candidate_seed: int
) -> str:
    return ndarray_bundle_sha256(
        (
            ("targets", np.asarray(targets, dtype=np.int64)),
            ("candidates", np.asarray(candidates, dtype=np.int32)),
            ("candidate_seed", np.asarray([candidate_seed], dtype=np.int64)),
            ("sampling", np.frombuffer(VALIDATION_SAMPLING.encode("ascii"), dtype=np.uint8)),
        )
    )


def write_validation_candidates(
    path: Path,
    targets: np.ndarray,
    n_items: int,
    negatives: int,
    seed: int,
) -> str:
    candidates = build_validation_candidates(targets, n_items, negatives, seed)
    content_hash = validation_candidate_content_sha256(targets, candidates, seed)
    atomic_npz(
        path,
        schema=np.asarray(VALIDATION_CANDIDATE_SCHEMA),
        targets=np.asarray(targets, dtype=np.int64),
        candidates=candidates,
        candidate_seed=np.asarray(seed, dtype=np.int64),
        sampling=np.asarray(VALIDATION_SAMPLING),
        content_sha256=np.asarray(content_hash),
    )
    return content_hash


def load_validation_candidates(
    path: Path,
    expected_targets: np.ndarray,
    n_items: int,
) -> tuple[np.ndarray, int, str]:
    with np.load(path, allow_pickle=False) as data:
        schema = str(data["schema"].item())
        targets = np.asarray(data["targets"], dtype=np.int64)
        candidates = np.asarray(data["candidates"], dtype=np.int32)
        seed = int(data["candidate_seed"].item())
        sampling = str(data["sampling"].item())
        recorded_hash = str(data["content_sha256"].item())
    if schema != VALIDATION_CANDIDATE_SCHEMA:
        raise ValueError("unexpected validation-candidate schema")
    if sampling != VALIDATION_SAMPLING:
        raise ValueError("validation candidate sampling contract differs")
    if not np.array_equal(targets, expected_targets):
        raise ValueError("validation candidate targets differ from prepared validation targets")
    if candidates.ndim != 2 or candidates.shape[0] != len(targets):
        raise ValueError("invalid validation candidate shape")
    if not np.array_equal(candidates[:, 0], targets):
        raise ValueError("validation targets must occupy candidate column zero")
    if bool((candidates < 1).any()) or bool((candidates >= n_items).any()):
        raise ValueError("validation candidate outside item universe")
    if any(len(np.unique(row)) != len(row) for row in candidates):
        raise ValueError("validation candidate row contains duplicates")
    content_hash = validation_candidate_content_sha256(targets, candidates, seed)
    if content_hash != recorded_hash:
        raise ValueError("validation candidate content hash mismatch")
    expected = build_validation_candidates(
        targets, n_items, int(candidates.shape[1] - 1), seed
    )
    if not np.array_equal(candidates, expected):
        raise ValueError("validation candidates differ from deterministic regeneration")
    return candidates, seed, content_hash


def deterministic_rank(scores: torch.Tensor, item_rows: torch.Tensor) -> int:
    target_score = scores[0]
    return 1 + int((scores[1:] > target_score).sum().item()) + int(
        ((scores[1:] == target_score) & (item_rows[1:] < item_rows[0])).sum().item()
    )


def validation_metrics(
    model: SharedContentSequential,
    flat: np.ndarray,
    offsets: np.ndarray,
    targets: np.ndarray,
    embeddings: np.ndarray,
    batch_size: int,
    candidates: np.ndarray,
    device: torch.device,
) -> dict[str, float | int]:
    model.eval()
    hits = 0.0
    ndcg = 0.0
    ranks: list[int] = []
    with torch.no_grad():
        for start in range(0, len(targets), batch_size):
            indices = np.arange(start, min(start + batch_size, len(targets)))
            sequence, mask, _ = sequence_batch(
                indices, flat, offsets, targets, embeddings, device
            )
            users = model.encode_sequences(sequence, mask)
            for local, index in enumerate(indices):
                rows_np = candidates[index]
                rows = torch.as_tensor(rows_np, device=device)
                items = model.project_items(
                    torch.as_tensor(
                        np.asarray(embeddings[rows_np], dtype=np.float32), device=device
                    )
                )
                rank = deterministic_rank(users[local] @ items.T, rows)
                ranks.append(rank)
                if rank <= 10:
                    hits += 1.0
                    ndcg += 1.0 / np.log2(rank + 1.0)
    return {
        "sampled_hit10": float(hits / len(targets)),
        "sampled_ndcg10": float(ndcg / len(targets)),
        "mean_rank": float(np.mean(ranks)),
        "n_examples": int(len(targets)),
        "negatives": int(candidates.shape[1] - 1),
    }


def atomic_checkpoint(path: Path, checkpoint: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def atomic_replace_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_registered_full_parameters(args: argparse.Namespace) -> None:
    expected = {
        "epochs": 100,
        "patience": 10,
        "batch_size": 256,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "gradient_clip_norm": 5.0,
        "model_dim": 128,
        "dropout": 0.2,
        "temperature": 0.1,
        "sasrec_layers": 2,
        "sasrec_heads": 4,
        "gru_layers": 1,
        "validation_negatives": 1000,
        "validation_candidate_seed": 20260912,
    }
    for field, value in expected.items():
        if getattr(args, field) != value:
            raise ValueError(f"unexpected full training parameter: {field}")
    if args.seed not in REGISTERED_GATE_SEEDS:
        raise ValueError("full training requires seed 42, 43 or 44")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-family", required=True, choices=("gru4rec-sbert",))
    parser.add_argument("--prepared-npz", required=True)
    parser.add_argument("--prepared-manifest", required=True)
    parser.add_argument("--rebuilt-inputs", action="store_true", help="Train on independently rebuilt sequences and product encodings")
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--embedding-manifest", required=True)
    parser.add_argument("--validation-candidates")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip-norm", type=float, default=5.0)
    parser.add_argument("--model-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--sasrec-layers", type=int, default=2)
    parser.add_argument("--sasrec-heads", type=int, default=4)
    parser.add_argument("--gru-layers", type=int, default=1)
    parser.add_argument("--validation-negatives", type=int, default=1000)
    parser.add_argument("--validation-candidate-seed", type=int, default=20260912)
    parser.add_argument("--max-train-examples", type=int)
    parser.add_argument("--max-validation-examples", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume-state")
    parser.add_argument("--stop-after-epoch", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.patience <= 0 or args.batch_size <= 0:
        raise ValueError("epochs, patience, and batch size must be positive")
    if (args.max_train_examples is not None or args.max_validation_examples is not None) and not args.smoke:
        raise ValueError("example limits are allowed only for smoke runs")
    if args.stop_after_epoch is not None and not args.smoke:
        raise ValueError("controlled interruption is allowed only for smoke runs")
    if not args.smoke and not args.validation_candidates:
        raise ValueError("full training requires --validation-candidates from make_validation_candidates.py")
    if not args.smoke:
        validate_registered_full_parameters(args)
    seed_everything(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = resolve_device(args.device)

    prepared_path = Path(args.prepared_npz)
    prepared_manifest_path = Path(args.prepared_manifest)
    arrays, prepared_manifest = load_prepared_sequences(
        prepared_path, prepared_manifest_path, smoke=args.smoke, rebuilt_inputs=args.rebuilt_inputs
    )
    embedding_path = Path(args.embeddings)
    embedding_manifest_path = Path(args.embedding_manifest)
    embeddings, _ = load_embedding_assets(
        embedding_path, embedding_manifest_path, smoke=args.smoke, rebuilt_inputs=args.rebuilt_inputs
    )
    for split in ("train", "validation"):
        flat = arrays[f"{split}_flat"]
        if bool((flat < 1).any()) or bool((flat >= len(embeddings)).any()):
            raise ValueError(f"{split} history contains an invalid embedding row")
    if int(prepared_manifest["max_seq_len"]) != 50 and not args.smoke:
        raise ValueError("training requires max_seq_len=50")

    train_targets = arrays["train_targets"]
    train_offsets = arrays["train_offsets"]
    val_targets = arrays["validation_targets"]
    val_offsets = arrays["validation_offsets"]
    if args.max_train_examples is not None:
        train_targets = train_targets[: args.max_train_examples]
        train_offsets = train_offsets[: len(train_targets) + 1]
    if args.max_validation_examples is not None:
        val_targets = val_targets[: args.max_validation_examples]
        val_offsets = val_offsets[: len(val_targets) + 1]
    if len(train_targets) < 2 or len(val_targets) < 1:
        raise ValueError("insufficient training or validation examples")
    if bool((train_targets < 1).any()) or bool((train_targets >= len(embeddings)).any()):
        raise ValueError("training target outside embedding rows")
    if bool((val_targets < 1).any()) or bool((val_targets >= len(embeddings)).any()):
        raise ValueError("validation target outside embedding rows")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.model_family.replace("-", "_")
    checkpoint_path = output_dir / f"{stem}_seed{args.seed}.pt"
    receipt_path = output_dir / f"{stem}_seed{args.seed}.json"
    state_path = output_dir / "trainer_state.pt"
    marker_path = output_dir / "checkpoint_ready.json"
    resuming = args.resume_state is not None
    if receipt_path.exists():
        raise FileExistsError("training results already exist in the output directory")
    if not resuming and (checkpoint_path.exists() or state_path.exists() or marker_path.exists()):
        raise FileExistsError("checkpoint or training state already exists in the output directory")

    if args.validation_candidates:
        candidate_path = Path(args.validation_candidates)
    else:
        candidate_path = output_dir / "validation_candidates_smoke.npz"
        if not (resuming and candidate_path.exists()):
            write_validation_candidates(
                candidate_path,
                val_targets,
                len(embeddings),
                args.validation_negatives,
                args.validation_candidate_seed,
            )
    candidates, candidate_seed, candidate_content_hash = load_validation_candidates(
        candidate_path, val_targets, len(embeddings)
    )
    if candidate_seed != args.validation_candidate_seed:
        raise ValueError("validation candidate seed differs from the sampling configuration")
    if candidates.shape[1] - 1 != args.validation_negatives:
        raise ValueError("validation candidate width differs from requested negatives")
    rebuilt_hashes = None
    if args.rebuilt_inputs:
        rebuilt_hashes = {
            "prepared_manifest_sha256": sha256_file(prepared_manifest_path),
            "prepared_npz_sha256": sha256_file(prepared_path),
            "embedding_manifest_sha256": sha256_file(embedding_manifest_path),
            "embedding_sha256": sha256_file(embedding_path),
        }
    run_contract = registered_run_contract(args.model_family, args.seed, rebuilt_hashes) if not args.smoke else None
    resume_lineage = build_resume_lineage(
        args=args,
        prepared_path=prepared_path,
        prepared_manifest_path=prepared_manifest_path,
        embedding_path=embedding_path,
        embedding_manifest_path=embedding_manifest_path,
        candidate_path=candidate_path,
        candidate_content_hash=candidate_content_hash,
        run_contract=run_contract,
    )

    common_config: dict[str, Any] = {
        "input_dim": int(embeddings.shape[1]),
        "model_dim": args.model_dim,
        "max_seq_len": int(prepared_manifest["max_seq_len"]),
        "dropout": args.dropout,
        "temperature": args.temperature,
    }
    if args.model_family == "sasrec-sbert":
        common_config.update({"layers": args.sasrec_layers, "heads": args.sasrec_heads})
    else:
        common_config.update({"layers": args.gru_layers})
    model = build_model(args.model_family, **common_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    started = time.monotonic()
    started_utc = datetime.now(timezone.utc).isoformat()
    records: list[dict[str, Any]] = []
    best_key: tuple[float, float, float] | None = None
    best_record: dict[str, Any] | None = None
    epochs_without_improvement = 0
    start_epoch = 1
    if resuming:
        requested_state = Path(args.resume_state).resolve()
        if requested_state != state_path.resolve():
            raise ValueError("resume state must be the output directory trainer_state.pt")
        state = torch.load(requested_state, map_location=device, weights_only=False)
        expected_lineage = {
            "experiment_id": EXPERIMENT_ID,
            "seed": args.seed,
            "model_family": args.model_family,
            **resume_lineage,
        }
        validate_resume_state_lineage(state, expected_lineage)
        model.load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        records = state["records"]
        best_key = tuple(state["best_key"]) if state["best_key"] is not None else None
        best_record = state["best_record"]
        epochs_without_improvement = int(state["epochs_without_improvement"])
        start_epoch = int(state["next_epoch"])
        torch.set_rng_state(state["torch_rng_state"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng_state_all"]])
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        order = np.random.default_rng(args.seed + epoch).permutation(len(train_targets))
        losses: list[float] = []
        for start in range(0, len(order), args.batch_size):
            indices = unique_target_indices(
                order[start : start + args.batch_size], train_targets
            )
            if len(indices) < 2:
                continue
            sequence, mask, positives = sequence_batch(
                indices,
                arrays["train_flat"],
                train_offsets,
                train_targets,
                embeddings,
                device,
            )
            logits = model.contrastive_logits(sequence, mask, positives)
            labels = torch.arange(len(indices), device=device)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip_norm)
            optimizer.step()
            losses.append(float(loss.item()))
        if not losses:
            raise ValueError("no trainable batches remained after duplicate-target filtering")
        metrics = validation_metrics(
            model,
            arrays["validation_flat"],
            val_offsets,
            val_targets,
            embeddings,
            min(args.batch_size, 128),
            candidates,
            device,
        )
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            **metrics,
        }
        records.append(record)
        key = (
            float(metrics["sampled_ndcg10"]),
            float(metrics["sampled_hit10"]),
            -float(metrics["mean_rank"]),
        )
        if best_key is None or key > best_key:
            checkpoint = {
                "schema": CHECKPOINT_SCHEMA,
                "experiment_id": EXPERIMENT_ID,
                "model_family": args.model_family,
                "model_config": model.config,
                "state_dict": model.state_dict(),
                "seed": args.seed,
                "selected_epoch": epoch,
                "selection_metric": SELECTION_METRIC,
                "validation": metrics,
                "run_scope": "smoke" if args.smoke else "full",
                "prepared_manifest_sha256": sha256_file(prepared_manifest_path),
                "embedding_manifest_sha256": sha256_file(embedding_manifest_path),
                "validation_candidate_content_sha256": candidate_content_hash,
                "validation_candidate_sampling": VALIDATION_SAMPLING,
                "run_contract": run_contract,
                "seed44_authorization_sha256": None,
                **resume_lineage,
            }
            atomic_checkpoint(checkpoint_path, checkpoint)
            best_key, best_record = key, record
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        trainer_state = {
            "schema": "ohnc_aigru02_trainer_state.v1",
            "experiment_id": EXPERIMENT_ID,
            "seed": args.seed,
            "model_family": args.model_family,
            **resume_lineage,
            "next_epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "records": records,
            "best_key": best_key,
            "best_record": best_record,
            "epochs_without_improvement": epochs_without_improvement,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        atomic_checkpoint(state_path, trainer_state)
        atomic_replace_json(
            marker_path,
            {
                "schema": "ohnc_aigru02_checkpoint_marker.v1",
                "state": state_path.name,
                "state_sha256": sha256_file(state_path),
                "completed_epoch": epoch,
                "next_epoch": epoch + 1,
                "lineage_sha256": canonical_json_sha256(resume_lineage),
            },
        )
        print(json.dumps(record), flush=True)
        if args.stop_after_epoch == epoch:
            print(json.dumps({"status": "CONTROLLED_INTERRUPTION", "completed_epoch": epoch}), flush=True)
            return
        if epochs_without_improvement >= args.patience:
            break
    assert best_record is not None

    finished_utc = datetime.now(timezone.utc).isoformat()
    provenance = executable_provenance(list(CODE_PATHS), device)
    if not args.smoke and not args.rebuilt_inputs and not provenance["git_commit"]:
        raise ValueError("full run requires Git provenance via worktree or SOURCE_GIT_COMMIT")
    receipt = {
        "schema": TRAINING_RECEIPT_SCHEMA,
        "experiment_id": EXPERIMENT_ID,
        "run_scope": "smoke" if args.smoke else "full",
        "model_family": args.model_family,
        "model_config": model.config,
        "seed": args.seed,
        "device": str(device),
        "training_examples": len(train_targets),
        "validation_examples": len(val_targets),
        "optimizer": {
            "name": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "gradient_clip_norm": args.gradient_clip_norm,
            "batch_size": args.batch_size,
        },
        "loss": {
            **REGISTERED_SHARED_PROTOCOL["loss"],
            "temperature": args.temperature,
        },
        "early_stopping": {
            "maximum_epochs": args.epochs,
            "patience": args.patience,
            "epochs_completed": len(records),
            "selection_metric": SELECTION_METRIC,
            "sampling": VALIDATION_SAMPLING,
        },
        "prepared_npz": str(prepared_path),
        "prepared_npz_sha256": sha256_file(prepared_path),
        "prepared_manifest": str(prepared_manifest_path),
        "prepared_manifest_sha256": sha256_file(prepared_manifest_path),
        "embedding_path": str(embedding_path),
        "embedding_sha256": sha256_file(embedding_path),
        "embedding_manifest": str(embedding_manifest_path),
        "embedding_manifest_sha256": sha256_file(embedding_manifest_path),
        "validation_candidates": str(candidate_path),
        "validation_candidates_file_sha256": sha256_file(candidate_path),
        "validation_candidate_content_sha256": candidate_content_hash,
        "validation_candidate_seed": candidate_seed,
        "validation_candidate_sampling": VALIDATION_SAMPLING,
        "run_contract": run_contract,
        "seed44_authorization": None,
        "seed44_authorization_sha256": None,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "selected": best_record,
        "epochs_log": records,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "elapsed_seconds": time.monotonic() - started,
        "september_outcomes_used_for_training_or_selection": False,
        "history_boundary": prepared_manifest["history_boundary"],
        "return_targets_used_for_training_or_selection": False,
        "resume_used": resuming,
        "resume_lineage": resume_lineage,
        "run_contract_sha256": resume_lineage["run_contract_sha256"],
        "bundle_content_sha256": resume_lineage["bundle_content_sha256"],
        "launch_control_content_sha256": resume_lineage["launch_control_content_sha256"],
        "run_manifest_sha256": resume_lineage["run_manifest_sha256"],
        **provenance,
    }
    atomic_json(receipt_path, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
