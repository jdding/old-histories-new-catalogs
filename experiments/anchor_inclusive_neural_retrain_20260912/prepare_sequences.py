#!/usr/bin/env python3
"""Split May and July shoppers into training and validation sets and build next-item sequences."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


WINDOWS = ("2020-05", "2020-07")
SCHEMA = "ohnc_aigru02_prepared.v1"
CONTRACT = "MAY_JULY_ANCHOR_INCLUSIVE_SELF_SUPERVISION_SEPTEMBER_OUTCOMES_UNUSED"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_user_split(uid: str, validation_percent: int) -> str:
    value = int.from_bytes(hashlib.sha256(uid.encode("utf-8")).digest()[:8], "little") % 100
    return "validation" if value < validation_percent else "train"


def hash_strings(values: list[str]) -> str:
    digest = hashlib.sha256()
    for value in sorted(values):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def unpack(rows: np.ndarray, offsets: np.ndarray, index: int) -> np.ndarray:
    return np.asarray(rows[offsets[index] : offsets[index + 1]], dtype=np.int32)


def load_histories(manifest_path: Path) -> tuple[dict[str, np.ndarray], dict[str, str], int]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "hm_anchor_inclusive_rebuild_input.v1":
        raise ValueError("unexpected cohort manifest schema")
    histories: dict[str, np.ndarray] = {}
    bundle_hashes: dict[str, str] = {}
    window_users: list[set[str]] = []
    for window in WINDOWS:
        row = manifest["windows"][window]
        bundle_path = manifest_path.parent / row["bundle"]
        observed = sha256_file(bundle_path)
        if observed != row["bundle_sha256"]:
            raise ValueError(f"cohort checksum mismatch: {window}")
        bundle_hashes[window] = observed
        with np.load(bundle_path, allow_pickle=False) as data:
            uids = np.asarray(data["user_ids"]).astype(str)
            rows = np.asarray(data["full_history_rows"], dtype=np.int32)
            offsets = np.asarray(data["full_history_offsets"], dtype=np.int64)
            if len(offsets) != len(uids) + 1 or offsets[0] != 0 or offsets[-1] != len(rows):
                raise ValueError(f"invalid purchase history offsets: {window}")
            if len(np.unique(uids)) != len(uids):
                raise ValueError(f"duplicate shopper in cohort: {window}")
            users = set(uids.tolist())
            window_users.append(users)
            for index, uid in enumerate(uids):
                history = unpack(rows, offsets, index)
                if len(history) == 0 or bool((history <= 0).any()):
                    raise ValueError(f"invalid inclusive history: {window}/{uid}")
                previous = histories.get(uid)
                if previous is not None and not np.array_equal(previous, history):
                    raise ValueError(f"overlapping user has different inclusive history: {uid}")
                histories[uid] = history
    return histories, bundle_hashes, len(window_users[0] & window_users[1])


def flatten(sequences: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(sequences) + 1, dtype=np.int64)
    for index, sequence in enumerate(sequences):
        offsets[index + 1] = offsets[index] + len(sequence)
    rows = np.concatenate(sequences).astype(np.int32, copy=False) if sequences else np.empty(0, dtype=np.int32)
    return rows, offsets


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--air-manifest", required=True, help="Cohort manifest from the frozen stage (outputs/hm/prepared/manifest.json)")
    parser.add_argument("--output-npz", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--validation-percent", type=int, default=10)
    parser.add_argument("--max-seq-len", type=int, default=50)
    parser.add_argument("--examples-per-user", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.validation_percent <= 50:
        raise ValueError("validation percent must be in [1, 50]")
    if args.max_seq_len != 50 or args.examples_per_user != 4:
        raise ValueError("expected a history limit of 50 and up to four examples per shopper")

    source_manifest = Path(args.air_manifest).resolve()
    histories, bundle_hashes, overlap = load_histories(source_manifest)
    sequences = {"train": [], "validation": []}
    targets = {"train": [], "validation": []}
    users = {"train": [], "validation": []}
    too_short = 0
    for uid in sorted(histories):
        history = histories[uid]
        if len(history) < 2:
            too_short += 1
            continue
        split = stable_user_split(uid, args.validation_percent)
        users[split].append(uid)
        for position in range(max(1, len(history) - args.examples_per_user), len(history)):
            sequences[split].append(history[max(0, position - args.max_seq_len) : position])
            targets[split].append(int(history[position]))
    if set(users["train"]) & set(users["validation"]):
        raise ValueError("training and validation users overlap")

    train_flat, train_offsets = flatten(sequences["train"])
    validation_flat, validation_offsets = flatten(sequences["validation"])
    output_npz = Path(args.output_npz).resolve()
    output_json = Path(args.output_json).resolve()
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    if output_npz.exists() or output_json.exists():
        raise FileExistsError("training sequence output already exists")
    temporary = output_npz.with_name(f".{output_npz.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(
        temporary,
        train_flat=train_flat,
        train_offsets=train_offsets,
        train_targets=np.asarray(targets["train"], dtype=np.int32),
        validation_flat=validation_flat,
        validation_offsets=validation_offsets,
        validation_targets=np.asarray(targets["validation"], dtype=np.int32),
    )
    temporary.replace(output_npz)
    payload = {
        "schema": SCHEMA,
        "contract": CONTRACT,
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": sha256_file(source_manifest),
        "source_bundle_sha256": bundle_hashes,
        "source_windows": list(WINDOWS),
        "calibration_window_user_overlap": overlap,
        "history_boundary": "ordered mapped transaction events with t_dat <= g_u; duplicates retained",
        "return_targets_used": False,
        "september_outcomes_used": False,
        "validation_split": "sha256(customer_id) mod 100",
        "validation_percent": args.validation_percent,
        "max_seq_len": args.max_seq_len,
        "examples_per_user": args.examples_per_user,
        "users": {"train": len(users["train"]), "validation": len(users["validation"]), "too_short": too_short},
        "examples": {"train": len(targets["train"]), "validation": len(targets["validation"])},
        "train_uid_sha256": hash_strings(users["train"]),
        "validation_uid_sha256": hash_strings(users["validation"]),
        "train_validation_uid_intersection": 0,
        "prepared_npz": output_npz.name,
        "prepared_npz_sha256": sha256_file(output_npz),
    }
    atomic_json(output_json, payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
