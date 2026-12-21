#!/usr/bin/env python3
"""Sample the validation candidates shared across training seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from common import atomic_json, executable_provenance, load_prepared_sequences, sha256_file
from train import VALIDATION_SAMPLING, load_validation_candidates, write_validation_candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-npz", required=True)
    parser.add_argument("--prepared-manifest", required=True)
    parser.add_argument("--rebuilt-inputs", action="store_true", help="Verify a locally rebuilt cohort by sequence content")
    parser.add_argument("--n-items", type=int, default=91512)
    parser.add_argument("--negatives", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--output-npz", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    prepared_path = Path(args.prepared_npz)
    manifest_path = Path(args.prepared_manifest)
    arrays, _ = load_prepared_sequences(prepared_path, manifest_path, rebuilt_inputs=args.rebuilt_inputs)
    targets = arrays["validation_targets"]
    output_path = Path(args.output_npz)
    content_hash = write_validation_candidates(
        output_path, targets, args.n_items, args.negatives, args.seed
    )
    candidates, seed, verified_hash = load_validation_candidates(
        output_path, targets, args.n_items
    )
    assert content_hash == verified_hash
    provenance = executable_provenance(
        [Path(__file__), Path(__file__).with_name("train.py"), Path(__file__).with_name("common.py")],
        torch.device("cpu"),
    )
    receipt = {
        "schema": "ohnc_aigru02_validation_candidate_receipt.v1",
        "experiment_id": "AIGRU-02",
        "prepared_npz_sha256": sha256_file(prepared_path),
        "prepared_manifest_sha256": sha256_file(manifest_path),
        "n_validation_examples": len(targets),
        "n_items_including_padding": args.n_items,
        "negatives": candidates.shape[1] - 1,
        "candidate_seed": seed,
        "sampling": VALIDATION_SAMPLING,
        "candidate_content_sha256": content_hash,
        "candidate_file": str(output_path),
        "candidate_file_sha256": sha256_file(output_path),
        "september_outcomes_used": False,
        **provenance,
    }
    atomic_json(Path(args.output_json), receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
