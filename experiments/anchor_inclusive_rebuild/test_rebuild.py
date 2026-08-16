#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent


def load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


PREP = load("air_prep", "prepare_rebuild.py")
FROZEN = load("air_frozen", "run_frozen_rebuild.py")
LEARNED = load("air_learned", "run_learned_rebuild.py")


class TinySequenceModel(torch.nn.Module):
    def project_items(self, values: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(values, dim=-1)

    def encode_sequences(self, values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        projected = self.project_items(values).masked_fill(~valid[:, :, None], 0.0)
        return torch.nn.functional.normalize(
            projected.sum(dim=1) / valid.sum(dim=1, keepdim=True), dim=-1
        )


def synthetic_bundle(path: Path) -> np.ndarray:
    generator = np.random.default_rng(20260813)
    embeddings = generator.normal(size=(18, 8)).astype(np.float32)
    embeddings[0] = 0.0
    embeddings[1:] /= np.linalg.norm(embeddings[1:], axis=1, keepdims=True)
    sequences = [[1, 2, 1, 5], [7, 8, 9], [4, 4, 12, 13, 2], [16, 3]]
    rows, offsets = PREP.flatten(sequences)
    last_rows, last_offsets = PREP.flatten([sequence[-3:] for sequence in sequences])
    counts = np.arange(1, 18, dtype=np.int32)
    np.savez_compressed(
        path,
        user_ids=np.asarray(["u0", "u1", "u2", "u3"]),
        catalog_articles=np.arange(1001, 1018, dtype=np.int64),
        catalog_rows=np.arange(1, 18, dtype=np.int32),
        popularity=(counts / counts.max()).astype(np.float32),
        counts=counts,
        target_indices=np.asarray([2, 6, 12, 15], dtype=np.int32),
        strict_with_mapped_boundary=np.asarray([True, False, True, False]),
        full_history_rows=rows,
        full_history_offsets=offsets,
        last50_history_rows=last_rows,
        last50_history_offsets=last_offsets,
    )
    return embeddings


class RebuildTests(unittest.TestCase):
    def test_event_mapping_retains_order_and_duplicates(self):
        mapping = {11: 1, 22: 2}
        self.assertEqual(PREP.map_events("11,22,11,99", mapping, 3), [1, 2, 1])

    def test_flatten_roundtrip(self):
        rows, offsets = PREP.flatten([[1, 2], [3], [4, 5, 6]])
        self.assertEqual(rows.tolist(), [1, 2, 3, 4, 5, 6])
        self.assertEqual(offsets.tolist(), [0, 2, 3, 6])

    def test_target_rank_tie_break(self):
        score = torch.tensor([[0.8, 0.5, 0.5, 0.2]])
        indices = torch.arange(4)
        target = torch.tensor([2])
        count = FROZEN.target_rank_update(score, torch.tensor([0.5]), indices, target)
        self.assertEqual(int(count.item()) + 1, 3)
        count2 = LEARNED.target_rank_update(score, torch.tensor([0.5]), indices, target)
        self.assertEqual(int(count2.item()) + 1, 3)

    def test_catalog_restriction_keeps_targets(self):
        arrays = {
            "catalog_rows": np.arange(20),
            "catalog_articles": np.arange(100, 120),
            "popularity": np.linspace(0, 1, 20),
            "counts": np.arange(1, 21),
            "target_indices": np.asarray([3, 18]),
        }
        out = FROZEN.restrict_catalog(arrays, 5)
        self.assertEqual(len(out["catalog_rows"]), 6)
        self.assertEqual(out["catalog_articles"][out["target_indices"]].tolist(), [103, 118])

    def test_atomic_npz_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x.npz"
            FROZEN.atomic_npz(path, x=np.arange(3))
            with self.assertRaises(FileExistsError):
                FROZEN.atomic_npz(path, x=np.arange(3))

    def test_frozen_rank_and_dominance_are_chunk_invariant(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle.npz"
            embeddings = synthetic_bundle(bundle)
            outputs = []
            for chunk_size in (3, 7):
                output_dir = root / f"frozen_{chunk_size}"
                FROZEN.score_window(
                    "test", bundle, embeddings, torch.device("cpu"), 2, chunk_size,
                    None, None, 1000, output_dir,
                )
                with np.load(output_dir / "frozen_test.npz", allow_pickle=False) as row:
                    outputs.append({name: np.asarray(row[name]) for name in row.files})
            for name in ("ranks", "matched_knn_ranks", "dominators"):
                np.testing.assert_array_equal(outputs[0][name], outputs[1][name])
            np.testing.assert_allclose(outputs[0]["target_coordinates"], outputs[1]["target_coordinates"], atol=1e-7)

    def test_learned_rank_and_dominance_are_chunk_invariant(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle.npz"
            embeddings = synthetic_bundle(bundle)
            outputs = []
            for chunk_size in (3, 7):
                output_dir = root / f"learned_{chunk_size}"
                LEARNED.score_window(
                    "test", bundle, embeddings, TinySequenceModel(), torch.device("cpu"),
                    2, chunk_size, None, None, 1000, 42, output_dir,
                )
                with np.load(output_dir / "learned_seed42_test.npz", allow_pickle=False) as row:
                    outputs.append({name: np.asarray(row[name]) for name in row.files})
            for name in ("direct_ranks", "geometry_ranks", "dominators"):
                np.testing.assert_array_equal(outputs[0][name], outputs[1][name])
            np.testing.assert_allclose(outputs[0]["target_coordinates"], outputs[1]["target_coordinates"], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
