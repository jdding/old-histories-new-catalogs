import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import prepare_sequences
from common import canonical_json_sha256, executable_provenance, registered_run_contract
from analyze import interval_strictly_negative, interval_strictly_positive
from analyze_transitions import account
from model import GRU4RecSBERT, right_padded_lengths


class ProtocolMatchedGeometryTest(unittest.TestCase):
    def test_zip_uses_file_hashes_without_querying_a_parent_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "experiments" / "geometry" / "common.py"
            with patch("common.__file__", str(source)), patch.dict(os.environ, {}, clear=True), \
                 patch("common.subprocess.check_output", side_effect=AssertionError("unexpected git call")):
                recorded = executable_provenance([Path(__file__)], torch.device("cpu"))
        self.assertIsNone(recorded["git_commit"])
        self.assertIn(Path(__file__).name, recorded["code_sha256"])

    def test_rebuilt_contract_records_its_input_without_changing_archived_protocol(self):
        historic = registered_run_contract("gru4rec-sbert", 42)
        rebuilt = registered_run_contract("gru4rec-sbert", 42, {"embedding_sha256": "new-digest"})
        self.assertEqual(rebuilt["shared"]["input"]["embedding_sha256"], "new-digest")
        self.assertEqual(rebuilt["shared"]["input"]["origin"], "independent_rebuild")
        self.assertEqual(rebuilt["shared_sha256"], canonical_json_sha256(rebuilt["shared"]))
        self.assertEqual(rebuilt["family"], historic["family"])
        self.assertEqual(registered_run_contract("gru4rec-sbert", 42), historic)

    def test_split_is_deterministic(self):
        values = {prepare_sequences.stable_user_split(f"u{i}", 10) for i in range(100)}
        self.assertEqual(values, {"train", "validation"})
        self.assertEqual(
            prepare_sequences.stable_user_split("same-user", 10),
            prepare_sequences.stable_user_split("same-user", 10),
        )

    def test_flatten_roundtrip(self):
        source = [np.asarray([1, 2]), np.asarray([3]), np.asarray([4, 5, 6])]
        rows, offsets = prepare_sequences.flatten(source)
        restored = [rows[offsets[i]:offsets[i + 1]].tolist() for i in range(len(source))]
        self.assertEqual(restored, [value.tolist() for value in source])

    def test_right_padding_rejects_left_padding(self):
        with self.assertRaisesRegex(ValueError, "right-padded"):
            right_padded_lengths(torch.tensor([[False, True, True]]))

    def test_gru_ignores_masked_padding_values(self):
        torch.manual_seed(1)
        model = GRU4RecSBERT(input_dim=8, model_dim=8, max_seq_len=4, dropout=0.0, layers=1).eval()
        base = torch.randn(1, 2, 8)
        padded = torch.cat([base, torch.randn(1, 2, 8)], dim=1)
        short = model.encode_sequences(base, torch.ones(1, 2, dtype=torch.bool))
        masked = model.encode_sequences(padded, torch.tensor([[True, True, False, False]]))
        torch.testing.assert_close(short, masked)

    def test_interval_sign_gate(self):
        self.assertTrue(interval_strictly_positive({"ci95": [0.001, 0.2]}))
        self.assertFalse(interval_strictly_positive({"ci95": [0.0, 0.2]}))
        self.assertTrue(interval_strictly_negative({"ci95": [-0.2, -0.001]}))
        self.assertFalse(interval_strictly_negative({"ci95": [-0.2, 0.0]}))

    def test_four_way_accounting(self):
        frozen_rank = np.asarray([20, 20, 5, 5])
        learned_rank = np.asarray([20, 5, 20, 5])
        frozen_dom = np.asarray([12, 12, 2, 2])
        learned_dom = np.asarray([12, 2, 12, 2])
        rows, _ = account(frozen_rank, learned_rank, frozen_dom, learned_dom)
        self.assertEqual(set(rows), {"B->B", "B->R", "R->B", "R->R"})
        self.assertEqual(sum(int(row["net"]) for row in rows.values()), 0)


if __name__ == "__main__":
    unittest.main()
