import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import replay_gains


class ReplayWorkspaceTests(unittest.TestCase):
    def test_input_layout_and_failed_run(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            for name in ("prepared", "frozen", "train", "learned"):
                (run / name).mkdir()
            for name in ("frozen_summary.json", "embeddings.npy", "embeddings.json"):
                (run / name).touch()
            workspace = run / "layout"
            replay_gains.link_inputs(workspace, run)
            neural = workspace / "experiments" / replay_gains.NEURAL
            self.assertTrue((neural / "results/train").samefile(run / "train"))
            self.assertTrue((neural / "model.py").is_file())
            assets = json.loads((workspace / "STAGING_MANIFEST.json").read_text())
            self.assertEqual(assets["reused_existing_assets"][0]["remote_path"], str((run / "embeddings.npy").resolve()))
            with patch.object(sys, "argv", ["replay_gains", "--run-dir", str(run)]), \
                 patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "evaluation")):
                with self.assertRaises(subprocess.CalledProcessError):
                    replay_gains.main()
            self.assertFalse((run / "time_results").exists())
