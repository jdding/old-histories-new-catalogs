"""Run both scoring rules on locally rebuilt frozen and learned representations."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEURAL = "anchor_inclusive_neural_retrain_20260912"


def link_inputs(workspace, run):
    # The archived evaluator uses these paths in its checkpoint and reference-rank checks.
    frozen = Path("experiments/anchor_inclusive_rebuild")
    scores = frozen / "results/remote_20260813/results"
    neural = Path("experiments") / NEURAL
    links = {
        frozen / "prepared_v2": run / "prepared",
        scores / "frozen": run / "frozen",
        scores / "frozen_summary.json": run / "frozen_summary.json",
        neural / "model.py": HERE.parent / NEURAL / "model.py",
        neural / "results/train": run / "train",
        neural / "results/eval": run / "learned",
        Path("experiments/rich_text_representation_sensitivity/assets/r006_rich_reserialized_embeddings.json"): run / "embeddings.json",
    }
    for relative, source in links.items():
        destination = workspace / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(source.resolve(strict=True))
    vectors = (run / "embeddings.npy").resolve(strict=True)
    (workspace / "STAGING_MANIFEST.json").write_text(json.dumps({
        "reused_existing_assets": [{"role": "frozen_embeddings", "remote_path": str(vectors)}]
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="H&M output directory from the guide")
    run = parser.parse_args().run_dir.resolve()
    results = run / "time_results"
    if results.exists():
        raise FileExistsError(results)
    with tempfile.TemporaryDirectory(dir=run) as directory:
        staging = Path(directory)
        workspace = staging / "workspace"
        link_inputs(workspace, run)
        for mode in ("frozen", "learned"):
            subprocess.run([sys.executable, HERE / "evaluate.py", "--workspace", workspace,
                            "--prefix-dir", run / "prefixes", "--mode", mode,
                            "--output", Path(results.name) / mode], check=True, cwd=staging)
        subprocess.run([sys.executable, HERE / "analyze.py", "--results", results.name,
                        "--output", Path(results.name) / "analysis.json"], check=True, cwd=staging)
        (staging / results.name).rename(results)


if __name__ == "__main__":
    main()
