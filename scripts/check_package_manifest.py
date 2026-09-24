#!/usr/bin/env python3
"""Write or verify fingerprints for the controlled reviewer files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "PACKAGE_MANIFEST.json"
SIDECARS = {"PACKAGE_MANIFEST.json", "REPRO_CHECK.json", "ANONYMIZATION_REPORT.md"}


def controlled_files() -> list[Path]:
    listed = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
    ).decode().split("\0")
    return sorted(
        (ROOT / name for name in set(listed) if name and name not in SIDECARS),
        key=lambda path: path.relative_to(ROOT).as_posix(),
    )


def records() -> list[dict[str, object]]:
    return [
        {
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in controlled_files()
        if path.is_file()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="refresh the manifest")
    args = parser.parse_args()
    files = records()
    if args.write:
        payload = {
            "schema": "ohnc.reviewer_artifact.package_manifest.v1",
            "package_name": "old-histories-new-catalogs",
            "file_count": len(files),
            "files": files,
        }
        MANIFEST.write_text(json.dumps(payload, indent=2) + "\n")
    else:
        saved = json.loads(MANIFEST.read_text())
        if saved["file_count"] != len(files) or saved["files"] != files:
            raise SystemExit("Package manifest differs from controlled files")
    print(f"PASS: {len(files)} controlled reviewer files")


if __name__ == "__main__":
    main()
