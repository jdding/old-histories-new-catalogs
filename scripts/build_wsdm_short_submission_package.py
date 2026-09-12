#!/usr/bin/env python3
"""Build the minimal anonymous WSDM short-paper source package."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "paper"
OUTPUT = REPO / "artifacts" / "wsdm2027_short_submission.zip"
FILES = [
    "wsdm2027_target_reachability_short.tex",
    "wsdm2027_target_reachability_short.pdf",
    "references.bib",
    "figures/fig1_target_reachability.png",
    "figures/fig1_population_panel.pdf",
    "figures/fig2_reachability_response.pdf",
    "SUBMISSION_README.md",
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    missing = [name for name in FILES if not (PAPER / name).is_file()]
    if missing:
        raise SystemExit(f"Missing package inputs: {missing}")

    records = []
    payloads = {}
    for name in FILES:
        data = (PAPER / name).read_bytes()
        payloads[name] = data
        records.append({"path": name, "bytes": len(data), "sha256": sha256(data)})

    manifest = {
        "schema": "wsdm2027.short.submission_manifest.v1",
        "anonymous": True,
        "compile_root": "wsdm2027_target_reachability_short.tex",
        "files": records,
    }
    manifest_data = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    (PAPER / "SUBMISSION_MANIFEST.json").write_bytes(manifest_data)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(OUTPUT, "w", ZIP_DEFLATED) as archive:
        for name, data in sorted(payloads.items()):
            info = ZipInfo(f"wsdm2027_short/{name}", (2026, 8, 14, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
        info = ZipInfo("wsdm2027_short/SUBMISSION_MANIFEST.json", (2026, 8, 14, 0, 0, 0))
        info.external_attr = 0o100644 << 16
        archive.writestr(info, manifest_data)

    print(json.dumps({"output": str(OUTPUT), "bytes": OUTPUT.stat().st_size, "sha256": sha256(OUTPUT.read_bytes())}, indent=2))


if __name__ == "__main__":
    main()
