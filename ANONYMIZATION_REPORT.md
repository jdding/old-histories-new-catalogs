# Anonymization Report

Date: 2026-09-12

Verdict: `PASS_WITH_NAMING_WARNINGS`

- Files scanned and packaged: 49
- Blocking identity, private-path, secret, credential, or tool-trace findings: 0
- Reproducibility smoke: pass
- Remaining warnings: eight uppercase JSON contract filenames under `paper/`

The uppercase names are retained because they are stable manuscript and figure
audit contracts referenced by the reviewer documentation. They do not expose
identity or private infrastructure. Raw transactions, user-level arrays,
embeddings, checkpoints, logs, and hidden workflow metadata are excluded.

The strict scan ran against the exact file set fingerprinted by
`PACKAGE_MANIFEST.json`.
