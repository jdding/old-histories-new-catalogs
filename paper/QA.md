# Manuscript Package Check (2026-09-24)

- The included TeX compiles with `latexmk -pdf` in the repository's `paper/`
  directory. The result has five physical pages; references begin after the
  main text on page 4. The extracted text matches the included PDF.
- Figure 1 is the current five-step raster (`OHNC_WSDM2027_Fig1_20260924_density.png`)
  on page 2. Its six percentages correspond to the aggregate source counts.
  Table 1 is on page 3 left, Table 2 and Figure 2 on page 3 right, and
  Table 3 on page 4 left.
- The seven-file source ZIP is reproducible byte-for-byte with
  `python3 scripts/build_wsdm_short_submission_package.py` from the repository
  root. The source manifest records hashes for every included file.
- The public experiment scripts run data-free synthetic tests. Full replay
  requires the public dataset and the item-level inputs described in
  `ARTIFACT_QUICKSTART.md`.
