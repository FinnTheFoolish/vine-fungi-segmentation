# Decision log

- 2026-12-02: Pin the zip by SHA-256 of the first inspected download; UCI sends no Content-Length or checksum header. Alternatives: size only (weak); no pin (not reproducible). Proves later copies are identical, not that the first was authentic.
- 2026-12-02: Reject unsafe archives and extract all-or-nothing, never overwriting `data/`. Alternatives: `--force` re-download (breaks the read-only rule); plain `extractall` (silently renames or overwrites members).
- 2026-12-02: Standard library only for download and unzip. Alternatives: requests, pooch (extra dependencies for one file).
- 2026-12-02: Structural audit of every image precedes the hold-out split, with no appearance statistics. Alternative: split first (impossible without knowing the subsets and groups).
- 2026-12-02: Pinned the zip SHA-256 (user approved); extract the nested zip with the same safety checks. Alternative: manual unzip.
- 2026-12-02: Keep every file, and store a `dup_group` ID (decoded-pixel hash, across subsets), for comparability with other projects on this dataset. Alternative: deduplicate (260 of 569 real-fungi images are unique).
- 2026-12-02: Any error-level integrity failure blocks the gate until a decision for that check is logged in `docs/audit/integrity_resolutions.csv`. Alternative: explanation only.
- 2026-12-02: Inventory CSVs are committed, since splits reference `sample_id`. Alternative: regenerate locally.
- 2026-12-02: Pair images and masks by folder and filename; name subsets by release folder, with paper names A/B2/B3 as an inference from counts. C has no folder, so no C flag. Alternative: label folders A/B2/B3 as fact.
- 2026-12-02: "Strictly binary" means values in {0, 255}, equal RGB channels, opaque alpha, with no thresholding in the audit. Alternative: threshold first (hides soft masks).
- 2026-12-02: Added I12 (folder labels conflict), I13 (unclassified files) and I14 (exact duplicates, warn) to the planned checks, splitting I8 so each can be decided separately.
- 2026-12-02: I5 (provisional): mask foreground is > 127 in every channel (minimum over RGB); files unchanged. Alternatives: luminance conversion (pure green becomes about 150, so would count as fungus); > 0 (median synthetic foreground 59% instead of 6%). Revisit on author reply.
- 2026-12-02: I12: keep all 13 files in both real folders, trust the (empty) masks, ignore the folder name as a label. Alternatives: drop them; trust the folder.
