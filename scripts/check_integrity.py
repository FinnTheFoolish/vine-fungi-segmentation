"""Run the integrity checks; exit 1 while any error lacks a logged decision."""

import sys
from pathlib import Path

from vinefungi.data.download import EXPECTED_SHA256, ZIP_NAME
from vinefungi.data.integrity import (
    blocking,
    load_resolutions,
    run_checks,
    to_frame,
    to_markdown,
)
from vinefungi.data.inventory import build_files, build_samples
from vinefungi.data.matching import add_matches

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    raw, out = REPO / "data" / "raw", REPO / "docs" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    root = raw / "extracted"
    files = build_files(root)
    checks = run_checks(files, add_matches(build_samples(files), root), root,
                        raw / ZIP_NAME, EXPECTED_SHA256)
    resolved = load_resolutions(out / "integrity_resolutions.csv")
    table = to_frame(checks, resolved)
    table.to_csv(out / "integrity.csv", index=False)
    (out / "integrity.md").write_text(to_markdown(table))
    print(table[["id", "check", "severity", "status", "checked", "failed",
                 "note"]].to_string(index=False))
    blocked = blocking(checks, resolved)
    print("Blocking the gate:", ", ".join(c.id for c in blocked) or "none")
    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
