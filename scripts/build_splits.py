"""Write the fixed split to docs/splits/. Refuses to change an existing split."""

import sys
from pathlib import Path

import pandas as pd

from vinefungi.data.splits import build_splits, summarise_splits

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    audit, out = REPO / "docs" / "audit", REPO / "docs" / "splits"
    samples = pd.read_csv(audit / "inventory_samples.csv")
    fields = pd.read_csv(audit / "field_groups.csv")
    splits = build_splits(
        samples, dict(zip(fields["acquisition_id"], fields["field_group"], strict=True))
    )
    text = splits.to_csv(index=False)
    path = out / "splits.csv"
    if path.exists() and path.read_text() != text:
        print(f"error: {path} differs and is frozen; delete it by hand to change "
              "the split, and log why", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    summary = summarise_splits(splits)
    summary.to_csv(out / "split_summary.csv", index=False)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
