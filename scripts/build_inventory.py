"""Write the dataset inventory CSVs to docs/audit/."""

from pathlib import Path

from vinefungi.data.inventory import build_files, build_samples, reconcile
from vinefungi.data.matching import add_matches, summarise_groups

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    out = REPO / "docs" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    root = REPO / "data" / "raw" / "extracted"
    files = build_files(root)
    samples = add_matches(build_samples(files), root)
    files.to_csv(out / "inventory_files.csv", index=False)
    samples.to_csv(out / "inventory_samples.csv", index=False)
    reconcile(samples).to_csv(out / "subset_reconciliation.csv", index=False)
    summarise_groups(samples).to_csv(out / "group_summary.csv", index=False)
    print(f"{len(files)} files, {len(samples)} samples")


if __name__ == "__main__":
    main()
