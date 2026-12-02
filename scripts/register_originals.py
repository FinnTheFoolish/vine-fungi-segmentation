"""Register the originals against each other; write pairs and field groups."""

from pathlib import Path

import pandas as pd

from vinefungi.data.inventory import load_pixels
from vinefungi.data.registration import (
    DOWNSCALE,
    field_groups,
    register_pairs,
    resize,
)

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    out = REPO / "docs" / "audit"
    root = REPO / "data" / "raw" / "extracted"
    s = pd.read_csv(out / "inventory_samples.csv")
    s = s[s["subset"].str.startswith("original")]
    images = {a: resize(load_pixels(root / p)[..., 1], DOWNSCALE)
              for a, p in zip(s["acquisition_id"], s["image_path"], strict=True)}
    pairs = register_pairs(images)
    pairs.to_csv(out / "original_registration.csv", index=False)
    groups = field_groups(sorted(images), pairs)
    pd.DataFrame(sorted(groups.items()), columns=["acquisition_id", "field_group"]
                 ).to_csv(out / "field_groups.csv", index=False)
    print(f"{len(pairs)} pairs, {pairs['linked'].sum()} linked, "
          f"{len(set(groups.values()))} field groups")


if __name__ == "__main__":
    main()
