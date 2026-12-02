"""Describe the extracted dataset: one row per file, one row per image/mask sample."""

import hashlib
import itertools
import re
import struct
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image

# What Pillow raises for damaged files.
DECODE_ERRORS = (OSError, SyntaxError, ValueError, EOFError, struct.error,
                 Image.DecompressionBombError)
ROOT = "An eye on the vine"
FOLDERS = {
    f"{ROOT}/Thumbnail images/Synthetic images": "synthetic",
    f"{ROOT}/Thumbnail images/Real images/With fungi": "real_fungi",
    f"{ROOT}/Thumbnail images/Real images/Without fungi": "real_no_fungi",
    f"{ROOT}/Original images/Microscope 1": "original_m1",
    f"{ROOT}/Original images/Microscope 2": "original_m2",
}
THUMBNAIL_SUBSETS = ("synthetic", "real_fungi", "real_no_fungi")
PAPER_COUNTS = {"A": 427, "B1": 247, "B2": 312, "B3": 569, "C": 128}
# Inferred from matching counts and folder meaning; not stated by the release.
PAPER_NAME = {"synthetic": "A", "real_no_fungi": "B2", "real_fungi": "B3"}
UCI_TOTAL = 1308
FILE_COLUMNS = ["path", "kind", "subset", "stem", "extension", "bytes", "sha256",
                "format", "mode", "width", "height", "pixel_sha256", "decode_error"]
SAMPLE_COLUMNS = ["sample_id", "subset", "image_path", "mask_path", "n_images",
                  "n_masks", "acquisition_id", "magnification", "drive_source",
                  "rotation", "image_pixel_sha256", "mask_pixel_sha256",
                  "dup_group", "dup_group_size"]


@dataclass(frozen=True)
class ParsedPath:
    """What a path alone says; None where it says nothing."""

    kind: str
    subset: str | None = None
    stem: str | None = None
    acquisition_id: str | None = None
    magnification: str | None = None


def parse_path(path: str) -> ParsedPath:
    """Classify a path relative to the extraction root."""
    p = PurePosixPath(path)
    if path == f"{ROOT}/Readme.md":
        return ParsedPath("metadata")
    kind = {"images": "image", "masks": "mask"}.get(p.parent.name)
    subset = FOLDERS.get(str(p.parent.parent))
    if kind is None or subset is None:
        return ParsedPath("unknown")
    if subset in THUMBNAIL_SUBSETS:
        if re.fullmatch(r"\d+\.tif", p.name):
            return ParsedPath(kind, subset, p.stem)
        return ParsedPath("unknown")
    m = re.fullmatch(r"(M[12]_\d+)(?:_(\d+x))?\.png", p.name)
    if not m or m[1][1] != subset[-1]:
        return ParsedPath("unknown")
    return ParsedPath(kind, subset, p.stem, m[1], m[2])


def load_pixels(path: Path) -> np.ndarray:
    """Fully decode an image."""
    with Image.open(path) as im:
        return np.array(im)


def pixel_hash(a: np.ndarray) -> str:
    """Hash of decoded pixels, independent of file encoding."""
    header = f"{a.dtype.str}{a.shape}".encode()
    return hashlib.sha256(header + a.tobytes()).hexdigest()


def build_files(root: Path) -> pd.DataFrame:
    """One row per file under root, sorted by path. Unreadable images keep a row."""
    rows = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        parsed = parse_path(rel)
        data = path.read_bytes()
        row = dict.fromkeys(FILE_COLUMNS)
        row |= {"path": rel, "kind": parsed.kind, "subset": parsed.subset,
                "stem": parsed.stem, "extension": path.suffix.lower(),
                "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        if parsed.kind in ("image", "mask"):
            try:
                with Image.open(path) as im:
                    row["format"], row["mode"] = im.format, im.mode
                    row["width"], row["height"] = im.size
                    row["pixel_sha256"] = pixel_hash(np.array(im))
            except DECODE_ERRORS as e:  # a finding, not a crash
                row["decode_error"] = type(e).__name__
        rows.append(row)
    df = pd.DataFrame(rows, columns=FILE_COLUMNS)
    for c in ("width", "height"):
        df[c] = df[c].astype("Int64")
    return df.sort_values("path", ignore_index=True)


def build_samples(files: pd.DataFrame) -> pd.DataFrame:
    """One row per (subset, stem). Orphans keep a row with the other path null."""
    rows = []
    usable = files[files["kind"].isin(["image", "mask"])]
    for (subset, stem), g in usable.groupby(["subset", "stem"], sort=True):
        images, masks = g[g["kind"] == "image"], g[g["kind"] == "mask"]
        parsed = parse_path(g["path"].iloc[0])
        row = dict.fromkeys(SAMPLE_COLUMNS)
        row |= {"sample_id": f"{subset}/{stem}", "subset": subset,
                "n_images": len(images), "n_masks": len(masks),
                "acquisition_id": parsed.acquisition_id,
                "magnification": parsed.magnification}
        for name, part in (("image", images), ("mask", masks)):
            if len(part) == 1:
                row[f"{name}_path"] = part["path"].iloc[0]
                value = part["pixel_sha256"].iloc[0]
                row[f"{name}_pixel_sha256"] = value if pd.notna(value) else None
        rows.append(row)
    df = pd.DataFrame(rows, columns=SAMPLE_COLUMNS)
    return add_duplicate_groups(df).sort_values("sample_id", ignore_index=True)


def add_duplicate_groups(samples: pd.DataFrame) -> pd.DataFrame:
    """Give samples with identical image pixels the same dup_group, across subsets.

    Every decodable sample gets a group, so dup_group can be used directly for
    grouped splits. Undecodable samples form a group of their own.
    """
    out = samples.copy()
    key = [h if pd.notna(h) else f"undecodable:{s}"
           for h, s in zip(out["image_pixel_sha256"], out["sample_id"], strict=True)]
    short = [k if k.startswith("undecodable:") else f"dup_{k[:16]}" for k in key]
    if len(set(short)) != len(set(key)):
        raise ValueError("duplicate-group ids collide")
    out["dup_group"] = short
    out["dup_group_size"] = out["dup_group"].map(out["dup_group"].value_counts())
    return out


def matching_combinations(total: int) -> list[str]:
    """Every combination of paper subsets whose counts sum to total."""
    names = list(PAPER_COUNTS)
    return ["+".join(c) for r in range(1, len(names) + 1)
            for c in itertools.combinations(names, r)
            if sum(PAPER_COUNTS[n] for n in c) == total]


def reconcile(samples: pd.DataFrame) -> pd.DataFrame:
    """Expected vs found counts, and unique images, per paper subset."""
    rows = []
    folder = {v: k for k, v in PAPER_NAME.items()}
    for name, expected in PAPER_COUNTS.items():
        s = samples[samples["subset"] == folder.get(name)]
        rows.append({"paper_subset": name, "folder": folder.get(name),
                     "expected": expected, "found": len(s),
                     "unique_images": s["dup_group"].nunique(), "note": ""})
    t = samples[samples["subset"].isin(THUMBNAIL_SUBSETS)]
    rows.append({"paper_subset": "TOTAL", "folder": None, "expected": UCI_TOTAL,
                 "found": len(t), "unique_images": t["dup_group"].nunique(),
                 "note": "combinations summing to found: "
                 + ("; ".join(matching_combinations(len(t))) or "none")})
    return pd.DataFrame(rows)
