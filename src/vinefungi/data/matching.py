"""Recover split groups from pixels: source original per real tile, rotation
family per synthetic mask. Exact matches only; anything else stays null."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from vinefungi.data.inventory import load_pixels
from vinefungi.data.masks import binarise_mask

REAL_TILES = ("real_fungi", "real_no_fungi")
MATCH_COLUMNS = ["acquisition_method", "match_y", "match_x", "mask_agreement",
                 "rotation_family", "group_id"]


@dataclass(frozen=True)
class Match:
    """Where a tile sits in an original. method says how it was established."""

    original: str | None
    y: int | None
    x: int | None
    method: str


def pack_rgb(a: np.ndarray) -> np.ndarray:
    """RGB as one uint32 per pixel, so a pixel compares in one operation."""
    a = a[..., :3].astype(np.uint32)
    return (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]


def find_exact(tile: np.ndarray, original: np.ndarray) -> list[tuple[int, int]]:
    """Every (y, x) where the packed tile equals the packed original exactly."""
    h, w = tile.shape
    rows, cols = original.shape[0] - h + 1, original.shape[1] - w + 1
    if rows < 1 or cols < 1:
        return []
    # Start from the tile's rarest pixel value to discard most positions at once.
    values, inverse, counts = np.unique(tile, return_inverse=True, return_counts=True)
    rare = np.argmin(counts)
    py, px = np.argwhere(inverse.reshape(tile.shape) == rare)[0]
    window = original[py : py + rows, px : px + cols]
    ys, xs = np.nonzero(window == values[rare])
    for dy, dx in ((0, 0), (h - 1, w - 1), (h // 2, w // 3), (h // 3, w // 2)):
        keep = original[ys + dy, xs + dx] == tile[dy, dx]
        ys, xs = ys[keep], xs[keep]
    return [(int(y), int(x)) for y, x in zip(ys, xs, strict=True)
            if np.array_equal(original[y : y + h, x : x + w], tile)]


def restore_green(tile: np.ndarray) -> np.ndarray:
    """Undo the red subtraction seen in some M2_5 tiles: green = min(255, g + r)."""
    out = tile[..., :3].copy()
    total = tile[..., 1].astype(np.uint16) + tile[..., 0]
    out[..., 1] = np.minimum(total, 255).astype(np.uint8)
    return out


def match_tile(tile: np.ndarray, originals: dict[str, np.ndarray]) -> Match:
    """Match one RGB tile against packed originals. More than one position is
    ambiguous and is not resolved by guessing."""
    for method, candidate in (("exact_rgb", tile),
                              ("exact_green_plus_red", restore_green(tile))):
        packed = pack_rgb(candidate)
        hits = [(k, y, x) for k, o in originals.items()
                for y, x in find_exact(packed, o)]
        if len(hits) == 1:
            return Match(*hits[0], method)
        if hits:
            return Match(None, None, None, "ambiguous")
    return Match(None, None, None, "unmatched")


def rotation_family(mask: np.ndarray) -> str:
    """Same id for masks that are exact 90-degree rotations of each other."""
    digests = []
    for k in range(4):
        r = np.ascontiguousarray(np.rot90(mask, k))
        digests.append(hashlib.sha256(f"{r.shape}".encode() + r.tobytes()).hexdigest())
    return f"rot_{min(digests)[:16]}"


def connected_groups(keys: list[list[str]]) -> list[int]:
    """Component number per row; rows sharing any key share a component."""
    parent: dict[str, str] = {}

    def find(k: str) -> str:
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for row in keys:
        for k in row[1:]:
            parent[find(k)] = find(row[0])
    numbers: dict[str, int] = {}
    return [numbers.setdefault(find(row[0]), len(numbers)) for row in keys]


def add_groups(samples: pd.DataFrame) -> pd.DataFrame:
    """Set group_id: samples linked by duplicate, acquisition or rotation family.

    A group must never be split across folds.
    """
    out = samples.copy()
    keys = []
    for s in out.itertuples():
        row = [f"dup:{s.dup_group}"]
        if pd.notna(s.acquisition_id):
            row.append(f"acq:{s.acquisition_id}")
        if pd.notna(s.rotation_family):
            row.append(f"rot:{s.rotation_family}")
        keys.append(row)
    # Named after the first sample id, so ids do not depend on row order.
    out["_c"] = connected_groups(keys)
    out["group_id"] = "grp:" + out.groupby("_c")["sample_id"].transform("min")
    return out.drop(columns="_c")


def add_matches(samples: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Fill acquisition, position, mask agreement, rotation family and group."""
    out = samples.copy().set_index("sample_id", drop=False)
    for c in MATCH_COLUMNS:
        out[c] = None
    readable = out["image_pixel_sha256"].notna()
    orig = out[out["subset"].str.startswith("original") & readable]
    originals = {k: pack_rgb(load_pixels(root / p))
                 for k, p in orig["image_path"].items()}
    orig_masks = {k: binarise_mask(load_pixels(root / s["mask_path"]))
                  for k, s in orig.iterrows() if pd.notna(s["mask_pixel_sha256"])}
    cache: dict[str, Match] = {}
    for k, s in out[out["subset"].isin(REAL_TILES) & readable].iterrows():
        if s["dup_group"] not in cache:
            tile = load_pixels(root / s["image_path"])
            rgb = tile.ndim == 3 and tile.shape[2] >= 3
            cache[s["dup_group"]] = (
                match_tile(tile, originals) if rgb
                else Match(None, None, None, "unmatched"))
        m = cache[s["dup_group"]]
        out.at[k, "acquisition_method"] = m.method
        if m.original is None:
            continue
        out.at[k, "acquisition_id"] = orig.at[m.original, "acquisition_id"]
        out.at[k, "magnification"] = orig.at[m.original, "magnification"]
        out.at[k, "match_y"], out.at[k, "match_x"] = m.y, m.x
        if pd.notna(s["mask_pixel_sha256"]) and m.original in orig_masks:
            mine = binarise_mask(load_pixels(root / s["mask_path"]))
            h, w = mine.shape
            crop = orig_masks[m.original][m.y : m.y + h, m.x : m.x + w]
            if crop.shape == mine.shape:
                out.at[k, "mask_agreement"] = float((crop == mine).mean())
    syn = out[(out["subset"] == "synthetic") & out["mask_pixel_sha256"].notna()]
    for k, p in syn["mask_path"].items():
        out.at[k, "rotation_family"] = rotation_family(load_pixels(root / p))
    for c in ("match_y", "match_x"):
        out[c] = out[c].astype("Int64")
    return add_groups(out.reset_index(drop=True))


def summarise_groups(samples: pd.DataFrame) -> pd.DataFrame:
    """Files and unique images per group and subset, for planning splits."""
    g = samples.groupby(["group_id", "subset"], sort=True)
    return g.agg(files=("sample_id", "size"),
                 unique_images=("dup_group", "nunique")).reset_index()
