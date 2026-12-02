"""Structural integrity checks. Reports problems; never repairs anything."""

import hashlib
import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from vinefungi.data.download import sha256_file
from vinefungi.data.inventory import THUMBNAIL_SUBSETS, load_pixels, reconcile

PASS, FAIL, NA = "PASS", "FAIL", "NOT APPLICABLE"


@dataclass
class Check:
    """Result of one check. Empty input is NOT APPLICABLE, never PASS."""

    id: str
    title: str
    severity: str
    checked: int
    failing: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def status(self) -> str:
        if self.failing:
            return FAIL
        return PASS if self.checked else NA


def mask_facts(a: np.ndarray) -> dict:
    """Facts about one mask, with no thresholding. Alpha is judged separately."""
    opaque = True
    if a.ndim == 3 and a.shape[2] in (2, 4):
        opaque = bool((a[..., -1] == 255).all())
        a = a[..., :-1]
    equal = a.ndim == 2 or bool((a == a[..., :1]).all())
    values = [int(v) for v in np.unique(a)]
    return {"opaque": opaque, "channels_equal": equal, "values": values}


def is_binary(facts: dict, allowed: tuple[int, int] = (0, 255)) -> bool:
    """Strictly binary: only the allowed values, equal channels, no transparency."""
    return (facts["opaque"] and facts["channels_equal"]
            and set(facts["values"]) <= set(allowed))


def collect_mask_facts(samples: pd.DataFrame, root: Path) -> dict[str, dict]:
    """Facts per decodable mask, keyed by sample_id."""
    ok = samples[samples["mask_pixel_sha256"].notna()]
    return {s.sample_id: mask_facts(load_pixels(root / s.mask_path))
            for s in ok.itertuples()}


def check_archive(zip_path: Path, expected: str, root: Path) -> Check:
    """I1: zip hash, and extracted tree identical to the nested archive."""
    failing = []
    if sha256_file(zip_path) != expected:
        return Check("I1", "Archive and extraction", "error", 1, [zip_path.name])
    with zipfile.ZipFile(zip_path) as outer:
        inner = io.BytesIO(outer.read(outer.namelist()[0]))
    with zipfile.ZipFile(inner) as zf:
        want = {i.filename: hashlib.sha256(zf.read(i)).hexdigest()
                for i in zf.infolist() if not i.is_dir()}
    have = {p.relative_to(root).as_posix(): sha256_file(p)
            for p in root.rglob("*") if p.is_file()}
    failing = sorted(n for n in want | have if want.get(n) != have.get(n))
    return Check("I1", "Archive and extraction", "error", len(want), failing)


def check_decodes(files: pd.DataFrame) -> Check:
    """I2: every image and mask fully decodes."""
    f = files[files["kind"].isin(["image", "mask"])]
    return Check("I2", "Files decode", "error", len(f),
                 list(f[f["decode_error"].notna()]["path"]))


def check_pairs(samples: pd.DataFrame) -> Check:
    """I3: exactly one image and one mask per sample."""
    bad = samples[(samples["n_images"] != 1) | (samples["n_masks"] != 1)]
    return Check("I3", "Image/mask pairing", "error", len(samples),
                 list(bad["sample_id"]))


def check_sizes(samples: pd.DataFrame, files: pd.DataFrame) -> Check:
    """I4: image and mask have the same width and height."""
    size = {f.path: (f.width, f.height) for f in files.itertuples()
            if pd.notna(f.width)}
    both = samples[samples["image_path"].isin(list(size))
                   & samples["mask_path"].isin(list(size))]
    bad = [s.sample_id for s in both.itertuples()
           if size[s.image_path] != size[s.mask_path]]
    return Check("I4", "Image and mask sizes match", "error", len(both), bad)


def check_binary(facts: dict[str, dict]) -> Check:
    """I5: masks strictly binary."""
    bad = [k for k, f in facts.items() if not is_binary(f)]
    n_grey = sum(len(facts[k]["values"]) > 2 for k in bad)
    note = (f"{n_grey} with more than 2 values, {len(bad) - n_grey} with other "
            "problems (unequal channels, transparency, unexpected values)"
            if bad else "")
    return Check("I5", "Masks strictly binary (0/255)", "error", len(facts), bad, note)


def check_no_fungi_empty(samples: pd.DataFrame, facts: dict[str, dict]) -> Check:
    """I6: masks in the no-fungi folder are all zero; missing masks noted apart."""
    s = samples[samples["subset"] == "real_no_fungi"]
    have = [i for i in s["sample_id"] if i in facts]
    bad = [i for i in have if facts[i]["values"] != [0]]
    missing = len(s) - len(have)
    return Check("I6", "No-fungi masks empty", "error", len(have), bad,
                 f"{missing} masks missing or undecodable" if missing else "")


def check_synthetic_format(files: pd.DataFrame) -> Check:
    """I7: synthetic images are 256 x 256 RGB."""
    f = files[(files["subset"] == "synthetic") & (files["kind"] == "image")
              & files["decode_error"].isna()]
    bad = f[(f["width"] != 256) | (f["height"] != 256) | (f["mode"] != "RGB")]
    return Check("I7", "Synthetic images 256x256 RGB", "error", len(f),
                 list(bad["path"]))


def check_duplicates(samples: pd.DataFrame) -> list[Check]:
    """I8 masks disagree; I12 folder labels disagree; I14 any exact duplicate."""
    s = samples[samples["image_pixel_sha256"].notna()]
    groups = [g for _, g in s.groupby("dup_group", sort=True) if len(g) > 1]
    def ids(gs):
        return [i for g in gs for i in g["sample_id"]]
    masks = [g for g in groups
             if g["mask_pixel_sha256"].nunique(dropna=False) > 1]
    folders = [g for g in groups
               if {"real_fungi", "real_no_fungi"} <= set(g["subset"])]
    note = f"{len(groups)} groups, {s['dup_group'].nunique()} unique images"
    return [
        Check("I8", "Duplicates share one mask", "error", len(s), ids(masks)),
        Check("I12", "Image not in both fungi and no-fungi folders", "error",
              len(s), ids(folders), f"{len(folders)} images" if folders else ""),
        Check("I14", "No exact duplicate images", "warn", len(s), ids(groups), note),
    ]


def check_counts(samples: pd.DataFrame) -> Check:
    """I9: subset counts match the paper, total matches UCI."""
    r = reconcile(samples)
    bad = r[r["expected"] != r["found"]]
    failing = [f"{x.paper_subset}: expected {x.expected}, found {x.found}"
               for x in bad.itertuples()]
    return Check("I9", "Counts match paper and UCI", "warn",
                 len(r) if len(samples) else 0, failing if len(samples) else [])


def check_group_metadata(samples: pd.DataFrame) -> Check:
    """I10: thumbnails carry the ids that grouped splits need."""
    t = samples[samples["subset"].isin(THUMBNAIL_SUBSETS)]
    need = np.where(t["subset"] == "synthetic", t["drive_source"].notna(),
                    t["acquisition_id"].notna()).astype(bool)
    n = samples["acquisition_id"].nunique()
    return Check("I10", "Grouping ids present", "warn", len(t),
                 list(t["sample_id"][~need]),
                 f"{int(need.sum())}/{len(t)} covered; {n} originals "
                 "(paper: 15 acquisitions)")


def check_extreme_masks(samples: pd.DataFrame, facts: dict[str, dict]) -> Check:
    """I11: no empty mask outside no-fungi, no completely full mask anywhere."""
    subset = dict(zip(samples["sample_id"], samples["subset"], strict=True))
    bad = [k for k, f in facts.items()
           if (f["values"] == [0] and subset[k] != "real_no_fungi")
           or f["values"] == [255]]
    return Check("I11", "No unexpected empty or full masks", "warn", len(facts), bad)


def check_unknown(files: pd.DataFrame) -> Check:
    """I13: every file is classified."""
    return Check("I13", "All files classified", "warn", len(files),
                 list(files[files["kind"] == "unknown"]["path"]))


def check_mask_agreement(samples: pd.DataFrame) -> Check:
    """I15: a matched tile's mask equals its original's mask at that position."""
    if "mask_agreement" not in samples:
        return Check("I15", "Tile masks agree with original masks", "warn", 0)
    s = samples[samples["mask_agreement"].notna()]
    return Check("I15", "Tile masks agree with original masks", "warn", len(s),
                 list(s[s["mask_agreement"] < 1]["sample_id"]))


def run_checks(files: pd.DataFrame, samples: pd.DataFrame, root: Path,
               zip_path: Path, expected_sha256: str) -> list[Check]:
    """Run every check; no check can stop another."""
    facts = collect_mask_facts(samples, root)
    checks = [
        check_archive(zip_path, expected_sha256, root),
        check_decodes(files), check_pairs(samples), check_sizes(samples, files),
        check_binary(facts), check_no_fungi_empty(samples, facts),
        check_synthetic_format(files), *check_duplicates(samples),
        check_counts(samples), check_group_metadata(samples),
        check_extreme_masks(samples, facts), check_unknown(files),
        check_mask_agreement(samples),
    ]
    return sorted(checks, key=lambda c: int(c.id[1:]))


def load_resolutions(path: Path) -> dict[str, str]:
    """Logged human decisions per check id (columns: id, decision)."""
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {r.id: r.decision.strip() for r in df.itertuples() if r.decision.strip()}


def blocking(checks: list[Check], resolved: dict[str, str]) -> list[Check]:
    """Error-level checks that are not PASS and have no logged decision.

    NOT APPLICABLE blocks too: an error check that checked nothing proves nothing.
    """
    return [c for c in checks
            if c.severity == "error" and c.status != PASS and c.id not in resolved]


def to_frame(checks: list[Check], resolved: dict[str, str]) -> pd.DataFrame:
    """Integrity table with every failing item."""
    blocked = {c.id for c in blocking(checks, resolved)}
    return pd.DataFrame([{
        "id": c.id, "check": c.title, "severity": c.severity, "status": c.status,
        "checked": c.checked, "failed": len(c.failing),
        "blocks_gate": "yes" if c.id in blocked else "no",
        "decision": resolved.get(c.id, ""), "note": c.note,
        "failing": "; ".join(c.failing)} for c in checks])


def to_markdown(table: pd.DataFrame, limit: int = 5) -> str:
    """Gate table, with failing items shortened; the CSV has them all."""
    cols = ["id", "check", "severity", "status", "checked", "failed",
            "blocks_gate", "decision", "note", "failing"]
    lines = ["# Integrity checks", "", "| " + " | ".join(cols) + " |",
             "|" + " --- |" * len(cols)]
    for r in table.to_dict("records"):
        items = r["failing"].split("; ") if r["failing"] else []
        more = f" (+{len(items) - limit} more)" if len(items) > limit else ""
        r["failing"] = "; ".join(items[:limit]) + more
        lines.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |")
    return "\n".join(lines) + "\n"
