import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import DIRS
from PIL import Image

from vinefungi.data import inventory as inv

R = inv.ROOT


@pytest.mark.parametrize(
    "path,expected",
    [
        (f"{R}/Readme.md", ("metadata", None, None, None, None)),
        (f"{DIRS['synthetic']}/images/0.tif", ("image", "synthetic", "0", None, None)),
        (f"{DIRS['real_fungi']}/masks/568.tif",
         ("mask", "real_fungi", "568", None, None)),
        (f"{DIRS['real_no_fungi']}/images/1.tif",
         ("image", "real_no_fungi", "1", None, None)),
        (f"{DIRS['original_m1']}/images/M1_2_40x.png",
         ("image", "original_m1", "M1_2_40x", "M1_2", "40x")),
        (f"{DIRS['original_m2']}/masks/M2_11.png",
         ("mask", "original_m2", "M2_11", "M2_11", None)),
        (f"{DIRS['original_m2']}/images/M1_1.png", ("unknown",) + (None,) * 4),
        (f"{DIRS['synthetic']}/images/a.tif", ("unknown",) + (None,) * 4),
        (f"{DIRS['synthetic']}/0.tif", ("unknown",) + (None,) * 4),
        ("Thumbs.db", ("unknown",) + (None,) * 4),
    ],
)
def test_parse_path(path, expected):
    p = inv.parse_path(path)
    assert (p.kind, p.subset, p.stem, p.acquisition_id, p.magnification) == expected


def test_load_pixels_and_pixel_hash_ignore_encoding(tmp_path):
    a = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    Image.fromarray(a).save(tmp_path / "a.png")
    Image.fromarray(a).save(tmp_path / "a.tif")
    x, y = (inv.load_pixels(tmp_path / n) for n in ("a.png", "a.tif"))
    assert inv.pixel_hash(x) == inv.pixel_hash(y)
    assert (tmp_path / "a.png").read_bytes() != (tmp_path / "a.tif").read_bytes()
    assert inv.pixel_hash(a) != inv.pixel_hash(a.reshape(4, 12))


def test_build_files_fields_and_conservation(ds):
    (ds.root / "Thumbs.db").write_text("junk")
    df = inv.build_files(ds.root)
    assert len(df) == sum(p.is_file() for p in ds.root.rglob("*"))
    assert list(df["path"]) == sorted(df["path"])
    row = df.set_index("path").loc[f"{DIRS['original_m1']}/images/M1_1_10x.png"]
    p = ds.path("original_m1", "images", "M1_1_10x.png")
    assert (row.format, row["mode"], row.width, row.height) == ("PNG", "RGB", 256, 256)
    assert row.bytes == p.stat().st_size
    assert row.sha256 == hashlib.sha256(p.read_bytes()).hexdigest()
    assert row.pixel_sha256 == inv.pixel_hash(inv.load_pixels(p))
    assert df.set_index("path").loc["Thumbs.db", "kind"] == "unknown"


def test_build_files_corrupt_file_keeps_row(ds):
    p = ds.path("synthetic", "images", "0.tif")
    p.write_bytes(p.read_bytes()[:500])
    df = inv.build_files(ds.root)
    bad = df[df["decode_error"].notna()]
    assert list(bad["path"]) == [f"{DIRS['synthetic']}/images/0.tif"]
    assert bad["pixel_sha256"].isna().all()


def test_build_samples_pairs_and_ids(ds):
    s = inv.build_samples(inv.build_files(ds.root)).set_index("sample_id")
    assert len(s) == 8
    assert (s[["n_images", "n_masks"]] == 1).all().all()
    o = s.loc["original_m1/M1_1_10x"]
    assert (o.acquisition_id, o.magnification) == ("M1_1", "10x")
    assert s.loc["synthetic/0"][["acquisition_id", "drive_source"]].isna().all()


def test_build_samples_reports_orphans(ds):
    ds.path("synthetic", "masks", "0.tif").unlink()
    ds.path("real_fungi", "images", "0.tif").unlink()
    s = inv.build_samples(inv.build_files(ds.root)).set_index("sample_id")
    assert tuple(s.loc["synthetic/0", ["n_images", "n_masks"]]) == (1, 0)
    assert tuple(s.loc["real_fungi/0", ["n_images", "n_masks"]]) == (0, 1)


def test_build_samples_two_masks_not_guessed(ds):
    f = inv.build_files(ds.root)
    f = pd.concat([f, f[f["path"] == f"{DIRS['synthetic']}/masks/0.tif"]])
    s = inv.build_samples(f).set_index("sample_id")
    assert s.loc["synthetic/0", "n_masks"] == 2
    assert pd.isna(s.loc["synthetic/0", "mask_path"])


def test_duplicate_groups_cross_subsets_and_keep_every_row(ds):
    a = inv.load_pixels(ds.path("real_fungi", "images", "0.tif"))
    ds.put("real_fungi", "images", "7.tif", a)
    ds.put("real_no_fungi", "images", "7.tif", a)
    s = inv.build_samples(inv.build_files(ds.root)).set_index("sample_id")
    ids = ["real_fungi/0", "real_fungi/7", "real_no_fungi/7"]
    assert len(s) == 10
    assert s.loc[ids, "dup_group"].nunique() == 1
    assert (s.loc[ids, "dup_group_size"] == 3).all()
    assert (s.drop(ids)["dup_group_size"] == 1).all()


def test_add_duplicate_groups_undecodable_not_merged():
    df = pd.DataFrame({"sample_id": ["a", "b"], "image_pixel_sha256": [None, None]})
    assert inv.add_duplicate_groups(df)["dup_group"].nunique() == 2


def test_output_deterministic_under_shuffled_order(ds, monkeypatch):
    def csvs():
        f = inv.build_files(ds.root)
        return f.to_csv(index=False), inv.build_samples(f).to_csv(index=False)

    first = csvs()
    real = Path.rglob
    monkeypatch.setattr(Path, "rglob", lambda s, p: reversed(list(real(s, p))))
    assert csvs() == first


def test_inputs_not_modified(ds):
    before = ds.tree_hash()
    inv.build_samples(inv.build_files(ds.root))
    assert ds.tree_hash() == before


def test_matching_combinations():
    assert inv.matching_combinations(1308) == ["A+B2+B3"]
    assert inv.matching_combinations(1555) == ["A+B1+B2+B3"]
    assert inv.matching_combinations(1) == []


def fake(counts, unique=None):
    rows = [{"subset": k, "dup_group": f"{k}{i % (unique or n)}"}
            for k, n in counts.items() for i in range(n)]
    return pd.DataFrame(rows)


def test_reconcile():
    r = inv.reconcile(
        fake({"synthetic": 427, "real_fungi": 569, "real_no_fungi": 312,
              "original_m1": 5})
    ).set_index("paper_subset")
    assert list(r["found"]) == [427, 0, 312, 569, 0, 1308]
    assert r.loc["TOTAL", "note"].endswith("A+B2+B3")
    r = inv.reconcile(fake({"synthetic": 10}, unique=4)).set_index("paper_subset")
    assert r.loc["A", "unique_images"] == 4
    assert r.loc["TOTAL", "note"].endswith("none")
