import numpy as np
import pandas as pd
import pytest
from conftest import DIRS
from PIL import Image

from vinefungi.data import integrity as it
from vinefungi.data.inventory import build_files, build_samples, load_pixels

# The tiny tree cannot match paper counts (I9) or carry tile ids (I10).
EXPECTED_WARNINGS = {"I9", "I10", "I15"}  # I15: NOT APPLICABLE without matches


def run(ds, sha=None):
    sha = sha or ds.seal()
    files = build_files(ds.root)
    checks = it.run_checks(files, build_samples(files), ds.root, ds.zip, sha)
    return {c.id: c for c in checks}


def failed(checks):
    return {i for i, c in checks.items() if c.status == it.FAIL} - EXPECTED_WARNINGS


def mask(value=255):
    a = np.zeros((256, 256, 3), np.uint8)
    a[:9] = value
    return a


def test_clean_dataset_passes_and_is_untouched(ds):
    before = ds.tree_hash()
    checks = run(ds)
    assert failed(checks) == set()
    assert all(c.status == it.PASS for i, c in checks.items()
               if i not in EXPECTED_WARNINGS)
    assert list(checks) == [f"I{n}" for n in range(1, 16)]
    assert ds.tree_hash() == before


def test_i1_wrong_hash(ds):
    ds.seal()
    assert failed(run(ds, "0" * 64)) == {"I1"}


@pytest.mark.parametrize("how", ["changed", "missing", "extra"])
def test_i1_tree_differs_from_zip(ds, how):
    sha = ds.seal()
    readme = ds.root / "An eye on the vine/Readme.md"
    if how == "changed":
        readme.write_text("x")
    elif how == "missing":
        readme.unlink()
    else:
        (ds.root / "extra").write_text("x")
    c = it.check_archive(ds.zip, sha, ds.root)
    assert len(c.failing) == 1 and c.status == it.FAIL


def test_i2_truncated_with_valid_header(ds):
    p = ds.path("original_m2", "images", "M2_1.png")
    p.write_bytes(p.read_bytes()[:2000])
    c = run(ds)
    assert failed(c) == {"I2"}
    assert c["I2"].failing == [f"{DIRS['original_m2']}/images/M2_1.png"]


def test_i3_orphan(ds):
    ds.path("synthetic", "masks", "0.tif").unlink()
    c = run(ds)
    assert failed(c) == {"I3"} and c["I3"].failing == ["synthetic/0"]


def test_i4_size_mismatch(ds):
    ds.put("real_fungi", "masks", "0.tif", mask()[:, :100])
    c = run(ds)
    assert failed(c) == {"I4"} and c["I4"].failing == ["real_fungi/0"]


def test_i5_grey_mask(ds):
    ds.put("real_fungi", "masks", "0.tif", mask(254))
    c = run(ds)
    assert failed(c) == {"I5"} and c["I5"].failing == ["real_fungi/0"]


def test_i6_one_stray_pixel(ds):
    a = np.zeros((256, 256, 3), np.uint8)
    a[3, 3] = 255
    ds.put("real_no_fungi", "masks", "0.tif", a)
    c = run(ds)
    assert failed(c) == {"I6"} and c["I6"].failing == ["real_no_fungi/0"]


def test_i6_missing_is_distinct(ds):
    ds.path("real_no_fungi", "masks", "0.tif").unlink()
    c = run(ds)
    assert c["I6"].status == it.PASS and c["I6"].note.startswith("1 masks missing")
    assert failed(c) == {"I3"}


def test_i7_wrong_format(ds):
    ds.put("synthetic", "images", "0.tif", ds.image()[..., 0])
    c = run(ds)
    assert failed(c) == {"I7"}
    assert c["I7"].failing == [f"{DIRS['synthetic']}/images/0.tif"]


def copy_image(ds, src, dst):
    ds.put(*dst, load_pixels(ds.path(*src)))


def test_i14_duplicate_same_mask(ds):
    copy_image(ds, ("real_fungi", "images", "0.tif"), ("real_fungi", "images", "1.tif"))
    c = run(ds)
    assert failed(c) == {"I14"}
    assert c["I14"].failing == ["real_fungi/0", "real_fungi/1"]


def test_i8_duplicate_different_mask(ds):
    copy_image(ds, ("real_fungi", "images", "0.tif"), ("real_fungi", "images", "1.tif"))
    a = mask()
    a[:20] = 255
    ds.put("real_fungi", "masks", "1.tif", a)
    assert failed(run(ds)) == {"I8", "I14"}


def test_i12_fungi_and_no_fungi(ds):
    copy_image(ds, ("real_fungi", "images", "0.tif"),
               ("real_no_fungi", "images", "1.tif"))
    ds.put("real_fungi", "masks", "0.tif", mask(0))
    # Same empty mask, so I8 passes; the empty fungi mask is I11.
    assert failed(run(ds)) == {"I11", "I12", "I14"}


def test_i9_counts(ds):
    assert "B1: expected 247, found 0" in run(ds)["I9"].failing
    full = pd.DataFrame([{"subset": k, "dup_group": f"{k}{i}"}
                         for k, n in {"synthetic": 427, "real_fungi": 569,
                                      "real_no_fungi": 312}.items()
                         for i in range(n)])
    assert [f.split(":")[0] for f in it.check_counts(full).failing] == ["B1", "C"]


def test_i10_group_ids(ds):
    s = build_samples(build_files(ds.root))
    assert len(it.check_group_metadata(s).failing) == 6
    s["acquisition_id"] = "M1_1"
    s["drive_source"] = "21"
    assert it.check_group_metadata(s).status == it.PASS


@pytest.mark.parametrize("value", [0, 255])
def test_i11_empty_or_full(ds, value):
    ds.put("real_fungi", "masks", "0.tif", np.full((256, 256, 3), value, np.uint8))
    c = run(ds)
    assert failed(c) == {"I11"} and c["I11"].failing == ["real_fungi/0"]


def test_i13_unknown_file(ds):
    (ds.root / "Thumbs.db").write_text("x")
    c = run(ds)
    assert failed(c) == {"I13"} and c["I13"].failing == ["Thumbs.db"]


def grey(*values):
    return np.resize(np.array(values, np.uint8), (8, 8))


@pytest.mark.parametrize(
    "a,allowed,ok",
    [
        (grey(0, 255), (0, 255), True),
        (grey(0), (0, 255), True),
        (np.stack([grey(0, 255)] * 3, -1), (0, 255), True),
        (grey(0, 1), (0, 1), True),
        (grey(0, 1), (0, 255), False),
        (grey(0, 254, 255), (0, 255), False),
        (np.dstack([grey(0, 255), grey(0), grey(0)]), (0, 255), False),
        (np.dstack([grey(0, 255)] * 3 + [grey(255)]), (0, 255), True),
        (np.dstack([grey(0, 255)] * 3 + [grey(0, 255)]), (0, 255), False),
    ],
)
def test_mask_facts_and_is_binary(a, allowed, ok):
    assert it.is_binary(it.mask_facts(a), allowed) is ok


def test_jpeg_noise_is_not_binary(tmp_path):
    a = np.zeros((64, 64), np.uint8)
    a[20:27, 13:50] = 255
    Image.fromarray(a).save(tmp_path / "m.jpg", quality=80)
    assert not it.is_binary(it.mask_facts(load_pixels(tmp_path / "m.jpg")))


def test_collect_mask_facts(ds):
    s = build_samples(build_files(ds.root))
    facts = it.collect_mask_facts(s, ds.root)
    assert set(facts) == set(s["sample_id"])
    assert facts["real_no_fungi/0"]["values"] == [0]


def test_empty_input_is_not_applicable(tmp_path):
    files = build_files(tmp_path)
    s = build_samples(files)
    checks = [it.check_decodes(files), it.check_pairs(s), it.check_sizes(s, files),
              it.check_binary({}), it.check_no_fungi_empty(s, {}),
              it.check_synthetic_format(files), *it.check_duplicates(s),
              it.check_counts(s), it.check_group_metadata(s),
              it.check_extreme_masks(s, {}), it.check_unknown(files)]
    assert {c.status for c in checks} == {it.NA}


def test_blocking_needs_a_decision_per_error():
    bad = it.Check("I5", "t", "error", 3, ["x"])
    na = it.Check("I6", "t", "error", 0)
    warn = it.Check("I9", "t", "warn", 3, ["x"])
    ok = it.Check("I2", "t", "error", 3)
    ids = [c.id for c in it.blocking([bad, na, warn, ok], {})]
    assert ids == ["I5", "I6"]
    assert it.blocking([bad, na, warn, ok], {"I5": "d", "I6": "d"}) == []


def test_load_resolutions_ignores_blank(tmp_path):
    p = tmp_path / "r.csv"
    assert it.load_resolutions(p) == {}
    p.write_text("id,decision\nI5,threshold later\nI12, \n")
    assert it.load_resolutions(p) == {"I5": "threshold later"}


def test_tables_agree_and_truncate():
    c = it.Check("I5", "t", "error", 9, [f"s{i}" for i in range(7)])
    table = it.to_frame([c], {})
    assert table.loc[0, "failed"] == 7 and table.loc[0, "blocks_gate"] == "yes"
    assert table.loc[0, "failing"].count(";") == 6
    md = it.to_markdown(table)
    assert "(+2 more)" in md and "| 7 | yes |" in md
    assert md == it.to_markdown(it.to_frame([c], {}))


def test_i15_mask_agreement():
    s = pd.DataFrame({"sample_id": ["a", "b", "c"],
                      "mask_agreement": [1.0, 0.9, None]})
    c = it.check_mask_agreement(s)
    assert c.failing == ["b"] and c.checked == 2
    assert it.check_mask_agreement(s[["sample_id"]]).status == it.NA
    assert it.check_mask_agreement(s[:1]).status == it.PASS
