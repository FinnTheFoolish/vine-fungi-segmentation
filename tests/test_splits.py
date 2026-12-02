import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from vinefungi.data import splits as sp

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def samples():
    rows = []
    for acq in sp.PART_OF_ACQUISITION:
        rows.append((f"original_m{acq[1]}/{acq}", f"original_m{acq[1]}", acq, f"o{acq}"))
        rows.append((f"real_fungi/{acq}", "real_fungi", acq, f"d{acq}"))
        rows.append((f"real_no_fungi/{acq}", "real_no_fungi", acq, f"d{acq}"))
    rows += [("synthetic/0", "synthetic", None, "s0"),
             ("synthetic/1", "synthetic", None, "s1")]
    df = pd.DataFrame(rows, columns=["sample_id", "subset", "acquisition_id",
                                     "dup_group"])
    df["group_id"] = df["acquisition_id"].fillna("rot")
    return df


@pytest.fixture
def fields():
    return {a: "field:M1" if a.startswith("M1") else f"field:{a}"
            for a in sp.PART_OF_ACQUISITION}


def test_build_is_complete_and_originals_follow_tiles(samples, fields):
    s = sp.build_splits(samples, fields).set_index("sample_id")
    assert len(s) == len(samples)
    for acq, part in sp.PART_OF_ACQUISITION.items():
        assert set(s.filter(regex=f"/{acq}$", axis=0)["part"]) == {part}
    assert set(s.loc[["synthetic/0", "synthetic/1"], "part"]) == {sp.TRAIN_ONLY}


def test_one_representative_per_image_never_an_original(samples, fields):
    s = sp.build_splits(samples, fields)
    reps = s[s["is_representative"]]
    assert reps["dup_group"].is_unique
    assert not reps["subset"].str.startswith("original").any()
    assert set(reps["dup_group"]) == set(
        s[~s["subset"].str.startswith("original")]["dup_group"])


def test_order_does_not_matter(samples, fields):
    a = sp.build_splits(samples, fields).to_csv()
    assert sp.build_splits(samples[::-1], fields).to_csv() == a


@pytest.mark.parametrize("column", ["field_group", "group_id", "dup_group"])
def test_validate_rejects_leak(samples, fields, column):
    s = sp.build_splits(samples, fields)
    i = s.index[s["part"] == "fold_2"][0]
    j = s.index[s["part"] == sp.HOLDOUT][0]
    s.loc[i, column] = s.loc[j, column]
    with pytest.raises(sp.SplitError, match=column):
        sp.validate_splits(s)


def test_validate_rejects_other_faults(samples, fields):
    s = sp.build_splits(samples, fields)
    with pytest.raises(sp.SplitError, match="twice"):
        sp.validate_splits(pd.concat([s, s[:1]]))
    bad = s.copy()
    bad.loc[0, "part"] = None
    with pytest.raises(sp.SplitError, match="unassigned"):
        sp.validate_splits(bad)
    bad = s.copy()
    bad["part"] = bad["part"].replace("fold_5", "fold_9")
    with pytest.raises(sp.SplitError, match="unknown"):
        sp.validate_splits(bad)
    bad = s.copy()
    bad.loc[bad["subset"] == "synthetic", "part"] = "fold_1"
    with pytest.raises(sp.SplitError, match="train-only"):
        sp.validate_splits(bad)


def test_unmatched_tile_is_refused(samples, fields):
    samples.loc[samples["sample_id"] == "real_fungi/M2_1", "acquisition_id"] = None
    with pytest.raises(sp.SplitError, match="unassigned"):
        sp.build_splits(samples, fields)


def test_loaders_never_reach_holdout_or_originals(samples, fields):
    s = sp.build_splits(samples, fields)
    held = set(s[s["part"] == sp.HOLDOUT]["sample_id"])
    seen = []
    for f in sp.FOLDS:
        train = set(sp.train_ids(s, f))
        val = set(sp.validation_ids(s, f, unique=False))
        assert train and val and not train & val and not (train | val) & held
        assert not any(i.startswith("original") for i in train | val)
        assert {"synthetic/0", "synthetic/1"} <= train
        assert set(sp.validation_ids(s, f)) < val
        seen += val
    assert len(seen) == len(set(seen))


def test_holdout_is_locked(samples, fields):
    s = sp.build_splits(samples, fields)
    with pytest.raises(sp.SplitError, match="reserved"):
        sp.holdout_ids(s)
    for f in (sp.HOLDOUT, sp.TRAIN_ONLY):
        with pytest.raises(sp.SplitError):
            sp.train_ids(s, f)
        with pytest.raises(sp.SplitError):
            sp.validation_ids(s, f)
    assert len(sp.holdout_ids(s, final_evaluation=True)) == 3
    assert len(sp.holdout_ids(s, final_evaluation=True, unique=False)) == 6


def test_summary_counts(samples, fields):
    t = sp.summarise_splits(sp.build_splits(samples, fields))
    h = t[t["part"] == sp.HOLDOUT]
    assert h["files"].sum() == 6 and h["unique_images"].sum() == 3


def test_committed_split_is_valid():
    s = pd.read_csv(REPO / "docs/splits/splits.csv")
    sp.validate_splits(s)
    inventory = pd.read_csv(REPO / "docs/audit/inventory_samples.csv")
    assert set(s["sample_id"]) == set(inventory["sample_id"])


def test_script_refuses_to_change_a_frozen_split(tmp_path, samples, fields, monkeypatch):
    spec = importlib.util.spec_from_file_location("b", REPO / "scripts/build_splits.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "REPO", tmp_path)
    audit = tmp_path / "docs/audit"
    audit.mkdir(parents=True)
    samples.to_csv(audit / "inventory_samples.csv", index=False)
    pd.DataFrame(fields.items(), columns=["acquisition_id", "field_group"]).to_csv(
        audit / "field_groups.csv", index=False)
    assert m.main() == 0 and m.main() == 0
    path = tmp_path / "docs/splits/splits.csv"
    path.write_text("changed")
    assert m.main() == 1
    assert path.read_text() == "changed"
