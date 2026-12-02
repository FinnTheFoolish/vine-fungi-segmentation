"""The fixed grouped split. See docs/decisions.md for how it was chosen."""

import pandas as pd

from vinefungi.data.inventory import THUMBNAIL_SUBSETS

HOLDOUT, TRAIN_ONLY = "holdout", "train_only"
FOLDS = ("fold_1", "fold_2", "fold_3", "fold_4", "fold_5")
PART_OF_ACQUISITION = {
    **dict.fromkeys(("M2_4", "M2_8", "M2_9"), HOLDOUT),
    **dict.fromkeys(("M1_1", "M1_2", "M1_3", "M1_4", "M1_5"), "fold_1"),
    "M2_3": "fold_2",
    **dict.fromkeys(("M2_2", "M2_5"), "fold_3"),
    **dict.fromkeys(("M2_6", "M2_7", "M2_10"), "fold_4"),
    **dict.fromkeys(("M2_1", "M2_11"), "fold_5"),
}
SPLIT_COLUMNS = ["sample_id", "subset", "part", "field_group", "group_id",
                 "dup_group", "is_representative"]


class SplitError(Exception):
    """The split would leak, or leaves samples unassigned."""


def build_splits(samples: pd.DataFrame, fields: dict[str, str]) -> pd.DataFrame:
    """Assign every sample a part; originals follow their tiles.

    is_representative marks one file per duplicate group among thumbnails, for the
    headline score that counts each unique image once.
    """
    out = samples[["sample_id", "subset", "group_id", "dup_group"]].copy()
    synthetic = samples["subset"] == "synthetic"
    acq = samples["acquisition_id"]
    out["part"] = acq.map(PART_OF_ACQUISITION).where(~synthetic, TRAIN_ONLY)
    out["field_group"] = acq.map(fields).where(~synthetic, samples["group_id"])
    out = out.sort_values("sample_id", ignore_index=True)
    thumb = out["subset"].isin(THUMBNAIL_SUBSETS)
    out["is_representative"] = thumb & ~out["dup_group"].where(
        thumb, "original:" + out["sample_id"]).duplicated()
    out = out[SPLIT_COLUMNS]
    validate_splits(out)
    return out


def validate_splits(splits: pd.DataFrame) -> None:
    """Raise SplitError unless the split is complete and leak-free."""
    if splits["sample_id"].duplicated().any():
        raise SplitError("a sample is assigned twice")
    missing = splits[splits[["part", "field_group"]].isna().any(axis=1)]
    if len(missing):
        raise SplitError(f"unassigned: {list(missing['sample_id'])[:5]}")
    unknown = set(splits["part"]) - {HOLDOUT, TRAIN_ONLY, *FOLDS}
    if unknown:
        raise SplitError(f"unknown parts: {sorted(unknown)}")
    for column in ("field_group", "group_id", "dup_group"):
        n = splits.groupby(column)["part"].nunique()
        if (n > 1).any():
            raise SplitError(f"{column} crosses parts: {list(n[n > 1].index)[:5]}")
    wrong = (splits["subset"] == "synthetic") != (splits["part"] == TRAIN_ONLY)
    if wrong.any():
        raise SplitError("synthetic samples must be exactly the train-only part")


def _check_fold(fold: str) -> None:
    if fold not in FOLDS:
        raise SplitError(f"not a validation fold: {fold!r}")


def train_ids(splits: pd.DataFrame, fold: str) -> list[str]:
    """Training thumbnails for a fold: other folds plus synthetic, no hold-out."""
    _check_fold(fold)
    parts = {TRAIN_ONLY, *FOLDS} - {fold}
    s = splits[splits["part"].isin(parts) & splits["subset"].isin(THUMBNAIL_SUBSETS)]
    return list(s["sample_id"])


def validation_ids(splits: pd.DataFrame, fold: str, unique: bool = True) -> list[str]:
    """Validation thumbnails for a fold; unique keeps one file per image."""
    _check_fold(fold)
    s = splits[(splits["part"] == fold) & splits["subset"].isin(THUMBNAIL_SUBSETS)]
    return list((s[s["is_representative"]] if unique else s)["sample_id"])


def holdout_ids(splits: pd.DataFrame, *, final_evaluation: bool = False,
                unique: bool = True) -> list[str]:
    """Hold-out thumbnails. Milestone 7 only: must be requested explicitly."""
    if not final_evaluation:
        raise SplitError("the hold-out is reserved for the final evaluation")
    s = splits[(splits["part"] == HOLDOUT) & splits["subset"].isin(THUMBNAIL_SUBSETS)]
    return list((s[s["is_representative"]] if unique else s)["sample_id"])


def summarise_splits(splits: pd.DataFrame) -> pd.DataFrame:
    """Files and unique images per part and subset (an image is counted once)."""
    g = splits[splits["subset"].isin(THUMBNAIL_SUBSETS)].groupby(["part", "subset"])
    return g.agg(files=("sample_id", "size"),
                 unique_images=("is_representative", "sum")).reset_index()
