"""Manifests and train/val/test splits.

A manifest is a CSV with one row per image:
    path   - image path, relative to the manifest's own folder
    label  - class name (must be listed in config data.classes)
    group  - images that must land in the same split: same plant, same site,
             same photographer, same video. Optional, but without it
             near-duplicate photos leak between train and test and the test
             score lies to you.
    source - optional tag like "inat" or "field", used to break down metrics
    taxon  - optional species name, used to see which look-alikes fool the model
    split  - optional; rows that already say train/val/test are left alone
"""
import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from kudzu.data.images import IMAGE_EXTS

OPTIONAL_COLUMNS = ("group", "source", "taxon", "split")


def read_manifests(paths, classes):
    if isinstance(paths, (str, Path)):
        paths = [paths]

    frames = []
    for manifest in paths:
        manifest = Path(manifest)
        df = pd.read_csv(manifest, dtype=str, keep_default_na=False)
        missing = {"path", "label"} - set(df.columns)
        if missing:
            raise ValueError(f"{manifest} is missing columns: {sorted(missing)}")
        # Joining with an absolute path keeps the absolute path, so a
        # splits.csv written by a training run can be read back as a manifest.
        df["path"] = [str((manifest.parent / p).resolve()) for p in df["path"]]
        # per file, so mixing manifests with and without a column leaves no NaN after concat
        for col in OPTIONAL_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    unknown = sorted(set(df["label"]) - set(classes))
    if unknown:
        raise ValueError(f"labels not listed in data.classes: {unknown}")

    no_group = df["group"] == ""
    if no_group.any():
        print(f"warning: {no_group.sum()} rows have no group, so each of those "
              "images is its own group (near-duplicates can leak across splits)")
        df.loc[no_group, "group"] = df.loc[no_group, "path"]
    return df


def assign_splits(df, val_frac, test_frac, seed):
    """Fill in empty split cells by group, keeping class ratios roughly even."""
    df = df.copy()
    if (df["split"] == "").sum() == 0:
        return df

    test_rows = _hold_out(df[df["split"] == ""], test_frac, seed)
    df.loc[test_rows, "split"] = "test"

    # val_frac is a fraction of the whole set, so rescale it for what's left
    val_rows = _hold_out(df[df["split"] == ""], val_frac / (1 - test_frac), seed + 1)
    df.loc[val_rows, "split"] = "val"
    df.loc[df["split"] == "", "split"] = "train"

    # Only possible when some rows came with a split already and share a
    # group with rows that didn't.
    train_groups = set(df.loc[df["split"] == "train", "group"])
    other_groups = set(df.loc[df["split"] != "train", "group"])
    leaked = train_groups & other_groups
    if leaked:
        print(f"warning: {len(leaked)} groups appear in train and in val/test, "
              f"e.g. {sorted(leaked)[:3]}")
    return df


def _hold_out(rows, frac, seed):
    if frac <= 0 or len(rows) == 0:
        return []
    n_splits = max(2, round(1 / frac))
    n_groups = rows["group"].nunique()
    if n_groups < n_splits:
        raise ValueError(f"only {n_groups} groups, need at least {n_splits} to hold out {frac:.0%}")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, held = next(splitter.split(rows, rows["label"], rows["group"]))
    return rows.index[held]


def manifest_from_folder(root, out_csv, source=""):
    """Manifest rows for root/<label>/[<group>/]image.jpg, with paths relative to out_csv.

    A subfolder under the label folder becomes the group, and the same
    subfolder name under different labels is the same group on purpose:
    kudzu/site_03 and other/site_03 came from the same place, so they belong
    in the same split. Loose files are each their own group.
    """
    root, out_csv = Path(root), Path(out_csv)
    tag = source or root.name
    rows = []
    for label_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for img in sorted(label_dir.rglob("*")):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            rel = img.relative_to(label_dir)
            group = rel.parts[0] if len(rel.parts) > 1 else img.stem
            rows.append({
                "path": Path(os.path.relpath(img, out_csv.parent)).as_posix(),
                "label": label_dir.name,
                "group": f"{tag}/{group}",
                "source": source,
            })
    return pd.DataFrame(rows, columns=["path", "label", "group", "source"])
