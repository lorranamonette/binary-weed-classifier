import pandas as pd
import pytest
from PIL import Image

from kudzu.data.manifests import assign_splits, manifest_from_folder, read_manifests

CLASSES = ["kudzu", "lookalike", "other"]


def fake_manifest(n_groups=40, per_group=5):
    rows = []
    for g in range(n_groups):
        label = CLASSES[g % 3]
        for i in range(per_group):
            rows.append({"path": f"{g}_{i}.jpg", "label": label, "group": f"g{g}",
                         "source": "", "taxon": "", "split": ""})
    return pd.DataFrame(rows)


def test_no_group_is_split_across_train_val_test():
    df = assign_splits(fake_manifest(), val_frac=0.15, test_frac=0.15, seed=0)
    assert set(df["split"]) == {"train", "val", "test"}
    assert (df.groupby("group")["split"].nunique() == 1).all()
    # every split should still contain every class
    assert (pd.crosstab(df["split"], df["label"]) > 0).all().all()


def test_preassigned_splits_are_kept():
    df = fake_manifest()
    df.loc[df["group"].isin(["g0", "g1", "g2"]), "split"] = "test"
    out = assign_splits(df, 0.15, 0.15, seed=0)
    assert (out.loc[out["group"].isin(["g0", "g1", "g2"]), "split"] == "test").all()


def test_too_few_groups_is_a_clear_error():
    with pytest.raises(ValueError, match="groups"):
        assign_splits(fake_manifest(n_groups=3), 0.15, 0.15, seed=0)


def test_folder_manifest_round_trip(tmp_path):
    for label, group in [("kudzu", "walk_01"), ("other", "walk_01"), ("other", None)]:
        folder = tmp_path / "field" / label / (group or "")
        folder.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8)).save(folder / f"{label}_{group}.jpg")

    out_csv = tmp_path / "manifests" / "field.csv"
    df = manifest_from_folder(tmp_path / "field", out_csv, source="field")
    out_csv.parent.mkdir()
    df.to_csv(out_csv, index=False)

    # same subfolder name under different labels -> same group
    assert df.loc[df["label"] == "kudzu", "group"].iloc[0] == "field/walk_01"
    assert (df["group"] == "field/walk_01").sum() == 2

    loaded = read_manifests(out_csv, CLASSES)
    assert all(Image.open(p).size == (8, 8) for p in loaded["path"])


def test_unknown_label_is_rejected(tmp_path):
    csv = tmp_path / "m.csv"
    pd.DataFrame([{"path": "a.jpg", "label": "kudzoo"}]).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="kudzoo"):
        read_manifests(csv, CLASSES)


def test_manifests_with_and_without_optional_columns_mix(tmp_path):
    pd.DataFrame([{"path": "a.jpg", "label": "kudzu"}]).to_csv(tmp_path / "plain.csv", index=False)
    pd.DataFrame([{"path": "b.jpg", "label": "other", "split": "test"}]).to_csv(tmp_path / "split.csv", index=False)
    loaded = read_manifests([tmp_path / "plain.csv", tmp_path / "split.csv"], CLASSES)
    assert list(loaded["split"]) == ["", "test"]
