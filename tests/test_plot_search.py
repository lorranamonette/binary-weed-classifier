"""Hyperparameter-search charts on hand-made cross-validation folders."""
import json

import pandas as pd

from kudzu.classifier.plot_search import load, main


def write_fold(fold, val_ap, inat_f1, street_f1, epochs=4):
    (fold / "test").mkdir(parents=True)
    pd.DataFrame({"epoch": range(1, epochs + 1), "train_loss": 1.0,
                  "val_average_precision": [0.2] + [val_ap - 0.01 * (epochs - e) for e in range(2, epochs + 1)],
                  "val_f1_at_0.5": 0.5}).to_csv(fold / "history.csv", index=False)
    (fold / "test" / "metrics.json").write_text(json.dumps(
        {"overall": {}, "by_source": {"inat": {"f1": inat_f1}, "street-near": {"f1": street_f1}}}))


def test_load_takes_best_epoch_and_skips_unfinished_folds(tmp_path):
    write_fold(tmp_path / "lr1e-4" / "fold0", 0.9, 0.8, 0.5)
    write_fold(tmp_path / "lr1e-4" / "fold1", 0.7, 0.6, 0.3)
    (tmp_path / "lr1e-4" / "fold2").mkdir()  # still training: no metrics yet
    df, curves = load(tmp_path, {"1e-4": "lr1e-4"})
    assert sorted(df["fold"]) == [0, 1]
    assert df.set_index("fold").loc[0, "val_ap"] == 0.9  # the best epoch, which is the last here
    assert len(curves) == 8


def test_main_writes_three_charts(tmp_path, monkeypatch):
    for folder, ap in [("lr1e-4", 0.90), ("lr3e-4", 0.93), ("lr1e-3", 0.88),
                       ("lr3e-4_wd0.01", 0.92), ("lr3e-4_wd0.1", 0.91)]:
        for k in range(2):
            write_fold(tmp_path / "cv" / folder / f"fold{k}", ap + 0.01 * k, ap, ap - 0.2)
    monkeypatch.setattr("sys.argv", ["plot_search", "--root", str(tmp_path / "cv"), "--out", str(tmp_path / "out")])
    main()
    for name in ["lr_search_folds.png", "lr_search_curves.png", "wd_search_folds.png"]:
        assert (tmp_path / "out" / name).stat().st_size > 0
    wd = pd.read_csv(tmp_path / "out" / "wd_search_folds.csv", dtype={"setting": str})
    assert set(wd["setting"]) == {"0.01", "0.05", "0.1"}
