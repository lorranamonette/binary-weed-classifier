"""Results summaries on hand-made run folders with known answers."""
import json

import numpy as np
import pandas as pd

from kudzu.classifier.summarize import binary_metrics, compare_runs, plot_f1_by_source, summarize_cv


def write_fold(fold, rows, threshold=0.5):
    (fold / "test").mkdir(parents=True)
    p = pd.DataFrame(rows, columns=["label", "source", "group", "score"])
    p["path"], p["taxon"] = "x.jpg", ""
    p["predicted_positive"] = p["score"] >= threshold
    p.to_csv(fold / "test" / "predictions.csv", index=False)
    y, s = (p["label"] == "kudzu").to_numpy(), p["score"].to_numpy()
    metrics = {"overall": binary_metrics(y, s, threshold), "by_source": {
        src: binary_metrics(y[m], s[m], threshold) for src in p["source"].unique()
        for m in [(p["source"] == src).to_numpy()]}}
    (fold / "test" / "metrics.json").write_text(json.dumps(metrics))


def test_binary_metrics():
    m = binary_metrics([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1], 0.5)
    assert (m["precision"], m["recall"], m["f1"], m["accuracy"]) == (0.5, 0.5, 0.5, 0.5)
    assert m["roc_auc"] == 0.75


def test_cv_summary_by_source_and_pooled(tmp_path):
    # fold 0 perfect, fold 1 misses every street kudzu
    write_fold(tmp_path / "fold0", [("kudzu", "inat", "a", 0.9), ("other", "inat", "b", 0.1),
                                    ("kudzu", "street-near", "p1", 0.8), ("other", "street-near", "p1", 0.2)])
    write_fold(tmp_path / "fold1", [("kudzu", "inat", "c", 0.9), ("other", "inat", "d", 0.1),
                                    ("kudzu", "street-near", "p2", 0.3), ("other", "street-near", "p2", 0.2)])
    per_fold, across, pooled = summarize_cv(tmp_path)
    assert across.loc["inat", ("f1", "mean")] == 1.0 and across.loc["inat", ("f1", "std")] == 0.0
    assert across.loc["street-near", ("f1", "mean")] == 0.5
    assert np.isclose(across.loc["street-near", ("f1", "std")], np.std([1, 0], ddof=1))
    assert pooled["street-near"]["recall"] == 0.5 and pooled["street-near"]["groups"] == 2
    lo, hi = pooled["street-near"]["f1_95ci"]
    assert 0 <= lo <= pooled["street-near"]["f1"] <= hi <= 1


def test_compare_reads_both_run_formats(tmp_path):
    write_fold(tmp_path / "tuned", [("kudzu", "inat", "a", 0.9), ("other", "inat", "b", 0.2),
                                    ("lookalike", "inat", "c", 0.6)], threshold=0.7)
    mlp = tmp_path / "mlp"
    mlp.mkdir()
    pd.DataFrame({"label": ["kudzu", "other", "lookalike"], "kudzu": [0.4, 0.5, 0.1],
                  "lookalike": [0.3, 0.2, 0.8], "other": [0.3, 0.3, 0.1]}).to_csv(mlp / "predictions.csv", index=False)
    (mlp / "metrics.json").write_text(json.dumps({"threshold": 0.45}))
    table, _, _ = compare_runs([("tuned", tmp_path / "tuned"), ("mlp", mlp)])
    assert table.loc["tuned", "f1"] == 1.0 and table.loc["tuned", "threshold"] == 0.7
    assert table.loc["mlp", "precision"] == 0.0 and table.loc["mlp", "accuracy"] == 1 / 3


def test_compare_by_source_lines_up_mlp_rows_with_splits(tmp_path):
    write_fold(tmp_path / "tuned", [("kudzu", "inat", "a", 0.9), ("other", "street-near", "b", 0.2),
                                    ("kudzu", "street-near", "b", 0.8)], threshold=0.5)
    pd.DataFrame({"path": ["t1", "x", "t2", "t3"], "label": ["kudzu", "other", "other", "kudzu"],
                  "source": ["inat", "inat", "street-near", "street-near"], "split": ["test", "train", "test", "test"]}
                 ).to_csv(tmp_path / "splits.csv", index=False)
    mlp = tmp_path / "mlp"
    mlp.mkdir()
    pd.DataFrame({"label": ["kudzu", "other", "kudzu"], "kudzu": [0.9, 0.6, 0.3],
                  "lookalike": [0.05, 0.2, 0.3], "other": [0.05, 0.2, 0.4]}).to_csv(mlp / "predictions.csv", index=False)
    (mlp / "metrics.json").write_text(json.dumps({"threshold": 0.5}))
    _, by_source, _ = compare_runs([("tuned", tmp_path / "tuned"), ("mlp", mlp)], tmp_path / "splits.csv")
    street = by_source[(by_source.model == "mlp") & (by_source.source == "street-near")].iloc[0]
    assert street["n"] == 2 and street["recall"] == 0.0 and street["specificity"] == 0.0
    assert by_source[(by_source.model == "tuned") & (by_source.source == "street-near")].iloc[0]["f1"] == 1.0
    plot_f1_by_source(by_source, tmp_path)
    assert (tmp_path / "f1_by_source.png").stat().st_size > 0
