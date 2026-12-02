"""Re-pick the decision threshold for one source in a finished cross-validation, without retraining.

    python -m kudzu.classifier.source_threshold runs/cv_street --source street-near

Each fold's model picked one threshold on its whole validation split. This
scores the validation rows of --source with that fold's saved best.pt, picks a
threshold on them alone (same rule as training, max F1 by default), and
applies it to that fold's test rows of --source. The test rows are never used
to choose anything. Validation scores are cached in <fold>/val_scores.csv.

Writes <cv_dir>/source_threshold_<source>.json with per-fold and pooled
results for the original and the re-picked threshold.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from kudzu.classifier.evaluate import pick_threshold, summarize


def val_scores(fold, device):
    """Positive-class scores for every validation row of a fold, cached."""
    cache = fold / "val_scores.csv"
    if cache.exists():
        return pd.read_csv(cache, keep_default_na=False)
    from kudzu.classifier.evaluate import predict_scores
    from kudzu.classifier.model import TorchClassifier
    from kudzu.data.manifests import read_manifests

    classifier = TorchClassifier.load(fold / "best.pt", device)
    df = read_manifests(fold / "splits.csv", classifier.meta["classes"])
    df = df[df["split"] == "val"].reset_index(drop=True)
    scores, _ = predict_scores(classifier, df)
    out = df[["path", "label", "source", "group"]].assign(score=scores)
    out.to_csv(cache, index=False)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cv_dir")
    parser.add_argument("--source", required=True)
    parser.add_argument("--positive", default="kudzu")
    parser.add_argument("--strategy", default="max_f1")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    rows, pooled = [], {"original": [], "source": []}
    for fold in sorted(p for p in Path(args.cv_dir).glob("fold*") if (p / "best.pt").exists()):
        val = val_scores(fold, args.device)
        val = val[val["source"] == args.source]
        test = pd.read_csv(fold / "test" / "predictions.csv", keep_default_na=False)
        test = test[test["source"] == args.source]
        original = json.loads((fold / "test" / "metrics.json").read_text())["overall"]["threshold"]
        yv = (val["label"] == args.positive).to_numpy()
        yt, st = (test["label"] == args.positive).to_numpy(), test["score"].to_numpy(float)
        if not yv.any():
            print(f"{fold.name}: no {args.positive} in validation rows of {args.source}; skipped")
            continue
        picked = pick_threshold(yv, val["score"].to_numpy(float), args.strategy)
        row = {"fold": fold.name, "val_positives": int(yv.sum()),
               "val_positive_groups": int(val.loc[yv, "group"].nunique()), "test_positives": int(yt.sum())}
        for name, t in (("original", original), ("source", picked)):
            m = summarize(yt, st, t)
            row.update({f"{name}_threshold": t, f"{name}_f1": m["f1"],
                        f"{name}_precision": m["precision"], f"{name}_recall": m["recall"], f"{name}_fp": m["fp"]})
            pooled[name].append((yt, st >= t))
        rows.append(row)

    table = pd.DataFrame(rows)
    result = {"source": args.source, "per_fold": rows, "mean_std": {}, "pooled": {}}
    for name in ("original", "source"):
        f1 = table[f"{name}_f1"]
        result["mean_std"][name] = {"f1_mean": float(f1.mean()), "f1_std": float(f1.std())}
        y = np.concatenate([a for a, _ in pooled[name]])
        pred = np.concatenate([b for _, b in pooled[name]])
        tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
        result["pooled"][name] = {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / (2 * tp + fp + fn),
                                  "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}
    out = Path(args.cv_dir) / f"source_threshold_{args.source}.json"
    out.write_text(json.dumps(result, indent=2))
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    print(json.dumps({k: result[k] for k in ("mean_std", "pooled")}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
