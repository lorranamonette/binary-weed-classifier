"""Score a trained model on a manifest and write metrics, a per-image CSV and plots.

    python -m kudzu.classifier.evaluate --weights runs/baseline/best.pt --manifest data/field/manifest.csv --split all
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from kudzu.data.dataset import ImageDataset, build_transforms
from kudzu.data.manifests import read_manifests


def predict_scores(classifier, df, batch_size=32, num_workers=0):
    """Probability of the positive class for every row, plus binary truth."""
    from torch.utils.data import DataLoader

    meta = classifier.meta
    classes = meta["classes"]
    pos_idx = classes.index(meta["positive_class"])
    transform = build_transforms(meta["image_size"], meta["mean"], meta["std"], train=False)
    loader = DataLoader(ImageDataset(df, classes, transform), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers)

    scores, truth = [], []
    for images, labels in loader:
        probs = classifier(images.numpy())
        scores.append(probs[:, pos_idx])
        truth.append(labels.numpy() == pos_idx)
    return np.concatenate(scores), np.concatenate(truth)


def pick_threshold(y, scores, strategy="max_f1", target_precision=0.9):
    """Choose the decision threshold on validation data instead of assuming 0.5."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    # the last precision/recall pair has no threshold attached
    precision, recall = precision[:-1], recall[:-1]

    if strategy == "max_f1":
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        best = int(np.argmax(f1))
    elif strategy == "target_precision":
        ok = np.where(precision >= target_precision)[0]
        if len(ok) == 0:
            print(f"warning: no threshold reaches precision {target_precision}; using the most precise one")
            best = int(np.argmax(precision))
        else:
            best = int(ok[np.argmax(recall[ok])])  # most recall among those precise enough
    else:
        raise ValueError(f"unknown threshold strategy {strategy!r}")
    return float(thresholds[best])


def summarize(y, scores, threshold):
    y = np.asarray(y, dtype=bool)
    pred = np.asarray(scores) >= threshold
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    tn = int(np.sum(~pred & ~y))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    both_classes = y.any() and (~y).any()
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        # threshold-free: these are the numbers to compare models with
        "average_precision": float(average_precision_score(y, scores)) if both_classes else float("nan"),
        "roc_auc": float(roc_auc_score(y, scores)) if both_classes else float("nan"),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def report(df, scores, y, threshold, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"overall": summarize(y, scores, threshold)}

    # Per source: does a model trained on iNaturalist close-ups hold up on
    # your own camera footage? This is the number that matters.
    sources = [s for s in df["source"].unique() if s]
    if len(sources) > 1:
        metrics["by_source"] = {}
        for source in sources:
            mask = (df["source"] == source).to_numpy()
            metrics["by_source"][source] = summarize(y[mask], scores[mask], threshold)

    # Per taxon: for kudzu this is recall, for every other species it's the
    # false positive rate. Tells you which look-alike to collect more of.
    taxa = [t for t in df["taxon"].unique() if t]
    if taxa:
        metrics["flagged_rate_by_taxon"] = {}
        for taxon in sorted(taxa):
            mask = (df["taxon"] == taxon).to_numpy()
            metrics["flagged_rate_by_taxon"][taxon] = {
                "n": int(mask.sum()),
                "flagged_as_positive": float(np.mean(scores[mask] >= threshold)),
            }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Sort by score so the most confident mistakes are easy to find and look at.
    preds = df[["path", "label", "source", "taxon", "group"]].copy()
    preds["score"] = scores
    preds["predicted_positive"] = scores >= threshold
    preds.sort_values("score", ascending=False).to_csv(out_dir / "predictions.csv", index=False)

    save_plots(y, scores, threshold, out_dir / "pr_and_scores.png")
    return metrics


def save_plots(y, scores, threshold, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_pr, ax_hist) = plt.subplots(1, 2, figsize=(11, 4.5))

    if y.any() and (~y).any():
        precision, recall, _ = precision_recall_curve(y, scores)
        ax_pr.plot(recall, precision)
        point = summarize(y, scores, threshold)
        ax_pr.scatter([point["recall"]], [point["precision"]], color="red", zorder=3,
                      label=f"threshold {threshold:.2f}")
        ax_pr.legend()
    ax_pr.set_xlabel("recall")
    ax_pr.set_ylabel("precision")
    ax_pr.set_xlim(0, 1)
    ax_pr.set_ylim(0, 1.02)
    ax_pr.set_title("Precision-recall")

    bins = np.linspace(0, 1, 31)
    ax_hist.hist(scores[~y], bins=bins, alpha=0.6, label="not kudzu")
    ax_hist.hist(scores[y], bins=bins, alpha=0.6, label="kudzu")
    ax_hist.axvline(threshold, color="red", linestyle="--")
    ax_hist.set_xlabel("model score")
    ax_hist.set_ylabel("images")
    ax_hist.set_title("Score distribution by true class")
    ax_hist.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="best.pt from kudzu.classifier.train")
    parser.add_argument("--manifest", nargs="+", required=True)
    parser.add_argument("--split", default="test", help="train, val, test, or all")
    parser.add_argument("--out", default="runs/eval")
    parser.add_argument("--threshold", type=float, help="override the threshold saved with the model")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    from kudzu.classifier.model import TorchClassifier

    classifier = TorchClassifier.load(args.weights, args.device)
    df = read_manifests(args.manifest, classifier.meta["classes"])
    if args.split != "all":
        df = df[df["split"] == args.split].reset_index(drop=True)
    if len(df) == 0:
        raise SystemExit(f"no rows with split={args.split!r}; use --split all for a manifest without splits")

    threshold = args.threshold if args.threshold is not None else classifier.meta["threshold"]
    scores, y = predict_scores(classifier, df)
    metrics = report(df, scores, y, threshold, args.out)
    print(json.dumps(metrics["overall"], indent=2))
    print(f"wrote {args.out}/metrics.json, predictions.csv, pr_and_scores.png")


if __name__ == "__main__":
    main()
