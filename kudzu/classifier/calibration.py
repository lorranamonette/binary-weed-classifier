"""Calibration and threshold choice for a trained run, from its saved predictions.

    python -m kudzu.classifier.calibration runs/baseline

Needs <run>/val/predictions.csv and <run>/test/predictions.csv (kudzu.classifier.evaluate
with --split val and --split test). Thresholds are picked on validation and scored on test.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from kudzu.classifier.evaluate import pick_threshold, summarize


def reliability(y, scores, bins=10):
    """Per-bin mean score, observed kudzu rate and count, plus expected calibration error."""
    which = np.minimum((scores * bins).astype(int), bins - 1)
    rows = [(scores[which == b].mean(), y[which == b].mean(), (which == b).sum())
            for b in range(bins) if (which == b).any()]
    confidence, observed, count = map(np.array, zip(*rows))
    ece = float((count / len(y) * np.abs(confidence - observed)).sum())
    return confidence, observed, count, ece


def plot(confidence, observed, ece, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect")
    ax.plot(confidence, observed, marker="o", label=f"model (ECE {ece:.3f})")
    ax.set_xlabel("predicted kudzu probability")
    ax.set_ylabel("fraction that is kudzu")
    ax.set_title("Reliability (test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load(path, positive):
    df = pd.read_csv(path)
    return (df["label"] == positive).to_numpy(), df["score"].to_numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--positive", default="kudzu")
    parser.add_argument("--target-precision", type=float, nargs="+", default=[0.9, 0.95])
    args = parser.parse_args()

    run = Path(args.run)
    y_val, s_val = load(run / "val" / "predictions.csv", args.positive)
    y_test, s_test = load(run / "test" / "predictions.csv", args.positive)

    confidence, observed, count, ece = reliability(y_test, s_test)
    plot(confidence, observed, ece, run / "test" / "reliability.png")
    print(pd.DataFrame({"mean_score": confidence, "observed": observed, "n": count}).round(3).to_string(index=False))
    print(f"ECE {ece:.4f}")

    choices = {"max_f1": pick_threshold(y_val, s_val)}
    for target in args.target_precision:
        choices[f"precision>={target}"] = pick_threshold(y_val, s_val, "target_precision", target)
    keep = ["threshold", "precision", "recall", "f1", "fp", "fn"]
    table = pd.DataFrame({name: {k: summarize(y_test, s_test, t)[k] for k in keep}
                          for name, t in choices.items()}).T
    table.to_csv(run / "test" / "thresholds.csv", index_label="strategy")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
