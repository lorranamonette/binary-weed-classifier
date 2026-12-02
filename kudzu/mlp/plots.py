"""Plots for runs written by kudzu.mlp.numpy_mlp / torch_mlp, plus a PCA view of a features file.

    python -m kudzu.mlp.plots runs/mlp_numpy runs/softmax_numpy runs/mlp_pixels --features data/features/effnet.npz --out runs/plots
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def curves(history, name, path):
    fig, ax = plt.subplots()
    ax.plot(history["epoch"], history["train_loss"], label="train")
    ax.plot(history["epoch"], history["val_loss"], label="validation")
    # training keeps the weights from this epoch
    best = history["epoch"][history["val_loss"].idxmin()]
    ax.axvline(best, color="gray", linestyle="--", label=f"lowest val loss (epoch {best})")
    ax.set(xlabel="epoch", ylabel="cross-entropy loss", title=f"Loss curves: {name}")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion(predictions, name, path):
    classes = list(predictions.columns[1:])
    true = predictions["label"].map(classes.index)
    pred = predictions[classes].to_numpy().argmax(1)
    counts = confusion_matrix(true, pred, labels=range(len(classes)))
    fig, ax = plt.subplots()
    rates = counts / counts.sum(1, keepdims=True)
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i, j in np.ndindex(counts.shape):
        ax.text(j, i, counts[i, j], ha="center", va="center", color="white" if rates[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set(xlabel="predicted", ylabel="true", title=f"Test confusion matrix: {name}")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compare(metrics, path):
    names = ["accuracy", "average_precision", "f1"]
    width = 0.8 / len(metrics)
    fig, ax = plt.subplots(layout="constrained")
    for i, (run, m) in enumerate(metrics.items()):
        bars = ax.bar(np.arange(len(names)) + i * width, [m[k] for k in names], width, label=run)
        ax.bar_label(bars, fmt="%.2f", label_type="center")
    ax.set_xticks(np.arange(len(names)) + 0.4 - width / 2, names)
    ax.set(ylim=(0, 1), title="Test metrics by run")
    # below the axes, since good runs fill the bars up to the top
    fig.legend(loc="outside lower center", ncols=len(metrics))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pca(features, path):
    d = np.load(features)
    X = (d["X"] - d["X"].mean(0)) / np.maximum(d["X"].std(0), 1e-8)
    # the right singular vectors of the centered data are the principal directions
    _, s, Vt = np.linalg.svd(X, full_matrices=False)
    Z = X @ Vt[:2].T
    explained = s ** 2 / (s ** 2).sum()
    fig, ax = plt.subplots()
    for k, c in enumerate(d["classes"]):
        ax.scatter(*Z[d["y"] == k].T, s=6, alpha=0.5, label=c)
    ax.set(xlabel=f"PC1 ({explained[0]:.0%} of variance)", ylabel=f"PC2 ({explained[1]:.0%} of variance)",
           title=f"First two principal components: {Path(features).name}")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="run folders from numpy_mlp or torch_mlp")
    parser.add_argument("--features", help=".npz to draw the PCA scatter for")
    parser.add_argument("--out", default="runs/plots")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [Path(r) for r in args.runs]
    for run in runs:
        if (run / "history.csv").exists():
            curves(pd.read_csv(run / "history.csv"), run.name, out / f"curves_{run.name}.png")
        if (run / "predictions.csv").exists():
            confusion(pd.read_csv(run / "predictions.csv"), run.name, out / f"confusion_{run.name}.png")
    compare({run.name: json.loads((run / "metrics.json").read_text()) for run in runs}, out / "compare.png")
    if args.features:
        pca(args.features, out / "pca.png")


if __name__ == "__main__":
    main()
