"""Charts for a hyperparameter search made of one cross-validation per setting.

    python -m kudzu.classifier.plot_search --root runs/hp_cv --out docs/results

Reads <root>/<run>/fold<k>/history.csv and test/metrics.json for the runs named
below and writes three charts plus the per-fold numbers behind them:
lr_search_folds.png, lr_search_curves.png and wd_search_folds.png.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

# setting shown on the chart -> cross-validation folder under --root
LR_RUNS = {"1e-4": "lr1e-4", "3e-4": "lr3e-4", "1e-3": "lr1e-3"}
WD_RUNS = {"0.01": "lr3e-4_wd0.01", "0.05": "lr3e-4", "0.1": "lr3e-4_wd0.1"}
LR_DEFAULT, WD_DEFAULT = "3e-4", "0.05"

COLORS = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, fixed order
INK, MUTED, GRID, DOT = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
PANELS = [("val_ap", "Validation AP\n(used to pick the winner)"),
          ("inat_f1", "Test F1, plant photos\n(iNaturalist)"),
          ("street_f1", "Test F1, street views\nnear kudzu")]


def load(root, runs):
    """One row per (setting, fold) with the best validation AP and the test F1 per source,
    plus every fold's per-epoch history."""
    rows, curves = [], []
    for setting, folder in runs.items():
        for fold in sorted((Path(root) / folder).glob("fold*")):
            metrics = fold / "test" / "metrics.json"
            if not metrics.exists():
                continue
            history = pd.read_csv(fold / "history.csv")
            by_source = json.loads(metrics.read_text())["by_source"]
            rows.append({"setting": setting, "fold": int(fold.name[4:]),
                         "val_ap": history["val_average_precision"].max(),
                         "inat_f1": by_source["inat"]["f1"], "street_f1": by_source["street-near"]["f1"]})
            curves.append(history.assign(setting=setting, fold=int(fold.name[4:])))
    return pd.DataFrame(rows), pd.concat(curves) if curves else pd.DataFrame()


def _style(ax):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=10, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_folds(df, settings, default, title, axis_label, path):
    """Three panels, one per score. Gray dots are folds; the colored bar is the mean."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    for ax, (col, panel_title) in zip(axes, PANELS):
        for i, setting in enumerate(settings):
            vals = df.loc[df["setting"] == setting, col]
            ax.scatter([i] * len(vals), vals, s=36, color=DOT, edgecolor="white", linewidth=1.5, zorder=3)
            ax.hlines(vals.mean(), i - 0.2, i + 0.2, color=COLORS[i], linewidth=3, zorder=4)
            ax.text(i + 0.24, vals.mean(), f"{vals.mean():.3f}\n± {vals.std():.3f}",
                    va="center", ha="left", fontsize=9, color=INK)
        ax.set_xticks(range(len(settings)), [f"{s}\n(default)" if s == default else s for s in settings],
                      fontsize=10, color=INK)
        ax.set_xlim(-0.5, len(settings) - 0.1)
        ax.set_title(panel_title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel(axis_label, color=MUTED, fontsize=9)
        _style(ax)
    axes[0].set_ylabel("score (higher is better)", color=MUTED, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.015, "Dots: one per fold. Bar and label: mean ± standard deviation over the folds. "
             "The winner is chosen by validation AP only; test scores are reported, never used to choose.",
             fontsize=8.5, color=MUTED)
    fig.patch.set_facecolor("white")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_curves(curves, settings, default, path):
    """Validation AP per epoch, mean over folds, one line per setting, labeled at the right end."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mean = curves.groupby(["setting", "epoch"])["val_average_precision"].mean().unstack(0)[settings]
    first = mean.loc[1]  # epoch 1 trains only the new layer; its low scores would squash the rest
    mean = mean.loc[2:]
    last = mean.index[-1]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, setting in enumerate(settings):
        ax.plot(mean.index, mean[setting], color=COLORS[i], linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.2)
    placed = []
    for setting, y in mean.iloc[-1].sort_values().items():
        y = max(y, placed[-1] + 0.022) if placed else y  # nudge labels apart
        placed.append(y)
        color = COLORS[settings.index(setting)]
        ax.plot([last + 0.15, last + 0.45], [mean[setting].iloc[-1], y], color=color, linewidth=1)
        ax.text(last + 0.6, y, f"lr {setting}" + (" (default)" if setting == default else ""),
                va="center", fontsize=10, color=INK)
    ax.set_xlim(1.6, last + 3.2)
    ax.set_ylim(0.6, 1.0)
    ax.set_xticks(range(2, last + 1))
    ax.set_xlabel("epoch", color=MUTED, fontsize=9)
    ax.set_ylabel("validation AP, mean over folds", color=MUTED, fontsize=9)
    ax.set_title("How each learning rate trains", loc="left", fontsize=13, color=INK)
    fig.text(0.01, 0.015, f"Epoch 1 not shown: only the new output layer trains, and validation AP is "
             f"{first.min():.2f}–{first.max():.2f}. Each run keeps its best epoch, not the last one.",
             fontsize=8.5, color=MUTED)
    _style(ax)
    fig.patch.set_facecolor("white")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="runs/hp_cv")
    parser.add_argument("--out", default="docs/results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lr, curves = load(args.root, LR_RUNS)
    lr.to_csv(out / "lr_search_folds.csv", index=False)
    plot_folds(lr, list(LR_RUNS), LR_DEFAULT, "Learning-rate search: 5-fold cross-validation per setting",
               "learning rate", out / "lr_search_folds.png")
    plot_curves(curves, list(LR_RUNS), LR_DEFAULT, out / "lr_search_curves.png")

    wd, _ = load(args.root, WD_RUNS)
    wd.to_csv(out / "wd_search_folds.csv", index=False)
    plot_folds(wd, list(WD_RUNS), WD_DEFAULT,
               "Weight-decay search at learning rate 3e-4: 5-fold cross-validation per setting",
               "weight decay", out / "wd_search_folds.png")

    for name, df, order in (("learning rate", lr, LR_RUNS), ("weight decay", wd, WD_RUNS)):
        table = df.groupby("setting")[["val_ap", "inat_f1", "street_f1"]].agg(["mean", "std"]).loc[list(order)]
        print(f"{name}, mean and std over folds:\n{table.round(3).to_string()}\n")


if __name__ == "__main__":
    main()
