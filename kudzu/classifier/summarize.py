"""Turn finished runs into the tables for a write-up. Reads run folders; trains nothing.

    python -m kudzu.classifier.summarize cv runs/cv_street --out runs/cv_street/summary
    python -m kudzu.classifier.summarize compare fine-tuned=runs/baseline \
        softmax=runs/softmax_numpy mlp=runs/mlp_numpy pixels=runs/mlp_pixels --out runs/compare

cv       mean and standard deviation over folds, overall and per source (iNaturalist,
         street, street-near), plus one pooled score per source: every test prediction
         from every fold together, with a 95% interval from resampling whole groups
         (places), since tiles from one place are not independent.
compare  the same binary metrics for each run, computed from its saved test predictions:
         a fine-tuned run (test/predictions.csv) or a kudzu.mlp run (predictions.csv
         with one column per class). Each run's own validation-picked threshold is used.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

METRICS = ["f1", "average_precision", "roc_auc", "precision", "recall", "specificity", "threshold"]


def binary_metrics(y, scores, threshold):
    y, scores = np.asarray(y, bool), np.asarray(scores, float)
    pred = scores >= threshold
    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    both = y.any() and (~y).any()
    return {
        "n": int(len(y)), "positives": int(y.sum()),
        "accuracy": float((pred == y).mean()),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": float((~pred & ~y).sum() / (~y).sum()) if (~y).any() else float("nan"),
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "average_precision": float(average_precision_score(y, scores)) if both else float("nan"),
        "roc_auc": float(roc_auc_score(y, scores)) if both else float("nan"),
        "threshold": float(threshold),
    }


def group_bootstrap(df, n=1000, seed=0):
    """95% intervals for pooled F1 and AP, resampling groups with replacement."""
    rng = np.random.default_rng(seed)
    groups = df["group"].unique()
    by_group = {g: rows for g, rows in df.groupby("group")}
    f1s, aps = [], []
    for _ in range(n):
        sample = pd.concat([by_group[g] for g in rng.choice(groups, len(groups))])
        y, pred = sample["y"].to_numpy(), sample["predicted_positive"].to_numpy()
        tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
        if y.any() and (~y).any():
            aps.append(average_precision_score(y, sample["score"]))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [float("nan")] * 2
    return {"f1_95ci": ci(f1s), "average_precision_95ci": ci(aps), "groups": int(len(groups)), "resamples": n}


def summarize_cv(cv_dir, positive="kudzu"):
    folds = sorted(p for p in Path(cv_dir).glob("fold*") if (p / "test" / "metrics.json").exists())
    if not folds:
        raise SystemExit(f"no finished folds (fold*/test/metrics.json) in {cv_dir}")
    per_fold, preds = [], []
    for k, fold in enumerate(folds):
        m = json.loads((fold / "test" / "metrics.json").read_text())
        per_fold.append({"fold": k, "source": "all", **m["overall"]})
        for source, sm in m.get("by_source", {}).items():
            per_fold.append({"fold": k, "source": source, **sm})
        p = pd.read_csv(fold / "test" / "predictions.csv", keep_default_na=False)
        p["fold"] = k
        preds.append(p)
    per_fold = pd.DataFrame(per_fold)
    preds = pd.concat(preds, ignore_index=True)
    preds["y"] = preds["label"] == positive
    preds["predicted_positive"] = preds["predicted_positive"].astype(str) == "True"

    across = per_fold.groupby("source")[METRICS].agg(["mean", "std"])  # std with ddof=1
    across[("folds", "")] = per_fold.groupby("source")["fold"].nunique()
    across[("positives_per_fold", "")] = per_fold.groupby("source")["positives"].apply(lambda s: ", ".join(map(str, s)))

    pooled = {}
    for source in ["all", *sorted(s for s in preds["source"].unique() if s)]:
        rows = preds if source == "all" else preds[preds["source"] == source]
        y, pred = rows["y"].to_numpy(), rows["predicted_positive"].to_numpy()
        tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
        both = y.any() and (~y).any()
        pooled[source] = {
            "n": int(len(rows)), "positives": int(y.sum()),
            "f1": float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else 0.0,
            "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
            "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
            # for a source with no kudzu, like the street tiles, this is the number that matters
            "false_alarms": int(fp), "negatives": int((~y).sum()),
            # ranks scores from five different fold models together, so read it next to the per-fold AP
            "average_precision": float(average_precision_score(y, rows["score"])) if both else float("nan"),
            **group_bootstrap(rows),
        }
    return per_fold, across, pooled


def plot_histories(cv_dir, out):
    """Training loss and validation AP per epoch for every fold of a fine-tuned run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_loss, ax_ap) = plt.subplots(1, 2, figsize=(11, 4.2))
    for fold in sorted(Path(cv_dir).glob("fold*")):
        if (fold / "history.csv").exists():
            h = pd.read_csv(fold / "history.csv")
            ax_loss.plot(h["epoch"], h["train_loss"], label=fold.name)
            ax_ap.plot(h["epoch"], h["val_average_precision"], label=fold.name)
    ax_loss.set(xlabel="epoch", ylabel="weighted cross-entropy", title="Training loss", yscale="log")
    ax_ap.set(xlabel="epoch", ylabel="average precision", title="Validation AP (best epoch is kept)")
    ax_ap.legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=150)
    plt.close(fig)


def plot_source_pr(cv_dir, out, positive="kudzu"):
    """One test precision-recall curve per fold, for each source that has kudzu in it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    folds = sorted(Path(cv_dir).glob("fold*/test/predictions.csv"))
    preds = {f.parent.parent.name: pd.read_csv(f, keep_default_na=False) for f in folds}
    sources = sorted({s for p in preds.values() for s in p.loc[p["label"] == positive, "source"] if s})
    for source in sources:
        fig, ax = plt.subplots(figsize=(6, 5))
        for name, p in preds.items():
            p = p[p["source"] == source]
            y, s = (p["label"] == positive).to_numpy(), p["score"].to_numpy(float)
            if y.any() and (~y).any():
                precision, recall, _ = precision_recall_curve(y, s)
                ax.plot(recall, precision, label=f"{name} ({y.sum()} {positive}, AP {average_precision_score(y, s):.2f})")
        ax.set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02),
               title=f"Test precision-recall per fold: {source}")
        ax.legend(loc="lower left")
        fig.tight_layout()
        fig.savefig(out / f"pr_by_fold_{source}.png", dpi=150)
        plt.close(fig)


def load_run(run, positive="kudzu", splits=None):
    """(truth, kudzu score, threshold, source per row or None) for a run's test set.

    A kudzu.mlp run's predictions carry no source, so it is recovered from the
    splits.csv its features were made from (--splits): the feature file keeps
    that file's row order, so its test rows are the predictions in order.
    """
    run = Path(run)
    if (run / "test" / "predictions.csv").exists():  # kudzu.classifier.train
        p = pd.read_csv(run / "test" / "predictions.csv", keep_default_na=False)
        threshold = json.loads((run / "test" / "metrics.json").read_text())["overall"]["threshold"]
        return (p["label"] == positive).to_numpy(), p["score"].to_numpy(float), threshold, p["source"].to_numpy(str)
    p = pd.read_csv(run / "predictions.csv")  # kudzu.mlp: label + one probability column per class
    threshold = json.loads((run / "metrics.json").read_text())["threshold"]
    source = None
    if splits is not None:
        test = pd.read_csv(splits, keep_default_na=False)
        test = test[test["split"] == "test"]
        if len(test) != len(p) or not (test["label"].to_numpy() == p["label"].to_numpy()).all():
            raise SystemExit(f"{run}: test rows do not line up with {splits}; were the features made from it?")
        source = test["source"].to_numpy(str)
    return (p["label"] == positive).to_numpy(), p[positive].to_numpy(float), threshold, source


def compare_runs(runs, splits=None):
    """Overall table, per-source table (empty when sources are unknown), and the curves to plot."""
    rows, by_source, curves = [], [], {}
    for name, run in runs:
        y, s, t, source = load_run(run, splits=splits)
        rows.append({"model": name, **binary_metrics(y, s, t)})
        curves[name] = (y, s, t, source)
        if splits is not None and source is not None:
            for src in sorted(set(source) - {""}):
                m = source == src
                by_source.append({"model": name, "source": src, **binary_metrics(y[m], s[m], t)})
    table = pd.DataFrame(rows).set_index("model")
    sizes = table["n"].unique()
    if len(sizes) > 1:
        print(f"warning: runs were tested on different numbers of images {sorted(sizes)}; not the same split")
    return table, pd.DataFrame(by_source), curves


def plot_compare(curves, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    sources = [None]
    if all(c[3] is not None for c in curves.values()):
        sources += sorted({src for c in curves.values() for src, yy in zip(c[3], c[0]) if yy and src})
    for source in sources:
        fig, ax = plt.subplots(figsize=(6, 5))
        for name, (y, s, t, src) in curves.items():
            if source is not None:
                y, s = y[src == source], s[src == source]
            precision, recall, _ = precision_recall_curve(y, s)
            ax.plot(recall, precision, label=f"{name} (AP {average_precision_score(y, s):.3f})")
            base = y.mean()
        ax.axhline(base, color="gray", linestyle=":", label="always say kudzu")
        where = "" if source is None else f", {source} only"
        ax.set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02), title=f"Test precision-recall{where}")
        ax.legend(loc="lower left" if source is None else "upper right")
        fig.tight_layout()
        fig.savefig(out / ("pr_curves.png" if source is None else f"pr_curves_{source}.png"), dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(1, len(curves), figsize=(3.2 * len(curves), 3.4), squeeze=False)
    for ax, (name, (y, s, t, _)) in zip(axes[0], curves.items()):
        pred = s >= t
        counts = np.array([[(~y & ~pred).sum(), (~y & pred).sum()], [(y & ~pred).sum(), (y & pred).sum()]])
        rates = counts / np.maximum(counts.sum(1, keepdims=True), 1)
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(2, 2):
            ax.text(j, i, counts[i, j], ha="center", va="center", color="white" if rates[i, j] > 0.5 else "black")
        ax.set_xticks([0, 1], ["not", "kudzu"])
        ax.set_yticks([0, 1], ["not", "kudzu"])
        ax.set(xlabel="predicted", ylabel="true", title=f"{name}\nthreshold {t:.2f}")
    fig.tight_layout()
    fig.savefig(out / "confusion_binary.png", dpi=150)
    plt.close(fig)


def plot_f1_by_source(by_source, out, labels=None):
    """Headline chart: F1 per model, one bar per source that has kudzu in it.

    labels maps a source to the name shown in the legend. Colors are the first
    two slots of a palette checked for color-vision deficiency; values are
    printed on every bar so no reading depends on color alone.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    labels = labels or {}
    sources = [s for s in by_source["source"].unique() if by_source.loc[by_source["source"] == s, "positives"].gt(0).all()]
    models = list(dict.fromkeys(by_source["model"]))
    colors = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, fixed order
    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    bar, gap = 0.30, 0.04  # bar height and the surface gap between a model's bars, in axis units

    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.75 * len(models)))
    for j, source in enumerate(sources):
        f1 = by_source[by_source["source"] == source].set_index("model").loc[models, "f1"]
        for i, value in enumerate(f1):
            y = len(models) - 1 - i + (len(sources) - 1) / 2 * (bar + gap) - j * (bar + gap)
            # square at the baseline, 4px-ish rounded at the data end
            ax.add_patch(FancyBboxPatch((0, y - bar / 2), value, bar, boxstyle="round,pad=0,rounding_size=0.008",
                                        mutation_aspect=1 / 0.25, linewidth=0, facecolor=colors[j]))
            ax.add_patch(plt.Rectangle((0, y - bar / 2), min(value, 0.01), bar, linewidth=0, facecolor=colors[j]))
            ax.text(value + 0.012, y, f"{value:.2f}", va="center", ha="left", fontsize=10, color=ink)
        ax.bar(0, 0, color=colors[j], label=labels.get(source, source))  # legend entry only
    ax.set_yticks(range(len(models)), list(reversed(models)), fontsize=10, color=ink)
    ax.set_xlim(0, 1.08)
    ax.set_ylim(-0.6, len(models) - 0.4)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis="x", colors=muted, labelsize=9, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("F1 on the same test images (higher is better)", color=muted, fontsize=9)
    ax.set_title("Kudzu classifier: fine-tuning vs. simpler models", loc="left", color=ink, fontsize=12, pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=len(sources), frameon=False, fontsize=9,
              labelcolor=ink, handlelength=1.0, borderaxespad=0.2)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(out / "f1_by_source.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    cv = sub.add_parser("cv")
    cv.add_argument("cv_dir")
    cv.add_argument("--out")
    cmp = sub.add_parser("compare")
    cmp.add_argument("runs", nargs="+", metavar="NAME=RUN_DIR")
    cmp.add_argument("--out", default="runs/compare")
    cmp.add_argument("--splits", help="splits.csv the kudzu.mlp features were made from; adds a per-source table")
    args = parser.parse_args()

    if args.command == "cv":
        out = Path(args.out or Path(args.cv_dir) / "summary")
        out.mkdir(parents=True, exist_ok=True)
        per_fold, across, pooled = summarize_cv(args.cv_dir)
        per_fold.to_csv(out / "per_fold.csv", index=False)
        across.to_csv(out / "across_folds.csv")
        (out / "pooled.json").write_text(json.dumps(pooled, indent=2))
        plot_histories(args.cv_dir, out)
        plot_source_pr(args.cv_dir, out)
        pd.set_option("display.width", 200)
        print("mean and std over folds:\n", across.round(4).to_string())
        print("\npooled over folds (95% interval from resampling groups):\n", json.dumps(pooled, indent=2))
    else:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        runs = [item.split("=", 1) if "=" in item else (Path(item).name, item) for item in args.runs]
        table, by_source, curves = compare_runs(runs, args.splits)
        table.to_csv(out / "compare.csv")
        plot_compare(curves, out)
        cols = ["n", "positives", "accuracy", "f1", "average_precision", "roc_auc", "threshold"]
        print(table[cols].round(4).to_string())
        if len(by_source):
            by_source.to_csv(out / "compare_by_source.csv", index=False)
            plot_f1_by_source(by_source, out, {"inat": "Plant photos (iNaturalist)",
                                               "street-near": "Street views near kudzu"})
            print("\nby source:\n", by_source.set_index(["source", "model"])[cols].round(4).to_string())


if __name__ == "__main__":
    main()
