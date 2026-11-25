"""K-fold cross-validation: train once per fold, each time testing on a different set of groups.

    python -m kudzu.classifier.crossval --out runs/cv --folds 5

Each fold is a normal training run in <out>/fold<k>; <out>/cv.csv has the test metrics per fold.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from kudzu.classifier.train import run
from kudzu.config import load_config
from kudzu.data.manifests import read_manifests

METRICS = ["average_precision", "roc_auc", "precision", "recall", "f1"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", default="runs/cv")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    out = Path(args.out)
    df = read_manifests(cfg["data"]["manifests"], cfg["data"]["classes"])
    # stratify by species where known, so the folds don't depend on how species are grouped into classes
    strata = df["taxon"].where(df["taxon"] != "", df["label"])
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=cfg["data"]["seed"])

    rows = []
    for k, (_, test) in enumerate(splitter.split(df, strata, df["group"])):
        fold = out / f"fold{k}"
        fold.mkdir(parents=True, exist_ok=True)
        df["split"] = ""
        df.loc[df.index[test], "split"] = "test"
        df.to_csv(fold / "manifest.csv", index=False)

        # test_frac 0: the test fold is already marked, so train only carves validation out of the rest
        cfg["data"].update(manifests=[str(fold / "manifest.csv")], test_frac=0)
        cfg["train"]["out_dir"] = str(fold)
        metrics = fold / "test" / "metrics.json"
        if not metrics.exists():  # a finished fold is kept, so an interrupted run can resume
            print(f"\n=== fold {k} ===")
            run(cfg)
        rows.append(json.loads(metrics.read_text())["overall"])

    table = pd.DataFrame(rows).rename_axis("fold")
    table.to_csv(out / "cv.csv")
    print("\n", table[METRICS].agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
