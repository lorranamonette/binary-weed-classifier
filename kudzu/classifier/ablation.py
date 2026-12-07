"""Ablations: change one thing about the training setup, retrain, and compare on the same test folds.

    python -m kudzu.classifier.ablation --dry-run                      # list the training runs
    python -m kudzu.classifier.ablation augmentation class_weighting   # run two of the ablations
    python -m kudzu.classifier.ablation                                # run all of them
    python -m kudzu.classifier.ablation --report-only                  # rebuild the tables and plots

Each file in kudzu/experiments/ablations/ is one ablation: a base config, and
variants that each list only what they change. One variant is the reference the
others are compared with. Unknown settings are an error, because a typo would
otherwise train the reference twice and report "no effect".

Folds are the same as in kudzu.classifier.crossval. Every fold is a normal
training run in <runs-dir>/<variant settings hash>/fold<k>. Variants with
identical settings share runs, so the reference trains once for all ablations,
and finished folds are skipped, so an interrupted run can be resumed.

Writes to kudzu/experiments/results/:
    fold_metrics.csv      test metrics per variant, fold and image source
    ablation_metrics.csv  mean and std over folds, and the change from the reference, paired by fold
    plots/<ablation>.png  average precision per variant
"""
import argparse
import copy
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

from kudzu.config import load_config
from kudzu.data.manifests import assign_splits, read_manifests

REPO = Path(__file__).resolve().parents[2]
EXPERIMENTS = REPO / "kudzu" / "experiments"
METRICS = ["average_precision", "f1", "roc_auc", "precision", "recall", "specificity"]
NEEDS_POSITIVES = ["average_precision", "f1", "roc_auc", "precision", "recall"]

# Settings default.yaml has no key for. The values here leave train.py's behavior unchanged.
ABLATION_DEFAULTS = {
    "augment": True,           # false: train on the plain evaluation transform
    "trainable_layers": None,  # list of backbone layers that learn; [] = only the output layer; null = all
    "train_sources": None,     # list of sources kept in training and validation; null = all
}


# --- settings ---------------------------------------------------------------

def merge(base, changes, where=""):
    """Copy of base with nested changes applied. Keys that base lacks are an error."""
    out = copy.deepcopy(base)
    for key, value in (changes or {}).items():
        name = f"{where}{key}"
        if key not in out:
            raise ValueError(f"unknown setting {name!r}")
        if isinstance(out[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{name!r} is a section, so it needs settings under it")
            out[key] = merge(out[key], value, f"{name}.")
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_overrides(cfg, overrides):
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like section.key=value, got {item!r}")
        change = yaml.safe_load(raw)
        for part in reversed(key.split(".")):
            change = {part: change}
        cfg = merge(cfg, change)
    return cfg


def load_ablation(path, overrides=()):
    """(reference name, {variant name: full config}). Order: base, settings, --set, variant."""
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    try:
        cfg = load_config(REPO / spec["base"])
        cfg["ablation"] = dict(ABLATION_DEFAULTS)
        cfg = apply_overrides(merge(cfg, spec.get("settings")), overrides)
        variants = {name: merge(cfg, changes) for name, changes in spec["variants"].items()}
    except ValueError as e:
        raise SystemExit(f"{path}: {e}")
    if spec["reference"] not in variants:
        raise SystemExit(f"{path}: reference {spec['reference']!r} is not one of the variants")
    return spec["reference"], variants


def run_dir(cfg, folds, runs_dir):
    """Folder named after every setting that can change the result."""
    key = {k: copy.deepcopy(cfg[k]) for k in ("data", "model", "train", "threshold", "ablation")}
    for speed_only in ("out_dir", "num_workers", "device"):
        key["train"].pop(speed_only, None)
    key["folds"] = folds
    return Path(runs_dir) / hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


# --- training ---------------------------------------------------------------

def fold_splits(cfg, folds, k):
    """All rows with fold k as test and validation carved from the rest, exactly as crossval does."""
    data = cfg["data"]
    missing = [m for m in data["manifests"] if not Path(m).exists()]
    if missing:
        raise SystemExit(f"manifests not found: {missing}\nGet the data with `python -m kudzu.download data`, "
                         "or point at your copy with --set \"data.manifests=[...]\"")
    df = read_manifests(data["manifests"], data["classes"])
    strata = df["taxon"].where(df["taxon"] != "", df["label"])
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=data["seed"])
    _, test = list(splitter.split(df, strata, df["group"]))[k]
    df["split"] = ""
    df.loc[df.index[test], "split"] = "test"
    df = assign_splits(df, data["val_frac"], 0, data["seed"])

    # Filtered after splitting, so the test fold is the same for every variant.
    keep = cfg["ablation"]["train_sources"]
    if keep is not None:
        unknown = sorted(set(keep) - set(df["source"]))
        if unknown:
            raise SystemExit(f"train_sources not in the data: {unknown}; it has {sorted(set(df['source']))}")
        df = df[(df["split"] == "test") | df["source"].isin(keep)]
    return df


def layer_freezer(layers):
    """Replacement for train.py's set_backbone_trainable that only ever unfreezes the given layers."""
    def inside(name):
        return any(name == layer or name.startswith(layer + ".") for layer in layers)

    def set_trainable(model, trainable):
        from torch.nn.modules.batchnorm import _BatchNorm

        params = dict(model.named_parameters())
        unmatched = [layer for layer in layers
                     if not any(n == layer or n.startswith(layer + ".") for n in params)]
        if unmatched:
            raise ValueError(f"trainable_layers not in this backbone: {unmatched}")
        for name, p in params.items():
            p.requires_grad = trainable and inside(name)
        for p in model.get_classifier().parameters():
            p.requires_grad = True
        # BatchNorm statistics change in train mode even without gradients, so a frozen
        # layer isn't frozen unless its BatchNorm ignores model.train().
        for name, module in model.named_modules():
            if isinstance(module, _BatchNorm) and not inside(name):
                module.eval()
                module.train = lambda mode=True, module=module: module
    return set_trainable


def patched_training(options):
    """Swap in the parts of train.py that have no config setting, for one run."""
    from kudzu.classifier import train

    stack = ExitStack()
    if not options["augment"]:
        plain = train.build_transforms
        stack.enter_context(mock.patch.object(
            train, "build_transforms", lambda size, mean, std, train: plain(size, mean, std, train=False)))
    if options["trainable_layers"] is not None:
        stack.enter_context(mock.patch.object(
            train, "set_backbone_trainable", layer_freezer(options["trainable_layers"])))
    return stack


def train_fold(cfg, folds, k, out):
    """Train and test one fold unless it is already done."""
    from kudzu.classifier.train import run

    fold = out / f"fold{k}"
    manifest = fold / "manifest.csv"
    text = fold_splits(cfg, folds, k).to_csv(index=False, lineterminator="\n")
    finished = (fold / "test" / "metrics.json").exists()
    if finished and manifest.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{fold} was trained on different data than the manifests hold now; "
                         "use a new --runs-dir")
    if finished:
        print("already finished")
        return
    fold.mkdir(parents=True, exist_ok=True)
    manifest.write_text(text, encoding="utf-8", newline="\n")

    cfg = copy.deepcopy(cfg)
    cfg["train"]["out_dir"] = str(fold)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    cfg["data"].update(manifests=[str(manifest)], test_frac=0)  # every row already has its split
    with patched_training(cfg["ablation"]):
        run(cfg)


# --- results ----------------------------------------------------------------

def collect(ablations, folds, runs_dir):
    """One row per ablation, variant, finished fold and image source."""
    rows = []
    for ablation, (reference, variants) in ablations.items():
        for variant, cfg in variants.items():
            out = run_dir(cfg, folds, runs_dir)
            for k in range(folds):
                path = out / f"fold{k}" / "test" / "metrics.json"
                if not path.exists():
                    continue
                m = json.loads(path.read_text())
                for source, values in {"all": m["overall"], **m.get("by_source", {})}.items():
                    row = {"ablation": ablation, "variant": variant, "is_reference": variant == reference,
                           "fold": k, "source": source, **values}
                    if not row["positives"]:  # 0 would read as a failure rather than "not defined"
                        row.update(dict.fromkeys(NEEDS_POSITIVES, float("nan")))
                    rows.append({**row, "run": out.name})
    return pd.DataFrame(rows)


def summarize_folds(per_fold):
    """Mean and std over folds, and the change from the reference over the folds both have."""
    rows = []
    for (ablation, source), part in per_fold.groupby(["ablation", "source"], sort=False):
        reference = part[part["is_reference"]].set_index("fold")
        for variant, group in part.groupby("variant", sort=False):
            group = group.set_index("fold")
            shared = group.index.intersection(reference.index)
            is_reference = bool(group["is_reference"].iloc[0])
            row = {"ablation": ablation, "variant": variant, "is_reference": is_reference, "source": source,
                   "folds": len(group), "folds_compared": len(shared)}
            for metric in METRICS:
                row[f"{metric}_mean"], row[f"{metric}_std"] = group[metric].mean(), group[metric].std()
                delta = group.loc[shared, metric] - reference.loc[shared, metric]
                row[f"{metric}_change"] = np.nan if is_reference else delta.mean()
                row[f"{metric}_change_std"] = np.nan if is_reference else delta.std()
            rows.append({**row, "false_alarms": int(group["fp"].sum()),
                         "negatives": int((group["fp"] + group["tn"]).sum())})
    return pd.DataFrame(rows)


def plot_ablation(name, part, path):
    """Average precision per variant, one panel per source: gray dots are folds, the blue one their mean."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#898781", "#e1e0d9"
    part = part.dropna(subset=["average_precision"])
    if part.empty:
        return
    sources = list(part["source"].unique())
    variants = list(part["variant"].unique())
    fig, axes = plt.subplots(1, len(sources), figsize=(1.6 + 3.2 * len(sources), 1.6 + 0.55 * len(variants)),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, source in zip(axes[0], sources):
        for y, variant in enumerate(variants):
            ap = part.loc[(part["source"] == source) & (part["variant"] == variant), "average_precision"]
            if ap.empty:
                continue
            ax.scatter(ap, [y] * len(ap), s=28, color=muted, alpha=0.5, linewidths=0, label="one fold")
            ax.scatter(ap.mean(), y, s=80, color="#2a78d6", edgecolors="white", linewidths=2, zorder=3,
                       label="mean over folds")
            ax.annotate(f"{ap.mean():.3f}", (ap.mean(), y), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=8, color=ink)
        ax.set_title({"all": "All test images", "inat": "Plant photos", "street-near": "Street views near kudzu"}
                     .get(source, source), fontsize=10, color=ink)
        ax.margins(x=0.15)
        ax.locator_params(axis="x", nbins=4)
        ax.grid(axis="x", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=8, colors=ink)
    reference = part.loc[part["is_reference"], "variant"].unique()
    axes[0][0].set_yticks(range(len(variants)),
                          [v + (" (reference)" if v in reference else "") for v in variants])
    axes[0][0].set_ylim(len(variants) - 0.5, -0.6)
    fig.get_layout_engine().set(wspace=0.12)
    fig.suptitle(f"{name.replace('_', ' ').capitalize()}: test average precision (each panel has its own scale)", fontsize=11, color=ink)
    handles, labels = axes[0][0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_results(ablations, folds, runs_dir, results):
    per_fold = collect(ablations, folds, runs_dir)
    if per_fold.empty:
        print("no finished runs yet, so there is nothing to report")
        return
    (results / "plots").mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(results / "fold_metrics.csv", index=False)
    table = summarize_folds(per_fold)
    table.to_csv(results / "ablation_metrics.csv", index=False)
    for name, part in per_fold.groupby("ablation", sort=False):
        plot_ablation(name, part, results / "plots" / f"{name}.png")
    columns = ["ablation", "variant", "source", "folds", "average_precision_mean", "average_precision_std",
               "average_precision_change", "f1_mean", "f1_change", "false_alarms"]
    print("\n" + table[columns].round(3).to_string(index=False))
    print(f"\nwrote {results}")


def main():
    available = {p.stem: p for p in sorted((EXPERIMENTS / "ablations").glob("*.yaml"))}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="ablation", help=f"default: all of {', '.join(available)}")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--run-folds", type=int, nargs="+", metavar="K", help="train only these folds, e.g. 0 1")
    parser.add_argument("--runs-dir", default="runs/ablations", help="where the trained models go")
    parser.add_argument("--results", type=Path, default=EXPERIMENTS / "results")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override a setting in every variant")
    parser.add_argument("--dry-run", action="store_true", help="list the training runs and stop")
    parser.add_argument("--report-only", action="store_true", help="rebuild the results without training")
    args = parser.parse_args()

    unknown = sorted(set(args.names) - set(available))
    if unknown:
        parser.error(f"no such ablation: {unknown}; choose from {list(available)}")
    run_folds = sorted(set(args.run_folds)) if args.run_folds else list(range(args.folds))
    if not set(run_folds) <= set(range(args.folds)):
        parser.error(f"--run-folds must be between 0 and {args.folds - 1}")

    # Results cover every ablation, so running them one at a time doesn't drop the earlier ones.
    ablations = {name: load_ablation(path, args.set) for name, path in available.items()}

    jobs = {}  # run folder -> (config, variants that use it)
    for name in args.names or available:
        for variant, cfg in ablations[name][1].items():
            out = run_dir(cfg, args.folds, args.runs_dir)
            jobs.setdefault(out, (cfg, []))[1].append(f"{name}/{variant}")

    if args.dry_run:
        done = 0
        for out, (_, users) in jobs.items():
            finished = sum((out / f"fold{k}" / "test" / "metrics.json").exists() for k in run_folds)
            done += finished
            print(f"{out.name}  {finished}/{len(run_folds)} folds done  {', '.join(users)}")
        print(f"{len(jobs) * len(run_folds) - done} training runs to do")
        return

    if not args.report_only:
        for k in run_folds:  # fold by fold, so stopping early leaves variants that can be compared
            for out, (cfg, users) in jobs.items():
                print(f"\n=== fold {k}: {', '.join(users)} ===")
                train_fold(cfg, args.folds, k, out)
    write_results(ablations, args.folds, args.runs_dir, args.results)


if __name__ == "__main__":
    main()
