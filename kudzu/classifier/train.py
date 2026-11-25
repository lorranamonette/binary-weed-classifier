"""Fine-tune a pretrained backbone to classify image crops as kudzu or not.

    python -m kudzu.classifier.train --config configs/default.yaml
    python -m kudzu.classifier.train --set train.epochs=3 model.backbone=mobilenetv3_large_100

Writes to train.out_dir: best.pt (weights + threshold), splits.csv,
history.csv, and test/ (metrics.json, predictions.csv, pr_and_scores.png).
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from kudzu.config import load_config
from kudzu.data.dataset import ImageDataset, build_transforms
from kudzu.data.manifests import assign_splits, read_manifests
from kudzu.classifier.evaluate import pick_threshold, predict_scores, report, summarize
from kudzu.classifier.model import (TorchClassifier, build_model, load_checkpoint, norm_stats,
                         resolve_device, save_checkpoint, set_backbone_trainable)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(df, classes):
    # Weight the loss by inverse class frequency instead of throwing images
    # away to balance the classes (which is what the old script did).
    counts = df["label"].value_counts()
    missing = [c for c in classes if counts.get(c, 0) == 0]
    if missing:
        raise ValueError(f"no training images for: {missing}")
    weights = [len(df) / (len(classes) * counts[c]) for c in classes]
    return torch.tensor(weights, dtype=torch.float32)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, seen = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        seen += len(labels)
    return total_loss / max(seen, 1)


def run(cfg):
    data_cfg, model_cfg, train_cfg = cfg["data"], cfg["model"], cfg["train"]
    classes = data_cfg["classes"]
    seed_everything(data_cfg["seed"])
    out_dir = Path(train_cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df = read_manifests(data_cfg["manifests"], classes)
    df = assign_splits(df, data_cfg["val_frac"], data_cfg["test_frac"], data_cfg["seed"])
    df.to_csv(out_dir / "splits.csv", index=False)
    print(pd.crosstab(df["split"], df["label"]), "\n")

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if not (val_df["label"] == data_cfg["positive_class"]).any():
        raise ValueError("validation split has no positive examples; can't pick a threshold")

    device = resolve_device(train_cfg["device"])
    model = build_model(model_cfg["backbone"], len(classes), model_cfg["pretrained"]).to(device)
    mean, std = norm_stats(model)
    size = model_cfg["image_size"]
    meta = {
        "backbone": model_cfg["backbone"],
        "classes": classes,
        "positive_class": data_cfg["positive_class"],
        "image_size": size,
        "mean": mean,
        "std": std,
        "threshold": 0.5,  # replaced after training
    }

    train_loader = DataLoader(
        ImageDataset(train_df, classes, build_transforms(size, mean, std, train=True)),
        batch_size=train_cfg["batch_size"], shuffle=True,
        num_workers=train_cfg["num_workers"],
        drop_last=True,  # a batch of 1 breaks BatchNorm
    )
    weights = class_weights(train_df, classes).to(device) if train_cfg["class_weighting"] else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                                  weight_decay=train_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"])
    classifier = TorchClassifier(model, meta, device)

    print(f"training {model_cfg['backbone']} on {device}: "
          f"{len(train_df)} train / {len(val_df)} val / {len(test_df)} test images")
    best_ap, history = -1.0, []
    for epoch in range(1, train_cfg["epochs"] + 1):
        # First few epochs: only the new head learns, so its random initial
        # gradients don't scramble the pretrained features.
        set_backbone_trainable(model, epoch > train_cfg["freeze_backbone_epochs"])
        start = time.time()
        loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()

        scores, y = predict_scores(classifier, val_df, train_cfg["batch_size"], train_cfg["num_workers"])
        val = summarize(y, scores, 0.5)
        history.append({"epoch": epoch, "train_loss": loss,
                        "val_average_precision": val["average_precision"], "val_f1_at_0.5": val["f1"]})
        print(f"epoch {epoch:2d}  loss {loss:.4f}  val AP {val['average_precision']:.4f}  "
              f"val F1@0.5 {val['f1']:.4f}  ({time.time() - start:.0f}s)")

        # Keep the epoch with the best validation average precision. It
        # doesn't depend on a threshold, unlike accuracy or F1.
        if val["average_precision"] > best_ap:
            best_ap = val["average_precision"]
            save_checkpoint(out_dir / "best.pt", model, meta)

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    # Pick the threshold on validation with the best weights, save it into the
    # checkpoint, then look at the test set exactly once.
    model, meta = load_checkpoint(out_dir / "best.pt", device)
    classifier = TorchClassifier(model, meta, device)
    scores, y = predict_scores(classifier, val_df, train_cfg["batch_size"], train_cfg["num_workers"])
    meta["threshold"] = pick_threshold(y, scores, **cfg["threshold"])
    save_checkpoint(out_dir / "best.pt", model, meta)
    print(f"\nbest val AP {best_ap:.4f}; threshold {meta['threshold']:.3f} "
          f"({cfg['threshold']['strategy']})")

    if len(test_df):
        scores, y = predict_scores(classifier, test_df, train_cfg["batch_size"], train_cfg["num_workers"])
        metrics = report(test_df, scores, y, meta["threshold"], out_dir / "test")
        print("test:", json.dumps(metrics["overall"], indent=2))
    return out_dir / "best.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. train.epochs=3")
    args = parser.parse_args()
    run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
