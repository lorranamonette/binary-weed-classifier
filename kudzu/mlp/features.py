"""Turn every image in a manifest into one fixed feature vector and save them to an .npz.

    python -m kudzu.mlp.features --manifest data/inat/manifest.csv --out data/features/effnet.npz
    python -m kudzu.mlp.features --manifest runs/baseline/splits.csv --out data/features/pixels32.npz --pixels 32

The .npz holds X (N, D) float32, y (N,) class index, split (N,) and classes.
Embeddings come from a frozen ImageNet backbone; --pixels gives the shrunken
photo itself, a baseline for what the pretrained network adds.
"""
import argparse
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from kudzu.config import load_config
from kudzu.data.dataset import ImageDataset, build_transforms
from kudzu.data.manifests import assign_splits, read_manifests
from kudzu.data.images import load_image
from kudzu.classifier.model import norm_stats, resolve_device


def embed(df, classes, backbone, image_size, pretrained=True, device="auto", batch_size=64):
    device = resolve_device(device)
    # num_classes=0 drops the ImageNet head, so the model returns pooled features
    model = timm.create_model(backbone, pretrained=pretrained, num_classes=0).to(device).eval()
    transform = build_transforms(image_size, *norm_stats(model), train=False)
    loader = DataLoader(ImageDataset(df, classes, transform), batch_size=batch_size)
    with torch.no_grad():
        return np.concatenate([model(x.to(device)).cpu().numpy() for x, _ in loader])


def pixels(df, size):
    # same short-side resize + center crop as evaluation, so leaves aren't squashed
    crop = T.Compose([T.Resize(size), T.CenterCrop(size)])
    return np.stack([np.asarray(crop(load_image(p)), dtype=np.float32).ravel() / 255
                     for p in df["path"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--backbone", help="override model.backbone from the config")
    parser.add_argument("--pixels", type=int, help="save raw N x N pixels instead of embeddings")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data, model = cfg["data"], cfg["model"]
    classes = data["classes"]
    # a splits.csv keeps its splits; a fresh manifest gets the same split training would
    df = assign_splits(read_manifests(args.manifest, classes),
                       data["val_frac"], data["test_frac"], data["seed"])

    if args.pixels:
        X = pixels(df, args.pixels)
    else:
        X = embed(df, classes, args.backbone or model["backbone"], model["image_size"])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, X=X, y=np.array([classes.index(c) for c in df["label"]], dtype=np.int64),
             split=df["split"].to_numpy(str), classes=np.array(classes))
    print(f"wrote {out}: X {X.shape}, splits {df['split'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
