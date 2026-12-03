"""Feature extraction on synthetic images: shapes, ranges, and the .npz the CLI writes."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from kudzu.data.manifests import read_manifests
from kudzu.mlp.features import embed, pixels

REPO = Path(__file__).resolve().parents[1]
CLASSES = ["kudzu", "lookalike", "other"]


def make_manifest(root):
    rng = np.random.default_rng(0)
    root.mkdir()
    rows = []
    # 8 groups per class so the 15% val/test hold-outs have enough groups to split
    for label in CLASSES:
        for g in range(8):
            rel = f"{label}_{g}.jpg"
            Image.fromarray(rng.integers(0, 256, (48, 80, 3), dtype=np.uint8)).save(root / rel)
            rows.append({"path": rel, "label": label, "group": f"{label}-{g}"})
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    return root / "manifest.csv"


def test_embed_and_pixels(tmp_path):
    df = read_manifests(make_manifest(tmp_path / "data"), CLASSES)
    X = embed(df, CLASSES, "resnet10t", 64, pretrained=False, device="cpu")
    assert X.dtype == np.float32 and X.shape == (len(df), 512) and np.isfinite(X).all()

    P = pixels(df, 16)
    assert P.shape == (len(df), 16 * 16 * 3) and P.min() >= 0 and P.max() <= 1


def test_cli_pixels(tmp_path):
    manifest = make_manifest(tmp_path / "data")
    out = tmp_path / "feats" / "pixels16.npz"
    subprocess.run([sys.executable, "-m", "kudzu.mlp.features", "--manifest", str(manifest),
                    "--out", str(out), "--pixels", "16"], cwd=REPO, check=True)
    npz = np.load(out)
    assert set(npz.files) == {"X", "y", "split", "classes"}
    assert len(npz["X"]) == len(npz["y"]) == len(npz["split"]) == 24
    assert set(npz["split"]) == {"train", "val", "test"}
    assert list(npz["classes"]) == CLASSES
