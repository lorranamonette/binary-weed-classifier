"""End-to-end smoke test on synthetic images: train -> evaluate -> detect.

Uses a tiny randomly initialized backbone at 64px so it runs on a laptop CPU
in well under a minute. It checks that the pieces fit together, not that the
model is any good at kudzu.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from kudzu.config import load_config
from kudzu.detection.detectors import TileDetector, make_tiles
from kudzu.classifier.model import TorchClassifier

REPO = Path(__file__).resolve().parents[1]
COLORS = {"kudzu": (40, 160, 40), "lookalike": (160, 60, 40), "other": (120, 110, 90)}


def synthetic_image(label, rng, size=96):
    base = np.clip(rng.normal(COLORS[label], 25, (size, size, 3)), 0, 255).astype(np.uint8)
    img = Image.fromarray(base)
    draw = ImageDraw.Draw(img)
    for _ in range(3):  # a few leaf-ish blobs so it isn't a flat color
        x, y = rng.integers(0, size - 30, 2)
        draw.ellipse([x, y, x + 30, y + 20], fill=tuple(int(c * 0.7) for c in COLORS[label]))
    return img


def make_dataset(root, rng):
    rows = []
    for label in COLORS:
        for g in range(8):
            for i in range(5):
                rel = f"{label}/g{g}_{i}.jpg"
                (root / label).mkdir(parents=True, exist_ok=True)
                synthetic_image(label, rng).save(root / rel)
                rows.append({"path": rel, "label": label, "group": f"{label}-{g}",
                             "source": "synthetic" if g % 2 else "other_source", "taxon": label})
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    return root / "manifest.csv"


def test_train_evaluate_detect(tmp_path):
    from kudzu.classifier.train import run

    rng = np.random.default_rng(0)
    manifest = make_dataset(tmp_path / "data", rng)
    cfg = load_config(REPO / "configs" / "default.yaml", [
        f"data.manifests=[{manifest.as_posix()}]",
        "model.backbone=resnet10t", "model.pretrained=false", "model.image_size=64",
        "train.epochs=4", "train.batch_size=16", "train.num_workers=0", "train.device=cpu",
        "train.lr=0.003", f"train.out_dir={(tmp_path / 'run').as_posix()}",
    ])

    weights = run(cfg)
    run_dir = tmp_path / "run"
    for name in ["best.pt", "splits.csv", "history.csv", "test/metrics.json",
                 "test/predictions.csv", "test/pr_and_scores.png"]:
        assert (run_dir / name).exists(), name

    metrics = json.loads((run_dir / "test" / "metrics.json").read_text())
    assert "by_source" in metrics and "flagged_rate_by_taxon" in metrics
    # color alone separates these classes, so even 4 epochs should learn it
    assert metrics["overall"]["average_precision"] > 0.8

    # Detector on a frame that's kudzu on the left, background on the right.
    frame = np.zeros((192, 384, 3), dtype=np.uint8)
    frame[:, :192] = np.asarray(synthetic_image("kudzu", rng, 192))
    frame[:, 192:] = np.asarray(synthetic_image("other", rng, 192))
    torch_clf = TorchClassifier.load(weights, "cpu")
    detector = TileDetector(torch_clf, tile_frac=0.5, overlap=0.0, merge=True)
    detections = detector(frame)
    assert detections and all(d.x1 < 192 for d in detections)

    # The command-line tools run.
    images = tmp_path / "frames"
    images.mkdir()
    Image.fromarray(frame).save(images / "frame.jpg")
    for args in (
        ["kudzu.detection.infer", "--weights", str(weights), "--source", str(images),
         "--out", str(tmp_path / "annotated"), "--dump-tiles", str(tmp_path / "tiles"), "--dump-min", "0"],
        ["kudzu.classifier.evaluate", "--weights", str(weights), "--manifest", str(run_dir / "splits.csv"),
         "--split", "test", "--out", str(tmp_path / "eval"), "--device", "cpu"],
    ):
        subprocess.run([sys.executable, "-m", *args], cwd=REPO, check=True)
    assert (tmp_path / "annotated" / "frame.jpg").exists()
    # --dump-min 0 saves every tile of the frame, using the default config's grid
    expected_tiles = len(make_tiles(384, 192, cfg["detect"]["tile_frac"], cfg["detect"]["overlap"]))
    assert len(list((tmp_path / "tiles").glob("*.jpg"))) == expected_tiles
    assert (tmp_path / "eval" / "metrics.json").exists()
