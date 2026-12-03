"""The demo snapshot command runs end to end on a synthetic panorama with a tiny untrained model."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from kudzu.classifier.model import build_model, norm_stats, save_checkpoint

REPO = Path(__file__).resolve().parents[1]


def test_snapshots_writes_a_view_and_a_summary(tmp_path):
    model = build_model("resnet10t", 3, pretrained=False).eval()
    mean, std = norm_stats(model)
    save_checkpoint(tmp_path / "best.pt", model, {
        "backbone": "resnet10t", "classes": ["kudzu", "lookalike", "other"], "positive_class": "kudzu",
        "image_size": 64, "mean": mean, "std": std, "threshold": 0.0})  # threshold 0: every tile is a hit

    panos = tmp_path / "panos"
    panos.mkdir()
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 256, (200, 400, 3), dtype=np.uint8)).save(panos / "p.jpg")
    (panos / "locations.json").write_text(json.dumps([{"id": "p", "title": "test", "file": "p.jpg", "yaw": 30}]))

    subprocess.run([sys.executable, "-m", "kudzu.demo.snapshots", "--weights", str(tmp_path / "best.pt"),
                    "--panos", str(panos), "--out", str(tmp_path / "out"), "--set", "train.device=cpu"],
                   cwd=REPO, check=True)
    result = json.loads((tmp_path / "out" / "snapshots.json").read_text())
    assert result[0]["id"] == "p" and len(result[0]["boxes"]) == 1  # all tiles touch, so they merge into one box
    assert Image.open(tmp_path / "out" / "p.jpg").size == (1280, 720)
