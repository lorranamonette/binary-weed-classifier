"""ONNX export: the exported model gives the same scores as PyTorch and drops into the TileDetector."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from kudzu.classifier.model import build_model, norm_stats, save_checkpoint
from kudzu.detection.detectors import TileDetector
from kudzu.detection.export_onnx import OnnxClassifier, compare, export, frame_tiles

REPO = Path(__file__).resolve().parents[1]


def tiny_model():
    import torch

    torch.manual_seed(0)
    model = build_model("resnet10t", 3, pretrained=False).eval()
    mean, std = norm_stats(model)
    meta = {"backbone": "resnet10t", "classes": ["kudzu", "lookalike", "other"], "positive_class": "kudzu",
            "image_size": 64, "mean": mean, "std": std, "threshold": 0.4}
    return model, meta


def test_onnx_matches_pytorch_for_any_batch_size(tmp_path):
    model, meta = tiny_model()
    path = export(model, meta, tmp_path / "m.onnx")
    clf = OnnxClassifier(path)  # meta is read back from m.json
    assert clf.meta == meta
    rng = np.random.default_rng(0)
    for n in (1, 5, 33):
        batch = rng.normal(0, 1, (n, 3, 64, 64)).astype(np.float32)
        match = compare(model, clf, batch)
        assert match["max_abs_logit_diff"] < 1e-3 and match["max_abs_prob_diff"] < 1e-4
        assert clf(batch).shape == (n, 3) and np.allclose(clf(batch).sum(1), 1, atol=1e-5)


def test_detector_gives_the_same_boxes_with_onnx(tmp_path):
    from kudzu.classifier.model import TorchClassifier

    model, meta = tiny_model()
    onnx = OnnxClassifier(export(model, meta, tmp_path / "m.onnx"), threads=1)
    frame = np.random.default_rng(1).integers(0, 256, (240, 400, 3), dtype=np.uint8)
    tiles = frame_tiles(frame, meta)
    assert len(tiles) == len(TileDetector(onnx).tile_scores(frame)[0])

    torch_scores = TileDetector(TorchClassifier(model, meta, "cpu")).tile_scores(frame)[1]
    onnx_scores = TileDetector(onnx).tile_scores(frame)[1]
    assert np.abs(torch_scores - onnx_scores).max() < 1e-4


def test_cli_exports_checks_and_benchmarks(tmp_path):
    model, meta = tiny_model()
    weights = tmp_path / "best.pt"
    save_checkpoint(weights, model, meta)
    subprocess.run([sys.executable, "-m", "kudzu.detection.export_onnx", "--weights", str(weights),
                    "--out", str(tmp_path / "m.onnx"), "--threads", "1", "--seconds", "0.2"], cwd=REPO, check=True)
    bench = json.loads((tmp_path / "m.bench.json").read_text())
    assert bench["match"]["same_decision"] and bench["tiles_per_frame"] == 28  # 1280x720 at the default grid
    assert {r["runtime"] for r in bench["rows"]} == {"onnxruntime", "pytorch"}
    assert all(r["tiles_per_s"] > 0 for r in bench["rows"])
