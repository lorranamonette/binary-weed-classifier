"""Export the tile classifier to ONNX, check it matches PyTorch, and time it on the CPU.

    python -m kudzu.detection.export_onnx --weights runs/street/best.pt --out runs/street/model.onnx
    python -m kudzu.detection.export_onnx --backbone mobilenetv3_large_100 --out runs/onnx/mnv3.onnx
    python -m kudzu.detection.export_onnx --weights runs/street/best.pt --out runs/street/model.onnx \
        --frame data/panos/mapillary-320934142952791.jpg --threads 1 4 0

--backbone without --weights exports an ImageNet backbone with an untrained
3-class head. Its scores mean nothing; use it only to see how fast that
architecture runs before training one.

Timings (written to <out>.bench.json):
  tiles/s   classifier only, on one frame's worth of preprocessed tiles
  frames/s  the whole TileDetector on a 1280x720 frame: cut tiles, resize,
            classify, threshold, merge. This is the number a camera sees.
Threads 0 means "let ONNX Runtime pick" (all performance cores).
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from kudzu.classifier.model import build_model, load_checkpoint, norm_stats
from kudzu.detection.detectors import TileDetector, make_tiles

FRAME_SIZE = (1280, 720)


def load_or_build(weights=None, backbone=None, image_size=224):
    """(model on CPU in eval mode, meta) from a checkpoint, or an untrained-head backbone."""
    if weights:
        return load_checkpoint(weights, "cpu")
    model = build_model(backbone, 3, pretrained=True).eval()
    mean, std = norm_stats(model)
    meta = {"backbone": backbone, "classes": ["kudzu", "lookalike", "other"], "positive_class": "kudzu",
            "image_size": image_size, "mean": mean, "std": std, "threshold": 0.5, "untrained_head": True}
    return model, meta


def export(model, meta, path, opset=18):
    """Write the model as ONNX: float32 NCHW images in, class logits out, any batch size."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = meta["image_size"]
    example = torch.randn(2, 3, size, size)
    batch = torch.export.Dim("batch", min=1, max=1024)
    program = torch.onnx.export(model, (example,), dynamo=True, opset_version=opset,
                                input_names=["images"], output_names=["logits"],
                                dynamic_shapes={"x": {0: batch}})
    program.save(str(path), external_data=False)  # one self-contained file
    # meta travels next to the model so the ONNX file alone can run the detector
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return path


class OnnxClassifier:
    """Drop-in for TorchClassifier: float32 NCHW numpy batch -> class probabilities."""

    def __init__(self, path, meta=None, threads=0):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.meta = meta or json.loads(Path(path).with_suffix(".json").read_text())

    def logits(self, batch):
        return self.session.run(None, {self.input: np.ascontiguousarray(batch, dtype=np.float32)})[0]

    def __call__(self, batch):
        z = self.logits(batch)
        p = np.exp(z - z.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)


def torch_logits(model, batch):
    import torch

    with torch.no_grad():
        return model(torch.from_numpy(np.ascontiguousarray(batch))).numpy()


def frame_tiles(frame, meta):
    """The preprocessed tiles the detector would classify for this frame."""
    detector = TileDetector(_Recorder(meta))
    detector.tile_scores(frame)
    return detector.classifier.batch


class _Recorder:
    """Fake classifier that keeps the batch it was given, to get at the detector's own preprocessing."""

    def __init__(self, meta):
        self.meta = meta
        self.batch = None

    def __call__(self, batch):
        self.batch = batch if self.batch is None else np.concatenate([self.batch, batch])
        return np.zeros((len(batch), len(self.meta["classes"])), dtype=np.float32)


def compare(model, onnx_clf, batch):
    """Largest differences between PyTorch and ONNX Runtime, on logits and on the kudzu probability."""
    zt, zo = torch_logits(model, batch), onnx_clf.logits(batch)
    k = onnx_clf.meta["classes"].index(onnx_clf.meta["positive_class"])
    pt = np.exp(zt - zt.max(1, keepdims=True))
    pt /= pt.sum(1, keepdims=True)
    po = onnx_clf(batch)
    return {"max_abs_logit_diff": float(np.abs(zt - zo).max()),
            "max_abs_prob_diff": float(np.abs(pt[:, k] - po[:, k]).max()),
            "same_decision": bool(np.array_equal(pt[:, k] >= onnx_clf.meta["threshold"],
                                                 po[:, k] >= onnx_clf.meta["threshold"]))}


def timed(fn, seconds=5.0, min_runs=3):
    """Median seconds per call, after one warm-up call."""
    fn()
    times, start = [], time.perf_counter()
    while len(times) < min_runs or time.perf_counter() - start < seconds:
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return float(np.median(times))


def load_frame(path=None, seed=0):
    """A 1280x720 RGB frame: a camera view cut from a panorama, a resized photo, or noise."""
    from PIL import Image

    if path is None:
        return np.random.default_rng(seed).integers(0, 256, (FRAME_SIZE[1], FRAME_SIZE[0], 3), dtype=np.uint8)
    Image.MAX_IMAGE_PIXELS = None
    image = np.asarray(Image.open(path).convert("RGB"))
    if image.shape[1] == 2 * image.shape[0]:  # equirectangular panorama
        from kudzu.data.panorama import view
        return view(image, yaw=0.0, size=FRAME_SIZE)
    return np.asarray(Image.fromarray(image).resize(FRAME_SIZE))


def benchmark(model, onnx_path, meta, frame, threads, seconds=5.0):
    import torch

    tiles = frame_tiles(frame, meta)
    rows = []
    for n in threads:
        clf = OnnxClassifier(onnx_path, meta, threads=n)
        detector = TileDetector(clf)
        rows.append({
            "runtime": "onnxruntime", "threads": n or "auto",
            "tiles_per_s": len(tiles) / timed(lambda: clf(tiles), seconds),
            "frames_per_s": 1 / timed(lambda: detector(frame), seconds),
        })
    # PyTorch on the same CPU, for reference
    old = torch.get_num_threads()
    try:
        for n in threads:
            torch.set_num_threads(n or old)
            rows.append({"runtime": "pytorch", "threads": n or old,
                         "tiles_per_s": len(tiles) / timed(lambda: torch_logits(model, tiles), seconds)})
    finally:
        torch.set_num_threads(old)
    return {"tiles_per_frame": len(tiles), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", help="best.pt from kudzu.classifier.train")
    source.add_argument("--backbone", help="timm name; untrained head, for timing only")
    parser.add_argument("--out", required=True, help="path for the .onnx file")
    parser.add_argument("--frame", help="photo or panorama to time on (default: random noise)")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4, 0])
    parser.add_argument("--seconds", type=float, default=5.0, help="time spent on each measurement")
    parser.add_argument("--tolerance", type=float, default=1e-3, help="max allowed kudzu-probability difference")
    args = parser.parse_args()

    model, meta = load_or_build(args.weights, args.backbone)
    path = export(model, meta, args.out)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")

    frame = load_frame(args.frame)
    rng = np.random.default_rng(0)
    size = meta["image_size"]
    check = np.concatenate([frame_tiles(frame, meta), rng.normal(0, 1, (8, 3, size, size)).astype(np.float32)])
    match = compare(model, OnnxClassifier(path, meta), check)
    print("PyTorch vs ONNX:", json.dumps(match))
    if match["max_abs_prob_diff"] > args.tolerance:
        raise SystemExit(f"ONNX output differs from PyTorch by more than {args.tolerance}")

    bench = benchmark(model, path, meta, frame, args.threads, args.seconds)
    result = {"backbone": meta["backbone"], "untrained_head": meta.get("untrained_head", False),
              "frame": args.frame or "random noise", "frame_size": FRAME_SIZE, "match": match,
              "cpu": platform.processor() or platform.machine(), "platform": platform.platform(), **bench}
    path.with_suffix(".bench.json").write_text(json.dumps(result, indent=2))
    print(f"{bench['tiles_per_frame']} tiles per {FRAME_SIZE[0]}x{FRAME_SIZE[1]} frame")
    for row in bench["rows"]:
        fps = f"  {row['frames_per_s']:6.2f} frames/s" if "frames_per_s" in row else ""
        print(f"{row['runtime']:12s} threads {str(row['threads']):>4s}  {row['tiles_per_s']:7.1f} tiles/s{fps}")


if __name__ == "__main__":
    main()
