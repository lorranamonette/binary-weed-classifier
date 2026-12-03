"""Run the detector on the opening view of every demo panorama and save the annotated views.

    python -m kudzu.demo.snapshots --weights runs/street/best.pt --panos data/panos --out runs/demo_snapshots

For each entry in <panos>/locations.json this cuts a 1280x720 camera view
(100 degree field of view) facing the entry's yaw and pitch, the direction
the demo page opens at, runs the same detector the demo server uses, and
writes <out>/<id>.jpg with the boxes drawn, plus <out>/snapshots.json with the
boxes, scores and time per view. A quick check of the demo without a browser.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from kudzu.config import load_config
from kudzu.data.panorama import view
from kudzu.detection.detectors import build_detector
from kudzu.detection.infer import draw_detections


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--panos", required=True, help="folder with locations.json and the panoramas")
    parser.add_argument("--out", default="runs/demo_snapshots")
    parser.add_argument("--hfov", type=float, default=100.0)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    detector = build_detector(cfg["detect"], args.weights, cfg["data"]["positive_class"], cfg["train"]["device"])
    panos, out = Path(args.panos), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Image.MAX_IMAGE_PIXELS = None  # panoramas are far larger than PIL's default safety limit

    results = []
    for loc in json.loads((panos / "locations.json").read_text()):
        pano = np.asarray(Image.open(panos / loc["file"]).convert("RGB"))
        frame = np.ascontiguousarray(view(pano, loc.get("yaw", 0.0), loc.get("pitch", 0.0), args.hfov))
        detector.reset()
        start = time.perf_counter()
        detections = detector(frame)
        ms = (time.perf_counter() - start) * 1000
        cv2.imwrite(str(out / f"{loc['id']}.jpg"), draw_detections(frame, detections), [cv2.IMWRITE_JPEG_QUALITY, 88])
        results.append({"id": loc["id"], "title": loc.get("title", ""), "credit": loc.get("credit", ""),
                        "yaw": loc.get("yaw", 0.0), "ms": round(ms, 1),
                        "boxes": [{"x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2, "score": round(d.score, 4)}
                                  for d in detections]})
        top = max((d.score for d in detections), default=0.0)
        print(f"{loc.get('title', loc['id'])[:45]:45s} {len(detections)} box(es), top {top:.2f}, {ms:.0f} ms")
    (out / "snapshots.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
