"""Run the detector on images, a folder, a video, or a webcam.

    python -m kudzu.detection.infer --weights runs/baseline/best.pt --source backyard.mp4 --out out.mp4
    python -m kudzu.detection.infer --weights runs/baseline/best.pt --source 0 --show
    python -m kudzu.detection.infer --weights runs/baseline/best.pt --source walk.mp4 --every 15 --dump-tiles review/

--dump-tiles saves every tile scoring above --dump-min so you can sort them
into kudzu/ and other/ folders by hand. Those become new training data,
especially the confident mistakes (hard negatives).
"""
import argparse
import time
from pathlib import Path

import cv2
from PIL import Image

from kudzu.config import load_config
from kudzu.detection.detectors import TileDetector, build_detector
from kudzu.detection.sources import is_stream, iter_frames

VIDEO_OUT_EXTS = {".mp4", ".avi"}


def draw_detections(frame_rgb, detections, fps=None):
    """Return a BGR copy of the frame with red boxes and confidence labels."""
    out = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    scale = max(out.shape[:2]) / 1000
    thickness = max(2, int(3 * scale))
    font_scale = max(0.5, 0.8 * scale)

    for d in detections:
        cv2.rectangle(out, (d.x1, d.y1), (d.x2, d.y2), (0, 0, 255), thickness)
        text = f"{d.label} {d.score:.0%}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        top = max(d.y1, th + base + 4)
        cv2.rectangle(out, (d.x1, top - th - base - 4), (d.x1 + tw + 6, top), (0, 0, 255), -1)
        cv2.putText(out, text, (d.x1 + 3, top - base - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), thickness)

    if fps is not None:
        cv2.putText(out, f"{fps:.1f} fps", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), thickness)
    return out


def dump_tiles(detector, frame_rgb, name, out_dir, min_score):
    image = Image.fromarray(frame_rgb)
    for j, (tile, score) in enumerate(zip(detector.last_tiles, detector.last_scores)):
        if score >= min_score:
            # score in the filename so you can sort a folder by it
            image.crop(tile).save(out_dir / f"{score:.2f}_{name}_t{j:02d}.jpg", quality=92)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="best.pt, or YOLO weights")
    parser.add_argument("--source", required=True, help="image, folder, video, or webcam index like 0")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--out", help="folder for annotated images, or a .mp4 path for video")
    parser.add_argument("--show", action="store_true", help="open a preview window (q to quit)")
    parser.add_argument("--every", type=int, default=1, help="only process every Nth video frame")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--dump-tiles", help="folder to save tile crops for hand labeling")
    parser.add_argument("--dump-min", type=float, default=0.3)
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    detector = build_detector(cfg["detect"], args.weights, cfg["data"]["positive_class"],
                              cfg["train"]["device"])
    stream = is_stream(args.source)

    out_path = Path(args.out) if args.out else None
    write_video = out_path is not None and out_path.suffix.lower() in VIDEO_OUT_EXTS
    if out_path is not None and not write_video:
        out_path.mkdir(parents=True, exist_ok=True)
    dump_dir = Path(args.dump_tiles) if args.dump_tiles else None
    if dump_dir is not None:
        if not isinstance(detector, TileDetector):
            raise SystemExit("--dump-tiles only works with detect.method=tiles")
        dump_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    try:
        for i, (name, frame) in enumerate(iter_frames(args.source, args.every)):
            if args.max_frames is not None and i >= args.max_frames:
                break
            if not stream:
                detector.reset()  # separate photos: don't smooth across them

            start = time.perf_counter()
            detections = detector(frame)
            fps = 1 / max(time.perf_counter() - start, 1e-6)
            annotated = draw_detections(frame, detections, fps if stream else None)

            if write_video:
                if writer is None:
                    h, w = annotated.shape[:2]
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
                writer.write(annotated)
            elif out_path is not None:
                cv2.imwrite(str(out_path / f"{name}.jpg"), annotated)

            if dump_dir is not None:
                dump_tiles(detector, frame, name, dump_dir, args.dump_min)

            if not stream or i % 30 == 0:
                best = max((d.score for d in detections), default=0.0)
                print(f"{name}: {len(detections)} box(es), top score {best:.2f}, {fps:.1f} fps")

            if args.show:
                cv2.imshow("kudzu", annotated)
                if cv2.waitKey(1 if stream else 0) & 0xFF == ord("q"):
                    break
    finally:
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
