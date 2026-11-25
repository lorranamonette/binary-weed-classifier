"""Where frames come from: an image, a folder, a video file, or a webcam.

Every source yields (name, frame) where frame is an RGB uint8 numpy array.
"""
from pathlib import Path

import numpy as np

from kudzu.data.images import IMAGE_EXTS, load_image

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def is_stream(source):
    """True for sources where consecutive frames are related (video, cameras)."""
    return source.isdigit() or Path(source).suffix.lower() in VIDEO_EXTS


def iter_frames(source, every=1):
    if source.isdigit():
        yield from _opencv(int(source), every)
        return

    path = Path(source)
    if path.is_dir():
        for f in sorted(path.rglob("*")):
            if f.suffix.lower() in IMAGE_EXTS:
                yield f.stem, np.asarray(load_image(f))
    elif path.suffix.lower() in IMAGE_EXTS:
        yield path.stem, np.asarray(load_image(path))
    elif path.suffix.lower() in VIDEO_EXTS:
        yield from _opencv(str(path), every)
    else:
        raise ValueError(f"don't know how to read {source!r}")


def _opencv(target, every):
    import cv2

    cap = cv2.VideoCapture(target)
    if not cap.isOpened():
        raise RuntimeError(f"could not open {target!r}")
    index = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if index % every == 0:
                yield f"frame{index:06d}", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            index += 1
    finally:
        cap.release()

