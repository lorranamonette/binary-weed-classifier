"""Turn a camera frame into boxes around kudzu.

Two interchangeable detectors, both called as detector(frame_rgb) -> [Detection]:

TileDetector  cuts the frame into a grid of square tiles, runs the classifier
              on each, and boxes the tiles that score above the threshold.
              Only needs image-level labels ("this photo is kudzu"), which
              you can get today from iNaturalist.
YoloDetector  a real object detector (Ultralytics YOLO). Tighter boxes, but
              someone has to draw boxes on a few hundred images first.
"""
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    label: str


def make_tiles(width, height, tile_frac=0.33, overlap=0.2):
    """Square tiles covering the whole frame, as (x1, y1, x2, y2)."""
    side = int(round(min(width, height) * tile_frac))
    side = max(16, min(side, width, height))
    step = max(1, int(side * (1 - overlap)))
    return [(x, y, x + side, y + side)
            for y in _starts(height, side, step)
            for x in _starts(width, side, step)]


def _starts(length, side, step):
    starts = list(range(0, length - side + 1, step))
    if starts[-1] + side < length:
        starts.append(length - side)  # one more tile flush with the edge so nothing is skipped
    return starts


def preprocess(image, size, mean, std):
    """PIL image -> normalized float32 CHW array, matching the eval transform for square inputs."""
    image = image.resize((size, size), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return arr.transpose(2, 0, 1)


def merge_touching(boxes, scores):
    """Group boxes that touch or overlap; return one bounding box per group.

    A kudzu patch is one blanket, not twelve separate objects, so neighboring
    positive tiles become a single box scored by its most confident tile.
    """
    parent = list(range(len(boxes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]:
                parent[find(i)] = find(j)

    groups = {}
    for i in range(len(boxes)):
        groups.setdefault(find(i), []).append(i)

    merged = []
    for members in groups.values():
        merged.append((
            min(boxes[i][0] for i in members),
            min(boxes[i][1] for i in members),
            max(boxes[i][2] for i in members),
            max(boxes[i][3] for i in members),
            max(scores[i] for i in members),
        ))
    return merged


class TileDetector:
    def __init__(self, classifier, tile_frac=0.33, overlap=0.2, threshold=None,
                 merge=True, smoothing=0.0, batch_size=32):
        self.classifier = classifier
        meta = classifier.meta
        self.label = meta["positive_class"]
        self.pos_idx = meta["classes"].index(self.label)
        self.size, self.mean, self.std = meta["image_size"], meta["mean"], meta["std"]
        self.threshold = meta["threshold"] if threshold is None else threshold
        self.tile_frac, self.overlap = tile_frac, overlap
        self.merge, self.smoothing, self.batch_size = merge, smoothing, batch_size
        self.reset()

    def reset(self):
        """Forget the previous frame. Call between unrelated images."""
        self._prev = None
        self.last_tiles, self.last_scores = [], np.zeros(0)

    def tile_scores(self, frame):
        height, width = frame.shape[:2]
        tiles = make_tiles(width, height, self.tile_frac, self.overlap)
        image = Image.fromarray(frame)
        batch = np.stack([preprocess(image.crop(t), self.size, self.mean, self.std) for t in tiles])

        scores = []
        for start in range(0, len(batch), self.batch_size):
            probs = self.classifier(batch[start:start + self.batch_size])
            scores.append(probs[:, self.pos_idx])
        scores = np.concatenate(scores)

        # Video: blend with the previous frame so boxes don't flicker while
        # walking. Only valid if the tile grid didn't change.
        if self.smoothing > 0 and self._prev is not None and self._prev[0] == tiles:
            scores = self.smoothing * self._prev[1] + (1 - self.smoothing) * scores
        self._prev = (tiles, scores)
        self.last_tiles, self.last_scores = tiles, scores
        return tiles, scores

    def __call__(self, frame):
        tiles, scores = self.tile_scores(frame)
        hits = [(t, float(s)) for t, s in zip(tiles, scores) if s >= self.threshold]
        if not hits:
            return []
        if self.merge:
            boxes = merge_touching([t for t, _ in hits], [s for _, s in hits])
        else:
            boxes = [(*t, s) for t, s in hits]
        return [Detection(x1, y1, x2, y2, s, self.label) for x1, y1, x2, y2, s in boxes]


class YoloDetector:
    """Ultralytics YOLO trained on box labels (yolo detect train data=... model=yolo26n.pt)."""

    def __init__(self, weights, label="kudzu", conf=0.25):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.label, self.conf = label, conf

    def reset(self):
        pass

    def __call__(self, frame):
        # Ultralytics assumes numpy frames are BGR (OpenCV order); ours are RGB.
        bgr = np.ascontiguousarray(frame[:, :, ::-1])
        result = self.model.predict(bgr, conf=self.conf, verbose=False)[0]
        detections = []
        for box, score, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                   result.boxes.cls.tolist()):
            if result.names[int(cls)] == self.label:
                x1, y1, x2, y2 = (int(v) for v in box)
                detections.append(Detection(x1, y1, x2, y2, float(score), self.label))
        return detections


def build_detector(detect_cfg, weights, positive_class="kudzu", device="auto"):
    if detect_cfg["method"] == "yolo":
        return YoloDetector(weights, positive_class, detect_cfg.get("yolo_conf", 0.25))
    if detect_cfg["method"] != "tiles":
        raise ValueError(f"unknown detect.method {detect_cfg['method']!r}")

    from kudzu.classifier.model import TorchClassifier
    return TileDetector(
        TorchClassifier.load(weights, device),
        tile_frac=detect_cfg["tile_frac"],
        overlap=detect_cfg["overlap"],
        threshold=detect_cfg.get("threshold"),
        merge=detect_cfg["merge"],
        smoothing=detect_cfg["smoothing"],
        batch_size=detect_cfg["batch_size"],
    )
