import numpy as np

from kudzu.detection.detectors import TileDetector, make_tiles, merge_touching


def test_tiles_cover_frame_and_stay_inside():
    for width, height in [(1280, 720), (640, 480), (1000, 1000), (300, 1200)]:
        tiles = make_tiles(width, height, tile_frac=0.33, overlap=0.2)
        covered = np.zeros((height, width), dtype=bool)
        for x1, y1, x2, y2 in tiles:
            assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
            assert x2 - x1 == y2 - y1  # square
            covered[y1:y2, x1:x2] = True
        assert covered.all()


def test_merge_joins_touching_boxes_only():
    boxes = [(0, 0, 10, 10), (10, 0, 20, 10), (50, 50, 60, 60)]
    merged = merge_touching(boxes, [0.6, 0.9, 0.7])
    assert sorted(merged) == [(0, 0, 20, 10, 0.9), (50, 50, 60, 60, 0.7)]


class FakeClassifier:
    """Scores a tile by how green it is, so we know where boxes should be."""
    meta = {"classes": ["kudzu", "other"], "positive_class": "kudzu", "image_size": 32,
            "mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0], "threshold": 0.5}

    def __call__(self, batch):
        green = batch[:, 1].mean(axis=(1, 2))
        return np.stack([green, 1 - green], axis=1)


def green_left_frame():
    frame = np.zeros((300, 600, 3), dtype=np.uint8)
    frame[:, :200, 1] = 255
    return frame


def test_tile_detector_boxes_the_green_region():
    detector = TileDetector(FakeClassifier(), tile_frac=0.33, overlap=0.0, merge=True)
    detections = detector(green_left_frame())
    assert len(detections) == 1
    d = detections[0]
    assert d.x1 == 0 and d.x2 <= 200 and d.score > 0.9 and d.label == "kudzu"


def test_unmerged_detector_returns_one_box_per_tile():
    detector = TileDetector(FakeClassifier(), tile_frac=0.33, overlap=0.0, merge=False)
    assert len(detector(green_left_frame())) > 1


def test_smoothing_blends_consecutive_frames():
    detector = TileDetector(FakeClassifier(), tile_frac=0.5, overlap=0.0, smoothing=0.5)
    detector(green_left_frame())
    _, scores = detector.tile_scores(np.zeros((300, 600, 3), dtype=np.uint8))
    assert np.isclose(scores.max(), 0.5)  # half of the previous all-green score
    detector.reset()
    _, scores = detector.tile_scores(np.zeros((300, 600, 3), dtype=np.uint8))
    assert scores.max() == 0
