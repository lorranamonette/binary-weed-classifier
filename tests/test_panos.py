import numpy as np

from kudzu.data.fetch_street_views import bearing, metres
from kudzu.data.panorama import view
from kudzu.demo.fetch_panos import best_yaw, unseen
from kudzu.detection.detectors import Detection


def coded_pano(width=720, height=360):
    """Red encodes the column and green the row, so a pixel says where in the panorama it came from."""
    pano = np.zeros((height, width, 3), dtype=np.float32)
    pano[..., 0] = np.arange(width)[None, :]
    pano[..., 1] = np.arange(height)[:, None]
    return pano


def test_view_center_looks_where_it_is_pointed():
    pano = coded_pano()
    for yaw, pitch in [(0, 0), (90, 0), (-45, 30), (170, -20)]:
        col, row = view(pano, yaw, pitch, size=(320, 180))[90, 160, :2]
        assert abs(col - (yaw / 360 + 0.5) * 720) < 2 and abs(row - (0.5 - pitch / 180) * 360) < 2


def test_view_edges_span_the_field_of_view():
    row = view(coded_pano(), 0, 0, hfov=100, size=(320, 180))[90]
    assert abs((row[-1, 0] - row[0, 0]) / 720 * 360 - 100) < 2


class GreenDetector:
    """Boxes the whole frame when its middle is green."""

    def reset(self):
        pass

    def __call__(self, frame):
        h, w = frame.shape[:2]
        return [Detection(0, 0, w, h, 1.0, "kudzu")] if frame[h // 2, w // 2, 1] > 200 else []


def test_best_yaw_faces_the_detections():
    pano = np.zeros((360, 720, 3), dtype=np.uint8)
    pano[:, 520:560, 1] = 255  # a green band centred on yaw 90
    assert best_yaw(pano, GreenDetector()) == (90.0, 1.0)


def test_bearing_points_north_and_east():
    assert abs(bearing(35.0, -84.0, 35.001, -84.0)) < 0.01
    assert abs(bearing(35.0, -84.0, 35.0, -83.999) - 90) < 0.01


def test_metres_matches_a_degree_of_latitude():
    assert abs(metres(35.0, -84.0, 36.0, -84.0) - 111_195) < 10


def test_demo_panoramas_stay_clear_of_training_places():
    drives, spots = {"driveA"}, [(35.0, -84.0)]
    far = {"drive": "driveB", "lat": 35.1, "lng": -84.0}
    assert unseen(far, drives, spots, 500)
    assert not unseen({**far, "drive": "driveA"}, drives, spots, 500)  # same drive, however far
    assert not unseen({**far, "lat": 35.001}, drives, spots, 500)  # 111 m from a training sighting
    assert unseen(far, set(), [], 500)  # nothing to avoid
