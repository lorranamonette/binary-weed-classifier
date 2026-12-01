"""Cut an ordinary camera view out of a 360 panorama."""
import cv2
import numpy as np


def view(pano, yaw, pitch=0.0, hfov=100.0, size=(1280, 720)):
    """What a camera inside the panorama sees. Angles in degrees; same camera model as the demo page."""
    width, height = size
    focal = width / 2 / np.tan(np.radians(hfov) / 2)
    x, y = np.meshgrid(np.arange(width) - width / 2 + 0.5, height / 2 - np.arange(height) - 0.5)
    p, t = np.radians(pitch), np.radians(yaw)
    up = y * np.cos(p) + focal * np.sin(p)
    forward = focal * np.cos(p) - y * np.sin(p)
    east = x * np.cos(t) + forward * np.sin(t)
    north = forward * np.cos(t) - x * np.sin(t)
    lon, lat = np.arctan2(east, north), np.arctan2(up, np.hypot(east, north))

    rows, cols = pano.shape[:2]
    u = (lon / (2 * np.pi) + 0.5) * cols
    v = (0.5 - lat / np.pi) * rows
    return cv2.remap(pano, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
