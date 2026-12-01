"""Serve the panorama demo and run the detector on whatever view the browser sends.

    python -m kudzu.demo.server --weights runs/baseline/best.pt --panos data/panos --port 8000

The panos folder holds equirectangular JPEGs and a locations.json listing them:
[{"id": "ga-01", "title": "...", "file": "ga-01.jpg", "credit": "...", "yaw": 120.0, "pitch": -5.0}]
An ordinary photo also works as a narrow scene if its entry adds the angles it
covers, for example "haov": 80, "vaov": 45.
"""
import argparse
import io
import json
import mimetypes
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
from PIL import Image

from kudzu.config import load_config
from kudzu.detection.detectors import build_detector

STATIC = Path(__file__).parent / "static"
# Windows can map .js to text/plain through the registry.
mimetypes.add_type("text/javascript", ".js")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        if path == "/":
            self.send_file(STATIC, "index.html")
        elif path == "/locations":
            self.send_file(self.server.panos, "locations.json")
        elif path.startswith("/static/"):
            self.send_file(STATIC, path[len("/static/"):])
        elif path.startswith("/panos/"):
            self.send_file(self.server.panos, path[len("/panos/"):])
        else:
            self.send_error(404, "no such page")

    def do_POST(self):
        if urlsplit(self.path).path != "/detect":
            self.send_error(404, "no such page")
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            frame = np.asarray(Image.open(io.BytesIO(body)).convert("RGB"))
        except OSError:
            self.send_error(400, "body must be a JPEG image")
            return

        detector = self.server.detector
        with self.server.lock:
            detector.reset()  # each view is a separate still, don't smooth across them
            start = time.perf_counter()
            detections = detector(frame)
            ms = (time.perf_counter() - start) * 1000
        print(f"{len(detections)} box(es), {ms:.0f} ms")

        height, width = frame.shape[:2]
        reply = {"width": width, "height": height, "ms": round(ms, 1),
                 "boxes": [asdict(d) for d in detections]}
        self.send_bytes(json.dumps(reply).encode(), "application/json")

    def send_file(self, root, name):
        root = root.resolve()
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            self.send_error(400, "path leaves the served folder")
        elif not path.is_file():
            self.send_error(404, f"{name} not found")
        else:
            self.send_bytes(path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream")

    def send_bytes(self, data, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        pass


def make_server(detector, panos_dir, port=0):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.detector, server.panos, server.lock = detector, Path(panos_dir), threading.Lock()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="best.pt, or YOLO weights")
    parser.add_argument("--panos", required=True, help="folder with locations.json and the panoramas")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    detector = build_detector(cfg["detect"], args.weights, cfg["data"]["positive_class"],
                              cfg["train"]["device"])
    server = make_server(detector, args.panos, args.port)
    print(f"open http://127.0.0.1:{server.server_address[1]}/  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
