import http.client
import io
import json
import threading

from PIL import Image

from kudzu.demo.server import make_server
from kudzu.detection.detectors import Detection


class StubDetector:
    def reset(self):
        pass

    def __call__(self, frame):
        return [Detection(1, 2, 30, 40, 0.93, "kudzu")]


def jpeg_bytes(width, height):
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (40, 160, 60)).save(buf, "JPEG")
    return buf.getvalue()


def test_routes_and_detect(tmp_path):
    locations = [{"id": "a", "title": "A", "file": "a.jpg", "credit": "c", "yaw": 0.0, "pitch": 0.0}]
    panos = tmp_path / "panos"
    panos.mkdir()
    (panos / "locations.json").write_text(json.dumps(locations))
    (panos / "a.jpg").write_bytes(jpeg_bytes(64, 32))
    (tmp_path / "secret.txt").write_text("private")

    server = make_server(StubDetector(), panos)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1])

    def request(method, path, body=None):
        conn.request(method, path, body)
        res = conn.getresponse()
        return res.status, res.read()

    try:
        status, body = request("GET", "/")
        assert status == 200 and b"app.js" in body
        assert request("GET", "/locations") == (200, json.dumps(locations).encode())
        status, body = request("GET", "/panos/a.jpg")
        assert status == 200 and Image.open(io.BytesIO(body)).size == (64, 32)
        assert request("GET", "/panos/..%2Fsecret.txt")[0] == 400
        assert request("GET", "/static/missing.js")[0] == 404

        status, body = request("POST", "/detect", jpeg_bytes(120, 80))
        reply = json.loads(body)
        assert status == 200 and (reply["width"], reply["height"]) == (120, 80)
        assert reply["boxes"] == [{"x1": 1, "y1": 2, "x2": 30, "y2": 40, "score": 0.93, "label": "kudzu"}]
        assert request("POST", "/detect", b"not an image")[0] == 400
    finally:
        conn.close()
        server.shutdown()
        server.server_close()
