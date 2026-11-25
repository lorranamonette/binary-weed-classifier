"""Exercise fetch_inat's paging, caps and output files against a fake API (no network)."""
import csv
import sys

from kudzu.data import fetch_inat


class FakeResponse:
    status_code = 200
    content = b"jpeg bytes"

    def raise_for_status(self):
        pass


class FakeSession:
    def __init__(self):
        self.urls = []
        self.headers = {}

    def get(self, url, timeout=None):
        self.urls.append(url)
        return FakeResponse()


class FakeApi:
    def __init__(self):
        self.session = FakeSession()
        self.calls = []

    def get(self, endpoint, **params):
        self.calls.append((endpoint, params))
        if endpoint == "taxa":
            return {"results": [{"id": 99, "name": params["q"] + " var. x"}, {"id": 1, "name": params["q"]}]}
        if "id_below" in params:
            return {"results": []}
        # 30 observations, all from 2 users, each with one good and one unlicensed photo
        results = []
        for i in range(30):
            results.append({
                "id": 1000 - i,
                "user": {"id": i % 2},
                "photos": [
                    {"id": i * 10, "url": f"https://x/photos/{i * 10}/square.jpg",
                     "license_code": "cc-by", "attribution": "(c) someone"},
                    {"id": i * 10 + 1, "url": "https://x/nope/square.jpg", "license_code": None},
                ],
            })
        return {"results": results}


def test_fetch_respects_caps_and_writes_files(tmp_path, monkeypatch):
    api = FakeApi()
    monkeypatch.setattr(fetch_inat, "Api", lambda: api)
    monkeypatch.setattr(fetch_inat, "TAXA", [("kudzu", "Pueraria montana", 100)])
    monkeypatch.setattr(fetch_inat.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["fetch_inat", "--out", str(tmp_path), "--max-per-user", "5"])

    fetch_inat.main()

    with open(tmp_path / "manifest.csv") as f:
        rows = list(csv.DictReader(f))
    # 2 users x 5 photos each, unlicensed photos skipped
    assert len(rows) == 10
    assert {r["group"] for r in rows} == {"inat-user/0", "inat-user/1"}
    assert all(r["path"].startswith("kudzu/") for r in rows)
    assert all("/medium." in url for url in api.session.urls)
    # picked the exact taxon name, not the first search hit
    obs_calls = [p for e, p in api.calls if e == "observations"]
    assert obs_calls[0]["taxon_id"] == 1
    assert (tmp_path / "attribution.csv").exists()
