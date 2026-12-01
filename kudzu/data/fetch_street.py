"""Download street-level photos from places without kudzu and cut them into "other" tiles.

    python -m kudzu.data.fetch_street --out data/street --photos 600

A classifier trained only on iNaturalist plant photos has never seen a road, a
car, the sky or a tree from 20 m away, and calls all of them kudzu. KartaView
dashcam photos taken June to September in the upper Midwest and the northern
Northeast, where kudzu does not grow, show the same kind of roadside greenery
with none of it kudzu, so every tile can be labeled without anyone looking at it.

Writes data/street/other/<photo>_<tile>.jpg, manifest.csv (group = the drive
the photo came from) and attribution.csv. KartaView photos are CC BY-SA 4.0.
"""
import argparse
import csv
import io
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image

API = "https://api.kartaview.org/2.0/photo/"
SUMMER = {"06", "07", "08", "09"}
# (name, latitude, longitude): all well north of kudzu's range
REGIONS = [
    ("Minneapolis MN", 44.98, -93.27), ("Duluth MN", 46.79, -92.10), ("Madison WI", 43.07, -89.40),
    ("Milwaukee WI", 43.04, -87.91), ("Green Bay WI", 44.51, -88.01), ("Grand Rapids MI", 42.96, -85.67),
    ("Lansing MI", 42.73, -84.56), ("Detroit MI", 42.33, -83.05), ("Buffalo NY", 42.89, -78.88),
    ("Rochester NY", 43.16, -77.61), ("Syracuse NY", 43.05, -76.15), ("Albany NY", 42.65, -73.76),
    ("Burlington VT", 44.48, -73.21), ("Manchester NH", 42.99, -71.45), ("Portland ME", 43.66, -70.26),
    ("Des Moines IA", 41.59, -93.62), ("Cedar Rapids IA", 41.98, -91.67), ("Fargo ND", 46.88, -96.79),
]


def photos_near(session, lat, lng):
    """One summer landscape photo per drive that passed within 500 m, or [] if none did."""
    try:
        data = session.get(API, timeout=30, params={"lat": lat, "lng": lng, "radius": 500, "projection": "PLANE",
                                                    "itemsPerPage": 100}).json()["result"]["data"]
    except (requests.RequestException, KeyError, ValueError):
        return []
    by_drive = {}
    for p in data:
        if p["shotDate"][5:7] in SUMMER and int(p["width"]) > int(p["height"]):
            by_drive.setdefault(p["sequenceId"], []).append(p)
    return [random.choice(group) for group in by_drive.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/street")
    parser.add_argument("--photos", type=int, default=600)
    parser.add_argument("--tiles-per-photo", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    out = Path(args.out)
    (out / "other").mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "kudzu-detector student project"

    rows, credits, seen = [], [], set()
    per_region = -(-args.photos // len(REGIONS))
    for name, lat0, lng0 in REGIONS:
        # random spots within about 15 km; most have no coverage, so ask about many at once
        spots = [(lat0 + random.uniform(-0.15, 0.15), lng0 + random.uniform(-0.15, 0.15)) for _ in range(300)]
        with ThreadPoolExecutor(8) as pool:
            found = [p for photos in pool.map(lambda spot: photos_near(session, *spot), spots) for p in photos]
        random.shuffle(found)
        kept = 0
        for p in found:
            if kept >= per_region:
                break
            if p["id"] not in seen:
                try:
                    response = session.get(p["imageLthUrl"], timeout=30)  # 1280 px wide
                    image = Image.open(io.BytesIO(response.content)).convert("RGB")
                except (requests.RequestException, OSError):
                    continue
                seen.add(p["id"])
                kept += 1
                side = image.height // 3
                tiles = [(x, y) for y in range(0, image.height - side + 1, side)
                         for x in range(0, image.width - side + 1, side)]
                for i, (x, y) in enumerate(random.sample(tiles, min(args.tiles_per_photo, len(tiles)))):
                    rel = f"other/{p['id']}_{i}.jpg"
                    image.crop((x, y, x + side, y + side)).save(out / rel, quality=90)
                    rows.append({"path": rel, "label": "other", "group": f"kartaview-drive/{p['sequenceId']}",
                                 "source": "street", "taxon": "street scene"})
                credits.append({"photo_id": p["id"], "drive_id": p["sequenceId"], "shot": p["shotDate"][:10],
                                "lat": p["lat"], "lng": p["lng"], "region": name, "license": "CC BY-SA 4.0",
                                "url": f"https://kartaview.org/details/{p['sequenceId']}/{p['sequenceIndex']}"})
        print(f"{name:18s} {kept:3d} photos  ({len(rows)} tiles so far)", flush=True)

    for name, table in (("manifest.csv", rows), ("attribution.csv", credits)):
        with open(out / name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    print(f"wrote {out / 'manifest.csv'} ({len(rows)} tiles from {len(credits)} photos)")


if __name__ == "__main__":
    main()
