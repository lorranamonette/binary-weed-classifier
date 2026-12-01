"""Download 360 street panoramas taken near kudzu sightings and pick the ones for the demo.

    python -m kudzu.demo.fetch_panos --out data/panos --source mapillary --avoid data/street_kudzu
    python -m kudzu.demo.fetch_panos --out data/panos --source mapillary --avoid data/street_kudzu --weights runs/street/best.pt

The first command downloads, the second ranks. iNaturalist gives the coordinates
of confirmed kudzu; the street-imagery service gives a summer panorama taken
within a few tens of metres of one. The detector then looks around each
panorama, and the ones where it boxes the most are written to locations.json,
each opening on the heading with the most kudzu.

--avoid names the folder of labeled street photos the model trained on. A
panorama from one of their drives, or within --clearance metres of one of their
sightings, is left out, so the demo only shows places the model has never seen.

KartaView needs no account but has few panoramas. Mapillary has far more and
needs a free token in the MAPILLARY_TOKEN environment variable
(mapillary.com/dashboard/developers). Both license their photos CC BY-SA 4.0.
"""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from kudzu.config import load_config
from kudzu.data.fetch_inat import API as INAT
from kudzu.data.fetch_street_views import SUMMER, credit, drive, mapillary_pano, metres, sightings
from kudzu.data.panorama import view
from kudzu.detection.detectors import build_detector

Image.MAX_IMAGE_PIXELS = None  # panoramas are far larger than PIL's default safety limit


def kartaview(session, lat, lng, radius):
    data = session.get("https://api.kartaview.org/2.0/photo/", timeout=30, params={
        "lat": lat, "lng": lng, "radius": radius, "projection": "SPHERE", "itemsPerPage": 100}).json()["result"]["data"]
    for p in sorted(data, key=lambda p: float(p["distance"])):
        if int(p["shotDate"][5:7]) in SUMMER:
            return {"id": f"kartaview-{p['id']}", "url": p["imageProcUrl"], "drive": p["sequenceId"],
                    "lat": float(p["lat"]), "lng": float(p["lng"]),
                    "credit": f"KartaView drive {p['sequenceId']}, {p['shotDate'][:10]}, CC BY-SA 4.0"}


def mapillary(session, lat, lng, radius):
    pano = mapillary_pano(session, lat, lng, radius)
    if pano:
        lng, lat = pano["computed_geometry"]["coordinates"]
        return {"id": f"mapillary-{pano['id']}", "url": pano["thumb_original_url"], "drive": drive(pano),
                "lat": lat, "lng": lng, "credit": credit(pano)}


def training_places(session, folder):
    """The drives behind the labeled street photos in folder, and the coordinates of their sightings."""
    names = [Path(name).stem.split("_") for name in json.loads((Path(folder) / "labels.json").read_text())]
    ids = sorted({name[0] for name in names})
    spots = []
    for i in range(0, len(ids), 100):
        results = session.get(f"{INAT}/observations", timeout=60,
                              params={"id": ",".join(ids[i:i + 100]), "per_page": 100}).json()["results"]
        spots += [tuple(map(float, obs["location"].split(","))) for obs in results if obs.get("location")]
        time.sleep(1.1)  # iNaturalist asks for about one request per second
    return {name[1] for name in names}, spots


def unseen(pano, drives, spots, clearance):
    """True if the panorama is on none of the training drives and near none of the training sightings."""
    return pano["drive"] not in drives and all(metres(pano["lat"], pano["lng"], *spot) > clearance for spot in spots)


def best_yaw(pano, detector, step=30):
    """The heading whose view has the largest boxed area, and that area as a fraction of the view."""
    heading, largest = 0.0, 0.0
    for yaw in range(-180, 180, step):
        frame = view(pano, yaw)
        detector.reset()
        area = sum((d.x2 - d.x1) * (d.y2 - d.y1) for d in detector(frame)) / (frame.shape[0] * frame.shape[1])
        if area > largest:
            heading, largest = float(yaw), area
    return heading, largest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", help="rank the panoramas with this model; without it they are only downloaded")
    parser.add_argument("--out", default="data/panos")
    parser.add_argument("--source", choices=["kartaview", "mapillary"], default="kartaview")
    parser.add_argument("--avoid", help="folder of labeled training photos; panoramas of the same places are left out")
    parser.add_argument("--clearance", type=float, default=500, help="metres a panorama must be from every training sighting")
    parser.add_argument("--radius", type=float, default=40, help="metres between the sighting and the camera")
    parser.add_argument("--first-page", type=int, default=1, help="skip the sightings on earlier iNaturalist pages")
    parser.add_argument("--pages", type=int, default=15, help="iNaturalist pages of 200 sightings to try")
    parser.add_argument("--candidates", type=int, default=40, help="stop once this many panoramas are downloaded")
    parser.add_argument("--keep", type=int, default=10, help="how many go into locations.json")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    find = {"kartaview": kartaview, "mapillary": mapillary}[args.source]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "kudzu-detector student project"

    drives, spots = training_places(session, args.avoid) if args.avoid else (set(), [])
    # candidates.json remembers what is already downloaded, so a rerun only ranks again.
    # It is checked against the training places every time, because those grow after a download.
    listing = out / "candidates.json"
    found = [pano for pano in (json.loads(listing.read_text()) if listing.exists() else [])
             if unseen(pano, drives, spots, args.clearance)]
    seen = {pano["id"] for pano in found}
    for _, place, lat, lng in sightings(session, args.pages, args.first_page):
        if len(found) >= args.candidates:
            break
        try:
            pano = find(session, lat, lng, args.radius)
            if pano is None or pano["id"] in seen or not unseen(pano, drives, spots, args.clearance):
                continue
            seen.add(pano["id"])
            image = Image.open(io.BytesIO(session.get(pano.pop("url"), timeout=120).content)).convert("RGB")
        except (requests.RequestException, OSError, KeyError, ValueError):
            continue
        image.thumbnail((6000, 3000))  # sharp enough for a 100 degree view, small enough for any GPU texture
        image.save(out / f"{pano['id']}.jpg", quality=88)
        found.append({**pano, "title": place, "file": f"{pano['id']}.jpg"})
        listing.write_text(json.dumps(found, indent=1))
        print(f"{pano['id']}  {place}", flush=True)

    if not args.weights:
        print(f"{len(found)} panoramas in {out}; run again with --weights to choose the demo locations")
        return
    cfg = load_config(args.config, args.set)
    detector = build_detector(cfg["detect"], args.weights, cfg["data"]["positive_class"], cfg["train"]["device"])
    ranked = []
    for pano in found:
        yaw, area = best_yaw(np.asarray(Image.open(out / pano["file"]).convert("RGB")), detector)
        ranked.append({**pano, "yaw": yaw, "pitch": 0.0, "boxed": round(area, 3)})
        print(f"{pano['id']}  boxed {area:.0%} of the view at yaw {yaw:.0f}", flush=True)
    ranked.sort(key=lambda loc: loc["boxed"], reverse=True)
    (out / "locations.json").write_text(json.dumps(ranked[:args.keep], indent=1))
    print(f"wrote {out / 'locations.json'} with {min(len(ranked), args.keep)} of {len(ranked)} panoramas")


if __name__ == "__main__":
    main()
