"""Download street views that face confirmed kudzu, ready to be labeled.

    python -m kudzu.data.fetch_street_views --out data/street_kudzu --panoramas 110 --first-page 5

iNaturalist gives the coordinates of confirmed kudzu sightings. For each one,
Mapillary is asked for a 360 panorama taken in summer within 40 m. Three
1280x720 views are cut from it: one facing the sighting and one 120 degrees to
either side, so the kudzu is in view even if the camera's compass was off.

Writes <out>/photos/<sighting>_<drive>_<image>v<n>.jpg, the naming
kudzu.data.street_tiles expects, and adds to <out>/attribution.csv. Mark the
kudzu cells of each view in <out>/labels.json, then run street_tiles.

Needs a free Mapillary token in the MAPILLARY_TOKEN environment variable
(mapillary.com/dashboard/developers). Mapillary photos are CC BY-SA 4.0.
"""
import argparse
import csv
import io
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from kudzu.data.fetch_inat import API as INAT
from kudzu.data.panorama import view

SUMMER = {6, 7, 8, 9}
Image.MAX_IMAGE_PIXELS = None  # panoramas are far larger than PIL's default safety limit


def sightings(session, pages, first_page=1):
    """(id, place name, latitude, longitude) of research-grade kudzu sightings located to within 15 m."""
    taxon = next(t["id"] for t in session.get(f"{INAT}/taxa", params={"q": "Pueraria montana"}, timeout=30).json()["results"]
                 if t["name"] == "Pueraria montana")
    for page in range(first_page, first_page + pages):
        results = session.get(f"{INAT}/observations", timeout=60, params={
            "taxon_id": taxon, "quality_grade": "research", "geoprivacy": "open", "acc_below": 15,
            "month": "6,7,8,9", "per_page": 200, "page": page, "order_by": "votes"}).json()["results"]
        for obs in results:
            if obs.get("location"):
                yield (obs["id"], obs.get("place_guess") or obs["location"], *map(float, obs["location"].split(",")))
        time.sleep(1.1)  # iNaturalist asks for about one request per second


def mapillary_pano(session, lat, lng, radius):
    """The first summer panorama Mapillary lists within radius metres, or None."""
    # exit here: the callers skip a sighting on KeyError, which would hide a missing token
    token = os.environ.get("MAPILLARY_TOKEN") or sys.exit("set MAPILLARY_TOKEN first (mapillary.com/dashboard/developers)")
    d = radius / 111_000  # metres to degrees of latitude
    # the token goes in a header so it never appears in a URL
    data = session.get("https://graph.mapillary.com/images", timeout=30,
                       headers={"Authorization": f"OAuth {token}"}, params={
        "is_pano": "true", "limit": 20, "bbox": f"{lng - d},{lat - d},{lng + d},{lat + d}",
        "fields": "id,captured_at,creator,sequence,computed_geometry,computed_compass_angle,thumb_original_url"}).json()["data"]
    for pano in data:
        if time.gmtime(pano["captured_at"] / 1000).tm_mon in SUMMER:
            return pano


def credit(pano):
    taken = time.strftime("%Y-%m-%d", time.gmtime(pano["captured_at"] / 1000))
    return f"{pano.get('creator', {}).get('username', 'unknown')}, Mapillary, {taken}, CC BY-SA 4.0"


def drive(pano):
    """The drive a panorama belongs to, as letters and digits only so it can go in a file name."""
    return re.sub("[^0-9A-Za-z]", "", pano["sequence"])


def metres(lat1, lng1, lat2, lng2):
    """Distance between two points that are close enough to ignore the Earth's curve."""
    return 6_371_000 * math.hypot(math.radians(lat2 - lat1), math.radians(lng2 - lng1) * math.cos(math.radians(lat1)))


def bearing(lat1, lng1, lat2, lng2):
    """Compass direction in degrees from the first point to the second."""
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lng2 - lng1)
    return math.degrees(math.atan2(math.sin(dl) * math.cos(p2),
                                   math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/street_kudzu")
    parser.add_argument("--panoramas", type=int, default=110)
    parser.add_argument("--radius", type=float, default=40, help="metres between the sighting and the camera")
    parser.add_argument("--first-page", type=int, default=1, help="skip the sightings on earlier iNaturalist pages")
    parser.add_argument("--pages", type=int, default=30, help="iNaturalist pages of 200 sightings to try")
    args = parser.parse_args()

    out = Path(args.out)
    (out / "photos").mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "kudzu-detector student project"

    credits, seen = [], set()
    for sighting, place, lat, lng in sightings(session, args.pages, args.first_page):
        if len(credits) >= args.panoramas:
            break
        try:
            pano = mapillary_pano(session, lat, lng, args.radius)
            if pano is None or pano["id"] in seen:
                continue
            seen.add(pano["id"])
            camera_lng, camera_lat = pano["computed_geometry"]["coordinates"]
            image = np.asarray(Image.open(io.BytesIO(session.get(pano["thumb_original_url"], timeout=120).content)).convert("RGB"))
        except (requests.RequestException, OSError, KeyError, ValueError):
            continue
        # the middle of a panorama faces the camera's compass angle
        toward = bearing(camera_lat, camera_lng, lat, lng) - pano.get("computed_compass_angle", 0)
        for n, turn in enumerate((0, 120, -120)):
            Image.fromarray(view(image, toward + turn)).save(out / "photos" / f"{sighting}_{drive(pano)}_{pano['id']}v{n}.jpg", quality=90)
        credits.append({"photo_id": pano["id"], "sighting": sighting, "place": place, "credit": credit(pano),
                        "url": f"https://www.mapillary.com/app/?pKey={pano['id']}"})
        print(f"{len(credits):3d}  {pano['id']}  {place}", flush=True)

    listing = out / "attribution.csv"
    new_file = not listing.exists()
    with open(listing, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(credits[0]))
        if new_file:
            writer.writeheader()
        writer.writerows(credits)
    print(f"wrote {3 * len(credits)} views from {len(credits)} panoramas to {out / 'photos'}")


if __name__ == "__main__":
    main()
