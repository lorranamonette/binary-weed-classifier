"""Download research-grade iNaturalist photos of kudzu and the plants it gets confused with.

    python -m kudzu.data.fetch_inat --out data/inat --scale 0.05      # small test run first
    python -m kudzu.data.fetch_inat --out data/inat --place "United States"

Writes data/inat/<label>/<photo_id>.jpg, data/inat/manifest.csv and
data/inat/attribution.csv. iNaturalist photos belong to the people who took
them; keep attribution.csv with any report or demo that shows them.

These are phone photos taken by people walking around outside, which is
close to what the project's camera will see. Rerunning skips files that are
already downloaded.

Stays inside iNaturalist's published API limits (about one request per
second, under 10,000 a day) and stops well short of their media caps.
"""
import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import requests

API = "https://api.inaturalist.org/v1"
ALLOWED_LICENSES = {"cc0", "cc-by", "cc-by-nc", "cc-by-sa", "cc-by-nc-sa"}
# Kudzu leaves die at the first frost, so winter "kudzu" photos are bare brown
# vines. Use the same months for every class, otherwise the model can learn
# "green means kudzu, brown means not" from the season alone.
GROWING_SEASON = "5,6,7,8,9,10"
MAX_BYTES = 4 * 1024 ** 3  # iNat may block over 5 GB of media per hour

# (label, iNaturalist scientific name, photos to download)
TAXA = [
    ("kudzu", "Pueraria montana", 2000),
    # three leaflets and/or the same vine habit: the mistakes that matter
    ("lookalike", "Toxicodendron radicans", 300),       # poison ivy
    ("lookalike", "Amphicarpaea bracteata", 300),       # American hog-peanut
    ("lookalike", "Vitis", 300),                        # wild grapes
    ("lookalike", "Sicyos angulatus", 200),             # bur cucumber
    ("lookalike", "Parthenocissus quinquefolia", 200),  # Virginia creeper
    ("lookalike", "Acer negundo", 200),                 # boxelder (seedlings have 3 leaflets)
    ("lookalike", "Rubus", 200),                        # blackberries, raspberries
    # what a camera in a yard or on a trail sees the rest of the time
    ("other", "Hedera helix", 200),                     # English ivy
    ("other", "Lonicera japonica", 200),                # Japanese honeysuckle
    ("other", "Rosa multiflora", 200),
    ("other", "Trifolium", 200),                        # clovers
    ("other", "Poaceae", 400),                          # grasses
    ("other", "Glechoma hederacea", 200),               # ground ivy
    ("other", "Taraxacum officinale", 200),             # dandelion
]


class Api:
    def __init__(self, delay=1.1):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "kudzu-detector student project"
        self.delay = delay
        self.last_call = 0.0

    def get(self, endpoint, **params):
        for attempt in range(5):
            wait = self.delay - (time.time() - self.last_call)
            if wait > 0:
                time.sleep(wait)
            response = self.session.get(f"{API}/{endpoint}", params=params, timeout=30)
            self.last_call = time.time()
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(15 * (attempt + 1))  # back off; we're being told to slow down
                continue
            response.raise_for_status()
            return response.json()
        response.raise_for_status()
        raise RuntimeError(f"giving up on {endpoint} after repeated {response.status_code}s")


def find_taxon(api, name):
    for taxon in api.get("taxa", q=name, per_page=30)["results"]:
        if taxon["name"].lower() == name.lower():
            return taxon["id"]
    raise LookupError(f"no iNaturalist taxon named exactly {name!r}")


def find_place(api, name):
    results = api.get("places/autocomplete", q=name)["results"]
    if not results:
        raise LookupError(f"no iNaturalist place matching {name!r}")
    # autocomplete ranks "United States Minor Outlying Islands" above "United States"
    place = next((r for r in results if r["name"].lower() == name.lower()), results[0])
    print(f"using place: {place['display_name']} (id {place['id']}); check this is the one you meant")
    return place["id"]


def observations(api, taxon_id, place_id=None):
    """Research-grade observations with openly licensed photos, newest first."""
    params = {
        "taxon_id": taxon_id,
        "quality_grade": "research",  # at least two people agreed on the ID
        "photos": "true",
        "photo_license": ",".join(sorted(ALLOWED_LICENSES)),
        "month": GROWING_SEASON,
        "order_by": "id",
        "order": "desc",
        "per_page": 200,
    }
    if place_id:
        params["place_id"] = place_id
    while True:
        results = api.get("observations", **params)["results"]
        if not results:
            return
        yield from results
        # id_below pages past iNat's 10,000-result limit on page numbers
        params["id_below"] = results[-1]["id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/inat")
    parser.add_argument("--place", help='limit to an iNaturalist place, e.g. "Virginia" or "United States"')
    parser.add_argument("--scale", type=float, default=1.0, help="multiply every photo count, e.g. 0.05 for a test")
    parser.add_argument("--size", default="medium", choices=["small", "medium", "large"],
                        help="medium is 500px on the long side, plenty for 224px training")
    parser.add_argument("--max-per-user", type=int, default=25,
                        help="cap per photographer per taxon so a few prolific users don't dominate")
    parser.add_argument("--photos-per-obs", type=int, default=2)
    args = parser.parse_args()

    out = Path(args.out)
    api = Api()
    place_id = find_place(api, args.place) if args.place else None

    manifest, attribution = [], []
    seen_photos = set()
    total_bytes = 0
    for label, name, count in TAXA:
        target = max(1, int(count * args.scale))
        (out / label).mkdir(parents=True, exist_ok=True)
        taxon_id = find_taxon(api, name)
        per_user = Counter()
        got = 0

        for obs in observations(api, taxon_id, place_id):
            user = obs["user"]["id"]
            if per_user[user] >= args.max_per_user:
                continue
            photos = [p for p in obs["photos"] if p.get("license_code") in ALLOWED_LICENSES]
            for photo in photos[:args.photos_per_obs]:
                if photo["id"] in seen_photos:
                    continue
                seen_photos.add(photo["id"])
                rel = f"{label}/{photo['id']}.jpg"
                dest = out / rel
                if not dest.exists():
                    url = photo["url"].replace("/square.", f"/{args.size}.")
                    response = api.session.get(url, timeout=60)
                    response.raise_for_status()
                    dest.write_bytes(response.content)
                    total_bytes += len(response.content)
                    time.sleep(0.2)

                manifest.append({
                    "path": rel, "label": label,
                    # Group by photographer: one person's photos are often the
                    # same patch on the same day, so they stay in one split.
                    "group": f"inat-user/{user}",
                    "source": "inat", "taxon": name,
                })
                attribution.append({
                    "path": rel,
                    "observation": f"https://www.inaturalist.org/observations/{obs['id']}",
                    "license": photo["license_code"],
                    "attribution": photo.get("attribution", ""),
                })
                got += 1
                per_user[user] += 1
                if got >= target or per_user[user] >= args.max_per_user:
                    break

            if got >= target or total_bytes > MAX_BYTES:
                break

        print(f"{label:9s} {name:30s} {got:5d} photos  ({total_bytes / 1e6:.0f} MB downloaded so far)")
        if total_bytes > MAX_BYTES:
            print("stopping: close to iNaturalist's hourly media limit. Rerun in an hour to continue.")
            break

    if not manifest:
        raise SystemExit("nothing downloaded; check --place and your connection")
    for filename, rows in (("manifest.csv", manifest), ("attribution.csv", attribution)):
        with open(out / filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"wrote {out / 'manifest.csv'} ({len(manifest)} images)")


if __name__ == "__main__":
    main()
