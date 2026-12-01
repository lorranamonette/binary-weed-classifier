"""Cut labeled street photos into kudzu and "other" tiles.

    python -m kudzu.data.street_tiles data/street_kudzu

Reads <folder>/photos/*.jpg (1280x720 street photos taken near kudzu sightings)
and <folder>/labels.json, which lists for each photo the cells of a 5x3 grid
that are mostly kudzu and the cells too unclear to use:

    {"<sighting>_<drive>_<photo>.jpg": {"kudzu": [8, 9, 13], "unsure": [4]}}

Cells are numbered left to right, top to bottom. Every cell not listed is
"other"; unsure cells are skipped. Writes <folder>/kudzu/, <folder>/other/ and
manifest.csv.

Nearby sightings are often photographed by the same drive, and one drive can
pass several sightings. Sightings linked through a shared drive get the same
group, so no stretch of road ends up in both train and test.
"""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image

COLUMNS, SIDE = 5, 240


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    args = parser.parse_args()

    root = Path(args.folder)
    for label in ("kudzu", "other"):
        (root / label).mkdir(exist_ok=True)

    labels = json.loads((root / "labels.json").read_text())
    parent = {}

    def find(node):
        while parent.setdefault(node, node) != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for name in labels:
        sighting, drive, _ = Path(name).stem.split("_")
        parent[find("sighting" + sighting)] = find("drive" + drive)

    rows, seen = [], set()
    for name, cells in sorted(labels.items()):
        sighting, _, photo_id = Path(name).stem.split("_")
        if photo_id in seen:  # the same photo was downloaded for two nearby sightings
            continue
        seen.add(photo_id)
        photo = Image.open(root / "photos" / name).convert("RGB").resize((1280, 720))
        group = f"place/{find('sighting' + sighting)}"
        for cell in range(15):
            if cell in cells["unsure"]:
                continue
            label = "kudzu" if cell in cells["kudzu"] else "other"
            x, y = cell % COLUMNS * SIDE, cell // COLUMNS * SIDE
            rel = f"{label}/{photo_id}_{cell}.jpg"
            photo.crop((x, y, x + SIDE, y + SIDE)).save(root / rel, quality=90)
            rows.append({"path": rel, "label": label, "group": group, "source": "street-near",
                         "taxon": "Pueraria montana" if label == "kudzu" else "street scene"})

    with open(root / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    kudzu = sum(row["label"] == "kudzu" for row in rows)
    print(f"wrote {root / 'manifest.csv'}: {kudzu} kudzu and {len(rows) - kudzu} other tiles "
          f"from {len({row['group'] for row in rows})} places")


if __name__ == "__main__":
    main()
