"""Build a manifest CSV from a folder of labeled images.

    data/field/
        kudzu/  walk_01/IMG_0001.jpg ...
        other/  walk_01/IMG_0042.jpg ...

    python -m kudzu.data.build_manifest data/field --out data/field/manifest.csv --source field

Subfolders under each label folder become groups (one walk, one site, one
video), so everything from a session lands in the same split. Use
--split test to reserve a whole folder as test data, e.g. footage from a
yard the model never trained on.
"""
import argparse
from pathlib import Path

from kudzu.data.manifests import manifest_from_folder
from kudzu.data.images import load_image


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", help="folder containing one subfolder per label")
    parser.add_argument("--out", required=True, help="where to write the manifest CSV")
    parser.add_argument("--source", default="", help="tag for these images, e.g. field or inat")
    parser.add_argument("--split", choices=["train", "val", "test"], help="force every row into one split")
    parser.add_argument("--verify", action="store_true", help="open every image and drop broken ones")
    args = parser.parse_args()

    out = Path(args.out)
    df = manifest_from_folder(args.root, out, args.source)
    if args.split:
        df["split"] = args.split

    if args.verify:
        broken = []
        for i, rel in enumerate(df["path"]):
            try:
                load_image(out.parent / rel)
            except Exception as e:  # PIL raises several different types
                broken.append(i)
                print(f"broken: {rel} ({e})")
        df = df.drop(index=broken)

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows to {out}")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
