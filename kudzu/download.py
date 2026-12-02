"""Download the files that are not in git and unpack them into the repository folder.

    python -m kudzu.download          the trained model and the demo panoramas (29 MB)
    python -m kudzu.download data     the training data (1.4 GB)

Both are zip files attached to releases of this repository. The first adds
runs/street/best.pt and data/panos/; the second adds data/inat/, data/street/
and data/street_kudzu/.
"""
import argparse
import tempfile
import zipfile
from pathlib import Path

import requests

RELEASES = "https://github.com/lorranamonette/binary-weed-classifier/releases/download"
FILES = {"demo": "demo-files-v1/kudzu-demo-files.zip", "data": "training-data-v1/kudzu-training-data.zip"}


def fetch(url, folder):
    """Download the zip at url and unpack it into folder."""
    with tempfile.TemporaryFile() as tmp:
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            total, done = int(response.headers.get("content-length", 0)), 0
            for chunk in response.iter_content(1 << 20):
                tmp.write(chunk)
                done += len(chunk)
                print(f"\r{done / 1e6:7.0f} of {total / 1e6:.0f} MB", end="", flush=True)
        print()
        with zipfile.ZipFile(tmp) as archive:
            archive.extractall(folder)
            return len(archive.namelist())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", default="demo", choices=list(FILES))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    print(f"unpacked {fetch(f'{RELEASES}/{FILES[args.what]}', root)} files into {root}")


if __name__ == "__main__":
    main()
