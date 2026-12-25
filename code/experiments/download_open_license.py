"""Download the 8 Cleveland CC0 raw images listed in data/open-license/sources.json.

The raw images and generated puzzles are excluded from git (large, regenerable).
Run from jigsaw-project/code:
    python experiments/download_open_license.py
then:
    python experiments/build_open_license.py
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "open-license"
RAW = DATA / "raw"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    sources = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
    for img in sources.get("images", []):
        oid = str(img["object_id"])
        dest = RAW / f"{oid}.jpg"
        if dest.exists() and cv2.imread(str(dest)) is not None:
            print("exists", dest.name)
            continue
        url = img.get("image_url")
        if not url:
            print("skip (no image_url)", oid)
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            dest.write_bytes(r.read())
        im = cv2.imread(str(dest))
        if im is None:
            raise RuntimeError(f"downloaded file is not a readable image: {dest}")
        print("downloaded", dest.name, im.shape)
    print("done; now run: python experiments/build_open_license.py")


if __name__ == "__main__":
    main()
