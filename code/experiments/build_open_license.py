"""Build the open-license extra dataset from Cleveland Museum of Art CC0 images.

Prerequisites:
  data/open-license/raw/<id>.jpg       downloaded print JPEGs
  data/open-license/_meta/<id>.json    Cleveland API metadata

Outputs:
  data/open-license/sources.json
  data/open-license/generated/         same layout as the course data
  data/open-license/README.md

Run from jigsaw-project/code:
    python experiments/build_open_license.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "open-license"
RAW = DATA / "raw"
META = DATA / "_meta"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jigsaw.generator import generate_puzzle  # noqa: E402
from jigsaw.io import list_puzzles, load_manifest  # noqa: E402

IDS = [92937, 136510, 108501, 112932, 156283, 155859, 110565, 148753]
GRIDS = [(4, 5), (6, 8), (8, 10)]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_item(obj_id: int) -> dict:
    d = json.loads((META / f"{obj_id}.json").read_text(encoding="utf-8"))
    return d.get("data", d)


def build_sources() -> list[dict]:
    images = []
    for obj_id in IDS:
        item = _load_item(obj_id)
        raw = RAW / f"{obj_id}.jpg"
        if not raw.exists():
            raise FileNotFoundError(raw)
        img = cv2.imread(str(raw), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"cannot read {raw}")
        h, w = img.shape[:2]
        imgs = item.get("images", {})
        print_url = (imgs.get("print") or imgs.get("web") or {}).get("url")
        images.append(
            {
                "object_id": str(obj_id),
                "accession_number": item.get("accession_number"),
                "title": item.get("title"),
                "creators": [c.get("description") for c in item.get("creators", [])],
                "creation_date": item.get("creation_date"),
                "type": item.get("type"),
                "collection": item.get("collection"),
                "license": item.get("share_license_status"),
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "object_url": item.get("url"),
                "image_url": print_url,
                "image_file": str(raw.relative_to(DATA)),
                "width": w,
                "height": h,
                "sha256": _sha256(raw),
            }
        )
    payload = {
        "institution": "Cleveland Museum of Art",
        "open_access_policy": "https://www.clevelandart.org/open-access",
        "license": "CC0 1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "note": "Print JPEGs downloaded from the Cleveland Open Access API; all objects report share_license_status=CC0.",
        "images": images,
    }
    (DATA / "sources.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return images


def generate_dataset(images: list[dict]) -> None:
    out = DATA / "generated"
    for meta in images:
        raw = DATA / meta["image_file"]
        for rows, cols in GRIDS:
            seed = 20261209 + (int(meta["object_id"]) % 100000)
            generate_puzzle(
                raw,
                rows,
                cols,
                out,
                seed=seed,
                save_reference=True,
                crop="center",
            )
    manifest = load_manifest(out)
    print(f"generated {len(manifest)} puzzles from {len(images)} images")
    print(f"pieces: {sum(m.piece_count for m in manifest.values())}")
    print("puzzles:", ", ".join(sorted(manifest)))


def write_readme(images: list[dict]) -> None:
    lines = [
        "# Open-license extra dataset",
        "",
        "8 CC0 images from the **Cleveland Museum of Art Open Access** collection,",
        "each split into 4×5, 6×8 and 8×10 puzzles. The course data is untouched;",
        "this directory is an independent external set.",
        "",
        "## Provenance / license",
        "",
        "All images are CC0 1.0. Source pages and image URLs are in `sources.json`.",
        "The generated puzzles keep the original coordinates in",
        "`generated/ground_truth.csv` and each `generated/puzzles/<id>/manifest.json`",
        "(row, col, x, y, width, height, seed, crop).",
        "",
        "| object | title | creator | type | license | source |",
        "|---|---|---|---|---|---|",
    ]
    for m in images:
        creators = "; ".join(x for x in m["creators"] if x)
        lines.append(
            f"| {m['object_id']} | {m['title']} | {creators} | {m['type']} | "
            f"{m['license']} | {m['object_url']} |"
        )
    lines += [
        "",
        "## Reproduce",
        "",
        "```bash",
        "cd code",
        "python experiments/build_open_license.py",
        "python -m jigsaw.cli --data-root ../data/open-license/generated \\",
        "  run-suite --methods l1_bb,mgc_bb,mgc_pointer,mgc_portfolio,lp \\",
        "  --out ../results/extra",
        "```",
        "",
        "Learned external test uses the model trained on the original 23 Met images:",
        "",
        "```bash",
        "python -m jigsaw.cli --data-root ../data/open-license/generated \\",
        "  run-suite --methods learned --model ../results/learned_model.joblib \\",
        "  --out ../results/extra_learned",
        "```",
        "",
        "> Note: the learned model was trained on the original 23 Met paintings only;",
        "> these 8 Cleveland images are unseen sources, so this is an external test.",
    ]
    (DATA / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    images = build_sources()
    generate_dataset(images)
    write_readme(images)
    print(f"wrote {DATA/'sources.json'} and {DATA/'README.md'}")


if __name__ == "__main__":
    main()
