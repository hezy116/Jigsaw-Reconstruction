"""Build the Real-World 4-Domain Benchmark v2 under data/benchmark_v2/.

Domains (12 CC0 images per domain: 6 train, 6 test; plus extra Met/Cleveland art train):
  - art:          classical paintings (reused from local CC0 Met/Cleveland sources)
  - architecture: facades, cathedrals, colonnades, interiors (real repeating structures)
  - document:     historical manuscripts, calligraphy, maps, printed pages
  - natural:      landscapes, seascapes, mountains, sky/water scenes

Suites generated under data/benchmark_v2/suites/:
  - clean_4domain: 24 test objects x (4x5, 6x8, 8x10) = 72 puzzles
  - gap_ladder/gap_{0,2,4,8,12}: 24 test objects x 6x8 with erosion e=0,1,2,4,6 px
  - piece_drift: 24 test objects x 6x8 (per-piece brightness/color/tilt/JPEG/noise)
  - shred_strip: 16 test objects (4/domain) x (1x16, 2x12) = 32 puzzles
  - jitter_crop: 16 test objects (4/domain) x 6x8 = 16 puzzles (+-2 px crop jitter)

Also builds data/benchmark_v2/train_clean/ for train objects x (4x5, 6x8, 8x10).

Run from jigsaw-project/code:
    python experiments/build_benchmark_v2.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "benchmark_v2"
RAW_OUT = OUT / "raw"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jigsaw.stress import (  # noqa: E402
    _center_crop,
    _illumination,
    _jpeg,
    _limit_side,
    _reset_root,
    _seed,
    load_sources,
    write_puzzle,
)

UA = {"User-Agent": "CS182-JigsawBenchmark/2.0 (academic research; CC0)"}

ART_TEST_IDS = ["435617", "436879", "437189", "437328", "92937", "108501"]
ART_TRAIN_CORE_IDS = ["437700", "437984", "436708", "437378", "112932", "155859"]

CLEVELAND_QUERIES = {
    "architecture": [
        {"q": "cathedral facade"},
        {"q": "architecture interior"},
        {"q": "colonnade palace"},
        {"q": "bridge street building"},
        {"q": "architecture", "type": "Photograph"},
        {"q": "church temple architecture"},
    ],
    "document": [
        {"type": "Manuscript", "q": "page"},
        {"type": "Manuscript", "q": "calligraphy"},
        {"q": "manuscript folio"},
        {"q": "printed book page"},
        {"q": "antique map"},
        {"q": "handwritten letter"},
    ],
    "natural": [
        {"q": "mountain landscape"},
        {"q": "seascape ocean"},
        {"q": "river sky landscape"},
        {"q": "forest trees", "type": "Photograph"},
        {"q": "sunset clouds landscape"},
        {"q": "waterfall valley"},
    ],
}

WIKIMEDIA_QUERIES = {
    "architecture": ["Cathedral_facade", "Neoclassical_facade", "Colonnade"],
    "document": ["Illuminated_manuscript_page", "Antique_world_map", "Calligraphy_page"],
    "natural": ["Mountain_landscape_sky", "Ocean_seascape_horizon", "Forest_river"],
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_json(url: str, timeout: int = 20) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _download_valid_image(url: str, dest: Path) -> tuple[int, int] | None:
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        if min(h, w) < 480:
            return None
        aspect = w / max(1, h)
        if aspect < 0.45 or aspect > 2.2:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if float(gray.std()) < 15.0:
            return None
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return h, w
    except Exception:
        return None


def _collect_cleveland_domain(domain: str, target_n: int, used_ids: set[str]) -> list[dict]:
    items: list[dict] = []
    for q_params in CLEVELAND_QUERIES[domain]:
        if len(items) >= target_n:
            break
        params = {"cc0": "1", "has_image": "1", "limit": "35", **q_params}
        url = "https://openaccess-api.clevelandart.org/api/artworks/?" + urllib.parse.urlencode(params)
        try:
            data = _fetch_json(url).get("data", [])
        except Exception as exc:
            print(f"  [warn] cleveland query failed ({domain} {q_params}): {exc}")
            continue
        for row in data:
            if len(items) >= target_n:
                break
            oid = str(row.get("id", ""))
            if not oid or oid in used_ids:
                continue
            imgs = row.get("images") or {}
            web = imgs.get("web") or {}
            prt = imgs.get("print") or {}
            img_url = web.get("url") or prt.get("url")
            if not img_url:
                continue
            dest = RAW_OUT / domain / f"{oid}.jpg"
            if dest.exists():
                im = cv2.imread(str(dest), cv2.IMREAD_COLOR)
                if im is not None and min(im.shape[:2]) >= 480:
                    hw = im.shape[:2]
                else:
                    hw = _download_valid_image(img_url, dest)
            else:
                hw = _download_valid_image(img_url, dest)
                if hw is None and prt.get("url") and prt.get("url") != img_url:
                    img_url = prt["url"]
                    hw = _download_valid_image(img_url, dest)
            if hw is None:
                continue
            used_ids.add(oid)
            creators = [c.get("description", "") for c in (row.get("creators") or []) if c.get("description")]
            items.append(
                {
                    "object_id": oid,
                    "domain": domain,
                    "title": row.get("title", ""),
                    "creator": "; ".join(creators),
                    "type": row.get("type", ""),
                    "institution": "Cleveland Museum of Art",
                    "license": "CC0 1.0",
                    "object_url": row.get("url", ""),
                    "image_url": img_url,
                    "raw_path": str(dest.relative_to(OUT)).replace("\\", "/"),
                    "height": int(hw[0]),
                    "width": int(hw[1]),
                    "sha256": _sha256(dest),
                }
            )
            print(f"  [{domain}] {len(items)}/{target_n} -> {oid} ({hw[1]}x{hw[0]})")
    return items


def _collect_wikimedia_fallback(domain: str, items: list[dict], target_n: int, used_ids: set[str]) -> list[dict]:
    for query in WIKIMEDIA_QUERIES.get(domain, []):
        if len(items) >= target_n:
            break
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrnamespace": "6",
            "gsrlimit": "15",
            "prop": "imageinfo",
            "iiprop": "url|size|extmetadata",
            "iiurlwidth": "1024",
            "format": "json",
        }
        url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
        try:
            pages = (_fetch_json(url).get("query") or {}).get("pages", {})
        except Exception as exc:
            print(f"  [warn] wikimedia fallback failed ({domain}): {exc}")
            continue
        for pid, page in pages.items():
            if len(items) >= target_n:
                break
            oid = f"wm_{pid}"
            if oid in used_ids:
                continue
            ii = (page.get("imageinfo") or [{}])[0]
            meta = ii.get("extmetadata") or {}
            lic = (meta.get("LicenseShortName") or {}).get("value", "")
            if not any(k in lic.upper() for k in ("CC0", "PD", "PUBLIC DOMAIN")):
                continue
            img_url = ii.get("thumburl") or ii.get("url")
            if not img_url:
                continue
            dest = RAW_OUT / domain / f"{oid}.jpg"
            hw = _download_valid_image(img_url, dest)
            if hw is None:
                continue
            used_ids.add(oid)
            items.append(
                {
                    "object_id": oid,
                    "domain": domain,
                    "title": page.get("title", ""),
                    "creator": "",
                    "type": "Wikimedia",
                    "institution": "Wikimedia Commons",
                    "license": lic or "CC0 / Public Domain",
                    "object_url": ii.get("descriptionurl", ""),
                    "image_url": img_url,
                    "raw_path": str(dest.relative_to(OUT)).replace("\\", "/"),
                    "height": int(hw[0]),
                    "width": int(hw[1]),
                    "sha256": _sha256(dest),
                }
            )
            print(f"  [{domain} wm] {len(items)}/{target_n} -> {oid}")
    return items


def curate_sources() -> tuple[list[dict], dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    local_sources = load_sources()
    used_ids = set(local_sources.keys())

    all_records: list[dict] = []
    domain_splits: dict[str, dict[str, list[str]]] = {}

    # 1. Art domain from local CC0 sources
    art_records: list[dict] = []
    for role, id_list in [("test", ART_TEST_IDS), ("train", ART_TRAIN_CORE_IDS)]:
        for oid in id_list:
            s = local_sources[oid]
            dest = RAW_OUT / "art" / f"{oid}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copy2(s.raw_path, dest)
            im = cv2.imread(str(dest), cv2.IMREAD_COLOR)
            h, w = im.shape[:2]
            art_records.append(
                {
                    "object_id": oid,
                    "domain": "art",
                    "role": role,
                    "title": s.title,
                    "creator": s.creator,
                    "type": "Painting",
                    "institution": "Met Museum" if s.dataset == "met" else "Cleveland Museum of Art",
                    "license": s.license,
                    "object_url": s.object_url,
                    "image_url": "",
                    "raw_path": str(dest.relative_to(OUT)).replace("\\", "/"),
                    "height": int(h),
                    "width": int(w),
                    "sha256": _sha256(dest),
                }
            )
    # Also include extra unused Met/Cleveland paintings in art train pool
    extra_art_ids = sorted(set(local_sources.keys()) - set(ART_TEST_IDS) - set(ART_TRAIN_CORE_IDS))
    for oid in extra_art_ids:
        s = local_sources[oid]
        dest = RAW_OUT / "art" / f"{oid}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(s.raw_path, dest)
        im = cv2.imread(str(dest), cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        art_records.append(
            {
                "object_id": oid,
                "domain": "art",
                "role": "train",
                "title": s.title,
                "creator": s.creator,
                "type": "Painting",
                "institution": "Met Museum" if s.dataset == "met" else "Cleveland Museum of Art",
                "license": s.license,
                "object_url": s.object_url,
                "image_url": "",
                "raw_path": str(dest.relative_to(OUT)).replace("\\", "/"),
                "height": int(h),
                "width": int(w),
                "sha256": _sha256(dest),
            }
        )
    all_records.extend(art_records)
    domain_splits["art"] = {
        "train": [r["object_id"] for r in art_records if r["role"] == "train"],
        "test": list(ART_TEST_IDS),
    }

    # 2. Three new real-world domains via Cleveland CC0 API (+ Wikimedia fallback)
    for domain in ["architecture", "document", "natural"]:
        print(f"Curating domain={domain}...")
        items = _collect_cleveland_domain(domain, 12, used_ids)
        if len(items) < 12:
            items = _collect_wikimedia_fallback(domain, items, 12, used_ids)
        if len(items) < 8:
            raise RuntimeError(f"Only collected {len(items)} images for {domain}")
        # Assign 6 to test, rest to train
        n_test = min(6, len(items) // 2)
        for idx, rec in enumerate(items):
            rec["role"] = "test" if idx < n_test else "train"
        all_records.extend(items)
        domain_splits[domain] = {
            "train": [r["object_id"] for r in items if r["role"] == "train"],
            "test": [r["object_id"] for r in items if r["role"] == "test"],
        }

    train_all = sorted({oid for d in domain_splits.values() for oid in d["train"]})
    test_all = sorted({oid for d in domain_splits.values() for oid in d["test"]})
    assert len(set(train_all) & set(test_all)) == 0, "Train/test object leakage detected!"

    sources_payload = {
        "name": "Real-World 4-Domain Jigsaw Benchmark v2",
        "domains": ["art", "architecture", "document", "natural"],
        "n_total_images": len(all_records),
        "n_train_objects": len(train_all),
        "n_test_objects": len(test_all),
        "images": all_records,
    }
    (OUT / "sources.json").write_text(json.dumps(sources_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    splits_payload = {
        "schema_version": "2.0",
        "group_key": "object_id",
        "domain_splits": domain_splits,
        "train_objects": train_all,
        "test_objects": test_all,
        "axes": {
            "axis1_in_domain": {
                "train_objects": train_all,
                "test_objects": test_all,
                "suite": "suites/clean_4domain",
            },
            "axis2_cross_domain_art_to_others": {
                "train_objects": domain_splits["art"]["train"],
                "test_objects": sorted(
                    domain_splits["architecture"]["test"]
                    + domain_splits["document"]["test"]
                    + domain_splits["natural"]["test"]
                ),
                "suite": "suites/clean_4domain",
            },
            "axis3_physical_gap_scaling": {
                "train_objects": train_all,
                "test_objects": test_all,
                "suites": [f"suites/gap_ladder/gap_{g}" for g in [0, 2, 4, 8, 12]],
            },
            "axis4_per_piece_drift": {
                "train_objects": train_all,
                "test_objects": test_all,
                "suite": "suites/piece_drift",
            },
            "axis5_structural_ambiguity": {
                "train_objects": train_all,
                "test_objects": test_all,
                "suites": ["suites/shred_strip", "suites/jitter_crop"],
            },
        },
    }
    (OUT / "splits_5axis.json").write_text(json.dumps(splits_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return all_records, domain_splits


def _write_sources_subset(root: Path, recs: list[dict]) -> None:
    (root / "sources.json").write_text(
        json.dumps({"images": recs}, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _apply_piece_drift(tile: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Independently perturb each piece (brightness, color temp, tilt, JPEG, noise)."""
    f = tile.astype(np.float32)
    bright = float(rng.uniform(0.82, 1.18))
    gains = rng.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
    f = f * bright * gains
    h, w = f.shape[:2]
    if rng.random() < 0.5:
        ramp = np.linspace(0.92, 1.08, w, dtype=np.float32)[None, :, None]
    else:
        ramp = np.linspace(0.92, 1.08, h, dtype=np.float32)[:, None, None]
    if rng.random() < 0.5:
        ramp = ramp[:, ::-1, :] if ramp.shape[1] > 1 else ramp[::-1, :, :]
    f = np.clip(f * ramp, 0, 255).astype(np.uint8)
    q = int(rng.integers(50, 86))
    f = _jpeg(f, q)
    noise = rng.normal(0.0, 6.0, size=f.shape).astype(np.float32)
    return np.clip(f.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _write_custom_piece_puzzle(
    root: Path,
    oid: str,
    rows: int,
    cols: int,
    pieces_in_grid: dict[tuple[int, int], np.ndarray],
    ref_img: np.ndarray,
    *,
    seed: int,
    extra: dict | None = None,
) -> str:
    """Write a puzzle from pre-sliced/perturbed (r,c) tiles using standard layout."""
    from jigsaw.stress import GT_FIELDS, PUZZLE_FIELDS, _replace_rows

    pid = f"{oid}_{rows}x{cols}"
    puzzle_dir = root / "puzzles" / pid
    shutil.rmtree(puzzle_dir, ignore_errors=True)
    piece_dir = puzzle_dir / "pieces"
    piece_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    order = rng.permutation(rows * cols)
    sample = next(iter(pieces_in_grid.values()))
    ph, pw = sample.shape[:2]
    records = []
    gt_rows = []
    for rank, cell_idx in enumerate(order):
        r, c = divmod(int(cell_idx), cols)
        tile = pieces_in_grid[(r, c)]
        name = f"piece_{rank + 1:03d}"
        rel = f"pieces/{name}.png"
        cv2.imwrite(str(puzzle_dir / rel), tile)
        records.append(
            {
                "piece_id": rank + 1,
                "file": rel,
                "row": r,
                "col": c,
                "x": c * pw,
                "y": r * ph,
                "width": pw,
                "height": ph,
                "shuffle_index": rank,
            }
        )
        gt_rows.append(
            {
                "puzzle_id": pid,
                "object_id": oid,
                "piece_id": name,
                "piece_file": f"puzzles/{pid}/{rel}",
                "row": r,
                "col": c,
                "x": c * pw,
                "y": r * ph,
                "width": pw,
                "height": ph,
            }
        )
    ref_rel = f"references/{pid}.jpg"
    ref_path = root / ref_rel
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ref_path), ref_img, [cv2.IMWRITE_JPEG_QUALITY, 90])

    manifest = {
        "puzzle_id": pid,
        "object_id": oid,
        "grid": [rows, cols],
        "piece_size": [ph, pw],
        "cell_size": [ph, pw],
        "seed": seed,
        "reference_file": ref_rel,
        "pieces": sorted(records, key=lambda x: x["piece_id"]),
    }
    if extra:
        manifest.update(extra)
    (puzzle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    _replace_rows(
        root / "puzzles.csv",
        pid,
        [
            {
                "puzzle_id": pid,
                "object_id": oid,
                "grid_rows": rows,
                "grid_cols": cols,
                "piece_count": rows * cols,
                "reference_file": ref_rel,
                "reference_width": ref_img.shape[1],
                "reference_height": ref_img.shape[0],
            }
        ],
        PUZZLE_FIELDS,
    )
    _replace_rows(root / "ground_truth.csv", pid, gt_rows, GT_FIELDS)
    return pid


def build_all_suites(records: list[dict], domain_splits: dict) -> None:
    by_oid = {r["object_id"]: r for r in records}
    train_recs = [r for r in records if r["role"] == "train"]
    test_recs = [r for r in records if r["role"] == "test"]
    suites_dir = OUT / "suites"

    def read_img(rec: dict) -> np.ndarray:
        im = cv2.imread(str(OUT / rec["raw_path"]), cv2.IMREAD_COLOR)
        if im is None:
            raise OSError(rec["raw_path"])
        return _limit_side(im, 1024)

    # 1. train_clean
    train_root = OUT / "train_clean"
    _reset_root(train_root)
    _write_sources_subset(train_root, train_recs)
    for rec in train_recs:
        img = read_img(rec)
        for rows, cols in [(4, 5), (6, 8), (8, 10)]:
            cropped = _center_crop(img, rows, cols)
            write_puzzle(
                train_root,
                rec["object_id"],
                rows,
                cols,
                cropped,
                seed=_seed(rec["object_id"], rows, cols),
                extra={"domain": rec["domain"], "role": "train"},
            )
    print(f"train_clean: {len(train_recs)*3} puzzles")

    # 2. clean_4domain
    clean_root = suites_dir / "clean_4domain"
    _reset_root(clean_root)
    _write_sources_subset(clean_root, test_recs)
    for rec in test_recs:
        img = read_img(rec)
        for rows, cols in [(4, 5), (6, 8), (8, 10)]:
            cropped = _center_crop(img, rows, cols)
            write_puzzle(
                clean_root,
                rec["object_id"],
                rows,
                cols,
                cropped,
                seed=_seed(rec["object_id"], rows, cols),
                extra={"suite": "clean_4domain", "domain": rec["domain"]},
            )
    print(f"clean_4domain: {len(test_recs)*3} puzzles")

    # 3. gap_ladder (6x8, gap 0, 2, 4, 8, 12 px -> erosion 0, 1, 2, 4, 6)
    for gap_px in [0, 2, 4, 8, 12]:
        erosion = gap_px // 2
        g_root = suites_dir / "gap_ladder" / f"gap_{gap_px}"
        _reset_root(g_root)
        _write_sources_subset(g_root, test_recs)
        for rec in test_recs:
            img = read_img(rec)
            cropped = _center_crop(img, 6, 8)
            write_puzzle(
                g_root,
                rec["object_id"],
                6,
                8,
                cropped,
                seed=_seed(rec["object_id"], 6, 8),
                erosion=erosion,
                extra={"suite": f"gap_{gap_px}", "gap_px": gap_px, "domain": rec["domain"]},
            )
        print(f"gap_ladder/gap_{gap_px}: {len(test_recs)} puzzles")

    # 4. piece_drift (6x8)
    drift_root = suites_dir / "piece_drift"
    _reset_root(drift_root)
    _write_sources_subset(drift_root, test_recs)
    for rec in test_recs:
        img = read_img(rec)
        cropped = _center_crop(img, 6, 8)
        ph, pw = cropped.shape[0] // 6, cropped.shape[1] // 8
        rng = np.random.default_rng(_seed(rec["object_id"], 6, 8) + 911)
        tiles = {}
        for r in range(6):
            for c in range(8):
                tile = cropped[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw]
                tiles[(r, c)] = _apply_piece_drift(tile, rng)
        _write_custom_piece_puzzle(
            drift_root,
            rec["object_id"],
            6,
            8,
            tiles,
            cropped,
            seed=_seed(rec["object_id"], 6, 8),
            extra={"suite": "piece_drift", "domain": rec["domain"]},
        )
    print(f"piece_drift: {len(test_recs)} puzzles")

    # 5. shred_strip (16 test objects: 4/domain x (1x16, 2x12))
    strip_recs = [by_oid[oid] for d in ["art", "architecture", "document", "natural"] for oid in domain_splits[d]["test"][:4]]
    strip_root = suites_dir / "shred_strip"
    _reset_root(strip_root)
    _write_sources_subset(strip_root, strip_recs)
    for rec in strip_recs:
        img = read_img(rec)
        for rows, cols in [(1, 16), (2, 12)]:
            cropped = _center_crop(img, rows, cols)
            write_puzzle(
                strip_root,
                rec["object_id"],
                rows,
                cols,
                cropped,
                seed=_seed(rec["object_id"], rows, cols),
                extra={"suite": "shred_strip", "domain": rec["domain"]},
            )
    print(f"shred_strip: {len(strip_recs)*2} puzzles")

    # 6. jitter_crop (16 test objects x 6x8, +-2 px random origin shift)
    jitter_root = suites_dir / "jitter_crop"
    _reset_root(jitter_root)
    _write_sources_subset(jitter_root, strip_recs)
    for rec in strip_recs:
        img = read_img(rec)
        cropped = _center_crop(img, 6, 8)
        H_img, W_img = cropped.shape[:2]
        ph, pw = H_img // 6, W_img // 8
        rng = np.random.default_rng(_seed(rec["object_id"], 6, 8) + 733)
        tiles = {}
        for r in range(6):
            for c in range(8):
                dx = int(rng.integers(-2, 3))
                dy = int(rng.integers(-2, 3))
                y0 = int(np.clip(r * ph + dy, 0, H_img - ph))
                x0 = int(np.clip(c * pw + dx, 0, W_img - pw))
                tiles[(r, c)] = cropped[y0 : y0 + ph, x0 : x0 + pw]
        _write_custom_piece_puzzle(
            jitter_root,
            rec["object_id"],
            6,
            8,
            tiles,
            cropped,
            seed=_seed(rec["object_id"], 6, 8),
            extra={"suite": "jitter_crop", "domain": rec["domain"]},
        )
    print(f"jitter_crop: {len(strip_recs)} puzzles")


def main() -> None:
    records, domain_splits = curate_sources()
    build_all_suites(records, domain_splits)
    print("Benchmark v2 build complete.")


if __name__ == "__main__":
    main()
