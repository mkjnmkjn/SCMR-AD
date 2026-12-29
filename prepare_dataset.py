#!/usr/bin/env python3
"""Validate raw dataset layout and materialize SCMR-AD input views when needed."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RELEASE = ROOT / "release"
SRC = RELEASE / "src"
sys.path.insert(0, str(SRC))

MVTEC_CATEGORIES = (
    "bagel", "cable_gland", "carrot", "cookie", "dowel",
    "foam", "peach", "potato", "rope", "tire",
)
EYE_CATEGORIES = (
    "CandyCane", "ChocolateCookie", "ChocolatePraline", "Confetto",
    "GummyBear", "HazelnutTruffle", "LicoriceSandwich", "Lollipop",
    "Marshmallow", "PeppermintCandy",
)
RGB_SUFFIXES = (".png", ".jpg", ".jpeg")
XYZ_SUFFIXES = (".tiff", ".tif", ".npy")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def find_xyz(rgb):
    folder = rgb.parent.parent / "xyz"
    for suffix in XYZ_SUFFIXES:
        candidate = folder / (rgb.stem + suffix)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing paired XYZ for {rgb}")


def prepare_mvtec(root: Path, categories: list[str]):
    from PIL import Image
    from scmr_ad.datasets.mvtec3d import MVTec3D

    ds = MVTec3D(root)
    rows = []
    for category in categories:
        support = ds.support(category, 4)
        query = ds.query(category)
        require(len(support) >= 4, f"Need four normal support images: {category}")
        require(query, f"No test images: {category}")
        for sample in (*support, *query):
            gt = None
            if sample.split == "test":
                gt = sample.rgb.parent.parent / "gt" / (sample.rgb.stem + ".png")
                require(gt.is_file(), f"Missing native GT: {gt}")
                with Image.open(sample.rgb) as rgb_im, Image.open(gt) as gt_im:
                    require(gt_im.size == rgb_im.size, f"Native GT/RGB size mismatch: {sample.image_id}")
            rows.append({
                "image_id": sample.image_id,
                "rgb": str(sample.rgb), "rgb_sha256": sha(sample.rgb),
                "xyz": str(sample.geometry), "xyz_sha256": sha(sample.geometry),
                "gt": str(gt) if gt else None,
                "gt_sha256": sha(gt) if gt else None,
            })
        print(f"[MVTec3D] {category}: support={len(support)} query={len(query)} PASS", flush=True)
    return {"schema": "SCMR_AD_DATASET_PREPARATION_V1", "dataset": "mvtec3d",
            "dataset_root": str(root), "categories": categories, "shots_supported": [1, 2, 4],
            "support_policy": "First-K", "seed": 42, "files": rows}


def prepare_eyecandies(root: Path, categories: list[str], hub_dir: Path | None):
    from scmr_ad_frontend.eyecandies.capture_contract_v1 import validate_inputs

    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if hub_dir is not None:
        env["TORCH_HOME"] = str(hub_dir)
    script = RELEASE / "tools/materialize_eyecandies_minimal.py"
    records = []
    for category in categories:
        view = RELEASE / "experiments/eyecandies_main/views" / f"{category}_image4_k4_v1"
        manifest = RELEASE / "experiments/eyecandies_main/reports" / f"{category}_image4_k4_xyz_manifest.json"
        if not view.exists():
            cmd = [sys.executable, "-B", str(script), "--category", category,
                   "--dataset-root", str(root), "--output-name", f"{category}_image4_k4_v1"]
            subprocess.run(cmd, cwd=RELEASE, env=env, check=True)
        checked = validate_inputs(RELEASE, category, 1, root)
        if checked["inventory_count"] != 54 or checked["support_files"] != ["000.png"]:
            raise RuntimeError(f"Unexpected image_4 First-K view: {category}")
        records.append({"category": category, "view": str(view),
                        "manifest": str(manifest), "manifest_sha256": sha(manifest),
                        "support_ids_max_k": ["000", "001", "002", "003"],
                        "query_count": 50, "rgb_view": 4, "geometry_frame": "camera"})
        print(f"[Eyecandies] {category}: image_4 + XYZ materialization PASS", flush=True)
    return {"schema": "SCMR_AD_DATASET_PREPARATION_V1", "dataset": "eyecandies",
            "dataset_root": str(root), "categories": categories, "shots_supported": [1, 2, 4],
            "support_policy": "First-K", "seed": 42, "views": records}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("mvtec3d", "eyecandies"))
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--categories", nargs="+", default=["all"])
    parser.add_argument("--hub-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.dataset_root.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise SystemExit(f"Dataset root is not a directory: {root}")
    if args.dataset == "mvtec3d":
        categories = list(MVTEC_CATEGORIES) if args.categories == ["all"] else args.categories
        if not categories or len(categories) != len(set(categories)) or set(categories) - set(MVTEC_CATEGORIES):
            raise SystemExit("Invalid MVTec 3D-AD categories")
        result = prepare_mvtec(root, categories)
    else:
        categories = list(EYE_CATEGORIES) if args.categories == ["all"] else args.categories
        if not categories or len(categories) != len(set(categories)) or set(categories) - set(EYE_CATEGORIES):
            raise SystemExit("Invalid Eyecandies categories")
        hub = args.hub_dir.expanduser().resolve(strict=True) if args.hub_dir else None
        result = prepare_eyecandies(root, categories, hub)
    result["created_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    output = args.output.expanduser().resolve() if args.output else (
        RELEASE / "experiments/preparation" / f"{args.dataset}_preparation_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%Z')}.json"
    )
    write_json(output, result)
    print("PASS_DATASET_PREPARATION", args.dataset, flush=True)
    print("RECEIPT:", output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
