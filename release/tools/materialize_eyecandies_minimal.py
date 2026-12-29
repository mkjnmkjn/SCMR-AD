from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

from scmr_ad_frontend.eyecandies.geometry import (
    load_sample_xyz,
    save_xyz_tiff,
    validate_xyz,
)

SUPPORT_IDS = ["000", "001", "002", "003"]
TEST_IDS = [f"{i:02d}" for i in range(50)]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def metadata_label(folder, sid):
    path = folder / f"{sid}_metadata.yaml"

    with path.open(encoding="utf-8") as f:
        meta = yaml.safe_load(f)

    label = int(meta["anomalous"])

    if label not in (0, 1):
        raise ValueError(f"Invalid label: {path}")

    return label


def materialize_one(
    folder,
    sid,
    split,
    label,
    output_root,
):
    rgb_source = folder / f"{sid}_image_4.png"
    depth_source = folder / f"{sid}_depth.png"
    info_source = folder / f"{sid}_info_depth.yaml"

    required = [
        rgb_source,
        depth_source,
        info_source,
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    # Verify RGB is readable and uses the expected resolution.
    rgb = cv2.imread(str(rgb_source), cv2.IMREAD_COLOR)

    if rgb is None or rgb.shape != (512, 512, 3):
        raise RuntimeError(f"Invalid image_4: {rgb_source}")

    if split == "train":
        group = "train/good"
    else:
        group = "test/anomaly" if label else "test/good"

    rgb_dir = output_root / group / "rgb"
    xyz_dir = output_root / group / "xyz"

    rgb_dir.mkdir(parents=True, exist_ok=True)
    xyz_dir.mkdir(parents=True, exist_ok=True)

    rgb_output = rgb_dir / f"{sid}.png"
    xyz_output = xyz_dir / f"{sid}.tiff"

    if rgb_output.exists() or rgb_output.is_symlink():
        raise RuntimeError(f"Refusing overwrite: {rgb_output}")

    if xyz_output.exists():
        raise RuntimeError(f"Refusing overwrite: {xyz_output}")

    # Keep the original image_4 bytes; do not re-encode RGB.
    os.symlink(rgb_source.resolve(), rgb_output)

    xyz = load_sample_xyz(
        depth_source,
        info_source,
        frame="camera",
    )

    xyz_info = validate_xyz(xyz)
    save_xyz_tiff(xyz, xyz_output)

    return {
        "sample_id": sid,
        "split": split,
        "label": label,
        "rgb_view": 4,
        "rgb_source": str(rgb_source.resolve()),
        "xyz_source_depth": str(depth_source.resolve()),
        "rgb_output": str(rgb_output),
        "xyz_output": str(xyz_output),
        "rgb_sha256": sha256(rgb_source),
        "depth_sha256": sha256(depth_source),
        "xyz_sha256": sha256(xyz_output),
        "xyz_info": xyz_info,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--category", default="ChocolateCookie")
    parser.add_argument("--dataset-root", type=Path, required=True)

    parser.add_argument(
        "--output-name",
        default="ChocolateCookie_image4_k4_v1",
    )

    args = parser.parse_args()

    category = args.category
    source_category = args.dataset_root / category

    output_root = (
        ROOT / "experiments/eyecandies_main/views"
        / args.output_name
    )

    if output_root.exists():
        raise RuntimeError(
            f"Refusing to overwrite existing view: {output_root}"
        )

    train_folder = source_category / "train/data"
    test_folder = source_category / "test_public/data"

    records = []

    # Exactly four physical training supports.
    for sid in SUPPORT_IDS:
        label = metadata_label(train_folder, sid)

        if label != 0:
            raise RuntimeError(
                f"Support sample {sid} is anomalous"
            )

        records.append(
            materialize_one(
                train_folder,
                sid,
                "train",
                label,
                output_root,
            )
        )

        print(
            f"[TRAIN] {sid} image_4 + XYZ PASS",
            flush=True,
        )

    # Preserve all 50 test images, including normal images.
    for i, sid in enumerate(TEST_IDS, 1):
        label = metadata_label(test_folder, sid)

        records.append(
            materialize_one(
                test_folder,
                sid,
                "test_public",
                label,
                output_root,
            )
        )

        if i % 10 == 0 or i == 50:
            print(
                f"[TEST] {i}/50",
                flush=True,
            )

    if len(records) != 54:
        raise RuntimeError(
            f"Expected 54 records, got {len(records)}"
        )

    train_records = [
        x for x in records if x["split"] == "train"
    ]

    test_records = [
        x for x in records if x["split"] == "test_public"
    ]

    if len(train_records) != 4 or len(test_records) != 50:
        raise RuntimeError("Unexpected materialized sample counts")

    report = {
        "schema": "SCMR_EYECANDIES_MINIMAL_VIEW_V1",
        "category": category,
        "rgb_view": 4,
        "rgb_lighting": "left_spotlight",
        "support_policy": "first_k",
        "seed": 42,
        "support_ids_max_k": SUPPORT_IDS,
        "shots": [1, 2, 4],
        "test_ids": TEST_IDS,
        "test_count": 50,
        "xyz_frame": "camera",
        "xyz_shape": [512, 512, 3],
        "xyz_dtype": "float32",
        "xyz_count": 54,
        "records": records,
    }

    report_dir = ROOT / "experiments/eyecandies_main/reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    json_path = report_dir / (
        f"{category}_image4_k4_xyz_manifest.json"
    )

    csv_path = report_dir / (
        f"{category}_image4_k4_xyz_manifest.csv"
    )

    if json_path.exists() or csv_path.exists():
        raise RuntimeError("Refusing to overwrite existing manifest")

    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        fields = [
            "sample_id",
            "split",
            "label",
            "rgb_view",
            "rgb_source",
            "xyz_source_depth",
            "rgb_output",
            "xyz_output",
            "rgb_sha256",
            "depth_sha256",
            "xyz_sha256",
            "xyz_info",
        ]

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in records:
            row = dict(row)
            row["xyz_info"] = json.dumps(row["xyz_info"])
            writer.writerow(row)

    print("SUPPORT:", len(train_records))
    print("QUERY:", len(test_records))
    print("TOTAL:", len(records))
    print("OUTPUT:", output_root)
    print("MANIFEST:", json_path)
    print("PASS_EYECANDIES_MINIMAL_MATERIALIZATION")


if __name__ == "__main__":
    main()
