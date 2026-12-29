from __future__ import annotations

import hashlib
import json
from pathlib import Path


SEED = 42
SHOTS = (1, 2, 4)


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def build_manifest(dataset, category, shot):
    if shot not in SHOTS:
        raise ValueError(shot)

    ids = dataset.sample_ids()

    if len(ids) != 1000:
        raise RuntimeError(
            f"Expected 1000 training samples, got {len(ids)}"
        )

    expected = [f"{i:03d}" for i in range(1000)]

    if ids != expected:
        raise RuntimeError("Unexpected training sample ordering")

    support_ids = expected[:shot]

    support = []

    for sid in support_ids:
        item = next(
            x for x in dataset.samples
            if x["sample_id"] == sid
        )

        support.append({
            "sample_id": sid,
            "file_name": item["file_name"],
            "rgb_sha256": sha256_file(item["rgb_path"]),
            "depth_sha256": sha256_file(item["depth_path"]),
            "normal_sha256": sha256_file(item["normal_path"]),
            "pose_sha256": sha256_file(item["pose_path"]),
            "depth_info_sha256": sha256_file(
                item["depth_info_path"]
            ),
        })

    return {
        "schema": "SCMR_EYECANDIES_STRICT_K_MANIFEST_V1",
        "dataset": "eyecandies",
        "category": category,
        "seed": SEED,
        "shot": shot,
        "support_ids": support_ids,
        "support_files": [
            f"{sid}.png" for sid in support_ids
        ],
        "support_records": support,
        "support_angles": [0, 90, 180, 270],
        "rot4_counts_as_independent_samples": False,
    }


def write_manifest(manifest, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    raw = json.dumps(
        manifest,
        indent=2,
        ensure_ascii=False,
        sort_keys=True,
    )

    output.write_text(raw, encoding="utf-8")

    return hashlib.sha256(
        output.read_bytes()
    ).hexdigest()
