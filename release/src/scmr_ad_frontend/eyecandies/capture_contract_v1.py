"""Read-only input contract for Eyecandies image_4 First-K feature capture."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path


LOCKED_CONFIGS = {
    "category_defaults.json": "c868b670f54eb1004265ac1dbc7e00324c62e856e6a9d52324ed5ef661a68a48",
    "ChocolateCookie.json": "d26e15591581363fcd8c532468d8150938422bd1b43e3a4f31c532dfa32439b1",
}
SUPPORT_IDS = ["000", "001", "002", "003"]
QUERY_IDS = [f"{i:02d}" for i in range(50)]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _identity(category, shot):
    _require(isinstance(category, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,79}", category),
             "category must be a single ASCII identifier")
    _require(type(shot) is int and shot in (1, 2, 4), "shot must be 1, 2, or 4")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _absolute(value, label):
    _require(isinstance(value, str) and Path(value).is_absolute(), f"{label}: absolute path required")
    return Path(os.path.abspath(value))


def _check_hash(path, expected, label):
    _require(isinstance(expected, str) and re.fullmatch(r"[0-9a-fA-F]{64}", expected),
             f"{label}: missing or invalid SHA-256")
    actual = sha256_file(path)
    _require(actual == expected.lower(), f"{label}: SHA-256 mismatch: {path}")
    return actual


def safe_case_path(release_root, category, shot, run_id):
    """Return a fresh case path without creating it; callers must mkdir exclusively."""
    _identity(category, shot)
    _require(isinstance(run_id, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", run_id),
             "run_id must be a single ASCII identifier, without path separators")
    root = Path(release_root).resolve()
    parent = root
    for component in ("experiments", "eyecandies_main", "cases"):
        parent = parent / component
        _require(not parent.is_symlink(), f"case parent may not be a symlink: {parent}")
    case = parent / f"{category}_k{shot}_seed42_{run_id}"
    _require(case.resolve().parent == parent, "case output escaped the case directory")
    if case.exists() or case.is_symlink():
        raise FileExistsError(f"Refusing to overwrite an existing case: {case}")
    return case


def validate_inputs(release_root, category, shot, raw_root=None):
    """Validate all 54 materialized inputs; fit selection contains only First-K.

    This function reads configuration, the materialization manifest, and RGB/depth/
    XYZ file bytes. It neither opens anomaly masks nor changes any file. Returned
    query records follow RuntimeDataset's good-then-anomaly order.
    """
    _identity(category, shot)
    root = Path(release_root).resolve()
    experiment = root / "experiments" / "eyecandies_main"
    view = experiment / "views" / f"{category}_image4_k4_v1"
    manifest_path = experiment / "reports" / f"{category}_image4_k4_xyz_manifest.json"
    config_path = root / "configs" / "eyecandies" / f"{category}.json"
    _require(view.is_dir() and not view.is_symlink(), f"materialized view missing or symlinked: {view}")
    _require(manifest_path.is_file(), f"materialization manifest missing: {manifest_path}")
    _require(config_path.is_file(), f"category configuration missing: {config_path}")
    config_hashes = {}
    for name in ("category_defaults.json", f"{category}.json"):
        path = config_path.parent / name
        if path.is_file():
            digest = sha256_file(path)
            if name in LOCKED_CONFIGS:
                _require(digest == LOCKED_CONFIGS[name], f"validated configuration changed: {path}")
            config_hashes[name] = digest
    config = json.loads(config_path.read_text(encoding="utf-8"))
    _require(config.get("category") == category and config.get("rgb_view") == 4,
             "category configuration must select the requested category and image_4")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _require(manifest.get("category") == category and manifest.get("rgb_view") == 4,
             "materialization manifest category/image_4 mismatch")
    _require(manifest.get("support_policy") == "first_k" and manifest.get("seed") == 42,
             "materialization manifest must use First-K and seed 42")
    _require(manifest.get("support_ids_max_k") == SUPPORT_IDS, "maximum support IDs must be 000..003")
    _require(manifest.get("test_count") == 50 and manifest.get("xyz_count") == 54,
             "materialization counts must be 4 support + 50 query = 54")
    for key, expected in (("test_ids", QUERY_IDS), ("shots", [1, 2, 4]),
                          ("xyz_shape", [512, 512, 3]), ("xyz_dtype", "float32")):
        if key in manifest:
            _require(manifest[key] == expected, f"materialization manifest {key} mismatch")
    records = manifest.get("records")
    _require(isinstance(records, list) and len(records) == 54, "manifest must have exactly 54 records")
    dataset_root = Path(raw_root).resolve() if raw_root is not None else None
    seen = set()
    train, queries, rgb_outputs, xyz_outputs = [], [], set(), set()
    for record in records:
        _require(isinstance(record, dict), "manifest record must be an object")
        split, sid, label = record.get("split"), record.get("sample_id"), record.get("label")
        _require(split in ("train", "test_public"), f"unexpected split: {split!r}")
        _require(isinstance(sid, str) and sid in (SUPPORT_IDS if split == "train" else QUERY_IDS),
                 f"unexpected {split} sample ID: {sid!r}")
        key = (split, sid)
        _require(key not in seen, f"duplicate manifest sample: {key}")
        seen.add(key)
        _require(type(label) is int and label in (0, 1), f"invalid label for {key}")
        _require(split != "train" or label == 0, f"training support must be normal: {key}")
        _require(record.get("rgb_view", 4) == 4, f"record uses a different RGB view: {key}")
        defect = "good" if label == 0 else "anomaly"
        output_split = "train" if split == "train" else "test"
        rgb_out = _absolute(record.get("rgb_output"), "rgb_output")
        xyz_out = _absolute(record.get("xyz_output"), "xyz_output")
        _require(rgb_out == view / output_split / defect / "rgb" / f"{sid}.png",
                 f"incorrect materialized RGB output path: {key}")
        _require(xyz_out == view / output_split / defect / "xyz" / f"{sid}.tiff",
                 f"incorrect materialized XYZ output path: {key}")
        _require(rgb_out.is_symlink() and rgb_out.is_file(), f"RGB output must be a valid symlink: {rgb_out}")
        _require(xyz_out.is_file() and not xyz_out.is_symlink(), f"XYZ output must be a materialized file: {xyz_out}")
        _require(xyz_out.resolve().is_relative_to(view.resolve()), f"XYZ output escaped the view: {xyz_out}")
        rgb_source = _absolute(record.get("rgb_source"), "rgb_source").resolve(strict=True)
        depth_source = _absolute(record.get("xyz_source_depth"), "xyz_source_depth").resolve(strict=True)
        _require(len(rgb_source.parents) >= 4, f"invalid raw RGB source path: {rgb_source}")
        if dataset_root is None:
            dataset_root = rgb_source.parents[3]
        source_dir = dataset_root / category / split / "data"
        _require(rgb_source == source_dir / f"{sid}_image_4.png", f"incorrect sample/image_4 RGB source: {key}")
        _require(depth_source == source_dir / f"{sid}_depth.png", f"incorrect raw depth source: {key}")
        _require(rgb_out.resolve(strict=True) == rgb_source, f"RGB symlink does not match its source: {key}")
        for path, field in ((rgb_source, "rgb_sha256"), (depth_source, "depth_sha256"),
                            (xyz_out, "xyz_sha256")):
            _check_hash(path, record.get(field), f"{key}/{field}")
        info = record.get("xyz_info", {})
        _require(isinstance(info, dict), f"xyz_info must be an object: {key}")
        for field, expected in (("shape", [512, 512, 3]), ("dtype", "float32")):
            if field in info:
                _require(info[field] == expected, f"{key}/xyz_info.{field} mismatch")
        rgb_outputs.add(rgb_out)
        xyz_outputs.add(xyz_out)
        row = {**record, "file_name": f"{sid}.png", "defect_type": defect,
               "rgb_source": str(rgb_source), "xyz_source": str(xyz_out.resolve())}
        (train if split == "train" else queries).append(row)
    _require(sorted(row["sample_id"] for row in train) == SUPPORT_IDS, "training inventory differs from 000..003")
    _require(sorted(row["sample_id"] for row in queries) == QUERY_IDS, "query inventory differs from 00..49")
    _require(set(view.rglob("*.png")) == rgb_outputs, "actual RGB inventory differs from manifest")
    _require(set(view.rglob("*.tiff")) == xyz_outputs, "actual XYZ inventory differs from manifest")
    selected = sorted(train, key=lambda row: row["sample_id"])[:shot]
    return {
        "category": category, "shot": shot, "seed": 42, "rgb_view": 4,
        "view_root": str(view), "raw_root": str(dataset_root),
        "manifest_path": str(manifest_path), "manifest_sha256": sha256_file(manifest_path),
        "config_sha256": config_hashes[f"{category}.json"], "config_hashes": config_hashes,
        "source_pairs": [{key: row[key] for key in ("file_name", "rgb_source", "xyz_source")}
                         for row in selected],
        "support_files": [row["file_name"] for row in selected],
        "query_records": sorted(queries, key=lambda row: (row["label"], row["sample_id"])),
        "inventory_count": 54,
    }
