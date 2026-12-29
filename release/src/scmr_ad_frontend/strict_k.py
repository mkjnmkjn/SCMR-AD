"""Strict First-K identity, dataset view and support grouping.

Extracted without numerical changes from the Phase11C verified runner.
No DINO, CUDA, legacy Python modules or model weights needed here.
The caller creates a fresh owned scratch directory for every capture.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from typing import Any

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
XYZ_EXT = {".tiff", ".tif", ".npy", ".npz"}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def discover_firstk(dataset_root: Path, category: str, shot: int) -> list[dict]:
    rgb_dir = dataset_root / category / "train" / "good" / "rgb"
    xyz_dir = dataset_root / category / "train" / "good" / "xyz"
    test_dir = dataset_root / category / "test"
    if not rgb_dir.is_dir() or not xyz_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(f"missing dataset directories for {category}: {rgb_dir}, {xyz_dir}, {test_dir}")
    rgb_files = [p for p in rgb_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXT and "_seed" not in p.stem]
    by_stem = {}
    for p in rgb_files:
        if p.stem in by_stem:
            raise RuntimeError("duplicate RGB stem: " + p.stem)
        by_stem[p.stem] = p
    ordered = [by_stem[s] for s in sorted(by_stem)]
    if len(ordered) < shot:
        raise RuntimeError(f"not enough normal RGB samples for {shot}-shot: found {len(ordered)}")
    selected = ordered[:shot]
    pairs = []
    for rgb in selected:
        xyz_candidates = [p for p in xyz_dir.iterdir() if p.is_file() and p.stem == rgb.stem and p.suffix.lower() in XYZ_EXT]
        if len(xyz_candidates) != 1:
            raise RuntimeError(f"{category}/{rgb.name}: expected one XYZ pair, found {len(xyz_candidates)}")
        xyz = xyz_candidates[0]
        pairs.append({
            "file_name": rgb.name,
            "stem": rgb.stem,
            "rgb_source": str(rgb.resolve()),
            "xyz_source": str(xyz.resolve()),
            "rgb_sha256": sha256_file(rgb),
            "xyz_sha256": sha256_file(xyz),
            "rgb_bytes": rgb.stat().st_size,
            "xyz_bytes": xyz.stat().st_size,
        })
    return pairs


def safe_link(src: Path, dst: Path) -> None:
    src = Path(src).resolve()
    dst = Path(dst)
    if dst.is_symlink():
        if dst.resolve() != src:
            raise RuntimeError("existing symlink points elsewhere: " + str(dst))
        return
    if dst.exists():
        raise FileExistsError("refusing to overwrite view entry: " + str(dst))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src, target_is_directory=src.is_dir())


def make_strict_view(dataset_root: Path, view_root: Path, category: str, shot: int) -> dict:
    pairs = discover_firstk(dataset_root, category, shot)
    test_dir = dataset_root / category / "test"
    if view_root.exists() and any(view_root.iterdir()):
        manifest_path = view_root / "PHASE9C1_VIEW_MANIFEST.json"
        if manifest_path.is_file():
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if old.get("support_files") == [x["file_name"] for x in pairs] and old.get("shot") == shot:
                return old
        raise FileExistsError("strict-K view already exists and is not the same run: " + str(view_root))
    rgb_dst = view_root / category / "train" / "good" / "rgb"
    xyz_dst = view_root / category / "train" / "good" / "xyz"
    for row in pairs:
        safe_link(Path(row["rgb_source"]), rgb_dst / Path(row["rgb_source"]).name)
        safe_link(Path(row["xyz_source"]), xyz_dst / Path(row["xyz_source"]).name)
    safe_link(test_dir, view_root / category / "test")
    visible_rgb = sorted(p.name for p in rgb_dst.iterdir() if p.is_file())
    visible_xyz = sorted(p.name for p in xyz_dst.iterdir() if p.is_file())
    expected_rgb = sorted(x["file_name"] for x in pairs)
    expected_xyz = sorted(Path(x["xyz_source"]).name for x in pairs)
    if visible_rgb != expected_rgb or visible_xyz != expected_xyz:
        raise RuntimeError("strict-K dataset view exposes unexpected files")
    manifest = {
        "schema": "MMVAD_PHASE9C1_STRICT_K_VIEW_V1",
        "category": category,
        "shot": shot,
        "support_files": [x["file_name"] for x in pairs],
        "support_pairs": pairs,
        "source_dataset_root": str(dataset_root.resolve()),
        "test_path": str(test_dir.resolve()),
        "view_root": str(view_root.resolve()),
        "visible_train_rgb_count": len(visible_rgb),
        "visible_train_xyz_count": len(visible_xyz),
        "test_gt_used_for_support_selection": False,
        "rot4_views_are_augmentations_not_independent_samples": True,
    }
    atomic_json(view_root / "PHASE9C1_VIEW_MANIFEST.json", manifest)
    return manifest


def make_strict_k_groups(category: str, rgb_entries, depth_entries, support_group_type):
    """Build source groups for feature capture without the legacy >=3 LOO guard.

    This helper is intentionally scoped to Phase 9C1 feature capture. The
    upstream make_groups() guard belongs to the original source-level LOO
    evaluator, which needs multiple independent groups. Phase 9C1 does not run
    that source-level LOO path; Phase 9C2 uses the existing support-only
    spatial-patch holdout calibration, including its one-source E3b identity
    fallback. All source identity, label, pairing and duplicate checks remain.
    """
    if len(rgb_entries) < 1 or len(rgb_entries) != len(depth_entries):
        raise ValueError("At least one aligned normal reference group is required")
    groups = []
    seen = set()
    for rgb, depth in zip(rgb_entries, depth_entries):
        name = str(rgb["file_name"])
        if name != str(depth["file_name"]):
            raise ValueError("Support RGB/Depth mismatch")
        if int(rgb.get("label", 0)) != 0 or int(depth.get("label", 0)) != 0:
            raise ValueError("Only normal training groups may be augmented")
        if rgb.get("defect_type", "good") != "good" or depth.get("defect_type", "good") != "good":
            raise ValueError("Non-normal support identity")
        if name in seen:
            raise ValueError("Duplicate original reference identity")
        seen.add(name)
        source_id = f"{category}/train/good/{name}"
        r, d = dict(rgb), dict(depth)
        r["rotation_source_id"] = source_id
        r["rotation_angle"] = 0
        d["rotation_source_id"] = source_id
        d["rotation_angle"] = 0
        groups.append(support_group_type(source_id, name, r, d, {0: r}, {0: d}))
    return groups


def verify_pre_provider_fit(depth_fit_records: list[dict],
                            scalar_fit_records: list[dict], expected_support: list[str]) -> None:
    """DepthEncodingState is fit in prepare_data; scalar fit occurs later in provider init."""
    if len(depth_fit_records) != 1:
        raise RuntimeError(
            f"expected one DepthEncodingState.fit after prepare_data; got {len(depth_fit_records)}"
        )
    if depth_fit_records[0].get("input_files") != expected_support:
        raise RuntimeError("DepthEncodingState.fit input IDs are not exactly First-K")
    if scalar_fit_records:
        raise RuntimeError(
            "unexpected scalar depth fit before DepthNormalProvider construction; "
            f"got {len(scalar_fit_records)} calls"
        )


def verify_post_provider_fit(depth_fit_records: list[dict],
                             scalar_fit_records: list[dict], expected_support: list[str]) -> None:
    """Provider construction must call fit_scalar_state with the same K normals."""
    if len(depth_fit_records) != 1:
        raise RuntimeError(
            f"DepthEncodingState.fit call count changed during provider construction: "
            f"{len(depth_fit_records)}"
        )
    if depth_fit_records[0].get("input_files") != expected_support:
        raise RuntimeError("DepthEncodingState.fit input IDs changed or differ from First-K")
    if len(scalar_fit_records) != 1:
        raise RuntimeError(
            f"expected one fit_scalar_state during DepthNormalProvider construction; "
            f"got {len(scalar_fit_records)}"
        )
    if scalar_fit_records[0].get("input_files") != expected_support:
        raise RuntimeError("fit_scalar_state input IDs are not exactly First-K")


