"""Independent Eyecandies M3DM geometry data bridge.

Uses the existing image_4 runtime dataset and SCMR depth materializer, but
replaces only the plane-derived geometry bundle with M3DM's official
Eyecandies pose/conveyor spatial-removal representation.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from scmr_ad_frontend.backbone.config import MODEL, OFFSETS, RGB_SIZE
from scmr_ad_frontend.geometry.base_depth import DepthBuilderGeometry
from scmr_ad_frontend.geometry.data_contracts import (
    TimingBook,
    _depth_masks_from_base,
)
from scmr_ad_frontend.geometry.depth_cache import (
    DepthDINOFeatureCache,
    depth_cache_signature,
)
from scmr_ad_frontend.geometry.materializers import materialize_depth_entries

from .data_bridge import load_category_config
from .runtime_dataset import EyecandiesRuntimeDataset
from .m3dm_geometry_v1 import (
    M3DMBaseRuntime,
    M3DMGeometryAudit,
    M3DM_PROTOCOL,
    M3DM_SOURCE_BLOB_SHA,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[3]


def prepare_eyecandies_m3dm_data(
    *,
    category,
    shot,
    device="cuda:0",
    dataset_root=None,
    raw_root=None,
    view_name=None,
    cache_mode="off",
    case_root=None,
    expected_raw_source_hashes=None,
):
    """Prepare exactly K normal supports and all 50 queries.

    Auxiliary Depth-DINO cache is required to be off so the run receipt records
    real forward counts. Derived M3DM XYZ is written only inside this new Case.
    """
    if shot not in (1, 2, 4):
        raise ValueError(f"Unsupported shot: {shot}")
    if str(cache_mode) != "off":
        raise ValueError("Formal M3DM capture requires auxiliary cache_mode='off'")
    if case_root is None:
        raise ValueError("M3DM derived geometry requires a new case_root")
    if expected_raw_source_hashes is None:
        raise ValueError("Preflight raw depth/info/pose hashes are required")

    torch.set_float32_matmul_precision("highest")
    config, config_path = load_category_config(category)
    config_sha = sha256_file(config_path)

    source_root = raw_root if raw_root is not None else dataset_root
    if source_root is None:
        raise ValueError("raw_root/dataset_root must be supplied explicitly; no machine-local dataset path is used")
    dataset_root = Path(source_root).resolve()
    case_root = Path(case_root).resolve()
    view_name = view_name or f"{category}_image4_k4_v1"
    view_root = ROOT / "experiments/eyecandies_main/views" / view_name
    if not view_root.is_dir():
        raise FileNotFoundError(view_root)

    train_dataset = EyecandiesRuntimeDataset(view_root, category, "train")
    test_dataset = EyecandiesRuntimeDataset(view_root, category, "test")
    expected_ids = ["000", "001", "002", "003"]
    actual_ids = [
        train_dataset.info(i)["file_name"].replace(".png", "")
        for i in range(len(train_dataset))
    ]
    if actual_ids != expected_ids:
        raise RuntimeError(f"Unexpected First-K support inventory: {actual_ids}")

    support_indices = list(range(shot))
    support_pairs = []
    for index in support_indices:
        item = train_dataset.info(index)
        support_pairs.append({
            "file_name": item["file_name"],
            "rgb_source": item["rgb_path"],
            "xyz_source": item["xyz_path"],
        })
    support_files = [row["file_name"] for row in support_pairs]
    audit = M3DMGeometryAudit(support_files, support_pairs=support_pairs)
    timing = TimingBook()
    started = time.perf_counter()

    runtime = None
    builder = None
    try:
        runtime = M3DMBaseRuntime(
            category=category,
            category_config=config,
            audit=audit,
            raw_root=dataset_root,
            case_root=case_root,
            expected_raw_source_hashes=expected_raw_source_hashes,
            device=device,
            dino_model=MODEL,
            image_size=RGB_SIZE,
            layer_offsets=OFFSETS,
            representation_seed=42,
        )

        # Only First-K normal samples enter any fitted state.
        train_base = []
        for index in support_indices:
            sample = train_dataset.load(index)
            train_base.append(runtime.build_entry(sample, split="train"))
            del sample

        # All 50 queries are transformed for inference only; no GT is loaded.
        test_base = []
        for index in range(len(test_dataset)):
            sample = test_dataset.load(index)
            test_base.append(runtime.build_entry(sample, split="test"))
            del sample

        m3dm_manifest_path, m3dm_manifest_sha = runtime.write_manifest()
        runtime.release()
        runtime = None

        depth_state = audit.fit_depth(train_base, seed=42)
        train_masks = _depth_masks_from_base(train_base)
        test_masks = _depth_masks_from_base(test_base)

        signature = depth_cache_signature(
            category=category,
            state=depth_state,
            dino_model=MODEL,
            layer_offsets=OFFSETS,
            image_size=RGB_SIZE,
        )
        signature.update({
            "dataset": "eyecandies",
            "rgb_view": 4,
            "view_version": "image4_k4_v1_original_camera_xyz",
            "geometry_frontend": M3DM_PROTOCOL,
            "m3dm_source_blob_sha256": M3DM_SOURCE_BLOB_SHA,
            "category_config_sha256": config_sha,
            "depth_mask_source": "m3dm_official_eyecandies_spatial_crop",
            "support_files": support_files,
            "derived_m3dm_manifest_sha256": m3dm_manifest_sha,
        })
        cache_root = case_root / "cache" / "auxiliary_depth_disabled"
        depth_cache = DepthDINOFeatureCache(
            str(cache_root), signature, mode="off"
        )
        if depth_cache.can_read or depth_cache.can_write:
            raise RuntimeError("M3DM auxiliary depth cache is not disabled")

        def builder_factory():
            return DepthBuilderGeometry(
                audit=audit,
                device=device,
                model_type=MODEL,
                layer_offsets=OFFSETS,
            )

        depth_train, builder = materialize_depth_entries(
            train_base,
            [(m["global_mask"], m["part_masks"]) for m in train_masks],
            split="train",
            state=depth_state,
            cache=depth_cache,
            device=device,
            builder_factory=builder_factory,
            timing=timing,
            builder=builder,
        )
        depth_test, builder = materialize_depth_entries(
            test_base,
            [(m["global_mask"], m["part_masks"]) for m in test_masks],
            split="test",
            state=depth_state,
            cache=depth_cache,
            device=device,
            builder_factory=builder_factory,
            timing=timing,
            builder=builder,
        )
        if builder is not None:
            builder.release()
            builder = None

        if len(train_base) != shot or len(test_base) != 50:
            raise RuntimeError("M3DM base entry counts do not match strict-K contract")
        if len(depth_train) != shot or len(depth_test) != 50:
            raise RuntimeError("M3DM auxiliary depth counts do not match strict-K contract")
        if [x["file_name"] for x in train_base] != support_files:
            raise RuntimeError("M3DM support identity/order mismatch")
        if [x["file_name"] for x in depth_train] != support_files:
            raise RuntimeError("M3DM depth support identity/order mismatch")
        for base, depth in zip(train_base, depth_train):
            if (base["file_name"], base["defect_type"]) != (
                depth["file_name"], depth["defect_type"]
            ):
                raise RuntimeError("M3DM support base/depth identity mismatch")
        for base, depth in zip(test_base, depth_test):
            if (base["file_name"], base["defect_type"], base["label"]) != (
                depth["file_name"], depth["defect_type"], depth["label"]
            ):
                raise RuntimeError("M3DM query base/depth identity mismatch")

        result = {
            "category": category,
            "shot": shot,
            "seed": 42,
            "rgb_view": 4,
            "geometry_frontend": M3DM_PROTOCOL,
            "config_sha256": config_sha,
            "support_files": support_files,
            "train_base": train_base,
            "test_base": test_base,
            "depth_train": depth_train,
            "depth_test": depth_test,
            "depth_state": depth_state,
            "depth_cache": depth_cache,
            "depth_cache_signature": depth_cache.signature,
            "geometry_audit": audit,
            "timing": timing,
            "category_config": config,
            "train_dataset": train_dataset,
            "test_dataset": test_dataset,
            "m3dm_manifest_path": str(m3dm_manifest_path),
            "m3dm_manifest_sha256": m3dm_manifest_sha,
            "m3dm_source_blob_sha256": M3DM_SOURCE_BLOB_SHA,
            "materialize_seconds": time.perf_counter() - started,
        }
        print(
            "PASS_EYECANDIES_M3DM_BASE_DEPTH_BRIDGE",
            category,
            f"K={shot}",
            f"train={len(train_base)}",
            f"query={len(test_base)}",
            f"m3dm_manifest_sha256={m3dm_manifest_sha}",
        )
        return result

    except Exception:
        if builder is not None:
            builder.release()
        if runtime is not None:
            runtime.release()
        raise
