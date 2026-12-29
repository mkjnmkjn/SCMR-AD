# Derived from M3DM utils/preprocess_eyecandies.py, revision bd8151a4563ee7445bdc32d01b2a3b384e4d54f5.
# Copyright (C) 2023 THL A29 Limited, a Tencent company. All rights reserved.
# SCMR-AD modifications Copyright (c) 2026 Xiao Yang.
# 2026-11-29 (source archive date): adapted depth projection and background
# removal to vectorized NumPy operations for the SCMR-AD Eyecandies frontend.
# 2026-12-29: added this attribution and modification notice only.
# M3DM Academic Public License. Provided without warranty.
# Full terms: release/LICENSES/M3DM-UPSTREAM-LICENSE.txt in the repository.
"""M3DM Eyecandies geometry adapter for SCMR-AD.

The geometric preprocessing follows TencentYoutuResearch/AnomalyDetection-M3DM
utils/preprocess_eyecandies.py (Git blob c06e12ea4f1bffb9f40ad18dc6f62bd122e0d7c2).
The original source writes float64 organized XYZ. This adapter preserves that
derived artifact on disk and uses float32 in-memory tensors for SCMR.

This is an SCMR frontend adaptation, NOT a reproduction of the M3DM model or
BridgeNet's complete training pipeline.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
import tifffile
import torch

from scmr_ad_frontend.backbone.dinov2 import FrozenB4Extractor
from scmr_ad_frontend.geometry.audit import GeometryAudit
from scmr_ad_frontend.geometry.parts import DINOForegroundPartBuilder
from scmr_ad_frontend.geometry.plane import (
    DESCRIPTOR_NAMES,
    DepthEncodingState,
    NativeGeometryBundle,
    PlaneGeometryConfig,
)
from .geometry import load_metric_depth
from .geometry_projection import (
    FOCAL_LENGTH_PX,
    depth_to_organized_xyz,
    load_pose,
)

M3DM_SOURCE_URL = (
    "https://github.com/TencentYoutuResearch/AnomalyDetection-M3DM/"
    "blob/main/utils/preprocess_eyecandies.py"
)
M3DM_SOURCE_BLOB_SHA = "c06e12ea4f1bffb9f40ad18dc6f62bd122e0d7c2"
CFM_SOURCE_URL = (
    "https://github.com/CVLAB-Unibo/crossmodal-feature-mapping/"
    "blob/main/processing/preprocess_eyecandies.py"
)
CFM_SOURCE_BLOB_SHA = "ebf9485a625f29aa2ae1a41a69f4ab4f82834605"
M3DM_PROTOCOL = "SCMR_EYECANDIES_M3DM_GEOMETRY_V1"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def m3dm_depth_to_world_xyz(depth_m: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Vectorized equivalent of M3DM's depth_to_pointcloud().

    Keeps the source depth values (loaded as float32) but performs the
    homogeneous projection in float64, as the official preprocessing code
    does through its float64 camera_vectors and inverse projection matrix.
    """
    depth = np.asarray(depth_m, dtype=np.float32)
    pose = np.asarray(pose, dtype=np.float64)
    if depth.ndim != 2 or pose.shape != (4, 4):
        raise ValueError("Expected HxW depth and 4x4 pose")
    if not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError("M3DM preprocessing requires finite positive metric depth")
    h, w = depth.shape
    k4 = np.asarray(
        [
            [FOCAL_LENGTH_PX, 0.0, w / 2.0, 0.0],
            [0.0, FOCAL_LENGTH_PX, h / 2.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    camera_projection = k4 @ pose
    inv_projection = np.linalg.inv(camera_projection)
    yy, xx = np.indices((h, w), dtype=np.float64)
    vectors = np.stack(
        [xx, yy, np.ones((h, w), np.float64), 1.0 / depth.astype(np.float64)],
        axis=-1,
    ).reshape(-1, 4)
    homogeneous = (inv_projection @ vectors.T).T
    points = depth.astype(np.float64).reshape(-1, 1) * homogeneous
    world = points[:, :3].reshape(h, w, 3)
    if not np.isfinite(world).all():
        raise ValueError("M3DM world projection produced non-finite XYZ")
    return np.ascontiguousarray(world, dtype=np.float64)


def m3dm_remove_point_cloud_background(
    world_xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Vectorized, numerically faithful equivalent of M3DM's background removal.

    Returns:
      processed_xyz: official axis permutation and scale, float64
      foreground_mask: keep mask captured BEFORE background sentinel replacement
      metadata: alignment and spatial-crop diagnostics
    """
    xyz = np.asarray(world_xyz, dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or not np.isfinite(xyz).all():
        raise ValueError(f"Expected finite organized HxWx3 world XYZ, got {xyz.shape}")
    h, w = xyz.shape[:2]
    pc = xyz.reshape(-1, 3)
    if pc.shape[0] <= 256:
        raise ValueError("M3DM alignment requires more than 256 organized points")

    # Exact row-major anchors used by the official implementation.
    dz = float(pc[256, 1] - pc[-256, 1])
    dy = float(pc[256, 2] - pc[-256, 2])
    norm = math.sqrt(dz * dz + dy * dy)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Degenerate M3DM conveyor alignment vector")

    start = np.asarray([0.0, pc[-256, 1], pc[-256, 2]], dtype=np.float64)
    cos_theta = dy / norm
    sin_theta = dz / norm
    rotation = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, cos_theta, -sin_theta],
            [0.0, sin_theta, cos_theta],
        ],
        dtype=np.float64,
    )
    aligned = (rotation @ (pc - start).T).T

    # Equivalent to the original sequential if / if / elif conditions.
    keep = (
        (aligned[:, 1] <= -0.02)
        & (aligned[:, 2] <= 1.8)
        & (aligned[:, 0] <= 1.0)
        & (aligned[:, 0] >= -1.0)
    )
    foreground = keep.reshape(h, w)

    # The official background sentinel is -start_points in aligned space.
    aligned[~keep] = -start
    processed_world = (rotation.T @ aligned.T).T + start

    # Exact official channel order and scale.
    processed = (
        processed_world[:, [0, 2, 1]]
        * np.asarray([0.1, -0.1, 0.1], dtype=np.float64)
    ).reshape(h, w, 3)

    # The sentinel's first channel is zero because start_points[0] == 0 and
    # the rotation is around X. Preserve this property as an implementation check.
    background = processed[~foreground]
    sentinel_spread = (
        float(np.max(np.abs(background - background[0])))
        if background.size else 0.0
    )
    meta = {
        "protocol": M3DM_PROTOCOL,
        "m3dm_source_url": M3DM_SOURCE_URL,
        "m3dm_source_blob_sha": M3DM_SOURCE_BLOB_SHA,
        "alignment_dz": dz,
        "alignment_dy": dy,
        "alignment_norm": norm,
        "rotation_cos": cos_theta,
        "rotation_sin": sin_theta,
        "spatial_keep_rule": {
            "aligned_y_max": -0.02,
            "aligned_z_max": 1.8,
            "aligned_x_min": -1.0,
            "aligned_x_max": 1.0,
        },
        "axis_order": [0, 2, 1],
        "scale": [0.1, -0.1, 0.1],
        "foreground_ratio": float(foreground.mean()),
        "foreground_pixels": int(foreground.sum()),
        "background_sentinel_max_spread": sentinel_spread,
        "background_sentinel_first_channel_max_abs": (
            float(np.max(np.abs(background[:, 0]))) if background.size else 0.0
        ),
        "output_dtype": "float64",
    }
    if sentinel_spread > 1e-10:
        raise RuntimeError(f"M3DM background sentinel is not constant: {sentinel_spread}")
    if background.size and meta["background_sentinel_first_channel_max_abs"] > 1e-10:
        raise RuntimeError("M3DM background sentinel first channel is not zero")
    return np.ascontiguousarray(processed), foreground, meta


def make_m3dm_native_geometry_bundle(
    processed_xyz: np.ndarray,
    foreground_native: np.ndarray,
    *,
    image_size: int = 448,
    grid_hw: tuple[int, int] = (32, 32),
    min_foreground_ratio: float = 0.005,
    max_foreground_ratio: float = 0.85,
    min_valid_ratio: float = 0.25,
) -> NativeGeometryBundle:
    """Adapt M3DM organized XYZ into the existing SCMR geometry data contract.

    The 16-D descriptor array is intentionally marked unused. The active
    M3DM route consumes residual_image (M3DM output channel 2), validity and
    foreground masks; it does not use the old plane-relative descriptors.
    """
    xyz = np.asarray(processed_xyz, dtype=np.float32)
    fg_native = np.asarray(foreground_native, dtype=bool)
    if xyz.shape != (512, 512, 3) or fg_native.shape != (512, 512):
        raise ValueError(f"Unexpected M3DM XYZ/mask shapes: {xyz.shape}, {fg_native.shape}")
    valid_native = np.isfinite(xyz).all(axis=-1)
    fg_native = fg_native & valid_native
    valid_ratio = float(valid_native.mean())
    foreground_ratio = float(fg_native.mean())

    depth = xyz[..., 2]
    numerator = cv2.resize(
        np.where(valid_native, depth, 0.0).astype(np.float32),
        (image_size, image_size),
        interpolation=cv2.INTER_LINEAR,
    )
    weight = cv2.resize(
        valid_native.astype(np.float32),
        (image_size, image_size),
        interpolation=cv2.INTER_LINEAR,
    )
    residual_image = numerator / np.maximum(weight, 1e-8)
    valid_image = weight >= 0.5
    foreground_image = cv2.resize(
        fg_native.astype(np.uint8),
        (image_size, image_size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    foreground_image &= valid_image
    residual_image[~valid_image] = 0.0

    gh, gw = grid_hw
    valid_grid_2d = cv2.resize(
        valid_image.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA
    ) >= 0.5
    foreground_grid_2d = cv2.resize(
        foreground_image.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA
    ) >= 0.5
    residual_grid = cv2.resize(
        residual_image, (gw, gh), interpolation=cv2.INTER_AREA
    ).astype(np.float32)

    quality_pass = (
        valid_ratio >= float(min_valid_ratio)
        and float(min_foreground_ratio) <= foreground_ratio <= float(max_foreground_ratio)
        and bool(foreground_image.any())
    )
    quality = {
        "quality_pass": bool(quality_pass),
        "geometry_frontend": M3DM_PROTOCOL,
        "plane_method": "M3DM_Eyecandies_pose_conveyor_spatial_crop",
        "valid_ratio": valid_ratio,
        "foreground_ratio": foreground_ratio,
        "foreground_pixels": int(fg_native.sum()),
        "connected_components_diagnostic_only": int(
            cv2.connectedComponents(fg_native.astype(np.uint8), connectivity=8)[0] - 1
        ),
        "min_valid_ratio": float(min_valid_ratio),
        "min_foreground_ratio": float(min_foreground_ratio),
        "max_foreground_ratio": float(max_foreground_ratio),
        "largest_component_gate_used": False,
        "test_gt_used": False,
        "descriptor_payload_used": False,
    }
    descriptors = np.zeros((gh * gw, 16), dtype=np.float32)
    descriptor_names = tuple(f"unused_m3dm_descriptor_{i:02d}" for i in range(16))
    return NativeGeometryBundle(
        descriptors=descriptors,
        valid_grid=valid_grid_2d.reshape(-1),
        foreground_grid=foreground_grid_2d.reshape(-1),
        residual_grid=residual_grid,
        residual_image=np.ascontiguousarray(residual_image, dtype=np.float32),
        valid_image=np.ascontiguousarray(valid_image, dtype=bool),
        foreground_image=np.ascontiguousarray(foreground_image, dtype=bool),
        foreground_native=np.ascontiguousarray(fg_native, dtype=bool),
        quality=quality,
        grid_hw=(gh, gw),
        descriptor_names=descriptor_names,
    )


def m3dm_normals_from_xyz(
    xyz: np.ndarray,
    foreground: np.ndarray,
    radius: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Normal estimation restricted to M3DM foreground pairs.

    Unlike the legacy helper, validity is the explicit M3DM keep mask, not
    abs(XYZ[...,2]) > 0; M3DM's transformed third coordinate is not camera Z.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    fg = np.asarray(foreground, dtype=bool)
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or fg.shape != xyz.shape[:2]:
        raise ValueError("Need organized M3DM XYZ and matching foreground mask")
    valid = fg & np.isfinite(xyz).all(axis=-1)
    clean = np.where(valid[..., None], xyz, 0.0)
    tangents = []
    usable = []
    for axis in (1, 0):
        accum = np.zeros_like(clean)
        count = np.zeros(valid.shape, dtype=np.float64)
        for offset in range(1, int(radius) + 1):
            if offset >= valid.shape[axis]:
                break
            left = [slice(None), slice(None)]
            right = [slice(None), slice(None)]
            left[axis] = slice(None, -offset)
            right[axis] = slice(offset, None)
            left, right = tuple(left), tuple(right)
            good = valid[left] & valid[right]
            diff = (clean[right] - clean[left]) / float(offset)
            weight = good.astype(np.float64) / float(offset)
            accum[left] += diff * weight[..., None]
            accum[right] += diff * weight[..., None]
            count[left] += weight
            count[right] += weight
        tangent = accum / np.maximum(count[..., None], 1e-12)
        tangents.append(tangent)
        usable.append(count > 0)
    cross = np.cross(tangents[0], tangents[1])
    length = np.linalg.norm(cross, axis=-1)
    denom = np.linalg.norm(tangents[0], axis=-1) * np.linalg.norm(tangents[1], axis=-1)
    good = (
        valid & usable[0] & usable[1]
        & (length > 1e-8 * np.maximum(denom, 1e-30))
        & (denom > 1e-30)
    )
    normals = np.zeros_like(clean)
    normals[..., 2] = 1.0
    normals[good] = cross[good] / length[good, None]
    normals[normals[..., 2] < 0] *= -1.0
    return normals.astype(np.float32), good


def m3dm_normal_image(
    xyz: np.ndarray,
    foreground_native: np.ndarray,
    *,
    output_size: int = 448,
    radius: int = 2,
) -> tuple[np.ndarray, dict]:
    from scmr_ad_frontend.geometry.normals import resize_bilinear

    normals, valid = m3dm_normals_from_xyz(xyz, foreground_native, radius)
    weight = resize_bilinear(valid.astype(np.float32), output_size)
    value = resize_bilinear(normals * valid[..., None], output_size)
    value /= np.maximum(weight[..., None], 1e-8)
    norm = np.linalg.norm(value, axis=-1)
    good = (weight >= 0.5) & (norm > 1e-8)
    value /= np.maximum(norm[..., None], 1e-8)
    value[~good] = (0.0, 0.0, 1.0)
    fg_image = cv2.resize(
        np.asarray(foreground_native, dtype=np.uint8),
        (output_size, output_size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    encoded = ((value + 1.0) * 0.5).astype(np.float32)
    encoded[~fg_image] = 0.0
    return np.ascontiguousarray(encoded), {
        "native_valid_foreground_normal_fraction": float((good & fg_image).sum() / max(1, fg_image.sum())),
        "normal_radius": int(radius),
        "coordinate_frame": "M3DM_processed_xyz",
        "orientation": "positive_transformed_channel_2_hemisphere",
        "background_excluded_by_explicit_m3dm_mask": True,
        "encoding": "float32_(n+1)/2_no_uint8",
    }


class M3DMGeometryAudit(GeometryAudit):
    """Same strict-K audit contract, with an honest M3DM preprocessing count."""

    def fit_scalar(self, variant, rows, legacy_depth_state, **kwargs):
        from scmr_ad_frontend.geometry.scalar import ScalarDepthState

        ids = self._support(rows)
        if (
            not self.depth_records
            or self.scalar_records
            or legacy_depth_state is not self.depth_state
        ):
            raise RuntimeError("M3DM scalar fit must consume the fitted support-only depth state once")
        if str(variant) != "plane_black":
            raise ValueError(f"Unexpected frozen scalar background policy: {variant}")
        state = ScalarDepthState(
            variant=str(variant),
            value_low=float(legacy_depth_state.value_low),
            value_high=float(legacy_depth_state.value_high),
            q_low=float(legacy_depth_state.q_low),
            q_high=float(legacy_depth_state.q_high),
            background_fill=0.0,
            orientation_sign=float(legacy_depth_state.orientation_sign),
            per_query_centering=False,
            support_only_fit=True,
        )
        self.scalar_records.append({
            "variant": str(variant),
            "input_files": ids,
            "input_count": len(ids),
            "state": {
                "value_low": state.value_low,
                "value_high": state.value_high,
                "q_low": state.q_low,
                "q_high": state.q_high,
                "orientation_sign": state.orientation_sign,
                "background_fill": state.background_fill,
                "per_query_centering": state.per_query_centering,
                "support_only_fit": state.support_only_fit,
                "source_representation": "M3DM_processed_xyz_channel_2",
                "geometry_frontend": M3DM_PROTOCOL,
            },
        })
        self.counts["scalar_fit"] += 1
        return state

    def finish(self, n, k):
        expected = {
            "m3dm_preprocess": n + k,
            "depth_encode": n + k,
            "depth_fit": 1,
            "scalar_fit": 1,
            "scalar_images": n + k,
            "normal_images": n + k,
            "support_pairs": 4 * k,
            "query_pairs": n,
        }
        angles = {f"train/{a}": k for a in (0, 90, 180, 270)}
        angles["test/0"] = n
        if dict(self.counts) != expected or dict(self.pair_angles) != angles:
            raise RuntimeError(
                f"M3DM geometry execution counts mismatch: {self.counts}, {self.pair_angles}"
            )
        return {
            "counts": dict(self.counts),
            "pair_angles": dict(self.pair_angles),
            "expected_counts": expected,
            "expected_pair_angles": angles,
            "depth_state_class": type(self.depth_state).__module__ + "." + type(self.depth_state).__name__,
            "legacy_fit_monkeypatch_used": False,
            "support_only_fit": True,
            "source_paths_verified": self.source_pairs is not None,
            "geometry_frontend": M3DM_PROTOCOL,
        }


class M3DMBaseRuntime:
    """Builds RGB base features and M3DM-derived geometry without altering raw XYZ."""

    def __init__(
        self,
        *,
        category: str,
        category_config: Mapping[str, object],
        audit: M3DMGeometryAudit,
        raw_root: str | Path,
        case_root: str | Path,
        expected_raw_source_hashes: list[dict],
        device: str,
        dino_model: str,
        image_size: int,
        layer_offsets,
        representation_seed: int = 42,
    ):
        self.category = str(category)
        self.category_config = dict(category_config)
        self.audit = audit
        self.raw_root = Path(raw_root).resolve()
        self.case_root = Path(case_root).resolve()
        self.device = str(device)
        self.image_size = int(image_size)
        self.representation_seed = int(representation_seed)
        geometry_mapping = self.category_config.get("geometry", {})
        self.geometry_config = PlaneGeometryConfig.from_mapping(geometry_mapping)
        self.dino = FrozenB4Extractor(
            role="base_roi",
            model_type=dino_model,
            patch_size=14,
            layer_offsets=layer_offsets,
        ).to(self.device).eval()
        self.part_builder = DINOForegroundPartBuilder(
            self.category_config, seed=self.representation_seed
        )
        self.expected_raw = {
            row["key"]: row for row in expected_raw_source_hashes
        }
        self.records = []

    def _raw_paths(self, split: str, sample: Mapping[str, object]):
        raw_split = "train" if split == "train" else "test_public"
        sid = Path(str(sample["file_name"])).stem
        data_dir = self.raw_root / self.category / raw_split / "data"
        return raw_split, sid, {
            "depth": data_dir / f"{sid}_depth.png",
            "info_depth": data_dir / f"{sid}_info_depth.yaml",
            "pose": data_dir / f"{sid}_pose.txt",
        }

    def _verify_raw_sources(self, raw_split, sid, paths):
        key = f"{raw_split}/{sid}"
        if key not in self.expected_raw:
            raise RuntimeError(f"Missing preflight raw-source hashes for {key}")
        expected = self.expected_raw[key]
        actual = {name: sha256_file(path) for name, path in paths.items()}
        for name in ("depth", "info_depth", "pose"):
            if actual[name] != expected[f"{name}_sha256"]:
                raise RuntimeError(f"Raw {name} source changed after preflight: {key}")
        return actual

    def build_entry(self, sample: Mapping[str, object], *, split: str) -> dict:
        if split not in ("train", "test"):
            raise ValueError(split)
        raw_split, sid, raw_paths = self._raw_paths(split, sample)
        source_hashes = self._verify_raw_sources(raw_split, sid, raw_paths)

        depth = load_metric_depth(raw_paths["depth"], raw_paths["info_depth"])
        pose = load_pose(raw_paths["pose"])
        world_xyz = m3dm_depth_to_world_xyz(depth, pose)

        # Independent parity checks against the already-tested SCMR projection.
        camera_xyz = depth_to_organized_xyz(depth, frame="camera")
        camera_error = float(np.max(np.abs(camera_xyz - np.asarray(sample["raw_pc"], dtype=np.float32))))
        if camera_error > 1e-5:
            raise RuntimeError(
                f"Raw camera XYZ parity failed for {self.category}/{sid}: {camera_error}"
            )
        world_check = depth_to_organized_xyz(depth, frame="world", pose=pose)
        world_error = float(
            np.max(np.abs(world_xyz.astype(np.float32) - world_check))
        )
        if world_error > 1e-5:
            raise RuntimeError(
                f"M3DM world projection parity failed for {self.category}/{sid}: {world_error}"
            )

        processed64, foreground, m3dm_meta = m3dm_remove_point_cloud_background(world_xyz)
        processed32 = processed64.astype(np.float32)
        geometry = make_m3dm_native_geometry_bundle(
            processed32,
            foreground,
            image_size=self.image_size,
            grid_hw=(self.image_size // 14, self.image_size // 14),
            min_foreground_ratio=self.geometry_config.min_foreground_ratio,
            max_foreground_ratio=self.geometry_config.max_foreground_ratio,
            min_valid_ratio=self.geometry_config.min_valid_ratio,
        )
        if not geometry.quality["quality_pass"]:
            raise RuntimeError(
                f"M3DM foreground quality failed for {self.category}/{sid}: {geometry.quality}"
            )

        defect_type = str(sample["defect_type"])
        xyz_out = (
            self.case_root / "derived" / "m3dm_xyz" / split / defect_type / f"{sid}.tiff"
        )
        mask_out = (
            self.case_root / "derived" / "m3dm_masks" / split / defect_type / f"{sid}.png"
        )
        xyz_out.parent.mkdir(parents=True, exist_ok=True)
        mask_out.parent.mkdir(parents=True, exist_ok=True)
        # Keep the official preprocessor's float64 derived TIFF on disk.
        tifffile.imwrite(str(xyz_out), processed64, metadata=None)
        reread = tifffile.imread(str(xyz_out))
        if reread.dtype != np.float64 or not np.array_equal(reread, processed64):
            raise RuntimeError(f"M3DM derived XYZ TIFF roundtrip failed: {xyz_out}")
        if not cv2.imwrite(str(mask_out), foreground.astype(np.uint8) * 255):
            raise RuntimeError(f"Could not write M3DM foreground mask: {mask_out}")

        rgb_dino = self.dino(sample["rgb"])
        depth_mask = np.asarray(geometry.foreground_native, dtype=bool)
        if int(depth_mask.sum()) == 0:
            depth_parts = [depth_mask]
        else:
            depth_parts = self.part_builder.build(
                depth_mask,
                rgb_dino.feature_map,
                scheme=str(self.category_config.get("depth_part_scheme", "cluster")),
            )

        self.audit.counts["m3dm_preprocess"] += 1
        record = {
            "category": self.category,
            "split": split,
            "raw_split": raw_split,
            "sample_id": sid,
            "file_name": str(sample["file_name"]),
            "defect_type": defect_type,
            "label": int(sample["label"]),
            "rgb_view": 4,
            "raw_sources": {k: str(v.resolve()) for k, v in raw_paths.items()},
            "raw_source_sha256": source_hashes,
            "original_camera_xyz": str(Path(sample["xyz_path"]).resolve()),
            "original_camera_xyz_sha256": sha256_file(sample["xyz_path"]),
            "derived_m3dm_xyz": str(xyz_out.resolve()),
            "derived_m3dm_xyz_sha256": sha256_file(xyz_out),
            "derived_m3dm_xyz_dtype": "float64",
            "runtime_m3dm_xyz_dtype": "float32",
            "derived_foreground_mask": str(mask_out.resolve()),
            "derived_foreground_mask_sha256": sha256_file(mask_out),
            "camera_xyz_reprojection_max_abs": camera_error,
            "world_projection_max_abs_vs_scmr": world_error,
            "geometry_quality": geometry.quality,
            "m3dm_transform": m3dm_meta,
            "test_gt_used": False,
        }
        self.records.append(record)

        return {
            "rgb_dino": rgb_dino,
            "geometry": geometry,
            "depth_global_mask": depth_mask,
            "depth_part_masks": depth_parts,
            "depth_foreground_valid": bool(geometry.quality["quality_pass"]),
            "file_name": str(sample["file_name"]),
            "defect_type": defect_type,
            "label": int(sample["label"]),
            "rgb_path": str(sample["rgb_path"]),
            # Keep the original camera XYZ path for strict-K source identity.
            "xyz_path": str(sample["xyz_path"]),
            # M3DM geometry is a distinct in-memory representation.
            "m3dm_xyz": processed32,
            "m3dm_mask_native": foreground.copy(),
            "m3dm_xyz_path": str(xyz_out.resolve()),
            "m3dm_mask_path": str(mask_out.resolve()),
            "m3dm_meta": m3dm_meta,
            "cache_hit": False,
        }

    def write_manifest(self):
        path = self.case_root / "derived" / "m3dm_geometry_manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "SCMR_EYECANDIES_M3DM_DERIVED_GEOMETRY_V1",
            "protocol": M3DM_PROTOCOL,
            "category": self.category,
            "rgb_view": 4,
            "support_policy": "First-K normal support only",
            "query_count": 50,
            "records": self.records,
            "m3dm_source_url": M3DM_SOURCE_URL,
            "m3dm_source_blob_sha": M3DM_SOURCE_BLOB_SHA,
            "cfm_preprocess_function_body_sha": CFM_SOURCE_BLOB_SHA,
            "raw_camera_xyz_modified": False,
            "test_gt_used": False,
            "test_labels_used_for_fit": False,
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp.replace(path)
        return path, sha256_file(path)

    def release(self):
        self.dino = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
