"""Eyecandies-only, GT-free geometric foreground selection (V2).

Protocol: reject candidate components touching the image boundary and require
exactly one interior connected component. Plane fitting, residual geometry,
DINO weights, and numerical descriptors remain the original frozen routines.
The original largest-component policy is NOT silently relaxed. The new policy
has its own version/receipts, and all categories must use it for fair evaluation.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..geometry.base_depth import BaseRuntimeGeometry
from ..geometry.plane import PlaneRelativeGeometryExtractor, _finite_xyz

POLICY = "SCMR_EYECANDIES_INTERIOR_CC_V2"


def reconstruct_candidates(xyz, quality, cfg):
    """Reproduce the frozen plane residual + morphology/area filtering exactly."""
    arr = _finite_xyz(xyz)
    h, w = arr.shape[:2]
    valid = np.isfinite(arr).all(axis=-1) & (np.abs(arr[..., 2]) > 1.0e-12)
    a, b, c = (float(x) for x in quality["coefficients"])
    denominator = max(float(np.sqrt(a*a + b*b + 1.0)), 1.0e-8)
    residual = (arr[..., 2] - (a*arr[..., 0] + b*arr[..., 1] + c)) / denominator
    residual[~valid] = 0.0
    binary = (valid & (np.abs(residual) > float(quality["distance_threshold"]))).astype(np.uint8)
    k = max(1, int(cfg.morphology_kernel))
    if k % 2 == 0:
        k += 1
    kernel = np.ones((k, k), dtype=np.uint8)
    clean = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel,
                             iterations=max(0, int(cfg.close_iterations)))
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel,
                             iterations=max(0, int(cfg.open_iterations)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    min_area = max(16, int(h * w * float(cfg.min_component_ratio)))
    eligible = [idx for idx in range(1, count)
                if int(stats[idx, cv2.CC_STAT_AREA]) >= min_area]
    return valid, residual, labels, stats, eligible


def choose_interior(labels, stats, eligible):
    """Deterministic, category-independent selector. No labels or GT used.

    Require exactly one interior object component, and at least one rejected
    border-touching component. Never choose a fallback by image label or shot.
    """
    h, w = labels.shape
    internal, boundary = [], []
    components = []
    for idx in eligible:
        area = int(stats[idx, cv2.CC_STAT_AREA])
        bbox = (int(stats[idx, cv2.CC_STAT_LEFT]), int(stats[idx, cv2.CC_STAT_TOP]),
                int(stats[idx, cv2.CC_STAT_WIDTH]), int(stats[idx, cv2.CC_STAT_HEIGHT]))
        mask = labels == idx
        edge = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        record = {"component_id": int(idx), "area": area, "bbox_xywh": list(bbox),
                  "touches_image_boundary": edge}
        components.append(record)
        (boundary if edge else internal).append(int(idx))
    if len(internal) != 1 or not boundary:
        raise RuntimeError("AMBIGUOUS_EYECANDIES_INTERIOR_FOREGROUND "
                           f"interior={len(internal)} border={len(boundary)} "
                           f"eligible={len(eligible)} components={components}")
    selected_id = internal[0]
    result = labels == selected_id
    if not result.any() or result[0].any() or result[-1].any() or result[:, 0].any() or result[:, -1].any():
        raise RuntimeError("INVALID_INTERIOR_MASK")
    total = sum(c["area"] for c in components)
    stats_out = {"foreground_policy": POLICY, "eligible_component_count": len(eligible),
                 "border_component_count": len(boundary), "interior_component_count": len(internal),
                 "selected_component_id": selected_id, "selected_pixels": int(result.sum()),
                 "selected_fraction_of_candidates": float(result.sum()/max(total,1)),
                 "original_candidate_component_areas": [c["area"] for c in components],
                 "components": components}
    return result, stats_out


class EyecandiesInteriorPlaneExtractor(PlaneRelativeGeometryExtractor):
    """Freeze the original plane fit and descriptors, changing only foreground policy."""

    def extract(self, raw_pc):
        xyz = _finite_xyz(raw_pc)
        original = super().extract(xyz)
        quality = dict(original.quality)
        valid, residual, labels, stats, eligible = reconstruct_candidates(xyz, quality, self.config)
        # Validate reconstructed component accounting against the original mode.
        kept = np.isin(labels, eligible) if eligible else np.zeros(labels.shape, dtype=bool)
        orig_selected_area = int(original.foreground_native.sum())
        if eligible:
            max_area = max(int(stats[idx, cv2.CC_STAT_AREA]) for idx in eligible)
            if orig_selected_area != max_area:
                raise RuntimeError("FROZEN_PLANE_COMPONENT_RECONSTRUCTION_MISMATCH")
        mask, selection = choose_interior(labels, stats, eligible)
        ratio = float(mask.mean())
        gates = {
            "valid_ratio": float(quality["valid_ratio"]) >= float(self.config.min_valid_ratio),
            "plane_inlier_ratio": float(quality["plane_inlier_ratio"]) >= float(self.config.min_plane_inlier_ratio),
            "selected_area_range": float(self.config.min_foreground_ratio) <= ratio <= float(self.config.max_foreground_ratio),
        }
        if not all(gates.values()):
            raise RuntimeError(f"EYECANDIES_INTERIOR_FOREGROUND_GATE_FAIL {gates}")
        surface = self._surface_maps(xyz, residual, valid,
                                     np.asarray(quality["plane_normal"], dtype=np.float32))
        descriptors, valid_grid, fg_grid, residual_grid = self._aggregate_descriptors(
            residual, valid, mask, surface)
        if not np.isfinite(descriptors).all() or not fg_grid.any():
            raise RuntimeError("INVALID_INTERIOR_GEOMETRY_DESCRIPTORS")
        original.descriptors = descriptors
        original.valid_grid = valid_grid
        original.foreground_grid = fg_grid
        original.residual_grid = residual_grid
        original.foreground_native = np.asarray(mask, dtype=bool)
        original.foreground_image = cv2.resize(mask.astype(np.uint8),
            (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST).astype(bool)
        quality.update(selection)
        quality.update({"quality_pass_original": bool(quality["quality_pass"]),
                        "original_largest_component_fraction": float(quality["largest_component_fraction"]),
                        "original_foreground_ratio": float(quality["foreground_ratio"]),
                        "foreground_ratio": ratio,
                        "quality_pass": bool(all(gates.values())),
                        "quality_gates_v2": gates,
                        "original_plane_fit_unchanged": True,
                        "original_depth_residual_unchanged": True,
                        "original_largest_fraction_gate_not_used_in_v2": True,
                        "selected_mask_source": "native XYZ plane-residual morphology; no GT or RGB class labels"})
        original.quality = quality
        return original


class EyecandiesBaseRuntimeGeometry(BaseRuntimeGeometry):
    """Existing RGB DINO/parts builder with explicit Eyecandies geometry policy."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        prev = self.geometry_extractor
        self.geometry_extractor = EyecandiesInteriorPlaneExtractor(
            prev.config, image_size=prev.image_size, grid_hw=prev.grid_hw)
