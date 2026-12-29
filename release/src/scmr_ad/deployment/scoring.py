"""Frozen final-only UMR/CIR readout; CPU KNN, exact historical chunk sizes."""
from __future__ import annotations
from typing import Any
import numpy as np
from mmvad.methods.m2g.unified_bank import calibrated, knn_distance, top_mean
from mmvad.methods.m2j.core_readout import core_only_image_score

def _score_g20_reusing_geometry(
    *,
    common_rgb: np.ndarray,
    common_patch_ids: np.ndarray,
    common_mask: np.ndarray,
    boundary_mask: np.ndarray,
    captured_rgb: np.ndarray,
    captured_rgb_mask: np.ndarray,
    rgb_bank: np.ndarray,
    image_calibrators: dict,
    pixel_calibrators: dict,
    historical_geometry_score: float,
    historical_geometry_evidence: float,
    geometry_distances: np.ndarray,
    chunk: int = 48,
) -> dict[str, Any]:
    """Frozen G20 math consuming its own chunk-48 Geometry distances.

    The operations and dtypes mirror mmvad.methods.m2g.unified_bank.score_g20_image.
    E0 Geometry is computed separately with chunk=32 to preserve its original
    numerical path; this function receives the chunk=48 distances required for
    exact UMR/G20 pixel-map parity.
    """
    qr = np.asarray(common_rgb, dtype=np.float32)
    rgb_mem = np.asarray(rgb_bank, dtype=np.float32)
    if qr.ndim != 2 or qr.shape[1] != 768 or len(qr) == 0:
        raise ValueError("common_rgb must have shape (N,768), N>0")
    if rgb_mem.ndim != 2 or rgb_mem.shape[1] != 768 or len(rgb_mem) == 0:
        raise ValueError("rgb_bank must have shape (N,768), N>0")
    if not np.isfinite(qr).all() or not np.isfinite(rgb_mem).all():
        raise ValueError("Non-finite RGB features or bank")

    pids = np.asarray(common_patch_ids)
    if pids.ndim != 1 or len(pids) != len(qr) or not np.issubdtype(pids.dtype, np.integer):
        raise ValueError("Common patch IDs must be integer vector with one ID per patch")
    if (pids < 0).any() or (pids >= 1024).any() or len(np.unique(pids)) != len(pids):
        raise ValueError("Invalid or repeated common patch IDs")

    common = np.asarray(common_mask, dtype=bool)
    ring = np.asarray(boundary_mask, dtype=bool)
    raw = np.asarray(captured_rgb, dtype=np.float32)
    rawmask = np.asarray(captured_rgb_mask, dtype=bool)
    if common.shape != (32, 32) or ring.shape != (32, 32) or rawmask.shape != (32, 32):
        raise ValueError("M2-G20 expects 32x32 masks")
    if raw.shape != (32, 32, 768) or not np.isfinite(raw).all():
        raise ValueError("M2-G20 expects finite 32x32x768 RGB capture")
    if not np.array_equal(np.sort(pids), np.flatnonzero(common.reshape(-1))):
        raise ValueError("Query patch indices differ from historical common mask")
    if np.any(common & ~rawmask) or np.any(ring & common):
        raise ValueError("Common exceeds captured RGB mask or ring overlaps common")
    if np.any(ring & (np.linalg.norm(raw, axis=2) <= 1e-8)):
        raise ValueError("Selected boundary query has no RGB feature support")

    rawflat = raw.reshape(-1, 768)
    raw_parity = float(np.max(np.abs(rawflat[pids] - qr)))
    if raw_parity > 0.01:
        raise ValueError(f"Recaptured common RGB features incompatible with parent: {raw_parity}")

    old_geo_score = float(historical_geometry_score)
    old_geo_evi = float(historical_geometry_evidence)
    if not np.isfinite((old_geo_score, old_geo_evi)).all():
        raise ValueError("Frozen geometry readout is invalid")
    for branch in ("rgb", "geometry"):
        if branch not in image_calibrators or branch not in pixel_calibrators:
            raise ValueError(f"Missing {branch} frozen calibrator")

    geo_dist = np.asarray(geometry_distances, dtype=np.float32)
    if geo_dist.shape != (len(qr),) or not np.isfinite(geo_dist).all():
        raise ValueError("Precomputed Geometry distances do not align with common patches")

    # Exact G20 RGB core/ring retrieval. Geometry retrieval is reused above.
    core_dist = knn_distance(qr, rgb_mem, chunk=chunk)
    ring_dist = knn_distance(rawflat[ring.reshape(-1)], rgb_mem, chunk=chunk)

    rgb_raw = top_mean(np.concatenate((core_dist, ring_dist)))
    rgb_evi = float(calibrated(rgb_raw, image_calibrators["rgb"]))
    geo_evi = float(calibrated(old_geo_score, image_calibrators["geometry"]))
    final = 0.5 * (rgb_evi + geo_evi)
    core_raw = top_mean(core_dist)
    core_image = core_only_image_score(core_raw, old_geo_evi, image_calibrators["rgb"])

    common_rgb_px = 0.5 * calibrated(core_dist, pixel_calibrators["rgb"])
    common_geo_px = 0.5 * calibrated(geo_dist, pixel_calibrators["geometry"])
    ring_rgb_px = 0.5 * calibrated(ring_dist, pixel_calibrators["rgb"])
    out = np.full((32, 32), -0.02, dtype=np.float32)
    out.reshape(-1)[pids] = common_rgb_px + common_geo_px
    out[ring] = ring_rgb_px

    return {
        "rgb_score": rgb_raw,
        "geometry_score": old_geo_score,
        "rgb_evidence": rgb_evi,
        "geometry_evidence": geo_evi,
        "final_score": final,
        "core_rgb_raw": core_raw,
        "core_image_score": core_image,
        "extra_query_cells": int(ring.sum()),
        "pixel_map": out.astype(np.float16),
        "pixel_float32_map": out,
        "core_rgb_distances": core_dist,
        "ring_rgb_distances": ring_dist,
        "core_geometry_distances": geo_dist,
        "capture_vs_parent_max_abs_error": raw_parity,
    }
