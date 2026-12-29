"""Standalone legacy-equivalent M2-G20 single-bank RGB inference.

Historical reference (oracle-only, NOT imported):
  g521_m2g_unified_budget_v1.py::compute
  g521_m2_boundary_retrieval_v1.py::{knn_distance,calibrate,topmean}
  g521_m2d_factorial_v1.py::new_score_rows

All common foreground AND one-cell RGB boundary candidate patches query
THE SAME M2-F20 normal RGB memory bank. Geometry stays the original normal
support memory; the existing E0 image calibration is never retrained here.
No query labels, test GT, evaluation metrics, or legacy code enter this module.
"""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np

from mmvad.methods.m2f.bank_builder import normalize
from mmvad.methods.m2j.core_readout import core_only_image_score

G20 = 'M2_G20_unified_single_bank'
GRID = (32, 32)
RGB_D = 768
GEO_D = 1536


def _matrix(value: np.ndarray, dim: int, label: str, *, allow_empty: bool = False) -> np.ndarray:
    x = np.asarray(value, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != dim or (not allow_empty and len(x) == 0):
        raise ValueError(f'{label} must have shape (N,{dim}), N>0 unless allow_empty')
    if not np.isfinite(x).all():
        raise ValueError(f'{label} has nonfinite elements')
    return x


def knn_distance(query: np.ndarray, bank_normalized: np.ndarray, *, chunk: int = 48) -> np.ndarray:
    """Exactly the historical float32 cosine nearest-neighbor distance.

    The memory has ALREADY been normalized by the support-only bank builder.
    Keep legacy per-chunk normalization, float32 GEMM and max-reduction order.
    """
    q = np.asarray(query, np.float32)
    bank = np.asarray(bank_normalized, np.float32)
    if q.ndim != 2 or bank.ndim != 2 or q.shape[1] != bank.shape[1] or len(bank) == 0:
        raise ValueError('KNN shape/memory mismatch')
    if not isinstance(chunk, int) or chunk < 1:
        raise ValueError('KNN chunk must be positive integer')
    if not np.isfinite(q).all() or not np.isfinite(bank).all():
        raise ValueError('KNN nonfinite input')
    out = np.zeros(len(q), np.float32)
    for start in range(0, len(q), chunk):
        qi = normalize(q[start:start + chunk])
        out[start:start + len(qi)] = 1.0 - (qi @ bank.T).max(axis=1)
    return out


def calibrated(raw: np.ndarray | float, calibration: Mapping) -> np.ndarray:
    """Historical vectorized float64 clipped/shifted softplus with negative tail."""
    x = np.asarray(raw, dtype=np.float64)
    median = float(calibration['median'])
    scale = float(calibration['scale'])
    neg = float(calibration.get('negative_slope', 0.02))
    if not np.isfinite(x).all() or not np.isfinite((median, scale, neg)).all() or scale <= 0:
        raise ValueError('Invalid calibration inputs')
    z = np.clip((x - median) / scale, -12.0, 12.0)
    e = np.logaddexp(0.0, z) - np.log(2.0)
    return np.where(e < 0, neg * e, e)


def top_mean(values: np.ndarray, *, ratio: float = 0.02) -> float:
    """Historical Top-2% float32 reduction (not float64 mean)."""
    v = np.asarray(values, np.float32).reshape(-1)
    if not len(v) or not np.isfinite(v).all() or ratio <= 0 or ratio > 1:
        raise ValueError('top_mean requires nonempty finite values and ratio in (0,1]')
    k = max(1, int(np.ceil(len(v) * ratio)))
    return float(np.mean(np.partition(v, len(v) - k)[-k:]))


def score_g20_image(
    *,
    common_rgb: np.ndarray,
    common_geo: np.ndarray,
    common_patch_ids: np.ndarray,
    common_mask: np.ndarray,
    boundary_mask: np.ndarray,
    captured_rgb: np.ndarray,
    captured_rgb_mask: np.ndarray,
    rgb_bank: np.ndarray,
    geometry_bank: np.ndarray,
    image_calibrators: Mapping,
    pixel_calibrators: Mapping,
    historical_geometry_score: float,
    historical_geometry_evidence: float,
    chunk: int = 48,
) -> dict:
    """Score one test image from immutable features, support banks and masks.

    `historical_geometry_score`/`historical_geometry_evidence` are the
    frozen E0 geometry branch's *unlabelled* per-image outputs. The geometry
    distances used for the pixel map are freshly computed against its frozen
    normal support memory, as in legacy M2-G20.
    """
    qr = _matrix(common_rgb, RGB_D, 'common_rgb')
    qg = _matrix(common_geo, GEO_D, 'common_geo')
    rgb_mem = _matrix(rgb_bank, RGB_D, 'rgb_bank')
    geo_mem = _matrix(geometry_bank, GEO_D, 'geometry_bank')
    if len(qr) != len(qg):
        raise ValueError('Paired common RGB/Geometry rows differ')
    pids = np.asarray(common_patch_ids)
    if pids.ndim != 1 or len(pids) != len(qr) or not np.issubdtype(pids.dtype, np.integer):
        raise ValueError('Common patch IDs must be integer vector with one ID per patch')
    if (pids < 0).any() or (pids >= 1024).any() or len(np.unique(pids)) != len(pids):
        raise ValueError('Invalid or repeated common patch IDs')
    common = np.asarray(common_mask, dtype=bool)
    ring = np.asarray(boundary_mask, dtype=bool)
    raw = np.asarray(captured_rgb, dtype=np.float32)
    rawmask = np.asarray(captured_rgb_mask, dtype=bool)
    if common.shape != GRID or ring.shape != GRID or rawmask.shape != GRID or raw.shape != (32,32,RGB_D):
        raise ValueError('M2-G20 expects 32x32 masks and 32x32x768 RGB capture')
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite captured RGB features')
    if not np.array_equal(np.sort(pids), np.flatnonzero(common.reshape(-1))):
        raise ValueError('Query patch indices differ from historical common mask')
    if np.any(common & ~rawmask) or np.any(ring & common):
        raise ValueError('Common exceeds captured RGB mask or ring overlaps common')
    if np.any(ring & (np.linalg.norm(raw, axis=2) <= 1e-8)):
        raise ValueError('Selected boundary query has no RGB feature support')
    rawflat = raw.reshape(-1, RGB_D)
    raw_parity = float(np.max(np.abs(rawflat[pids] - qr)))
    if raw_parity > 0.01:
        raise ValueError(f'Recaptured common RGB features incompatible with parent: {raw_parity}')
    old_geo_score = float(historical_geometry_score)
    old_geo_evi = float(historical_geometry_evidence)
    if not np.isfinite((old_geo_score, old_geo_evi)).all():
        raise ValueError('Frozen geometry readout is invalid')
    for branch in ('rgb', 'geometry'):
        if branch not in image_calibrators or branch not in pixel_calibrators:
            raise ValueError(f'Missing {branch} frozen calibrator')

    # Both common and ring use the identical bank object: single-bank G20.
    core_dist = knn_distance(qr, rgb_mem, chunk=chunk)
    ring_dist = knn_distance(rawflat[ring.reshape(-1)], rgb_mem, chunk=chunk)
    geo_dist = knn_distance(qg, geo_mem, chunk=chunk)

    rgb_raw = top_mean(np.concatenate((core_dist, ring_dist)))
    rgb_evi = float(calibrated(rgb_raw, image_calibrators['rgb']))
    geo_evi = float(calibrated(old_geo_score, image_calibrators['geometry']))
    final = .5 * (rgb_evi + geo_evi)
    core_raw = top_mean(core_dist)
    # M2-J phase8.0 keeps *historical E0 geometry_evidence*, not the
    # recalculated version; preserve that distinction for its own replay.
    core_image = core_only_image_score(core_raw, old_geo_evi, image_calibrators['rgb'])

    common_rgb_px = .5 * calibrated(core_dist, pixel_calibrators['rgb'])
    common_geo_px = .5 * calibrated(geo_dist, pixel_calibrators['geometry'])
    ring_rgb_px = .5 * calibrated(ring_dist, pixel_calibrators['rgb'])
    out = np.full(GRID, -.02, dtype=np.float32)
    out.reshape(-1)[pids] = common_rgb_px + common_geo_px
    out[ring] = ring_rgb_px
    return {
        'rgb_score': rgb_raw,
        'geometry_score': old_geo_score,
        'rgb_evidence': rgb_evi,
        'geometry_evidence': geo_evi,
        'final_score': final,
        'core_rgb_raw': core_raw,
        'core_image_score': core_image,
        'extra_query_cells': int(ring.sum()),
        'pixel_map': out.astype(np.float16),
        'pixel_float32_map': out,
        'core_rgb_distances': core_dist,
        'ring_rgb_distances': ring_dist,
        'core_geometry_distances': geo_dist,
        'capture_vs_parent_max_abs_error': raw_parity,
    }
