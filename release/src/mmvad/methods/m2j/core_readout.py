"""Independent M2-J G20 core-only *image* readout.

Historical provenance: legacy_source/g521_m2j_core_readout_v1.py::image_readout
and legacy_source/g521_m2_boundary_retrieval_v1.py::calibrate.

This module does NOT construct G20 memory, recompute KNN patch scores,
create pixel anomaly maps, or use query labels during prediction.
"""
from __future__ import annotations
from typing import Mapping
import numpy as np

CORE_METHOD = "M2_J_G20_core_only_image"


def calibrated_evidence(raw_score: float, calibration: Mapping) -> float:
    """Match historical float64 clip/softplus/negative-slope calibration."""
    x = float(raw_score)
    median = float(calibration["median"])
    scale = float(calibration["scale"])
    negative_slope = float(calibration.get("negative_slope", 0.02))
    if not np.isfinite([x, median, scale, negative_slope]).all():
        raise ValueError("M2-J readout inputs must be finite")
    if scale <= 0 or negative_slope < 0:
        raise ValueError("M2-J readout scale/slope invalid")
    z = np.clip((np.asarray(x, dtype=np.float64) - median) / scale, -12., 12.)
    e = np.logaddexp(0., z) - np.log(2.)
    return float(np.where(e < 0, negative_slope * e, e))


def core_only_image_score(core_rgb_raw: float,
                          geometry_evidence: float,
                          rgb_image_calibration: Mapping) -> float:
    """Historical core-only: .5 * (RGB normal evidence + E0 geometry evidence)."""
    geo = float(geometry_evidence)
    if not np.isfinite(geo):
        raise ValueError("M2-J Geometry evidence must be finite")
    rgb = calibrated_evidence(core_rgb_raw, rgb_image_calibration)
    return float(0.5 * (rgb + geo))
