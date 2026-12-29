"""CFM-compatible 99-threshold PRO protocol.

Numerical implementation: pinned 3D-ADS utils/au_pro_util.py (MIT), which
credits the MVTec evaluation code (BSD-3-Clause). See release/LICENSES and
THIRD_PARTY_NOTICES.md. CFM names the evaluation protocol, not the code source.
"""
import hashlib
from pathlib import Path
import numpy as np

SOURCE_URL = "https://github.com/eliahuhorwitz/3D-ADS/blob/612eb7b3ef873212461a836861c480eece7fd6e3/utils/au_pro_util.py"
REFERENCE_BLOB_SHA = "7666946b5e4aafe8e63235e31b34ef4f1884bc0a"
UPSTREAM_SOURCE_SHA256 = "dbf1a0978a9137a5e328d274478cafd48f7ed04fa1a19599b3db67f04e873365"
UPSTREAM_SOURCE_PATH = Path(__file__).with_name("_ads_au_pro.py")
if hashlib.sha256(UPSTREAM_SOURCE_PATH.read_bytes()).hexdigest() != UPSTREAM_SOURCE_SHA256:
    raise RuntimeError("Pinned 3D-ADS evaluator source changed")
from . import _ads_au_pro as _vendor

NUM_THRESHOLDS = 99
FPR_LIMITS = (0.30, 0.10, 0.05, 0.01)
PRO_KEYS = ("AUPRO_30_pct", "AUPRO_10_pct", "AUPRO_05_pct", "AUPRO_01_pct")
GroundTruthComponent = _vendor.GroundTruthComponent


def _inputs(anomaly_maps, ground_truth_maps):
    if not len(anomaly_maps) or len(anomaly_maps) != len(ground_truth_maps):
        raise RuntimeError("Empty maps or prediction/GT count mismatch")
    predictions = [np.asarray(p) for p in anomaly_maps]
    masks = [np.asarray(g) for g in ground_truth_maps]
    for p, g in zip(predictions, masks):
        if p.ndim != 2 or g.shape != p.shape or not p.size:
            raise RuntimeError("Prediction/GT shape mismatch")
        if not np.isfinite(p).all() or not np.isin(g, [0, 1]).all():
            raise RuntimeError("Nonfinite prediction or nonbinary GT")
    if not any(np.any(g == 0) for g in masks):
        raise RuntimeError("No normal pixels")
    if not any(np.any(g == 1) for g in masks):
        raise RuntimeError("No GT defect components")
    return predictions, masks


def collect_anomaly_scores(anomaly_maps, ground_truth_maps):
    return _vendor.collect_anomaly_scores(*_inputs(anomaly_maps, ground_truth_maps))


def trapezoid(x, y, x_max=None):
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise RuntimeError("Nonfinite PRO curve values")
    return _vendor.trapezoid(x, y, x_max=x_max)


def _curve(predictions, masks):
    fpr, pro = _vendor.compute_pro(predictions, masks, num_thresholds=NUM_THRESHOLDS)
    fpr, pro = np.asarray(fpr, dtype=np.float64), np.asarray(pro, dtype=np.float64)
    if fpr.shape != (100,) or pro.shape != (100,):
        raise RuntimeError("Unexpected CFM99 curve length")
    if not (np.isfinite(fpr).all() and np.isfinite(pro).all()):
        raise RuntimeError("Nonfinite PRO curve")
    if np.any(np.diff(fpr) < -1e-12) or np.any(np.diff(pro) < -1e-10):
        raise RuntimeError("Nonmonotonic PRO curve")
    return fpr, pro


def compute_pro(anomaly_maps, ground_truth_maps, num_thresholds=NUM_THRESHOLDS):
    """Compatibility diagnostic API, including the original threshold vector."""
    if num_thresholds != NUM_THRESHOLDS:
        raise RuntimeError("CFM99 requires exactly 99 thresholds")
    predictions, masks = _inputs(anomaly_maps, ground_truth_maps)
    fpr, pro = _curve(predictions, masks)
    # Upstream returns only FPR and PRO. Reconstruct the diagnostic thresholds
    # from normal scores; this is not used by the main metric evaluation.
    normals = np.concatenate([p[g == 0].astype(np.float64, copy=False)
                              for p, g in zip(predictions, masks)])
    normals.sort()
    idx = np.linspace(0, normals.size - 1, num=NUM_THRESHOLDS, dtype=int)
    thresholds = [0.0] + normals[idx].tolist()
    return fpr, pro, thresholds[::-1]


def calculate_au_pro_pct(anomaly_maps, ground_truth_maps):
    fpr, pro = _curve(*_inputs(anomaly_maps, ground_truth_maps))
    result = {key: float(trapezoid(fpr, pro, x_max=limit) / limit * 100.0)
              for key, limit in zip(PRO_KEYS, FPR_LIMITS)}
    if not all(np.isfinite(v) and 0 <= v <= 100 for v in result.values()):
        raise RuntimeError("Invalid CFM99 metric")
    return result
