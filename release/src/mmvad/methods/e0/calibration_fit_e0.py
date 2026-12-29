"""E0-only Few-shot V2 calibration, extracted from G521 fit_readouts_fewshot.

This implementation computes only E0_common_independent during calibration.
It preserves the historical spatial-block protocol and E0 score/readout math,
without running E1-E3c negative-control branches that do not contribute to E0.
"""
from __future__ import annotations

import numpy as np

from .spatial_holdout import build_spatial_holdout_plan
from .readout import Readout, sample_values
from .scoring import score_independent_pair, make_map, top_mean

E0_METHOD = "E0_common_independent"
CALIBRATION_PROTOCOL = "support_only_canonical_adaptive_spatial_block_holdout_v2"


def _normalize(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def fit_e0_readout(bundle, *, k=5, temperature=0.05, chunk=32, n_folds=4, grid_size=32):
    """Fit E0 image/pixel readouts using support-only spatial-block holdout.

    The E0 raw branch scores are exactly the independent RGB/Geometry outputs
    returned by historical evaluate_e3c.score_pair_e3c()[E0_METHOD]. Other
    method branches and their negative-control diagnostics are intentionally
    not computed. This changes audit breadth, not E0 calibration values.
    """
    sr = _normalize(np.asarray(bundle["support_rgb"], dtype=np.float32))
    sg = _normalize(np.asarray(bundle["support_geo"], dtype=np.float32))
    groups = np.asarray(bundle["support_group_id"]).astype(str)
    angles = np.asarray(bundle["support_angle"], dtype=np.int32)
    patches = np.asarray(bundle["support_patch_id"], dtype=np.int32)

    if not (len(sr) == len(sg) == len(groups) == len(angles) == len(patches)):
        raise ValueError("Support feature/identity row mismatch")
    if sr.ndim != 2 or sg.ndim != 2:
        raise ValueError("Support features must be two-dimensional")
    if not np.isfinite(sr).all() or not np.isfinite(sg).all():
        raise ValueError("Non-finite support features")

    sources = sorted(set(groups.tolist()))
    canonical, row_folds, source_fold_audits, plans = build_spatial_holdout_plan(
        groups, angles, patches, grid_size=grid_size, n_folds=n_folds
    )

    calibration_records = []
    rgb_pool = []
    geometry_pool = []
    audits = []
    source_record_counts = {source: 0 for source in sources}

    for plan in plans:
        source = plan["source"]
        fold = int(plan["fold"])
        qi = plan["query_indices"]
        mi = plan["memory_indices"]

        if not np.all(groups[qi] == source) or not np.all(angles[qi] == 0):
            raise RuntimeError("Calibration query must be one source at angle 0")

        pair = score_independent_pair(
            sr[qi], sg[qi], sr[mi], sg[mi],
            k=k, temperature=temperature, chunk=chunk,
            memory_normalized=True,
        )

        qpatch = patches[qi]
        if not np.array_equal(qpatch, canonical[qi]):
            raise RuntimeError("Angle-0 patch IDs must equal canonical patch IDs")
        if len(np.unique(qpatch)) != len(qpatch):
            raise RuntimeError("Duplicate calibration patch IDs")

        expected_mask = np.zeros(grid_size * grid_size, dtype=bool)
        expected_mask[qpatch] = True
        expected_mask = expected_mask.reshape(grid_size, grid_size)

        source_heldout = (groups == source) & (row_folds == fold)
        excluded_angles = sorted(set(angles[source_heldout].tolist()))
        if excluded_angles != [0, 90, 180, 270]:
            raise RuntimeError("Calibration holdout did not exclude all ROT4 views")

        rm, rv = make_map(pair.rgb, qpatch, (grid_size, grid_size))
        gm, gv = make_map(pair.geometry, qpatch, (grid_size, grid_size))
        if not (np.array_equal(rv, gv) and np.array_equal(rv, expected_mask)):
            raise RuntimeError("Calibration RGB/Geometry mask mismatch")

        calibration_records.append({
            "rgb": top_mean(rm[rv]),
            "geometry": top_mean(gm[gv]),
        })
        rgb_pool.append(sample_values(rm, rv, 512))
        geometry_pool.append(sample_values(gm, gv, 512))
        source_record_counts[source] += 1

        audits.append({
            "calibration_protocol": CALIBRATION_PROTOCOL,
            "method": E0_METHOD,
            "heldout_source_id": source,
            "fold": fold,
            "heldout_angle": 0,
            "heldout_patch_ids": qpatch.tolist(),
            "heldout_canonical_patch_ids": plan["heldout_canonical_patch_ids"],
            "excluded_rot4_angles": excluded_angles,
            "excluded_rot4_rows_for_source": int(source_heldout.sum()),
            "same_source_canonical_leakage_rows": 0,
            "source_fold_counts": source_fold_audits[source]["fold_counts"],
            "source_fold_bounds": source_fold_audits[source]["fold_bounds"],
            "query_rows": int(len(qpatch)),
            "reference_rows": int(len(mi)),
            "reference_source_count": len(set(groups[mi].tolist())),
            "reference_source_ids": sorted(set(groups[mi].tolist())),
            "other_sources_kept_complete": True,
            "negative_control_branches": "not_computed_e0_only",
        })

    for source, count in source_record_counts.items():
        if count != n_folds:
            raise RuntimeError(
                f"Expected {n_folds} spatial calibration folds for {source}; got {count}"
            )

    expected_records = len(sources) * n_folds
    if len(calibration_records) != expected_records:
        raise RuntimeError(
            f"E0 calibration record count mismatch: {len(calibration_records)} != {expected_records}"
        )

    readout = Readout().fit(
        calibration_records,
        {"rgb": rgb_pool, "geometry": geometry_pool},
    )
    return readout, audits
