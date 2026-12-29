"""Exact Few-shot V2 canonical spatial-block holdout implementation.

Ported from legacy_source/paper_experiments/g521_paired_memory_v2/fewshot_v2.py.
The algorithm and deterministic ordering are intentionally unchanged.
"""
from __future__ import annotations

import numpy as np

N_FOLDS = 4
GRID_SIZE = 32
EXPECTED_ANGLES = (0, 90, 180, 270)


def canonical_patch_ids(patches, angles, grid_size=GRID_SIZE):
    """Map rotated-grid patch IDs back to the original 0-degree grid."""
    patches = np.asarray(patches, dtype=np.int64).reshape(-1)
    angles = np.asarray(angles, dtype=np.int32).reshape(-1)

    if patches.shape != angles.shape:
        raise ValueError("Canonical patch/angle length mismatch")
    if grid_size <= 0 or np.any(patches < 0) or np.any(patches >= grid_size * grid_size):
        raise ValueError("Canonical patch ID outside grid")
    if not np.isin(angles, (0, 90, 180, 270)).all():
        raise ValueError("Unsupported ROT4 angle")

    r = patches // grid_size
    c = patches % grid_size
    cr = np.empty_like(r)
    cc = np.empty_like(c)

    m = angles == 0
    cr[m], cc[m] = r[m], c[m]

    m = angles == 90
    cr[m], cc[m] = c[m], grid_size - 1 - r[m]

    m = angles == 180
    cr[m], cc[m] = grid_size - 1 - r[m], grid_size - 1 - c[m]

    m = angles == 270
    cr[m], cc[m] = grid_size - 1 - c[m], r[m]

    return (cr * grid_size + cc).astype(np.int32)


def adaptive_spatial_fold_map(patch_ids, grid_size=GRID_SIZE, n_folds=N_FOLDS):
    """Create balanced, deterministic, source-specific spatial blocks."""
    ids = np.unique(np.asarray(patch_ids, dtype=np.int64).reshape(-1))
    if n_folds < 2 or len(ids) < n_folds:
        raise ValueError(
            f"Need at least {n_folds} unique foreground patches; got {len(ids)}"
        )
    if np.any(ids < 0) or np.any(ids >= grid_size * grid_size):
        raise ValueError("Spatial fold patch ID outside grid")

    coords = np.column_stack((ids // grid_size, ids % grid_size)).astype(np.int32)
    assignments = np.full(len(ids), -1, dtype=np.int16)
    next_fold = 0

    def recurse(local_indices, leaves):
        nonlocal next_fold
        if leaves == 1:
            assignments[local_indices] = next_fold
            next_fold += 1
            return

        left_leaves = leaves // 2
        right_leaves = leaves - left_leaves
        target = len(local_indices) * left_leaves / float(leaves)
        candidates = []

        for axis in (0, 1):
            values = coords[local_indices, axis]
            other = coords[local_indices, 1 - axis]
            order = np.lexsort((ids[local_indices], other, values))
            sorted_values = values[order]
            cuts = np.flatnonzero(sorted_values[:-1] < sorted_values[1:]) + 1
            span = int(np.ptp(values))

            for cut in cuts.tolist():
                if cut < left_leaves or len(local_indices) - cut < right_leaves:
                    continue
                score = (abs(float(cut) - target), -span, axis, cut)
                candidates.append((score, order, cut))

        if candidates:
            _, order, cut = min(candidates, key=lambda item: item[0])
        else:
            # Historical fallback for masks whose median falls inside one row/column.
            spans = np.ptp(coords[local_indices], axis=0)
            axis = int(np.argmax(spans))
            other = coords[local_indices, 1 - axis]
            order = np.lexsort((ids[local_indices], other, coords[local_indices, axis]))
            cut = int(round(target))
            cut = max(left_leaves, min(len(local_indices) - right_leaves, cut))

        recurse(local_indices[order[:cut]], left_leaves)
        recurse(local_indices[order[cut:]], right_leaves)

    recurse(np.arange(len(ids), dtype=np.int64), int(n_folds))

    if np.any(assignments < 0) or next_fold != n_folds:
        raise RuntimeError("Adaptive spatial partition did not assign every patch")

    fold_map = {int(pid): int(fid) for pid, fid in zip(ids, assignments)}
    fold_counts = [int(np.count_nonzero(assignments == f)) for f in range(n_folds)]
    if any(count <= 0 for count in fold_counts):
        raise RuntimeError("Adaptive spatial partition produced an empty fold")

    fold_bounds = []
    for fold in range(n_folds):
        xy = coords[assignments == fold]
        fold_bounds.append({
            "fold": int(fold),
            "count": int(len(xy)),
            "row_min": int(xy[:, 0].min()),
            "row_max": int(xy[:, 0].max()),
            "col_min": int(xy[:, 1].min()),
            "col_max": int(xy[:, 1].max()),
        })

    return fold_map, {
        "n_patches": int(len(ids)),
        "fold_counts": fold_counts,
        "fold_bounds": fold_bounds,
        "partition": "deterministic_balanced_recursive_kd_tree",
    }


def build_spatial_holdout_plan(groups, angles, patches, grid_size=GRID_SIZE, n_folds=N_FOLDS):
    """Build per-source folds; only the held-out source block is removed."""
    groups = np.asarray(groups).astype(str).reshape(-1)
    angles = np.asarray(angles, dtype=np.int32).reshape(-1)
    patches = np.asarray(patches, dtype=np.int32).reshape(-1)

    if not (len(groups) == len(angles) == len(patches)):
        raise ValueError("Spatial holdout identity length mismatch")
    if not len(groups):
        raise ValueError("Empty support identity arrays")

    canonical = canonical_patch_ids(patches, angles, grid_size)
    sources = sorted(set(groups.tolist()))
    row_folds = np.full(len(groups), -1, dtype=np.int16)
    source_fold_audits = {}
    expected_angles = {0, 90, 180, 270}

    for source in sources:
        source_rows = groups == source
        zero_rows = source_rows & (angles == 0)
        if not zero_rows.any():
            raise RuntimeError("Source has no angle-0 support rows: " + source)

        base_ids = canonical[zero_rows]
        fold_map, fold_audit = adaptive_spatial_fold_map(
            base_ids, grid_size=grid_size, n_folds=n_folds
        )
        base_set = set(base_ids.tolist())

        for angle in sorted(expected_angles):
            angle_set = set(canonical[source_rows & (angles == angle)].tolist())
            if angle_set != base_set:
                raise RuntimeError(
                    f"Canonical ROT4 foreground mismatch for {source}, angle={angle}: "
                    f"missing={len(base_set-angle_set)} extra={len(angle_set-base_set)}"
                )

        for row in np.flatnonzero(source_rows):
            patch = int(canonical[row])
            if patch not in fold_map:
                raise RuntimeError("Canonical patch missing from source fold map")
            row_folds[row] = fold_map[patch]

        source_fold_audits[source] = fold_audit

    if np.any(row_folds < 0):
        raise RuntimeError("Some support rows were not assigned a spatial fold")

    plans = []
    all_sources = set(sources)
    for source in sources:
        source_rows = groups == source
        for fold in range(n_folds):
            query_mask = source_rows & (angles == 0) & (row_folds == fold)
            heldout_mask = source_rows & (row_folds == fold)
            qi = np.flatnonzero(query_mask)
            mi = np.flatnonzero(~heldout_mask)

            if not len(qi) or not len(mi):
                raise RuntimeError(
                    f"Empty calibration query or memory for {source}, fold={fold}"
                )

            reference_sources = set(groups[mi].tolist())
            if reference_sources != all_sources:
                raise RuntimeError(
                    f"A support source disappeared from reference memory: {source}/{fold}"
                )

            heldout_ids = set(canonical[heldout_mask].tolist())
            source_memory = groups[mi] == source
            leaked = source_memory & np.isin(canonical[mi], list(heldout_ids))
            if np.any(leaked):
                raise RuntimeError(
                    f"Same-source canonical ROT4 leakage: {source}, fold={fold}"
                )

            excluded_angles = sorted(set(angles[heldout_mask].tolist()))
            if set(excluded_angles) != expected_angles:
                raise RuntimeError(
                    f"Held-out block does not cover all ROT4 angles: {source}, fold={fold}"
                )

            for other in sources:
                if other == source:
                    continue
                if not np.all(np.isin(np.flatnonzero(groups == other), mi)):
                    raise RuntimeError(
                        f"Non-held-out source was unexpectedly reduced: {other}, fold={fold}"
                    )

            plans.append({
                "source": source,
                "fold": int(fold),
                "query_indices": qi,
                "memory_indices": mi,
                "reference_sources": sorted(reference_sources),
                "heldout_canonical_patch_ids": sorted(heldout_ids),
                "excluded_rot4_angles": excluded_angles,
                "excluded_rot4_rows_for_source": int(heldout_mask.sum()),
            })

    return canonical, row_folds, source_fold_audits, plans
