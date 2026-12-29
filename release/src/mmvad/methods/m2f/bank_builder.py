"""Independent, label-free M2-F fixed-budget RGB memory bank construction.

This module implements the historical G521_M2F_BUDGET_MATCH_V1 support-only
selection. It does not import legacy source, perform test inference, or write
any artifacts. The caller supplies immutable parent features and *normal
training support* raw RGB shards; never query/test data.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np

F10 = "M2_F10_budgetmatch_10pct_boundary"
F20 = "M2_F20_budgetmatch_20pct_boundary"
METHODS = (F10, F20)
ANGLES = (0, 90, 180, 270)


def normalize(features: np.ndarray) -> np.ndarray:
    """Historical float32 rowwise L2 normalization (same operation order)."""
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a finite N x D feature matrix")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.asarray(x / np.maximum(norm, 1e-12), dtype=np.float32)


def dilate_one(mask: np.ndarray) -> np.ndarray:
    """Exactly one grid-cell eight-connected dilation, no edge wraparound."""
    m = np.asarray(mask, dtype=bool)
    if m.shape != (32, 32):
        raise ValueError("One-cell dilation requires a 32 x 32 mask")
    p = np.pad(m, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    out = np.zeros_like(m)
    for di in range(3):
        for dj in range(3):
            out |= p[di:di + 32, dj:dj + 32]
    return out


def _basename(x: object) -> str:
    return str(x).replace("\\", "/").rsplit("/", 1)[-1]


def _source_ids(parent: Mapping[str, np.ndarray], selected_files: list[str], shot: int) -> tuple[np.ndarray, list[str]]:
    if shot not in (1, 2, 4):
        raise ValueError("Only First-K 1/2/4-shot is supported")
    if selected_files != [f"{i:03d}.png" for i in range(shot)]:
        raise ValueError("Selected support files are not deterministic First-K")
    ids = np.asarray(parent["support_group_id"]).astype(str)
    source_ids = sorted(set(ids.tolist()))
    selected_sources = [group for group in source_ids if _basename(group) in set(selected_files)]
    if len(selected_sources) != shot or len({_basename(g) for g in selected_sources}) != shot:
        raise ValueError("Missing/duplicate selected support source IDs")
    return ids, selected_sources


def support_banks_input(
    parent: Mapping[str, np.ndarray],
    selected_files: list[str],
    shot: int,
    support_shards: Mapping[tuple[str, int], Path],
) -> dict:
    """Build old foreground bank + r=1 normal boundary bank from support only.

    ``support_shards`` is a mapping (full source_id, angle)->immutable NPZ path
    with fields ``features`` (32,32,768) and ``mask`` (32,32). Those NPZs must
    originate from normal *support*, never test/query inputs.
    """
    ids, selected_groups = _source_ids(parent, selected_files, shot)
    angles = np.asarray(parent["support_angle"], dtype=int)
    patch = np.asarray(parent["support_patch_id"], dtype=int)
    rgb = np.asarray(parent["support_rgb"], dtype=np.float32)
    if len(angles) != len(ids) or len(patch) != len(ids) or rgb.shape != (len(ids), 768):
        raise ValueError("Parent feature/identity dimensions mismatch")
    if np.any((patch < 0) | (patch >= 1024)):
        raise ValueError("Support patch IDs out of grid")
    selection = np.isin(ids, selected_groups)
    old_mem = normalize(rgb[selection])
    if len(old_mem) == 0:
        raise ValueError("Empty selected foreground bank")
    border = []
    expanded_rows = 0
    max_support_abs_error = 0.0
    for group in selected_groups:
        for angle in ANGLES:
            key = (group, angle)
            if key not in support_shards:
                raise FileNotFoundError(f"Missing normal support RGB shard: {key}")
            with np.load(support_shards[key], allow_pickle=False) as z:
                if "features" not in z.files or "mask" not in z.files:
                    raise ValueError(f"Support shard missing arrays: {key}")
                raw = np.asarray(z["features"], dtype=np.float32)
                raw_mask = np.asarray(z["mask"], dtype=bool)
            if raw.shape != (32, 32, 768) or raw_mask.shape != (32, 32) or not np.isfinite(raw).all():
                raise ValueError(f"Support RGB shard shape/finite mismatch: {key}")
            chosen = (ids == group) & (angles == angle)
            pids = patch[chosen]
            if not len(pids) or len(np.unique(pids)) != len(pids):
                raise ValueError(f"Missing/duplicated common patch IDs for {key}")
            common = np.zeros(1024, dtype=bool)
            common[pids] = True
            common = common.reshape(32, 32)
            if np.any(common & ~raw_mask):
                raise ValueError(f"Parent common patches exceed captured RGB mask: {key}")
            original = rgb[chosen]
            reproduced = raw.reshape(-1, 768)[pids]
            if len(original):
                max_support_abs_error = max(max_support_abs_error, float(np.max(np.abs(reproduced - original))))
            if max_support_abs_error > 0.01:
                raise ValueError(f"Support raw-vs-parent feature mismatch: {key}, {max_support_abs_error}")
            norm_valid = np.linalg.norm(raw, axis=2) > 1e-8
            expanded = dilate_one(common)
            expanded_rows += int(np.count_nonzero(expanded & norm_valid))
            ring = expanded & ~common & norm_valid
            if np.any(ring):
                border.append(raw[ring])
    if not border:
        raise ValueError("No valid normal support boundary features")
    border_mem = normalize(np.concatenate(border, axis=0))
    if expanded_rows != len(old_mem) + len(border_mem):
        raise ValueError("Expanded bank is not exactly old common + support boundary rows")
    return {
        "old_mem": old_mem,
        "border_mem": border_mem,
        "old_rows": int(len(old_mem)),
        "boundary_rows": int(len(border_mem)),
        "expanded_rows": int(expanded_rows),
        "selected_groups": selected_groups,
        "raw_parent_max_abs_error": float(max_support_abs_error),
    }


def fixed_budget_banks(
    old_mem: np.ndarray,
    border_mem: np.ndarray,
    *,
    category: str,
    shot: int,
    seed: int = 42,
    sample_seed: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Historical SHA256 seeding, nested prefixes and fixed row counts.

    Assume old_mem and border_mem are normalized as produced by
    support_banks_input(). Normalize the assembled bank once more as historically.
    """
    old = np.asarray(old_mem, dtype=np.float32)
    border = np.asarray(border_mem, dtype=np.float32)
    if shot not in (1, 2, 4) or not category or old.ndim != 2 or border.ndim != 2:
        raise ValueError("Invalid case or feature matrix")
    if not len(old) or not len(border) or old.shape[1] != border.shape[1]:
        raise ValueError("Empty/incompatible memory bank")
    if not np.isfinite(old).all() or not np.isfinite(border).all():
        raise ValueError("Non-finite memory bank")
    key = f"G521_M2F_V1|{category}|{shot}|{seed}|{sample_seed}"
    numeric_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    rng = np.random.default_rng(numeric_seed)
    old_order = rng.permutation(len(old))
    border_order = rng.permutation(len(border))
    out: dict[str, np.ndarray] = {}
    info: dict[str, dict] = {}
    for fraction, method in ((0.10, F10), (0.20, F20)):
        replace = int(round(len(old) * fraction))
        if replace < 1 or replace > len(border):
            raise ValueError(f"Insufficient boundary rows for {method}: {replace}>{len(border)}")
        common_idx = old_order[:len(old) - replace]
        border_idx = border_order[:replace]
        bank = normalize(np.concatenate([old[common_idx], border[border_idx]], axis=0))
        if bank.shape != old.shape:
            raise RuntimeError("Fixed-budget row count changed")
        out[method] = bank
        info[method] = {
            "total_rows": int(len(old)),
            "old_common_rows": int(len(common_idx)),
            "new_boundary_rows": int(replace),
            "fraction_boundary": float(replace / len(old)),
            "selection_seed": numeric_seed,
        }
    return out, info
