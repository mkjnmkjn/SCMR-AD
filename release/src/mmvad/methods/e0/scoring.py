"""Extracted E0 independent RGB/Geometry KNN scoring kernel.

This module intentionally contains only the stateless retrieval/scoring kernel.
Few-shot spatial-block calibration, Readout fitting, dataset loading and the
end-to-end legacy run_case orchestration remain in legacy_source at Phase 7.2.
The numerical operations below mirror the frozen G521 evaluate.py helpers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class KNNBranchResult:
    """Outputs of one modality's independent cosine KNN retrieval."""
    normalized_memory: np.ndarray
    neighbor_indices: np.ndarray
    neighbor_weights: np.ndarray
    anomaly_scores: np.ndarray


@dataclass(frozen=True)
class E0PatchScores:
    """Independent RGB and Geometry patch anomaly scores."""
    rgb: np.ndarray
    geometry: np.ndarray
    rgb_neighbors: np.ndarray
    geometry_neighbors: np.ndarray
    rgb_weights: np.ndarray
    geometry_weights: np.ndarray


def normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def prepare_neighbors(
    query: np.ndarray,
    memory: np.ndarray,
    k: int = 5,
    temperature: float = 0.05,
    chunk: int = 64,
    memory_normalized: bool = False,
) -> KNNBranchResult:
    """Frozen chunked cosine top-k retrieval used by E0.

    Keep argpartition, descending argsort, float32 conversion, temperature
    handling and softmax clipping unchanged for historical numerical parity.
    """
    q = normalize(query)
    m = np.asarray(memory, dtype=np.float32) if memory_normalized else normalize(memory)
    if q.ndim != 2 or m.ndim != 2:
        raise ValueError("query and memory must be two-dimensional")
    if q.shape[1] != m.shape[1]:
        raise ValueError("query/memory feature dimensions differ")
    if len(m) == 0:
        raise ValueError("memory must contain at least one feature")
    if int(chunk) <= 0:
        raise ValueError("chunk must be positive")
    k_eff = max(1, min(int(k), int(m.shape[0])))
    idx_out = np.empty((len(q), k_eff), dtype=np.int32)
    weights_out = np.empty((len(q), k_eff), dtype=np.float32)
    independent = np.empty(len(q), dtype=np.float32)
    for start in range(0, len(q), int(chunk)):
        stop = min(len(q), start + int(chunk))
        sim = q[start:stop] @ m.T
        idx = np.argpartition(sim, kth=m.shape[0] - k_eff, axis=1)[:, -k_eff:]
        vals = np.take_along_axis(sim, idx, axis=1)
        order = np.argsort(-vals, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        vals = np.take_along_axis(vals, order, axis=1)
        logits = (vals - vals.max(axis=1, keepdims=True)) / max(float(temperature), 1e-6)
        weights = np.exp(np.clip(logits, -80.0, 0.0))
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        idx_out[start:stop] = idx.astype(np.int32)
        weights_out[start:stop] = weights.astype(np.float32)
        independent[start:stop] = 1.0 - vals[:, 0]
    return KNNBranchResult(m, idx_out, weights_out, independent)


def score_independent_pair(
    query_rgb: np.ndarray,
    query_geometry: np.ndarray,
    memory_rgb: np.ndarray,
    memory_geometry: np.ndarray,
    *,
    k: int = 5,
    temperature: float = 0.05,
    chunk: int = 64,
    memory_normalized: bool = False,
) -> E0PatchScores:
    """Compute E0's independent RGB and Geometry nearest-neighbor scores."""
    rgb = prepare_neighbors(query_rgb, memory_rgb, k, temperature, chunk, memory_normalized)
    geometry = prepare_neighbors(query_geometry, memory_geometry, k, temperature, chunk, memory_normalized)
    return E0PatchScores(
        rgb=rgb.anomaly_scores,
        geometry=geometry.anomaly_scores,
        rgb_neighbors=rgb.neighbor_indices,
        geometry_neighbors=geometry.neighbor_indices,
        rgb_weights=rgb.neighbor_weights,
        geometry_weights=geometry.neighbor_weights,
    )


def top_mean(values: np.ndarray, ratio: float = 0.02) -> float:
    x = np.asarray(values, dtype=np.float32).reshape(-1)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("empty/non-finite patch scores")
    k = max(1, int(np.ceil(len(x) * float(ratio))))
    return float(np.mean(np.partition(x, len(x) - k)[-k:]))


def make_map(scores: np.ndarray, patch_ids: np.ndarray, grid_hw: Tuple[int, int] = (32, 32)):
    out = np.zeros(int(grid_hw[0]) * int(grid_hw[1]), dtype=np.float32)
    mask = np.zeros_like(out, dtype=bool)
    ids = np.asarray(patch_ids, dtype=np.int64)
    if np.any(ids < 0) or np.any(ids >= len(out)) or len(np.unique(ids)) != len(ids):
        raise ValueError("invalid or duplicate patch ids")
    out[ids] = np.asarray(scores, dtype=np.float32)
    mask[ids] = True
    return out.reshape(grid_hw), mask.reshape(grid_hw)
