"""SCMR-AD-owned DINO-guided foreground-to-part decomposition."""
from __future__ import annotations
from typing import List, Mapping, Sequence, Tuple
import cv2
import numpy as np
import torch
from sklearn.cluster import KMeans

_STATS = {"build_calls": 0, "cluster_calls": 0, "spatial_grid_calls": 0, "schemes": {}}
def reset_runtime_stats():
    _STATS["build_calls"] = 0
    _STATS["cluster_calls"] = 0
    _STATS["spatial_grid_calls"] = 0
    _STATS["schemes"] = {}
def runtime_stats():
    return {**_STATS, "implementation": "scmr_ad_frontend.geometry.parts.DINOForegroundPartBuilder"}


"""Foreground-to-part decomposition, frozen numerical implementation.

The builder deliberately keeps the validated V16.5-R2.1 DINO-guided KMeans
logic, but accepts any foreground source.  This lets the same RGB feature grid
be partitioned by either the exact SAM foreground or the new point-cloud depth
foreground without changing the part algorithm itself.
"""

from typing import List, Mapping, Sequence, Tuple

import cv2
import numpy as np
import torch
from sklearn.cluster import KMeans


def _largest_component(mask: np.ndarray) -> np.ndarray:
    value = np.asarray(mask, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(value, connectivity=8)
    if count <= 1:
        return np.zeros_like(value, dtype=bool)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == best


def _centroid(mask: np.ndarray) -> Tuple[float, float]:
    ys, xs = np.where(np.asarray(mask, dtype=bool))
    if xs.size == 0:
        return 0.0, 0.0
    return float(ys.mean()), float(xs.mean())


def _assign_missing(parts: Sequence[np.ndarray], foreground: np.ndarray) -> List[np.ndarray]:
    output = [np.asarray(mask, dtype=bool).copy() for mask in parts if np.any(mask)]
    if not output:
        return [np.asarray(foreground, dtype=bool).copy()]
    union = np.logical_or.reduce(output)
    missing = np.asarray(foreground, dtype=bool) & ~union
    if missing.any():
        distances = []
        for part in output:
            distances.append(
                cv2.distanceTransform((~part).astype(np.uint8), cv2.DIST_L2, 3)
            )
        nearest = np.argmin(np.stack(distances, axis=0), axis=0)
        for index in range(len(output)):
            output[index] |= missing & (nearest == index)
    return [mask & np.asarray(foreground, dtype=bool) for mask in output]


class _FrozenDINOForegroundPartBuilder:
    def __init__(self, config: Mapping[str, object], seed: int = 42) -> None:
        self.config = dict(config)
        self.seed = int(seed)

    def cluster_parts(
        self,
        foreground_mask: np.ndarray,
        dino_feature_map: torch.Tensor,
    ) -> List[np.ndarray]:
        foreground = np.asarray(foreground_mask, dtype=bool)
        requested_parts = int(self.config.get("part_count", 4))
        if requested_parts <= 1:
            return [foreground.copy()]
        if dino_feature_map.ndim != 4 or dino_feature_map.shape[0] != 1:
            raise ValueError(
                f"dino_feature_map must be 1xCxHxW, got {tuple(dino_feature_map.shape)}"
            )
        _, _, h_f, w_f = dino_feature_map.shape
        foreground_small = cv2.resize(
            foreground.astype(np.uint8),
            (int(w_f), int(h_f)),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        ys, xs = np.where(foreground_small)
        if xs.size == 0:
            return [foreground.copy()]

        grid = (
            dino_feature_map[0]
            .permute(1, 2, 0)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        features = grid[foreground_small]
        features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1.0e-6)
        coordinates = np.stack(
            [
                xs.astype(np.float32) / max(float(w_f - 1), 1.0),
                ys.astype(np.float32) / max(float(h_f - 1), 1.0),
            ],
            axis=1,
        )
        spatial_weight = float(self.config.get("part_spatial_weight", 0.4))
        augmented = np.concatenate([features, spatial_weight * coordinates], axis=1)
        cluster_count = max(1, min(requested_parts, int(xs.size)))
        if cluster_count == 1:
            return [foreground.copy()]
        labels = KMeans(
            n_clusters=cluster_count,
            random_state=self.seed,
            n_init=10,
        ).fit_predict(augmented)
        label_grid = np.full((int(h_f), int(w_f)), -1, dtype=np.int32)
        label_grid[ys, xs] = labels.astype(np.int32)
        label_image = cv2.resize(
            label_grid,
            foreground.shape[::-1],
            interpolation=cv2.INTER_NEAREST,
        )

        height, width = foreground.shape
        min_part = max(
            24,
            int(height * width * float(self.config.get("min_part_area_ratio", 0.003))),
        )
        keep_largest = bool(self.config.get("part_keep_largest_component", False))
        parts: List[np.ndarray] = []
        for cluster_id in range(cluster_count):
            part = (label_image == cluster_id) & foreground
            if keep_largest:
                part = _largest_component(part)
            if int(part.sum()) >= min_part:
                parts.append(part.astype(bool))
        if not parts:
            return [foreground.copy()]
        parts = _assign_missing(parts, foreground)
        parts.sort(key=_centroid)
        max_parts = int(self.config.get("max_parts", requested_parts))
        return parts[:max_parts]

    @staticmethod
    def spatial_grid_parts(
        foreground_mask: np.ndarray,
        rows: int = 2,
        cols: int = 2,
        min_pixels: int = 24,
    ) -> List[np.ndarray]:
        foreground = np.asarray(foreground_mask, dtype=bool)
        ys, xs = np.where(foreground)
        if xs.size == 0:
            return [foreground.copy()]
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        parts: List[np.ndarray] = []
        for row in range(max(1, int(rows))):
            yy0 = int(round(y0 + row * (y1 - y0) / rows))
            yy1 = int(round(y0 + (row + 1) * (y1 - y0) / rows))
            for col in range(max(1, int(cols))):
                xx0 = int(round(x0 + col * (x1 - x0) / cols))
                xx1 = int(round(x0 + (col + 1) * (x1 - x0) / cols))
                mask = np.zeros_like(foreground)
                mask[yy0:yy1, xx0:xx1] = True
                mask &= foreground
                if int(mask.sum()) >= int(min_pixels):
                    parts.append(mask)
        if not parts:
            return [foreground.copy()]
        parts = _assign_missing(parts, foreground)
        parts.sort(key=_centroid)
        return parts

    def build(
        self,
        foreground_mask: np.ndarray,
        dino_feature_map: torch.Tensor,
        scheme: str = "cluster",
    ) -> List[np.ndarray]:
        if scheme == "global":
            return [np.asarray(foreground_mask, dtype=bool).copy()]
        if scheme == "cluster":
            return self.cluster_parts(foreground_mask, dino_feature_map)
        if scheme == "spatial_2x2":
            return self.spatial_grid_parts(foreground_mask, rows=2, cols=2)
        if scheme == "hybrid":
            cluster = self.cluster_parts(foreground_mask, dino_feature_map)
            spatial = self.spatial_grid_parts(foreground_mask, rows=2, cols=2)
            return cluster + spatial
        raise ValueError(f"Unsupported part scheme: {scheme}")


class DINOForegroundPartBuilder:
    """Audited local wrapper around the byte-preserved V166G1 part algorithm."""
    def __init__(self, config: Mapping[str, object], seed: int = 42) -> None:
        self._impl = _FrozenDINOForegroundPartBuilder(config, seed=seed)
        self.config = dict(config)
        self.seed = int(seed)
    def cluster_parts(self, foreground_mask, dino_feature_map):
        _STATS["cluster_calls"] += 1
        return self._impl.cluster_parts(foreground_mask, dino_feature_map)
    def spatial_grid_parts(self, foreground_mask, rows=2, cols=2, min_pixels=24):
        _STATS["spatial_grid_calls"] += 1
        return self._impl.spatial_grid_parts(foreground_mask, rows=rows, cols=cols, min_pixels=min_pixels)
    def build(self, foreground_mask, dino_feature_map, scheme="cluster"):
        _STATS["build_calls"] += 1
        _STATS["schemes"][str(scheme)] = _STATS["schemes"].get(str(scheme), 0) + 1
        if scheme == "cluster": _STATS["cluster_calls"] += 1
        elif scheme == "spatial_2x2": _STATS["spatial_grid_calls"] += 1
        elif scheme == "hybrid":
            _STATS["cluster_calls"] += 1
            _STATS["spatial_grid_calls"] += 1
        return self._impl.build(foreground_mask, dino_feature_map, scheme=scheme)
