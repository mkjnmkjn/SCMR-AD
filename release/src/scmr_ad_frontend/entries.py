"""Independent feature-entry DTO and grid/mask conversion.

Numerical behavior is intentionally identical to v166g44front.entries.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class FeatureBundle:
    flat: object
    feature_map: object
    global_feature: object
    grid_hw: tuple[int, int]
    layer_flats: object = None


def _grid_mask(mask: np.ndarray, grid_hw: tuple[int, int]) -> np.ndarray:
    import cv2
    h, w = int(grid_hw[0]), int(grid_hw[1])
    return cv2.resize(
        np.asarray(mask, dtype=np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    ).astype(bool)


def scoring_mask_for_grid(original: dict, angle: int, grid_size: int) -> np.ndarray:
    if angle not in (0, 90, 180, 270):
        raise ValueError(angle)
    mask = _grid_mask(np.asarray(original["global_mask"], bool), (grid_size, grid_size))
    return np.ascontiguousarray(np.rot90(mask, angle // 90), dtype=bool)


def unit_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1.0e-12)


def combine_depth_normal_flats(depth: np.ndarray, normal: np.ndarray,
                               depth_weight: float = 0.5) -> np.ndarray:
    d = np.asarray(depth, np.float32)
    n = np.asarray(normal, np.float32)
    if d.shape != n.shape:
        raise ValueError(f"Depth/normal feature mismatch: {d.shape} vs {n.shape}")
    w = float(depth_weight)
    return np.concatenate([
        np.sqrt(max(w, 0.0)) * unit_rows(d),
        np.sqrt(max(1.0 - w, 0.0)) * unit_rows(n),
    ], axis=1).astype(np.float32, copy=False)


def make_entry(original: dict, flat: np.ndarray, *, grid_size: int,
               representation: str, angle: int = 0,
               source_id: str | None = None) -> dict:
    import torch
    flat = np.ascontiguousarray(flat, np.float32)
    if flat.ndim != 2 or flat.shape[0] != grid_size * grid_size:
        raise ValueError(f"Invalid flat shape {flat.shape} for grid={grid_size}")
    tensor = torch.from_numpy(flat).unsqueeze(0)
    mean = tensor.mean(1)[0]
    global_feature = torch.nn.functional.normalize(mean, dim=0) if float(mean.norm()) > 0 else mean
    fmap = tensor.transpose(1, 2).reshape(1, flat.shape[1], grid_size, grid_size)
    bundle = FeatureBundle(
        flat=tensor,
        feature_map=fmap,
        global_feature=global_feature,
        grid_hw=(grid_size, grid_size),
        layer_flats=None,
    )
    out = {
        "dino": bundle,
        "clip": None,
        "global_mask": scoring_mask_for_grid(original, angle, grid_size),
        "part_masks": [],
        "file_name": str(original.get("file_name", "")),
        "defect_type": str(original.get("defect_type", "good")),
        "label": int(original.get("label", 0)),
        "geometry_representation": str(representation),
    }
    if source_id is not None:
        out.update(rotation_source_id=source_id, rotation_angle=int(angle))
    return out


def entry_arrays(entry: dict):
    bundle = entry["dino"]
    flat = bundle.flat.detach().float().cpu().numpy()[0]
    mask = _grid_mask(entry["global_mask"], bundle.grid_hw)
    return flat, mask
