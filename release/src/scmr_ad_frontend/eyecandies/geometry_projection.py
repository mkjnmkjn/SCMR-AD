"""Eyecandies metric depth -> organized XYZ for the *frozen* G52.1 geometry code.

The source files under v166g52, v166g1 and v166g44front are not altered.
Official Eyecandies intrinsics (512x512 images): f=711.11, cx=W/2, cy=H/2.
The frozen MVTec XYZ validity/normal convention is camera-space positive Z,
so `frame='camera'` is the default. `world` matches the Eyecandies official
pose-aware point-cloud example and is provided only as an explicit alternative.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal
import numpy as np

FOCAL_LENGTH_PX = 711.11


def load_pose(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    pose = np.loadtxt(path, dtype=np.float64)
    if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
        raise ValueError(f"Invalid Eyecandies 4x4 pose: {path}")
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError(f"Pose last row is not homogeneous: {path}")
    if not np.isclose(np.linalg.det(pose[:3, :3]), 1.0, atol=1e-3):
        raise ValueError(f"Unexpected pose rotation determinant: {path}")
    return pose


def depth_to_organized_xyz(
    depth_m: np.ndarray,
    *,
    focal_length: float = FOCAL_LENGTH_PX,
    frame: Literal["camera", "world"] = "camera",
    pose: np.ndarray | None = None,
) -> np.ndarray:
    """Return HxWx3 float32 metric XYZ, matching G52's TIFF reader contract.

    `frame='world'`: Xworld = inverse(pose) @ Xcamera, using the same
    K @ pose inverse projection as the official Eyecandies documentation.
    For reproducibility, use camera coordinates for the first G52.1 adapter;
    do not mix frames across support and test cases.
    """
    d = np.asarray(depth_m, dtype=np.float32)
    if d.ndim != 2 or min(d.shape) < 3:
        raise ValueError(f"Expected HxW metric depth, got {d.shape}")
    if not np.isfinite(d).all() or np.any(d <= 0):
        raise ValueError("Depth contains invalid/non-positive meters; inspect original depth encoding")
    if not np.isfinite(focal_length) or focal_length <= 0:
        raise ValueError("focal_length must be positive and finite")
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x = ((u - np.float32(w / 2.0)) / np.float32(focal_length)) * d
    y = ((v - np.float32(h / 2.0)) / np.float32(focal_length)) * d
    xyz = np.stack([x, y, d], axis=-1)
    if frame == "camera":
        return np.ascontiguousarray(xyz, dtype=np.float32)
    if frame != "world":
        raise ValueError(f"Unknown frame: {frame!r}")
    if pose is None:
        raise ValueError("World coordinates require a camera 4x4 pose")
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Pose must be a finite 4x4 matrix")
    transform = np.linalg.inv(pose)
    xyz_world = xyz.astype(np.float64) @ transform[:3, :3].T + transform[:3, 3]
    return np.ascontiguousarray(xyz_world, dtype=np.float32)


def official_projection_max_error(depth_m: np.ndarray, pose: np.ndarray, *, n_points: int = 25) -> float:
    """Numerically compare world XYZ with the official K @ pose inverse formula.

    Only samples a few pixels to avoid allocating huge homogeneous matrices.
    """
    d = np.asarray(depth_m, dtype=np.float32)
    h, w = d.shape
    if min(h, w) < 3:
        raise ValueError("Depth too small")
    k = np.array([[FOCAL_LENGTH_PX, 0, w / 2, 0],
                  [0, FOCAL_LENGTH_PX, h / 2, 0],
                  [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    inv_projection = np.linalg.inv(k @ pose)
    xyz_world = depth_to_organized_xyz(d, frame="world", pose=pose)
    ys = np.linspace(0, h - 1, min(n_points, h), dtype=np.int64)
    xs = np.linspace(0, w - 1, min(n_points, w), dtype=np.int64)
    max_error = 0.0
    for y, x in zip(ys, xs):
        z = float(d[y, x])
        vector = np.array([float(x), float(y), 1.0, 1.0 / z], dtype=np.float64)
        point = z * (inv_projection @ vector)[:3]
        max_error = max(max_error, float(np.max(np.abs(xyz_world[y, x].astype(np.float64) - point))))
    return max_error


def read_sample_xyz(sample, data_dir: str | Path, *, frame: str = "camera") -> np.ndarray:
    """Convert a previously loaded Eyecandies UnifiedSample without GT leakage."""
    path = Path(data_dir) / f"{sample.sample_id}_pose.txt"
    pose = load_pose(path) if frame == "world" else None
    return depth_to_organized_xyz(sample.depth, frame=frame, pose=pose)


def provided_normals_camera(sample) -> np.ndarray:
    """Official Eyecandies RGB normal encoding -> camera-space unit normals.

    Camera Y and Z are flipped as documented by the dataset provider. These
    normals are for DIAGNOSTICS, not injected into frozen G52.1; G52 recomputes
    normal features from organized XYZ with radius=2.
    """
    arr = np.asarray(sample.normal, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Invalid normal shape: {arr.shape}")
    denom = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
    unit = arr / denom
    unit = unit * np.array([1.0, -1.0, -1.0], dtype=np.float32)
    return np.ascontiguousarray(unit, dtype=np.float32)
