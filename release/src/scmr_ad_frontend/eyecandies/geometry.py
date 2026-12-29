from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tifffile
import yaml

from .geometry_projection import (
    FOCAL_LENGTH_PX,
    depth_to_organized_xyz,
    load_pose,
    official_projection_max_error,
)


def load_metric_depth(depth_path, info_path):
    """Restore Eyecandies uint16 depth using its original YAML contract."""

    depth_path = Path(depth_path)
    info_path = Path(info_path)

    raw = cv2.imread(
        str(depth_path),
        cv2.IMREAD_UNCHANGED,
    )

    if raw is None:
        raise FileNotFoundError(depth_path)

    if raw.ndim != 2 or raw.dtype != np.uint16:
        raise TypeError(
            f"Expected uint16 single-channel depth, "
            f"got shape={raw.shape}, dtype={raw.dtype}"
        )

    with info_path.open("r", encoding="utf-8") as f:
        info = yaml.safe_load(f)

    normalization = info["normalization"]
    dmin = float(normalization["min"])
    dmax = float(normalization["max"])

    if not np.isfinite([dmin, dmax]).all() or dmax <= dmin:
        raise ValueError(f"Invalid depth normalization: {info_path}")

    depth = (
        raw.astype(np.float32) / 65535.0
        * (dmax - dmin)
        + dmin
    )

    if not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError(f"Invalid metric depth: {depth_path}")

    if depth.shape != (512, 512):
        raise ValueError(
            f"Unexpected depth resolution: {depth.shape}"
        )

    return np.ascontiguousarray(depth, dtype=np.float32)


def load_sample_xyz(depth_path, info_path, frame="camera", pose_path=None):
    depth = load_metric_depth(depth_path, info_path)

    pose = None
    if frame == "world":
        if pose_path is None:
            raise ValueError("World frame requires pose_path")
        pose = load_pose(pose_path)

    xyz = depth_to_organized_xyz(
        depth,
        frame=frame,
        pose=pose,
    )

    validate_xyz(xyz)
    return xyz


def validate_xyz(xyz):
    xyz = np.asarray(xyz)

    if xyz.shape != (512, 512, 3):
        raise ValueError(f"Invalid XYZ shape: {xyz.shape}")

    if xyz.dtype != np.float32:
        raise TypeError(f"Expected float32 XYZ, got {xyz.dtype}")

    if not np.isfinite(xyz).all():
        raise ValueError("XYZ contains non-finite values")

    if np.any(xyz[..., 2] <= 0):
        raise ValueError("XYZ contains non-positive camera depth")

    return {
        "shape": list(xyz.shape),
        "dtype": str(xyz.dtype),
        "z_min": float(xyz[..., 2].min()),
        "z_max": float(xyz[..., 2].max()),
        "valid_ratio": 1.0,
    }


def save_xyz_tiff(xyz, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    validate_xyz(xyz)

    tifffile.imwrite(
        str(output),
        np.ascontiguousarray(xyz, dtype=np.float32),
        photometric="minisblack",
        metadata=None,
    )

    reread = tifffile.imread(str(output))

    if reread.shape != xyz.shape:
        raise RuntimeError("XYZ TIFF shape roundtrip failed")

    if not np.array_equal(reread, xyz):
        raise RuntimeError("XYZ TIFF value roundtrip failed")

    return output


__all__ = [
    "FOCAL_LENGTH_PX",
    "depth_to_organized_xyz",
    "official_projection_max_error",
    "load_metric_depth",
    "load_sample_xyz",
    "validate_xyz",
    "save_xyz_tiff",
]
