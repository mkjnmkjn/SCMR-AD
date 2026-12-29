from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import tifffile


def load_xyz(path) -> np.ndarray:
    raw = np.asarray(tifffile.imread(path), dtype=np.float32)
    if raw.ndim == 4 and raw.shape[0] == 1:
        raw = raw[0]
    if raw.ndim != 3 or raw.shape[-1] < 3:
        raise ValueError(f"Expected organized HxWx3 XYZ, got {raw.shape}: {path}")
    return raw[..., :3]


def valid_xyz(xyz: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz)
    return np.isfinite(xyz).all(axis=-1) & (np.abs(xyz[..., 2]) > 1.0e-12)


def _masked_resize(values: np.ndarray, valid: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, np.float32)
    valid = np.asarray(valid, bool)
    weighted = np.where(valid, values, 0.0).astype(np.float32)
    numerator = cv2.resize(weighted, (size, size), interpolation=cv2.INTER_LINEAR)
    denominator = cv2.resize(valid.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    out = numerator / np.maximum(denominator, 1.0e-8)
    good = denominator >= 0.50
    out[~good] = 0.0
    return out.astype(np.float32), good


def _sample(values: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    values = np.asarray(values, np.float32)
    values = values[np.isfinite(values)]
    if values.size > int(limit):
        idx = rng.choice(values.size, int(limit), replace=False)
        values = values[idx]
    return values


@dataclass(frozen=True)
class ScalarDepthState:
    variant: str
    value_low: float
    value_high: float
    q_low: float = 2.0
    q_high: float = 98.0
    background_fill: float = 0.0
    orientation_sign: float = 1.0
    per_query_centering: bool = False
    support_only_fit: bool = True

    def signature(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def normalize(self, values: np.ndarray) -> np.ndarray:
        scale = max(float(self.value_high - self.value_low), 1.0e-8)
        out = (float(self.orientation_sign) * values - float(self.value_low)) / scale
        return np.clip(out, 0.0, 1.0).astype(np.float32)


def fit_scalar_state(
    variant: str,
    train_base: Sequence[dict],
    legacy_depth_state,
    *,
    q_low: float = 2.0,
    q_high: float = 98.0,
    max_values_per_image: int = 50000,
    seed: int = 42,
) -> ScalarDepthState:
    """Fit only scalar encoding statistics from NORMAL support images.

    Foreground extraction itself is frozen to the inherited plane-geometry mask.
    This is intentional: the audit isolates scalar depth encoding/background
    handling rather than mixing in a new foreground segmentation algorithm.
    """
    variant = str(variant)
    if variant in ("plane_black", "plane_midfill"):
        return ScalarDepthState(
            variant=variant,
            value_low=float(legacy_depth_state.value_low),
            value_high=float(legacy_depth_state.value_high),
            q_low=float(getattr(legacy_depth_state, "q_low", q_low)),
            q_high=float(getattr(legacy_depth_state, "q_high", q_high)),
            background_fill=0.5 if variant == "plane_midfill" else 0.0,
            orientation_sign=float(legacy_depth_state.orientation_sign),
            per_query_centering=False,
        )

    if variant not in ("rawz_black", "centeredz_black"):
        raise ValueError(f"Unsupported scalar depth variant: {variant}")

    rng = np.random.default_rng(int(seed))
    pools = []
    for base in train_base:
        xyz = load_xyz(base["xyz_path"])
        valid = valid_xyz(xyz)
        fg = np.asarray(base["geometry"].foreground_native, bool)
        use = valid & fg
        if not np.any(use):
            continue
        z = xyz[..., 2].astype(np.float32)
        if variant == "centeredz_black":
            center = float(np.median(z[use]))
            z = z - center
        vals = _sample(z[use], max_values_per_image, rng)
        if vals.size:
            pools.append(vals)
    if not pools:
        raise RuntimeError(f"No normal-support foreground values for {variant}")
    values = np.concatenate(pools, axis=0)
    low = float(np.percentile(values, float(q_low)))
    high = float(np.percentile(values, float(q_high)))
    if not np.isfinite([low, high]).all() or high <= low + 1e-8:
        center = float(np.median(values))
        mad = float(np.median(np.abs(values - center)))
        scale = max(1.4826 * mad, 0.25 * float(np.std(values)), 1.0e-6)
        low, high = center - 3.0 * scale, center + 3.0 * scale
    return ScalarDepthState(
        variant=variant,
        value_low=low,
        value_high=high,
        q_low=float(q_low),
        q_high=float(q_high),
        background_fill=0.0,
        orientation_sign=1.0,
        per_query_centering=(variant == "centeredz_black"),
    )


def scalar_depth_image(base: dict, state: ScalarDepthState, *, image_size: int = 448) -> tuple[np.ndarray, dict]:
    """Return float32 HxWx3 in [0,1] plus diagnostics."""
    variant = state.variant
    geom = base["geometry"]

    if variant in ("plane_black", "plane_midfill"):
        values = np.asarray(geom.residual_image, np.float32)
        fg = np.asarray(geom.foreground_image, bool)
        valid = np.asarray(geom.valid_image, bool)
        if values.shape != (image_size, image_size):
            values, valid_r = _masked_resize(values, valid, image_size)
            fg = cv2.resize(fg.astype(np.uint8), (image_size, image_size), interpolation=cv2.INTER_NEAREST).astype(bool)
            valid = valid_r
        norm = state.normalize(values)
        # Preserve the legacy Depth-DINO scalar image quantization contract:
        # normalized depth is first quantized to uint8-equivalent levels.
        norm = (np.round(norm * 255.0) / 255.0).astype(np.float32)
        use = fg & valid
        norm[~use] = float(state.background_fill)
        center = None

    elif variant in ("rawz_black", "centeredz_black"):
        xyz = load_xyz(base["xyz_path"])
        valid_native = valid_xyz(xyz)
        fg_native = np.asarray(geom.foreground_native, bool)
        use_native = valid_native & fg_native
        z = xyz[..., 2].astype(np.float32)
        center = None
        if variant == "centeredz_black":
            if not np.any(use_native):
                raise ValueError(f"No valid foreground for centered-z: {base['xyz_path']}")
            center = float(np.median(z[use_native]))
            z = z - center
        values, valid = _masked_resize(z, valid_native, image_size)
        fg = cv2.resize(
            fg_native.astype(np.uint8), (image_size, image_size), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        norm = state.normalize(values)
        # Preserve the legacy Depth-DINO scalar image quantization contract:
        # normalized depth is first quantized to uint8-equivalent levels.
        norm = (np.round(norm * 255.0) / 255.0).astype(np.float32)
        use = fg & valid
        norm[~use] = float(state.background_fill)

    else:
        raise ValueError(variant)

    image = np.repeat(norm[..., None], 3, axis=-1).astype(np.float32)
    diagnostics = {
        "variant": variant,
        "state_signature": state.signature(),
        "value_low": float(state.value_low),
        "value_high": float(state.value_high),
        "background_fill": float(state.background_fill),
        "orientation_sign": float(state.orientation_sign),
        "per_query_centering": bool(state.per_query_centering),
        "sample_center": center,
        "foreground_fraction": float(np.mean(fg)),
        "valid_fraction": float(np.mean(valid)),
        "encoded_min": float(np.min(norm)),
        "encoded_max": float(np.max(norm)),
        "encoded_fg_mean": float(np.mean(norm[use])) if np.any(use) else 0.0,
    }
    return image, diagnostics


def rotate_scalar_image(image: np.ndarray, angle: int) -> np.ndarray:
    if angle not in (0, 90, 180, 270):
        raise ValueError(angle)
    return np.ascontiguousarray(np.rot90(np.asarray(image, np.float32), angle // 90), dtype=np.float32)
