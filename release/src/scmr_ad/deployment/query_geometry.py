"""Query-only Geometry extraction for SCMR-AD deployment.

Preserves frozen plane fitting, residual, foreground and image generation.
Skips only surface descriptors and descriptor-grid aggregation.
Does not modify the official frontend implementation.
"""

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from scmr_ad_frontend.geometry.plane import (
    _finite_xyz,
    _largest_component,
)


@dataclass
class QueryGeometryBundle:
    residual_image: np.ndarray
    valid_image: np.ndarray
    foreground_image: np.ndarray
    foreground_native: np.ndarray
    quality: dict


def extract_query_geometry(extractor, raw_pc):
    xyz = _finite_xyz(raw_pc)

    height, width = xyz.shape[:2]

    valid = (
        np.isfinite(xyz).all(axis=-1)
        & (np.abs(xyz[..., 2]) > 1.0e-12)
    )

    # Keep the original frozen plane fitting implementation.
    fit = extractor.fit_plane(xyz)

    a, b, c = fit.coefficients

    predicted = (
        a * xyz[..., 0]
        + b * xyz[..., 1]
        + c
    )

    denom = float(np.sqrt(a*a + b*b + 1.0))

    residual = (
        xyz[..., 2] - predicted
    ) / max(denom, 1.0e-8)

    residual[~valid] = 0.0

    foreground_raw = (
        valid
        & (np.abs(residual) > float(fit.distance_threshold))
    )

    # Preserve the original morphology operations.
    kernel_size = max(
        1, int(extractor.config.morphology_kernel)
    )

    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = np.ones(
        (kernel_size, kernel_size),
        dtype=np.uint8
    )

    clean = cv2.morphologyEx(
        foreground_raw.astype(np.uint8),
        cv2.MORPH_CLOSE,
        kernel,
        iterations=max(
            0, int(extractor.config.close_iterations)
        ),
    )

    clean = cv2.morphologyEx(
        clean,
        cv2.MORPH_OPEN,
        kernel,
        iterations=max(
            0, int(extractor.config.open_iterations)
        ),
    )

    min_area = max(
        16,
        int(
            height * width
            * float(extractor.config.min_component_ratio)
        )
    )

    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            clean, connectivity=8
        )
    )

    kept = np.zeros_like(clean, dtype=np.uint8)

    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) >= min_area:
            kept[labels == index] = 1

    foreground, largest_fraction = _largest_component(kept)

    foreground_ratio = float(foreground.mean())

    # Preserve the exact original quality conditions.
    quality_pass = bool(
        fit.valid_ratio
        >= float(extractor.config.min_valid_ratio)

        and fit.plane_inlier_ratio
        >= float(extractor.config.min_plane_inlier_ratio)

        and float(extractor.config.min_foreground_ratio)
        <= foreground_ratio
        <= float(extractor.config.max_foreground_ratio)

        and largest_fraction
        >= float(extractor.config.min_largest_component_fraction)
    )

    # Preserve original image generation and interpolation.
    residual_image = cv2.resize(
        residual.astype(np.float32),
        (extractor.image_size, extractor.image_size),
        interpolation=cv2.INTER_LINEAR,
    )

    valid_image = cv2.resize(
        valid.astype(np.uint8),
        (extractor.image_size, extractor.image_size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)

    foreground_image = cv2.resize(
        foreground.astype(np.uint8),
        (extractor.image_size, extractor.image_size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)

    quality = {
        **asdict(fit),
        "plane_normal": fit.plane_normal.tolist(),
        "foreground_ratio": foreground_ratio,
        "largest_component_fraction": float(largest_fraction),
        "quality_pass": quality_pass,
    }

    return QueryGeometryBundle(
        residual_image=residual_image,
        valid_image=valid_image,
        foreground_image=foreground_image,
        foreground_native=foreground,
        quality=quality,
    )
