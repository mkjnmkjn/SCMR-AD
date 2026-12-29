from __future__ import annotations

"""Plane-relative foreground and native organized-XYZ descriptors.

The module is fully training-free.  A robust plane is fitted independently for
each organized point cloud from border points.  The resulting signed distance,
local surface normal, curvature proxy, roughness, gradient and valid-density
statistics are aggregated on the 32x32 DINO grid.  A support-only depth encoding
state is fitted separately when the optional Depth-DINO branch is requested.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def _finite_xyz(raw_pc: np.ndarray) -> np.ndarray:
    value = np.asarray(raw_pc, dtype=np.float32)
    if value.ndim == 4 and value.shape[0] == 1:
        value = value[0]
    if value.ndim != 3 or value.shape[-1] < 3:
        raise ValueError(f"raw_pc must be HxWx3, got {value.shape}")
    return value[..., :3]


def _largest_component(mask: np.ndarray) -> Tuple[np.ndarray, float]:
    value = np.asarray(mask, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(value, connectivity=8)
    if count <= 1:
        return np.zeros_like(value, dtype=bool), 0.0
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    best = 1 + int(np.argmax(areas))
    total = float(np.sum(areas))
    return labels == best, float(areas[best - 1] / max(total, 1.0))


def _safe_median(values: np.ndarray, default: float = 0.0) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else float(default)


def _robust_scale(values: np.ndarray, floor: float = 1.0e-6) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float(floor)
    center = np.median(values)
    mad = np.median(np.abs(values - center))
    std = np.std(values)
    return float(max(1.4826 * mad, 0.25 * std, floor))


@dataclass(frozen=True)
class PlaneGeometryConfig:
    plane_distance_threshold: float = 0.005
    border_ratio: float = 0.06
    trim_sigma: float = 3.5
    fit_iterations: int = 3
    max_plane_points: int = 40000
    morphology_kernel: int = 3
    close_iterations: int = 2
    open_iterations: int = 1
    min_component_ratio: float = 0.002
    min_valid_ratio: float = 0.25
    min_plane_inlier_ratio: float = 0.50
    min_foreground_ratio: float = 0.005
    max_foreground_ratio: float = 0.85
    min_largest_component_fraction: float = 0.70
    patch_min_valid_ratio: float = 0.20
    patch_min_foreground_ratio: float = 0.05
    representation_seed: int = 42

    @classmethod
    def from_mapping(cls, value: Optional[Mapping[str, object]]) -> "PlaneGeometryConfig":
        if not value:
            return cls()
        allowed = {field.name for field in cls.__dataclass_fields__.values()}
        kwargs = {key: value[key] for key in allowed if key in value}
        return cls(**kwargs)


@dataclass
class PlaneFitResult:
    coefficients: Tuple[float, float, float]
    plane_normal: np.ndarray
    valid_ratio: float
    border_valid_count: int
    plane_inlier_ratio: float
    plane_rmse: float
    noise_scale: float
    distance_threshold: float


@dataclass
class NativeGeometryBundle:
    descriptors: np.ndarray  # [Hf*Wf, D]
    valid_grid: np.ndarray  # [Hf*Wf]
    foreground_grid: np.ndarray  # [Hf*Wf]
    residual_grid: np.ndarray  # [Hf,Wf]
    residual_image: np.ndarray  # [image_size,image_size]
    valid_image: np.ndarray  # [image_size,image_size]
    foreground_image: np.ndarray  # [image_size,image_size]
    foreground_native: np.ndarray
    quality: Dict[str, object]
    grid_hw: Tuple[int, int]
    descriptor_names: Tuple[str, ...]


DESCRIPTOR_NAMES = (
    "valid_ratio",
    "foreground_ratio",
    "height_median",
    "height_iqr",
    "height_range",
    "abs_height_p90",
    "gradient_mean",
    "gradient_p90",
    "laplacian_abs_mean",
    "normal_x",
    "normal_y",
    "normal_z",
    "normal_variation",
    "curvature_mean",
    "roughness_mean",
    "missingness",
)


class PlaneRelativeGeometryExtractor:
    def __init__(
        self,
        config: Optional[PlaneGeometryConfig] = None,
        *,
        image_size: int = 448,
        grid_hw: Tuple[int, int] = (32, 32),
    ) -> None:
        self.config = config or PlaneGeometryConfig()
        self.image_size = int(image_size)
        self.grid_hw = (int(grid_hw[0]), int(grid_hw[1]))

    def _border_mask(self, height: int, width: int) -> np.ndarray:
        bh = max(2, int(round(height * float(self.config.border_ratio))))
        bw = max(2, int(round(width * float(self.config.border_ratio))))
        border = np.zeros((height, width), dtype=bool)
        border[:bh, :] = True
        border[-bh:, :] = True
        border[:, :bw] = True
        border[:, -bw:] = True
        return border

    def fit_plane(self, xyz: np.ndarray) -> PlaneFitResult:
        xyz = _finite_xyz(xyz)
        height, width = xyz.shape[:2]
        valid = np.isfinite(xyz).all(axis=-1) & (np.abs(xyz[..., 2]) > 1.0e-12)
        border = self._border_mask(height, width)
        use = valid & border
        if int(use.sum()) < 30:
            use = valid.copy()
        if int(use.sum()) < 3:
            raise ValueError("Not enough valid XYZ points to fit a plane")
        points = xyz[use]
        if points.shape[0] > int(self.config.max_plane_points):
            rng = np.random.default_rng(
                int(self.config.representation_seed) + int(points.shape[0])
            )
            indices = rng.choice(
                points.shape[0], size=int(self.config.max_plane_points), replace=False
            )
            points = points[indices]

        keep = np.ones(points.shape[0], dtype=bool)
        coeff = np.asarray([0.0, 0.0, _safe_median(points[:, 2])], dtype=np.float64)
        residual = np.zeros(points.shape[0], dtype=np.float64)
        for _ in range(max(1, int(self.config.fit_iterations))):
            selected = points[keep]
            if selected.shape[0] < 3:
                break
            matrix = np.stack(
                [
                    selected[:, 0],
                    selected[:, 1],
                    np.ones(selected.shape[0], dtype=np.float32),
                ],
                axis=1,
            )
            try:
                coeff, *_ = np.linalg.lstsq(matrix, selected[:, 2], rcond=None)
            except np.linalg.LinAlgError:
                coeff = np.asarray([0.0, 0.0, _safe_median(selected[:, 2])])
            predicted = coeff[0] * points[:, 0] + coeff[1] * points[:, 1] + coeff[2]
            denom = float(np.sqrt(coeff[0] ** 2 + coeff[1] ** 2 + 1.0))
            residual = (points[:, 2] - predicted) / max(denom, 1.0e-8)
            center = np.median(residual[keep]) if np.any(keep) else 0.0
            scale = _robust_scale(residual[keep], floor=1.0e-8)
            threshold = max(
                float(self.config.plane_distance_threshold),
                float(self.config.trim_sigma) * scale,
            )
            new_keep = np.abs(residual - center) <= threshold
            if np.array_equal(new_keep, keep):
                keep = new_keep
                break
            if int(new_keep.sum()) < 3:
                break
            keep = new_keep

        a, b, c = [float(value) for value in coeff]
        normal = np.asarray([-a, -b, 1.0], dtype=np.float32)
        normal /= max(float(np.linalg.norm(normal)), 1.0e-8)
        inlier_residual = residual[keep] if np.any(keep) else residual
        noise_scale = _robust_scale(inlier_residual, floor=1.0e-8)
        distance_threshold = max(
            float(self.config.plane_distance_threshold),
            float(self.config.trim_sigma) * noise_scale,
        )
        return PlaneFitResult(
            coefficients=(a, b, c),
            plane_normal=normal,
            valid_ratio=float(valid.mean()),
            border_valid_count=int(points.shape[0]),
            plane_inlier_ratio=float(np.mean(keep)) if keep.size else 0.0,
            plane_rmse=float(np.sqrt(np.mean(inlier_residual ** 2)))
            if inlier_residual.size
            else float("inf"),
            noise_scale=float(noise_scale),
            distance_threshold=float(distance_threshold),
        )

    @staticmethod
    def _surface_maps(
        xyz: np.ndarray,
        residual: np.ndarray,
        valid: np.ndarray,
        plane_normal: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        fill_xyz = xyz.copy()
        for channel in range(3):
            values = fill_xyz[..., channel]
            median = _safe_median(values[valid])
            values[~valid] = median
            fill_xyz[..., channel] = values
        fill_residual = residual.copy()
        fill_residual[~valid] = _safe_median(residual[valid])

        derivatives_x = []
        derivatives_y = []
        for channel in range(3):
            derivatives_x.append(
                cv2.Sobel(fill_xyz[..., channel], cv2.CV_32F, 1, 0, ksize=3) / 8.0
            )
            derivatives_y.append(
                cv2.Sobel(fill_xyz[..., channel], cv2.CV_32F, 0, 1, ksize=3) / 8.0
            )
        tangent_x = np.stack(derivatives_x, axis=-1)
        tangent_y = np.stack(derivatives_y, axis=-1)
        normal = np.cross(tangent_x, tangent_y)
        normal_norm = np.linalg.norm(normal, axis=-1, keepdims=True)
        normal = normal / np.maximum(normal_norm, 1.0e-8)
        orientation = np.sum(normal * plane_normal[None, None, :], axis=-1) < 0.0
        normal[orientation] *= -1.0
        normal[~np.isfinite(normal)] = 0.0

        gx = cv2.Sobel(fill_residual, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(fill_residual, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        gradient = np.sqrt(np.maximum(gx * gx + gy * gy, 0.0))
        laplacian = cv2.Laplacian(fill_residual, cv2.CV_32F, ksize=3) / 8.0
        smooth = cv2.GaussianBlur(fill_residual, (5, 5), sigmaX=1.0)
        local_error = fill_residual - smooth
        roughness = np.sqrt(
            np.maximum(cv2.blur(local_error * local_error, (5, 5)), 0.0)
        )
        mean_normal = np.stack(
            [cv2.blur(normal[..., channel], (5, 5)) for channel in range(3)], axis=-1
        )
        normal_variation = 1.0 - np.clip(
            np.linalg.norm(mean_normal, axis=-1), 0.0, 1.0
        )
        curvature = np.zeros_like(fill_residual, dtype=np.float32)
        for channel in range(3):
            nx = cv2.Sobel(normal[..., channel], cv2.CV_32F, 1, 0, ksize=3)
            ny = cv2.Sobel(normal[..., channel], cv2.CV_32F, 0, 1, ksize=3)
            curvature += nx * nx + ny * ny
        curvature = np.sqrt(np.maximum(curvature, 0.0)) / 8.0
        density = cv2.blur(valid.astype(np.float32), (5, 5))
        return {
            "normal": normal.astype(np.float32),
            "gradient": gradient.astype(np.float32),
            "laplacian": laplacian.astype(np.float32),
            "normal_variation": normal_variation.astype(np.float32),
            "curvature": curvature.astype(np.float32),
            "roughness": roughness.astype(np.float32),
            "density": density.astype(np.float32),
        }

    def _aggregate_descriptors(
        self,
        residual: np.ndarray,
        valid: np.ndarray,
        foreground: np.ndarray,
        surface: Mapping[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        height, width = residual.shape
        h_f, w_f = self.grid_hw
        descriptors = []
        valid_flags = []
        foreground_flags = []
        residual_grid = np.zeros((h_f, w_f), dtype=np.float32)
        normal = np.asarray(surface["normal"], dtype=np.float32)
        gradient = np.asarray(surface["gradient"], dtype=np.float32)
        laplacian = np.asarray(surface["laplacian"], dtype=np.float32)
        normal_variation = np.asarray(surface["normal_variation"], dtype=np.float32)
        curvature = np.asarray(surface["curvature"], dtype=np.float32)
        roughness = np.asarray(surface["roughness"], dtype=np.float32)
        density = np.asarray(surface["density"], dtype=np.float32)

        for iy in range(h_f):
            y0 = int(round(iy * height / h_f))
            y1 = max(y0 + 1, int(round((iy + 1) * height / h_f)))
            for ix in range(w_f):
                x0 = int(round(ix * width / w_f))
                x1 = max(x0 + 1, int(round((ix + 1) * width / w_f)))
                sl = np.s_[y0:y1, x0:x1]
                patch_valid = valid[sl]
                patch_foreground = foreground[sl]
                valid_ratio = float(np.mean(patch_valid)) if patch_valid.size else 0.0
                foreground_ratio = (
                    float(np.mean(patch_foreground)) if patch_foreground.size else 0.0
                )
                use = patch_valid & patch_foreground
                values = residual[sl][use]
                if values.size:
                    q25, q75 = np.percentile(values, [25.0, 75.0])
                    height_median = float(np.median(values))
                    height_iqr = float(q75 - q25)
                    height_range = float(np.percentile(values, 95.0) - np.percentile(values, 5.0))
                    abs_height_p90 = float(np.percentile(np.abs(values), 90.0))
                    residual_grid[iy, ix] = height_median
                    grad_values = gradient[sl][use]
                    lap_values = np.abs(laplacian[sl][use])
                    normal_values = normal[sl][use]
                    variation_values = normal_variation[sl][use]
                    curvature_values = curvature[sl][use]
                    roughness_values = roughness[sl][use]
                    normal_mean = np.mean(normal_values, axis=0)
                    normal_mean /= max(float(np.linalg.norm(normal_mean)), 1.0e-8)
                    row = [
                        valid_ratio,
                        foreground_ratio,
                        height_median,
                        height_iqr,
                        height_range,
                        abs_height_p90,
                        float(np.mean(grad_values)),
                        float(np.percentile(grad_values, 90.0)),
                        float(np.mean(lap_values)),
                        float(normal_mean[0]),
                        float(normal_mean[1]),
                        float(normal_mean[2]),
                        float(np.mean(variation_values)),
                        float(np.mean(curvature_values)),
                        float(np.mean(roughness_values)),
                        float(1.0 - np.mean(density[sl][use])),
                    ]
                else:
                    row = [valid_ratio, foreground_ratio] + [0.0] * (len(DESCRIPTOR_NAMES) - 2)
                descriptors.append(row)
                valid_flags.append(
                    valid_ratio >= float(self.config.patch_min_valid_ratio)
                )
                foreground_flags.append(
                    foreground_ratio >= float(self.config.patch_min_foreground_ratio)
                )
        array = np.asarray(descriptors, dtype=np.float32)
        array[~np.isfinite(array)] = 0.0
        return (
            array,
            np.asarray(valid_flags, dtype=bool),
            np.asarray(foreground_flags, dtype=bool),
            residual_grid,
        )

    def extract(self, raw_pc: np.ndarray) -> NativeGeometryBundle:
        xyz = _finite_xyz(raw_pc)
        height, width = xyz.shape[:2]
        valid = np.isfinite(xyz).all(axis=-1) & (np.abs(xyz[..., 2]) > 1.0e-12)
        fit = self.fit_plane(xyz)
        a, b, c = fit.coefficients
        predicted = a * xyz[..., 0] + b * xyz[..., 1] + c
        denom = float(np.sqrt(a * a + b * b + 1.0))
        residual = (xyz[..., 2] - predicted) / max(denom, 1.0e-8)
        residual[~valid] = 0.0

        foreground_raw = valid & (np.abs(residual) > float(fit.distance_threshold))
        kernel_size = max(1, int(self.config.morphology_kernel))
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        clean = cv2.morphologyEx(
            foreground_raw.astype(np.uint8),
            cv2.MORPH_CLOSE,
            kernel,
            iterations=max(0, int(self.config.close_iterations)),
        )
        clean = cv2.morphologyEx(
            clean,
            cv2.MORPH_OPEN,
            kernel,
            iterations=max(0, int(self.config.open_iterations)),
        )
        min_area = max(16, int(height * width * float(self.config.min_component_ratio)))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
        kept = np.zeros_like(clean, dtype=np.uint8)
        for index in range(1, count):
            if int(stats[index, cv2.CC_STAT_AREA]) >= min_area:
                kept[labels == index] = 1
        foreground, largest_fraction = _largest_component(kept)
        foreground_ratio = float(foreground.mean())
        quality_pass = bool(
            fit.valid_ratio >= float(self.config.min_valid_ratio)
            and fit.plane_inlier_ratio >= float(self.config.min_plane_inlier_ratio)
            and float(self.config.min_foreground_ratio)
            <= foreground_ratio
            <= float(self.config.max_foreground_ratio)
            and largest_fraction >= float(self.config.min_largest_component_fraction)
        )

        surface = self._surface_maps(xyz, residual, valid, fit.plane_normal)
        descriptors, valid_grid, foreground_grid, residual_grid = self._aggregate_descriptors(
            residual, valid, foreground, surface
        )
        residual_image = cv2.resize(
            residual.astype(np.float32),
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        valid_image = cv2.resize(
            valid.astype(np.uint8),
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        foreground_image = cv2.resize(
            foreground.astype(np.uint8),
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        quality = {
            **asdict(fit),
            "plane_normal": fit.plane_normal.tolist(),
            "foreground_ratio": foreground_ratio,
            "largest_component_fraction": float(largest_fraction),
            "quality_pass": quality_pass,
            "descriptor_dim": int(descriptors.shape[1]),
            "foreground_grid_count": int(np.sum(foreground_grid)),
            "valid_grid_count": int(np.sum(valid_grid)),
        }
        return NativeGeometryBundle(
            descriptors=descriptors,
            valid_grid=valid_grid,
            foreground_grid=foreground_grid,
            residual_grid=residual_grid,
            residual_image=residual_image,
            valid_image=valid_image,
            foreground_image=foreground_image,
            foreground_native=foreground,
            quality=quality,
            grid_hw=self.grid_hw,
            descriptor_names=DESCRIPTOR_NAMES,
        )


@dataclass(frozen=True)
class DepthEncodingState:
    orientation_sign: float
    value_low: float
    value_high: float
    q_low: float = 2.0
    q_high: float = 98.0

    @classmethod
    def fit(
        cls,
        bundles: Sequence[NativeGeometryBundle],
        *,
        q_low: float = 2.0,
        q_high: float = 98.0,
        max_values_per_image: int = 50000,
        seed: int = 42,
    ) -> "DepthEncodingState":
        medians = []
        sampled = []
        rng = np.random.default_rng(int(seed))
        for bundle in bundles:
            values = bundle.residual_image[bundle.foreground_image]
            values = values[np.isfinite(values)]
            if values.size == 0:
                continue
            medians.append(float(np.median(values)))
            if values.size > int(max_values_per_image):
                indices = rng.choice(values.size, int(max_values_per_image), replace=False)
                values = values[indices]
            sampled.append(values.astype(np.float32))
        if not sampled:
            raise RuntimeError("Normal supports produced no depth foreground values")
        orientation = 1.0 if float(np.median(medians)) >= 0.0 else -1.0
        values = orientation * np.concatenate(sampled, axis=0)
        low = float(np.percentile(values, float(q_low)))
        high = float(np.percentile(values, float(q_high)))
        if high <= low + 1.0e-8:
            center = float(np.median(values))
            scale = _robust_scale(values, floor=1.0e-4)
            low, high = center - 3.0 * scale, center + 3.0 * scale
        return cls(
            orientation_sign=float(orientation),
            value_low=float(low),
            value_high=float(high),
            q_low=float(q_low),
            q_high=float(q_high),
        )

    def signature(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def encode_numpy(self, bundle: NativeGeometryBundle) -> np.ndarray:
        oriented = float(self.orientation_sign) * bundle.residual_image
        scale = max(float(self.value_high - self.value_low), 1.0e-8)
        normalized = np.clip((oriented - float(self.value_low)) / scale, 0.0, 1.0)
        normalized[~bundle.foreground_image] = 0.0
        depth_u8 = np.round(normalized * 255.0).astype(np.uint8)
        return np.repeat(depth_u8[..., None], 3, axis=-1)

    def encode_tensor(self, bundle: NativeGeometryBundle) -> torch.Tensor:
        depth_rgb = self.encode_numpy(bundle).astype(np.float32) / 255.0
        normalized = (
            depth_rgb - IMAGENET_MEAN[None, None, :]
        ) / IMAGENET_STD[None, None, :]
        return torch.from_numpy(normalized.transpose(2, 0, 1)).float()
