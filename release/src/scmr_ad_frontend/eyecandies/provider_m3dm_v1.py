"""M3DM-derived Depth + Normal provider for the frozen SCMR DINO frontend."""
from __future__ import annotations

import cv2
import numpy as np

from scmr_ad_frontend.backbone.geometry_extractor_v2 import GeometryGridB4V2
from scmr_ad_frontend.entries import combine_depth_normal_flats, make_entry
from scmr_ad_frontend.geometry.provider_v2 import DepthNormalProviderGeometryV2
from scmr_ad_frontend.geometry.scalar import rotate_scalar_image
from scmr_ad_frontend.geometry.normals import rotate_normal_image

from .m3dm_geometry_v1 import (
    M3DM_PROTOCOL,
    M3DM_SOURCE_BLOB_SHA,
    m3dm_normal_image,
)


def m3dm_scalar_depth_image(base, state, *, image_size=448):
    geometry = base["geometry"]
    values = np.asarray(geometry.residual_image, dtype=np.float32)
    valid = np.asarray(geometry.valid_image, dtype=bool)
    foreground = np.asarray(geometry.foreground_image, dtype=bool)
    if values.shape != (image_size, image_size):
        numerator = cv2.resize(
            np.where(valid, values, 0.0).astype(np.float32),
            (image_size, image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        denominator = cv2.resize(
            valid.astype(np.float32),
            (image_size, image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        values = numerator / np.maximum(denominator, 1e-8)
        valid = denominator >= 0.5
        foreground = cv2.resize(
            foreground.astype(np.uint8),
            (image_size, image_size),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    norm = state.normalize(values)
    norm = (np.round(norm * 255.0) / 255.0).astype(np.float32)
    use = foreground & valid
    norm[~use] = float(state.background_fill)
    image = np.repeat(norm[..., None], 3, axis=-1).astype(np.float32)
    diagnostics = {
        "variant": "m3dm_depth_black",
        "source": "M3DM_processed_xyz_channel_2",
        "state_signature": state.signature(),
        "value_low": float(state.value_low),
        "value_high": float(state.value_high),
        "orientation_sign": float(state.orientation_sign),
        "background_fill": float(state.background_fill),
        "foreground_fraction": float(foreground.mean()),
        "valid_fraction": float(valid.mean()),
        "encoded_min": float(norm.min()),
        "encoded_max": float(norm.max()),
        "encoded_fg_mean": float(norm[use].mean()) if np.any(use) else 0.0,
    }
    return image, diagnostics


class M3DMDepthNormalProviderV1(DepthNormalProviderGeometryV2):
    """Same DINO/ROT4/cache contracts, with M3DM XYZ as geometry input."""

    def _images(self, base):
        depth_image, depth_diag = m3dm_scalar_depth_image(
            base, self.state, image_size=448
        )
        self.audit.counts["scalar_images"] += 1

        if self.device.startswith("cuda"):
            from ..accelerated import normal_image_fp64
            native = np.asarray(base["m3dm_mask_native"], dtype=bool)
            fg = cv2.resize(native.astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST).astype(bool)
            normal_image, normal_valid, _ = normal_image_fp64(
                base["m3dm_xyz"], fg, self.config.normal_radius,
                device=self.device, native_foreground=native,
            )
            normal_diag = {
                "native_valid_foreground_normal_fraction": float(normal_valid.sum() / max(1, fg.sum())),
                "normal_radius": int(self.config.normal_radius),
                "coordinate_frame": "M3DM_processed_xyz",
                "orientation": "positive_transformed_channel_2_hemisphere",
                "background_excluded_by_explicit_m3dm_mask": True,
                "encoding": "float32_(n+1)/2_no_uint8",
            }
        else:
            normal_image, normal_diag = m3dm_normal_image(
                base["m3dm_xyz"], base["m3dm_mask_native"],
                output_size=448, radius=self.config.normal_radius,
            )
        self.audit.counts["normal_images"] += 1

        foreground = np.asarray(base["geometry"].foreground_image, dtype=bool)
        return depth_image, normal_image, foreground, depth_diag, normal_diag

    def _pair_from_images(
        self,
        base,
        original,
        depth_image,
        normal_image,
        foreground,
        depth_diag,
        normal_diag,
        *,
        angle: int,
        source_id: str | None,
        split: str,
    ):
        d_input = rotate_scalar_image(depth_image, angle)
        n_input = rotate_normal_image(
            normal_image, foreground, angle, self.config.normal_rotation
        )
        meta = {
            "category": self.category,
            "split": str(split),
            "file_name": str(base["file_name"]),
            "defect_type": str(base["defect_type"]),
            "angle": int(angle),
            "depth_variant": "m3dm_depth_black",
            "depth_source": "M3DM_processed_xyz_channel_2",
            "geometry_frontend": M3DM_PROTOCOL,
            "m3dm_source_blob_sha256": M3DM_SOURCE_BLOB_SHA,
            "depth_state_signature": self.state.signature(),
            "normal_radius": self.config.normal_radius,
            "normal_rotation": self.config.normal_rotation,
        }
        d_flat = self.encoder.encode(d_input, branch="depth", meta=meta)
        n_flat = self.encoder.encode(n_input, branch="normal", meta=meta)
        fused = combine_depth_normal_flats(
            d_flat, n_flat, self.config.depth_normal_weight
        )
        entry = make_entry(
            original,
            fused,
            grid_size=self.config.grid_size,
            representation=f"m3dm_depth_normal_g{self.config.grid_size}",
            angle=angle,
            source_id=source_id,
        )
        diagnostics = {
            "category": self.category,
            "split": split,
            "file_name": str(base["file_name"]),
            "defect_type": str(base["defect_type"]),
            "angle": int(angle),
            **{f"depth_{k}": v for k, v in depth_diag.items()},
            **{f"normal_{k}": v for k, v in normal_diag.items()},
        }
        if angle == 0:
            small = cv2.resize(
                depth_image, (128, 128), interpolation=cv2.INTER_LINEAR
            )
            self.preview[(split, str(base["defect_type"]), str(base["file_name"]))] = np.uint8(
                np.clip(small * 255.0, 0, 255)
            )
        self.audit.record_pair(split, angle)
        return entry, diagnostics

    def meta(self):
        result = super().meta()
        result.update({
            "geometry_frontend": M3DM_PROTOCOL,
            "m3dm_source_url": "https://github.com/TencentYoutuResearch/AnomalyDetection-M3DM/blob/main/utils/preprocess_eyecandies.py",
            "m3dm_source_blob_sha256": M3DM_SOURCE_BLOB_SHA,
            "foreground_policy": (
                "M3DM official Eyecandies pose-aware conveyor spatial removal; "
                "mask captured before constant background sentinel replacement"
            ),
            "depth_representation": "M3DM processed organized XYZ channel 2; support-only q2/q98 normalization",
            "normal_representation": "normals recomputed from M3DM processed XYZ using explicit M3DM foreground validity",
            "largest_component_gate_used": False,
            "query_gt_used_for_feature_selection": False,
        })
        return result
