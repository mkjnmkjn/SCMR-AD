"""Candidate capture-only Depth/Normal provider; no legacy provider, entry DTO, or DINO cache inheritance.
The B4 encoder uses the independent cache; entries and alignment are migrated in 11D.2d.
"""
from __future__ import annotations
import logging
import numpy as np
from ..backbone.geometry_extractor_v2 import GeometryGridB4V2
from ..entries import combine_depth_normal_flats, make_entry
from .scalar import load_xyz, rotate_scalar_image, scalar_depth_image
from .normals import normal_image, rotate_normal_image
log = logging.getLogger("G44-Front-Features")

class DepthNormalProviderGeometryV2:
    def __init__(self, *, data, groups, category: str, config, cache_root, cache_mode,
                 device: str, representation_seed: int, audit):
        self.audit = audit
        self.data = data
        self.groups = groups
        self.category = str(category)
        self.config = config
        self.device = str(device)
        self.seed = int(representation_seed)
        self.encoder = GeometryGridB4V2(
            cache_root,
            cache_mode,
            device=self.device,
            representation_seed=self.seed,
            model_type=config.dino_model,
            layer_offset=config.dino_layer_offset,
            grid_size=config.grid_size,
            patch_size=config.patch_size,
        )
        self.state = audit.fit_scalar(
            config.depth_variant,
            data["train_base"],
            data["depth_state"],
            q_low=config.q_low,
            q_high=config.q_high,
            max_values_per_image=config.max_values_per_image,
            seed=self.seed,
        )
        self.train_by_name = {str(b["file_name"]): b for b in data["train_base"]}
        if len(self.train_by_name) != len(groups):
            raise ValueError("Support base/group mismatch")

        # Copy only tiny geometry query masks/metadata before the large inherited
        # Depth-DINO query list is released by the runner.
        self.query_original = []
        for e in data["depth_test"]:
            self.query_original.append({
                "global_mask": np.asarray(e["global_mask"], bool).copy(),
                "file_name": str(e["file_name"]),
                "defect_type": str(e["defect_type"]),
                "label": int(e["label"]),
            })
        if len(self.query_original) != len(data["test_base"]):
            raise ValueError("Query base/depth count mismatch")

        self.quality = []
        self.preview = {}

    def _normal_image(self, base):
        raw = load_xyz(base["xyz_path"])
        fg = np.asarray(base["geometry"].foreground_image, bool)
        if self.device.startswith("cuda"):
            from ..accelerated import normal_image_fp64
            image, valid, diagnostics = normal_image_fp64(raw, fg, self.config.normal_radius, device=self.device)
        else:
            image, valid, diagnostics = normal_image(raw, fg, self.config.normal_radius)
        if not np.any(valid):
            raise ValueError(f"No valid foreground normals: {base['xyz_path']}")
        self.audit.counts["normal_images"] += 1
        return image, diagnostics

    def _rot_normal(self, image, foreground, angle):
        return rotate_normal_image(image, foreground, angle, self.config.normal_rotation)

    def _images(self, base):
        depth_image, depth_diag = scalar_depth_image(base, self.state, image_size=448)
        self.audit.counts["scalar_images"] += 1
        normal_image, normal_diag = self._normal_image(base)
        fg = np.asarray(base["geometry"].foreground_image, bool)
        return depth_image, normal_image, fg, depth_diag, normal_diag

    def _pair_from_images(self, base, original, depth_image, normal_image, fg, depth_diag, normal_diag, *, angle: int, source_id: str | None, split: str):
        d_input = rotate_scalar_image(depth_image, angle)
        n_input = self._rot_normal(normal_image, fg, angle)
        meta = {
            "category": self.category,
            "split": str(split),
            "file_name": str(base["file_name"]),
            "defect_type": str(base["defect_type"]),
            "angle": int(angle),
            "depth_variant": self.config.depth_variant,
            "depth_state_signature": self.state.signature(),
            "normal_radius": self.config.normal_radius,
            "normal_rotation": self.config.normal_rotation,
        }
        d_flat = self.encoder.encode(d_input, branch="depth", meta=meta)
        n_flat = self.encoder.encode(n_input, branch="normal", meta=meta)
        fused = combine_depth_normal_flats(d_flat, n_flat, self.config.depth_normal_weight)
        entry = make_entry(
            original,
            fused,
            grid_size=self.config.grid_size,
            representation=f"{self.config.depth_variant}_depth_normal_g{self.config.grid_size}",
            angle=angle,
            source_id=source_id,
        )
        diag = {
            "category": self.category,
            "split": split,
            "file_name": str(base["file_name"]),
            "defect_type": str(base["defect_type"]),
            "angle": int(angle),
            **{f"depth_{k}": v for k, v in depth_diag.items()},
            **{f"normal_{k}": v for k, v in normal_diag.items()},
        }
        if angle == 0:
            # Use scalar depth as an interpretable preview. High-res DINO may use
            # a larger input, but preview remains 128x128 for compact bundles.
            import cv2
            small = cv2.resize(depth_image, (128, 128), interpolation=cv2.INTER_LINEAR)
            self.preview[(split, str(base["defect_type"]), str(base["file_name"]))] = np.uint8(
                np.clip(small * 255.0, 0, 255)
            )
        self.audit.record_pair(split, angle)
        return entry, diag

    def query_entry(self, index: int, *, record: bool = True, log_progress: bool = True):
        base = self.data["test_base"][index]
        original = self.query_original[index]
        depth_image, normal_image, fg, depth_diag, normal_diag = self._images(base)
        entry, diag = self._pair_from_images(
            base, original, depth_image, normal_image, fg, depth_diag, normal_diag,
            angle=0, source_id=None, split="test",
        )
        if record:
            self.quality.append(diag)
        if log_progress and (index % 10 == 0 or index + 1 == len(self.data["test_base"])):
            log.info("[G44 QUERY FEAT %d/%d] %s/%s grid=%d cache=%d/%d forwards=%d",
                     index + 1, len(self.data["test_base"]), base["defect_type"], base["file_name"],
                     self.config.grid_size, self.encoder.hits, self.encoder.writes, self.encoder.forwards)
        return entry

    def release_support_inputs(self):
        """Release provider-only support references after support features are built.

        This changes only object lifetime. The downstream support feature entries
        have already been materialized and remain owned by ``geo_views``.
        """
        self.train_by_name.clear()
        self.groups = None

    def meta(self):
        return {
            "depth_state": {
                "variant": self.state.variant,
                "signature": self.state.signature(),
                "value_low": self.state.value_low,
                "value_high": self.state.value_high,
                "q_low": self.state.q_low,
                "q_high": self.state.q_high,
                "background_fill": self.state.background_fill,
                "orientation_sign": self.state.orientation_sign,
                "per_query_centering": self.state.per_query_centering,
                "support_only_fit": self.state.support_only_fit,
            },
            "dino": self.encoder.summary(),
            "grid_size": self.config.grid_size,
            "input_size": self.config.input_size,
            "depth_normal_weight": self.config.depth_normal_weight,
            "normal_radius": self.config.normal_radius,
            "foreground_policy": "frozen inherited plane-geometry foreground/scoring mask",
            "query_streaming": True,
            "query_precache_then_readonly_scoring": self.encoder.mode == "readonly",
        }

    def release(self):
        self.encoder.release()
