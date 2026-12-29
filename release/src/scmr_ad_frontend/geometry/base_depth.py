"""Candidate B4 base and depth builders, with explicit candidate plane geometry."""
from __future__ import annotations
from typing import Mapping, Sequence, List
import cv2
import numpy as np
import torch
from .parts import DINOForegroundPartBuilder
from .plane import PlaneGeometryConfig, PlaneRelativeGeometryExtractor, NativeGeometryBundle, DepthEncodingState
from ..backbone.dinov2 import FrozenB4Extractor
from ..backbone.config import MODEL, OFFSETS

class BaseRuntimeGeometry:
    def __init__(
        self,
        *,
        category_config: Mapping[str, object],
        audit,
        device: str,
        dino_model: str = MODEL,
        image_size: int = 448,
        layer_offsets: Sequence[int] = OFFSETS,
        representation_seed: int = 42,
    ) -> None:
        self.audit = audit
        self.category_config = dict(category_config)
        self.device = str(device)
        self.image_size = int(image_size)
        self.layer_offsets = tuple(int(value) for value in layer_offsets)
        self.representation_seed = int(representation_seed)
        geometry_mapping = self.category_config.get("geometry", {})
        self.geometry_config = PlaneGeometryConfig.from_mapping(
            geometry_mapping if isinstance(geometry_mapping, Mapping) else None
        )
        self.dino = FrozenB4Extractor(role="base_roi",
            model_type=dino_model,
            patch_size=14,
            layer_offsets=self.layer_offsets,
        ).to(self.device)
        self.geometry_extractor = PlaneRelativeGeometryExtractor(
            self.geometry_config,
            image_size=self.image_size,
            grid_hw=(self.image_size // 14, self.image_size // 14),
        )
        self.part_builder = DINOForegroundPartBuilder(
            self.category_config, seed=self.representation_seed
        )

    def build_entry(self, sample: Mapping[str, object]) -> dict:
        rgb_np = np.asarray(sample["rgb_np"], dtype=np.uint8)
        rgb_dino = self.dino(sample["rgb"])  # type: ignore[arg-type]
        geometry = self.geometry_extractor.extract(sample["raw_pc"])  # type: ignore[arg-type]
        self.audit.counts["plane_extract"] += 1
        depth_mask = geometry.foreground_native
        if depth_mask.shape != rgb_np.shape[:2]:
            depth_mask = cv2.resize(
                depth_mask.astype(np.uint8),
                (rgb_np.shape[1], rgb_np.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        depth_valid = bool(geometry.quality.get("quality_pass", False))
        if int(depth_mask.sum()) == 0:
            depth_parts = [depth_mask]
        else:
            depth_parts = self.part_builder.build(
                depth_mask,
                rgb_dino.feature_map,
                scheme=str(self.category_config.get("depth_part_scheme", "cluster")),
            )
        return {
            "rgb_dino": rgb_dino,
            "geometry": geometry,
            "depth_global_mask": depth_mask,
            "depth_part_masks": depth_parts,
            "depth_foreground_valid": depth_valid,
            "file_name": str(sample["file_name"]),
            "defect_type": str(sample["defect_type"]),
            "label": int(sample["label"]),
            "rgb_path": str(sample["rgb_path"]),
            "xyz_path": str(sample["xyz_path"]),
            "cache_hit": False,
        }

    def release(self) -> None:
        self.dino = None  # type: ignore[assignment]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

class DepthBuilderGeometry:
    def __init__(
        self,
        *,
        audit,
        device: str = "cuda",
        model_type: str = MODEL,
        layer_offsets: Sequence[int] = OFFSETS,
    ) -> None:
        self.device = str(device)
        self.audit = audit
        self.extractor = FrozenB4Extractor(role="legacy_depth",
            model_type=model_type,
            patch_size=14,
            layer_offsets=layer_offsets,
        ).to(self.device)

    def build(
        self,
        base_entry: Mapping[str, object],
        *,
        state: DepthEncodingState,
        global_mask: np.ndarray,
        part_masks: Sequence[np.ndarray],
    ) -> dict:
        geometry: NativeGeometryBundle = base_entry["geometry"]  # type: ignore[assignment]
        if type(state) is not DepthEncodingState or state is not self.audit.depth_state or type(geometry) is not NativeGeometryBundle:
            raise TypeError("legacy-depth route must use candidate geometry and fitted state")
        tensor = state.encode_tensor(geometry)
        self.audit.counts["depth_encode"] += 1
        bundle = self.extractor(tensor)
        return {
            "dino": bundle,
            "clip": None,
            "global_mask": np.asarray(global_mask, dtype=bool),
            "part_masks": [np.asarray(mask, dtype=bool) for mask in part_masks],
            "file_name": str(base_entry["file_name"]),
            "defect_type": str(base_entry["defect_type"]),
            "label": int(base_entry["label"]),
            "depth_state_signature": state.signature(),
        }

    def build_many(
        self,
        base_entries: Sequence[Mapping[str, object]],
        *,
        state: DepthEncodingState,
        masks: Sequence[tuple[np.ndarray, Sequence[np.ndarray]]],
    ) -> List[dict]:
        if len(base_entries) != len(masks):
            raise ValueError("base_entries and masks must have equal length")
        output = []
        for entry, (global_mask, part_masks) in zip(base_entries, masks):
            output.append(
                self.build(
                    entry,
                    state=state,
                    global_mask=global_mask,
                    part_masks=part_masks,
                )
            )
        return output

    def release(self) -> None:
        self.extractor = None  # type: ignore[assignment]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
