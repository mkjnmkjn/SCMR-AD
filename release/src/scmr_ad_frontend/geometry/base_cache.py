from __future__ import annotations

"""SCMR-AD-owned seed-agnostic multimodal base cache; payload remains V16.6-G1 compatible."""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import torch

from .cache_utils import file_fingerprint, stable_hash
from ..backbone.feature_types import DINOFeatureBundle
from .plane import DESCRIPTOR_NAMES, NativeGeometryBundle

_CACHE_VERSION = "v16.6-g1-seed-agnostic-multimodal-v1"
_VALID_MODES = {"off", "readwrite", "readonly", "refresh"}
_RUNTIME = {"instances": 0, "loads": 0, "hits": 0, "misses": 0, "saves": 0}

def runtime_stats():
    return dict(_RUNTIME)

def reset_runtime_stats():
    for key in _RUNTIME: _RUNTIME[key] = 0


def _json_array(value: object) -> np.ndarray:
    return np.asarray(json.dumps(value, sort_keys=True, ensure_ascii=False))


def _json_value(array: np.ndarray) -> object:
    value = array.item() if array.shape == () else str(array.tolist())
    return json.loads(str(value))


def _atomic_savez(path: str, **arrays: np.ndarray) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(str(temporary), str(destination))


def multimodal_sample_fingerprint(info: Mapping[str, object]) -> Dict[str, object]:
    return {
        "rgb": file_fingerprint(str(info["rgb_path"])),
        "xyz": file_fingerprint(str(info["xyz_path"])),
        "file_name": str(info["file_name"]),
        "defect_type": str(info["defect_type"]),
        "label": int(info["label"]),
    }


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0
    load_seconds: float = 0.0
    save_seconds: float = 0.0

    @property
    def hit_rate(self) -> float:
        return float(self.hits) / max(float(self.hits + self.misses), 1.0)

    def as_dict(self) -> Dict[str, float]:
        return {
            "hits": float(self.hits),
            "misses": float(self.misses),
            "writes": float(self.writes),
            "hit_rate": float(self.hit_rate),
            "load_seconds": float(self.load_seconds),
            "save_seconds": float(self.save_seconds),
        }


class MultimodalBaseCache:
    def __init__(
        self,
        root: str,
        signature: Mapping[str, object],
        mode: str = "readwrite",
    ) -> None:
        mode = str(mode).lower()
        if mode not in _VALID_MODES:
            raise ValueError(f"cache mode must be one of {sorted(_VALID_MODES)}, got {mode}")
        _RUNTIME["instances"] += 1
        self.root = Path(root).expanduser().resolve()
        self.signature_payload = {
            "cache_version": _CACHE_VERSION,
            **dict(signature),
        }
        self.signature = stable_hash(self.signature_payload)
        self.mode = mode
        self.stats = CacheStats()
        if self.can_write:
            path = self.root / "multimodal_base" / self.signature / "manifest.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "signature": self.signature,
                        "signature_payload": self.signature_payload,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

    @property
    def can_read(self) -> bool:
        return self.mode in {"readwrite", "readonly"}

    @property
    def can_write(self) -> bool:
        return self.mode in {"readwrite", "refresh"}

    def _sample_key(self, info: Mapping[str, object]) -> str:
        return stable_hash(multimodal_sample_fingerprint(info), length=32)

    def path_for(self, split: str, info: Mapping[str, object]) -> Path:
        return (
            self.root
            / "multimodal_base"
            / self.signature
            / str(split)
            / str(info.get("defect_type", "unknown"))
            / f"{self._sample_key(info)}.npz"
        )

    def load(
        self,
        split: str,
        info: Mapping[str, object],
        *,
        device: torch.device,
    ) -> Optional[dict]:
        _RUNTIME["loads"] += 1
        if not self.can_read:
            self.stats.misses += 1
            _RUNTIME["misses"] += 1
            return None
        path = self.path_for(split, info)
        if not path.is_file():
            self.stats.misses += 1
            _RUNTIME["misses"] += 1
            return None
        started = time.perf_counter()
        try:
            with np.load(str(path), allow_pickle=False) as data:
                if str(data["signature"].item()) != self.signature:
                    self.stats.misses += 1
                    _RUNTIME["misses"] += 1
                    return None
                expected = multimodal_sample_fingerprint(info)
                if _json_value(data["sample_fingerprint_json"]) != expected:
                    self.stats.misses += 1
                    _RUNTIME["misses"] += 1
                    return None
                flat_np = np.ascontiguousarray(data["rgb_dino_flat"].astype(np.float32, copy=False))
                flat = torch.from_numpy(flat_np).to(device=device, dtype=torch.float32).unsqueeze(0)
                grid_hw = tuple(int(value) for value in data["rgb_dino_grid_hw"].tolist())
                h_f, w_f = grid_hw
                fmap = flat.transpose(1, 2).contiguous().reshape(1, flat.shape[-1], h_f, w_f)
                global_feature = torch.from_numpy(
                    np.ascontiguousarray(
                        data["rgb_dino_global"].astype(np.float32, copy=False)
                    )
                ).to(device=device, dtype=torch.float32)
                dino = DINOFeatureBundle(
                    flat=flat,
                    feature_map=fmap,
                    global_feature=global_feature,
                    grid_hw=grid_hw,
                    layer_flats=None,
                )
                depth_parts_array = data["depth_part_masks"].astype(bool)
                depth_parts = [
                    depth_parts_array[index]
                    for index in range(depth_parts_array.shape[0])
                ]
                geometry = NativeGeometryBundle(
                    descriptors=data["geometry_descriptors"].astype(np.float32),
                    valid_grid=data["geometry_valid_grid"].astype(bool),
                    foreground_grid=data["geometry_foreground_grid"].astype(bool),
                    residual_grid=data["geometry_residual_grid"].astype(np.float32),
                    residual_image=data["geometry_residual_image"].astype(np.float32),
                    valid_image=data["geometry_valid_image"].astype(bool),
                    foreground_image=data["geometry_foreground_image"].astype(bool),
                    foreground_native=data["geometry_foreground_native"].astype(bool),
                    quality=dict(_json_value(data["geometry_quality_json"])),
                    grid_hw=tuple(int(value) for value in data["geometry_grid_hw"].tolist()),
                    descriptor_names=tuple(
                        str(value) for value in _json_value(data["descriptor_names_json"])
                    ),
                )
                entry = {
                    "rgb_dino": dino,
                    "geometry": geometry,
                    "depth_global_mask": data["depth_global_mask"].astype(bool),
                    "depth_part_masks": depth_parts,
                    "depth_foreground_valid": bool(data["depth_foreground_valid"].item()),
                    "file_name": str(info["file_name"]),
                    "defect_type": str(info["defect_type"]),
                    "label": int(info["label"]),
                    "rgb_path": str(info["rgb_path"]),
                    "xyz_path": str(info["xyz_path"]),
                    "cache_hit": True,
                }
        except Exception:
            self.stats.misses += 1
            _RUNTIME["misses"] += 1
            return None
        self.stats.hits += 1
        _RUNTIME["hits"] += 1
        self.stats.load_seconds += time.perf_counter() - started
        return entry

    def save(
        self,
        split: str,
        info: Mapping[str, object],
        entry: Mapping[str, object],
    ) -> None:
        if not self.can_write:
            return
        _RUNTIME["saves"] += 1
        started = time.perf_counter()
        dino: DINOFeatureBundle = entry["rgb_dino"]  # type: ignore[assignment]
        geometry: NativeGeometryBundle = entry["geometry"]  # type: ignore[assignment]
        parts = [np.asarray(mask, dtype=np.uint8) for mask in entry["depth_part_masks"]]
        if not parts:
            raise ValueError("depth_part_masks must contain at least one mask")
        _atomic_savez(
            str(self.path_for(split, info)),
            signature=np.asarray(self.signature),
            sample_fingerprint_json=_json_array(multimodal_sample_fingerprint(info)),
            rgb_dino_flat=dino.flat[0].detach().cpu().numpy().astype(np.float32, copy=False),
            rgb_dino_global=dino.global_feature.detach().cpu().numpy().astype(np.float32, copy=False),
            rgb_dino_grid_hw=np.asarray(dino.grid_hw, dtype=np.int32),
            depth_global_mask=np.asarray(entry["depth_global_mask"], dtype=np.uint8),
            depth_part_masks=np.stack(parts, axis=0),
            depth_foreground_valid=np.asarray(bool(entry["depth_foreground_valid"])),
            geometry_descriptors=geometry.descriptors.astype(np.float32, copy=False),
            geometry_valid_grid=geometry.valid_grid.astype(np.uint8),
            geometry_foreground_grid=geometry.foreground_grid.astype(np.uint8),
            geometry_residual_grid=geometry.residual_grid.astype(np.float32, copy=False),
            geometry_residual_image=geometry.residual_image.astype(np.float32, copy=False),
            geometry_valid_image=geometry.valid_image.astype(np.uint8),
            geometry_foreground_image=geometry.foreground_image.astype(np.uint8),
            geometry_foreground_native=geometry.foreground_native.astype(np.uint8),
            geometry_quality_json=_json_array(geometry.quality),
            geometry_grid_hw=np.asarray(geometry.grid_hw, dtype=np.int32),
            descriptor_names_json=_json_array(list(geometry.descriptor_names or DESCRIPTOR_NAMES)),
        )
        self.stats.writes += 1
        self.stats.save_seconds += time.perf_counter() - started
