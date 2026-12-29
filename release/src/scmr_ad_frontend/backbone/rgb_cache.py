"""SCMR-AD-owned exact float32 RGB entry cache for the no-SAM frontend.

The signature, namespace, sample fingerprint, NPZ keys/dtypes, atomic write
and load semantics mirror the locked EntryCacheV165R21 contract.  The active
no-SAM branch writes no CLIP payload, but the reader retains optional CLIP
field compatibility.
"""
from __future__ import annotations
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional
import numpy as np
import torch
from .feature_types import DINOFeatureBundle, CropEnrichmentMetadata, CLIPFeatureBundle

CACHE_VERSION = "v16.5-r2.1-exact-cache-v3"
_VALID_MODES = {"off", "readwrite", "readonly", "refresh"}


def stable_hash(payload: Mapping[str, object], length: int = 24) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[: int(length)]


def file_fingerprint(path: str) -> Dict[str, object]:
    value = Path(path).expanduser().resolve()
    if not value.is_file():
        return {"path": str(value), "missing": True}
    stat = value.stat()
    return {"path": str(value), "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def sample_fingerprint(sample_info: Mapping[str, object]) -> Dict[str, object]:
    path = str(sample_info["rgb_path"])
    fp = file_fingerprint(path)
    fp.update({
        "file_name": str(sample_info.get("file_name", os.path.basename(path))),
        "defect_type": str(sample_info.get("defect_type", "")),
        "label": int(sample_info.get("label", 0)),
    })
    return fp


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
        np.savez(handle, **arrays)
    os.replace(str(temporary), str(destination))


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0
    load_seconds: float = 0.0
    save_seconds: float = 0.0

    @property
    def total_reads(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return float(self.hits) / max(float(self.total_reads), 1.0)

    def as_dict(self) -> Dict[str, float]:
        return {
            "hits": float(self.hits), "misses": float(self.misses),
            "writes": float(self.writes), "hit_rate": float(self.hit_rate),
            "load_seconds": float(self.load_seconds), "save_seconds": float(self.save_seconds),
        }


class RGBEntryCache:
    def __init__(self, root: str, signature: Mapping[str, object], mode: str = "readwrite",
                 cache_dtype: str = "float32", preserve_exact_float32: bool = True) -> None:
        if cache_dtype != "float32":
            raise ValueError("V16.5-R2.1 formal caches require float32; float16 is a separate non-exact experiment")
        mode = str(mode).lower()
        if mode not in _VALID_MODES:
            raise ValueError(f"cache mode must be one of {sorted(_VALID_MODES)}, got {mode}")
        self.root = Path(root).expanduser().resolve()
        self.namespace = "entries_exact"
        self.cache_dtype = "float32"
        self.preserve_exact_float32 = bool(preserve_exact_float32)
        self.signature_payload = {
            "cache_version": CACHE_VERSION,
            **dict(signature),
            "cache_dtype": self.cache_dtype,
            "preserve_exact_float32": self.preserve_exact_float32,
        }
        self.signature = stable_hash(self.signature_payload)
        self.mode = mode
        self.stats = CacheStats()
        self.write_manifest()

    @property
    def can_read(self) -> bool:
        return self.mode in {"readwrite", "readonly"}

    @property
    def can_write(self) -> bool:
        return self.mode in {"readwrite", "refresh"}

    def _sample_key(self, sample_info: Mapping[str, object]) -> str:
        return stable_hash(sample_fingerprint(sample_info), length=32)

    def path_for(self, split: str, sample_info: Mapping[str, object]) -> Path:
        defect = str(sample_info.get("defect_type", "unknown"))
        return self.root / self.namespace / self.signature / str(split) / defect / f"{self._sample_key(sample_info)}.npz"

    def manifest_path(self) -> Path:
        return self.root / self.namespace / self.signature / "manifest.json"

    def write_manifest(self) -> None:
        if not self.can_write:
            return
        path = self.manifest_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"cache_version": CACHE_VERSION, "namespace": self.namespace,
                   "signature": self.signature, "signature_payload": self.signature_payload}
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(temporary), str(path))

    def load(self, split: str, sample_info: Mapping[str, object], *, device: torch.device) -> Optional[dict]:
        if not self.can_read:
            self.stats.misses += 1
            return None
        path = self.path_for(split, sample_info)
        if not path.is_file():
            self.stats.misses += 1
            return None
        started = time.perf_counter()
        try:
            with np.load(str(path), allow_pickle=False) as data:
                if str(data["signature"].item()) != self.signature:
                    self.stats.misses += 1
                    return None
                if _json_value(data["sample_fingerprint"]) != sample_fingerprint(sample_info):
                    self.stats.misses += 1
                    return None
                flat_np = np.ascontiguousarray(data["dino_flat"].astype(np.float32, copy=False))
                flat = torch.from_numpy(flat_np).to(device=device, dtype=torch.float32).unsqueeze(0)
                grid_hw = tuple(int(value) for value in data["dino_grid_hw"].tolist())
                h_f, w_f = grid_hw
                fmap = flat.transpose(1, 2).contiguous().reshape(1, flat.shape[-1], h_f, w_f)
                global_np = np.ascontiguousarray(data["dino_global_feature"].astype(np.float32, copy=False))
                global_feature = torch.from_numpy(global_np).to(device=device, dtype=torch.float32)
                dino = DINOFeatureBundle(flat=flat, feature_map=fmap, global_feature=global_feature,
                                         grid_hw=grid_hw, layer_flats=None)
                clip = None
                if "clip_patch_features" in data.files:
                    clip_patch = torch.from_numpy(np.ascontiguousarray(data["clip_patch_features"].astype(np.float32, copy=False))).to(device=device, dtype=torch.float32)
                    clip_global = torch.from_numpy(np.ascontiguousarray(data["clip_global_feature"].astype(np.float32, copy=False))).to(device=device, dtype=torch.float32)
                    clip = CLIPFeatureBundle(global_feature=clip_global, patch_features=clip_patch,
                                             grid_hw=tuple(int(value) for value in data["clip_grid_hw"].tolist()))
                part_array = data["part_masks"].astype(bool)
                part_masks = [part_array[index] for index in range(part_array.shape[0])]
                dino_crop_meta = CropEnrichmentMetadata(**_json_value(data["dino_crop_metadata_json"]))
                entry = {
                    "dino": dino, "clip": clip, "global_mask": data["global_mask"].astype(bool),
                    "part_masks": part_masks, "coarse_masks": [],
                    "segmentation_metadata": _json_value(data["segmentation_metadata_json"]),
                    "candidate_metadata": _json_value(data["candidate_metadata_json"]),
                    "dino_crop_metadata": dino_crop_meta,
                    "clip_crop_metadata": _json_value(data["clip_crop_metadata_json"]),
                    "file_name": str(sample_info["file_name"]),
                    "defect_type": str(sample_info["defect_type"]),
                    "label": int(sample_info["label"]), "rgb_path": str(sample_info["rgb_path"]),
                    "cache_hit": True,
                }
        except Exception:
            self.stats.misses += 1
            return None
        self.stats.hits += 1
        self.stats.load_seconds += time.perf_counter() - started
        return entry

    def save(self, split: str, sample_info: Mapping[str, object], entry: Mapping[str, object]) -> None:
        if not self.can_write:
            return
        started = time.perf_counter()
        dino: DINOFeatureBundle = entry["dino"]
        part_masks = [np.asarray(mask, dtype=np.uint8) for mask in entry["part_masks"]]
        if not part_masks:
            raise ValueError("Exact entry must contain at least one part mask")
        arrays: Dict[str, np.ndarray] = {
            "signature": np.asarray(self.signature),
            "sample_fingerprint": _json_array(sample_fingerprint(sample_info)),
            "dino_flat": dino.flat[0].detach().cpu().numpy().astype(np.float32, copy=False),
            "dino_global_feature": dino.global_feature.detach().cpu().numpy().astype(np.float32, copy=False),
            "dino_grid_hw": np.asarray(dino.grid_hw, dtype=np.int32),
            "global_mask": np.asarray(entry["global_mask"], dtype=np.uint8),
            "part_masks": np.stack(part_masks, axis=0),
            "segmentation_metadata_json": _json_array(entry["segmentation_metadata"]),
            "candidate_metadata_json": _json_array(entry.get("candidate_metadata", [])),
            "dino_crop_metadata_json": _json_array(entry["dino_crop_metadata"].__dict__),
            "clip_crop_metadata_json": _json_array(entry.get("clip_crop_metadata", {})),
        }
        clip = entry.get("clip")
        if clip is not None:
            arrays.update({
                "clip_patch_features": clip.patch_features.detach().cpu().numpy().astype(np.float32, copy=False),
                "clip_global_feature": clip.global_feature.detach().cpu().numpy().astype(np.float32, copy=False),
                "clip_grid_hw": np.asarray(clip.grid_hw, dtype=np.int32),
            })
        _atomic_savez(str(self.path_for(split, sample_info)), **arrays)
        self.stats.writes += 1
        self.stats.save_seconds += time.perf_counter() - started
