from __future__ import annotations

"""Exact float32 cache for support-state-calibrated Depth-DINO features.

The encoded depth image depends on the support-only ``DepthEncodingState``.
Therefore the cache namespace is keyed by the state signature.  Within the same
support state the DINO representation is independent of the foreground/part
mask source, so SAM masks and point-cloud masks share the same cached features.
"""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from .cache_utils import file_fingerprint, stable_hash
from ..historical_fingerprints import historical_cache_fingerprints
from ..backbone.feature_types import DINOFeatureBundle
from .data_contracts import TimingBook
from .base_depth import DepthBuilderGeometry
from .plane import DepthEncodingState

_CACHE_VERSION = "v16.6-g2-depth-dino-state-cache-v1"
_VALID_MODES = {"off", "readwrite", "readonly", "refresh"}
_RUNTIME = {"instances": 0, "loads": 0, "hits": 0, "misses": 0, "saves": 0, "materialize_calls": 0}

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


def depth_sample_fingerprint(entry: Mapping[str, object]) -> dict:
    xyz_path = str(entry["xyz_path"])
    return {
        "xyz": file_fingerprint(xyz_path),
        "file_name": str(entry["file_name"]),
        "defect_type": str(entry["defect_type"]),
        "label": int(entry["label"]),
    }


def depth_cache_signature(
    *,
    category: str,
    state: DepthEncodingState,
    dino_model: str,
    layer_offsets: Sequence[int],
    image_size: int,
) -> dict:
    historical_impl = historical_cache_fingerprints("depth")

    return {
        "version": "V16.6-G2-depth-feature-v1",
        "category": str(category),
        "depth_state_signature": state.signature(),
        "depth_state": {
            "orientation_sign": float(state.orientation_sign),
            "value_low": float(state.value_low),
            "value_high": float(state.value_high),
            "q_low": float(state.q_low),
            "q_high": float(state.q_high),
        },
        "dino_model": str(dino_model),
        "layer_offsets": [int(value) for value in layer_offsets],
        "image_size": int(image_size),
        "dtype": "float32",
        "implementation": {
            "depth_dino": historical_impl["depth_dino"],
            "plane_geometry": historical_impl["plane_geometry"],
            "depth_cache": historical_impl["depth_cache"],
        },
        "torch_version": str(torch.__version__),
    }


@dataclass
class DepthCacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0
    load_seconds: float = 0.0
    save_seconds: float = 0.0

    @property
    def hit_rate(self) -> float:
        return float(self.hits) / max(float(self.hits + self.misses), 1.0)

    def as_dict(self) -> dict:
        return {
            "hits": float(self.hits),
            "misses": float(self.misses),
            "writes": float(self.writes),
            "hit_rate": float(self.hit_rate),
            "load_seconds": float(self.load_seconds),
            "save_seconds": float(self.save_seconds),
        }


class DepthDINOFeatureCache:
    def __init__(self, root: str, signature: Mapping[str, object], mode: str = "readwrite") -> None:
        mode = str(mode).lower()
        if mode not in _VALID_MODES:
            raise ValueError(f"cache mode must be one of {sorted(_VALID_MODES)}, got {mode}")
        _RUNTIME["instances"] += 1
        self.root = Path(root).expanduser().resolve()
        self.signature_payload = {"cache_version": _CACHE_VERSION, **dict(signature)}
        self.signature = stable_hash(self.signature_payload)
        self.mode = mode
        self.stats = DepthCacheStats()
        if self.can_write:
            path = self.root / "depth_dino" / self.signature / "manifest.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {"signature": self.signature, "signature_payload": self.signature_payload},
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

    def _sample_key(self, entry: Mapping[str, object]) -> str:
        return stable_hash(depth_sample_fingerprint(entry), length=32)

    def path_for(self, split: str, entry: Mapping[str, object]) -> Path:
        return (
            self.root
            / "depth_dino"
            / self.signature
            / str(split)
            / str(entry.get("defect_type", "unknown"))
            / f"{self._sample_key(entry)}.npz"
        )

    def load(
        self,
        split: str,
        entry: Mapping[str, object],
        *,
        device: torch.device,
    ) -> Optional[DINOFeatureBundle]:
        _RUNTIME["loads"] += 1
        if not self.can_read:
            self.stats.misses += 1
            _RUNTIME["misses"] += 1
            return None
        path = self.path_for(split, entry)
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
                if _json_value(data["sample_fingerprint_json"]) != depth_sample_fingerprint(entry):
                    self.stats.misses += 1
                    _RUNTIME["misses"] += 1
                    return None
                flat_np = np.ascontiguousarray(data["flat"].astype(np.float32, copy=False))
                flat = torch.from_numpy(flat_np).to(device=device, dtype=torch.float32).unsqueeze(0)
                grid_hw = tuple(int(value) for value in data["grid_hw"].tolist())
                h_f, w_f = grid_hw
                fmap = flat.transpose(1, 2).contiguous().reshape(
                    1, flat.shape[-1], h_f, w_f
                )
                global_feature = torch.from_numpy(
                    np.ascontiguousarray(data["global_feature"].astype(np.float32, copy=False))
                ).to(device=device, dtype=torch.float32)
                bundle = DINOFeatureBundle(
                    flat=flat,
                    feature_map=fmap,
                    global_feature=global_feature,
                    grid_hw=grid_hw,
                    layer_flats=None,
                )
        except Exception:
            self.stats.misses += 1
            _RUNTIME["misses"] += 1
            return None
        self.stats.hits += 1
        _RUNTIME["hits"] += 1
        self.stats.load_seconds += time.perf_counter() - started
        return bundle

    def save(
        self,
        split: str,
        entry: Mapping[str, object],
        bundle: DINOFeatureBundle,
    ) -> None:
        if not self.can_write:
            return
        _RUNTIME["saves"] += 1
        started = time.perf_counter()
        _atomic_savez(
            str(self.path_for(split, entry)),
            signature=np.asarray(self.signature),
            sample_fingerprint_json=_json_array(depth_sample_fingerprint(entry)),
            flat=bundle.flat[0].detach().cpu().numpy().astype(np.float32, copy=False),
            global_feature=bundle.global_feature.detach().cpu().numpy().astype(np.float32, copy=False),
            grid_hw=np.asarray(bundle.grid_hw, dtype=np.int32),
        )
        self.stats.writes += 1
        self.stats.save_seconds += time.perf_counter() - started


def _entry_from_bundle(
    base_entry: Mapping[str, object],
    bundle: DINOFeatureBundle,
    *,
    state: DepthEncodingState,
    global_mask: np.ndarray,
    part_masks: Sequence[np.ndarray],
    cache_hit: bool,
) -> dict:
    return {
        "dino": bundle,
        "clip": None,
        "global_mask": np.asarray(global_mask, dtype=bool),
        "part_masks": [np.asarray(mask, dtype=bool) for mask in part_masks],
        "file_name": str(base_entry["file_name"]),
        "defect_type": str(base_entry["defect_type"]),
        "label": int(base_entry["label"]),
        "depth_state_signature": state.signature(),
        "depth_feature_cache_hit": bool(cache_hit),
    }


def materialize_depth_entries(
    base_entries: Sequence[Mapping[str, object]],
    masks: Sequence[Tuple[np.ndarray, Sequence[np.ndarray]]],
    *,
    split: str,
    state: DepthEncodingState,
    cache: DepthDINOFeatureCache,
    device: str,
    builder_factory: Callable[[], DepthBuilderGeometry],
    timing: TimingBook,
    builder: Optional[DepthBuilderGeometry] = None,
) -> Tuple[List[dict], Optional[DepthBuilderGeometry]]:
    _RUNTIME["materialize_calls"] += 1
    if len(base_entries) != len(masks):
        raise ValueError("base_entries and masks must have equal length")
    output: List[dict] = []
    for base_entry, (global_mask, part_masks) in zip(base_entries, masks):
        with timing.measure(f"{split}_depth_feature_cache_load"):
            bundle = cache.load(split, base_entry, device=torch.device(device))
        hit = bundle is not None
        if bundle is None:
            if cache.mode == "readonly":
                raise RuntimeError(
                    "Depth-DINO feature cache is readonly but a sample is missing. "
                    "Use --depth-cache-mode readwrite once for this support state."
                )
            if builder is None:
                builder = builder_factory()
            with timing.measure(f"{split}_depth_dino_build"):
                built = builder.build(
                    base_entry,
                    state=state,
                    global_mask=np.asarray(global_mask, dtype=bool),
                    part_masks=part_masks,
                )
            bundle = built["dino"]
            with timing.measure(f"{split}_depth_feature_cache_save"):
                cache.save(split, base_entry, bundle)
        output.append(
            _entry_from_bundle(
                base_entry,
                bundle,
                state=state,
                global_mask=np.asarray(global_mask, dtype=bool),
                part_masks=part_masks,
                cache_hit=hit,
            )
        )
    return output, builder
