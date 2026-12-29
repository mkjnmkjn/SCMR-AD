"""SCMR-AD-owned streamed materialization for base and depth entries.

The cache payloads and call order preserve the accepted V166G1/G2 contracts;
all runtime classes and numerical builders are SCMR-AD-owned.
"""
from __future__ import annotations
import gc
import logging
from dataclasses import dataclass
from typing import List, Mapping, Optional, Sequence, Tuple
import numpy as np
import torch
from .dataset import MVTec3DMultimodalDataset
from .base_cache import MultimodalBaseCache
from .depth_cache import DepthDINOFeatureCache, _entry_from_bundle
from .plane import DepthEncodingState
from ..backbone.feature_types import DINOFeatureBundle

logger = logging.getLogger("SCMR-AD-DataBridge")
_RUNTIME = {"base_calls": 0, "base_samples": 0, "depth_calls": 0, "depth_samples": 0}

def runtime_stats():
    return dict(_RUNTIME)

def reset_runtime_stats():
    for key in _RUNTIME: _RUNTIME[key] = 0

@dataclass
class BaseMaterializationResult:
    entries: List[dict]
    hits: int
    misses: int

def compact_entry(entry):
    b = entry.get("dino")
    if b is not None:
        flat = b.flat.detach().float().cpu().contiguous()
        h, w = b.grid_hw
        entry["dino"] = DINOFeatureBundle(
            flat=flat,
            feature_map=flat.transpose(1, 2).reshape(1, flat.shape[-1], h, w),
            global_feature=b.global_feature.detach().float().cpu().contiguous(),
            grid_hw=(h, w),
            layer_flats=None,
        )
    return entry

def compact_tests(entries):
    for entry in entries:
        compact_entry(entry)

def release_memory(device=None):
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        import ctypes
        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError):
        pass

def materialize_base_entries(dataset: MVTec3DMultimodalDataset, *, split: str,
                             indices: Sequence[int], runtime, cache: MultimodalBaseCache,
                             device: str, timing):
    _RUNTIME["base_calls"] += 1
    entries: List[dict] = []
    hits = misses = 0
    for position, index in enumerate(indices):
        info = dataset.info(int(index))
        with timing.measure(f"{split}_base_cache_load"):
            entry = cache.load(split, info, device=torch.device(device))
        if entry is not None:
            hits += 1
            entries.append(entry)
            continue
        misses += 1
        if cache.mode == "readonly":
            raise RuntimeError(
                f"Base cache is readonly but {split}/{info['defect_type']}/{info['file_name']} is missing. "
                "Run prepare_v16_6g1_cache.py first or use --base-cache-mode readwrite."
            )
        if runtime is None:
            raise RuntimeError("A base runtime is required to build missing entries")
        sample = dataset.load(int(index))
        with timing.measure(f"{split}_base_entry_build"):
            entry = runtime.build_entry(sample)
        with timing.measure(f"{split}_base_cache_save"):
            cache.save(split, info, entry)
        entries.append(entry)
        _RUNTIME["base_samples"] += 1
        quality = entry["geometry"].quality
        logger.info(
            "  [BASE %s %03d/%03d] %-16s depth_ok=%s fg=%.3f grid=%d parts=%d plane_inlier=%.3f",
            split, position + 1, len(indices), entry["file_name"],
            entry["depth_foreground_valid"], float(quality.get("foreground_ratio", 0.0)),
            int(quality.get("foreground_grid_count", 0)), len(entry["depth_part_masks"]),
            float(quality.get("plane_inlier_ratio", 0.0)),
        )
    return BaseMaterializationResult(entries=entries, hits=hits, misses=misses)

def materialize_depth_entries(base_entries: Sequence[Mapping[str, object]],
                              masks: Sequence[Tuple[np.ndarray, Sequence[np.ndarray]]], *,
                              split: str, state: DepthEncodingState,
                              cache: DepthDINOFeatureCache, device: str,
                              builder_factory, timing, builder=None):
    _RUNTIME["depth_calls"] += 1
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
                    base_entry, state=state,
                    global_mask=np.asarray(global_mask, dtype=bool),
                    part_masks=part_masks,
                )
            bundle = built["dino"]
            with timing.measure(f"{split}_depth_feature_cache_save"):
                cache.save(split, base_entry, bundle)
            _RUNTIME["depth_samples"] += 1
        output.append(_entry_from_bundle(
            base_entry, bundle, state=state,
            global_mask=np.asarray(global_mask, dtype=bool),
            part_masks=part_masks, cache_hit=hit,
        ))
    return output, builder
