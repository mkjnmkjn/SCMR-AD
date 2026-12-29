"""SCMR-AD-owned memory release and feature compaction helpers."""
from __future__ import annotations
import gc
import ctypes
from pathlib import Path
from .backbone.feature_types import DINOFeatureBundle

_STATS = {"release_calls": 0, "compact_calls": 0, "compact_tests_calls": 0}

def reset_runtime_stats():
    for k in _STATS: _STATS[k] = 0

def runtime_stats():
    return {**_STATS, "implementation": "scmr_ad_frontend.memory"}

def release_memory(device=None):
    _STATS["release_calls"] += 1
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    except ImportError:
        pass
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError):
        pass

def compact_entry(entry):
    _STATS["compact_calls"] += 1
    b = entry.get("dino")
    if b is not None:
        flat = b.flat.detach().float().cpu().contiguous()
        h, w = b.grid_hw
        entry["dino"] = DINOFeatureBundle(
            flat=flat,
            feature_map=flat.transpose(1, 2).reshape(1, flat.shape[-1], h, w),
            global_feature=b.global_feature.detach().float().cpu().contiguous(),
            grid_hw=(h, w), layer_flats=None,
        )
    return entry

def compact_tests(entries):
    _STATS["compact_tests_calls"] += 1
    for entry in entries: compact_entry(entry)

def current_rss_mib():
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:'): return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None
