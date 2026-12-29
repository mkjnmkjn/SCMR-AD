"""Explicit SCMR-AD data preparation API.

This replaces the eager v166g52.data aggregator and the frozen v166g1/v166g2
dataset/cache/materializer imports with SCMR-AD-owned exact implementations.
Historical file fingerprints are retained only to preserve accepted cache signatures.
"""
from __future__ import annotations

import logging

from .base_cache import MultimodalBaseCache
from .dataset import MVTec3DMultimodalDataset
from .depth_cache import DepthDINOFeatureCache

from .data_contracts import (
    FUSION_SPECS_V166G3,
    PROFILE_SPECS_V166G33SAP,
    TimingBook,
    _align_entries,
    _depth_masks_from_base,
    _sam_masks,
    _support_files,
    base_cache_signature,
    depth_cache_signature_v166g32,
    load_category_config,
    load_rgb_category_config,
)
from .materializers import materialize_base_entries, materialize_depth_entries

logger = logging.getLogger("G3.4-DataBridge")

__all__ = [
    "PROFILE_SPECS_V166G33SAP", "FUSION_SPECS_V166G3", "TimingBook",
    "load_category_config", "load_rgb_category_config",
    "MVTec3DMultimodalDataset", "base_cache_signature",
    "MultimodalBaseCache", "materialize_base_entries",
    "materialize_depth_entries", "_support_files", "_align_entries",
    "DepthDINOFeatureCache", "_sam_masks", "_depth_masks_from_base",
    "depth_cache_signature_v166g32", "logger",
]
