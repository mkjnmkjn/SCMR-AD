"""SCMR-AD-owned feature DTOs for the frozen DINO/geometry frontend.

Field names, ordering, tensor semantics and dataclass behavior match the
locked historical DTOs.  No numerical operation is performed here.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch

@dataclass
class DINOFeatureBundle:
    flat: torch.Tensor
    feature_map: torch.Tensor
    global_feature: torch.Tensor
    grid_hw: Tuple[int, int]
    layer_flats: Optional[Dict[str, torch.Tensor]] = None

@dataclass
class CropEnrichmentMetadata:
    num_windows: int
    num_crop_tokens: int
    num_covered_cells: int
    covered_cell_fraction: float
    windows: List[Tuple[int, int, int, int]]

@dataclass
class CLIPFeatureBundle:
    global_feature: torch.Tensor
    patch_features: torch.Tensor
    grid_hw: Tuple[int, int]


def to_cpu_dino(bundle: DINOFeatureBundle) -> DINOFeatureBundle:
    flat = bundle.flat.detach().float().cpu().contiguous()
    global_feature = bundle.global_feature.detach().float().cpu().contiguous()
    h_f, w_f = tuple(int(v) for v in bundle.grid_hw)
    fmap = flat.transpose(1, 2).contiguous().reshape(1, flat.shape[-1], h_f, w_f)
    return DINOFeatureBundle(
        flat=flat,
        feature_map=fmap,
        global_feature=global_feature,
        grid_hw=(h_f, w_f),
        layer_flats=None,
    )


def compact_dino_entry(entry: dict) -> dict:
    bundle = entry.get("dino")
    if bundle is not None:
        entry["dino"] = to_cpu_dino(bundle)
    return entry


def zero_crop_meta() -> CropEnrichmentMetadata:
    return CropEnrichmentMetadata(0, 0, 0, 0.0, [])


def zero_clip_meta() -> Dict[str, float]:
    return {
        "clip_crop_windows": 0,
        "clip_crop_tokens": 0,
        "clip_crop_covered_cells": 0,
        "clip_crop_covered_fraction": 0.0,
    }
