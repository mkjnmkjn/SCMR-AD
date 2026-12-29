"""Local RGB frontend contracts; values preserve the V16.5-R1 no-SAM path."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple

@dataclass(frozen=True)
class RGBProfileSpec:
    image_size: int = 448
    layer_offsets: Tuple[int, ...] = (4,)
    use_crops: bool = False
    crop_image_size: int = 224
    part_scheme: str = "cluster"
    soft_slot_topk: int = 1
    requires_clip: bool = False
    scoring_mode: str = "fast"
    final_branch: str = "dino_component_score"

RGB_PROFILE_SPECS: Dict[str, RGBProfileSpec] = {
    "f1_r6_fast_cached": RGBProfileSpec(),
}

@dataclass
class ExactRGBEntries:
    train_entries: List[dict]
    test_entries: List[dict]
    timing: Dict[str, object]
    cache_signature: str
    cache_signature_payload: Mapping[str, object]
    train_cache_hits: int
    train_cache_misses: int
    test_cache_hits: int
    test_cache_misses: int
    support_seed: int
    representation_seed: int
    sam_points_per_batch: int
    staged_dino_hits: int
    staged_dino_misses: int
