"""Local SCMR-AD data/config contracts copied from the locked G52 bridge.

This module deliberately contains only the small contracts consumed by the
active frontend.  It does not import the historical v166g52.data aggregator.
Numerical payloads and historical cache fingerprints are preserved.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import DefaultDict, Dict, Iterator, List, Mapping, Sequence

import torch

from ..historical_fingerprints import historical_cache_fingerprints


@dataclass(frozen=True)
class ProfileSpecV166G3:
    use_rgb: bool
    use_depth_component: bool
    use_depth_global: bool
    depth_mask_source: str
    description: str


PROFILE_SPECS_V166G33SAP: Dict[str, ProfileSpecV166G3] = {
    "m0_depth_component": ProfileSpecV166G3(
        False, True, False, "sam_exact", "Strict G2 Depth Component control"
    ),
    "m1_depth_global": ProfileSpecV166G3(
        False, False, True, "sam_exact", "True all-foreground Depth-DINO global NN"
    ),
    "m2_depth_hybrid_mean": ProfileSpecV166G3(
        False, True, True, "sam_exact", "Independently calibrated Component + Global mean"
    ),
    "m3_rgb_depth_component_mean": ProfileSpecV166G3(
        True, True, False, "sam_exact", "Strict G2 RGB + Depth Component control"
    ),
    "m4_rgb_depth_global_mean": ProfileSpecV166G3(
        True, False, True, "sam_exact", "RGB + true Depth Global fixed mean"
    ),
    "m5_rgb_depth_hybrid_mean": ProfileSpecV166G3(
        True, True, True, "sam_exact", "Hierarchical RGB + (Component+Global)/2 fixed mean"
    ),
}


@dataclass(frozen=True)
class FusionSpecV166G3:
    required_branches: tuple[str, ...]
    rule: str


FUSION_SPECS_V166G3: Dict[str, FusionSpecV166G3] = {
    "m0_depth_component": FusionSpecV166G3(("depth_component_score",), "single"),
    "m1_depth_global": FusionSpecV166G3(("depth_global_score",), "single"),
    "m2_depth_hybrid_mean": FusionSpecV166G3(
        ("depth_component_score", "depth_global_score"), "mean"
    ),
    "m3_rgb_depth_component_mean": FusionSpecV166G3(
        ("rgb_score", "depth_component_score"), "mean"
    ),
    "m4_rgb_depth_global_mean": FusionSpecV166G3(
        ("rgb_score", "depth_global_score"), "mean"
    ),
    "m5_rgb_depth_hybrid_mean": FusionSpecV166G3(
        ("rgb_score", "depth_component_score", "depth_global_score"),
        "rgb_depth_hierarchical_mean",
    ),
}


@dataclass
class TimingBook:
    totals: DefaultDict[str, float] = field(default_factory=lambda: defaultdict(float))
    counts: DefaultDict[str, int] = field(default_factory=lambda: defaultdict(int))
    samples: DefaultDict[str, List[float]] = field(default_factory=lambda: defaultdict(list))

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - started
            self.totals[str(name)] += elapsed
            self.counts[str(name)] += 1
            self.samples[str(name)].append(elapsed)

    def add(self, name: str, seconds: float, count: int = 1) -> None:
        self.totals[str(name)] += float(seconds)
        self.counts[str(name)] += int(count)
        self.samples[str(name)].append(float(seconds))

    def total(self, name: str) -> float:
        return float(self.totals.get(str(name), 0.0))

    def as_dict(self) -> Dict[str, Dict[str, float]]:
        output: Dict[str, Dict[str, float]] = {}
        for name in sorted(self.totals):
            count = max(int(self.counts[name]), 1)
            values = self.samples[name]
            output[name] = {
                "total_seconds": float(self.totals[name]),
                "count": float(self.counts[name]),
                "mean_seconds": float(self.totals[name]) / count,
                "max_seconds": float(max(values) if values else 0.0),
            }
        return output


def load_category_config(config_dir: str, category: str) -> Dict[str, object]:
    path = Path(config_dir) / f"{category}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing V16.6-G1 category config: {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    config.setdefault("category", category)
    config.setdefault("display_name", category.replace("_", " "))
    return config


def load_rgb_category_config(config_dir: str, category: str) -> Dict[str, object]:
    path = Path(config_dir) / f"{category}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing V16.5-R2.1 category config: {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    config.setdefault("category", category)
    config.setdefault("display_name", category.replace("_", " "))
    return config


def file_fingerprint(path: str) -> Dict[str, object]:
    value = Path(path).expanduser().resolve()
    if not value.is_file():
        return {"path": str(value), "missing": True}
    stat = value.stat()
    return {
        "path": str(value),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def base_cache_signature(
    *,
    category: str,
    config_path: str,
    image_size: int,
    dino_model: str,
    layer_offsets: Sequence[int],
    representation_seed: int,
    geometry_config: Mapping[str, object],
) -> dict:
    # Preserve the original V166G1 implementation fingerprints.  The function
    # is local, but the cache namespace remains byte-for-byte compatible.
    historical_impl = historical_cache_fingerprints("base")
    return {
        "version": "V16.6-G1-base-v1",
        "category": str(category),
        "category_config": file_fingerprint(config_path),
        "image_size": int(image_size),
        "dino_model": str(dino_model),
        "layer_offsets": [int(value) for value in layer_offsets],
        "representation_seed": int(representation_seed),
        "geometry_config": dict(geometry_config),
        "seed_agnostic": True,
        "implementation": {
            "base_builder": historical_impl["base_builder"],
            "loader": historical_impl["multimodal_loader"],
            "plane_geometry": historical_impl["plane_geometry"],
            "part_builder": historical_impl["part_builder"],
        },
        "torch_version": str(torch.__version__),
    }


def _entry_key(entry: Mapping[str, object]) -> tuple[str, str]:
    return str(entry["defect_type"]), str(entry["file_name"])


def _align_entries(
    reference_order: Sequence[Mapping[str, object]],
    candidates: Sequence[Mapping[str, object]],
    *,
    name: str,
) -> List[dict]:
    lookup = {_entry_key(entry): dict(entry) for entry in candidates}
    output: List[dict] = []
    missing: List[tuple[str, str]] = []
    for entry in reference_order:
        key = _entry_key(entry)
        if key not in lookup:
            missing.append(key)
        else:
            output.append(lookup[key])
    if missing:
        raise RuntimeError(f"Could not align {name}; missing {missing[:5]}")
    return output


def _depth_masks_from_base(base_entries: Sequence[Mapping[str, object]]) -> List[dict]:
    import numpy as np

    output: List[dict] = []
    for base in base_entries:
        if not bool(base["depth_foreground_valid"]):
            quality = base["geometry"].quality
            raise RuntimeError(
                f"Depth foreground failed for {_entry_key(base)}: {quality}. "
                "Use a SAM-mask profile for formal evaluation."
            )
        output.append(
            {
                "global_mask": np.asarray(base["depth_global_mask"], dtype=bool),
                "part_masks": [
                    np.asarray(mask, dtype=bool) for mask in base["depth_part_masks"]
                ],
            }
        )
    return output


def _sam_masks(exact_entries: Sequence[Mapping[str, object]]) -> List[dict]:
    import numpy as np

    return [
        {
            "global_mask": np.asarray(entry["global_mask"], dtype=bool),
            "part_masks": [
                np.asarray(mask, dtype=bool) for mask in entry["part_masks"]
            ],
        }
        for entry in exact_entries
    ]


def _support_files(entries: Sequence[Mapping[str, object]]) -> List[str]:
    return [str(entry.get("file_name", "")) for entry in entries]


def depth_cache_signature_v166g32(
    *,
    category: str,
    state,
    dino_model: str,
    layer_offsets: Sequence[int],
    image_size: int,
    depth_mask_source: str,
    segmenter_device: str,
    rgb_cache_signature: str | None,
) -> dict:
    # Local implementation of the frozen G2 signature, preserving the exact
    # historical implementation file fingerprints without importing v166g2.
    from .depth_cache import depth_cache_signature

    payload = depth_cache_signature(
        category=category,
        state=state,
        dino_model=dino_model,
        layer_offsets=layer_offsets,
        image_size=image_size,
    )
    return {
        **payload,
        "version": "V16.6-G3.2-depth-feature-v1",
        "depth_mask_source": str(depth_mask_source),
        "segmenter_device": str(segmenter_device),
        "rgb_cache_signature": None if rgb_cache_signature is None else str(rgb_cache_signature),
        "cache_provenance_policy": "mask_source_and_rgb_signature_bound",
    }
