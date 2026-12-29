from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from .case import CaseIdentity

@dataclass(frozen=True)
class PredictionBundle:
    """Standardized prediction output. Pixel maps may be inherited from an upstream method."""
    case: CaseIdentity
    method: str
    image_ids: Tuple[str, ...]
    image_scores: np.ndarray
    pixel_maps: Optional[np.ndarray] = None
    pixel_map_source: Optional[str] = None
    pixel_map_sha256: Optional[str] = None

    def __post_init__(self):
        scores = np.asarray(self.image_scores, dtype=np.float64)
        object.__setattr__(self, "image_scores", scores)
        if scores.ndim != 1 or len(scores) != len(self.image_ids):
            raise ValueError("image_scores must be 1-D and align with image_ids")
        if len(set(self.image_ids)) != len(self.image_ids):
            raise ValueError("image_ids must be unique")
        if not np.all(np.isfinite(scores)):
            raise ValueError("image_scores must be finite")
        if self.pixel_maps is not None:
            maps = np.asarray(self.pixel_maps)
            object.__setattr__(self, "pixel_maps", maps)
            if maps.ndim != 3 or maps.shape[0] != len(self.image_ids):
                raise ValueError("pixel_maps must have shape [N,H,W] and align with image_ids")
            if self.pixel_map_source is None:
                raise ValueError("pixel_map_source is required when pixel_maps are supplied")
        elif self.pixel_map_source is not None and self.pixel_map_sha256 is None:
            raise ValueError("an inherited pixel map reference requires its SHA256")
