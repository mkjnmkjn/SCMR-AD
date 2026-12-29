"""Geometry B4 encoder using the standalone content-addressed cache."""
from __future__ import annotations
import torch
from .cache import FrozenGridFeatureCache
from .dinov2 import FrozenB4Extractor
from .config import MODEL, WIDTH

# Retained only as a cache-key compatibility token. No import or inheritance
# from v166g44front.dino_cache occurs in this module.
LEGACY_CACHE_IMPLEMENTATION_SHA256 = "9b03c55e6a579a4e1ed668d186f4174d54825867b6d9d9323eaafba004bb665e"


class GeometryGridB4V2(FrozenGridFeatureCache):
    def __init__(self, cache_root, cache_mode, *, device: str,
                 representation_seed: int, model_type: str,
                 layer_offset: int, grid_size: int, patch_size: int = 14):
        if (model_type, int(layer_offset), int(grid_size), int(patch_size)) != (MODEL, 4, 40, 14):
            raise ValueError("Geometry B4 expects ViT-B/14 Block 9, 40x40 grid and 560x560 input")
        super().__init__(
            cache_root, cache_mode,
            device=device,
            representation_seed=representation_seed,
            model_type=model_type,
            layer_offset=layer_offset,
            grid_size=grid_size,
            patch_size=patch_size,
            expected_dim=WIDTH,
            implementation={"dino_cache.py": LEGACY_CACHE_IMPLEMENTATION_SHA256},
            layer_study={"version": "g521_layer_screen_v1", "layer_offsets_actual": [4]},
        )

    def _get_model(self):
        if self.model is None:
            if self.mode == "readonly":
                raise RuntimeError("DINO feature cache miss in readonly mode")
            devices = [torch.device(self.device).index or 0] if self.device.startswith("cuda") else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(self.seed)
                model = FrozenB4Extractor(
                    role="geometry",
                    model_type=self.model_type,
                    patch_size=self.patch_size,
                    layer_offsets=(self.layer_offset,),
                ).to(self.device)
                model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            self.model = model
        return self.model

    def summary(self):
        out = super().summary()
        out["layer_offsets_actual"] = [4]
        return out
