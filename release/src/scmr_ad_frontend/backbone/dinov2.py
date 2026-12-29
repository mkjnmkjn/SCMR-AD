"""Frozen DINO token extraction, migrated from the locked V165R21 implementation.
The SCMR-AD-owned DINOFeatureBundle DTO preserves the frozen cache/consumer contract.
A B4 forward must really return normalized block 9 tokens; no final-layer fallback.
"""
from __future__ import annotations
import logging, os
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from .feature_types import DINOFeatureBundle
from .config import MODEL, OFFSETS, PATCH, WIDTH
logger = logging.getLogger("SCMR-B4-DINO")
ROLES = ("base_roi", "rgb", "legacy_depth", "rotation_rgb", "geometry")
_STATS = {role: {"models": 0, "forwards": 0} for role in ROLES}

def runtime_stats():
    return {role: dict(counts) for role, counts in _STATS.items()}

class FrozenB4Extractor(nn.Module):
    def __init__(self, model_type=MODEL, patch_size=PATCH, layer_offsets=OFFSETS, *, role):
        super().__init__()
        if model_type != MODEL or int(patch_size) != PATCH or tuple(layer_offsets) != OFFSETS or role not in ROLES:
            raise ValueError("Only the frozen B4 contract is accepted")
        self.model_type = MODEL
        self.patch_size = PATCH
        self.layer_offsets = OFFSETS
        self.role = role
        repo = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main")
        if not os.path.isdir(repo):
            raise RuntimeError("Missing verified local DINOv2 Hub repository")
        self.backbone = torch.hub.load(repo, self.model_type, source="local")
        self.backbone.eval()
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        if len(getattr(self.backbone, "blocks", ())) != 12 or not hasattr(self.backbone, "get_intermediate_layers"):
            raise RuntimeError("Expected a 12-block ViT-B/14 with intermediate-layer API")
        _STATS[role]["models"] += 1

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    def _grid(self, x: torch.Tensor, n_tokens: int) -> Tuple[int, int]:
        h = int(x.shape[-2]) // self.patch_size
        w = int(x.shape[-1]) // self.patch_size
        if h * w == n_tokens:
            return h, w
        side = int(round(float(n_tokens) ** 0.5))
        if side * side == n_tokens:
            return side, side
        raise RuntimeError(
            f"Cannot infer DINO patch grid for input={tuple(x.shape[-2:])}, tokens={n_tokens}"
        )

    def _absolute_layer_indices(self) -> List[int]:
        blocks = getattr(self.backbone, "blocks", None)
        depth = len(blocks) if blocks is not None else max(self.layer_offsets)
        indices = [max(0, depth - offset) for offset in self.layer_offsets]
        return sorted(set(indices))

    def _selected_layers(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        indices = self._absolute_layer_indices()
        if indices != [8]:
            raise RuntimeError("Expected zero-based transformer block index 8")
        if x.device.type == "cuda":
            from ..accelerated import block9_patch_tokens
            layers = [block9_patch_tokens(self.backbone, x)]
        else:
            layers = self.backbone.get_intermediate_layers(
                x, n=indices, reshape=False, return_class_token=False, norm=True,
            )
        if not isinstance(layers, (tuple, list)):
            layers = [layers]
        if len(layers) != 1 or layers[0].ndim != 3 or layers[0].shape[-1] != WIDTH:
            raise RuntimeError("Unexpected B4 patch token output")
        _STATS[self.role]["forwards"] += 1
        return {"o4": layers[0]}

    def _bundle_from_tensor(self, x: torch.Tensor) -> DINOFeatureBundle:
        with torch.no_grad():
            layer_dict = self._selected_layers(x)
            normalized = {
                key: F.normalize(value.float(), dim=-1) for key, value in layer_dict.items()
            }
            fused = F.normalize(torch.stack(list(normalized.values()), dim=0).mean(dim=0), dim=-1)
            batch, n, c = fused.shape
            h_f, w_f = self._grid(x, n)
            fmap = fused.transpose(1, 2).contiguous().view(batch, c, h_f, w_f)
            global_feature = F.normalize(fused.mean(dim=1), dim=-1)
            if batch == 1:
                global_feature = global_feature.squeeze(0)
        return DINOFeatureBundle(
            flat=fused.contiguous(),
            feature_map=fmap.contiguous(),
            global_feature=global_feature.contiguous(),
            grid_hw=(h_f, w_f),
            layer_flats={key: value.contiguous() for key, value in normalized.items()},
        )

    def forward(self, rgb_tensor: torch.Tensor) -> DINOFeatureBundle:
        if rgb_tensor.ndim == 3:
            rgb_tensor = rgb_tensor.unsqueeze(0)
        x = rgb_tensor.to(self.device, non_blocking=True)
        return self._bundle_from_tensor(x)


def make_rotation_encoder(device: str, seed: int, model_type: str):
    if model_type != MODEL:
        raise ValueError("Expected ViT-B/14")
    devices = [torch.device(device).index or 0] if str(device).startswith('cuda') else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        m = FrozenB4Extractor(role="rotation_rgb").to(device)
        m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m
