"""Standalone, content-addressed DINO feature cache.

The canonical payload, key derivation, checksum, and NPZ payload schema match
the locked G44 cache. This module no longer subclasses or imports that cache.
"""
from __future__ import annotations
import gc
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def canonical(value):
    return json.dumps(safe(value), sort_keys=True, ensure_ascii=True,
                      separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_sha(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256((str(a.dtype) + str(a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def save_npz(path, **arrays):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(p)


class FrozenGridFeatureCache:
    """Content-addressed cache for a frozen DINO grid encoder."""

    def __init__(self, cache_root, cache_mode, *, device: str,
                 representation_seed: int, model_type: str,
                 layer_offset: int, grid_size: int, patch_size: int,
                 expected_dim: int, implementation: dict,
                 layer_study: dict | None = None):
        self.root = Path(cache_root)
        self.mode = str(cache_mode)
        if self.mode not in ("readwrite", "readonly"):
            raise ValueError("cache_mode must be readwrite/readonly")
        self.device = str(device)
        self.seed = int(representation_seed)
        self.model_type = str(model_type)
        self.layer_offset = int(layer_offset)
        self.grid_size = int(grid_size)
        self.patch_size = int(patch_size)
        self.input_size = self.grid_size * self.patch_size
        self.expected_dim = int(expected_dim)
        self.implementation = dict(implementation)
        self.layer_study = dict(layer_study or {})
        self.model = None
        self.hits = self.writes = self.forwards = 0

    def _get_model(self):
        raise NotImplementedError

    def _tensor(self, image: np.ndarray):
        import torch
        import torch.nn.functional as F
        a = np.asarray(image, np.float32)
        if a.ndim != 3 or a.shape[-1] != 3:
            raise ValueError(f"Expected HxWx3 float image, got {a.shape}")
        if not np.isfinite(a).all():
            raise ValueError("Non-finite DINO input")
        x = torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).unsqueeze(0)
        if tuple(a.shape[:2]) != (self.input_size, self.input_size):
            x = F.interpolate(x, size=(self.input_size, self.input_size),
                              mode="bicubic", align_corners=False)
        mean = torch.tensor([.485, .456, .406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([.229, .224, .225], dtype=torch.float32).view(1, 3, 1, 1)
        return ((x - mean) / std).squeeze(0).contiguous()

    def encode(self, image: np.ndarray, *, branch: str, meta: dict) -> np.ndarray:
        meta = dict(meta)
        if self.layer_study:
            meta["layer_study"] = dict(self.layer_study)
        payload = {
            "format": "g44_front_dino_grid_v1",
            "branch": str(branch),
            "runtime": {
                "model_type": self.model_type,
                "layer_offset": self.layer_offset,
                "grid_size": self.grid_size,
                "patch_size": self.patch_size,
                "input_size": self.input_size,
                "representation_seed": self.seed,
            },
            "implementation": self.implementation,
            "input_sha256": array_sha(np.asarray(image, np.float32)),
            **meta,
        }
        key = digest(payload)
        path = self.root / key[:2] / (key + ".npz")
        if path.is_file():
            with np.load(path, allow_pickle=False) as z:
                if str(z["payload_json"].item()) != canonical(payload):
                    raise ValueError("DINO cache payload mismatch")
                flat = z["flat"].astype(np.float32)
                if array_sha(flat) != str(z["feature_sha256"].item()):
                    raise ValueError("DINO cache checksum mismatch")
            self.hits += 1
        else:
            if self.mode == "readonly":
                raise RuntimeError(f"DINO feature cache miss: {branch}/{meta}")
            import torch
            model = self._get_model()
            tensor = self._tensor(image)
            with torch.inference_mode():
                bundle = model(tensor)
                flat = bundle.flat[0].detach().float().cpu().numpy().astype(np.float32, copy=False)
            del bundle, tensor
            self.forwards += 1
            save_npz(
                path,
                flat=flat,
                payload_json=np.asarray(canonical(payload)),
                feature_sha256=np.asarray(array_sha(flat)),
            )
            self.writes += 1
        expected = (self.grid_size * self.grid_size, self.expected_dim)
        if flat.shape != expected or not np.isfinite(flat).all():
            raise ValueError(f"Expected DINO flat {expected}, got {flat.shape}")
        return flat

    def summary(self):
        return {
            "hits": self.hits,
            "writes": self.writes,
            "forwards": self.forwards,
            "grid_size": self.grid_size,
            "input_size": self.input_size,
            "model_type": self.model_type,
            "layer_offset": self.layer_offset,
            "representation_seed": self.seed,
        }

    def release(self):
        self.model = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
