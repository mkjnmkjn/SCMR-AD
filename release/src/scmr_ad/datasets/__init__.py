"""Dataset registry for public SCMR-AD experiments."""
from __future__ import annotations

from .base import DatasetBase, Sample
from .mvtec3d import MVTec3D, CATEGORIES as MVTEC3D_CATEGORIES


class DatasetRegistry:
    _factories = {"mvtec3d": MVTec3D}

    @classmethod
    def available(cls):
        return tuple(sorted(cls._factories))

    @classmethod
    def create(cls, name: str, root):
        key = str(name).strip().lower()
        if key not in cls._factories:
            raise ValueError(f"Unknown dataset: {key}; available={cls.available()}")
        return cls._factories[key](root)


__all__ = [
    "DatasetBase", "Sample", "DatasetRegistry", "MVTec3D",
    "MVTEC3D_CATEGORIES",
]
