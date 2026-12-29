"""Registry for dataset-specific evaluation providers."""

from pathlib import Path
from typing import Callable

from .base import EvaluationProvider
from .mvtec3d import MVTec3DEvaluationProvider


class EvaluationProviderRegistry:
    _factories: dict[str, Callable] = {}

    @classmethod
    def register(cls, name, factory, *, replace=False):
        key = str(name).strip().lower()

        if not key:
            raise ValueError("Evaluation provider name cannot be empty")
        if not callable(factory):
            raise TypeError("Evaluation provider factory must be callable")
        if key in cls._factories and not replace:
            raise ValueError(f"Evaluation provider already registered: {key}")

        cls._factories[key] = factory

    @classmethod
    def create(cls, name: str, root: str | Path) -> EvaluationProvider:
        key = str(name).strip().lower()

        if key not in cls._factories:
            raise ValueError(
                f"Unknown evaluation provider: {key}; "
                f"available={cls.available()}"
            )

        path = Path(root).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(path)

        return cls._factories[key](path)

    @classmethod
    def available(cls):
        return tuple(sorted(cls._factories))


EvaluationProviderRegistry.register(
    "mvtec3d", MVTec3DEvaluationProvider
)
