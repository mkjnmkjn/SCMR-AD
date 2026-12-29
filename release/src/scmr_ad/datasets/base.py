"""Small dataset contracts used by the standalone SCMR-AD release runner."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sample:
    image_id: str
    category: str
    split: str
    defect_type: str
    rgb: Path
    geometry: Path
    label: int


class DatasetBase:
    def support(self, category: str, shot: int) -> list[Sample]:
        raise NotImplementedError

    def query(self, category: str) -> list[Sample]:
        raise NotImplementedError
