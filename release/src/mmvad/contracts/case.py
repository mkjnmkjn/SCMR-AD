from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class CaseIdentity:
    dataset: str
    category: str
    seed: int
    shot: int
    protocol: str

    def __post_init__(self):
        if not self.dataset or not self.category or not self.protocol:
            raise ValueError("dataset, category and protocol must be non-empty")
        if self.seed < 0 or self.shot < 1:
            raise ValueError("seed must be >=0 and shot must be >=1")
