"""Evaluation-only dataset access, separated from detector inputs."""

from pathlib import Path
from typing import Protocol


class EvaluationProvider(Protocol):
    def query(self, category: str):
        ...

    def ground_truth_path(self, sample) -> Path:
        ...
