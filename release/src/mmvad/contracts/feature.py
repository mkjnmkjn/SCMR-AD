from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
from .case import CaseIdentity

@dataclass(frozen=True)
class FeatureBundleRef:
    """Immutable reference to an existing feature bundle; does not load or mutate it."""
    case: CaseIdentity
    path: Path
    parent_bundle_sha256: str
    derived_subset_bundle_sha256: str
    support_files: Tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path))
        if len(self.parent_bundle_sha256) != 64 or len(self.derived_subset_bundle_sha256) != 64:
            raise ValueError("bundle SHA256 values must contain 64 hexadecimal characters")
        for value in (self.parent_bundle_sha256, self.derived_subset_bundle_sha256):
            try:
                int(value, 16)
            except ValueError as exc:
                raise ValueError("invalid SHA256 value") from exc
        if len(self.support_files) != self.case.shot:
            raise ValueError("support_files count must equal shot")
        if len(set(self.support_files)) != len(self.support_files):
            raise ValueError("support_files must be unique")
