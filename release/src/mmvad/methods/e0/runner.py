from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import sys

SUPPORTED_CATEGORIES = (
    "bagel", "cable_gland", "carrot", "cookie", "dowel",
    "foam", "peach", "potato", "rope", "tire",
)
SUPPORTED_SHOTS = (1, 2, 4)
PROTOCOL = "G521_FEWSHOT_V2_CANONICAL_BLOCK_V2"


@dataclass(frozen=True)
class E0BaselineRequest:
    """Request for the frozen M2-N First-K E0 baseline stage.

    This is an execution boundary around the audited historical implementation,
    not a rewritten E0 inference algorithm.
    """
    project_root: Path
    package_root: Path
    category: str
    shots: Tuple[int, ...] = (1, 2, 4)
    internal_seed: int = 42
    protocol: str = PROTOCOL

    def __post_init__(self):
        object.__setattr__(self, "project_root", Path(self.project_root).expanduser().resolve())
        object.__setattr__(self, "package_root", Path(self.package_root).expanduser().resolve())
        object.__setattr__(self, "shots", tuple(int(x) for x in self.shots))
        if not self.project_root.is_dir():
            raise ValueError(f"project_root does not exist: {self.project_root}")
        if not self.package_root.is_dir():
            raise ValueError(f"package_root does not exist: {self.package_root}")
        if self.category not in SUPPORTED_CATEGORIES:
            raise ValueError(f"unsupported MVTec-3D category: {self.category}")
        if not self.shots or len(set(self.shots)) != len(self.shots):
            raise ValueError("shots must be nonempty and unique")
        if any(x not in SUPPORTED_SHOTS for x in self.shots):
            raise ValueError(f"First-K protocol supports shots {SUPPORTED_SHOTS}")
        if self.internal_seed != 42:
            raise ValueError("M2-N First-K internal seed namespace is fixed at 42")
        if self.protocol != PROTOCOL:
            raise ValueError(f"unsupported protocol: {self.protocol}")

    @property
    def firstk_root(self) -> Path:
        return self.project_root / "results/g521_paired_memory_v2/reports/m2n_cmds_firstk_v1"

    @property
    def shadow_root(self) -> Path:
        return self.firstk_root / "shadow_project"

    @property
    def shadow_results(self) -> Path:
        return self.shadow_root / "results/g521_paired_memory_v2"

    @property
    def view_manifest(self) -> Path:
        return self.firstk_root / "dataset_view/M2N_VIEW_MANIFEST.json"

    @property
    def capture_receipt(self) -> Path:
        return (self.shadow_results / "reports/m0_recapture_v1/raw" /
                f"g521_single_k5_seed42_{self.category}" / "M2N_CAPTURE_PASS.json")

    @property
    def audit_receipt(self) -> Path:
        return (self.shadow_results / "reports/m0_recapture_v1/audit" /
                f"{self.category}_seed42/M0_MASK_PARITY_AND_GT_AUDIT_PASS.json")

    @property
    def output_dirs(self) -> Tuple[Path, ...]:
        return tuple(self.shadow_results / "fewshot_v2" / f"{shot}shot" /
                     f"{self.category}_seed42" for shot in self.shots)


@dataclass(frozen=True)
class E0BaselinePlan:
    argv: Tuple[str, ...]
    cwd: Path
    prerequisites: Tuple[Path, ...]
    output_dirs: Tuple[Path, ...]
    identity: str

    def missing_prerequisites(self) -> Tuple[Path, ...]:
        return tuple(p for p in self.prerequisites if not p.is_file())


def build_e0_baseline_plan(request: E0BaselineRequest, python_executable: str | None = None) -> E0BaselinePlan:
    """Build a plan only. This function never starts inference or writes files."""
    bridge = request.package_root / "scripts/mmvad_legacy.py"
    if not bridge.is_file():
        raise FileNotFoundError(f"legacy bridge missing: {bridge}")
    py = python_executable or sys.executable
    argv = (
        py, "-B", str(bridge),
        "--project-root", str(request.project_root),
        "m2n", "baseline",
        "--project", str(request.project_root),
        "--category", request.category,
        "--shots", *(str(x) for x in request.shots),
    )
    return E0BaselinePlan(
        argv=tuple(argv),
        cwd=request.project_root,
        prerequisites=(request.view_manifest, request.capture_receipt, request.audit_receipt),
        output_dirs=request.output_dirs,
        identity=f"E0_FIRSTK_SHADOW:{request.category}:seed{request.internal_seed}:shots{','.join(map(str, request.shots))}",
    )
