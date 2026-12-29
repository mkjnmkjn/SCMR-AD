"""Original MVTec 3D-AD native-resolution GT provider."""

from pathlib import Path

from ...datasets import DatasetRegistry


class MVTec3DEvaluationProvider:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.dataset = DatasetRegistry.create("mvtec3d", self.root)

    def query(self, category: str):
        return self.dataset.query(category)

    def ground_truth_path(self, sample) -> Path:
        # Preserve the original MVTec GT location convention.
        return (
            sample.rgb.parent.parent
            / "gt"
            / (sample.rgb.stem + ".png")
        )
