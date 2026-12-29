"""MVTec 3D-AD raw RGB/organized-XYZ adapter (First-K seed-42 protocol)."""
from __future__ import annotations

from pathlib import Path

from .base import DatasetBase, Sample

CATEGORIES = (
    "bagel", "cable_gland", "carrot", "cookie", "dowel",
    "foam", "peach", "potato", "rope", "tire",
)
RGB_SUFFIXES = {".png", ".jpg", ".jpeg"}
XYZ_SUFFIXES = (".tiff", ".tif", ".npy")


class MVTec3D(DatasetBase):
    """Read the public MVTec 3D-AD directory without modifying source data.

    Expected layout per category:
      train/good/{rgb,xyz}/...
      test/<defect>/{rgb,xyz}/...
      test/<defect>/gt/<image-stem>.png

    Geometry files are paired by stem. First-K support selection follows the
    sorted RGB filename order used by the frozen release protocol.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)

    def _category_root(self, category: str) -> Path:
        if category not in CATEGORIES:
            raise ValueError(f"Unknown MVTec 3D-AD category: {category}")
        path = self.root / category
        if not path.is_dir():
            raise FileNotFoundError(f"Missing category directory: {path}")
        return path

    @staticmethod
    def _geometry_path(rgb_path: Path) -> Path:
        geometry_dir = rgb_path.parent.parent / "xyz"
        for suffix in XYZ_SUFFIXES:
            candidate = geometry_dir / (rgb_path.stem + suffix)
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(
            f"No paired XYZ file for {rgb_path}; searched "
            + ", ".join(str(geometry_dir / (rgb_path.stem + s)) for s in XYZ_SUFFIXES)
        )

    def _read_split(self, category: str, split: str) -> list[Sample]:
        category_root = self._category_root(category)
        split_root = category_root / split
        if not split_root.is_dir():
            raise FileNotFoundError(f"Missing split directory: {split_root}")
        if split == "train":
            defect_dirs = [split_root / "good"]
        elif split == "test":
            defect_dirs = sorted(p for p in split_root.iterdir() if p.is_dir())
        else:
            raise ValueError(f"Unsupported split: {split}")

        rows: list[Sample] = []
        seen: set[str] = set()
        for defect_dir in defect_dirs:
            defect = defect_dir.name
            rgb_dir = defect_dir / "rgb"
            if not rgb_dir.is_dir():
                if split == "test":
                    continue
                raise FileNotFoundError(f"Missing RGB directory: {rgb_dir}")
            rgb_files = sorted(
                p for p in rgb_dir.iterdir()
                if p.is_file() and p.suffix.lower() in RGB_SUFFIXES
            )
            for rgb in rgb_files:
                geometry = self._geometry_path(rgb)
                image_id = f"{category}/{split}/{defect}/{rgb.name}"
                if image_id in seen:
                    raise RuntimeError(f"Duplicate dataset sample: {image_id}")
                seen.add(image_id)
                rows.append(Sample(
                    image_id=image_id,
                    category=category,
                    split=split,
                    defect_type=defect,
                    rgb=rgb.resolve(),
                    geometry=geometry,
                    label=0 if defect == "good" else 1,
                ))
        if not rows:
            raise RuntimeError(f"No aligned RGB/XYZ samples in {category}/{split}")
        return rows

    def support(self, category: str, shot: int) -> list[Sample]:
        if type(shot) is not int or shot not in (1, 2, 4):
            raise ValueError("shot must be one of 1, 2, or 4")
        rows = self._read_split(category, "train")
        if len(rows) < shot:
            raise RuntimeError(
                f"Insufficient normal support images for {category}: "
                f"requested {shot}, found {len(rows)}"
            )
        selected = rows[:shot]
        if any(row.label != 0 or row.defect_type != "good" for row in selected):
            raise RuntimeError("First-K support set contains a non-normal sample")
        return selected

    def query(self, category: str) -> list[Sample]:
        return self._read_split(category, "test")
