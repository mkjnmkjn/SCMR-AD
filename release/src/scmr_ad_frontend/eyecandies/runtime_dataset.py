from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import tifffile

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from scmr_ad_frontend.backbone.rgb_dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
)


class EyecandiesRuntimeDataset(Dataset):
    """
    Runtime adapter for the frozen SCMR-AD BaseRuntimeGeometry.

    RGB: official image_4, PIL RGB -> Resize -> Tensor -> ImageNet norm.
    XYZ: pre-materialized organized camera-coordinate float32 TIFF.
    """

    def __init__(
        self,
        view_root,
        category,
        split,
        *,
        image_size=448,
    ):
        self.view_root = Path(view_root).resolve()
        self.category = str(category)
        self.split = str(split)

        if self.split == "train":
            self.entries = self._discover_train()
        elif self.split == "test":
            self.entries = self._discover_test()
        else:
            raise ValueError(split)

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ])

        if not self.entries:
            raise RuntimeError("Empty Eyecandies runtime dataset")

        self._validate_identities()

    def _discover_train(self):
        folder = self.view_root / "train/good"
        entries = []

        for rgb in sorted((folder / "rgb").glob("*.png")):
            sid = rgb.stem
            xyz = folder / "xyz" / f"{sid}.tiff"

            entries.append({
                "file_name": f"{sid}.png",
                "defect_type": "good",
                "label": 0,
                "rgb_path": str(rgb.resolve()),
                "xyz_path": str(xyz.resolve()),
            })

        return entries

    def _discover_test(self):
        entries = []

        for defect in ("good", "anomaly"):
            folder = self.view_root / "test" / defect

            if not folder.exists():
                continue

            for rgb in sorted((folder / "rgb").glob("*.png")):
                sid = rgb.stem
                xyz = folder / "xyz" / f"{sid}.tiff"

                entries.append({
                    "file_name": f"{sid}.png",
                    "defect_type": defect,
                    "label": 0 if defect == "good" else 1,
                    "rgb_path": str(rgb.resolve()),
                    "xyz_path": str(xyz.resolve()),
                })

        return entries

    def _validate_identities(self):
        keys = [
            (e["defect_type"], e["file_name"])
            for e in self.entries
        ]

        if len(keys) != len(set(keys)):
            raise RuntimeError("Duplicate RGB/XYZ identities")

        for e in self.entries:
            if not Path(e["rgb_path"]).is_file():
                raise FileNotFoundError(e["rgb_path"])

            if not Path(e["xyz_path"]).is_file():
                raise FileNotFoundError(e["xyz_path"])

    def __len__(self):
        return len(self.entries)

    def info(self, index):
        return dict(self.entries[int(index)])

    def load(self, index):
        info = self.info(index)

        with Image.open(info["rgb_path"]) as source:
            image = source.convert("RGB")
            rgb_np = np.asarray(image, dtype=np.uint8).copy()
            rgb = self.transform(image)

        raw_pc = tifffile.imread(info["xyz_path"])

        if raw_pc.shape != (512, 512, 3):
            raise ValueError(
                f"Invalid XYZ shape: {info['xyz_path']}"
            )

        if raw_pc.dtype != np.float32:
            raise TypeError(
                f"Invalid XYZ dtype: {raw_pc.dtype}"
            )

        if not np.isfinite(raw_pc).all():
            raise ValueError(
                f"Non-finite XYZ: {info['xyz_path']}"
            )

        return {
            **info,
            "rgb": rgb,
            "rgb_np": rgb_np,
            "raw_pc": raw_pc,
        }

    def __getitem__(self, index):
        return self.load(index)
