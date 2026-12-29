from __future__ import annotations

from pathlib import Path
import numpy as np
import yaml

from PIL import Image
import torch
from torchvision import transforms

from scmr_ad_frontend.backbone.rgb_dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
)


class EyecandiesDataset:
    """
    Independent Eyecandies dataset adapter.

    Original data is never modified.
    Each physical sample is identified by its numeric ID.
    """

    def __init__(
        self,
        root_dir,
        category,
        split,
        *,
        image_size=448,
        support_ids=None,
    ):
        self.root = Path(root_dir).resolve()
        self.category = str(category)
        self.split = str(split)

        if self.split not in ("train", "test_public"):
            raise ValueError(self.split)

        self.folder = (
            self.root / self.category / self.split / "data"
        )

        if not self.folder.is_dir():
            raise FileNotFoundError(self.folder)

        self.samples = self._discover()

        if support_ids is not None:
            allowed = set(map(str, support_ids))
            self.samples = [
                x for x in self.samples
                if x["sample_id"] in allowed
            ]

            if {x["sample_id"] for x in self.samples} != allowed:
                raise RuntimeError("Support ID mismatch")

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ])

    def _discover(self):
        samples = []

        for rgb in sorted(self.folder.glob("*_image_0.png")):
            sid = rgb.name.replace("_image_0.png", "")

            depth = self.folder / f"{sid}_depth.png"
            normal = self.folder / f"{sid}_normals.png"
            pose = self.folder / f"{sid}_pose.txt"
            info = self.folder / f"{sid}_info_depth.yaml"
            metadata = self.folder / f"{sid}_metadata.yaml"

            required = [depth, normal, pose, info, metadata]

            missing = [str(p) for p in required if not p.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{sid}: missing files: {missing}"
                )

            with metadata.open(encoding="utf-8") as f:
                meta = yaml.safe_load(f)

            label = int(meta["anomalous"])

            if label not in (0, 1):
                raise ValueError(f"Invalid label: {sid}")

            if self.split == "train" and label != 0:
                raise RuntimeError(
                    f"Training support must be normal: {sid}"
                )

            samples.append({
                "sample_id": sid,
                "file_name": f"{sid}.png",
                "rgb_path": str(rgb),
                "depth_path": str(depth),
                "normal_path": str(normal),
                "pose_path": str(pose),
                "depth_info_path": str(info),
                "metadata_path": str(metadata),
                "label": label,
                "defect_type": "good" if label == 0 else "anomaly",
                "metadata": meta,
            })

        if len({x["sample_id"] for x in samples}) != len(samples):
            raise RuntimeError("Duplicate physical sample IDs")

        return samples

    def __len__(self):
        return len(self.samples)

    def info(self, index):
        return dict(self.samples[int(index)])

    def load(self, index):
        item = self.info(index)

        with Image.open(item["rgb_path"]) as im:
            rgb = im.convert("RGB")
            item["rgb_np"] = np.asarray(rgb, dtype=np.uint8)
            item["rgb"] = self.transform(rgb)

        return item

    def __getitem__(self, index):
        return self.load(index)

    def sample_ids(self):
        return [x["sample_id"] for x in self.samples]
