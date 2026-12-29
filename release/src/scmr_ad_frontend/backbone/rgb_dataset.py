from __future__ import annotations

"""SCMR-AD-owned exact no-SAM MVTec-3D RGB dataset.

This is a direct behavior-preserving port of the locked V16.5-R1 loader:
PIL RGB decode, torchvision Resize((H,W)), ToTensor, ImageNet normalization,
sorted paths and the same NumPy support selection.
"""

import os
from typing import Dict, List, Optional
import numpy as np
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms

PREPROCESS_BACKEND = "v16_5r1_pil_torchvision_exact_v1"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def preprocessing_contract(image_size: int) -> Dict[str, object]:
    return {
        "backend": PREPROCESS_BACKEND,
        "decode": "PIL.Image.open(...).convert('RGB')",
        "resize": "torchvision.transforms.Resize((image_size,image_size))",
        "resize_size": [int(image_size), int(image_size)],
        "to_tensor": "torchvision.transforms.ToTensor",
        "normalize_mean": list(IMAGENET_MEAN),
        "normalize_std": list(IMAGENET_STD),
    }


class MVTec3DRGBDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        category: str,
        split: str,
        image_size: int = 448,
        k_shots: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError(f"split must be train or test, got {split}")
        self.root_dir = str(root_dir)
        self.category = str(category)
        self.split = str(split)
        self.image_size = int(image_size)
        self.samples: List[Dict[str, object]] = []

        split_dir = os.path.join(self.root_dir, self.category, self.split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Missing dataset split: {split_dir}")
        defect_names = ["good"] if split == "train" else sorted(
            name
            for name in os.listdir(split_dir)
            if os.path.isdir(os.path.join(split_dir, name))
        )
        for defect in defect_names:
            rgb_dir = os.path.join(split_dir, defect, "rgb")
            if not os.path.isdir(rgb_dir):
                continue
            for filename in sorted(os.listdir(rgb_dir)):
                if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                self.samples.append(
                    {
                        "rgb_path": os.path.join(rgb_dir, filename),
                        "file_name": filename,
                        "defect_type": defect,
                        "label": 0 if defect == "good" else 1,
                    }
                )

        if split == "train" and k_shots is not None and len(self.samples) > int(k_shots):
            rng = np.random.default_rng(int(seed))
            selected = np.sort(
                rng.choice(len(self.samples), size=int(k_shots), replace=False)
            )
            self.samples = [self.samples[int(index)] for index in selected]
        if not self.samples:
            raise RuntimeError(f"No RGB samples found for {category}/{split} under {root_dir}")

        # Deliberately identical to V16.5-R1. Do not replace with F.interpolate
        # or another interpolation backend.
        self.transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    @property
    def preprocess_contract(self) -> Dict[str, object]:
        return preprocessing_contract(self.image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def info(self, index: int) -> Dict[str, object]:
        return dict(self.samples[int(index)])

    def load(
        self,
        index: int,
        *,
        include_tensor: bool = True,
        include_numpy: bool = True,
    ) -> Dict[str, object]:
        info = self.info(index)
        with Image.open(str(info["rgb_path"])) as source:
            image = source.convert("RGB")
            output = dict(info)
            if include_tensor:
                tensor: Tensor = self.transform(image)
                output["rgb"] = tensor
            if include_numpy:
                output["rgb_np"] = np.asarray(image, dtype=np.uint8)
        return output

    def __getitem__(self, index: int) -> Dict[str, object]:
        return self.load(index, include_tensor=True, include_numpy=True)
