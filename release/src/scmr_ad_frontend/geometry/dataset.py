from __future__ import annotations

"""SCMR-AD-owned seed-agnostic RGB + organized-XYZ loader; preprocessing is frozen.

The cache layer stores every train/good and test sample exactly once.  A run-time
seed only selects which cached normal entries form the k-shot support set; it
never changes image decoding, DINO extraction, point-cloud preprocessing, or
cache identity.
"""

import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import tifffile as tiff
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
PREPROCESS_BACKEND = "v16_6g1_pil_torchvision_448_v1"
_RUNTIME = {"instances": 0, "info_calls": 0, "load_calls": 0}

def runtime_stats():
    return dict(_RUNTIME)

def reset_runtime_stats():
    for key in _RUNTIME: _RUNTIME[key] = 0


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


class MVTec3DMultimodalDataset(Dataset):
    """Load aligned RGB and organized XYZ samples without seed-time filtering."""

    def __init__(
        self,
        root_dir: str,
        category: str,
        split: str,
        image_size: int = 448,
        strict_files: bool = True,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError(f"split must be train or test, got {split}")
        _RUNTIME["instances"] += 1
        self.root_dir = str(root_dir)
        self.category = str(category)
        self.split = str(split)
        self.image_size = int(image_size)
        self.samples: List[Dict[str, object]] = []

        split_dir = os.path.join(self.root_dir, self.category, self.split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Missing dataset split: {split_dir}")
        defects = ["good"] if split == "train" else sorted(
            name
            for name in os.listdir(split_dir)
            if os.path.isdir(os.path.join(split_dir, name))
        )
        for defect in defects:
            rgb_dir = os.path.join(split_dir, defect, "rgb")
            xyz_dir = os.path.join(split_dir, defect, "xyz")
            if not os.path.isdir(rgb_dir):
                continue
            for filename in sorted(os.listdir(rgb_dir)):
                if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                stem = os.path.splitext(filename)[0]
                xyz_candidates = [
                    os.path.join(xyz_dir, stem + ".tiff"),
                    os.path.join(xyz_dir, stem + ".tif"),
                ]
                xyz_path = next((path for path in xyz_candidates if os.path.isfile(path)), None)
                if xyz_path is None:
                    if strict_files:
                        raise FileNotFoundError(
                            f"Missing organized XYZ TIFF for {os.path.join(rgb_dir, filename)}"
                        )
                    continue
                self.samples.append(
                    {
                        "rgb_path": os.path.join(rgb_dir, filename),
                        "xyz_path": xyz_path,
                        "file_name": filename,
                        "defect_type": defect,
                        "label": 0 if defect == "good" else 1,
                    }
                )
        if not self.samples:
            raise RuntimeError(
                f"No aligned RGB/XYZ samples found for {category}/{split} under {root_dir}"
            )

        self.rgb_transform = transforms.Compose(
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
        _RUNTIME["info_calls"] += 1
        return dict(self.samples[int(index)])

    def selected_indices(self, k_shots: Optional[int], seed: int) -> List[int]:
        """Return deterministic support indices without mutating the dataset."""
        if self.split != "train" or k_shots is None or len(self.samples) <= int(k_shots):
            return list(range(len(self.samples)))
        rng = np.random.default_rng(int(seed))
        selected = np.sort(
            rng.choice(len(self.samples), size=int(k_shots), replace=False)
        )
        return [int(value) for value in selected]

    def subset(self, indices: Sequence[int]) -> List[Dict[str, object]]:
        return [self.load(int(index)) for index in indices]

    def load(
        self,
        index: int,
        *,
        include_rgb_tensor: bool = True,
        include_rgb_numpy: bool = True,
        include_xyz: bool = True,
    ) -> Dict[str, object]:
        _RUNTIME["load_calls"] += 1
        info = self.info(index)
        output = dict(info)
        with Image.open(str(info["rgb_path"])) as source:
            image = source.convert("RGB")
            if include_rgb_tensor:
                tensor: Tensor = self.rgb_transform(image)
                output["rgb"] = tensor
            if include_rgb_numpy:
                output["rgb_np"] = np.asarray(image, dtype=np.uint8)
        if include_xyz:
            raw_pc = tiff.imread(str(info["xyz_path"])).astype(np.float32)
            if raw_pc.ndim == 4 and raw_pc.shape[0] == 1:
                raw_pc = raw_pc[0]
            if raw_pc.ndim != 3 or raw_pc.shape[-1] < 3:
                raise ValueError(
                    f"Organized XYZ must be HxWx3, got {raw_pc.shape} for {info['xyz_path']}"
                )
            output["raw_pc"] = raw_pc[..., :3]
        return output

    def __getitem__(self, index: int) -> Dict[str, object]:
        return self.load(index)
