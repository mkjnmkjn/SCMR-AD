from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scmr_ad_frontend.eyecandies.runtime_dataset import (
    EyecandiesRuntimeDataset,
)

VIEW = (
    ROOT / "experiments/eyecandies_main/views/"
    "ChocolateCookie_image4_k4_v1"
)


def main():
    train = EyecandiesRuntimeDataset(
        VIEW, "ChocolateCookie", "train"
    )

    test = EyecandiesRuntimeDataset(
        VIEW, "ChocolateCookie", "test"
    )

    assert len(train) == 4
    assert len(test) == 50

    support = train.load(0)
    query = test.load(0)

    required = {
        "rgb", "rgb_np", "raw_pc",
        "file_name", "defect_type", "label",
        "rgb_path", "xyz_path",
    }

    assert required.issubset(support.keys())
    assert required.issubset(query.keys())

    assert tuple(support["rgb"].shape) == (3, 448, 448)
    assert support["rgb_np"].shape == (512, 512, 3)
    assert support["raw_pc"].shape == (512, 512, 3)
    assert support["raw_pc"].dtype == np.float32

    assert support["file_name"] == "000.png"
    assert support["defect_type"] == "good"
    assert support["label"] == 0

    assert query["file_name"] in {
        f"{i:02d}.png" for i in range(50)
    }

    print("TRAIN:", len(train))
    print("TEST:", len(test))
    print("SUPPORT_ID:", support["file_name"])
    print("SUPPORT_RGB:", tuple(support["rgb"].shape))
    print("SUPPORT_XYZ:", support["raw_pc"].shape)
    print("QUERY_ID:", query["file_name"])
    print("PASS_EYECANDIES_RUNTIME_DATASET")


if __name__ == "__main__":
    main()
