from __future__ import annotations
from scmr_ad_frontend.eyecandies.foreground_v2 import EyecandiesBaseRuntimeGeometry

import hashlib
import json
import time
from pathlib import Path

import torch

from scmr_ad_frontend.backbone.config import MODEL, OFFSETS, RGB_SIZE
from scmr_ad_frontend.geometry.audit import GeometryAudit
from scmr_ad_frontend.geometry.base_depth import (
    BaseRuntimeGeometry,
    DepthBuilderGeometry,
)
from scmr_ad_frontend.geometry.data_contracts import (
    TimingBook,
    _depth_masks_from_base,
)
from scmr_ad_frontend.geometry.depth_cache import (
    DepthDINOFeatureCache,
    depth_cache_signature,
)
from scmr_ad_frontend.geometry.materializers import (
    materialize_depth_entries,
)

from .runtime_dataset import EyecandiesRuntimeDataset


ROOT = Path(__file__).resolve().parents[3]


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def load_category_config(category):
    path = ROOT / "configs/eyecandies" / f"{category}.json"

    if not path.is_file():
        raise FileNotFoundError(path)

    config = json.loads(path.read_text(encoding="utf-8"))

    if config["category"] != category:
        raise ValueError("Category config identity mismatch")

    if config["rgb_view"] != 4:
        raise ValueError("Eyecandies RGB view must be image_4")

    if config["depth_part_scheme"] != "cluster":
        raise ValueError("Unexpected depth part scheme")

    return config, path


def build_base_entries(dataset, runtime):
    entries = []

    for index in range(len(dataset)):
        sample = dataset.load(index)

        entry = runtime.build_entry(sample)

        if entry["file_name"] != sample["file_name"]:
            raise RuntimeError("Base Entry identity mismatch")

        if entry["rgb_path"] != sample["rgb_path"]:
            raise RuntimeError("Base RGB source mismatch")

        if entry["xyz_path"] != sample["xyz_path"]:
            raise RuntimeError("Base XYZ source mismatch")

        entries.append(entry)

    return entries


def prepare_eyecandies_data(
    *,
    category,
    shot,
    device="cuda:0",
    dataset_root=None,
    view_name=None,
    cache_mode="readwrite",
):
    if shot not in (1, 2, 4):
        raise ValueError(f"Unsupported shot: {shot}")
    if dataset_root is None:
        raise ValueError("dataset_root must be supplied explicitly; no machine-local dataset path is used")

    torch.set_float32_matmul_precision("highest")

    config, config_path = load_category_config(category)
    config_sha = sha256_file(config_path)

    view_name = view_name or f"{category}_image4_k4_v1"

    view_root = (
        ROOT / "experiments/eyecandies_main/views" / view_name
    )

    if not view_root.is_dir():
        raise FileNotFoundError(view_root)

    train_dataset = EyecandiesRuntimeDataset(
        view_root, category, "train"
    )

    test_dataset = EyecandiesRuntimeDataset(
        view_root, category, "test"
    )

    expected_ids = ["000", "001", "002", "003"]

    actual_ids = [
        train_dataset.info(i)["file_name"].replace(".png", "")
        for i in range(len(train_dataset))
    ]

    if actual_ids != expected_ids:
        raise RuntimeError(
            f"Unexpected First-K support inventory: {actual_ids}"
        )

    support_dataset_indices = list(range(shot))

    support_pairs = []

    for index in support_dataset_indices:
        item = train_dataset.info(index)

        support_pairs.append({
            "file_name": item["file_name"],
            "rgb_source": item["rgb_path"],
            "xyz_source": item["xyz_path"],
        })

    support_files = [
        item["file_name"] for item in support_pairs
    ]

    audit = GeometryAudit(
        support_files,
        support_pairs=support_pairs,
    )

    timing = TimingBook()
    started = time.perf_counter()

    runtime = None
    builder = None

    try:
        # Stage 1: Base RGB DINO + Plane Geometry.
        runtime = EyecandiesBaseRuntimeGeometry(
            category_config=config,
            audit=audit,
            device=device,
            dino_model=MODEL,
            image_size=RGB_SIZE,
            layer_offsets=OFFSETS,
            representation_seed=42,
        )

        # Only the selected First-K support samples enter train_base.
        support_samples = [
            train_dataset.load(i)
            for i in support_dataset_indices
        ]

        train_base = [
            runtime.build_entry(sample)
            for sample in support_samples
        ]

        test_base = build_base_entries(
            test_dataset,
            runtime,
        )

        runtime.release()
        runtime = None

        # Stage 2: Fit DepthEncodingState using support only.
        depth_state = audit.fit_depth(
            train_base,
            seed=42,
        )

        train_masks = _depth_masks_from_base(train_base)
        test_masks = _depth_masks_from_base(test_base)

        # Stage 3: Create a dataset- and state-specific cache.
        signature = depth_cache_signature(
            category=category,
            state=depth_state,
            dino_model=MODEL,
            layer_offsets=OFFSETS,
            image_size=RGB_SIZE,
        )

        signature.update({
            "dataset": "eyecandies",
            "rgb_view": 4,
            "view_version": "image4_k4_v1",
            "category_config_sha256": config_sha,
            "depth_mask_source": "scmr_plane_geometry",
            "support_files": support_files,
        })

        cache_root = (
            ROOT / "experiments/eyecandies_main/cache/depth"
        )

        depth_cache = DepthDINOFeatureCache(
            str(cache_root),
            signature,
            mode=cache_mode,
        )

        def builder_factory():
            return DepthBuilderGeometry(
                audit=audit,
                device=device,
                model_type=MODEL,
                layer_offsets=OFFSETS,
            )

        # Stage 4: Materialize support Depth DINO.
        depth_train, builder = materialize_depth_entries(
            train_base,
            [
                (m["global_mask"], m["part_masks"])
                for m in train_masks
            ],
            split="train",
            state=depth_state,
            cache=depth_cache,
            device=device,
            builder_factory=builder_factory,
            timing=timing,
            builder=builder,
        )

        # Stage 5: Materialize all 50 Query Depth DINO entries.
        depth_test, builder = materialize_depth_entries(
            test_base,
            [
                (m["global_mask"], m["part_masks"])
                for m in test_masks
            ],
            split="test",
            state=depth_state,
            cache=depth_cache,
            device=device,
            builder_factory=builder_factory,
            timing=timing,
            builder=builder,
        )

        if builder is not None:
            builder.release()
            builder = None

        # Identity and support-only state checks.
        assert len(train_base) == shot
        assert len(test_base) == 50
        assert len(depth_train) == shot
        assert len(depth_test) == 50

        assert [
            x["file_name"] for x in train_base
        ] == support_files

        assert [
            x["file_name"] for x in depth_train
        ] == support_files

        assert depth_state is audit.depth_state

        for base, depth in zip(train_base, depth_train):
            assert base["file_name"] == depth["file_name"]
            assert base["defect_type"] == depth["defect_type"]

        for base, depth in zip(test_base, depth_test):
            assert base["file_name"] == depth["file_name"]
            assert base["defect_type"] == depth["defect_type"]

        result = {
            "category": category,
            "shot": shot,
            "seed": 42,
            "rgb_view": 4,
            "config_sha256": config_sha,
            "support_files": support_files,
            "train_base": train_base,
            "test_base": test_base,
            "depth_train": depth_train,
            "depth_test": depth_test,
            "depth_state": depth_state,
            "depth_cache": depth_cache,
            "depth_cache_signature": depth_cache.signature,
            "geometry_audit": audit,
            "timing": timing,
            "category_config": config,
            "train_dataset": train_dataset,
            "test_dataset": test_dataset,
            "materialize_seconds": time.perf_counter() - started,
        }

        print(
            "PASS_EYECANDIES_BASE_DEPTH_BRIDGE",
            category,
            f"K={shot}",
            f"train={len(train_base)}",
            f"query={len(test_base)}",
        )

        return result

    except Exception:
        if builder is not None:
            builder.release()

        if runtime is not None:
            runtime.release()

        raise
