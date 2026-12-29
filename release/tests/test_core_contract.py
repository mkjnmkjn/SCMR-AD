"""Small CPU regression contracts for the unchanged detector mathematics.

These fixtures use the real feature dimensions, but two synthetic query images.
They do not stand in for a raw-data GPU validation of a release installation.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scmr_ad.core import METHODS, load_bundle, predict_case
from scmr_ad.datasets.mvtec3d import MVTec3D


def fixture(root: Path, k: int):
    """Canonical First-K / ROT4 fixture adapted from the accepted core tests."""
    rng = np.random.default_rng(2026 + k)
    category = "dowel"
    root.mkdir(parents=True, exist_ok=True)
    sr, sg, groups, angles, patches, views, support_records = [], [], [], [], [], [], []
    qr, qg, query_ids, query_patches, masks, query_records = [], [], [], [], [], []
    for j in range(k):
        source_id = f"{category}/train/good/{j:03d}.png"
        base = np.zeros((32, 32), bool)
        base[10:14, 12:16] = True
        for angle in (0, 90, 180, 270):
            mask = np.rot90(base, angle // 90)
            patch = np.flatnonzero(mask.ravel())
            raw = rng.normal(size=(32, 32, 768)).astype("float32")
            geometry = rng.normal(size=(len(patch), 1536)).astype("float32")
            path = root / "support" / "rgb" / f"s{j}_{angle}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, features=raw, mask=mask)
            sr.append(raw.reshape(-1, 768)[patch])
            sg.append(geometry)
            groups.extend([source_id] * len(patch))
            angles.extend([angle] * len(patch))
            patches.extend(patch)
            views.extend([source_id + f"_{angle}"] * len(patch))
            support_records.append({"branch": "rgb", "split": "train", "source_id": source_id,
                                    "angle": angle, "path": str(path)})
    for i in range(2):
        image_id = f"{category}/test/good/{i:03d}.png"
        mask = np.zeros((32, 32), bool)
        mask[10:14, 12:16] = True
        patch = np.flatnonzero(mask.ravel())
        raw = rng.normal(size=(32, 32, 768)).astype("float32")
        path = root / "query" / "rgb" / f"q{i}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, features=raw, mask=mask)
        qr.append(raw.reshape(-1, 768)[patch])
        qg.append(rng.normal(size=(len(patch), 1536)).astype("float32"))
        query_ids.extend([image_id] * len(patch))
        query_patches.extend(patch)
        masks.append(mask)
        query_records.append({"branch": "rgb", "split": "test", "image_id": image_id, "path": str(path)})
    selected = [f"{i:03d}.png" for i in range(k)]
    metadata = {
        "version": "G521_PAIRED_FEATURE_BUNDLE_V2", "sam_enabled": False,
        "layer_offsets": [4], "one_based_block": 9, "common_grid": [32, 32],
        "k_shots": k, "support_files": selected,
        "strict_k_protocol": {
            "query_features_rebuilt_under_k_specific_state": True,
            "test_gt_used_for_fit": False,
            "depth_encoding_state_fit_input_files": selected,
            "scalar_depth_state_fit_input_files": selected,
        },
    }
    bundle = root / "bundle.npz"
    manifest = root / "capture_manifest.json"
    np.savez(
        bundle, support_rgb=np.concatenate(sr), support_geo=np.concatenate(sg),
        support_group_id=np.asarray(groups), support_view_id=np.asarray(views),
        support_angle=np.asarray(angles), support_patch_id=np.asarray(patches),
        query_rgb=np.concatenate(qr), query_geo=np.concatenate(qg),
        query_image_id=np.asarray(query_ids), query_patch_id=np.asarray(query_patches),
        query_masks=np.stack(masks),
        query_image_manifest_json=np.asarray(json.dumps([
            {"image_id": row["image_id"], "label": "NOT_FOR_INFERENCE"} for row in query_records
        ])),
        metadata_json=np.asarray(json.dumps(metadata)),
    )
    manifest.write_text(json.dumps({"category": category, "support_records": support_records,
                                    "query_records": query_records}) + chr(10), encoding="utf-8")
    return bundle, manifest


class CoreContractTests(unittest.TestCase):
    def test_core_all_supported_shots(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
            for shot in (1, 2, 4):
                with self.subTest(shot=shot):
                    bundle, manifest = fixture(Path(directory) / str(shot), shot)
                    maps, rows, info = predict_case(bundle, manifest, "dowel", shot)
                    self.assertEqual(len(rows), 8)
                    self.assertEqual(maps["g20_pixel_maps"].shape, (2, 32, 32))
                    self.assertEqual(maps["g20_pixel_maps"].dtype, np.float16)
                    np.testing.assert_array_equal(maps["g20_pixel_maps"], maps["m2j_pixel_maps"])
                    self.assertEqual(info["identity"]["shot"], shot)
                    self.assertEqual(len(info["calibration_audit"]), shot * 4)
                    self.assertEqual(info["bank_rows"], shot * 4 * 16)
                    for key in ("test_gt_used_in_inference", "test_labels_used_in_inference",
                                "historical_scores_or_maps_used_in_inference"):
                        self.assertIs(info[key], False)
                    self.assertTrue(np.all(maps["g20_pixel_maps"][~maps["valid_masks"]] == np.float16(-0.02)))
                    self.assertEqual(maps["m2f20_pixel_maps"].dtype, np.float32)
                    ring = maps["valid_masks"] & ~maps["common_masks"]
                    np.testing.assert_array_equal(maps["m2f20_pixel_maps"][~ring], maps["e0_pixel_maps"][~ring])
                    np.testing.assert_array_equal(maps["m2f20_pixel_maps"][ring].astype(np.float16), maps["g20_pixel_maps"][ring])
                    self.assertEqual({row["method"] for row in rows}, set(METHODS))
                    with self.assertRaises(RuntimeError):
                        load_bundle(bundle, "dowel", 2 if shot == 1 else 1)

    def test_query_labels_do_not_change_prediction(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
            bundle, manifest = fixture(Path(directory), 1)
            before, rows_before, _ = predict_case(bundle, manifest, "dowel", 1)
            with np.load(bundle, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
            rows = json.loads(str(arrays["query_image_manifest_json"].item()))
            for i, row in enumerate(rows):
                row["label"] = 100 - i
                row["ground_truth"] = "unused sentinel"
                row["defect_type"] = "unused sentinel"
            arrays["query_image_manifest_json"] = np.asarray(json.dumps(rows))
            arrays["query_label"] = np.full(len(arrays["query_image_id"]), -999, dtype=np.int64)
            np.savez(bundle, **arrays)
            after, rows_after, _ = predict_case(bundle, manifest, "dowel", 1)
            self.assertEqual(rows_before, rows_after)
            for key in before:
                np.testing.assert_array_equal(before[key], after[key])

    def test_missing_required_rgb_capture_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
            bundle, manifest = fixture(Path(directory), 1)
            (Path(directory) / "query/rgb/q0.npz").unlink()
            with self.assertRaisesRegex(RuntimeError, "Missing/duplicated RGB shard"):
                predict_case(bundle, manifest, "dowel", 1)

    def test_dataset_identity_adapter(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
            root = Path(directory)
            for split, defect, count in (("train", "good", 4), ("test", "good", 2), ("test", "cut", 1)):
                for i in range(count):
                    for modality, suffix in (("rgb", "png"), ("xyz", "tiff")):
                        path = root / "dowel" / split / defect / modality / f"{i:03d}.{suffix}"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.touch()
            dataset = MVTec3D(root)
            self.assertEqual(len(dataset.support("dowel", 4)), 4)
            self.assertEqual(len(dataset.query("dowel")), 3)


if __name__ == "__main__":
    unittest.main()
