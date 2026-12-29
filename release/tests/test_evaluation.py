"""CPU checks for official metric semantics and prediction/evaluation boundaries.

The orchestration test stubs native TIFF evaluation; it does not claim to test
Torch interpolation or a real dataset. The numerical tests execute the unchanged
vendor PRO/ROC functions and the exact pixel AUROC implementation.
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scmr_ad.core import MAP_KEYS, METHODS
from scmr_ad.prediction import (PREDICTION_OUTPUTS, PREDICTION_SCHEMA, identity,
                                object_sha, prediction_code_signature)
from scmr_ad.util import sha, write_csv, write_json
from scmr_ad.evaluation import native
from scmr_ad.evaluation.official import ARCHIVE_SHA256, integrate, official_modules


class OfficialNumericalTests(unittest.TestCase):
    def test_original_pro_perfect_ranking_and_import_isolation(self):
        sentinel = types.ModuleType("generic_util")
        sentinel.trapezoid = lambda *args, **kwargs: -999
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"generic_util": sentinel}):
            funcs, info = official_modules(Path(directory), include_file_api=False)
            gt = [np.zeros((2, 3), dtype=np.uint8),
                  np.array([[1, 0, 0], [0, 0, 0]], dtype=np.uint8)]
            pred = [np.zeros((2, 3), dtype=np.float32),
                    np.array([[2, 0, 0], [0, 0, 0]], dtype=np.float32)]
            values = integrate(funcs["compute_pro"](anomaly_maps=pred, ground_truth_maps=gt),
                               funcs["trapezoid"])
            self.assertTrue(all(abs(value - 100.0) < 1e-9 for value in values.values()))
            self.assertEqual(info["official_archive_sha256"], ARCHIVE_SHA256)
            self.assertTrue(info["source_unmodified"])
            self.assertIs(sys.modules["generic_util"], sentinel)
            curve = funcs["compute_classification_roc"](
                anomaly_maps=pred, scoring_function=np.max, ground_truth_labels=[0, 1])
            self.assertAlmostEqual(funcs["trapezoid"](*curve), 1.0)

    def test_extracted_vendor_source_cannot_silently_change(self):
        with tempfile.TemporaryDirectory() as directory:
            official_modules(Path(directory), include_file_api=False)
            path = next(Path(directory).rglob("generic_util.py"))
            path.write_text(path.read_text() + "\n# modified\n")
            with self.assertRaisesRegex(RuntimeError, "Previously extracted official source changed"):
                official_modules(Path(directory), include_file_api=False)

    def test_pixel_auc_matches_rank_ties_reference(self):
        positive = np.array([1.0, 2.0, 2.0, -1.0], dtype=np.float32)
        negative = np.array([-1.0, 0.0, 2.0, 3.0], dtype=np.float32)
        expected = 100.0 * roc_auc_score([1] * 4 + [0] * 4, np.r_[positive, negative])
        self.assertAlmostEqual(native.auc_exact(positive, negative.copy()), expected, places=12)
        self.assertEqual(native.auc_exact(np.ones(2), np.ones(3)), 50.0)
        with self.assertRaises(RuntimeError):
            native.auc_exact(np.array([np.nan]), np.array([0.0]))
        with self.assertRaises(RuntimeError):
            native.auc_exact(np.array([]), np.array([0.0]))


class EvaluationBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "dataset"
        self.case = self.root / "case"
        self.case.mkdir()
        self.ids = ["bagel/test/good/000.png", "bagel/test/crack/000.png"]
        for defect in ("good", "crack"):
            folder = self.dataset / "bagel/test" / defect
            for name in ("rgb", "gt", "xyz"):
                (folder / name).mkdir(parents=True)
            Image.fromarray(np.zeros((6, 10, 3), dtype=np.uint8)).save(folder / "rgb/000.png")
            gt = np.zeros((6, 10), dtype=np.uint8)
            if defect == "crack":
                gt[2, 4] = 1  # >0 is foreground; >127 would lose this region.
            Image.fromarray(gt).save(folder / "gt/000.png")
            np.save(folder / "xyz/000.npy", np.zeros((6, 10, 3), dtype=np.float32))

    def tearDown(self):
        self.temporary.cleanup()

    def freeze_fixture(self):
        bundle = self.case / "features.npz"
        manifest = self.case / "capture_manifest.json"
        np.savez_compressed(bundle, test_fixture=np.array([1]))
        write_json(manifest, {"category": "bagel", "test_fixture": True})
        array = np.zeros((2, 32, 32), dtype=np.float32)
        array[1, 10, 10] = 2.0
        maps = {name: array.copy() for name in MAP_KEYS.values()}
        maps.update({"image_ids": np.asarray(self.ids),
                     "common_masks": np.ones((2, 32, 32), dtype=bool),
                     "valid_masks": np.ones((2, 32, 32), dtype=bool)})
        np.savez_compressed(self.case / "predictions.npz", **maps)
        rows = []
        for method in METHODS:
            for i, uid in enumerate(self.ids):
                # CIR deliberately reverses the image ranking while retaining
                # UMR's maps. Its image AUROC must not be copied from UMR.
                score = float(1 - i if method == METHODS[3] else i)
                rows.append({"category": "bagel", "shot": 1, "seed": 42,
                             "method": method, "image_id": uid, "image_score": score})
        write_csv(self.case / "image_scores.csv", rows)
        write_json(self.case / "prediction_info.json", {"identity": identity("bagel", 1, 42)})
        inputs = {"bundle": {"path": str(bundle), "sha256": sha(bundle)},
                  "capture_manifest": {"path": str(manifest), "sha256": sha(manifest)},
                  "rgb_shards": []}
        write_json(self.case / "prediction_receipt.json", {
            "schema": PREDICTION_SCHEMA, "status": "PREDICTION_FROZEN",
            "identity": identity("bagel", 1, 42), "inputs": inputs,
            "input_signature": object_sha(inputs), "code_signature": prediction_code_signature(),
            "outputs": {name: sha(self.case / name) for name in PREDICTION_OUTPUTS},
        })

    def test_native_gt_keeps_low_gray_foreground_and_original_shape(self):
        paths, masks, records, labels = native.gt_native(self.dataset, "bagel", self.ids)
        self.assertEqual(masks[1].shape, (6, 10))
        self.assertEqual(int(masks[1].sum()), 1)
        self.assertEqual(labels.tolist(), [0, 1])
        self.assertEqual(records[1]["positive_gt0"], 1)
        self.assertEqual(records[1]["positive_gt127"], 0)
        self.assertEqual(records[1]["gray_1_to_127"], 1)
        self.assertEqual(sha(paths[1]), records[1]["sha256"])

    def test_incomplete_prediction_blocks_all_gt_discovery(self):
        with mock.patch.object(native, "gt_native") as discover:
            with self.assertRaises(FileNotFoundError):
                native.evaluate_and_save(self.case, self.dataset, "bagel", 1)
            discover.assert_not_called()

    def test_method_scores_cir_map_sharing_and_resume_binding(self):
        self.freeze_fixture()
        pixel_result = {key: 100.0 for key in native.PRO_KEYS}
        pixel_result.update({"P_AUROC_pct": 100.0,
                             "official_mapmax_I_AUROC_pct": 100.0,
                             "official_file_pairs": 2})
        with mock.patch.object(native, "official_modules", return_value=({}, {"test_stub": True})) as load, \
                mock.patch.object(native, "eval_native", return_value=pixel_result) as evaluate:
            first = native.evaluate_and_save(self.case, self.dataset, "bagel", 1)
            self.assertEqual(evaluate.call_count, 3)
            self.assertEqual(first["status"], "EVALUATION_COMPLETE")
            metrics = json.loads((self.case / "metrics.json").read_text())["metrics"]
            by_method = {row["method"]: row for row in metrics}
            self.assertEqual(by_method["UMR"]["I_AUROC_pct"], 100.0)
            self.assertEqual(by_method["CIR"]["I_AUROC_pct"], 0.0)
            self.assertEqual(by_method["CIR"]["P_AUROC_pct"], by_method["UMR"]["P_AUROC_pct"])
            self.assertEqual(by_method["CIR"]["AUPRO_30_pct"], by_method["UMR"]["AUPRO_30_pct"])
            second = native.evaluate_and_save(self.case, self.dataset, "bagel", 1)
            self.assertEqual(second, first)
            self.assertEqual(evaluate.call_count, 3)
            self.assertEqual(load.call_count, 1)
        changed = np.zeros((6, 10), dtype=np.uint8)
        changed[2, 4:6] = 1
        Image.fromarray(changed).save(self.dataset / "bagel/test/crack/gt/000.png")
        with self.assertRaisesRegex(RuntimeError, "Evaluation GT changed"):
            native.validate_evaluation(self.case, self.dataset, "bagel", 1)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("tifffile"),
                         "Native TIFF integration requires the installed Torch and tifffile runtime")
    def test_real_official_native_file_api(self):
        paths, masks, _, _ = native.gt_native(self.dataset, "bagel", self.ids)
        maps = np.zeros((2, 32, 32), dtype=np.float32)
        maps[1, 8:18, 10:20] = 1.0
        funcs, _ = official_modules(self.case / "runtime")
        values = native.eval_native(maps, paths, masks, self.dataset, "bagel", funcs,
                                    self.case / "runtime")
        self.assertEqual(values["official_file_pairs"], 2)
        native._check_method_result(values, 2)


if __name__ == "__main__":
    unittest.main()
