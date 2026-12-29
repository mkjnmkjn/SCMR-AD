"""CPU checks for frozen-result recovery and bounded generated-file cleanup.

GPU capture and native TIFF interpolation are outside this synthetic suite.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from test_core_contract import fixture
from scmr_ad.prediction import predict_and_save, validate_prediction
from scmr_ad import runtime


class PredictionRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.case = self.root / "case"
        self.bundle, self.manifest = fixture(self.root / "capture", 1)
        self.receipt = predict_and_save(self.case, self.bundle, self.manifest, "dowel", 1)

    def test_frozen_results_survive_generated_capture_cleanup(self):
        shutil.rmtree(self.manifest.parent / "support")
        shutil.rmtree(self.manifest.parent / "query")
        self.manifest.unlink()
        receipt = validate_prediction(self.case, "dowel", 1)
        self.assertEqual(receipt["status"], "PREDICTION_FROZEN")
        self.assertEqual(receipt["inputs"], self.receipt["inputs"])
        self.assertTrue(self.bundle.is_file())
        with patch("scmr_ad.prediction.predict_case", side_effect=AssertionError("scoring reran")):
            reused = predict_and_save(self.case, self.bundle, self.manifest, "dowel", 1)
        self.assertEqual(reused, receipt)

    def test_changed_prediction_output_is_rejected(self):
        with (self.case / "image_scores.csv").open("a", encoding="utf-8") as stream:
            stream.write("unexpected row" + chr(10))
        with self.assertRaisesRegex(RuntimeError, "Frozen prediction changed"):
            validate_prediction(self.case, "dowel", 1)

    def test_changed_retained_input_is_rejected(self):
        with (self.manifest.parent / "query/rgb/q0.npz").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(RuntimeError, "Retained prediction input changed"):
            validate_prediction(self.case, "dowel", 1)

    def test_missing_retained_bundle_is_rejected(self):
        self.bundle.unlink()
        with self.assertRaises(RuntimeError):
            validate_prediction(self.case, "dowel", 1)

    def test_cross_category_result_cannot_be_reused(self):
        with self.assertRaisesRegex(RuntimeError, "identity mismatch"):
            validate_prediction(self.case, "cookie", 1)

    def test_receipt_is_one_strict_json_document(self):
        path = self.case / "prediction_receipt.json"
        raw = path.read_bytes()
        self.assertTrue(raw.endswith(bytes([10])))
        self.assertFalse(raw.endswith(b"\\n"))
        self.assertEqual(json.loads(raw), self.receipt)


class CleanupSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.case = self.root / "case"
        self.case.mkdir()
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()
        runtime.write_json(self.case / "OWNER.json", runtime.identity("dowel", 1))
        data = self.case / "scratch/results/phase11d_frontend_dowel_release"
        self.raw = data / "raw_capture/k1"
        self.cache = data / "cache/k1"
        self.raw.mkdir(parents=True)
        self.cache.mkdir(parents=True)
        self.manifest = self.raw / "capture_manifest.json"
        self.manifest.write_text('{"category": "dowel"}' + chr(10), encoding="utf-8")
        (self.raw / "query.npz").write_bytes(b"generated raw fixture")
        (self.cache / "tokens.npz").write_bytes(b"generated cache fixture")
        self.bundle = data / "bundles/dowel_seed42_k1.npz"
        self.bundle.parent.mkdir()
        self.bundle.write_bytes(b"retained bundle fixture")
        self.prediction_validator = patch("scmr_ad.prediction.validate_prediction", return_value={"status": "PREDICTION_FROZEN"})
        self.evaluation_validator = patch("scmr_ad.evaluation.validate_evaluation", return_value={"status": "EVALUATION_COMPLETE"})
        self.prediction_check = self.prediction_validator.start()
        self.evaluation_check = self.evaluation_validator.start()
        self.addCleanup(self.prediction_validator.stop)
        self.addCleanup(self.evaluation_validator.stop)

    def clean(self):
        return runtime.cleanup_case(self.case, self.dataset, "dowel", 1)

    def test_cleanup_requires_both_successful_validators(self):
        self.evaluation_check.side_effect = RuntimeError("evaluation is not complete")
        with self.assertRaisesRegex(RuntimeError, "evaluation is not complete"):
            self.clean()
        self.assertTrue((self.raw / "query.npz").is_file())
        self.assertTrue((self.cache / "tokens.npz").is_file())
        self.prediction_check.assert_called_once_with(self.case, "dowel", 1, 42)
        self.evaluation_check.assert_called_once_with(self.case, self.dataset, "dowel", 1, 42)

    def test_wrong_owner_blocks_cleanup(self):
        runtime.write_json(self.case / "OWNER.json", runtime.identity("cookie", 1))
        with self.assertRaisesRegex(RuntimeError, "ownership"):
            self.clean()
        self.prediction_check.assert_not_called()
        self.evaluation_check.assert_not_called()
        self.assertTrue(self.raw.is_dir())
        self.assertTrue(self.cache.is_dir())

    def test_success_is_bounded_and_idempotent(self):
        (self.case / "metrics.csv").write_text("retained metrics", encoding="utf-8")
        first = self.clean()
        self.assertEqual(first["status"], "COMPLETE")
        self.assertFalse(self.raw.exists())
        self.assertFalse(self.cache.exists())
        self.assertEqual(self.bundle.read_bytes(), b"retained bundle fixture")
        self.assertEqual((self.case / "metrics.csv").read_text(), "retained metrics")
        self.assertEqual(json.loads((self.case / "capture_manifest.json").read_text()), {"category": "dowel"})
        second = self.clean()
        self.assertEqual(second["removed_paths"], first["removed_paths"])
        self.assertEqual(len(second["removed_paths"]), 2)

    def test_symlink_target_never_deletes_external_content(self):
        outside = self.root / "outside_cache"
        outside.mkdir()
        (outside / "keep.txt").write_text("external", encoding="utf-8")
        shutil.rmtree(self.cache)
        self.cache.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "symlink"):
            self.clean()
        self.assertEqual((outside / "keep.txt").read_text(), "external")
        self.assertTrue(self.raw.is_dir())

    def test_dangling_retained_manifest_symlink_cannot_write_outside(self):
        outside = self.root / "outside_manifest.json"
        (self.case / "capture_manifest.json").symlink_to(outside)
        with self.assertRaisesRegex(RuntimeError, "symlink"):
            self.clean()
        self.assertFalse(outside.exists())
        self.assertTrue(self.raw.is_dir())
        self.assertTrue(self.cache.is_dir())

    def test_interrupt_after_delete_recovers_cleanup_receipt(self):
        real_write_json = runtime.write_json
        calls = 0

        def interrupt_after_first_delete(path, data):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated interruption after first directory removal")
            return real_write_json(path, data)

        with patch("scmr_ad.runtime.write_json", side_effect=interrupt_after_first_delete):
            with self.assertRaisesRegex(OSError, "simulated interruption"):
                self.clean()
        self.assertFalse(self.raw.exists())
        self.assertTrue(self.cache.exists())
        after = self.clean()
        self.assertEqual(after["status"], "COMPLETE")
        self.assertEqual(len(after["removed_paths"]), 2)
        self.assertEqual(len(set(after["removed_paths"])), 2)
        self.assertTrue(self.bundle.is_file())


class CaseResumeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(self.temporary.cleanup)
        self.case = Path(self.temporary.name) / "case"
        self.case.mkdir()
        self.context = self.case / "context.json"
        runtime.write_json(self.case / "OWNER.json", runtime.identity("dowel", 1))
        runtime.write_json(self.context, {
            "case_dir": str(self.case), "dataset_root": str(self.case.parent / "dataset"),
            "hub_dir": str(self.case.parent / "hub"), "category": "dowel", "shot": 1,
            "seed": 42, "device": "cuda", "torch_threads": 2,
            "keep_intermediates": True, "signature": "run-signature",
            "package_sha256": "package-signature", "input_signature": "input-signature",
        })

    def test_complete_stages_resume_without_capture_or_gpu(self):
        runtime.write_json(self.case / "prediction_receipt.json", {"frozen": True})
        runtime.write_json(self.case / "evaluation_receipt.json", {"evaluated": True})
        with patch("scmr_ad.runtime.package_signature", return_value={"sha256": "package-signature"}), \
                patch("scmr_ad.prediction.validate_prediction", return_value={"valid": True}), \
                patch("scmr_ad.evaluation.validate_evaluation", return_value={"valid": True}), \
                patch("scmr_ad.capture.capture_case", side_effect=AssertionError("capture reran")) as capture, \
                patch("scmr_ad.prediction.predict_and_save", side_effect=AssertionError("prediction reran")), \
                patch("scmr_ad.evaluation.evaluate_and_save", side_effect=AssertionError("evaluation reran")):
            result = runtime.case_main(self.context)
        self.assertEqual(result, 0)
        capture.assert_not_called()
        summary = runtime.read_json(self.case / "case_summary.json")
        self.assertEqual(summary["status"], "PASS")
        self.assertEqual(summary["signature"], "run-signature")
        self.assertEqual(summary["input_signature"], "input-signature")

    def test_new_work_orders_capture_prediction_evaluation_cleanup(self):
        context = runtime.read_json(self.context)
        context["keep_intermediates"] = False
        runtime.write_json(self.context, context)
        order = []

        def capture(*args):
            order.append("capture")
            return {"bundle": str(self.case / "bundle.npz"), "capture_manifest": str(self.case / "capture.json")}

        def predict(*args):
            order.append("predict")
            runtime.write_json(self.case / "prediction_receipt.json", {"frozen": True})

        def evaluate(*args):
            order.append("evaluate")
            runtime.write_json(self.case / "evaluation_receipt.json", {"evaluated": True})

        def cleanup(*args):
            order.append("cleanup")
            return {"status": "COMPLETE"}

        torch_stub = types.SimpleNamespace(set_num_threads=lambda count: None)
        with patch("scmr_ad.runtime.package_signature", return_value={"sha256": "package-signature"}), \
                patch.dict(sys.modules, {"torch": torch_stub}), \
                patch("scmr_ad.capture.capture_case", side_effect=capture), \
                patch("scmr_ad.prediction.predict_and_save", side_effect=predict), \
                patch("scmr_ad.evaluation.evaluate_and_save", side_effect=evaluate), \
                patch("scmr_ad.runtime.cleanup_case", side_effect=cleanup):
            result = runtime.case_main(self.context)
        self.assertEqual(result, 0)
        self.assertEqual(order, ["capture", "predict", "evaluate", "cleanup"])

    def test_evaluation_failure_never_calls_cleanup(self):
        runtime.write_json(self.case / "prediction_receipt.json", {"frozen": True})
        context = runtime.read_json(self.context)
        context["keep_intermediates"] = False
        runtime.write_json(self.context, context)
        torch_stub = types.SimpleNamespace(set_num_threads=lambda count: None)
        with patch("scmr_ad.runtime.package_signature", return_value={"sha256": "package-signature"}), \
                patch.dict(sys.modules, {"torch": torch_stub}), \
                patch("scmr_ad.prediction.validate_prediction", return_value={"valid": True}), \
                patch("scmr_ad.evaluation.evaluate_and_save", side_effect=RuntimeError("metric failed")), \
                patch("scmr_ad.runtime.cleanup_case", side_effect=AssertionError("cleanup ran")) as cleanup, \
                contextlib.redirect_stderr(io.StringIO()):
            result = runtime.case_main(self.context)
        self.assertEqual(result, 1)
        cleanup.assert_not_called()
        self.assertFalse((self.case / "case_summary.json").exists())
        failure = runtime.read_json(self.case / "case_failure.json")
        self.assertEqual(failure["status"], "FAILED")
        self.assertIn("metric failed", failure["error"])


class BatchControlTests(unittest.TestCase):
    def test_failed_resume_does_not_mix_unverified_old_metrics(self):
        """Mock case processes exercise scheduling; no capture or GPU is run."""
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
            root = Path(directory)
            dataset, hub, output = root / "dataset", root / "hub", root / "output"
            hub.mkdir()
            categories = ["dowel", "foam", "rope"]
            for category in categories:
                for split, defect in (("train", "good"), ("test", "good"), ("test", "cut")):
                    for modality, suffix in (("rgb", "png"), ("xyz", "tiff")):
                        path = dataset / category / split / defect / modality / f"000.{suffix}"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.touch()
            args = argparse.Namespace(
                dataset_root=dataset, hub_dir=hub, output=output, categories=categories,
                shots=[1], seed=42, device="cuda", host_mount=None, min_free_gb=8.0,
                torch_threads=2, resume=False, keep_intermediates=False,
            )
            called = []
            failing = None

            def simulated_case(context_path, *unused):
                ctx = runtime.read_json(context_path)
                category = ctx["category"]
                called.append(category)
                if category == failing:
                    return 1
                case = Path(ctx["case_dir"])
                runtime.write_csv(case / "metrics.csv", [{"category": category, "shot": 1, "method": "E0", "value": 50}])
                runtime.write_json(case / "case_summary.json", {
                    "status": "PASS", "signature": ctx["signature"],
                    "input_signature": ctx["input_signature"], "cleanup": {"status": "COMPLETE"},
                })
                return 0

            with patch("scmr_ad.runtime.package_signature", return_value={"sha256": "package", "files": {}}), \
                    patch("scmr_ad.runtime.package_versions", return_value={"python": "test"}), \
                    patch("scmr_ad.runtime.disk_free_gb", return_value=100.0), \
                    patch("scmr_ad.runtime.run_child", side_effect=simulated_case), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                first_result = runtime.run_batch(args)
                self.assertEqual(first_result, 0, runtime.read_json(output / "summary.json"))
                self.assertEqual(called, categories)
                called.clear()
                args.resume = True
                failing = "foam"
                self.assertEqual(runtime.run_batch(args), 1)
            self.assertEqual(called, ["dowel", "foam"])
            with (output / "metrics_all.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["category"] for row in rows], ["dowel"])
            summary = runtime.read_json(output / "summary.json")
            self.assertEqual(summary["status"], "FAILED")
            self.assertEqual(summary["completed_cases"], 1)
            self.assertEqual(summary["metric_rows"], 1)

    def test_empty_accepted_set_removes_stale_aggregate(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
            output = Path(directory)
            (output / "metrics_all.csv").write_text("stale data", encoding="utf-8")
            self.assertEqual(runtime.aggregate_results(output, []), 0)
            self.assertFalse((output / "metrics_all.csv").exists())


if __name__ == "__main__":
    unittest.main()
