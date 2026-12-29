"""Completed-case storage policy tests; no model load or real CUDA."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import eyecandies_storage as storage
import run_eyecandies_from_raw as runner


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(self.tmp.cleanup)
        self.release = Path(self.tmp.name).resolve()
        self.category = "CandyCane"
        self.shot = 1
        self.case = self.release / "experiments/eyecandies_main/cases/CandyCane_k1_seed42_oss_test_CandyCane_k1"
        self.score = self.case / "scoring_v1_oss_test_CandyCane_k1_score"
        self.ev = self.score / "evaluation_v1_oss_test_CandyCane_k1_eval"
        self.identity = {"dataset": "eyecandies", "category": self.category, "shot": 1,
                         "seed": 42, "rgb_view": 4, "support_files": ["000.png"]}
        self.cap = self.case / "reports/runtime_receipt.json"
        self.bundle = self.payload(self.case / "bundles/paired_features.npz")
        self.raw = self.payload(self.case / "raw/query/rgb/query.npz")
        self.cache = self.payload(self.case / "cache/m3dm_geometry/feature.npz")
        self.geo = self.payload(self.case / "derived/m3dm_xyz/test/good/00.tiff")
        self.mask = self.payload(self.case / "derived/m3dm_masks/test/good/00.png")
        self.payloads = [self.raw, self.cache, self.geo, self.mask]
        self.capture_manifest = self.write(self.case / "raw/capture_manifest.json", {"capture": True})
        self.geometry_manifest = self.write(self.case / "derived/m3dm_geometry_manifest.json", {"geometry": True})
        cap = {"status": "PASS_EYECANDIES_FEATURE_CAPTURE", "category": self.category, "shot": 1,
               "seed": 42, "query_count": 50, "bundle_sha256": storage.sha(self.bundle),
               "capture_manifest_sha256": storage.sha(self.capture_manifest),
               "m3dm_geometry_manifest_sha256": storage.sha(self.geometry_manifest)}
        self.write(self.cap, cap)
        self.write(self.case / "reports/status.json", cap)
        outputs = [self.record(self.payload(self.score / n)) for n in storage.PRED_OUTPUTS]
        pr = {"status": "PREDICTION_FROZEN", "identity": self.identity, "query_count": 50,
              "umr_cir_pixel_maps_identical": True, "test_gt_used_in_scoring": False,
              "test_labels_used_in_scoring": False, "outputs": outputs,
              "inputs": [self.record(x) for x in (self.bundle, self.capture_manifest, self.cap, self.raw)]}
        self.pr = self.write(self.score / "prediction_receipt.json", pr)
        self.write(self.score / "status.json", {"status": "PASS_EYECANDIES_SCORING"})
        gt = self.payload(self.score / "evaluation_inputs.npz")
        gtr = self.write(self.score / "evaluation_input_receipt.json", {"gt": True})
        rows = [{"dataset": "eyecandies", "category": self.category, "shot": 1, "seed": 42,
                 "stage": st, **{m: 80.0 for m in runner.METRICS}} for st in runner.STAGES]
        self.metrics = self.write(self.ev / "metrics.json", {"identity": self.identity, "rows": rows})
        ev_outputs = [self.record(self.metrics)] + [self.record(self.payload(self.ev / n)) for n in storage.EVAL_OUTPUTS if n != "metrics.json"]
        self.er = self.write(self.ev / "evaluation_receipt.json", {
            "status": "PASS_EYECANDIES_EVALUATION", "identity": self.identity, "query_count": 50,
            "evaluation_performed": True, "umr_cir_pixel_metrics_identical": True,
            "inputs": outputs + [self.record(x) for x in (self.pr, gt, gtr)], "outputs": ev_outputs})
        self.write(self.ev / "status.json", {"status": "PASS_EYECANDIES_EVALUATION"})
        self.receipt = self.case / "compact_storage_receipt.json"

    @staticmethod
    def payload(p):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"fixture payload")
        return p

    @staticmethod
    def write(p, data):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data), encoding="utf-8")
        return p

    @staticmethod
    def record(p):
        return {"path": str(p), "bytes": p.stat().st_size, "sha256": storage.sha(p)}

    def compact(self, apply=True):
        return storage.compact_case(self.release, self.case, self.score, self.ev, self.category, self.shot, apply)

    def test_preview_and_apply_are_bounded_and_idempotent(self):
        preserved = [self.bundle, self.capture_manifest, self.geometry_manifest, self.pr, self.er, self.metrics,
                     *(self.score / n for n in storage.PRED_OUTPUTS)]
        before = {p: storage.sha(p) for p in preserved}
        preview = self.compact(False)
        self.assertEqual(preview["candidate_files"], 4)
        self.assertFalse(self.receipt.exists())
        self.assertTrue(all(p.exists() for p in self.payloads))
        result = self.compact()
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(result["removed_files"], 4)
        self.assertTrue(all(not p.exists() for p in self.payloads))
        self.assertEqual(before, {p: storage.sha(p) for p in preserved})
        self.assertEqual(self.compact()["candidate_files"], 0)

    def test_changed_prediction_prevents_all_deletions(self):
        (self.score / "predictions.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "Receipt hash mismatch"):
            self.compact()
        self.assertTrue(all(p.exists() for p in self.payloads))
        self.assertFalse(self.receipt.exists())

    def test_changed_metrics_prevents_all_deletions(self):
        self.metrics.write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "Receipt hash mismatch"):
            self.compact()
        self.assertTrue(all(p.exists() for p in self.payloads))

    def test_failed_evaluation_prevents_cleanup(self):
        self.write(self.ev / "status.json", {"status": "ERROR"})
        with self.assertRaisesRegex(RuntimeError, "not committed"):
            self.compact()
        self.assertTrue(all(p.exists() for p in self.payloads))

    def test_links_are_not_followed(self):
        outside = self.payload(self.release / "outside.npz")
        link = self.cache.parent / "link.npz"
        link.symlink_to(outside)
        hard = self.cache.parent / "hard.npz"
        hard.hardlink_to(outside)
        self.compact()
        self.assertTrue(outside.exists() and link.is_symlink() and hard.exists())

    def test_interrupted_cleanup_recovers(self):
        original = Path.unlink
        calls = []
        def interrupted(path, *args, **kwargs):
            if path in self.payloads:
                calls.append(path)
                if len(calls) == 2:
                    raise OSError("synthetic interruption")
            return original(path, *args, **kwargs)
        with patch.object(Path, "unlink", interrupted):
            with self.assertRaisesRegex(OSError, "synthetic interruption"):
                self.compact()
        self.assertEqual(storage.read(self.receipt)["status"], "IN_PROGRESS")
        self.assertEqual(self.compact()["removed_files"], 4)
        self.assertTrue(all(not p.exists() for p in self.payloads))

    def test_tampered_cleanup_plan_is_refused(self):
        self.compact()
        plan = storage.read(self.receipt)
        plan["planned"][0]["path"] = "../outside.npz"
        storage.atomic_write(self.receipt, plan)
        with self.assertRaisesRegex(RuntimeError, "outside allowlist"):
            self.compact()

    def test_resume_uses_frozen_results_without_child_commands(self):
        with patch.object(runner, "RELEASE", self.release), patch.object(runner, "run_logged", side_effect=AssertionError("child invoked")):
            with contextlib.redirect_stdout(io.StringIO()):
                kept = runner.run_case(self.category, 1, "test", self.release, {}, self.release / "batch", "cuda:0", 2, 4, True, True)
                self.assertEqual(kept["cleanup"]["status"], "KEPT_BY_REQUEST")
                self.assertTrue(self.cache.exists())
                cleaned = runner.run_case(self.category, 1, "test", self.release, {}, self.release / "batch", "cuda:0", 2, 4, True, False)
                reused = runner.run_case(self.category, 1, "test", self.release, {}, self.release / "batch", "cuda:0", 2, 4, True, False)
                self.assertEqual(cleaned["cleanup"]["status"], "COMPLETE")
                self.assertEqual(reused["cleanup"]["candidate_files"], 0)
                self.assertEqual(reused["rows"], kept["rows"])

    def run_outer_resume(self, previous=None):
        import argparse
        import hashlib
        batch = self.release / "batch"
        owner = {"schema": "SCMR_EYECANDIES_OPEN_SOURCE_RUN_V1", "batch_id": "test",
                 "dataset_root": str(self.release), "hub_dir": str(self.release),
                 "categories": [self.category], "shots": [1], "seed": 42,
                 "device": "cuda:0", "torch_threads": 2, "min_free_gb": 4,
                 "capture_backend": "CUDA_FP64_M3DM_NORMAL_ALIGN_BLOCK9", "keep_intermediates": False}
        self.write(batch / "OWNER.json", owner)
        def signature(files):
            return {"files": files, "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}
        current = signature({runner.RUNNER_REL: "b" * 64, "src/core.py": "c" * 64})
        self.write(batch / "source_signature.json", previous or current)
        args = argparse.Namespace(dataset_root=str(self.release), hub_dir=str(self.release), seed=42,
                                  device="cuda:0", torch_threads=2, min_free_gb=4, categories=[self.category],
                                  shots=[1], batch_id="test", output=str(batch), resume=True,
                                  keep_intermediates=False, preflight_only=False)
        with patch.object(runner, "RELEASE", self.release), patch.object(runner, "source_signature", return_value=current),                 patch.object(runner, "prepare_category", return_value={"category": self.category}),                 patch.object(runner, "check_disk", return_value=20),                 patch.object(runner, "run_logged", side_effect=AssertionError("child invoked")):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.run(args), 0)
        result = storage.read(batch / "summary.json")["entries"][0]
        self.assertEqual(result["stages_run"], [])
        self.assertEqual(result["cleanup"]["candidate_files"], 0)
        self.assertEqual(result["cleanup"]["status"], "COMPLETE")
        self.assertEqual(storage.read(batch / "source_signature.json"), previous or current)
        return batch

    def test_full_runner_resume_after_cleanup(self):
        self.compact()
        self.run_outer_resume()

    def test_known_runner_upgrade_preserves_original_signature(self):
        import hashlib
        self.compact()
        files = {runner.RUNNER_REL: runner.LEGACY_RESUME_RUNNER_SHA256, "src/core.py": "c" * 64}
        previous = {"files": files, "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}
        batch = self.run_outer_resume(previous)
        self.assertEqual(storage.read(batch / "resume_source_compatibility.json")["status"], "PASS_KNOWN_RUNNER_ONLY_UPGRADE")

    def test_resume_signature_rejects_changed_math_or_forged_digest(self):
        import hashlib
        def signature(files):
            return {"files": files, "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}
        old = signature({runner.RUNNER_REL: runner.LEGACY_RESUME_RUNNER_SHA256, "src/core.py": "c" * 64})
        changed = signature({runner.RUNNER_REL: "b" * 64, "src/core.py": "d" * 64})
        self.assertFalse(runner.compatible_resume_signature(old, changed))
        new = signature({runner.RUNNER_REL: "b" * 64, "src/core.py": "c" * 64})
        self.assertTrue(runner.compatible_resume_signature(old, new))
        old["sha256"] = "0" * 64
        self.assertFalse(runner.compatible_resume_signature(old, new))

if __name__ == "__main__":
    unittest.main()
