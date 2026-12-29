import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scmr_ad.review import export_review, LOG_TAIL


class ReviewExportTests(unittest.TestCase):
    def test_exports_failure_and_success_evidence_without_heavy_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "summary.json").write_text('{"status":"FAILED"}\n')
            case = root / "cases/bagel_k1_seed42"
            case.mkdir(parents=True)
            (case / "case_failure.json").write_text('{"error":"test"}\n')
            (case / "run.log").write_text("Traceback: test error\n")
            (case / "predictions.npz").write_bytes(b"not exported")
            raw = case / "scratch/results/example/raw_capture/k1"
            raw.mkdir(parents=True)
            (raw / "secret.txt").write_text("raw is excluded")
            paths = export_review(root)
            with zipfile.ZipFile(paths["zip"]) as archive:
                self.assertIsNone(archive.testzip())
                self.assertIn("summary.json", archive.namelist())
                self.assertIn("cases/bagel_k1_seed42/case_failure.json", archive.namelist())
                self.assertFalse(any("predictions.npz" in n or "secret.txt" in n for n in archive.namelist()))
            text = Path(paths["txt"]).read_text()
            self.assertIn("Traceback: test error", text)
            self.assertIn('"status":"FAILED"', text)
            (root / "summary.json").write_text('{"status":"PASS"}\n')
            export_review(root)
            with zipfile.ZipFile(paths["zip"]) as archive:
                self.assertEqual(json.loads(archive.read("summary.json"))["status"], "PASS")

    def test_symlink_skipped_and_log_tail_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "run"
            case = root / "cases/bagel_k1_seed42"
            case.mkdir(parents=True)
            external = Path(temporary) / "outside.txt"
            external.write_text("outside data")
            (case / "outside.txt").symlink_to(external)
            (case / "run.log").write_bytes(b"A" * (LOG_TAIL + 100) + b"FINAL ERROR\n")
            paths = export_review(root)
            with zipfile.ZipFile(paths["zip"]) as archive:
                self.assertNotIn("cases/bagel_k1_seed42/outside.txt", archive.namelist())
                manifest = json.loads(archive.read("EXPORT_MANIFEST.json"))
                self.assertEqual(manifest["files"][0]["mode"], "log_tail")
                self.assertTrue(archive.read("cases/bagel_k1_seed42/run.log").endswith(b"FINAL ERROR\n"))
                self.assertTrue(manifest["skipped"])


if __name__ == "__main__":
    unittest.main()
