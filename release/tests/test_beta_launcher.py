"""Parent/worker recovery boundaries for the release launcher. No benchmark or GPU."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("release_beta_launcher",
                                             Path(__file__).resolve().parents[2] / "run_beta.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
runtime = launcher.runtime


class LauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name).resolve()
        self.parent = self.out / "default/bagel"
        self.case = self.parent / "cases/bagel_k1_seed42"
        self.args = SimpleNamespace(output=self.out, resume=True, dataset_root=self.out / "raw")
        runtime.write_json(self.out / "run.json", {"config": {}, "signature": launcher.driver.object_sha({})})

    def state(self, status, category="bagel"):
        runtime.write_json(self.parent / "summary.json",
                           dict(schema=runtime.RUN_SCHEMA, requested_cases=[dict(category=category, shot=1)],
                                status=status, seed=42))
        runtime.write_json(self.case / "case_summary.json", {"status": "PASS"})

    def test_no_worker_or_successful_parent_is_left_to_driver(self):
        self.assertFalse(launcher.pending_parent(self.out, "bagel"))
        self.state("PASS")
        with patch.object(launcher, "finish_default") as fn:
            launcher.recover(self.args)
            fn.assert_not_called()

    def test_release_entry_passes_the_fixed_grid_to_the_original_driver(self):
        for extra in ([], ["--resume"]):
            argv = ["run_beta.py", "--dataset-root", str(self.out), "--hub-dir", str(self.out),
                    "--output", str(self.out.parent / (self.out.name + "_unused")), *extra]
            with patch.object(launcher.sys, "argv", argv), patch.object(launcher.signal, "signal"), \
                    patch.object(launcher.driver, "run") as run:
                launcher.main()
                args = run.call_args.args[0]
                self.assertEqual(args.betas, launcher.driver.MAIN_BETAS)
                self.assertEqual(args.resume, bool(extra))
                self.assertFalse(args.output.exists())

    def test_pending_parent_requires_resume_and_matching_binding(self):
        self.state("RUNNING")
        with patch.object(launcher.driver, "configuration", return_value={}), \
                patch.object(launcher, "finish_default") as fn:
            self.args.resume = False
            launcher.recover(self.args)
            fn.assert_not_called()
            self.args.resume = True
            launcher.recover(self.args)
            fn.assert_called_once_with(self.args, "bagel")
            runtime.write_json(self.out / "run.json", {"config": {}, "signature": "bad"})
            with self.assertRaisesRegex(RuntimeError, "signature mismatch"):
                launcher.recover(self.args)
            self.assertEqual(fn.call_count, 1)

    def test_rejects_wrong_category_unknown_state_and_links(self):
        self.state("INTERRUPTED", "cookie")
        with self.assertRaisesRegex(RuntimeError, "different run"):
            launcher.pending_parent(self.out, "bagel")
        self.state("unexpected")
        with self.assertRaisesRegex(RuntimeError, "Unknown parent"):
            launcher.pending_parent(self.out, "bagel")
        (self.out / "default/tire").symlink_to(self.parent, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "Unexpected link"):
            launcher.pending_parent(self.out, "tire")

    def test_changed_raw_manifest_cannot_launch_work(self):
        self.state("INTERRUPTED")
        runtime.write_json(self.out / "inputs/bagel.json", {"sha256": "prior"})
        with patch.object(launcher.driver, "raw_inventory", return_value={"sha256": "changed"}), \
                patch.object(launcher.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "inventory changed"):
                launcher.finish_default(self.args, "bagel")
            run.assert_not_called()

    def test_damaged_receipt_cannot_launch_work(self):
        self.state("FAILED")
        inv = {"stat_signature": "fixed"}
        runtime.write_json(self.out / "inputs/bagel.json", inv)
        runtime.write_json(self.parent / "run_metadata.json", {"signature": "expected"})
        runtime.write_json(self.case / "case_summary.json",
                           dict(category="bagel", shot=1, seed=42, status="PASS", signature="expected",
                                input_signature="fixed", prediction_receipt_sha256="damaged"))
        for name in ("capture_receipt.json", "prediction_receipt.json", "evaluation_receipt.json",
                     "predictions.npz", "image_scores.csv", "metrics.csv"):
            (self.case / name).write_bytes(b"fixture")
        with patch.object(launcher.driver, "raw_inventory", return_value=inv), \
                patch.object(launcher.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "Unverified worker"):
                launcher.finish_default(self.args, "bagel")
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()

