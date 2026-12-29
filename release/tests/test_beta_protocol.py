"""CPU tests for completeness, data binding and recovery of the fixed sweep."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_core_contract import fixture
from beta_protocol import (MAIN_BETAS, CATEGORIES, METRICS, SIZES, PROTOCOL, enforce, tag,
                           freeze_all, commit, restore, inspect_prediction)
from beta_evaluation import aggregate, verify_queries
from run_beta_sensitivity import arguments
from scmr_ad.runtime import run_lock


def synthetic_rows():
    return [dict(category=c, beta=tag(b), shot=1, seed=42, sample_seed=0,
                 n_images=SIZES[c], method="CIR", status="PASS", protocol=PROTOCOL,
                 **{m: i+10*b for m in METRICS})
            for i, c in enumerate(CATEGORIES) for b in MAIN_BETAS]


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        parent = tempfile.TemporaryDirectory()
        self.addCleanup(parent.cleanup)
        self.root = Path(parent.name)

    def test_category_mean_and_paired_delta_direction(self):
        macro, delta = aggregate(synthetic_rows())
        self.assertEqual(len(macro), 6)
        self.assertEqual(macro[0]["I_AUROC_pct"], 4.5)
        self.assertEqual(macro[4]["I_AUROC_pct"], 6.5)
        self.assertEqual(len(delta), 60)
        self.assertEqual(delta[0]["I_AUROC_pp"], -2.)

    def test_reject_partial_duplicate_and_nonfinite(self):
        rows = synthetic_rows()
        for data in (rows[:-1], rows + rows[:1], rows[1:]+[rows[1]],
                     [r for r in rows if r["category"] != "bagel"]):
            with self.assertRaises(RuntimeError):
                aggregate(data)
        for change in (dict(seed=41), dict(method="UMR"), dict(n_images=1), dict(status="PENDING"),
                       dict(P_AUROC_pct=float("nan")), dict(AUPRO_01_pct=101)):
            with self.assertRaises(RuntimeError):
                aggregate([{**rows[0], **change}, *rows[1:]])

    def test_query_identity_and_support(self):
        inventories = {c: dict(query_ids=list(range(SIZES[c])), support_id=c) for c in CATEGORIES}
        rows = [dict(beta=tag(b), category=c, support_id=c, image_id=i, CIR_score=0, UMR_score=0)
                for c in CATEGORIES for b in MAIN_BETAS for i in inventories[c]["query_ids"]]
        verify_queries(rows, inventories)
        for wrong in (dict(support_id="error"), dict(image_id=1), dict(image_id=-1)):
            with self.assertRaises(RuntimeError):
                verify_queries([{**rows[0], **wrong}, *rows[1:]], inventories)

    def test_reject_changed_signature_or_corruption(self):
        p = self.root / "status.json"
        binding = dict(beta="0.20", category="bagel", inputs="content", run="code")
        commit(p, binding, {"value": 23})
        for key in binding:
            with self.assertRaises(RuntimeError):
                restore(p, {**binding, key: "different"})
        p.write_text(p.read_text().replace("23\n", "24\n"))
        with self.assertRaises(RuntimeError):
            restore(p, binding)

    def test_no_rebinding_and_exclusive_lock(self):
        p = self.root / "bound.json"
        enforce(p, [1, 2])
        with self.assertRaises(RuntimeError):
            enforce(p, [2, 1])
        with run_lock(self.root):
            with self.assertRaises(RuntimeError):
                with run_lock(self.root):
                    self.fail("second writer admitted")

    def test_cli_rejects_partial_grid_on_resume(self):
        with self.assertRaises(ValueError):
            arguments(["--dataset-root", ".", "--output", "out", "--hub-dir", ".",
                       "--resume", "--betas", "0.00", "0.20"])

    def test_interrupted_resume_then_resume_without_shards(self):
        bundle, manifest = fixture(self.root / "capture", 1)
        path = self.root / "levels"
        args = (path, {"category": "dowel"}, dict(bundle=bundle, capture_manifest=manifest),
                dict(query_ids=[f"dowel/test/good/00{i}.png" for i in range(2)],
                     support_id="dowel/train/good/000.png"))
        def pause(stage, beta):
            if stage == "prediction_frozen" and beta == "0.05":
                raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            freeze_all(*args, pause)
        history = []
        def log(stage, beta):
            history.append(stage)
        plan, predictions = freeze_all(*args, log)
        self.assertEqual(history.count("reuse_prediction"), 2)
        self.assertEqual(history.count("prediction_frozen"), 4)
        manifest.unlink()
        with patch("beta_protocol.prepare_case", side_effect=AssertionError("capture required")):
            freeze_all(*args, log)
        self.assertEqual(history.count("reuse_prediction"), 8)
        bad = predictions["0.00"].copy()
        bad["valid_masks"] = bad["common_masks"]
        with self.assertRaises(RuntimeError):
            inspect_prediction(bad, plan["query_ids"])
        with (path/"0.20"/"prediction.npz").open("ab") as f:
            f.write(b"corrupt")
        with self.assertRaisesRegex(RuntimeError, "Frozen NPZ changed"):
            freeze_all(*args, log)


if __name__ == "__main__":
    unittest.main()

