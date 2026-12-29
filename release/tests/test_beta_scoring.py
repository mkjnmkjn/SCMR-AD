"""Synthetic CPU contracts. Add release/src, release/tests and the scorer to PYTHONPATH."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from test_core_contract import fixture
from mmvad.methods.m2f.bank_builder import F10, F20, fixed_budget_banks, normalize
from scmr_ad.core import CORE_METHOD, G20, predict_case

from beta_scoring import MAIN_BETAS, validate_beta_grid, budget, make_bank, prepare_case, score_cir


class BetaTests(unittest.TestCase):
    def test_six_point_protocol(self):
        self.assertEqual(validate_beta_grid(), (0.0, .05, .10, .15, .20, .24))
        self.assertEqual(validate_beta_grid(["0", ".05", ".10", ".15", ".20", ".24"]), MAIN_BETAS)
        for grid in (MAIN_BETAS[:-1], MAIN_BETAS + (.24,), MAIN_BETAS[::-1],
                     (False,) + MAIN_BETAS[1:], MAIN_BETAS[:-1] + (.23,)):
            with self.assertRaises(ValueError):
                validate_beta_grid(grid)
        with self.assertRaises(ValueError):
            budget(100, 70, .23)

    def test_capacity_and_rounding(self):
        self.assertEqual(budget(50, 2, .05)["n_required"], 2)
        self.assertEqual(budget(1272, 380, .24)["n_required"], 305)
        self.assertEqual(budget(1424, 352, .24)["n_required"], 342)
        self.assertEqual(budget(1424, 341, .24)["status"], "INSUFFICIENT_RING")
        self.assertEqual(budget(10, 0, 0)["status"], "FEASIBLE")
        for beta in (-.1, 1.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                budget(10, 5, beta)
        with self.assertRaisesRegex(ValueError, "INSUFFICIENT_RING"):
            make_bank(np.eye(10), np.eye(10)[:1], "dowel", .24)

    def test_nested_and_zero(self):
        pool = np.eye(200, dtype=np.float32)
        old, ring = pool[:100], pool[100:]
        prev_core, prev_ring = set(range(100)), set()
        for beta in MAIN_BETAS:
            b, meta = make_bank(old, ring, "dowel", beta)
            ix = np.argmax(b, axis=1)
            self.assertEqual(len(set(ix)), len(old))
            core_ix, ring_ix = set(ix[ix < 100]), set(ix[ix >= 100])
            self.assertLessEqual(core_ix, prev_core)
            self.assertGreaterEqual(ring_ix, prev_ring)
            self.assertEqual(len(ring_ix), round(len(old)*beta))
            self.assertEqual(meta["n_core_kept"] + meta["n_ring_selected"], len(old))
            if beta == 0:
                self.assertEqual(core_ix, set(range(100)))
                self.assertFalse(ring_ix)
            prev_core, prev_ring = core_ix, ring_ix

    def test_bank_parity(self):
        gen = np.random.default_rng(115)
        old, ring = (normalize(gen.normal(size=(size, 768))) for size in (1272, 380))
        banks, details = fixed_budget_banks(old, ring, category="bagel", shot=1, seed=42, sample_seed=0)
        for beta, name in ((.1, F10), (.2, F20)):
            b, meta = make_bank(old, ring, "bagel", beta)
            self.assertEqual(meta["selection_seed"], details[name]["selection_seed"])
            self.assertEqual(b.dtype, banks[name].dtype)
            self.assertEqual(b.tobytes(), banks[name].tobytes())

    def test_default_cir_parity_and_zero_keeps_ring_queries(self):
        with tempfile.TemporaryDirectory() as d:
            bundle, capture = fixture(Path(d), 1)
            maps, rows, _ = predict_case(bundle, capture, "dowel", 1)
            case = prepare_case(bundle, capture, "dowel")
            arrays, _ = score_cir(case, .20)
            for key in ("image_ids", "common_masks", "valid_masks"):
                np.testing.assert_array_equal(arrays[key], maps[key])
            for name, method in (("image_scores", CORE_METHOD), ("umr_image_scores", G20)):
                expected = [r["image_score"] for r in rows if r["method"] == method]
                np.testing.assert_array_equal(arrays[name], expected)
            self.assertEqual(arrays["pixel_maps"].dtype, np.float16)
            for key in ("g20_pixel_maps", "m2j_pixel_maps"):
                np.testing.assert_array_equal(arrays["pixel_maps"], maps[key])
            zero, meta = score_cir(case, 0.0)
            self.assertEqual(meta["n_ring_selected"], 0)
            self.assertTrue((zero["valid_masks"] & ~zero["common_masks"]).any())
            np.testing.assert_array_equal(zero["valid_masks"], arrays["valid_masks"])

    def test_deterministic_and_independent_of_manifest_labels(self):
        with tempfile.TemporaryDirectory() as d:
            bundle, capture = fixture(Path(d), 1)
            case = prepare_case(bundle, capture, "dowel")
            target, meta = score_cir(case, .24)
            with np.load(bundle, allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
            items = json.loads(data["query_image_manifest_json"].item())
            for item in items:
                item["label"] = 777
                item["ground_truth"] = "ignored"
            data["query_image_manifest_json"] = np.array(json.dumps(items))
            np.savez(bundle, **data)
            case = prepare_case(bundle, capture, "dowel")
            for b in reversed(MAIN_BETAS):
                arrays, details = score_cir(case, b)
                self.assertEqual(details["geometry_sha256"], meta["geometry_sha256"])
                if b == .24:
                    self.assertEqual(details, meta)
                    for name in target:
                        np.testing.assert_array_equal(arrays[name], target[name])


if __name__ == "__main__":
    unittest.main()
