"""Small synthetic fixtures for timing, score and map verification. No model needed."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import run_online_matrix as matrix


class OnlineOutputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.case = root / "offline"
        self.online = root / "online"
        self.case.mkdir()
        self.online.mkdir()
        sizes = patch.dict(matrix.SIZES, {"fixture": 2})
        sizes.start()
        self.addCleanup(sizes.stop)
        self.ids = ["test/b", "test/a"]
        self.maps = np.arange(2048, dtype=np.float16).reshape(2, 32, 32)
        self.cir = np.array([0.25, 0.75])
        self.umr = np.array([0.125, 0.375])
        # The offline table has a different storage order.
        np.savez(
            self.case / "predictions.npz",
            image_ids=np.array(self.ids[::-1]),
            m2j_pixel_maps=self.maps[::-1],
            g20_pixel_maps=self.maps[::-1],
        )
        matrix.save(
            self.case / "image_scores.csv",
            [
                dict(image_id=self.ids[i], method_name=method, image_score=score[i])
                for i in (1, 0)
                for method, score in [
                    ("E0", self.cir),
                    ("BBMA", self.cir),
                    ("CIR", self.cir),
                    ("UMR", self.umr),
                ]
            ],
        )
        self.save_predictions()
        self.timed = [
            dict(
                category="fixture",
                shot=1,
                seed=42,
                image_id=self.ids[i],
                repeat=r,
                image_score=self.cir[i],
                g20_score=self.umr[i],
                dino_forwards=3,
                query_retrieval_passes=4,
                feature_cache_used=False,
                raw_to_prediction_ms=10.0,
                wall_ms=11.0,
                peak_gpu_allocated_bytes=1048576,
                peak_gpu_reserved_bytes=2097152,
                **{n: 1.0 for n in matrix.PARTS}
            )
            for r in (1, 2, 3)
            for i in (0, 1)
        ]
        self.summary = dict(
            status="PASS",
            dataset="mvtec3d",
            category="fixture",
            shot=1,
            seed=42,
            images=2,
            timed_predictions=6,
            warmup_predictions=2,
            repeats=3,
            state_unchanged=True,
            test_feature_cache_used=False,
            reference_compared=True,
            different_umr_pixels=0,
            max_cir_error=0.0,
            max_umr_score_error=0.0,
            timing=dict(raw_to_prediction_ms=dict(mean_ms=10.0, p50_ms=10.0, p95_ms=10.0)),
            peak_gpu_allocated_mib=1.0,
        )

    def save_predictions(self):
        np.savez(
            self.online / "online_predictions.npz",
            image_ids=np.asarray(self.ids),
            image_scores=self.cir,
            g20_scores=self.umr,
            pixel_maps=self.maps,
        )

    def verify(self, order="paper"):
        matrix.write(self.online / "summary.json", self.summary)
        matrix.save(self.online / "timing.csv", self.timed)
        return matrix.verify(self.case, self.online, "fixture", 1, order)

    def test_both_pass_orders_and_offline_reindexing(self):
        _, item = self.verify()
        self.assertEqual(item["timed_predictions"], 6)
        self.assertEqual(item["max_cir_error"], 0.0)
        with self.assertRaisesRegex(ValueError, "pass order"):
            self.verify("zip")
        self.timed = self.timed[::2] + self.timed[1::2]
        self.assertEqual(self.verify("zip")[1]["different_pixels"], 0)
        with self.assertRaisesRegex(ValueError, "pass order"):
            self.verify()

    def test_repeated_pair_is_detected(self):
        self.timed[-1] = self.timed[-3]
        with self.assertRaisesRegex(ValueError, "pass order"):
            self.verify()

    def test_map_difference_is_detected_independently_of_summary(self):
        self.maps[0, 0, 0] = 42
        self.save_predictions()
        with self.assertRaisesRegex(ValueError, "maps differ"):
            self.verify()

    def test_repeated_score_is_checked(self):
        self.timed[4]["image_score"] += 0.00001
        with self.assertRaisesRegex(ValueError, "Repeated scores"):
            self.verify()

    def test_score_difference_exceeds_tolerance(self):
        self.cir[1] += 1e-6
        self.save_predictions()
        with self.assertRaisesRegex(ValueError, "Score mismatch"):
            self.verify()

    def test_query_cache_or_missing_forward_is_detected(self):
        for key, value in [
            ("feature_cache_used", True),
            ("dino_forwards", 2),
            ("query_retrieval_passes", 3),
        ]:
            with self.subTest(field=key), patch.dict(self.timed[0], {key: value}):
                with self.assertRaisesRegex(ValueError, "Prediction contract"):
                    self.verify()

    def test_malformed_timing_and_peak_are_detected(self):
        for key, value in [
            ("raw_to_prediction_ms", float("nan")),
            ("wall_ms", -1),
            ("raw_to_prediction_ms", 0),
            ("peak_gpu_reserved_bytes", 1),
        ]:
            with self.subTest(field=key, value=value), patch.dict(self.timed[0], {key: value}):
                with self.assertRaises(ValueError):
                    self.verify()

    def test_summary_values_are_recomputed(self):
        self.timed[0]["raw_to_prediction_ms"] += 1
        with self.assertRaisesRegex(ValueError, "Timing summary"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
