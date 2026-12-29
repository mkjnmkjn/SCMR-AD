"""Regression checks for the release comparison and timing helpers. No GPU or raw data."""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import compare_results as compare
from run_online_matrix import stats, PARTS


class TableChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.out = self.root / "audit"

    def fixture(self, kind):
        dest = self.root / kind
        dest.mkdir()
        if kind == "beta6":
            for p in (REPO / "docs/beta").glob("*.csv"):
                shutil.copyfile(p, dest / p.name)
        else:
            for p in (REPO / "docs/reproduction").glob(kind + "_*.csv"):
                shutil.copyfile(p, dest / p.name.removeprefix(kind + "_"))
        return dest

    def test_shuffled_rows_match_for_each_table(self):
        for name, count in [("mvtec3d", 720), ("eyecandies", 720), ("beta6", 360)]:
            d = self.fixture(name)
            p = d / ("metrics_by_category.csv" if name == "beta6" else "metrics_all.csv")
            compare.save(p, compare.load(p)[::-1])
            r = compare.compare(REPO, name, d, self.out)
            self.assertEqual(r["status"], "PASS")
            self.assertEqual(r["category"]["exact"], count)
            self.assertEqual(r["macro"]["exact"], count // 10)
            self.assertFalse(r["table_sha256"][p.name]["file_equal"])

    def test_reference_as_measurement_rejected(self):
        with self.assertRaisesRegex(ValueError, "independent"):
            compare.compare(REPO, "beta6", REPO / "docs/beta", self.out)

    def test_missing_or_duplicate_eyecandies_row(self):
        folder = self.fixture("eyecandies")
        f = folder / "metrics_all.csv"
        rows = compare.load(f)
        for bad in [rows[:-1], rows + [rows[-1]], rows[:-1] + [rows[0]]]:
            compare.save(f, bad)
            with self.assertRaises(ValueError):
                compare.compare(REPO, "eyecandies", folder, self.out)

    def test_nonfinite_and_out_of_range(self):
        folder = self.fixture("mvtec3d")
        f = folder / "metrics_all.csv"
        rows = compare.load(f)
        for value in ["nan", "inf", "-0.01", "100.0001"]:
            rows[0]["I_AUROC_pct"] = value
            compare.save(f, rows)
            with self.assertRaisesRegex(ValueError, "Invalid"):
                compare.compare(REPO, "mvtec3d", folder, self.out)

    def test_category_swap_without_mean_change(self):
        for kind in ["mvtec3d", "eyecandies"]:
            folder = self.fixture(kind)
            f = folder / "metrics_all.csv"
            rows = compare.load(f)
            a, b = [r for r in rows if r["shot"] == "1" and r.get("stage", r["method"]) == "CIR"][
                :2
            ]
            metric = "I_AUROC_pct"
            a[metric], b[metric] = b[metric], a[metric]
            compare.save(f, rows)
            report = compare.compare(REPO, kind, folder, self.out)
            self.assertEqual(report["status"], "REVIEW_DIFFERENCES")
            self.assertEqual(report["macro"]["exact"], 72)
            self.assertEqual(report["category"]["exact"], 718)

    def test_invalid_macro_or_view(self):
        d = self.fixture("eyecandies")
        m = d / "macro_by_shot_stage.csv"
        rows = compare.load(m)
        rows[0]["I_AUROC_pct"] = "0"
        compare.save(m, rows)
        with self.assertRaisesRegex(ValueError, "mean mismatch"):
            compare.compare(REPO, "eyecandies", d, self.out)
        f = d / "metrics_all.csv"
        rows = compare.load(f)
        rows[0]["rgb_view"] = "3"
        compare.save(f, rows)
        with self.assertRaisesRegex(ValueError, "View mismatch"):
            compare.compare(REPO, "eyecandies", d, self.out)

    def test_integer_budget(self):
        d = self.fixture("beta6")
        f = d / "capacity.csv"
        rows = compare.load(f)
        rows[0]["n_core_kept"] = str(int(rows[0]["n_core_kept"]) - 1)
        compare.save(f, rows)
        with self.assertRaisesRegex(ValueError, "Budget"):
            compare.compare(REPO, "beta6", d, self.out)

    def test_no_report_inside_input(self):
        d = self.fixture("mvtec3d")
        with self.assertRaisesRegex(ValueError, "separate"):
            compare.compare(REPO, "mvtec3d", d, d / "nested")
        self.assertFalse((d / "nested").exists())


class TimingChecks(unittest.TestCase):
    def test_sample_weighting_and_peak_memory(self):
        rows = [
            dict(
                raw_to_prediction_ms=x,
                peak_gpu_allocated_bytes=(j + 1) * 1048576,
                peak_gpu_reserved_bytes=8 * 1048576,
                **{p: 1 for p in PARTS}
            )
            for j, x in enumerate([10, 10, 10, 50])
        ]
        pooled = stats(rows)
        self.assertEqual(pooled["timed_predictions"], 4)
        self.assertEqual(pooled["mean_ms"], 20.0)
        self.assertEqual(pooled["p50_ms"], 10.0)
        self.assertAlmostEqual(pooled["p95_ms"], 44.0)
        self.assertEqual(pooled["fps"], 50.0)
        self.assertEqual(pooled["peak_gpu_allocated_mib"], 4)
        self.assertEqual(pooled["other_ms"], 14.0)


if __name__ == "__main__":
    unittest.main()
