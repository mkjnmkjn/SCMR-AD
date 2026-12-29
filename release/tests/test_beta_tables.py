"""Offline regression tests for the published six-point tables."""
import csv
import shutil
import tempfile
import unittest
from pathlib import Path

from verify_beta_results import verify, read


class TableTests(unittest.TestCase):
    tables = Path(__file__).resolve().parents[2] / "docs/beta"

    def test_recompute_published_macros(self):
        result = verify(self.tables)
        self.assertEqual((result["cells"], result["macro_rows"]), (60, 6))
        self.assertTrue(result["ordered_means_exact"])

    def invalid_copy(self, filename, edit):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for file in self.tables.glob("*.csv"):
                shutil.copyfile(file, root / file.name)
            target = root / filename
            rows = read(target)
            edit(rows)
            with target.open("w", newline="", encoding="utf8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            with self.assertRaises(ValueError):
                verify(root)

    def test_reject_changed_capacity_and_delta(self):
        self.invalid_copy("capacity.csv", lambda r: r[0].update(n_ring_selected="1"))
        self.invalid_copy("paired_delta_vs_default.csv", lambda r: r[0].update(P_AUROC_pp="101"))

    def test_reject_wrong_population_and_rounded_replacement(self):
        self.invalid_copy("metrics_by_category.csv", lambda r: r.pop())
        self.invalid_copy("macro_10.csv", lambda r: r[0].update(n_images="1196"))
        self.invalid_copy("macro_10.csv", lambda r: r[0].update(
            I_AUROC_pct=f"{float(r[0]['I_AUROC_pct']):.0f}"))


if __name__ == "__main__":
    unittest.main()

