import tempfile
import unittest
from pathlib import Path

from scmr_ad.datasets import DatasetRegistry, MVTec3D


class DatasetRegistryTests(unittest.TestCase):

    def make_dataset(self, root):
        category = "dowel"

        support = root / category / "train/good"
        query = root / category / "test/good"

        for folder in (support, query):
            (folder / "rgb").mkdir(parents=True)
            (folder / "xyz").mkdir(parents=True)

        for i in range(4):
            (support / "rgb" / f"{i:03d}.png").touch()
            (support / "xyz" / f"{i:03d}.npy").touch()

        (query / "rgb" / "000.png").touch()
        (query / "xyz" / "000.npy").touch()

    def test_mvtec_registered(self):
        self.assertIn("mvtec3d", DatasetRegistry.available())

    def test_create_returns_existing_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = DatasetRegistry.create("mvtec3d", tmp)
            self.assertIsInstance(dataset, MVTec3D)

    def test_first_k_support_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_dataset(root)

            dataset = DatasetRegistry.create("mvtec3d", root)

            support = dataset.support("dowel", 2)

            self.assertEqual(len(support), 2)
            self.assertEqual(
                [x.rgb.name for x in support],
                ["000.png", "001.png"],
            )

            self.assertEqual(
                [x.image_id for x in support],
                [
                    "dowel/train/good/000.png",
                    "dowel/train/good/001.png",
                ],
            )

    def test_query_identity_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_dataset(root)

            dataset = DatasetRegistry.create("mvtec3d", root)
            query = dataset.query("dowel")

            self.assertEqual(len(query), 1)
            self.assertEqual(
                query[0].image_id,
                "dowel/test/good/000.png",
            )

    def test_unknown_dataset_fails_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(
                ValueError, "Unknown dataset"
            ):
                DatasetRegistry.create("unknown", tmp)

    def test_missing_root_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"

            with self.assertRaises(FileNotFoundError):
                DatasetRegistry.create("mvtec3d", missing)


if __name__ == "__main__":
    unittest.main()
