import json
import tempfile
import unittest
import sys
from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE_ROOT / "src"))

from scmr_ad.experiment_config import load_experiment_config


class ExperimentConfigTests(unittest.TestCase):

    def fixture(self, root):
        (root / "data").mkdir()
        (root / "hub").mkdir()
        (root / "configs/mvtec3d").mkdir(parents=True)

        protocol = {
            "schema": "SCMR_AD_VALIDATED_PROTOCOL_V1",
            "dataset": "mvtec3d"
        }
        (root / "configs/mvtec3d_firstk_seed42.json").write_text(
            json.dumps(protocol)
        )

        cfg = {
            "schema": "SCMR_EXPERIMENT_CONFIG_V1",
            "experiment": {
                "name": "test",
                "protocol_config": "configs/mvtec3d_firstk_seed42.json"
            },
            "dataset": {"name": "mvtec3d", "root": "data"},
            "frontend": {"hub_dir": "hub"},
            "sampling": {
                "protocol": "first_k",
                "categories": ["bagel"],
                "shots": [1, 2, 4],
                "seeds": [42]
            },
            "runtime": {
                "device": "cpu",
                "torch_threads": 2,
                "min_free_gb": 2,
                "resume": False,
                "keep_intermediates": False
            },
            "output": {
                "root": "experiments",
                "run_name": "test"
            }
        }
        path = root / "configs/mvtec3d/experiment.json"
        path.write_text(json.dumps(cfg))
        return path, cfg

    def test_config_maps_to_runtime_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = self.fixture(Path(tmp))
            argv = load_experiment_config(path)

            self.assertIn("--dataset-root", argv)
            self.assertIn("--hub-dir", argv)
            self.assertIn("--categories", argv)
            self.assertIn("--shots", argv)
            self.assertIn("--experiment-config-sha256", argv)

    def test_seed_43_rejected_for_first_k(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, cfg = self.fixture(Path(tmp))
            cfg["sampling"]["seeds"] = [43]
            path.write_text(json.dumps(cfg))

            with self.assertRaisesRegex(ValueError, "seed 42"):
                load_experiment_config(path)

    def test_unknown_dataset_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, cfg = self.fixture(Path(tmp))
            cfg["dataset"]["name"] = "eyecandies"
            path.write_text(json.dumps(cfg))

            with self.assertRaisesRegex(ValueError, "only"):
                load_experiment_config(path)

    def test_invalid_shot_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, cfg = self.fixture(Path(tmp))
            cfg["sampling"]["shots"] = [1, 3]
            path.write_text(json.dumps(cfg))

            with self.assertRaisesRegex(ValueError, "Shots"):
                load_experiment_config(path)

    def test_config_digest_changes_when_config_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, cfg = self.fixture(Path(tmp))
            first = load_experiment_config(path)

            cfg["runtime"]["device"] = "cuda:0"
            path.write_text(json.dumps(cfg))
            second = load_experiment_config(path)

            a = first[first.index("--experiment-config-sha256") + 1]
            b = second[second.index("--experiment-config-sha256") + 1]
            self.assertNotEqual(a, b)


if __name__ == "__main__":
    unittest.main()
