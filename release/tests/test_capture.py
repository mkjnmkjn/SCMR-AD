"""CPU-only checks for capture recovery, owned paths, and explicit resources.

GPU execution is mocked. Synthetic shard containers exercise the orchestration
contract, not feature values, NumPy arrays, or numerical equivalence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scmr_ad import capture


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + chr(10), encoding="utf-8")


def completed_capture_fixture(case_dir, category, shot):
    """Produce consistent synthetic receipts and container indexes, without GPU."""
    paths = capture.capture_paths(case_dir, category, shot)
    raw = Path(paths["raw_capture_dir"])
    raw.mkdir(parents=True)
    support_records = []
    query_records = []
    for kind in ("support", "query"):
        for branch in ("rgb", "geometry"):
            records = support_records if kind == "support" else query_records
            for index in range(4 * shot if kind == "support" else 2):
                path = raw / kind / branch / f"{index}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(path, "w") as archive:
                    for member in ("features.npy", "mask.npy", "metadata_json.npy"):
                        archive.writestr(member, b"synthetic-container-only; not array data")
                record = {"split": "train" if kind == "support" else "test",
                          "branch": branch, "path": str(path)}
                if kind == "support":
                    record.update(source_id=f"{category}/train/good/{index // 4:03d}.png",
                                  angle=(0, 90, 180, 270)[index % 4])
                else:
                    record.update(image_id=f"{category}/test/good/{index:03d}.png")
                records.append(record)
    calls = {"support_rgb": 4 * shot, "support_geometry": 4 * shot,
             "query_rgb": 2, "query_geometry": 2}
    write_json(Path(paths["capture_manifest"]), {
        "category": category, "calls": calls,
        "support_records": support_records, "query_records": query_records,
    })
    bundle = Path(paths["bundle"])
    bundle.parent.mkdir(parents=True)
    bundle.write_bytes(b"synthetic bundle for receipt binding")
    runtime = {
        "status": "PASS_STRICT_K_FEATURE_CAPTURE", "category": category,
        "shot": shot, "seed_namespace": 42,
        "parent_bundle_sha256": capture._sha(bundle), "parent_bundle_bytes": bundle.stat().st_size,
        "capture_manifest_sha256": capture._sha(Path(paths["capture_manifest"])),
        "capture_calls": calls, "expected_capture_calls": calls,
    }
    receipts = Path(paths["receipt_dir"])
    write_json(receipts / "runtime_receipt.json", runtime)
    write_json(receipts / "status.json", {
        "status": runtime["status"], "shot": shot, "bundle_sha256": capture._sha(bundle),
    })
    write_json(receipts / "bundle_receipt.json", {
        "bundle_sha256": capture._sha(bundle), "bundle_bytes": bundle.stat().st_size,
    })
    for name in ("depth_state_receipt.json", "view_manifest.json", "source_hashes.json",
                 "capture_manifest_summary.json"):
        write_json(receipts / name, {})
    return paths


class CaptureRecoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.case = self.root / "case"
        self.dataset = self.root / "dataset"
        (self.dataset / "bagel/train/good").mkdir(parents=True)
        self.hub = self.root / "hub"
        self.repo = self.hub / "facebookresearch_dinov2_main"
        self.checkpoint = self.hub / "checkpoints/dinov2_vitb14_pretrain.pth"
        self.checkpoint.parent.mkdir(parents=True)
        self.checkpoint.write_bytes(b"synthetic local checkpoint")
        hub_hashes = {}
        for relative in capture.HUB_SHA256:
            path = self.repo / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(relative, encoding="utf-8")
            hub_hashes[relative] = capture._sha(path)
        for name, value in (
            ("HUB_SHA256", hub_hashes),
            ("DINO_SHA256", capture._sha(self.checkpoint)),
        ):
            patcher = patch.object(capture, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        self.gpu_calls = []
        self.hub_state = {"directory": "original-hub-directory"}
        self.original_load = lambda *args, **kwargs: ("original-load", args, kwargs)
        self.original_state_load = lambda *args, **kwargs: ("original-state-load", args, kwargs)
        self.torch = types.ModuleType("torch")
        self.torch.cuda = types.SimpleNamespace(is_available=lambda: True, set_device=lambda device: None)
        self.torch.hub = types.SimpleNamespace(
            get_dir=lambda: self.hub_state["directory"],
            set_dir=lambda directory: self.hub_state.update(directory=directory),
            load=self.original_load,
            load_state_dict_from_url=self.original_state_load,
        )

        frontend_root = capture._frontend_root()
        frontend = types.ModuleType("scmr_ad_frontend")
        frontend.__path__ = [str(frontend_root)]
        frontend.__file__ = str(frontend_root / "__init__.py")
        geometry = types.ModuleType("scmr_ad_frontend.geometry")
        geometry.__path__ = [str(frontend_root / "geometry")]
        geometry.__file__ = str(frontend_root / "geometry/__init__.py")
        frontend.geometry = geometry
        self.capture_module = types.ModuleType("scmr_ad_frontend.capture_d2d_v2")
        self.capture_module.__file__ = str(frontend_root / "capture_d2d_v2.py")
        self.capture_module.run_one_shot = self.fake_capture
        frontend.capture_d2d_v2 = self.capture_module
        modules = {
            "torch": self.torch, "scmr_ad_frontend": frontend,
            "scmr_ad_frontend.geometry": geometry,
            "scmr_ad_frontend.capture_d2d_v2": self.capture_module,
        }
        for name in ("dataset", "base_cache", "depth_cache", "materializers"):
            module = types.ModuleType("scmr_ad_frontend.geometry." + name)
            module.__file__ = str(frontend_root / "geometry" / (name + ".py"))
            module.reset_runtime_stats = lambda: None
            setattr(geometry, name, module)
            modules[module.__name__] = module
        patcher = patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)

    def fake_capture(self, scratch, run_id, shot, dataset, device, *, category):
        self.assertEqual(run_id, "release")
        self.assertEqual(dataset, self.dataset.resolve())
        self.assertEqual(device, "cuda")
        self.gpu_calls.append((category, shot))
        completed_capture_fixture(scratch.parent, category, shot)

    def run_capture(self, shot=1):
        return capture.capture_case(self.case, self.dataset, self.hub, "bagel", shot, "cuda")

    def assert_hub_restored(self):
        self.assertEqual(self.hub_state["directory"], "original-hub-directory")
        self.assertIs(self.torch.hub.load, self.original_load)
        self.assertIs(self.torch.hub.load_state_dict_from_url, self.original_state_load)

    def test_fresh_capture_commits_receipt_and_strict_json(self):
        result = self.run_capture()
        self.assertEqual(result["status"], "CAPTURE_COMPLETE")
        self.assertFalse(result["reused"])
        self.assertEqual(self.gpu_calls, [("bagel", 1)])
        self.assertEqual(result["outputs"]["raw_shard_count"], 12)
        self.assertEqual(Path(result["capture_manifest_copy"]).read_bytes(),
                         Path(result["capture_manifest"]).read_bytes())
        raw = (self.case / "capture_receipt.json").read_bytes()
        self.assertTrue(raw.endswith(bytes([10])))
        self.assertFalse(raw.endswith(b"\\n"))
        self.assertEqual(json.loads(raw)["status"], "CAPTURE_COMPLETE")
        self.assert_hub_restored()

    def test_complete_capture_resumes_without_gpu(self):
        first = self.run_capture()
        with patch.object(self.capture_module, "run_one_shot", side_effect=AssertionError("GPU capture reran")):
            reused = self.run_capture()
        self.assertTrue(reused["reused"])
        self.assertEqual(reused["outputs"], first["outputs"])
        self.assertEqual(self.gpu_calls, [("bagel", 1)])

    def test_completed_runtime_recovers_missing_receipt_without_gpu(self):
        first = self.run_capture()
        (self.case / "capture_receipt.json").unlink()
        with patch.object(self.capture_module, "run_one_shot", side_effect=AssertionError("GPU capture reran")):
            recovered = self.run_capture()
        self.assertTrue(recovered["reused"])
        self.assertTrue(recovered["recovered_after_capture"])
        self.assertEqual(recovered["outputs"], first["outputs"])

    def test_partial_attempt_is_preserved_before_fresh_capture(self):
        def fail_mid_capture(scratch, *args, **kwargs):
            (scratch / "partial.bin").write_bytes(b"keep this interrupted attempt")
            raise RuntimeError("simulated capture interruption")
        with patch.object(self.capture_module, "run_one_shot", side_effect=fail_mid_capture):
            with self.assertRaisesRegex(RuntimeError, "simulated capture interruption"):
                self.run_capture()
        self.assert_hub_restored()
        result = self.run_capture()
        saved = list((self.case / "attempts").glob("*/scratch/partial.bin"))
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0].read_bytes(), b"keep this interrupted attempt")
        self.assertTrue((saved[0].parent / "OWNER.json").is_file())
        self.assertEqual(result["status"], "CAPTURE_COMPLETE")
        self.assertEqual(self.gpu_calls, [("bagel", 1)])

    def test_different_shot_does_not_overwrite_completed_case(self):
        self.run_capture()
        before = (self.case / "capture_receipt.json").read_bytes()
        with self.assertRaisesRegex(RuntimeError, "configuration or implementation changed"):
            self.run_capture(shot=2)
        self.assertEqual((self.case / "capture_receipt.json").read_bytes(), before)
        self.assertEqual(self.gpu_calls, [("bagel", 1)])
        self.assertFalse((self.case / "attempts").exists())

    def test_unowned_scratch_is_neither_deleted_nor_moved(self):
        scratch = self.case / "scratch"
        scratch.mkdir(parents=True)
        (scratch / "important.bin").write_bytes(b"unowned")
        with self.assertRaisesRegex(RuntimeError, "not owned"):
            self.run_capture()
        self.assertEqual((scratch / "important.bin").read_bytes(), b"unowned")
        self.assertEqual(self.gpu_calls, [])
        self.assertFalse((self.case / "attempts").exists())

    def test_local_hub_checks_source_and_checkpoint_bytes(self):
        valid = capture._validate_hub(self.hub)
        self.assertEqual(valid["checkpoint"], str(self.checkpoint))
        self.checkpoint.write_bytes(b"a different checkpoint")
        with self.assertRaisesRegex(RuntimeError, "different DINOv2 checkpoint"):
            capture._validate_hub(self.hub)
        self.checkpoint.write_bytes(b"synthetic local checkpoint")
        (self.repo / "hubconf.py").write_text("changed source", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "Hub source differs"):
            capture._validate_hub(self.hub)

    def test_hub_blocks_network_and_restores_state_on_exception(self):
        with self.assertRaisesRegex(ValueError, "caller interruption"):
            with capture._local_hub(self.hub):
                self.assertEqual(self.hub_state["directory"], str(self.hub))
                value = self.torch.hub.load(self.repo, "dinov2_vitb14", source="local")
                self.assertEqual(value[0], "original-load")
                with self.assertRaisesRegex(RuntimeError, "configured local"):
                    self.torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
                with self.assertRaisesRegex(RuntimeError, "automatic downloads are disabled"):
                    self.torch.hub.load_state_dict_from_url("https://example.invalid/other.pth")
                raise ValueError("caller interruption")
        self.assert_hub_restored()

    def test_legacy_module_file_origin_is_rejected(self):
        legacy = types.ModuleType("innocent_module_name")
        legacy.__file__ = str(self.root / "frontend_compat/source/old.py")
        with patch.dict(sys.modules, {legacy.__name__: legacy}):
            with self.assertRaisesRegex(RuntimeError, "Legacy runtime modules were loaded"):
                capture._import_provenance()


class PackagedResourceTests(unittest.TestCase):
    def test_frozen_manifest_and_all_category_configs_are_packaged(self):
        from scmr_ad_frontend import historical_fingerprints
        path = historical_fingerprints.manifest_path()
        self.assertTrue(path.resolve().is_relative_to(capture._frontend_root().resolve()))
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         historical_fingerprints.MANIFEST_SHA256)
        with patch.object(Path, "home", side_effect=AssertionError("home directory was consulted")):
            payload = historical_fingerprints.load_manifest()
        self.assertEqual(len(payload["source_hashes"]), 58)
        self.assertEqual(len(payload["cache_signature_fingerprints"]), 6)
        root = capture._frontend_root() / "resources/configs"
        for directory in ("mvtec3d_v16_6g1", "mvtec3d_v16_5r21"):
            paths = list((root / directory).glob("*.json"))
            self.assertEqual({path.stem for path in paths}, set(capture.CATEGORIES))
            for path in paths:
                self.assertIsInstance(json.loads(path.read_text(encoding="utf-8")), dict)
        reference = json.loads((capture._frontend_root() / "resources/capture_source_hashes_v1.json").read_text(encoding="utf-8"))
        self.assertEqual(reference["kind"], "FROZEN_HISTORICAL_REFERENCE")
        self.assertEqual(len(reference["source_hashes"]), 14)


if __name__ == "__main__":
    unittest.main()
