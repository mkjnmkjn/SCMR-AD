"""SCMR-AD final optimized single-sample raw RGB+organized-XYZ online predictor.

Normal-only support calibration and BBMA memory construction occur during
state export. State and DINO model loading are outside predict_one() timing.
No test-feature cache is read or written by this module.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .provenance import verify_scoring_source
from .alignment import alignment_torch

from mmvad.methods.e0.calibration import EvidenceCalibrator
from mmvad.methods.e0.scoring import make_map, top_mean as e0_top_mean
from mmvad.methods.m2g.unified_bank import knn_distance
from scmr_ad.util import check
from .scoring import _score_g20_reusing_geometry


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _verify_state_files(state_dir: Path, manifest: dict) -> None:
    files = manifest.get("files", {})
    required = {
        "memory_banks.npz",
        "calibration.json",
        "geometry_state.json",
        "support_provenance.json",
    }
    if set(files) != required:
        raise RuntimeError(f"Deployment state file set mismatch: {sorted(files)}")
    for name, info in files.items():
        path = state_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(info["bytes"]):
            raise RuntimeError(f"Deployment state size mismatch: {name}")
        if _sha256(path) != str(info["sha256"]):
            raise RuntimeError(f"Deployment state SHA256 mismatch: {name}")


def _verify_dino_runtime(geometry_state: dict, hub_dir: Path):
    import torch
    from scmr_ad.capture import _validate_hub, DINO_SHA256
    hub_dir = hub_dir.expanduser().resolve()
    validated = _validate_hub(hub_dir)
    audit = geometry_state["dino_runtime_load_audit"]
    repo = hub_dir / "facebookresearch_dinov2_main"
    hashes = audit.get("repo_hashes", {})
    if not hashes:
        raise RuntimeError("Missing source provenance in deployment state")
    for rel, expected in hashes.items():
        path = (repo / rel).resolve()
        if not path.is_relative_to(repo.resolve()) or not path.is_file() or _sha256(path) != expected:
            raise RuntimeError("DINOv2 source hash mismatch: " + rel)
    if geometry_state["dino_checkpoint_candidate"].get("sha256") != DINO_SHA256:
        raise RuntimeError("Deployment state uses a different DINOv2 checkpoint")
    torch.hub.set_dir(str(hub_dir))
    return validated


class SCMRADPredictor:
    """Loaded deployment state plus frozen frontend models; one raw sample per call."""

    @classmethod
    def load(
        cls,
        *,
        state_dir: str | Path,
        hub_dir: str | Path | None = None,
        rgb_root: str | Path,
        xyz_root: str | Path,
        device: str = "cuda",
        config_dir: str | Path | None = None,
    ) -> "SCMRADPredictor":
        import torch

        self = cls()
        self.state_dir = Path(state_dir).expanduser().resolve()
        self.rgb_root = Path(rgb_root).expanduser().resolve()
        self.xyz_root = Path(xyz_root).expanduser().resolve()
        self.device = str(device)
        if not self.device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("Final online predictor requires CUDA")
        self.device = str(torch.device(self.device) if torch.device(self.device).index is not None else torch.device("cuda", torch.cuda.current_device()))
        torch.cuda.set_device(self.device)
        hub_dir = Path(hub_dir or torch.hub.get_dir()).expanduser().resolve()

        manifest_path = self.state_dir / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("format") != "SCMR_AD_DEPLOYMENT_STATE_V1":
            raise RuntimeError("Unsupported deployment-state format")
        _verify_state_files(self.state_dir, self.manifest)
        source_manifest = verify_scoring_source()
        expected_source_manifest = self.manifest.get("inputs", {}).get("source_manifest_sha256")
        if _sha256(source_manifest) != expected_source_manifest:
            raise RuntimeError("Frozen scoring manifest differs from exported deployment state")

        case = self.manifest["case"]
        if case.get("dataset") != "mvtec3d" or case.get("shot") not in (1, 2, 4) or case.get("seed") != 42:
            raise RuntimeError("Unsupported deployment-state identity")
        self.category = str(case["category"])
        self.shot = int(case["shot"])
        self.seed = int(case["seed"])
        if self.manifest.get("online_input_contract") != ["raw_rgb", "organized_xyz"]:
            raise RuntimeError("Unexpected online input contract")
        if self.manifest.get("query_retrievals", {}).get("passes_per_image") != 4:
            raise RuntimeError("Unexpected frozen four-pass retrieval contract")

        self.calibration = json.loads((self.state_dir / "calibration.json").read_text())
        self.geometry_state = json.loads((self.state_dir / "geometry_state.json").read_text())
        self.provenance = json.loads((self.state_dir / "support_provenance.json").read_text())
        if self.calibration.get("calibration_protocol") != self.manifest["calibration_protocol"]:
            raise RuntimeError("Calibration protocol mismatch")
        for key in ("test_features_used_for_state", "test_labels_used_for_state", "test_gt_used_for_state"):
            if self.provenance.get(key) is not False:
                raise RuntimeError(f"Deployment provenance is not support-only: {key}")

        self.image_calibrators = self.calibration["readout"]["image_calibrators"]
        self.pixel_calibrators = self.calibration["readout"]["pixel_calibrators"]
        with np.load(self.state_dir / "memory_banks.npz", allow_pickle=False) as z:
            self.rgb_bank = np.asarray(z["rgb_f20"], dtype=np.float32)
            self.geometry_bank = np.asarray(z["geometry_support"], dtype=np.float32)
        if self.rgb_bank.ndim != 2 or self.rgb_bank.shape[1] != 768:
            raise RuntimeError(f"Invalid RGB memory bank: {self.rgb_bank.shape}")
        if self.geometry_bank.ndim != 2 or self.geometry_bank.shape[1] != 1536:
            raise RuntimeError(f"Invalid Geometry memory bank: {self.geometry_bank.shape}")
        if len(self.rgb_bank) != int(self.manifest["bank_rows"]):
            raise RuntimeError("RGB bank row count differs from manifest")
        if len(self.geometry_bank) != int(self.manifest["geometry_rows"]):
            raise RuntimeError("Geometry bank row count differs from manifest")
        if not np.isfinite(self.rgb_bank).all() or not np.isfinite(self.geometry_bank).all():
            raise RuntimeError("Non-finite deployment memory bank")

        # Reconstruct support-fitted Geometry state from numeric fields only.
        from scmr_ad_frontend.geometry.plane import (
            DepthEncodingState,
            PlaneGeometryConfig,
            PlaneRelativeGeometryExtractor,
        )
        from scmr_ad_frontend.geometry.scalar import ScalarDepthState
        from scmr_ad_frontend.geometry.dataset import MVTec3DMultimodalDataset
        from scmr_ad_frontend.backbone.rgb_dataset import MVTec3DRGBDataset
        from scmr_ad_frontend.backbone.dinov2 import FrozenB4Extractor

        depth_fit = self.geometry_state["depth_encoding_state_fit"]
        self.depth_encoding_state = DepthEncodingState(**depth_fit["state"])
        if self.depth_encoding_state.signature() != depth_fit["state_signature"]:
            raise RuntimeError("DepthEncodingState signature mismatch")
        scalar_meta = dict(self.geometry_state["provider_meta"]["depth_state"])
        scalar_signature = scalar_meta.pop("signature")
        self.scalar_state = ScalarDepthState(**scalar_meta)
        if self.scalar_state.signature() != scalar_signature:
            raise RuntimeError("ScalarDepthState signature mismatch")
        if not self.scalar_state.support_only_fit or self.scalar_state.variant != "plane_black":
            raise RuntimeError("Unexpected scalar Geometry state")

        runtime = self.geometry_state["runtime_config"]
        self.image_size = 448
        self.geo_input_size = int(runtime["input_size"])
        self.geo_grid_size = int(runtime["grid_size"])
        self.normal_radius = int(runtime["normal_radius"])
        self.depth_normal_weight = float(runtime["depth_normal_weight"])
        if (self.geo_input_size, self.geo_grid_size, self.normal_radius) != (560, 40, 2):
            raise RuntimeError("Geometry frontend configuration mismatch")
        if self.manifest["backbone"] != {"model": "dinov2_vitb14", "layer_offsets": [4], "one_based_block": 9}:
            raise RuntimeError("Backbone contract mismatch")

        cfg_dir = Path(config_dir).expanduser().resolve() if config_dir else (Path(__file__).resolve().parents[2] / "scmr_ad_frontend/resources/configs/mvtec3d_v16_6g1")
        cfg_path = cfg_dir / f"{self.category}.json"
        category_config = json.loads(cfg_path.read_text(encoding="utf-8"))
        geometry_mapping = category_config.get("geometry", {})
        geometry_config = PlaneGeometryConfig.from_mapping(geometry_mapping)
        self.geometry_extractor = PlaneRelativeGeometryExtractor(
            geometry_config, image_size=self.image_size, grid_hw=(32, 32)
        )

        # The RGB dataset object supplies the exact frozen PIL/torchvision transform.
        self.rgb_dataset = MVTec3DRGBDataset(
            str(self.rgb_root), self.category, "test", 448, None, self.seed
        )
        self.rgb_index = {
            str(Path(row["rgb_path"]).expanduser().resolve()): i
            for i, row in enumerate(self.rgb_dataset.samples)
        }

        self.dino_runtime_verification = _verify_dino_runtime(self.geometry_state, hub_dir)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        devices = [torch.device(self.device).index or 0] if self.device.startswith("cuda") else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.seed)
            self.rgb_model = FrozenB4Extractor(
                role="rgb", model_type="dinov2_vitb14", patch_size=14, layer_offsets=(4,)
            ).to(self.device).eval()
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.seed)
            self.geometry_model = FrozenB4Extractor(
                role="geometry", model_type="dinov2_vitb14", patch_size=14, layer_offsets=(4,)
            ).to(self.device).eval()
        for model in (self.rgb_model, self.geometry_model):
            for parameter in model.parameters():
                parameter.requires_grad_(False)

        self._imports = {
            "cv2": __import__("cv2"),
            "torch": torch,
        }
        from scmr_ad_frontend.geometry.scalar import scalar_depth_image, rotate_scalar_image
        from scmr_ad_frontend.geometry.normals import rotate_normal_image
        from scmr_ad_frontend.accelerated import normal_image_fp64, TorchResizer
        from scmr_ad_frontend.entries import combine_depth_normal_flats
        from .query_geometry import extract_query_geometry
        self._extract_query_geometry = extract_query_geometry
        self._scalar_depth_image = scalar_depth_image
        self._rotate_scalar_image = rotate_scalar_image
        self._normal_image = lambda xyz, fg, radius: normal_image_fp64(xyz, fg, radius, device=self.device)
        self._rotate_normal_image = rotate_normal_image
        self._combine_depth_normal_flats = combine_depth_normal_flats
        self._resizer = TorchResizer(torch, self.device)
        self._tifffile = __import__("tifffile")
        self._cv2 = self._imports["cv2"]
        self._torch = torch
        return self

    def list_test_samples(self) -> list[tuple[str, str]]:
        """Return raw test RGB/XYZ path pairs; labels and GT are not returned."""
        pairs = []
        for row in self.rgb_dataset.samples:
            rgb = Path(row["rgb_path"]).expanduser().resolve()
            defect = str(row["defect_type"])
            stem = rgb.stem
            xyz_dir = self.xyz_root / self.category / "test" / defect / "xyz"
            candidates = [xyz_dir / f"{stem}.tiff", xyz_dir / f"{stem}.tif"]
            xyz = next((p.resolve() for p in candidates if p.is_file()), None)
            if xyz is None:
                raise FileNotFoundError(f"Missing organized XYZ for {rgb}")
            pairs.append((str(rgb), str(xyz)))
        return pairs

    def _geometry_tensor(self, image: np.ndarray):
        import torch.nn.functional as F
        a = np.asarray(image, dtype=np.float32)
        if a.ndim != 3 or a.shape[-1] != 3 or not np.isfinite(a).all():
            raise ValueError(f"Invalid Geometry DINO image: {a.shape}")
        x = self._torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).unsqueeze(0)
        if tuple(a.shape[:2]) != (self.geo_input_size, self.geo_input_size):
            x = F.interpolate(
                x, size=(self.geo_input_size, self.geo_input_size),
                mode="bicubic", align_corners=False,
            )
        mean = self._torch.tensor([.485, .456, .406], dtype=self._torch.float32).view(1, 3, 1, 1)
        std = self._torch.tensor([.229, .224, .225], dtype=self._torch.float32).view(1, 3, 1, 1)
        return ((x - mean) / std).squeeze(0).contiguous()

    def _forward_flat(self, model, tensor):
        with self._torch.inference_mode():
            bundle = model(tensor)
            flat = bundle.flat[0].detach().float()
            if model is not self.rgb_model:
                flat = flat.cpu().numpy().astype(np.float32, copy=False)
        del bundle
        return flat

    def _synchronize(self):
        if self.device.startswith("cuda"):
            self._torch.cuda.synchronize(self.device)

    def _score_aligned(self, *, query_rgb, query_geo, patch_ids, common_mask, rgb_grid, rgb_mask32):
        from mmvad.methods.e0.calibration import EvidenceCalibrator
        from mmvad.methods.e0.scoring import make_map, top_mean as e0_top_mean
        from mmvad.methods.m2f.bank_builder import dilate_one
        from mmvad.methods.m2g.unified_bank import knn_distance

        geometry_dist_e0 = knn_distance(query_geo, self.geometry_bank, chunk=32)
        geometry_map, geometry_map_mask = make_map(geometry_dist_e0, patch_ids, (32, 32))
        if not np.array_equal(geometry_map_mask, common_mask):
            raise RuntimeError("E0 Geometry scoring mask differs from common mask")
        geometry_image_score = e0_top_mean(geometry_map[common_mask])
        geometry_image_evidence = EvidenceCalibrator(
            **self.image_calibrators["geometry"]
        ).transform(float(geometry_image_score))
        geometry_dist_umr = knn_distance(query_geo, self.geometry_bank, chunk=48)
        ring_mask = (
            dilate_one(common_mask) & ~common_mask
            & (np.linalg.norm(rgb_grid, axis=2) > 1e-8)
        )
        scored = _score_g20_reusing_geometry(
            common_rgb=query_rgb,
            common_patch_ids=patch_ids,
            common_mask=common_mask,
            boundary_mask=ring_mask,
            captured_rgb=rgb_grid,
            captured_rgb_mask=rgb_mask32,
            rgb_bank=self.rgb_bank,
            image_calibrators=self.image_calibrators,
            pixel_calibrators=self.pixel_calibrators,
            historical_geometry_score=float(geometry_image_score),
            historical_geometry_evidence=float(geometry_image_evidence),
            geometry_distances=geometry_dist_umr,
            chunk=48,
        )
        return scored, float(geometry_image_score), ring_mask

    def _validate_paths(self, rgb_path: str | Path, xyz_path: str | Path):
        rgb = Path(rgb_path).expanduser().resolve(strict=True)
        xyz = Path(xyz_path).expanduser().resolve(strict=True)
        index = self.rgb_index.get(str(rgb))
        if index is None:
            raise ValueError(f"RGB path is not part of this category test split: {rgb}")
        info = self.rgb_dataset.info(index)
        defect = str(info["defect_type"])
        if rgb.parent.name != "rgb" or rgb.parent.parent.name != defect or rgb.parent.parent.parent.name != "test":
            raise ValueError("RGB path does not match the frozen MVTec-3D test layout")
        xyz_dir = self.xyz_root / self.category / "test" / defect / "xyz"
        expected_candidates = [
            xyz_dir / f"{rgb.stem}.tiff",
            xyz_dir / f"{rgb.stem}.tif",
        ]
        expected = next((p.resolve() for p in expected_candidates if p.is_file()), None)
        if expected is None or xyz != expected:
            raise ValueError(f"RGB/XYZ pair mismatch: expected {expected}, got {xyz}")
        image_id = f"{self.category}/test/{defect}/{rgb.name}"
        return index, rgb, xyz, defect, image_id

    def predict_one(
        self,
        rgb_path: str | Path,
        xyz_path: str | Path,
        *,
        return_debug: bool = False,
    ) -> dict[str, Any]:
        import cv2
        import tifffile
        from PIL import Image
        self._synchronize()
        total_start = time.perf_counter()
        # Raw input I/O and frozen RGB decode/resize/normalization.
        t = time.perf_counter()
        index, rgb_path, xyz_path, defect, image_id = self._validate_paths(rgb_path, xyz_path)
        rgb_sample = self.rgb_dataset.load(index, include_tensor=True, include_numpy=True)
        with tifffile.TiffFile(str(xyz_path)) as tif:
            raw_pc = np.asarray(tif.asarray(), dtype=np.float32)
        if raw_pc.ndim == 4 and raw_pc.shape[0] == 1:
            raw_pc = raw_pc[0]
        if raw_pc.ndim != 3 or raw_pc.shape[-1] < 3:
            raise ValueError(f"Expected organized HxWx3 XYZ, got {raw_pc.shape}")
        raw_pc = np.ascontiguousarray(raw_pc[..., :3], dtype=np.float32)
        rgb_tensor = rgb_sample["rgb"]
        rgb_np = np.asarray(rgb_sample["rgb_np"], dtype=np.uint8)
        raw_input_seconds = time.perf_counter() - t

        # Frozen plane geometry and support-state depth/normal image construction.
        t = time.perf_counter()
        geometry = self._extract_query_geometry(self.geometry_extractor, raw_pc)
        if not bool(geometry.quality.get("quality_pass", False)):
            raise RuntimeError(f"Geometry foreground quality failed: {geometry.quality}")
        depth_mask = np.asarray(geometry.foreground_native, dtype=bool)
        if depth_mask.shape != rgb_np.shape[:2]:
            depth_mask = cv2.resize(
                depth_mask.astype(np.uint8), (rgb_np.shape[1], rgb_np.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        if not depth_mask.any() or float(depth_mask.mean()) >= 0.995:
            raise RuntimeError("Degenerate geometry-proxy foreground mask")
        base = {
            "geometry": geometry,
            "xyz_path": str(xyz_path),
            "file_name": rgb_path.name,
            "defect_type": defect,
        }
        depth_image, depth_diag = self._scalar_depth_image(base, self.scalar_state, image_size=448)
        normal_image, normal_valid, normal_diag = self._normal_image(
            raw_pc, np.asarray(geometry.foreground_image, dtype=bool), self.normal_radius
        )
        if not np.any(normal_valid):
            raise RuntimeError("No valid foreground normals")
        depth_image = self._rotate_scalar_image(depth_image, 0)
        normal_image = self._rotate_normal_image(
            normal_image, np.asarray(geometry.foreground_image, dtype=bool), 0,
            self.geometry_state["runtime_config"].get("normal_rotation", "image_xy"),
        )
        geometry_preprocess_seconds = time.perf_counter() - t

        # Three true, uncached DINOv2 forwards: RGB, Geometry depth, Geometry normal.
        self._synchronize()
        t = time.perf_counter()
        rgb_flat = self._forward_flat(self.rgb_model, rgb_tensor)
        self._synchronize()
        rgb_dino_seconds = time.perf_counter() - t

        self._synchronize()
        t = time.perf_counter()
        depth_flat = self._forward_flat(self.geometry_model, self._geometry_tensor(depth_image))
        normal_flat = self._forward_flat(self.geometry_model, self._geometry_tensor(normal_image))
        self._synchronize()
        geometry_dino_seconds = time.perf_counter() - t

        if rgb_flat.shape != (32 * 32, 768):
            raise RuntimeError(f"Unexpected RGB feature shape: {rgb_flat.shape}")
        if depth_flat.shape != (40 * 40, 768) or normal_flat.shape != (40 * 40, 768):
            raise RuntimeError("Unexpected Geometry DINO feature shape")
        t = time.perf_counter()
        (rgb_grid, geometry32, rgb_mask32, geometry_mask32, common_mask,
         patch_ids, query_rgb, query_geo) = alignment_torch(
            self, rgb_flat, depth_flat, normal_flat, depth_mask, return_debug,
            resizer=self._resizer,
        )
        alignment_seconds = time.perf_counter() - t

        # Four frozen KNN passes: E0 Geometry(32), UMR Geometry(48), RGB Core, RGB Ring.
        t = time.perf_counter()
        scored, geometry_image_score, ring_mask = self._score_aligned(
            query_rgb=query_rgb, query_geo=query_geo, patch_ids=patch_ids,
            common_mask=common_mask, rgb_grid=rgb_grid, rgb_mask32=rgb_mask32,
        )
        retrieval_scoring_seconds = time.perf_counter() - t
        self._synchronize()
        total_seconds = time.perf_counter() - total_start

        result = {
            "image_id": image_id,
            "image_score": float(scored["core_image_score"]),
            "pixel_map": np.asarray(scored["pixel_map"], dtype=np.float16),
            "g20_image_score_audit_only": float(scored["final_score"]),
            "geometry_image_score": float(geometry_image_score),
            "timing": {
                "raw_input_io_and_rgb_preprocess_seconds": float(raw_input_seconds),
                "geometry_preprocess_seconds": float(geometry_preprocess_seconds),
                "rgb_dino_forward_seconds": float(rgb_dino_seconds),
                "geometry_depth_normal_dino_seconds": float(geometry_dino_seconds),
                "alignment_seconds": float(alignment_seconds),
                "retrieval_and_scoring_seconds": float(retrieval_scoring_seconds),
                "raw_to_prediction_seconds": float(total_seconds),
            },
            "query_retrieval_passes": 4,
            "dino_forwards": 3,
            "feature_cache_used": False,
        }
        if return_debug:
            result["debug"] = {
                "query_rgb": query_rgb,
                "query_geo": query_geo,
                "patch_ids": patch_ids,
                "common_mask": common_mask,
                "rgb_grid": rgb_grid,
                "geometry_grid32": geometry32,
                "rgb_mask32": rgb_mask32,
                "geometry_mask32": geometry_mask32,
                "depth_diagnostics": depth_diag,
                "normal_diagnostics": normal_diag,
            }
        return result
