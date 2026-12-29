"""Eyecandies image_4 / First-K capture, using the existing frozen frontend.

This is a feature-capture entry, not an anomaly-scoring or evaluation entry.
It never materializes XYZ, changes an existing implementation, or reads GT masks.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import inspect
import json
import logging
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from .capture_contract_v1 import safe_case_path, sha256_file, validate_inputs

ROOT = Path(__file__).resolve().parents[3]
ANGLES = (0, 90, 180, 270)
LOG = logging.getLogger("SCMR-Eyecandies-Capture")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def identity(entry):
    return str(entry["defect_type"]), str(entry["file_name"]), int(entry["label"])


def expected_counts(shot, query_count=50):
    return {
        "capture": {"support_rgb": 4 * shot, "support_geometry": 4 * shot,
                    "query_rgb": query_count, "query_geometry": query_count},
        "dino_forwards": {"base_roi": query_count + shot,
                          "legacy_depth": query_count + shot,
                          "rgb": query_count + shot, "rotation_rgb": 4 * shot,
                          "geometry": 2 * (4 * shot + query_count)},
    }


class CheckedCapture:
    """Prevent duplicate writes before the existing store chooses a shard path."""
    def __init__(self, store, inputs):
        self.store = store
        self.category = inputs["category"]
        self.support_ids = {f"{self.category}/train/good/{name}" for name in inputs["support_files"]}
        self.query_ids = {
            f"{self.category}/test/{r['defect_type']}/{r['file_name']}": identity(r)
            for r in inputs["query_records"]
        }
        self.support_seen, self.query_seen = set(), set()

    @staticmethod
    def _shape(branch, flat, mask):
        grid, width = {"rgb": (32, 768), "geometry": (40, 1536)}[branch]
        require(np.asarray(flat).shape == (grid * grid, width), f"Unexpected {branch} feature shape")
        require(np.asarray(mask).shape == (grid, grid), f"Unexpected {branch} mask shape")

    def save_support(self, branch, source_id, angle, flat, mask):
        require(source_id in self.support_ids and angle in ANGLES, "Unexpected support identity/angle")
        key = (branch, source_id, angle)
        require(key not in self.support_seen, f"Duplicate support capture: {key}")
        self._shape(branch, flat, mask)
        count = self.store.save_support(branch, source_id, angle, flat, mask)
        self.support_seen.add(key)
        return count

    def save_query(self, branch, entry, flat, mask):
        image_id = f"{self.category}/test/{entry['defect_type']}/{entry['file_name']}"
        require(self.query_ids.get(image_id) == identity(entry), "Query identity/label differs from manifest")
        key = (branch, image_id)
        require(key not in self.query_seen, f"Duplicate query capture: {key}")
        self._shape(branch, flat, mask)
        count = self.store.save_query(entry, flat, mask)
        self.query_seen.add(key)
        return count

    def finish(self):
        expected_support = {(b, sid, a) for b in ("rgb", "geometry")
                            for sid in self.support_ids for a in ANGLES}
        expected_query = {(b, qid) for b in ("rgb", "geometry") for qid in self.query_ids}
        require(self.support_seen == expected_support, "Incomplete support source-angle capture")
        require(self.query_seen == expected_query, "Incomplete paired query capture")
        expected = expected_counts(len(self.support_ids))["capture"]
        require(dict(self.store.calls) == expected, "Capture counter mismatch")
        return self.store.write_capture_manifest()


def source_hashes(root):
    paths = sorted((root / "src" / "scmr_ad_frontend").rglob("*.py"))
    paths += [root / "tools" / "capture_eyecandies_v1.py", root / "tools" / "capture_eyecandies_fg_v2.py"]
    paths += sorted((root / "configs" / "eyecandies").glob("*.json"))
    return [{"path": str(p.relative_to(root)), "sha256": sha256_file(p),
             "status": "CURRENT_SOURCE_HASHED"} for p in paths]


def preflight(category, shot, run_id, device, raw_root=None):
    """Read inputs and check installed interfaces before creating a case or model."""
    inputs = validate_inputs(ROOT, category, shot, raw_root)
    case = safe_case_path(ROOT, category, shot, run_id)
    import torch
    from . import data_bridge_fg_v2 as data_bridge
    from .config import geometry_config
    from ..backbone.config import MODEL, OFFSETS, RGB_SIZE
    from ..capture_b4 import checkpoint_candidate, install_dino_runtime_audit
    from ..geometry.depth_cache import DepthDINOFeatureCache

    require(Path(data_bridge.ROOT).resolve() == ROOT, "Eyecandies bridge uses another release root")
    inspect.signature(data_bridge.prepare_eyecandies_data).bind(
        category=category, shot=shot, device=device, cache_mode="off")
    require((MODEL, tuple(OFFSETS), RGB_SIZE) == ("dinov2_vitb14", (4,), 448), "Frozen RGB contract changed")
    cfg = geometry_config()
    require((cfg.grid_size, cfg.input_size, cfg.depth_variant, cfg.normal_rotation,
             cfg.normal_radius, cfg.depth_normal_weight) ==
            (40, 560, "plane_black", "image_xy", 2, 0.5), "Frozen geometry contract changed")
    # off mode gives real fresh depth_encode counts without rewriting shared caches.
    probe_root = case / "cache" / "disabled_depth_probe"
    probe = DepthDINOFeatureCache(str(probe_root), {"eyecandies_capture_probe": 1}, mode="off")
    require(not probe.can_read and not probe.can_write, "Auxiliary depth cache must disable both reads and writes")
    require(not probe_root.exists(), "Disabled depth cache unexpectedly created an output")
    dev = torch.device(device)
    require(dev.type == "cuda" and torch.cuda.is_available(), "This capture entry requires CUDA")
    index = dev.index if dev.index is not None else 0
    require(index < torch.cuda.device_count(), "CUDA device index is unavailable")
    checkpoint = checkpoint_candidate()
    require(checkpoint["matches_phase9b5_candidate"], "Configured DINOv2 checkpoint digest differs from the frozen release")
    audit, restore = install_dino_runtime_audit(torch)
    try:
        repo = {key: audit[key] for key in ("repo_path", "repo_hashes")}
    finally:
        restore()
    inputs.update({"case_root": str(case), "device": f"cuda:{index}",
                   "checkpoint": checkpoint, "dino_source": repo,
                   "geometry_config": cfg.as_dict(), "auxiliary_depth_cache_mode": "off"})
    return inputs


def validate_bridge_data(data, inputs):
    names = inputs["support_files"]
    require(data["support_files"] == names and data["rgb_view"] == 4, "Bridge support/view mismatch")
    require(data["config_sha256"] == inputs["config_sha256"], "Bridge configuration mismatch")
    for key in ("train_base", "depth_train"):
        require([e["file_name"] for e in data[key]] == names, f"{key} does not contain precisely First-K")
        require(all(e["label"] == 0 and e["defect_type"] == "good" for e in data[key]), "Non-normal support")
    for key in ("test_base", "depth_test"):
        require([identity(e) for e in data[key]] == [identity(e) for e in inputs["query_records"]],
                f"{key} query order/identities differ from the checked view")
    for bases, rows in ((data["train_base"], inputs["source_pairs"]),
                        (data["test_base"], inputs["query_records"])):
        for base, row in zip(bases, rows):
            for actual, expected in (("rgb_path", "rgb_source"), ("xyz_path", "xyz_source")):
                require(Path(base[actual]).resolve() == Path(row[expected]).resolve(), "Bridge source path mismatch")
    require(not data["depth_cache"].can_read and not data["depth_cache"].can_write,
            "Bridge did not retain the requested disabled auxiliary cache")


def release_auxiliary_features(data, device):
    # The state and masks remain available. These already-audited auxiliary
    # DINO tensors are not the final depth+normal representation.
    from ..memory import release_memory
    for key in ("train_base", "test_base"):
        for row in data[key]:
            row.pop("rgb_dino", None)
    for key in ("depth_train", "depth_test"):
        for row in data[key]:
            row.pop("dino", None)
    release_memory(device)


def build_rgb_entries(data, device):
    """A separate frozen RGB pass, using the validated RuntimeDataset transform."""
    import torch
    from ..backbone.dinov2 import FrozenB4Extractor
    from ..backbone.feature_types import to_cpu_dino
    from ..memory import release_memory

    encoder = None
    support_inputs = {}
    try:
        with torch.random.fork_rng(devices=[torch.device(device).index or 0]):
            torch.manual_seed(42)
            encoder = FrozenB4Extractor(role="rgb").to(device).eval()
        for split, dataset, bases, depths in (
            ("train", data["train_dataset"], data["train_base"], data["depth_train"]),
            ("test", data["test_dataset"], data["test_base"], data["depth_test"]),
        ):
            result = []
            for index, (base, depth) in enumerate(zip(bases, depths)):
                sample = dataset.load(index)
                require(identity(sample) == identity(base) == identity(depth), "RGB sample identity mismatch")
                require(Path(sample["rgb_path"]).resolve() == Path(base["rgb_path"]).resolve(), "RGB source changed")
                tensor = sample["rgb"]
                require(tuple(tensor.shape) == (3, 448, 448) and tensor.dtype == torch.float32,
                        "RGB preprocessing must produce float32 3x448x448")
                with torch.inference_mode():
                    raw_bundle = encoder(tensor)
                    bundle = to_cpu_dino(raw_bundle)
                del raw_bundle
                require(tuple(bundle.flat.shape) == (1, 1024, 768) and tuple(bundle.grid_hw) == (32, 32),
                        "Unexpected RGB DINO feature contract")
                require(bundle.flat.dtype == torch.float32 and bundle.flat.device.type == "cpu",
                        "RGB baseline must stay CPU float32 until the ROT4 identity gate")
                require(bool(torch.isfinite(bundle.flat).all()), "Non-finite RGB feature")
                entry = {"dino": bundle, "clip": None,
                         "global_mask": np.asarray(depth["global_mask"], bool).copy(),
                         "part_masks": [np.asarray(m, bool).copy() for m in depth["part_masks"]],
                         "file_name": str(base["file_name"]), "defect_type": str(base["defect_type"]),
                         "label": int(base["label"])}
                result.append(entry)
                if split == "train":
                    support_inputs[entry["file_name"]] = tensor.detach().cpu().clone()
                del sample, tensor, bundle, entry
                if (index + 1) % 10 == 0 or index + 1 == len(bases):
                    LOG.info("[RGB %s] %d/%d", split, index + 1, len(bases))
            data["rgb_" + split] = result
    finally:
        encoder = None
        release_memory(device)
    return support_inputs


def capture_rgb_support(groups, support_inputs, data, cfg, case, device, writer, encoder_identity):
    from ..backbone.dinov2 import make_rotation_encoder
    from ..entries import entry_arrays
    from ..memory import release_memory
    from ..rot4_compat import materialize_views
    from ..rot4_native import RotationConfig

    holder, audits = [], []
    def factory():
        if not holder:
            holder.append(make_rotation_encoder(device, 42, cfg.dino_model))
        return holder[0]

    def inputs(branch, group):
        require(branch == "rgb", "Only RGB input augmentation belongs to this phase")
        return support_inputs[group.file_name]

    try:
        for index, group in enumerate(groups):
            result = materialize_views(
                [group], RotationConfig("a1_rgb_rot4"), inputs,
                cache_root=case / "cache" / "rot4", cache_mode="readwrite",
                device=device, representation_seed=42,
                depth_state_signature=data["depth_state"].signature(),
                extractor_factory=factory, encoder_identity=encoder_identity)
            require(result["new_encoder_forwards"] == 4 and result["query_forward_count"] == 0,
                    "Fresh RGB ROT4 must run one zero-angle check and three input rotations")
            require(len(result["identity_checks"]) == 1 and result["identity_checks"][0]["passed"],
                    "Missing passing float32 zero-angle identity proof")
            audits.append(result)
            for angle in ANGLES:
                flat, mask = entry_arrays(group.rgb_views[angle])
                writer.save_support("rgb", group.source_id, angle, flat, mask)
            del flat, mask
            group.rgb_views.clear()
            group.original_rgb.clear()
            data["rgb_train"][index].clear()
            support_inputs.pop(group.file_name)
            LOG.info("[RGB ROT4] %d/%d source=%s", index + 1, len(groups), group.file_name)
    finally:
        holder.clear()
        support_inputs.clear()
        release_memory(device)
    data["rgb_train"].clear()
    return audits


def capture_geometry_support(groups, provider, cfg, writer):
    from ..entries import entry_arrays
    from ..mask_policy import expected_mask, input_for_provider

    mask_audits = []
    for index, group in enumerate(groups):
        base = provider.train_by_name[group.file_name]
        # Exactly once per physical image, outside the four-angle loop.
        images = provider._images(base)
        original = group.original_depth
        for angle in ANGLES:
            chosen = input_for_provider(original, angle, "single_rotation")
            entry, diagnostics = provider._pair_from_images(
                base, chosen, *images, angle=angle, source_id=group.source_id, split="train")
            flat, mask = entry_arrays(entry)
            expected = expected_mask(original["global_mask"], angle, cfg.grid_size, "single_rotation")
            require(np.array_equal(mask, expected), "Geometry scoring mask was not rotated exactly once")
            writer.save_support("geometry", group.source_id, angle, flat, mask)
            mask_audits.append({"source_id": group.source_id, "angle": angle,
                                "policy": "single_rotation", "mask_verified": True})
            if angle == 0:
                provider.quality.append(diagnostics)
            del entry, flat, mask
        del images
        group.depth_views.clear()
        group.original_depth.clear()
        LOG.info("[GEOMETRY ROT4] %d/%d source=%s", index + 1, len(groups), group.file_name)
    return mask_audits


def patch_metadata(bundle_path, inputs, audit, provider_meta, hashes):
    """Keep the canonical bundle, but describe the shared four-source view honestly."""
    from ..capture_b4 import atomic_npz
    from ..strict_k import atomic_json

    names, shot = inputs["support_files"], inputs["shot"]
    depth, scalar = audit.depth_records[0], audit.scalar_records[0]
    require(depth["input_files"] == names and scalar["input_files"] == names, "Non-First-K fitting")
    with np.load(bundle_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    meta = json.loads(str(arrays["metadata_json"].item()))
    require(meta["k_shots"] == shot and meta["support_files"] == names, "Builder support metadata mismatch")
    strict = {
        "schema": "MMVAD_STRICT_K_FRONTEND_RECEIPT_V1", "shot": shot, "support_files": names,
        "physical_train_inventory": 4, "fit_input_count": shot,
        "dataset_view_exposes_exactly_k_normal_sources": shot == 4,
        "runtime_fit_exposes_exactly_k_normal_sources": True,
        "depth_encoding_state_fit_input_files": depth["input_files"],
        "scalar_depth_state_fit_input_files": scalar["input_files"],
        "depth_encoding_state_signature": depth.get("state_signature"),
        "scalar_depth_state": scalar.get("state"),
        "query_features_rebuilt_under_k_specific_state": True,
        "test_gt_used_for_fit": False, "test_labels_used_for_fit": False,
        "rot4_views_are_augmentations_not_independent_samples": True,
    }
    meta.update({
        "dataset": "eyecandies", "rgb_view": 4, "support_policy": "first_k",
        "support_memory": f"all valid paired foreground patches from {shot} selected normal source(s) and ROT4 views",
        "strict_k_protocol": strict, "depth_normal_provider_meta": provider_meta,
        "materialized_view_manifest_sha256": inputs["manifest_sha256"],
        "category_config_sha256": inputs["config_sha256"],
        "source_hashes": {row["path"]: row["sha256"] for row in hashes},
        "query_masks_semantics": "foreground/scoring ROI masks, not anomaly ground truth",
        "foreground_policy": "SCMR_EYECANDIES_INTERIOR_CC_V2",
    })
    arrays["metadata_json"] = np.asarray(json.dumps(meta, sort_keys=True, ensure_ascii=False))
    atomic_npz(bundle_path, **arrays)
    alignment_path = bundle_path.with_suffix(".alignment_audit.json")
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
    digest = sha256_file(bundle_path)
    alignment.update({"bundle_sha256": digest, "bundle_bytes": bundle_path.stat().st_size,
                      "strict_k_protocol": strict, "dataset": "eyecandies", "rgb_view": 4})
    atomic_json(alignment_path, alignment)
    return {"strict_k_protocol": strict, "bundle_sha256": digest,
            "bundle_bytes": bundle_path.stat().st_size,
            "alignment_audit_sha256": sha256_file(alignment_path)}


def run_capture(inputs, torch_threads=2):
    import torch
    from .config import geometry_config
    from .data_bridge_fg_v2 import prepare_eyecandies_data
    from ..alignment import build_bundle_v21
    from ..backbone.dinov2 import runtime_stats
    from ..bundle_validation import validate_bundle_fewshot
    from ..capture_b4 import install_dino_runtime_audit, jsonable, validate_bundle
    from ..capture_store import FeatureCaptureStore
    from ..entries import entry_arrays
    from ..geometry.provider_v2 import DepthNormalProviderGeometryV2
    from ..memory import release_memory
    from ..strict_k import atomic_json, make_strict_k_groups, verify_pre_provider_fit, verify_post_provider_fit
    from ..support_capture import SupportGroup

    category, shot, device = inputs["category"], inputs["shot"], inputs["device"]
    case = Path(inputs["case_root"])
    case.mkdir(parents=True, exist_ok=False)
    reports = case / "reports"
    reports.mkdir()
    logfile = logging.FileHandler(case / "capture.log", encoding="utf-8")
    logfile.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(logfile)
    provider, restore = None, None
    data = {}
    started = time.perf_counter()
    try:
        atomic_json(reports / "status.json", {"status": "RUNNING", "category": category, "shot": shot})
        atomic_json(reports / "input_receipt.json", inputs)
        hashes = source_hashes(ROOT)
        atomic_json(reports / "source_hashes.json", hashes)
        torch.set_num_threads(torch_threads)
        torch.set_float32_matmul_precision("highest")
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        before = runtime_stats()
        dino_audit, restore = install_dino_runtime_audit(torch)
        cfg = geometry_config()
        raw = FeatureCaptureStore(case / "raw", category)
        writer = CheckedCapture(raw, inputs)
        LOG.info("CASE: %s", case)
        LOG.info("[1/6] Base geometry + auxiliary depth, support=%s, query=50, auxiliary cache=off", inputs["support_files"])
        data = prepare_eyecandies_data(category=category, shot=shot, device=device, cache_mode="off")
        validate_bridge_data(data, inputs)
        foreground_audit_rows = [
            {"split": split, "file_name": str(item["file_name"]),
             "defect_type": str(item["defect_type"]),
             "original_quality_pass": bool(item["geometry"].quality["quality_pass_original"]),
             "original_largest_component_fraction": float(item["geometry"].quality["original_largest_component_fraction"]),
             "selected_ratio": float(item["geometry"].quality["foreground_ratio"]),
             "selected_component_fraction": float(item["geometry"].quality["selected_fraction_of_candidates"]),
             "border_component_count": int(item["geometry"].quality["border_component_count"]),
             "foreground_policy": str(item["geometry"].quality["foreground_policy"])}
            for split, seq in (("train", data["train_base"]), ("test", data["test_base"]))
            for item in seq
        ]
        require(len(foreground_audit_rows) == shot + 50 and
                all(r["foreground_policy"] == "SCMR_EYECANDIES_INTERIOR_CC_V2" for r in foreground_audit_rows),
                "V2 foreground policy not applied to all support/query samples")
        audit = data["geometry_audit"]
        verify_pre_provider_fit(audit.depth_records, audit.scalar_records, inputs["support_files"])
        release_auxiliary_features(data, device)

        LOG.info("[2/6] Frozen RGB DINO 448 -> 32x32x768")
        support_inputs = build_rgb_entries(data, device)
        groups = make_strict_k_groups(category, data["rgb_train"], data["depth_train"], SupportGroup)
        require(len(groups) == shot, "Support group count is not K")
        provider = DepthNormalProviderGeometryV2(
            audit=audit, data=data, groups=groups, category=category, config=cfg,
            cache_root=case / "cache" / "geometry", cache_mode="readwrite",
            device=device, representation_seed=42)
        verify_post_provider_fit(audit.depth_records, audit.scalar_records, inputs["support_files"])
        data["depth_test"].clear()

        LOG.info("[3/6] Support RGB ROT4 with float32 zero-angle identity checks")
        encoder_identity = {
            "model": cfg.dino_model, "layer_offsets": [4], "zero_based_block": 8,
            "checkpoint_sha256": inputs["checkpoint"]["sha256"],
            "dino_source": inputs["dino_source"], "torch": torch.__version__,
            "device": device, "matmul_precision": torch.get_float32_matmul_precision(),
            "source_hashes": {r["path"]: r["sha256"] for r in hashes},
        }
        rotations = capture_rgb_support(groups, support_inputs, data, cfg, case, device, writer, encoder_identity)
        LOG.info("[4/6] Support Depth+Normal ROT4, DINO 560 -> 40x40x1536")
        mask_audits = capture_geometry_support(groups, provider, cfg, writer)
        provider.release_support_inputs()
        data["train_base"].clear()
        data["depth_train"].clear()
        groups.clear()
        release_memory(device)

        LOG.info("[5/6] All 50 query images, one RGB/Geometry pair per image")
        for entry in data["rgb_test"]:
            flat, mask = entry_arrays(entry)
            writer.save_query("rgb", entry, flat, mask)
            entry.clear()
        del entry, flat, mask
        data["rgb_test"].clear()
        release_memory(device)
        for index in range(50):
            entry = provider.query_entry(index, record=True, log_progress=True)
            flat, mask = entry_arrays(entry)
            writer.save_query("geometry", entry, flat, mask)
            del entry, flat, mask
        manifest_path = writer.finish()
        geometry_runtime = audit.finish(50, shot)
        provider_meta = provider.meta()
        expected = expected_counts(shot)
        require(provider_meta["dino"]["layer_offsets_actual"] == [4], "Geometry DINO layer mismatch")
        require(provider_meta["dino"]["forwards"] == expected["dino_forwards"]["geometry"]
                and provider_meta["dino"]["hits"] == 0, "Fresh geometry encoder work/count mismatch")
        after = runtime_stats()
        role_delta = {r: {k: after[r][k] - before[r][k] for k in ("models", "forwards")} for r in before}
        for role, count in expected["dino_forwards"].items():
            require(role_delta[role] == {"models": 1, "forwards": count}, f"DINO role audit mismatch: {role}={role_delta[role]}")
        require(len(dino_audit["hub_load_events"]) == 5, "Expected five explicit frozen DINO model loads")
        require(len(dino_audit["state_load_events"]) == 5, "Missing runtime DINO checkpoint-load evidence")
        require(sha256_file(inputs["checkpoint"]["path"]) == inputs["checkpoint"]["sha256"], "Checkpoint changed during capture")
        quality = list(provider.quality)
        provider.release()
        provider = None
        data.clear()
        release_memory(device)

        LOG.info("[6/6] Align paired features and validate the canonical bundle")
        bundle = case / "bundles" / "paired_features.npz"
        bundle.parent.mkdir()
        build_bundle_v21(case / "raw", bundle, category=category, seed=42, support_files=inputs["support_files"], device=device)
        require(source_hashes(ROOT) == hashes, "Source/configuration files changed during capture")
        require(sha256_file(inputs["manifest_path"]) == inputs["manifest_sha256"], "Input manifest changed during capture")
        bundle_receipt = patch_metadata(bundle, inputs, audit, provider_meta, hashes)
        validation = validate_bundle(bundle, shot, inputs["support_files"], 50, category=category)
        with np.load(bundle, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        meta, query_manifest, query_masks, digest = validate_bundle_fewshot(arrays, bundle)
        actual_queries = {(r["image_id"], int(r["label"])) for r in query_manifest}
        expected_queries = {(qid, ident[2]) for qid, ident in writer.query_ids.items()}
        require(actual_queries == expected_queries and len(query_manifest) == 50, "Final bundle query identities mismatch")
        require(digest == bundle_receipt["bundle_sha256"], "Final bundle digest mismatch")
        contract = {"status": "PASS", "implementation": "scmr_ad_frontend.bundle_validation.validate_bundle_fewshot",
                    "query_count": 50, "query_roi_mask_shape": list(query_masks.shape), "bundle_sha256": digest}
        del arrays, meta, query_masks
        receipt = {
            "schema": "SCMR_EYECANDIES_CAPTURE_V1", "status": "PASS_EYECANDIES_FEATURE_CAPTURE",
            "category": category, "shot": shot, "seed": 42, "rgb_view": 4,
            "support_files": inputs["support_files"], "physical_train_inventory": 4, "query_count": 50,
            "bundle_path": str(bundle), "bundle_sha256": digest,
            "bundle_receipt": bundle_receipt, "bundle_validation": validation, "bundle_contract_validation": contract,
            "capture_manifest_sha256": sha256_file(manifest_path), "capture_store": raw.summary(),
            "capture_calls": raw.calls, "expected_capture_calls": expected["capture"],
            "geometry_runtime": geometry_runtime, "depth_normal_provider_meta": provider_meta,
            "depth_encoding_state_fit": audit.depth_records[0], "scalar_depth_state_fit": audit.scalar_records[0],
            "dino_role_delta": role_delta, "dino_runtime_load_audit": dino_audit,
            "rotation_audits": rotations, "mask_audits": mask_audits, "geometry_quality": quality,
            "foreground_policy": "SCMR_EYECANDIES_INTERIOR_CC_V2",
            "foreground_policy_audit": foreground_audit_rows,
            "source_hashes": hashes, "materialized_view_manifest_sha256": inputs["manifest_sha256"],
            "auxiliary_depth_cache_mode": "off", "final_geometry_cache_scope": "this new case only",
            "sam_enabled": False, "test_gt_used_for_fit": False, "test_labels_used_for_fit": False,
            "query_gt_used_for_feature_selection": False, "evaluation_performed": False,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        }
        atomic_json(reports / "runtime_receipt.json", jsonable(receipt))
        atomic_json(reports / "status.json", {"status": receipt["status"], "category": category, "shot": shot,
                                              "bundle_path": str(bundle), "bundle_sha256": digest})
        LOG.info("CAPTURE_COUNTS: %s", raw.calls)
        LOG.info("GEOMETRY_DINO: %s", provider_meta["dino"])
        LOG.info("BUNDLE: %s", bundle)
        LOG.info("BUNDLE_SHA256: %s", digest)
        LOG.info("PASS_EYECANDIES_FEATURE_CAPTURE")
        return receipt
    except BaseException as exc:
        error = {"status": "ERROR", "category": category, "shot": shot,
                 "error": str(exc), "traceback": traceback.format_exc()}
        atomic_json(reports / "ERROR.json", error)
        atomic_json(reports / "status.json", {k: error[k] for k in ("status", "category", "shot", "error")})
        LOG.exception("Capture stopped; partial output retained in %s", case)
        raise
    finally:
        try:
            if provider is not None:
                provider.release()
        except Exception:
            LOG.exception("Provider cleanup failed")
        try:
            if restore is not None:
                restore()
        except Exception:
            LOG.exception("Runtime audit cleanup failed")
        try:
            data.clear()
            gc.collect()
            release_memory(device)
        except Exception:
            LOG.exception("Memory cleanup failed")
        finally:
            logging.getLogger().removeHandler(logfile)
            logfile.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default="ChocolateCookie")
    parser.add_argument("--shot", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--raw-root", type=Path, default=None, help="Optional raw root; otherwise inferred and checked from manifest")
    parser.add_argument("--run-id", default=None, help="New case suffix; defaults to a unique UTC timestamp")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--preflight-only", action="store_true", help="Check inputs, weights and interfaces without creating a case or DINO model")
    args = parser.parse_args(argv)
    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive")
    run_id = args.run_id or ("capture_v1_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    inputs = preflight(args.category, args.shot, run_id, args.device, args.raw_root)
    LOG.info("PASS_EYECANDIES_CAPTURE_PREFLIGHT support=%s query=50 image_4 physical_xyz=54", inputs["support_files"])
    if args.preflight_only:
        LOG.info("PREFLIGHT_ONLY: no case directory or DINO model created")
        return 0
    run_capture(inputs, args.torch_threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
