"""First-K Eyecandies capture using M3DM's official Eyecandies geometry preprocessing.

RGB DINO, support ROT4, geometry DINO, feature-store and bundle code are reused
from the frozen SCMR capture implementation. Only the geometry data bridge
and Depth+Normal provider are replaced.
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

from . import capture_v1 as base_capture
from .capture_contract_v1 import sha256_file
from .m3dm_geometry_v1 import (
    M3DM_PROTOCOL,
    M3DM_SOURCE_BLOB_SHA,
)

ROOT = base_capture.ROOT
LOG = logging.getLogger("SCMR-Eyecandies-M3DM-Capture")


def source_hashes(root):
    paths = sorted((root / "src" / "scmr_ad_frontend").rglob("*.py"))
    paths += [root / "tools" / "capture_eyecandies_v1.py"]
    paths += [root / "tools" / "capture_eyecandies_m3dm_v1.py"]
    paths += sorted((root / "configs" / "eyecandies").glob("*.json"))
    return [
        {
            "path": str(path.relative_to(root)),
            "sha256": sha256_file(path),
            "status": "CURRENT_SOURCE_HASHED",
        }
        for path in paths
    ]


def collect_raw_source_hashes(inputs):
    raw_root = Path(inputs["raw_root"]).resolve()
    category = inputs["category"]
    selected = [("train", name) for name in inputs["support_files"]]
    selected += [
        ("test", row["file_name"])
        for row in inputs["query_records"]
    ]
    records = []
    for split, file_name in selected:
        raw_split = "train" if split == "train" else "test_public"
        sid = Path(file_name).stem
        data_dir = raw_root / category / raw_split / "data"
        paths = {
            "depth": data_dir / f"{sid}_depth.png",
            "info_depth": data_dir / f"{sid}_info_depth.yaml",
            "pose": data_dir / f"{sid}_pose.txt",
        }
        row = {"key": f"{raw_split}/{sid}", "split": split, "sample_id": sid}
        for key, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(path)
            row[f"{key}_path"] = str(path.resolve())
            row[f"{key}_sha256"] = sha256_file(path)
        records.append(row)
    if len(records) != len(inputs["support_files"]) + len(inputs["query_records"]):
        raise RuntimeError("M3DM raw source hash inventory mismatch")
    return records


def preflight(category, shot, run_id, device, raw_root=None):
    # Reuse the validated frozen DINO, image_4, strict-K and materialized-view preflight.
    inputs = base_capture.preflight(category, shot, run_id, device, raw_root)

    from . import data_bridge_m3dm_v1
    from .provider_m3dm_v1 import M3DMDepthNormalProviderV1

    # Resolve every frozen runtime helper during preflight, not halfway through
    # a GPU capture. These are existing SCMR modules and remain unmodified.
    from ..alignment import build_bundle_v21
    from ..bundle_validation import validate_bundle_fewshot
    from ..capture_b4 import install_dino_runtime_audit, jsonable, validate_bundle
    from ..capture_store import FeatureCaptureStore
    from ..entries import entry_arrays
    from ..memory import release_memory
    from ..strict_k import (
        atomic_json, make_strict_k_groups,
        verify_pre_provider_fit, verify_post_provider_fit,
    )
    from ..support_capture import SupportGroup

    required_runtime = (
        build_bundle_v21, validate_bundle_fewshot, install_dino_runtime_audit,
        jsonable, validate_bundle, FeatureCaptureStore, entry_arrays,
        release_memory, atomic_json, make_strict_k_groups,
        verify_pre_provider_fit, verify_post_provider_fit,
        SupportGroup, M3DMDepthNormalProviderV1,
    )
    if not all(callable(x) for x in required_runtime):
        raise RuntimeError("One or more frozen SCMR runtime helpers are unavailable")

    if Path(data_bridge_m3dm_v1.ROOT).resolve() != ROOT:
        raise RuntimeError("M3DM Eyecandies bridge uses another release root")
    inspect.signature(
        data_bridge_m3dm_v1.prepare_eyecandies_m3dm_data
    ).bind(
        category=category,
        shot=shot,
        device=device,
        cache_mode="off",
        case_root=Path(inputs["case_root"]),
        raw_root=inputs["raw_root"],
        expected_raw_source_hashes=[],
    )
    inputs["geometry_frontend"] = M3DM_PROTOCOL
    inputs["m3dm_source_url"] = (
        "https://github.com/TencentYoutuResearch/AnomalyDetection-M3DM/"
        "blob/main/utils/preprocess_eyecandies.py"
    )
    inputs["m3dm_source_blob_sha256"] = M3DM_SOURCE_BLOB_SHA
    inputs["m3dm_raw_source_hashes"] = collect_raw_source_hashes(inputs)
    return inputs


def run_capture(inputs, torch_threads=2):
    import torch

    from .config import geometry_config
    from .data_bridge_m3dm_v1 import prepare_eyecandies_m3dm_data
    from .provider_m3dm_v1 import M3DMDepthNormalProviderV1

    from ..alignment import build_bundle_v21
    from ..backbone.dinov2 import runtime_stats
    from ..bundle_validation import validate_bundle_fewshot
    from ..capture_b4 import install_dino_runtime_audit, jsonable, validate_bundle
    from ..capture_store import FeatureCaptureStore
    from ..entries import entry_arrays
    from ..memory import release_memory
    from ..strict_k import (
        atomic_json,
        make_strict_k_groups,
        verify_pre_provider_fit,
        verify_post_provider_fit,
    )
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
        atomic_json(
            reports / "status.json",
            {"status": "RUNNING", "category": category, "shot": shot,
             "geometry_frontend": M3DM_PROTOCOL},
        )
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
        writer = base_capture.CheckedCapture(raw, inputs)

        LOG.info("CASE: %s", case)
        LOG.info(
            "[1/6] M3DM Eyecandies geometry + auxiliary depth; "
            "support=%s, query=50, auxiliary cache=off",
            inputs["support_files"],
        )
        data = prepare_eyecandies_m3dm_data(
            category=category,
            shot=shot,
            device=device,
            cache_mode="off",
            case_root=case,
            raw_root=inputs["raw_root"],
            expected_raw_source_hashes=inputs["m3dm_raw_source_hashes"],
        )
        base_capture.validate_bridge_data(data, inputs)
        audit = data["geometry_audit"]
        verify_pre_provider_fit(
            audit.depth_records, audit.scalar_records, inputs["support_files"]
        )
        base_capture.release_auxiliary_features(data, device)

        LOG.info("[2/6] Frozen RGB DINO 448 -> 32x32x768")
        support_inputs = base_capture.build_rgb_entries(data, device)
        groups = make_strict_k_groups(
            category, data["rgb_train"], data["depth_train"], SupportGroup
        )
        base_capture.require(len(groups) == shot, "Support group count is not K")

        provider = M3DMDepthNormalProviderV1(
            audit=audit,
            data=data,
            groups=groups,
            category=category,
            config=cfg,
            cache_root=case / "cache" / "m3dm_geometry",
            cache_mode="readwrite",
            device=device,
            representation_seed=42,
        )
        verify_post_provider_fit(
            audit.depth_records, audit.scalar_records, inputs["support_files"]
        )
        data["depth_test"].clear()

        LOG.info("[3/6] Support RGB ROT4 with float32 zero-angle identity checks")
        encoder_identity = {
            "model": cfg.dino_model,
            "layer_offsets": [4],
            "zero_based_block": 8,
            "checkpoint_sha256": inputs["checkpoint"]["sha256"],
            "dino_source": inputs["dino_source"],
            "torch": torch.__version__,
            "device": device,
            "matmul_precision": torch.get_float32_matmul_precision(),
            "source_hashes": {row["path"]: row["sha256"] for row in hashes},
            "geometry_frontend": M3DM_PROTOCOL,
        }
        rotations = base_capture.capture_rgb_support(
            groups, support_inputs, data, cfg, case, device, writer, encoder_identity
        )

        LOG.info("[4/6] Support M3DM Depth+Normal ROT4, DINO 560 -> 40x40x1536")
        mask_audits = base_capture.capture_geometry_support(
            groups, provider, cfg, writer
        )
        provider.release_support_inputs()
        data["train_base"].clear()
        data["depth_train"].clear()
        groups.clear()
        release_memory(device)

        LOG.info("[5/6] All 50 query images, one RGB/M3DM-Geometry pair per image")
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
        expected = base_capture.expected_counts(shot)
        base_capture.require(
            provider_meta["dino"]["layer_offsets_actual"] == [4],
            "Geometry DINO layer mismatch",
        )
        base_capture.require(
            provider_meta["dino"]["forwards"] == expected["dino_forwards"]["geometry"]
            and provider_meta["dino"]["hits"] == 0,
            "Fresh M3DM geometry encoder work/count mismatch",
        )
        after = runtime_stats()
        role_delta = {
            role: {
                key: after[role][key] - before[role][key]
                for key in ("models", "forwards")
            }
            for role in before
        }
        for role, count in expected["dino_forwards"].items():
            base_capture.require(
                role_delta[role] == {"models": 1, "forwards": count},
                f"DINO role audit mismatch: {role}={role_delta[role]}",
            )
        base_capture.require(
            len(dino_audit["hub_load_events"]) == 5,
            "Expected five explicit frozen DINO model loads",
        )
        base_capture.require(
            len(dino_audit["state_load_events"]) == 5,
            "Missing runtime DINO checkpoint-load evidence",
        )
        base_capture.require(
            sha256_file(inputs["checkpoint"]["path"]) == inputs["checkpoint"]["sha256"],
            "Checkpoint changed during capture",
        )

        quality = list(provider.quality)
        provider.release()
        provider = None
        m3dm_manifest_path = data["m3dm_manifest_path"]
        m3dm_manifest_sha256 = data["m3dm_manifest_sha256"]
        data.clear()
        release_memory(device)

        LOG.info("[6/6] Align paired features and validate the canonical bundle")
        bundle = case / "bundles" / "paired_features.npz"
        bundle.parent.mkdir()
        build_bundle_v21(
            case / "raw", bundle, category=category, seed=42,
            support_files=inputs["support_files"],
            device=device,
        )
        base_capture.require(
            source_hashes(ROOT) == hashes,
            "Source/configuration files changed during M3DM capture",
        )
        base_capture.require(
            sha256_file(inputs["manifest_path"]) == inputs["manifest_sha256"],
            "Input materialization manifest changed during capture",
        )
        bundle_receipt = base_capture.patch_metadata(
            bundle, inputs, audit, provider_meta, hashes
        )

        # Add explicit top-level M3DM provenance without changing feature arrays.
        from ..capture_b4 import atomic_npz
        with np.load(bundle, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        meta = json.loads(str(arrays["metadata_json"].item()))
        meta.update({
            "geometry_frontend": M3DM_PROTOCOL,
            "m3dm_source_url": inputs["m3dm_source_url"],
            "m3dm_source_blob_sha256": M3DM_SOURCE_BLOB_SHA,
            "m3dm_geometry_manifest_sha256": m3dm_manifest_sha256,
            "m3dm_geometry_manifest_path": str(m3dm_manifest_path),
            "m3dm_depth_representation": "processed_xyz_channel_2",
            "m3dm_normal_representation": "normals_from_processed_xyz_with_explicit_foreground_validity",
        })
        arrays["metadata_json"] = np.asarray(
            json.dumps(meta, sort_keys=True, ensure_ascii=False)
        )
        atomic_npz(bundle, **arrays)

        alignment_path = bundle.with_suffix(".alignment_audit.json")
        alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
        digest = sha256_file(bundle)
        alignment.update({
            "bundle_sha256": digest,
            "bundle_bytes": bundle.stat().st_size,
            "geometry_frontend": M3DM_PROTOCOL,
            "m3dm_geometry_manifest_sha256": m3dm_manifest_sha256,
        })
        atomic_json(alignment_path, alignment)
        bundle_receipt.update({
            "bundle_sha256": digest,
            "bundle_bytes": bundle.stat().st_size,
            "alignment_audit_sha256": sha256_file(alignment_path),
            "geometry_frontend": M3DM_PROTOCOL,
            "m3dm_geometry_manifest_sha256": m3dm_manifest_sha256,
        })

        validation = validate_bundle(
            bundle, shot, inputs["support_files"], 50, category=category
        )
        with np.load(bundle, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        meta, query_manifest, query_masks, validated_digest = validate_bundle_fewshot(
            arrays, bundle
        )
        actual_queries = {
            (row["image_id"], int(row["label"])) for row in query_manifest
        }
        expected_queries = {
            (qid, ident[2]) for qid, ident in writer.query_ids.items()
        }
        base_capture.require(
            actual_queries == expected_queries and len(query_manifest) == 50,
            "Final bundle query identities mismatch",
        )
        base_capture.require(
            validated_digest == digest,
            "Final M3DM bundle digest mismatch",
        )
        contract = {
            "status": "PASS",
            "implementation": "scmr_ad_frontend.bundle_validation.validate_bundle_fewshot",
            "query_count": 50,
            "query_roi_mask_shape": list(query_masks.shape),
            "bundle_sha256": digest,
            "geometry_frontend": M3DM_PROTOCOL,
        }
        del arrays, meta, query_masks

        receipt = {
            "schema": "SCMR_EYECANDIES_CAPTURE_V1",
            "status": "PASS_EYECANDIES_FEATURE_CAPTURE",
            "geometry_frontend": M3DM_PROTOCOL,
            "m3dm_source_url": inputs["m3dm_source_url"],
            "m3dm_source_blob_sha256": M3DM_SOURCE_BLOB_SHA,
            "m3dm_geometry_manifest_path": str(m3dm_manifest_path),
            "m3dm_geometry_manifest_sha256": m3dm_manifest_sha256,
            "category": category,
            "shot": shot,
            "seed": 42,
            "rgb_view": 4,
            "support_files": inputs["support_files"],
            "physical_train_inventory": 4,
            "query_count": 50,
            "bundle_path": str(bundle),
            "bundle_sha256": digest,
            "bundle_receipt": bundle_receipt,
            "bundle_validation": validation,
            "bundle_contract_validation": contract,
            "capture_manifest_sha256": sha256_file(manifest_path),
            "capture_store": raw.summary(),
            "capture_calls": raw.calls,
            "expected_capture_calls": expected["capture"],
            "geometry_runtime": geometry_runtime,
            "depth_normal_provider_meta": provider_meta,
            "depth_encoding_state_fit": audit.depth_records[0],
            "scalar_depth_state_fit": audit.scalar_records[0],
            "dino_role_delta": role_delta,
            "dino_runtime_load_audit": dino_audit,
            "rotation_audits": rotations,
            "mask_audits": mask_audits,
            "geometry_quality": quality,
            "source_hashes": hashes,
            "materialized_view_manifest_sha256": inputs["manifest_sha256"],
            "m3dm_raw_source_hashes": inputs["m3dm_raw_source_hashes"],
            "auxiliary_depth_cache_mode": "off",
            "final_geometry_cache_scope": "this new M3DM case only",
            "sam_enabled": False,
            "test_gt_used_for_fit": False,
            "test_labels_used_for_fit": False,
            "query_gt_used_for_feature_selection": False,
            "evaluation_performed": False,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        }
        atomic_json(reports / "runtime_receipt.json", jsonable(receipt))
        atomic_json(
            reports / "status.json",
            {
                "status": receipt["status"],
                "category": category,
                "shot": shot,
                "geometry_frontend": M3DM_PROTOCOL,
                "bundle_path": str(bundle),
                "bundle_sha256": digest,
            },
        )
        LOG.info("M3DM_GEOMETRY_MANIFEST: %s", m3dm_manifest_path)
        LOG.info("M3DM_GEOMETRY_MANIFEST_SHA256: %s", m3dm_manifest_sha256)
        LOG.info("CAPTURE_COUNTS: %s", raw.calls)
        LOG.info("GEOMETRY_DINO: %s", provider_meta["dino"])
        LOG.info("BUNDLE: %s", bundle)
        LOG.info("BUNDLE_SHA256: %s", digest)
        LOG.info("PASS_EYECANDIES_M3DM_FEATURE_CAPTURE")
        return receipt

    except BaseException as exc:
        error = {
            "status": "ERROR",
            "category": category,
            "shot": shot,
            "geometry_frontend": M3DM_PROTOCOL,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        atomic_json(reports / "ERROR.json", error)
        atomic_json(
            reports / "status.json",
            {key: error[key] for key in ("status", "category", "shot", "error")},
        )
        LOG.exception("M3DM capture stopped; partial output retained in %s", case)
        raise
    finally:
        try:
            if provider is not None:
                provider.release()
        except Exception:
            LOG.exception("M3DM provider cleanup failed")
        try:
            if restore is not None:
                restore()
        except Exception:
            LOG.exception("DINO runtime audit cleanup failed")
        try:
            data.clear()
            gc.collect()
            release_memory(device)
        except Exception:
            LOG.exception("M3DM capture memory cleanup failed")
        finally:
            logging.getLogger().removeHandler(logfile)
            logfile.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default="GummyBear")
    parser.add_argument("--shot", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive")

    run_id = args.run_id or (
        "m3dm_v1_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    inputs = preflight(
        args.category, args.shot, run_id, args.device, args.raw_root
    )
    LOG.info(
        "PASS_EYECANDIES_M3DM_CAPTURE_PREFLIGHT category=%s K=%d support=%s query=50 "
        "image_4=%d raw_sources=%d",
        args.category, args.shot, inputs["support_files"], 4,
        len(inputs["m3dm_raw_source_hashes"]),
    )
    if args.preflight_only:
        LOG.info("PREFLIGHT_ONLY: no case directory or DINO model created")
        return 0
    run_capture(inputs, args.torch_threads)
    return 0
