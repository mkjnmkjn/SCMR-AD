"""Phase 11D.2d: direct feature capture, alignment and cache; frozen scoring contract."""
from __future__ import annotations
import gc, time, traceback
from pathlib import Path
import numpy as np
from .capture_b4 import (CATEGORIES, SHOTS, SEED, DINO_MODEL, reference_sources,
    mem_available_gib, install_dino_runtime_audit, checkpoint_candidate,
    patch_bundle_metadata, validate_bundle, jsonable)
from .strict_k import (sha256_file, atomic_json, make_strict_view, make_strict_k_groups,
    verify_pre_provider_fit, verify_post_provider_fit)

def run_one_shot(workspace: Path, run_id: str, shot: int,
                 dataset_root: Path, device: str = "cuda", *, category: str) -> dict:
    if category not in CATEGORIES:
        raise ValueError(f"Unknown category: {category}")
    source = reference_sources()
    workspace = Path(workspace).expanduser().resolve()
    dataset_root = Path(dataset_root).expanduser().resolve()
    config_root = Path(__file__).resolve().parent / "resources" / "configs"
    if shot not in SHOTS:
        raise ValueError("shot must be one of 1,2,4")
    run_report = workspace / "reports" / f"phase11d_frontend_{category}_{run_id}"
    run_data = workspace / "results" / f"phase11d_frontend_{category}_{run_id}"
    view_root = run_data / "views" / f"k{shot}"
    cache_root = run_data / "cache" / f"k{shot}"
    raw_root = run_data / "raw_capture" / f"k{shot}"
    token_root = cache_root / "tokens"
    bundle_path = run_data / "bundles" / f"{category}_seed42_k{shot}.npz"
    receipt_dir = run_report / f"k{shot}"
    for path in (cache_root, raw_root, bundle_path, receipt_dir):
        if path.exists():
            raise FileExistsError("refusing to overwrite capture output: " + str(path))
    view_manifest = make_strict_view(dataset_root, view_root, category, shot)
    expected_support = list(view_manifest["support_files"])

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for strict-K DINOv2 feature reconstruction")
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < 4 * 1024**3:
        raise RuntimeError(f"insufficient free CUDA memory: {free_bytes/1024**3:.2f} GiB")
    host_mem = mem_available_gib()
    if host_mem is not None and host_mem < 5.0:
        raise RuntimeError(f"insufficient WSL MemAvailable: {host_mem:.2f} GiB < 5.00 GiB")
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats(device)

    from .backbone.config import B4Config, OFFSETS
    from .backbone.dinov2 import runtime_stats
    from .backbone.rgb_extractor_v2 import Context, forbid_legacy_sam
    from .geometry.data_bridge import prepare_data
    from .geometry.provider_v2 import DepthNormalProviderGeometryV2
    from .geometry.audit import GeometryAudit
    from .support_capture import support_store, SupportGroup
    from .capture_store import FeatureCaptureStore
    from .alignment import build_bundle_v21
    from .entries import entry_arrays
    from .mask_substitution import apply_geometry_proxy_mask
    from .frontend_config import PROFILE
    from .memory import (compact_tests, release_memory, reset_runtime_stats as reset_memory_stats,
                         runtime_stats as memory_runtime_stats)
    from .rot4_native import reset_runtime_stats as reset_rot4_stats, runtime_stats as rot4_runtime_stats
    from .geometry.parts import reset_runtime_stats as reset_part_stats, runtime_stats as part_runtime_stats
    from .bundle_validation import (validate_bundle_fewshot, reset_runtime_stats as reset_bundle_stats,
                                    runtime_stats as bundle_runtime_stats)

    reset_memory_stats(); reset_rot4_stats(); reset_part_stats(); reset_bundle_stats()
    geometry_audit = GeometryAudit(expected_support, support_pairs=view_manifest["support_pairs"])
    depth_fit_records = geometry_audit.depth_records
    scalar_fit_records = geometry_audit.scalar_records
    dino_runtime_audit, restore_dino_runtime = install_dino_runtime_audit(torch)
    cfg = B4Config().validate()
    layer_hook_receipts = []
    if cfg.dino_model != DINO_MODEL or int(cfg.dino_layer_offset) != 4:
        raise RuntimeError("Explicit B4 configuration mismatch")
    no_sam_context = Context(offsets=OFFSETS)
    no_sam_receipt = forbid_legacy_sam(no_sam_context)
    capture = FeatureCaptureStore(raw_root, category)
    provider = None
    start = time.perf_counter()
    try:
        kwargs = {
            "category": category,
            "root_dir": str(view_root.resolve()),
            "official_univad_root": "NOT_USED_SAM_DISABLED",
            "config_dir": str(config_root / "mvtec3d_v16_6g1"),
            "rgb_config_dir": str(config_root / "mvtec3d_v16_5r21"),
            "sam_ckpt_path": "NOT_USED_SAM_DISABLED",
            "k_shots": shot,
            "support_seed": SEED,
            "representation_seed": 42,
            "device": device,
            "segmenter_device": device,
            "sam_points_per_batch": 64,
            "dino_model": DINO_MODEL,
            "cache_mode": "readwrite",
            "augmentation_cache_dir": str(cache_root / "rotation_cache"),
            "base_cache_dir": str(cache_root / "base_cache"),
            "rgb_cache_dir": str(cache_root / "rgb_cache"),
            "depth_cache_dir": str(cache_root / "depth_cache"),
            "rgb_staging_cache_dir": str(cache_root / "rgb_staging_cache"),
            "mask_mode": "geometry_proxy",
        }
        data_args = {k: v for k, v in kwargs.items() if k not in ("augmentation_cache_dir", "cache_mode")}
        data_args.update(profile=PROFILE, rgb_part_mode="support_anchored", representation_seed=42,
                         rgb_top_ratio=0.02, depth_global_top_ratio=0.02, negative_slope=0.02,
                         image_size=448, dino_model=DINO_MODEL,
                         base_cache_mode="readwrite", rgb_cache_mode="readwrite", depth_cache_mode="readwrite")
        data = prepare_data(no_sam_context=no_sam_context, geometry_audit=geometry_audit, **data_args)
        mask_override_audit = apply_geometry_proxy_mask(data)
        support_files = list(data.get("support_files", []))
        if support_files != expected_support:
            raise RuntimeError(f"prepare_data selected {support_files}, expected strict-K {expected_support}")
        if len(data.get("train_base", [])) != shot or len(data.get("rgb_train", [])) != shot or len(data.get("depth_train", [])) != shot:
            raise RuntimeError("prepare_data exposed a non-K training support set")
        # prepare_data performs only the candidate DepthEncodingState.fit.
        # Scalar-depth fitting belongs to the candidate provider, below.
        verify_pre_provider_fit(depth_fit_records, scalar_fit_records, expected_support)

        groups = make_strict_k_groups(category, data["rgb_train"], data["depth_train"], SupportGroup)
        if len(groups) != shot:
            raise RuntimeError("support group count differs from K")
        compact_tests(data["rgb_test"])
        compact_tests(data["depth_test"])
        provider = DepthNormalProviderGeometryV2(audit=geometry_audit, data=data, groups=groups, category=category, config=cfg,
                                       cache_root=cache_root / "geometry_dino_cache",
                                       cache_mode="readwrite", device=device, representation_seed=42)
        # The scalar fit is triggered inside the provider's __init__; verify it
        # before any support/query RGB or Geometry feature capture starts.
        verify_post_provider_fit(depth_fit_records, scalar_fit_records, expected_support)
        data["depth_test"].clear()
        for group in groups:
            group.original_depth.pop("dino", None)
        for entry in data["depth_train"]:
            entry.pop("dino", None)
        release_memory(device)

        ids, support_manifest, rotation_audits, mask_audits = support_store(
            data, groups, provider, token_root, cfg, kwargs, "single_rotation", save_support=capture.save_support)
        if ids != [f"{category}/train/good/{name}" for name in expected_support]:
            raise RuntimeError("support_store captured source IDs differ from strict-K view")
        provider.release_support_inputs()
        for name in ("depth_train", "train_base"):
            data[name].clear()
        release_memory(device)

        # Capture query RGB entries explicitly; no entry_arrays monkey-patch.
        n_query = len(data["test_base"])
        for i, rgb_entry in enumerate(data["rgb_test"]):
            flat, mask = entry_arrays(rgb_entry)
            capture.save_query(rgb_entry, flat, mask)
            del flat, mask
            if (i + 1) % 16 == 0 or i + 1 == n_query:
                release_memory(device)
        # Rebuild query Geometry features under this K-specific depth state.
        for i in range(n_query):
            geom_entry = provider.query_entry(i, record=False, log_progress=True)
            flat, mask = entry_arrays(geom_entry)
            capture.save_query(geom_entry, flat, mask)
            del flat, mask, geom_entry
            if (i + 1) % 4 == 0 or i + 1 == n_query:
                release_memory(device)

        capture_manifest_path = capture.write_capture_manifest()
        expected_calls = {"support_rgb": 4 * shot, "support_geometry": 4 * shot,
                          "query_rgb": n_query, "query_geometry": n_query}
        if capture.calls != expected_calls:
            raise RuntimeError(f"capture call counts mismatch: {capture.calls} != {expected_calls}")
        if no_sam_context.calls.get("sam_initializations", -1) != 0 or not no_sam_context.last_signature:
            raise RuntimeError("No-SAM guard failed")
        torch.cuda.synchronize(device)
        if not dino_runtime_audit["state_load_events"]:
            raise RuntimeError("DINOv2 Hub did not report a pretrained state-dict load")
        if not all(x.get("matches_phase9b5_candidate") for x in dino_runtime_audit["state_load_events"]):
            raise RuntimeError("runtime-loaded DINOv2 checkpoint SHA256 differs from the audited candidate")
        geometry_runtime = geometry_audit.finish(n_query, shot)
        provider_meta = provider.meta()
        if provider_meta.get("dino", {}).get("layer_offsets_actual") != [4]:
            raise RuntimeError("Geometry DINO encoder did not use the audited B4 offset")
        if provider_meta.get("depth_state", {}).get("signature") is None:
            raise RuntimeError("missing K-specific DepthNormalProvider state signature")

        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        alignment_audit = build_bundle_v21(raw_root, bundle_path, category=category,
                                           seed=SEED, support_files=expected_support, device=device)
        source_hash_rows = source["rows"]
        view_manifest_sha = sha256_file(view_root / "PHASE9C1_VIEW_MANIFEST.json")
        bundle_receipt = patch_bundle_metadata(bundle_path, shot, expected_support,
                                               depth_fit_records[0], scalar_fit_records[0],
                                               provider_meta, view_manifest_sha, source_hash_rows)
        bundle_validation = validate_bundle(bundle_path, shot, expected_support, n_query, category=category)
        with np.load(bundle_path, allow_pickle=False) as z:
            bundle_arrays = {key: z[key] for key in z.files}
        validated_meta, validated_manifest, validated_masks, validated_digest = validate_bundle_fewshot(
            bundle_arrays, bundle_path
        )
        bundle_contract_validation = {
            "implementation": "scmr_ad_frontend.bundle_validation.validate_bundle_fewshot",
            "status": "PASS", "bundle_sha256": validated_digest,
            "query_image_count": len(validated_manifest),
            "query_mask_shape": list(validated_masks.shape),
            "support_source_count": len(set(np.asarray(bundle_arrays["support_group_id"]).astype(str).tolist())),
            "k_shots": int(validated_meta["k_shots"]),
        }

        receipt = {
            "schema": "SCMR_PHASE11D2D_CAPTURE_CASE_V1",
            "status": "PASS_STRICT_K_FEATURE_CAPTURE",
            "category": category,
            "seed_namespace": SEED,
            "shot": shot,
            "support_files": expected_support,
            "support_group_builder": {
                "name": "scmr_ad_frontend.strict_k.make_strict_k_groups",
                "strict_k_module_sha256": sha256_file(Path(__file__).with_name("strict_k.py")),
                "minimum_groups": 1,
                "legacy_make_groups_minimum": 3,
                "scope": "feature_capture_only; no source-level LOO is run in Phase 9C1",
                "downstream_calibration": "support_only_spatial_patch_holdout_v1",
                "one_source_E3b": "identity fallback because no cross-source pair exists",
                "script_sha256": sha256_file(Path(__file__).resolve()),
            },
            "dataset_view_manifest_sha256": view_manifest_sha,
            "capture_manifest_sha256": sha256_file(capture_manifest_path),
            "parent_bundle_path": str(bundle_path.resolve()),
            "parent_bundle_sha256": bundle_receipt["bundle_sha256"],
            "parent_bundle_bytes": bundle_receipt["bundle_bytes"],
            "alignment_audit": jsonable(alignment_audit),
            "capture_store": jsonable(capture.summary()),
            "capture_hooks_used": False,
            "legacy_bundle_builder_used": False,
            "legacy_geometry_cache_base_used": False,
            "alignment_implementation": "scmr_ad_frontend.alignment.build_bundle_v21",
            "alignment_implementation_sha256": sha256_file(Path(__file__).with_name("alignment.py")),
            "entry_implementation_sha256": sha256_file(Path(__file__).with_name("entries.py")),
            "cache_implementation": "scmr_ad_frontend.backbone.cache.FrozenGridFeatureCache",
            "cache_implementation_sha256": sha256_file(Path(__file__).parent / "backbone" / "cache.py"),
            "geometry_encoder_class": type(provider.encoder).__module__ + "." + type(provider.encoder).__name__,
            "bundle_receipt": bundle_receipt,
            "bundle_validation": bundle_validation,
            "bundle_contract_validation": bundle_contract_validation,
            "local_helper_runtime": {
                "rot4": rot4_runtime_stats(),
                "memory": memory_runtime_stats(),
                "part_builder": part_runtime_stats(),
                "bundle_validation": bundle_runtime_stats(),
                "profile": PROFILE,
            },
            "depth_encoding_state_fit": depth_fit_records[0],
            "scalar_depth_state_fit": scalar_fit_records[0],
            "depth_normal_provider_meta": jsonable(provider_meta),
            "support_manifest": jsonable(support_manifest),
            "rotation_audits": jsonable(rotation_audits),
            "mask_audits": jsonable(mask_audits),
            "mask_substitution_audit": jsonable(mask_override_audit),
            "capture_calls": capture.calls,
            "expected_capture_calls": expected_calls,
            "capture_store_summary": capture.summary(),
            "no_sam": {"receipt": jsonable(no_sam_receipt),
                       "sam_initializations": no_sam_context.calls.get("sam_initializations"),
                       "signature": getattr(no_sam_context, "last_signature", None)},
            "rgb_data_runtime": jsonable(no_sam_context.last_runtime),
            "layer_hooks": jsonable(layer_hook_receipts),
            "explicit_geometry": geometry_runtime,
            "explicit_b4": {"legacy_layer_hooks_executed": False, "offsets": [4],
                            "block_index_zero_based": 8, "role_stats": runtime_stats(),
                            "no_sam_rgb_calls": dict(no_sam_context.calls)},
            "config": jsonable(cfg.as_dict()),
            "source_hashes": source_hash_rows,
            "source_provenance": {key: value for key, value in source.items() if key != "rows"},
            "dino_checkpoint_candidate": checkpoint_candidate(),
            "dino_runtime_load_audit": jsonable(dino_runtime_audit),
            "test_gt_used_for_fit": False,
            "test_labels_used_for_fit": False,
            "rot4_views_are_augmentations_not_independent_samples": True,
            "elapsed_seconds": time.perf_counter() - start,
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        }
        receipt_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(receipt_dir / "runtime_receipt.json", receipt)
        atomic_json(receipt_dir / "depth_state_receipt.json", {
            "shot": shot, "support_files": expected_support,
            "depth_encoding_state_fit": depth_fit_records[0],
            "scalar_depth_state_fit": scalar_fit_records[0],
            "provider_meta": jsonable(provider_meta),
        })
        atomic_json(receipt_dir / "bundle_receipt.json", bundle_receipt)
        atomic_json(receipt_dir / "view_manifest.json", view_manifest)
        atomic_json(receipt_dir / "capture_manifest_summary.json", {
            "capture_manifest_sha256": sha256_file(capture_manifest_path),
            "calls": capture.calls,
            "support_record_count": len(capture.support_records),
            "query_record_count": len(capture.query_records),
            "support_files": expected_support,
            "query_images": n_query,
        })
        atomic_json(receipt_dir / "source_hashes.json", {row["path"]: row["sha256"] for row in source_hash_rows})
        atomic_json(receipt_dir / "status.json", {"status": "PASS_STRICT_K_FEATURE_CAPTURE", "shot": shot,
                                                    "bundle_sha256": bundle_receipt["bundle_sha256"]})
        print(f"PHASE11D2D_SHOT{shot}=PASS_STRICT_K_FEATURE_CAPTURE", flush=True)
        print(f"PHASE11D2D_BUNDLE={bundle_path}", flush=True)
        print(f"PHASE11D2D_BUNDLE_SHA256={bundle_receipt['bundle_sha256']}", flush=True)
        return receipt
    except BaseException as exc:
        receipt_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(receipt_dir / "ERROR.json", {"shot": shot, "error": str(exc), "traceback": traceback.format_exc()})
        raise
    finally:
        try:
            if provider is not None:
                provider.release()
        except Exception:
            pass
        if restore_dino_runtime is not None:
            try:
                restore_dino_runtime()
            except Exception:
                pass
        try:
            release_memory(device)
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
