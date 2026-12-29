"""Build an immutable deployment state from strict-K normal support only.

The exporter deliberately loads only support feature arrays from the feature
bundle. It does not read query features, query RGB shards, test labels, or GT.
All work in this command is offline initialization and is excluded from online
predict_one latency.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .provenance import verify_scoring_source

from mmvad.methods.e0.calibration_fit_e0 import fit_e0_readout
from mmvad.methods.m2f.bank_builder import F20, fixed_budget_banks, normalize, support_banks_input

SUPPORT_KEYS = (
    "support_rgb",
    "support_geo",
    "support_group_id",
    "support_view_id",
    "support_angle",
    "support_patch_id",
)
ANGLES = (0, 90, 180, 270)
FORMAT_VERSION = "SCMR_AD_DEPLOYMENT_STATE_V1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json_write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def _read_strict_support_bundle(path: Path, category: str, shot: int) -> tuple[dict[str, np.ndarray], dict, list[str]]:
    selected = [f"{i:03d}.png" for i in range(shot)]
    with np.load(path, allow_pickle=False) as z:
        missing = sorted(set(SUPPORT_KEYS + ("metadata_json",)) - set(z.files))
        if missing:
            raise ValueError(f"Feature bundle missing support fields: {missing}")
        arrays = {k: np.asarray(z[k]) for k in SUPPORT_KEYS}
        meta = json.loads(str(z["metadata_json"].item()))

    if meta.get("version") != "G521_PAIRED_FEATURE_BUNDLE_V2":
        raise ValueError("Feature schema mismatch")
    if meta.get("sam_enabled") is not False or meta.get("layer_offsets") != [4] or meta.get("one_based_block") != 9 or meta.get("common_grid") != [32, 32]:
        raise ValueError("Backbone/grid/NoSAM metadata mismatch")
    if int(meta.get("k_shots", -1)) != shot or meta.get("support_files") != selected:
        raise ValueError("Strict-K support identity mismatch")
    protocol = meta.get("strict_k_protocol", {})
    if protocol.get("query_features_rebuilt_under_k_specific_state") is not True:
        raise ValueError("Strict-K query-state provenance missing")
    if protocol.get("test_gt_used_for_fit") is not False:
        raise ValueError("Bundle does not explicitly certify test-GT-free fitting")
    for key in ("depth_encoding_state_fit_input_files", "scalar_depth_state_fit_input_files"):
        if protocol.get(key) != selected:
            raise ValueError(f"{key} does not match selected support files")

    groups = arrays["support_group_id"].astype(str)
    angles = np.asarray(arrays["support_angle"], dtype=np.int32)
    patches = np.asarray(arrays["support_patch_id"], dtype=np.int32)
    rgb = np.asarray(arrays["support_rgb"], dtype=np.float32)
    geo = np.asarray(arrays["support_geo"], dtype=np.float32)
    expected_groups = {f"{category}/train/good/{name}" for name in selected}
    if set(groups.tolist()) != expected_groups:
        raise ValueError("Physical normal support source identities mismatch")
    if not (len(groups) == len(angles) == len(patches) == len(rgb) == len(geo)):
        raise ValueError("Support feature/identity row count mismatch")
    if rgb.ndim != 2 or rgb.shape[1] != 768 or geo.ndim != 2 or geo.shape[1] != 1536:
        raise ValueError("Support feature dimensions do not match frozen contract")
    if not np.isfinite(rgb).all() or not np.isfinite(geo).all():
        raise ValueError("Non-finite support features")
    if np.any((patches < 0) | (patches >= 1024)):
        raise ValueError("Support patch ID outside 32x32 grid")
    for group in sorted(expected_groups):
        group_angles = set(angles[groups == group].tolist())
        if group_angles != set(ANGLES):
            raise ValueError(f"Incomplete ROT4 support views for {group}: {group_angles}")
        for angle in ANGLES:
            m = (groups == group) & (angles == angle)
            if not np.any(m) or len(np.unique(patches[m])) != int(m.sum()):
                raise ValueError(f"Empty or duplicated support patch IDs: {group}/{angle}")
    return arrays, meta, selected


def _support_shards(manifest_path: Path, category: str, selected: list[str]) -> dict[tuple[str, int], Path]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("category") != category:
        raise ValueError("Capture manifest category mismatch")
    root = manifest_path.resolve().parent
    out: dict[tuple[str, int], Path] = {}
    for row in payload.get("support_records", []):
        if row.get("branch") != "rgb":
            continue
        if row.get("split") != "train":
            raise ValueError("Support RGB record has non-train split")
        key = (str(row["source_id"]), int(row["angle"]))
        if key in out:
            raise ValueError(f"Duplicate support RGB capture record: {key}")
        if Path(key[0]).name not in selected:
            raise ValueError(f"Unexpected support source in capture manifest: {key[0]}")
        # Match the frozen load_capture_paths path rule, while only resolving
        # support records; query/test records are neither opened nor required.
        path = (root / "support" / "rgb" / Path(str(row["path"])).name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise FileNotFoundError(f"Missing/unsafe normal support RGB shard: {key} -> {path}")
        out[key] = path

    expected_groups = {f"{category}/train/good/{name}" for name in selected}
    expected = {(group, angle) for group in expected_groups for angle in ANGLES}
    if set(out) != expected:
        missing = sorted(expected - set(out))
        extra = sorted(set(out) - expected)
        raise ValueError(f"Support capture identity mismatch; missing={missing}, extra={extra}")
    return out


def _load_geometry_states(depth_receipt_path: Path, category: str, shot: int, selected: list[str]) -> dict:
    receipt = json.loads(depth_receipt_path.read_text(encoding="utf-8"))
    if int(receipt.get("shot", -1)) != shot or receipt.get("support_files") != selected:
        raise ValueError("Geometry state receipt does not match strict-K support selection")
    depth = receipt.get("depth_encoding_state_fit", {})
    scalar = receipt.get("scalar_depth_state_fit", {})
    provider = receipt.get("provider_meta", {})
    if depth.get("input_files") != selected or int(depth.get("input_count", -1)) != shot:
        raise ValueError("DepthEncodingState was not fitted on exactly the selected normal support")
    if scalar.get("input_files") != selected or int(scalar.get("input_count", -1)) != shot:
        raise ValueError("ScalarDepthState was not fitted on exactly the selected normal support")
    if scalar.get("variant") != "plane_black":
        raise ValueError(f"Unexpected scalar depth variant: {scalar.get('variant')}")
    depth_state = depth.get("state", {})
    scalar_state = scalar.get("state", {})
    required_depth = ("orientation_sign", "value_low", "value_high", "q_low", "q_high")
    required_scalar = ("value_low", "value_high", "q_low", "q_high", "orientation_sign", "background_fill", "per_query_centering")
    if any(k not in depth_state for k in required_depth):
        raise ValueError("DepthEncodingState fields incomplete")
    if any(k not in scalar_state for k in required_scalar):
        raise ValueError("ScalarDepthState fields incomplete")
    if scalar_state.get("per_query_centering") is not False:
        raise ValueError("Unexpected per-query depth centering for frozen plane_black profile")
    if not np.isfinite([float(depth_state[k]) for k in required_depth]).all():
        raise ValueError("Non-finite DepthEncodingState value")
    if not np.isfinite([float(scalar_state[k]) for k in required_scalar if k != "per_query_centering"]).all():
        raise ValueError("Non-finite ScalarDepthState value")

    # Verify both immutable state signatures using the exact dataclass field sets.
    depth_payload = {k: float(depth_state[k]) for k in required_depth}
    depth_sig = hashlib.sha256(json.dumps(depth_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]
    if depth_sig != depth.get("state_signature"):
        raise ValueError("DepthEncodingState signature mismatch")
    scalar_payload = {
        "variant": str(scalar.get("variant")),
        "value_low": float(scalar_state["value_low"]),
        "value_high": float(scalar_state["value_high"]),
        "q_low": float(scalar_state["q_low"]),
        "q_high": float(scalar_state["q_high"]),
        "background_fill": float(scalar_state["background_fill"]),
        "orientation_sign": float(scalar_state["orientation_sign"]),
        "per_query_centering": bool(scalar_state["per_query_centering"]),
        "support_only_fit": True,
    }
    scalar_sig = hashlib.sha256(json.dumps(scalar_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]
    provider_state = provider.get("depth_state", {})
    if provider_state.get("signature") != scalar_sig or provider_state.get("support_only_fit") is not True:
        raise ValueError("Provider ScalarDepthState signature/support provenance mismatch")
    if provider_state.get("variant") != scalar_payload["variant"]:
        raise ValueError("Provider ScalarDepthState variant mismatch")

    # The paired capture worker writes runtime_receipt.json beside this receipt.
    runtime_path = depth_receipt_path.with_name("runtime_receipt.json")
    runtime = {}
    if runtime_path.is_file():
        runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
        if runtime.get("test_gt_used_for_fit") is not False or runtime.get("test_labels_used_for_fit") is not False:
            raise ValueError("Runtime receipt does not certify test-label/GT-free fitting")
        if runtime.get("depth_encoding_state_fit", {}).get("input_files") != selected:
            raise ValueError("Runtime receipt DepthEncodingState support provenance mismatch")
        if runtime.get("scalar_depth_state_fit", {}).get("input_files") != selected:
            raise ValueError("Runtime receipt ScalarDepthState support provenance mismatch")
    else:
        raise FileNotFoundError(f"Expected paired runtime receipt beside depth state receipt: {runtime_path}")

    return {
        "depth_encoding_state_fit": depth,
        "scalar_depth_state_fit": scalar,
        "provider_meta": provider,
        "runtime_receipt_sha256": sha256_file(runtime_path),
        "runtime_source_hashes": runtime.get("source_hashes", []),
        "runtime_config": runtime.get("config", {}),
        "dino_checkpoint_candidate": runtime.get("dino_checkpoint_candidate", {}),
        "dino_runtime_load_audit": runtime.get("dino_runtime_load_audit", {}),
    }


def export_state(
    *, bundle_path: Path, capture_manifest_path: Path, depth_state_receipt_path: Path,
    category: str, shot: int, seed: int, output_dir: Path,
) -> dict:
    if shot not in (1, 2, 4) or seed != 42:
        raise ValueError("Only frozen First-K seed42 (1/2/4-shot) is enabled")
    for p in (bundle_path, capture_manifest_path, depth_state_receipt_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite deployment state: {output_dir}")

    arrays, bundle_meta, selected = _read_strict_support_bundle(bundle_path, category, shot)
    shards = _support_shards(capture_manifest_path, category, selected)
    geometry_state = _load_geometry_states(depth_state_receipt_path, category, shot, selected)

    # Offline only: E0 support-only spatial-block calibration.
    readout, calibration_audit = fit_e0_readout(
        arrays, k=5, temperature=0.05, chunk=32, n_folds=4, grid_size=32
    )
    calibration_summary = readout.summary()
    for branch in ("rgb", "geometry"):
        for family in ("image_calibrators", "pixel_calibrators"):
            c = calibration_summary[family][branch]
            if not np.isfinite([float(c["median"]), float(c["scale"]), float(c["negative_slope"]) ]).all() or float(c["scale"]) <= 0:
                raise ValueError(f"Invalid serialized calibrator: {family}/{branch}")

    # Offline only: exact support-only BBMA/F20 bank and normal Geometry bank.
    bank_inputs = support_banks_input(arrays, selected, shot, shards)
    banks, bank_details = fixed_budget_banks(
        bank_inputs["old_mem"], bank_inputs["border_mem"],
        category=category, shot=shot, seed=seed, sample_seed=0,
    )
    rgb_f20 = np.asarray(banks[F20], dtype=np.float32)
    geometry_bank = np.asarray(normalize(arrays["support_geo"]), dtype=np.float32)
    if len(rgb_f20) != bank_inputs["old_rows"]:
        raise RuntimeError("F20 fixed-budget row count mismatch")
    if not np.isfinite(rgb_f20).all() or not np.isfinite(geometry_bank).all():
        raise ValueError("Non-finite deployment memory bank")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=output_dir.name + ".tmp-", dir=output_dir.parent))
    try:
        np.savez_compressed(
            temp_dir / "memory_banks.npz",
            rgb_f20=rgb_f20,
            geometry_support=geometry_bank,
        )
        _json_write(temp_dir / "calibration.json", {
            "format": "SCMR_AD_CALIBRATION_V1",
            "calibration_protocol": "support_only_canonical_adaptive_spatial_block_holdout_v2",
            "readout": calibration_summary,
            "calibration_audit_records": len(calibration_audit),
            "calibration_audit": calibration_audit,
        })
        _json_write(temp_dir / "geometry_state.json", {
            "format": "SCMR_AD_GEOMETRY_STATE_V1",
            "category": category,
            "shot": shot,
            "support_files": selected,
            **geometry_state,
        })
        _json_write(temp_dir / "support_provenance.json", {
            "category": category,
            "shot": shot,
            "seed": seed,
            "support_files": selected,
            "support_group_ids": sorted(set(arrays["support_group_id"].astype(str).tolist())),
            "support_capture_records": [
                {"source_id": key[0], "angle": key[1], "path": str(path), "sha256": sha256_file(path)}
                for key, path in sorted(shards.items())
            ],
            "support_raw_parent_max_abs_error": bank_inputs["raw_parent_max_abs_error"],
            "test_features_used_for_state": False,
            "test_labels_used_for_state": False,
            "test_gt_used_for_state": False,
        })

        files = {}
        for name in ("memory_banks.npz", "calibration.json", "geometry_state.json", "support_provenance.json"):
            p = temp_dir / name
            files[name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
        source_manifest = verify_scoring_source()
        manifest = {
            "format": FORMAT_VERSION,
            "case": {"dataset": "mvtec3d", "category": category, "shot": shot, "seed": seed},
            "support_files": selected,
            "backbone": {"model": "dinov2_vitb14", "layer_offsets": [4], "one_based_block": 9},
            "rgb_grid": [32, 32],
            "rgb_dim": 768,
            "geometry_grid": [32, 32],
            "geometry_dim": 1536,
            "query_retrievals": {
                "e0_geometry_chunk": 32,
                "umr_geometry_chunk": 48,
                "rgb_core_chunk": 48,
                "rgb_ring_chunk": 48,
                "passes_per_image": 4,
            },
            "offline_only": ["support_calibration", "bbma_f20_bank_construction", "geometry_state_fit", "model_load", "deployment_state_load"],
            "online_input_contract": ["raw_rgb", "organized_xyz"],
            "test_data_used_for_state": False,
            "calibration_protocol": "support_only_canonical_adaptive_spatial_block_holdout_v2",
            "bank_details": bank_details[F20],
            "bank_rows": int(len(rgb_f20)),
            "geometry_rows": int(len(geometry_bank)),
            "inputs": {
                "feature_bundle_sha256": sha256_file(bundle_path),
                "capture_manifest_sha256": sha256_file(capture_manifest_path),
                "depth_state_receipt_sha256": sha256_file(depth_state_receipt_path),
                "runtime_receipt_sha256": geometry_state["runtime_receipt_sha256"],
                "source_manifest_sha256": sha256_file(source_manifest),
            },
            "files": files,
        }
        _json_write(temp_dir / "manifest.json", manifest)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temp_dir, output_dir)
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    return manifest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Export SCMR-AD offline deployment state from strict-K normal support only")
    p.add_argument("--bundle", required=True, type=Path)
    p.add_argument("--capture-manifest", required=True, type=Path)
    p.add_argument("--depth-state-receipt", required=True, type=Path)
    p.add_argument("--category", required=True)
    p.add_argument("--shot", required=True, type=int, choices=(1, 2, 4))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", required=True, type=Path)
    args = p.parse_args(argv)
    manifest = export_state(
        bundle_path=args.bundle.resolve(),
        capture_manifest_path=args.capture_manifest.resolve(),
        depth_state_receipt_path=args.depth_state_receipt.resolve(),
        category=args.category,
        shot=args.shot,
        seed=args.seed,
        output_dir=args.output_dir.resolve(),
    )
    print(json.dumps({"status": "PASS_SCMR_AD_ONLINE_STATE_EXPORT", "output_dir": str(args.output_dir.resolve()), "manifest": manifest}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
