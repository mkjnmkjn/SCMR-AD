from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import statistics
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
CFM99_SOURCE_PATH = ROOT / "src/scmr_ad/evaluation/cfm99.py"
CFM99_UPSTREAM_PATH = CFM99_SOURCE_PATH.with_name("_ads_au_pro.py")
sys.path.insert(0, str(ROOT / "src"))

from scmr_ad.core import MAP_KEYS, METHODS
from scmr_ad.prediction import (
    METHOD_NAMES,
    load_predictions,
    validate_prediction,
)
from scmr_ad.evaluation.native import (
    auc_exact,
    gt_native,
)
from scmr_ad.evaluation.official import (
    ARCHIVE_SHA256,
    PRO_KEYS,
    official_modules,
)

from scmr_ad.evaluation.cfm99 import (
    FPR_LIMITS as CFM99_FPR_LIMITS,
    NUM_THRESHOLDS as CFM99_NUM_THRESHOLDS,
    PRO_KEYS as CFM99_PRO_KEYS,
    REFERENCE_BLOB_SHA as CFM99_REFERENCE_BLOB_SHA,
    SOURCE_URL as CFM99_SOURCE_URL,
    calculate_au_pro_pct as calculate_au_pro_cfm99,
)

if tuple(PRO_KEYS) != tuple(CFM99_PRO_KEYS):
    raise RuntimeError("CFM99 metric key mismatch")


CATEGORIES = [
    "bagel", "cable_gland", "carrot", "cookie", "dowel",
    "foam", "peach", "potato", "rope", "tire",
]

SEED = 42
SIZE = 224

PROTOCOL = "SCMR_MVTEC3D_224_CFM99_V1"

METRICS = [
    "I_AUROC_pct",
    "P_AUROC_pct",
    *PRO_KEYS,
]

MAIN_FIELDS = [
    "category",
    "shot",
    "seed",
    "method",
    "method_id",
    "protocol",
    "n_images",
    *METRICS,
]

AUDIT_FIELDS = [
    "category",
    "shot",
    "seed",
    "method",
    "method_image_score_I_AUROC_pct",
    "official_mapmax_I_AUROC_pct",
    "official_minus_method_pp",
    "absolute_difference_pp",
]


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(4 * 1024 * 1024), b""
        ):
            h.update(block)
    return h.hexdigest()


def object_sha(value):
    raw = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def resolve_path(value):
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = ROOT / p
    return p.resolve()


def resize_predictions_224(maps):
    """32x32 -> 224x224, preserving current bilinear convention."""

    x = torch.from_numpy(
        np.ascontiguousarray(maps, dtype=np.float32)
    ).unsqueeze(1)

    with torch.inference_mode():
        y = F.interpolate(
            x,
            size=(SIZE, SIZE),
            mode="bilinear",
            align_corners=False,
        )

    result = y[:, 0].numpy()

    if result.shape != (len(maps), SIZE, SIZE):
        raise RuntimeError("Prediction resize shape mismatch")

    if not np.isfinite(result).all():
        raise RuntimeError("Nonfinite resized predictions")

    return result.astype(np.float32, copy=False)


def resize_masks_224(masks):
    """Binarize native GT first, then use nearest-neighbor resize."""

    result = []

    for mask in masks:
        binary = np.asarray(mask, dtype=np.uint8)

        image = Image.fromarray(binary * 255)

        resized = image.resize(
            (SIZE, SIZE),
            resample=Image.Resampling.NEAREST,
        )

        output = np.asarray(resized) > 0

        result.append(output.astype(np.uint8))

    return result


def pixel_auc_224(predictions, masks):
    """Global pixel AUROC, exact ranking, half credit for ties."""

    positive_parts = []
    negative_parts = []

    for pred, gt in zip(predictions, masks):
        gt = gt.astype(bool)

        positive_parts.append(pred[gt])
        negative_parts.append(pred[~gt])

    positive = np.concatenate(positive_parts).astype(
        np.float32, copy=False
    )
    negative = np.concatenate(negative_parts).astype(
        np.float32, copy=False
    )

    return auc_exact(positive, negative)


def official_mapmax_auc(predictions, labels, functions):
    curve = functions["compute_classification_roc"](
        anomaly_maps=list(predictions),
        scoring_function=np.max,
        ground_truth_labels=labels.tolist(),
    )

    return float(
        functions["trapezoid"](*curve) * 100.0
    )


def evaluate_map_224(predictions, masks, labels, functions):
    """P-AUROC and CFM99 sampled PRO on identical 224 inputs."""

    pixel_auc = pixel_auc_224(predictions, masks)

    pro_metrics = calculate_au_pro_cfm99(
        anomaly_maps=list(predictions),
        ground_truth_maps=list(masks),
    )

    mapmax_auc = official_mapmax_auc(
        predictions,
        labels,
        functions,
    )

    result = {
        "P_AUROC_pct": float(pixel_auc),
        **{
            key: float(value)
            for key, value in pro_metrics.items()
        },
        "official_mapmax_I_AUROC_pct": float(mapmax_auc),
    }

    for key, value in result.items():
        if not np.isfinite(value) or not -1e-6 <= value <= 100.000001:
            raise RuntimeError(f"Invalid metric: {key}={value}")

    return result


def summarize(rows, group_fields):
    grouped = {}

    for row in rows:
        key = tuple(row[k] for k in group_fields)
        grouped.setdefault(key, []).append(row)

    result = []

    for key, subset in sorted(grouped.items()):
        item = {
            name: value
            for name, value in zip(group_fields, key)
        }

        item["n_categories"] = len(
            {r["category"] for r in subset}
        )

        for metric in METRICS:
            item[metric] = statistics.mean(
                float(r[metric]) for r in subset
            )

        result.append(item)

    return result


def evaluate_case(
    category,
    shot,
    source_root,
    dataset_root,
    output_root,
    functions,
    image_source,
):
    case_name = f"{category}_k{shot}_seed{SEED}"

    case_dir = source_root / "cases" / case_name

    required = [
        case_dir / "prediction_receipt.json",
        case_dir / "predictions.npz",
        case_dir / "image_scores.csv",
    ]

    for p in required:
        if not p.is_file():
            raise FileNotFoundError(p)

    print(f"\n[EVALUATE 224] {category} K{shot}", flush=True)

    # Prediction must be validated before any GT discovery.
    validate_prediction(
        case_dir, category, shot, SEED
    )

    maps, ids, scores = load_predictions(
        case_dir, category, shot, SEED
    )

    # Read original GT only after predictions are frozen.
    gt_paths, native_masks, gt_metadata, labels = gt_native(
        dataset_root, category, ids
    )

    if set(labels.tolist()) != {0, 1}:
        raise RuntimeError("Both normal and anomalous samples are required")

    masks_224 = resize_masks_224(native_masks)

    # Only E0, BBMA and UMR have distinct pixel maps.
    map_results = {}

    for method in METHODS[:3]:
        raw_maps = maps[MAP_KEYS[method]]

        predictions_224 = resize_predictions_224(raw_maps)

        result = evaluate_map_224(
            predictions_224,
            masks_224,
            labels,
            functions,
        )

        map_results[method] = result

        del predictions_224
        gc.collect()

    # CIR inherits UMR's pixel map, but keeps its own image score.
    map_results[METHODS[3]] = map_results[METHODS[2]]

    rows = []
    audit_rows = []

    for method in METHODS:
        name = METHOD_NAMES[method]

        method_image_auc = float(
            roc_auc_score(labels, scores[method]) * 100.0
        )

        map_result = map_results[method]

        mapmax_auc = map_result[
            "official_mapmax_I_AUROC_pct"
        ]

        if image_source == "method_score":
            selected_image_auc = method_image_auc
        else:
            selected_image_auc = mapmax_auc

        row = {
            "category": category,
            "shot": shot,
            "seed": SEED,
            "method": name,
            "method_id": method,
            "protocol": PROTOCOL,
            "n_images": len(ids),
            "I_AUROC_pct": selected_image_auc,
            "P_AUROC_pct": map_result["P_AUROC_pct"],
        }

        for key in PRO_KEYS:
            row[key] = map_result[key]

        rows.append(row)

        audit_rows.append({
            "category": category,
            "shot": shot,
            "seed": SEED,
            "method": name,
            "method_image_score_I_AUROC_pct": method_image_auc,
            "official_mapmax_I_AUROC_pct": mapmax_auc,
            "official_minus_method_pp": mapmax_auc - method_image_auc,
            "absolute_difference_pp": abs(
                mapmax_auc - method_image_auc
            ),
        })

    case_output = output_root / "cases" / case_name
    case_output.mkdir(parents=True, exist_ok=False)

    prediction_hashes = {
        p.name: sha_file(p)
        for p in required
    }

    case_result = {
        "identity": {
            "category": category,
            "shot": shot,
            "seed": SEED,
        },
        "protocol": PROTOCOL,
        "resolution": [SIZE, SIZE],
        "metrics": rows,
    }

    write_json(
        case_output / "metrics.json",
        case_result,
    )

    case_receipt = {
        "schema": "SCMR_MVTEC3D_224_CFM99_CASE_RECEIPT_V1",
        "status": "PASS",
        "identity": case_result["identity"],
        "prediction_files": prediction_hashes,
        "gt_inventory_sha256": object_sha(gt_metadata),
        "gt_files": gt_metadata,
        "official_archive_sha256": ARCHIVE_SHA256,
"aupro_implementation_sha256": sha_file(CFM99_SOURCE_PATH),
        "aupro_upstream_sha256": sha_file(CFM99_UPSTREAM_PATH),
        "evaluation_script_sha256": sha_file(__file__),
        "resolution": [SIZE, SIZE],
        "prediction_resize": "bilinear_align_corners_false",
        "gt_resize": "binary_raw_gt0_then_nearest",
        "image_auroc_source": image_source,
    }

    write_json(
        case_output / "receipt.json",
        case_receipt,
    )

    return rows, audit_rows, case_receipt


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source-experiment",
        default="../experiments/mvtec3d_main",
    )

    parser.add_argument(
        "--dataset-root",
        required=True,
    )

    parser.add_argument(
        "--output",
        default="../experiments/mvtec3d_224",
    )

    parser.add_argument(
        "--categories",
        nargs="+",
        default=["all"],
    )

    parser.add_argument(
        "--shots",
        nargs="+",
        type=int,
        choices=(1, 2, 4),
        default=[1, 2, 4],
    )

    parser.add_argument(
        "--image-auroc-source",
        choices=("method_score", "official_mapmax"),
        default="method_score",
    )

    args = parser.parse_args()

    categories = (
        CATEGORIES
        if args.categories == ["all"]
        else args.categories
    )

    if (
        not categories
        or len(set(categories)) != len(categories)
        or any(c not in CATEGORIES for c in categories)
    ):
        parser.error("Invalid category selection")

    if not args.shots or len(set(args.shots)) != len(args.shots):
        parser.error("Invalid shot selection")

    source_root = resolve_path(args.source_experiment)
    dataset_root = resolve_path(args.dataset_root)
    output_root = resolve_path(args.output)

    if not source_root.is_dir():
        raise FileNotFoundError(source_root)

    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)

    if output_root.exists():
        raise RuntimeError(
            f"Output already exists; refusing overwrite: {output_root}"
        )

    # Preflight every source case before creating the output.
    case_plan = []

    for category in categories:
        for shot in args.shots:
            case = (
                source_root / "cases"
                / f"{category}_k{shot}_seed{SEED}"
            )

            for name in [
                "prediction_receipt.json",
                "predictions.npz",
                "image_scores.csv",
            ]:
                if not (case / name).is_file():
                    raise FileNotFoundError(case / name)

            case_plan.append((category, shot))

    output_root.mkdir(parents=True)

    torch.set_num_threads(2)

    official_runtime = output_root / "_official_runtime"
    official_runtime.mkdir()

    functions, official_info = official_modules(
        official_runtime,
        include_file_api=False,
    )

    if not official_info.get("source_unmodified"):
        raise RuntimeError("Official MVTec evaluator source is modified")

    if official_info["official_archive_sha256"] != ARCHIVE_SHA256:
        raise RuntimeError("Official evaluator archive hash mismatch")

    write_json(
        output_root / "official_source_receipt.json",
        official_info,
    )

    print("OFFICIAL ARCHIVE:", ARCHIVE_SHA256)
    print("SOURCE CASES:", len(case_plan))
    print("IMAGE AUROC SOURCE:", args.image_auroc_source)

    if args.image_auroc_source == "official_mapmax":
        print(
            "WARNING: CIR and UMR will have identical image AUROC "
            "because their pixel maps are identical."
        )

    all_rows = []
    all_audit = []
    case_receipts = []

    for index, (category, shot) in enumerate(case_plan, 1):
        print(
            f"\n[{index}/{len(case_plan)}] {category} K{shot}",
            flush=True,
        )

        rows, audit, receipt = evaluate_case(
            category,
            shot,
            source_root,
            dataset_root,
            output_root,
            functions,
            args.image_auroc_source,
        )

        all_rows.extend(rows)
        all_audit.extend(audit)
        case_receipts.append(receipt)

    if len(all_rows) != len(case_plan) * len(METHODS):
        raise RuntimeError("Unexpected final metric row count")

    if len(all_rows) != len({
        (r["category"], r["shot"], r["method"])
        for r in all_rows
    }):
        raise RuntimeError("Duplicate category/shot/method rows")

    main_fields = MAIN_FIELDS

    write_csv(
        output_root / "metrics_all.csv",
        all_rows,
        main_fields,
    )

    write_csv(
        output_root / "image_auroc_audit.csv",
        all_audit,
        AUDIT_FIELDS,
    )

    by_shot = summarize(
        all_rows,
        ["shot", "method"],
    )

    overall = summarize(
        all_rows,
        ["method"],
    )

    by_category = summarize(
        all_rows,
        ["category", "method"],
    )

    write_csv(
        output_root / "summary_by_shot.csv",
        by_shot,
        ["shot", "method", "n_categories", *METRICS],
    )

    write_csv(
        output_root / "summary_overall.csv",
        overall,
        ["method", "n_categories", *METRICS],
    )

    write_csv(
        output_root / "summary_by_category.csv",
        by_category,
        ["category", "method", "n_categories", *METRICS],
    )

    protocol = {
        "schema": PROTOCOL,
        "dataset": "mvtec3d",
        "resolution": [SIZE, SIZE],
        "seed": SEED,
        "shots": args.shots,
        "categories": categories,
        "prediction_resize": {
            "source_shape": [32, 32],
            "target_shape": [SIZE, SIZE],
            "mode": "bilinear",
            "align_corners": False,
        },
        "ground_truth": {
            "source": "original MVTec 3D-AD PNG",
            "foreground_rule": "raw_gt > 0",
            "resize": "nearest",
            "target_shape": [SIZE, SIZE],
        },
        "image_auroc": {
            "primary_source": args.image_auroc_source,
            "diagnostic_source": "official_mapmax",
            "diagnostic_only": True,
        },
        "pixel_auroc": {
            "aggregation": "global_all_pixels_per_category",
            "implementation": "exact_rank_auc_half_credit_for_ties",
        },
        "aupro": {
            "implementation": "CFM_sampled_PRO",
            "reference_url": CFM99_SOURCE_URL,
            "reference_blob_sha": CFM99_REFERENCE_BLOB_SHA,
            "num_thresholds": CFM99_NUM_THRESHOLDS,
            "curve_points_including_endpoint": CFM99_NUM_THRESHOLDS + 1,
            "threshold_positions": "np.linspace(0, n_normal_pixels - 1, num=99, dtype=int)",
            "connected_components": "8-connected_3x3",
            "region_aggregation": "equal_weight_over_all_test_set_components",
            "normal_pixel_pool": "all_normal_pixels_across_test_images",
            "fpr_limits": list(CFM99_FPR_LIMITS),
            "integration": "CFM_trapezoid_with_linear_boundary_interpolation",
            "normalization": "area_divided_by_fpr_limit_times_100",
            "implementation_sha256": sha_file(CFM99_SOURCE_PATH),
            "upstream_source_sha256": sha_file(CFM99_UPSTREAM_PATH),
        },
        "cir_pixel_map": "inherits_UMR",
        "source_experiment": str(source_root),
        "original_predictions_modified": False,
        "original_native_metrics_modified": False,
    }

    write_json(
        output_root / "protocol.json",
        protocol,
    )

    shutil.copy2(
        CFM99_SOURCE_PATH,
        output_root / "cfm99_implementation.py",
    )

    shutil.copy2(CFM99_UPSTREAM_PATH, output_root / "_ads_au_pro.py")
    shutil.copy2(ROOT / "LICENSES/3D-ADS-MIT.txt", output_root / "3D-ADS-MIT.txt")
    shutil.copy2(ROOT / "LICENSES/MVTec-EVALUATION-BSD-3-CLAUSE.txt", output_root / "MVTec-EVALUATION-BSD-3-CLAUSE.txt")
    output_names = [
        "cfm99_implementation.py",
        "_ads_au_pro.py",
        "3D-ADS-MIT.txt",
        "MVTec-EVALUATION-BSD-3-CLAUSE.txt",
        "metrics_all.csv",
        "image_auroc_audit.csv",
        "summary_by_shot.csv",
        "summary_overall.csv",
        "summary_by_category.csv",
        "protocol.json",
        "official_source_receipt.json",
    ]

    receipt = {
        "schema": "SCMR_MVTEC3D_224_CFM99_EVALUATION_RECEIPT_V1",
        "status": "PASS",
        "protocol": PROTOCOL,
        "case_count": len(case_plan),
        "metric_rows": len(all_rows),
        "official_archive_sha256": ARCHIVE_SHA256,
"aupro_implementation_sha256": sha_file(CFM99_SOURCE_PATH),
        "aupro_upstream_sha256": sha_file(CFM99_UPSTREAM_PATH),
        "evaluation_script_sha256": sha_file(__file__),
        "case_receipts_sha256": object_sha(case_receipts),
        "outputs": {
            name: sha_file(output_root / name)
            for name in output_names
        },
        "original_predictions_modified": False,
        "original_native_metrics_modified": False,
        "gpu_used": False,
    }

    write_json(
        output_root / "evaluation_receipt.json",
        receipt,
    )

    print("\\nPASS_MVTEC3D_224_CFM99_EVALUATION")
    print("CASES:", len(case_plan))
    print("METRIC ROWS:", len(all_rows))
    print("OUTPUT:", output_root)
    print("METRICS:", output_root / "metrics_all.csv")
    print("AUDIT:", output_root / "image_auroc_audit.csv")
    print("RECEIPT:", output_root / "evaluation_receipt.json")


if __name__ == "__main__":
    main()
