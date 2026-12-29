"""Default paper evaluation; exact frozen 224 / CFM99 numerical helpers.
The independent native evaluator is retained for optional historical analysis.
"""
from __future__ import annotations
import gc
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from ..core import MAP_KEYS, METHODS
from ..prediction import METHOD_NAMES, identity, load_predictions, object_sha, validate_prediction
from ..util import check, sha, write_csv, write_json
from .official import ARCHIVE_SHA256, PRO_KEYS, official_modules
from .cfm99 import calculate_au_pro_pct as calculate_au_pro_cfm99
from .native import (auc_exact, gt_native, _validate_gt_inventory,
                     evaluation_code_signature, EVALUATION_OUTPUTS)
EVALUATION_SCHEMA = "SCMR_AD_PAPER_CFM99_EVALUATION_V1"
PROTOCOL = "SCMR_MVTEC3D_224_CFM99_V1"
SIZE = 224


def _check_method_result(result, image_count):
    required = {*PRO_KEYS, "P_AUROC_pct", "official_mapmax_I_AUROC_pct", "evaluated_pairs"}
    check(set(result) == required and result["evaluated_pairs"] == image_count,
          "Incomplete paper CFM99 metric result")
    check(all(np.isfinite(float(result[key])) and -1e-6 <= float(result[key]) <= 100.000001
              for key in required - {"evaluated_pairs"}), "Invalid metric value")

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


def validate_evaluation(case_dir: Path, dataset_root: Path, category: str,
                        shot: int, seed: int = 42) -> dict:
    """Check completed metrics, frozen predictions, and the current GT hashes."""
    case_dir = Path(case_dir).resolve()
    validate_prediction(case_dir, category, shot, seed)
    receipt = json.loads((case_dir / "evaluation_receipt.json").read_text(encoding="utf-8"))
    check(receipt.get("schema") == EVALUATION_SCHEMA
          and receipt.get("status") == "EVALUATION_COMPLETE", "Evaluation receipt is incomplete")
    check(receipt.get("identity") == identity(category, shot, seed), "Evaluation identity mismatch")
    check(receipt.get("code_signature") == evaluation_code_signature(),
          "Evaluation code or runtime changed; use a new output directory")
    check(receipt.get("inputs", {}).get("prediction_receipt_sha256") == sha(case_dir / "prediction_receipt.json"),
          "Frozen prediction binding changed since evaluation")
    outputs = receipt.get("outputs", {})
    check(set(outputs) == set(EVALUATION_OUTPUTS), "Evaluation output inventory mismatch")
    for name, expected in outputs.items():
        check((case_dir / name).is_file() and sha(case_dir / name) == expected,
              f"Evaluation output changed: {name}")
    with np.load(case_dir / "predictions.npz", allow_pickle=False) as z:
        ids = z["image_ids"].astype(str).tolist()
    records = json.loads((case_dir / "gt_native_inventory.json").read_text(encoding="utf-8"))
    check(object_sha(records) == receipt["inputs"]["gt_inventory_sha256"], "GT inventory binding changed")
    _validate_gt_inventory(dataset_root, category, records, ids)
    return receipt


def evaluate_and_save(case_dir: Path, dataset_root: Path, category: str,
                      shot: int, seed: int = 42) -> dict:
    """Evaluate four frozen readouts under the published 224 / CFM99 protocol."""
    case_dir, dataset = Path(case_dir).resolve(), Path(dataset_root).resolve()
    # This call must complete before even discovering the dataset GT inventory.
    validate_prediction(case_dir, category, shot, seed)
    if (case_dir / "evaluation_receipt.json").is_file():
        return validate_evaluation(case_dir, dataset, category, shot, seed)
    maps, ids, scores = load_predictions(case_dir, category, shot, seed)
    gt_paths, masks, metadata, labels = gt_native(dataset, category, ids)
    masks_224 = resize_masks_224(masks)
    code_signature = evaluation_code_signature()
    check(code_signature["official_archive_sha256"] == ARCHIVE_SHA256,
          "Official archive does not match this release")
    inputs = {"prediction_receipt_sha256": sha(case_dir / "prediction_receipt.json"),
              "gt_inventory_sha256": object_sha(metadata), "official_archive_sha256": ARCHIVE_SHA256}
    runtime = case_dir / "runtime"
    functions, source_info = official_modules(runtime, include_file_api=False)
    write_json(case_dir / "official_source_receipt.json", source_info)
    write_json(case_dir / "gt_native_inventory.json", metadata)
    write_csv(case_dir / "gt_native_inventory.csv", metadata)
    results = {}
    for method in METHODS[:3]:
        name = METHOD_NAMES[method]
        path = case_dir / "evaluation_methods" / (name + ".json")
        signature = {"inputs": inputs, "code_signature": code_signature, "method_id": method}
        previous = None
        if path.is_file():
            try:
                candidate = json.loads(path.read_text(encoding="utf-8"))
                if (candidate.get("signature") == signature
                        and candidate.get("result_sha256") == object_sha(candidate.get("result"))):
                    _check_method_result(candidate["result"], len(ids))
                    previous = candidate["result"]
            except (ValueError, KeyError, TypeError, RuntimeError):
                previous = None
        if previous is None:
            print(f"[PAPER CFM99 224] {category} K{shot} {name}", flush=True)
            resized = resize_predictions_224(maps[MAP_KEYS[method]])
            result = evaluate_map_224(resized, masks_224, labels, functions)
            result["evaluated_pairs"] = len(ids)
            del resized
            _check_method_result(result, len(ids))
            write_json(path, {"signature": signature, "result": result,
                              "result_sha256": object_sha(result)})
        else:
            print(f"[OFFICIAL REUSE] {category} K{shot} {name}", flush=True)
            result = previous
        results[method] = result
        gc.collect()
    results[METHODS[3]] = results[METHODS[2]]
    rows = [{"category": category, "shot": shot, "seed": seed,
             "method": METHOD_NAMES[method], "method_id": method,
             "protocol": PROTOCOL, "n_images": len(ids),
             "I_AUROC_pct": float(roc_auc_score(labels, scores[method]) * 100.0),
             **results[method]} for method in METHODS]
    # Prediction maps remain frozen; scoring uses method-specific image scores.
    # CIR reuses UMR's pixel result but retains its own image-level readout.
    _validate_gt_inventory(dataset, category, metadata, ids)
    check(inputs["prediction_receipt_sha256"] == sha(case_dir / "prediction_receipt.json"),
          "Frozen prediction receipt changed during evaluation")
    write_csv(case_dir / "metrics.csv", rows)
    write_json(case_dir / "metrics.json", {
        "identity": identity(category, shot, seed), "protocol": PROTOCOL,
        "metrics": rows, "gt_foreground_rule": ">0",
        "prediction_resize": "torch bilinear; align_corners=False; 224x224",
        "gt_resize": "binary raw GT >0 then nearest to 224x224",
        "image_auroc_source": "per-method image_scores.csv",
        "pixel_auroc_source": "all 224x224 pixels; GT >0 then nearest",
        "aupro": "CFM99 sampled PRO; FPR integration limits 0.30/0.10/0.05/0.01",
        "cir_pixel_maps_inherited_from": "UMR",
    })
    receipt = {
        "schema": EVALUATION_SCHEMA, "status": "EVALUATION_COMPLETE",
        "identity": identity(category, shot, seed), "inputs": inputs,
        "code_signature": code_signature,
        "outputs": {name: sha(case_dir / name) for name in EVALUATION_OUTPUTS},
        "metric_rows": len(rows), "gt_read_after_prediction_frozen": True,
        "official_source_unmodified": True,
    }
    write_json(case_dir / "evaluation_receipt.json", receipt)
    return validate_evaluation(case_dir, dataset, category, shot, seed)
