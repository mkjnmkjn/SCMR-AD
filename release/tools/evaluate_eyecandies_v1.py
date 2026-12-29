#!/usr/bin/env python3
"""Evaluate a frozen Eyecandies scoring directory with the accepted CFM99 protocol.

Reads existing predictions and native GT. Calls the installed, hash-locked
resize_prediction_maps and evaluate_category functions without modifying them.
Creates a fresh evaluation_v1_<run_id> directory inside the scoring directory.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import inspect
import json
import logging
from pathlib import Path
import re
import sys
import time
import traceback
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger(__name__)
FROZEN_FILES = {
    "src/scmr_ad/evaluation/cfm99.py": "e98ce7ef5988479d08c6c700a88844996982ed54e2d3425e20cac29cbfd38626",
    "src/scmr_ad/evaluation/_ads_au_pro.py": "dbf1a0978a9137a5e328d274478cafd48f7ed04fa1a19599b3db67f04e873365",
    "LICENSES/3D-ADS-MIT.txt": "57636147a964aa1c2e8dcf53fbdabfb4c4419f3291df84e830ca88f0becc001d",
    "LICENSES/MVTec-EVALUATION-BSD-3-CLAUSE.txt": "becae8d54be4c7bdc0bbf7417c3d23dc0adf17be52ba9e479f6a4eb18b45f738",
    "src/scmr_ad/evaluation/eyecandies_metrics.py": "383a660707cd0e062945f3850f98007083f2284b7f009f551c644e75e55fd1f6",
    "configs/eyecandies/evaluation_protocol.json": "5cd5c2003b765fadd7284bf531f7888aa34d4a427849e1caeb4dced6e34f5938",
}
STAGES = ("IDR", "BBMA", "UMR", "CIR")
METHODS = (
    "E0_common_independent", "M2_F20_budgetmatch_20pct_boundary",
    "M2_G20_unified_single_bank", "M2_J_G20_core_only_image",
)
MAP_KEYS = ("e0_pixel_maps", "m2f20_pixel_maps", "g20_pixel_maps", "m2j_pixel_maps")
METRICS = ("I_AUROC_pct", "P_AUROC_pct", "AUPRO_30_pct", "AUPRO_10_pct", "AUPRO_05_pct", "AUPRO_01_pct")
REFERENCE_INPUTS = {
    "predictions.npz": "50c36a25f4a61256f114d1b79252c1666308de58047bd214ad006a48b1523eee",
    "image_scores.csv": "57af1dc065698db6fc41100a75aa2ec8e1396fd3c258bb19771459b399737152",
    "evaluation_inputs.npz": "bfc6f4f8bf74748a4ae1e6ccf77856417d8247c32a82148fca7f0bbe529b44c0",
}
# Independent re-evaluation of the user's uploaded frozen K1 outputs, not targets
# for fitting. These numbers are compared only when all three input hashes match.
REFERENCE_METRICS = {
    "IDR": [66.56, 98.48126989089921, 92.14507482698487, 84.08511864388898, 75.99133094463821, 37.35061517483016],
    "BBMA": [67.2, 98.77906925009694, 92.94237002510664, 84.56570311150554, 76.43367822534682, 37.5861837228807],
    "UMR": [66.88000000000001, 98.73040607584258, 92.6221834167799, 84.1664621079818, 76.10398846926532, 37.83294716030356],
    "CIR": [67.2, 98.73040607584258, 92.6221834167799, 84.1664621079818, 76.10398846926532, 37.83294716030356],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def write_json(path, payload):
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(text)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows):
    require(bool(rows), "Cannot write an empty table")
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_records(records):
    for row in records:
        path = Path(row["path"])
        require(path.is_file() and sha(path) == row["sha256"], "Changed input/source: " + str(path))


def pairwise_image_auc(labels, scores):
    positive, negative = scores[labels == 1], scores[labels == 0]
    wins = int((positive[:, None] > negative[None, :]).sum())
    ties = int((positive[:, None] == negative[None, :]).sum())
    pairs = int(len(positive) * len(negative))
    require(pairs > 0, "Both image labels are required")
    return {"positive_negative_pairs": pairs, "wins": wins, "ties": ties,
            "losses": pairs - wins - ties, "I_AUROC_pairwise_pct": (wins + 0.5 * ties) / pairs * 100.0}


def preflight(release_root, scoring_dir, gt_dir=None, expected_predictions_sha256=None):
    from PIL import Image
    import yaml

    root, scoring = Path(release_root).resolve(strict=True), Path(scoring_dir).resolve(strict=True)
    require(scoring.is_dir(), "Missing frozen scoring directory")
    source_records = []
    for relative, expected in FROZEN_FILES.items():
        path = root / relative
        require(path.is_file() and sha(path) == expected, "Frozen evaluator/protocol changed: " + str(path))
        source_records.append(record(path))
    sys.path.insert(0, str(root / "src"))
    from scmr_ad.prediction import load_predictions
    from scmr_ad.evaluation.eyecandies_metrics import resize_prediction_maps, evaluate_category
    module_path = root / "src/scmr_ad/evaluation/eyecandies_metrics.py"
    require(Path(inspect.getsourcefile(evaluate_category)).resolve() == module_path
            and Path(inspect.getsourcefile(resize_prediction_maps)).resolve() == module_path,
            "Evaluator import did not resolve to the selected release")
    source_records.extend([record(root / "src/scmr_ad/prediction.py"), record(Path(__file__))])
    protocol = read_json(root / "configs/eyecandies/evaluation_protocol.json")
    prediction_path, gt_receipt_path = scoring / "prediction_receipt.json", scoring / "evaluation_input_receipt.json"
    prediction, gt_receipt = read_json(prediction_path), read_json(gt_receipt_path)
    require(prediction.get("schema") == "SCMR_EYECANDIES_PREDICTION_V1"
            and prediction.get("status") == "PREDICTION_FROZEN", "Predictions have not been frozen")
    identity = prediction["identity"]
    category, shot = identity["category"], identity["shot"]
    require(identity.get("dataset") == "eyecandies" and category in protocol["categories"]
            and type(shot) is int and shot in (1, 2, 4) and identity.get("seed") == 42
            and identity.get("rgb_view") == 4, "Unexpected dataset/category/shot/image_4 identity")
    require(identity.get("support_files") == [f"{i:03d}.png" for i in range(shot)], "Support is not First-K")
    require(prediction.get("test_labels_used_in_scoring") is False
            and prediction.get("test_gt_used_in_scoring") is False, "Missing scoring provenance")
    require(prediction.get("method_stages") == dict(zip(METHODS, STAGES))
            and prediction.get("map_keys") == dict(zip(METHODS, MAP_KEYS)), "Frozen stage/method mapping mismatch")
    outputs = prediction["outputs"]
    require(len(outputs) == 3 and {Path(row["path"]).name for row in outputs}
            == {"predictions.npz", "image_scores.csv", "scoring_details.json"}, "Unexpected scoring output inventory")
    inputs = [record(prediction_path), record(gt_receipt_path)]
    for row in outputs:
        path = scoring / Path(row["path"]).name
        require(path.stat().st_size == row["bytes"] and sha(path) == row["sha256"], "Frozen scoring output changed: " + str(path))
        inputs.append(record(path))
    if expected_predictions_sha256 is not None:
        require(sha(scoring / "predictions.npz") == expected_predictions_sha256.lower(), "Unexpected prediction archive")
    require(gt_receipt.get("schema") == "SCMR_EYECANDIES_EVALUATION_INPUTS_V1"
            and gt_receipt.get("status") == "EVALUATION_INPUTS_READY"
            and gt_receipt.get("dataset") == "eyecandies" and gt_receipt.get("category") == category
            and gt_receipt.get("shot") == shot and gt_receipt.get("query_count") == 50,
            "Evaluation input receipt identity mismatch")
    require(gt_receipt.get("partial_mask_union_used") is False
            and gt_receipt.get("ground_truth_read_after_prediction_freeze") is True,
            "Unexpected ground-truth provenance")
    gt_npz = scoring / "evaluation_inputs.npz"
    require(sha(gt_npz) == gt_receipt["output"]["sha256"], "Exported GT archive changed")
    inputs.append(record(gt_npz))
    maps, ids, scores = load_predictions(scoring, category, shot, 42)
    require(len(ids) == 50 and ids == prediction.get("query_ids"), "Prediction image order/count mismatch")
    require(sorted(Path(uid).name for uid in ids) == [f"{i:02d}.png" for i in range(50)], "Query IDs must be exactly 00..49")
    require(maps[MAP_KEYS[0]].dtype == maps[MAP_KEYS[1]].dtype == np.float32
            and maps[MAP_KEYS[2]].dtype == maps[MAP_KEYS[3]].dtype == np.float16, "Frozen prediction dtypes changed")
    with np.load(gt_npz, allow_pickle=False) as archive:
        require(set(archive.files) == {"image_ids", "image_labels", "ground_truth_maps"}, "Unexpected GT archive inventory")
        require(archive["image_ids"].astype(str).tolist() == ids, "Prediction and GT image order differ")
        gt, labels = archive["ground_truth_maps"], archive["image_labels"]
    require(gt.shape == (50, 512, 512) and gt.dtype == np.uint8 and np.isin(gt, [0, 1]).all(), "GT is not native binary 512x512")
    require(labels.shape == (50,) and np.isin(labels, [0, 1]).all() and set(labels.tolist()) == {0, 1}, "Invalid image labels")
    require(np.array_equal(gt.reshape(50, -1).any(axis=1).astype(np.uint8), labels), "Exported labels disagree with GT")
    gt_rows = gt_receipt["records"]
    require(len(gt_rows) == 50 and [row["image_id"] for row in gt_rows] == ids, "GT receipt order differs")
    portable_gt = Path(gt_dir).resolve(strict=True) if gt_dir is not None else None
    inventory = []
    for index, (uid, row) in enumerate(zip(ids, gt_rows)):
        sid = Path(uid).stem
        originals = []
        for key, name in (("mask", f"{sid}_mask.png"), ("metadata", f"{sid}_metadata.yaml")):
            require(Path(row[key]["path"]).name == name, "GT source name mismatch")
            path = portable_gt / name if portable_gt is not None else Path(row[key]["path"])
            require(path.is_file() and sha(path) == row[key]["sha256"], "Original GT/metadata changed or unavailable: " + str(path))
            originals.append(path)
            inputs.append(record(path))
        with Image.open(originals[0]) as image:
            raw = np.asarray(image)
        metadata = yaml.safe_load(originals[1].read_text(encoding="utf-8"))
        require(raw.shape == (512, 512) and np.array_equal(raw > 0, gt[index]), "Original mask differs from exported GT: " + uid)
        require(type(metadata["anomalous"]) is int and metadata["anomalous"] == int(labels[index])
                and row["label"] == int(labels[index]), "Original metadata label differs: " + uid)
        positive = int(gt[index].sum())
        require(row["positive_pixels"] == positive, "GT receipt pixel count mismatch")
        inventory.append({"image_id": uid, "label": int(labels[index]), "height": 512, "width": 512,
                          "positive_pixels": positive, "mask_sha256": row["mask"]["sha256"],
                          "metadata_sha256": row["metadata"]["sha256"]})
    return {"identity": identity, "maps": maps, "ids": ids, "scores": scores, "labels": labels, "gt": gt,
            "scoring_dir": scoring, "release_root": root, "protocol": protocol, "inputs": inputs,
            "source_records": source_records, "gt_inventory": inventory,
            "resize": resize_prediction_maps, "evaluate": evaluate_category}


def evaluate(prepared, run_id, torch_threads=2):
    import torch

    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", run_id) is not None, "Invalid evaluation run ID")
    output = prepared["scoring_dir"] / ("evaluation_v1_" + run_id)
    output.mkdir(exist_ok=False)
    log = logging.FileHandler(output / "evaluation.log", encoding="utf-8")
    log.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(log)
    started = time.perf_counter()
    try:
        torch.set_num_threads(torch_threads)
        identity = prepared["identity"]
        LOG.info("EVALUATION_OUTPUT: %s", output)
        write_json(output / "input_audit.json", {"identity": identity, "query_ids": prepared["ids"],
                   "inputs": prepared["inputs"], "source_records": prepared["source_records"],
                   "gt_inventory": prepared["gt_inventory"], "scoring_roi_used_to_filter_evaluation": False})
        write_json(output / "protocol_snapshot.json", prepared["protocol"])
        rows, pair_audits, resize_audits = [], [], []
        for index, (method, stage, map_key) in enumerate(zip(METHODS, STAGES, MAP_KEYS)):
            LOG.info("[%d/4] %s: resize predictions 32->512, exact AUROC, CFM99 AUPRO", index + 1, stage)
            native = prepared["resize"](prepared["maps"][map_key], target_shape=(512, 512))
            require(len(native) == 50 and all(a.shape == (512, 512) and a.dtype == np.float32 for a in native),
                    "Prediction resizing contract mismatch")
            digest = hashlib.sha256()
            for array in native:
                digest.update(np.ascontiguousarray(array).tobytes())
            resize_audits.append({"stage": stage, "method": method, "count": 50, "shape": [512, 512],
                                  "dtype": "float32", "sha256_c_order_float32_maps": digest.hexdigest()})
            metrics = prepared["evaluate"](prepared["labels"], prepared["scores"][method], native, prepared["gt"])
            require(set(metrics) == set(METRICS), "Metric key inventory changed")
            pair = pairwise_image_auc(prepared["labels"], prepared["scores"][method])
            require(abs(pair["I_AUROC_pairwise_pct"] - metrics["I_AUROC_pct"]) <= 1e-10, "Image AUROC pairwise cross-check failed")
            pair_audits.append({"stage": stage, "method": method, **pair})
            row = {key: identity[key] for key in ("dataset", "category", "shot", "seed", "rgb_view")}
            row.update({"stage": stage, "method": method, **{key: metrics[key] for key in METRICS}})
            rows.append(row)
            LOG.info("METRICS %s", json.dumps(row, sort_keys=True))
            del native
            gc.collect()
        require(resize_audits[2]["sha256_c_order_float32_maps"] == resize_audits[3]["sha256_c_order_float32_maps"],
                "UMR/CIR resized maps differ")
        require(all(rows[2][key] == rows[3][key] for key in METRICS[1:]), "UMR/CIR pixel metrics differ")
        matches_reference = all(sha(prepared["scoring_dir"] / name) == digest for name, digest in REFERENCE_INPUTS.items())
        reference = {"applicable": matches_reference, "reference_scope": "uploaded ChocolateCookie K1 frozen predictions", "tolerance_percentage_points": 1e-6}
        if matches_reference:
            delta = max(abs(row[key] - REFERENCE_METRICS[row["stage"]][index]) for row in rows for index, key in enumerate(METRICS))
            reference.update({"maximum_absolute_delta_percentage_points": delta, "passed": delta <= 1e-6})
            require(reference["passed"], "Uploaded-K1 reference metrics differ; preserve this directory for review")
            LOG.info("PASS_EYECANDIES_K1_REFERENCE max_abs_delta_pp=%.12g", delta)
        verify_records(prepared["inputs"] + prepared["source_records"])
        metric_payload = {"schema": "SCMR_EYECANDIES_CATEGORY_METRICS_V1", "identity": identity,
                          "query_count": 50, "category_count": 1, "category_macro_computed": False,
                          "metric_units": "percentage", "protocol_schema": prepared["protocol"]["schema"],
                          "rows": rows}
        write_json(output / "metrics.json", metric_payload)
        write_csv(output / "metrics.csv", rows)
        write_json(output / "metric_checks.json", {"image_auroc_pairwise": pair_audits, "resized_predictions": resize_audits,
                   "umr_cir_pixel_metrics_identical": True, "uploaded_k1_reference": reference})
        versions = {"python": sys.version}
        for name in ("numpy", "torch", "scipy", "scikit-learn", "Pillow", "PyYAML"):
            versions[name] = importlib.metadata.version(name)
        receipt = {"schema": "SCMR_EYECANDIES_EVALUATION_V1", "status": "PASS_EYECANDIES_EVALUATION",
                   "identity": identity, "query_count": 50, "evaluation_performed": True,
                   "label_counts": {"normal": int((prepared["labels"] == 0).sum()), "anomalous": int((prepared["labels"] == 1).sum())},
                   "gt_positive_pixels": int(prepared["gt"].sum()), "gt_total_pixels": int(prepared["gt"].size),
                   "frozen_files": FROZEN_FILES, "adapter_source": record(Path(__file__)),
                   "inputs": prepared["inputs"], "runtime": versions, "torch_threads": torch_threads,
                   "prediction_resize_backend": "torch.nn.functional.interpolate / CPU / bilinear / align_corners=False",
                   "all_native_pixels_included": True, "ground_truth_resized": False,
                   "image_auroc_pairwise_verified": True, "umr_cir_pixel_metrics_identical": True,
                   "uploaded_k1_reference": reference, "elapsed_seconds": time.perf_counter() - started,
                   "outputs": [record(output / name) for name in ("metrics.json", "metrics.csv", "metric_checks.json", "input_audit.json", "protocol_snapshot.json")]}
        write_json(output / "evaluation_receipt.json", receipt)
        archive = output / f"{identity['category']}_k{identity['shot']}_evaluation_review.zip"
        write_json(output / "status.json", {"status": receipt["status"], "review_archive": str(archive)})
        LOG.info("PASS_EYECANDIES_EVALUATION category=%s K=%d query=50 stages=4", identity["category"], identity["shot"])
        log.flush()
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zipper:
            for path in sorted(output.iterdir()):
                if path.is_file() and path != archive:
                    zipper.write(path, "evaluation/" + path.name)
            for relative in FROZEN_FILES:
                zipper.write(prepared["release_root"] / relative, "source/" + relative)
            zipper.write(Path(__file__), "source/tools/evaluate_eyecandies_v1.py")
        write_json(output / "review_archive_receipt.json", record(archive))
        LOG.info("EVALUATION_REVIEW_ARCHIVE: %s", archive)
        return output
    except BaseException as exc:
        write_json(output / "ERROR.json", {"error": str(exc), "traceback": traceback.format_exc()})
        LOG.exception("Evaluation stopped; diagnostic directory retained: %s", output)
        raise
    finally:
        logging.getLogger().removeHandler(log)
        log.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoring-dir", required=True, type=Path)
    parser.add_argument("--release-root", type=Path, default=ROOT)
    parser.add_argument("--gt-dir", type=Path, default=None, help="Optional relocated GT folder; original file hashes remain mandatory")
    parser.add_argument("--expected-predictions-sha256", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    prepared = preflight(args.release_root, args.scoring_dir, args.gt_dir, args.expected_predictions_sha256)
    LOG.info("PASS_EYECANDIES_EVALUATION_PREFLIGHT category=%s K=%d query=50 native_gt=512x512",
             prepared["identity"]["category"], prepared["identity"]["shot"])
    if args.preflight_only:
        return 0
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    evaluate(prepared, run_id, args.torch_threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
