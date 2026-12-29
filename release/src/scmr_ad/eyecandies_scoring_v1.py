"""Freeze Eyecandies scores from a completed capture, then prepare evaluation.

This runner never calls the frontend or a backbone. It reads ground truth only
after the four prediction outputs have been saved, checked and hash-bound.
Existing native evaluation is not invoked: that entry is MVTec-specific.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import re
import sys
import time
import traceback
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger(__name__)
STAGES = ("IDR", "BBMA", "UMR", "CIR")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonable(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, payload):
    text = json.dumps(jsonable(payload), ensure_ascii=False, indent=2, sort_keys=True,
                      allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(text)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def record(path, **extra):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path), **extra}


def verify_records(records):
    for row in records:
        path = Path(row["path"])
        require(path.is_file() and sha(path) == row["sha256"], "Input/source changed: " + str(path))


def source_records(root):
    paths = set((root / "src/mmvad").rglob("*.py"))
    paths.update((root / "src/scmr_ad").rglob("*.py"))
    paths.add(root / "tools/score_eyecandies_v1.py")
    require(paths and (root / "src/mmvad/contracts/case.py").is_file(), "Missing packaged scoring source")
    return [record(path, relative_path=path.relative_to(root).as_posix()) for path in sorted(paths)]


def verify_rgb_shards(b, ids, support, query, category):
    """Bind common RGB rows to the authenticated bundle; hash full RGB shards."""
    sg = np.asarray(b["support_group_id"]).astype(str)
    sa = np.asarray(b["support_angle"])
    qi = np.asarray(b["query_image_id"]).astype(str)
    index_of = {uid: index for index, uid in enumerate(ids)}
    records = []
    jobs = [("support", uid, angle, path) for (uid, angle), path in sorted(support.items())]
    jobs += [("query", uid, 0, query[uid]) for uid in ids]
    for split, uid, angle, path in jobs:
        before = record(path, split=split, image_id=uid, angle=angle)
        with np.load(path, allow_pickle=False) as archive:
            require({"features", "mask", "metadata_json"} <= set(archive.files), "Incomplete RGB shard")
            features = archive["features"]
            raw_mask = archive["mask"]
            meta = json.loads(str(archive["metadata_json"].item()))
        require(features.shape == (32, 32, 768) and features.dtype == np.float16
                and np.isfinite(features).all(), "Invalid frozen RGB shard: " + str(path))
        require(raw_mask.shape == (32, 32) and np.isin(raw_mask, [0, 1]).all(), "Invalid RGB ROI mask")
        require(meta.get("category") == category and meta.get("branch") == "rgb", "RGB shard identity mismatch")
        if split == "support":
            require(meta.get("split") == "train" and meta.get("source_id") == uid
                    and meta.get("angle") == angle, "Support RGB source/rotation mismatch")
            selected = np.flatnonzero((sg == uid) & (sa == angle))
        else:
            require(meta.get("split") == "test" and meta.get("image_id") == uid, "Query RGB identity mismatch")
            selected = np.flatnonzero(qi == uid)
        patch_ids = np.asarray(b[split + "_patch_id"][selected], dtype=np.int64)
        require(len(patch_ids) > 0 and len(set(patch_ids.tolist())) == len(patch_ids)
                and np.all((patch_ids >= 0) & (patch_ids < 1024)), "Invalid/duplicate common patch IDs")
        require(raw_mask.reshape(-1)[patch_ids].all(), "Common patches fall outside RGB ROI")
        require(np.array_equal(features.reshape(-1, 768)[patch_ids], b[split + "_rgb"][selected]),
                "RGB common features do not match the authenticated paired bundle: " + uid)
        if split == "query":
            common_ids = np.flatnonzero(b["query_masks"][index_of[uid]].reshape(-1))
            require(np.array_equal(patch_ids, common_ids), "Query patch IDs/mask order mismatch")
        require(sha(path) == before["sha256"], "RGB shard changed during preflight")
        records.append(before)
    return records


def preflight(root, case, expected_sha=None):
    from .core import CaseIdentity, PROTOCOL, load_bundle, load_capture_paths
    from .eyecandies_score_core_v1 import verify_frozen_math

    root, case = Path(root).resolve(), Path(case).resolve(strict=True)
    require(case.parent == root / "experiments/eyecandies_main/cases", "Use a capture case under this release's Eyecandies cases")
    status_path = case / "reports/status.json"
    receipt_path = case / "reports/runtime_receipt.json"
    input_path = case / "reports/input_receipt.json"
    status, receipt, capture_input = (read_json(path) for path in (status_path, receipt_path, input_path))
    require(status.get("status") == receipt.get("status") == "PASS_EYECANDIES_FEATURE_CAPTURE",
            "Capture is not complete")
    category, shot = receipt.get("category"), receipt.get("shot")
    require(isinstance(category, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,79}", category), "Invalid category")
    require(type(shot) is int and shot in (1, 2, 4) and receipt.get("seed") == 42, "Invalid First-K identity")
    require(receipt.get("rgb_view") == 4 and receipt.get("query_count") == 50
            and receipt.get("physical_train_inventory") == 4, "Capture input protocol mismatch")
    names = [f"{index:03d}.png" for index in range(shot)]
    require(receipt.get("support_files") == names and receipt.get("sam_enabled") is False,
            "Capture support/NoSAM contract mismatch")
    require(receipt.get("test_gt_used_for_fit") is False and receipt.get("test_labels_used_for_fit") is False,
            "Missing capture fit provenance")
    bundle = case / "bundles/paired_features.npz"
    capture = case / "raw/capture_manifest.json"
    expected = receipt.get("bundle_sha256")
    require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected), "Missing bundle digest")
    require(status.get("bundle_sha256") == expected and sha(bundle) == expected, "Bundle digest mismatch")
    if expected_sha is not None:
        require(expected_sha.lower() == expected, "This is not the requested captured bundle")
    require(sha(capture) == receipt.get("capture_manifest_sha256"), "Capture manifest digest mismatch")
    with np.load(bundle, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata_json"].item()))
    require(meta.get("dataset") == "eyecandies" and meta.get("rgb_view") == 4
            and meta.get("support_policy") == "first_k", "Bundle is not Eyecandies image_4 First-K")
    require(capture_input.get("category") == category and capture_input.get("shot") == shot
            and capture_input.get("support_files") == names, "Capture input receipt identity mismatch")
    proof = verify_frozen_math()
    identity = CaseIdentity("eyecandies", category, 42, shot, PROTOCOL)
    require(identity.dataset == "eyecandies", "CaseIdentity does not preserve the dataset")
    b, ids, selected = load_bundle(bundle, category, shot)
    require(selected == names and len(ids) == 50, "Incomplete query/support inventory")
    parts = [uid.split("/") for uid in ids]
    require(all(len(p) == 4 and p[:2] == [category, "test"] and p[2] in ("good", "anomaly") for p in parts),
            "Unexpected query identity")
    require(sorted(p[3] for p in parts) == [f"{index:02d}.png" for index in range(50)], "Query IDs must be exactly 00..49")
    expected_ids = {f"{category}/test/{row['defect_type']}/{row['file_name']}" for row in capture_input["query_records"]}
    require(len(expected_ids) == 50 and set(ids) == expected_ids, "Capture/bundle query set mismatch")
    support, query = load_capture_paths(capture, category, ids, selected)
    rgb_records = verify_rgb_shards(b, ids, support, query, category)
    source = source_records(root)
    required = [bundle, capture, status_path, receipt_path, input_path,
                case / "bundles/paired_features.alignment_audit.json"]
    return {"category": category, "shot": shot, "seed": 42, "dataset": "eyecandies", "rgb_view": 4,
            "support_files": names, "query_ids": ids, "bundle": str(bundle), "capture_manifest": str(capture),
            "capture_case": str(case), "capture_input": capture_input,
            "inputs": [record(path) for path in required] + rgb_records,
            "source": source, "frozen_math": proof}


def export_evaluation_inputs(output, prepared):
    """Called only after prediction_receipt.json has frozen scores and maps."""
    from PIL import Image
    import yaml

    frozen = read_json(output / "prediction_receipt.json")
    require(frozen.get("status") == "PREDICTION_FROZEN", "GT cannot be opened before predictions are frozen")
    verify_records(frozen["outputs"])
    ids, category = prepared["query_ids"], prepared["category"]
    data_root = Path(prepared["capture_input"]["raw_root"]).resolve(strict=True)
    folder = data_root / category / "test_public/data"
    masks, labels, records = [], [], []
    for uid in ids:
        sid = Path(uid).stem
        mask_path, metadata_path = folder / f"{sid}_mask.png", folder / f"{sid}_metadata.yaml"
        row = {"image_id": uid, "mask": record(mask_path), "metadata": record(metadata_path)}
        with Image.open(mask_path) as image:
            raw = np.asarray(image)
        require(raw.shape == (512, 512) and np.issubdtype(raw.dtype, np.integer), "Expected native single-channel 512x512 GT")
        mask = raw > 0
        metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
        label = metadata["anomalous"]
        require(type(label) is int and label in (0, 1) and label == int(mask.any()), "GT/metadata label mismatch: " + uid)
        require(uid.split("/")[2] == ("good" if label == 0 else "anomaly"), "Prediction identity/GT metadata mismatch: " + uid)
        row.update({"label": label, "positive_pixels": int(mask.sum()), "raw_unique_values": np.unique(raw).tolist()})
        records.append(row)
        masks.append(mask.astype(np.uint8))
        labels.append(label)
    with (output / "evaluation_inputs.npz").open("xb") as stream:
        np.savez_compressed(stream, image_ids=np.asarray(ids, dtype="U"),
                            image_labels=np.asarray(labels, dtype=np.uint8), ground_truth_maps=np.stack(masks))
    verify_records([item for row in records for item in (row["mask"], row["metadata"])])
    receipt = {"schema": "SCMR_EYECANDIES_EVALUATION_INPUTS_V1", "status": "EVALUATION_INPUTS_READY",
               "dataset": "eyecandies", "category": category, "shot": prepared["shot"],
               "ground_truth": "official per-sample *_mask.png, threshold > 0, native 512x512",
               "partial_mask_union_used": False, "ground_truth_read_after_prediction_freeze": True,
               "query_order": "exact predictions.npz image_ids order", "query_count": 50,
               "label_counts": {"normal": labels.count(0), "anomalous": labels.count(1)},
               "evaluation_performed": False, "records": records,
               "output": record(output / "evaluation_inputs.npz")}
    write_json(output / "evaluation_input_receipt.json", receipt)
    return receipt


def make_review_archive(root, case, output, prepared, evaluation):
    """Small review package; no full feature bundle, RGB shards, XYZ or weights."""
    items = []
    for path in sorted(output.iterdir()):
        if path.is_file() and path.suffix in (".json", ".csv", ".npz", ".log"):
            items.append((path, "scoring/" + path.name))
    for relative in ("reports/status.json", "reports/runtime_receipt.json", "reports/input_receipt.json",
                     "reports/source_hashes.json", "bundles/paired_features.alignment_audit.json"):
        path = case / relative
        if path.is_file():
            items.append((path, "capture/" + relative))
    for row in prepared["source"]:
        items.append((Path(row["path"]), "source/" + row["relative_path"]))
    extra = [root / "tools/test_eyecandies_metrics.py", root / "tools/audit_eyecandies_metrics.py"]
    extra += list((root / "configs/eyecandies").glob("*.json"))
    for path in sorted(set(extra)):
        if path.is_file():
            items.append((path, "source/" + path.relative_to(root).as_posix()))
    if evaluation is not None:
        for row in evaluation["records"]:
            for key in ("mask", "metadata"):
                path = Path(row[key]["path"])
                items.append((path, "ground_truth/" + path.name))
    require(len({name for _, name in items}) == len(items), "Duplicate review archive entry")
    inventory = []
    archive = output / f"{prepared['category']}_k{prepared['shot']}_scoring_review.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zipper:
        for path, name in items:
            require(path.stat().st_size <= 16 * 1024 * 1024, "Unexpectedly large review file: " + str(path))
            data = path.read_bytes()
            zipper.writestr(name, data)
            inventory.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        zipper.writestr("archive_manifest.json", json.dumps({"schema": "SCMR_EYECANDIES_SCORING_REVIEW_V1",
                         "dataset": "eyecandies", "category": prepared["category"], "shot": prepared["shot"],
                         "evaluation_performed": False, "evaluation_inputs_ready": evaluation is not None,
                         "files": inventory}, indent=2) + "\n")
    return archive


def run_scoring(root, prepared, run_id, torch_threads):
    import torch
    from .core import METHODS, MAP_KEYS
    from .eyecandies_score_core_v1 import predict_case, verify_frozen_math
    from .prediction import load_predictions

    root, case = Path(root).resolve(), Path(prepared["capture_case"])
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", run_id) is not None, "Invalid output run ID")
    output = case / ("scoring_v1_" + run_id)
    output.mkdir(exist_ok=False)
    logfile = logging.FileHandler(output / "scoring.log", encoding="utf-8")
    logfile.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(logfile)
    started, evaluation = time.perf_counter(), None
    try:
        write_json(output / "input_receipt.json", {k: v for k, v in prepared.items() if k != "capture_input"})
        torch.set_num_threads(torch_threads)
        # E0 chooses its own frozen numerical backend; no backbone is constructed.
        torch.set_float32_matmul_precision("highest")
        category, shot = prepared["category"], prepared["shot"]
        LOG.info("OUTPUT: %s", output)
        LOG.info("[1/3] Frozen IDR/BBMA/UMR/CIR scoring; K=%d, queries=50; calibration from support only", shot)
        maps, rows, info = predict_case(Path(prepared["bundle"]), Path(prepared["capture_manifest"]), category, shot, 42)
        require(maps["image_ids"].astype(str).tolist() == prepared["query_ids"], "Scorer changed query ordering")
        require(len(rows) == 4 * 50, "Expected 200 image score rows")
        require(maps[MAP_KEYS[METHODS[0]]].dtype == maps[MAP_KEYS[METHODS[1]]].dtype == np.float32,
                "IDR/BBMA map storage dtype changed")
        require(maps[MAP_KEYS[METHODS[2]]].dtype == maps[MAP_KEYS[METHODS[3]]].dtype == np.float16,
                "UMR/CIR map storage dtype changed")
        info["identity"]["dataset"] = "eyecandies"
        info["identity"]["rgb_view"] = 4
        with (output / "predictions.npz").open("xb") as stream:
            np.savez_compressed(stream, **maps)
        with (output / "image_scores.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["category", "shot", "seed", "method", "image_id", "image_score"])
            writer.writeheader()
            writer.writerows(rows)
        write_json(output / "scoring_details.json", info)
        restored, ids, scores = load_predictions(output, category, shot, 42)
        require(ids == prepared["query_ids"] and all(np.array_equal(restored[key], maps[key]) for key in maps),
                "Prediction save/load round-trip failed")
        row_scores = {(row["method"], row["image_id"]): row["image_score"] for row in rows}
        require(all(scores[method][index] == row_scores[method, uid] for method in METHODS for index, uid in enumerate(ids)),
                "CSV score precision/order changed")
        verify_records(prepared["inputs"] + prepared["source"])
        math_proof = verify_frozen_math()
        versions = {"python": sys.version}
        for name in ("numpy", "torch", "scipy", "scikit-learn", "Pillow", "PyYAML"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = "NOT_INSTALLED"
        result = {"schema": "SCMR_EYECANDIES_PREDICTION_V1", "status": "PREDICTION_FROZEN",
                  "identity": {"dataset": "eyecandies", "category": category, "shot": shot, "seed": 42,
                               "rgb_view": 4, "support_files": prepared["support_files"]},
                  "query_count": 50, "image_score_rows": len(rows), "query_ids": ids,
                  "method_stages": dict(zip(METHODS, STAGES)), "map_keys": MAP_KEYS,
                  "map_shapes": {method: list(maps[MAP_KEYS[method]].shape) for method in METHODS},
                  "map_dtypes": {method: str(maps[MAP_KEYS[method]].dtype) for method in METHODS},
                  "umr_cir_pixel_maps_identical": True, "csv_scores_roundtrip_exact": True,
                  "test_labels_used_in_scoring": False, "test_gt_used_in_scoring": False,
                  "evaluation_performed": False, "frozen_math": math_proof,
                  "inputs": prepared["inputs"], "source": prepared["source"], "runtime": versions,
                  "torch_threads": torch_threads, "elapsed_scoring_seconds": time.perf_counter() - started,
                  "outputs": [record(output / name) for name in ("predictions.npz", "image_scores.csv", "scoring_details.json")]}
        write_json(output / "prediction_receipt.json", result)
        LOG.info("PASS_EYECANDIES_SCORING query=50 methods=4 image_scores=200 UMR_CIR_maps=identical")
        LOG.info("[2/3] Predictions frozen; preparing native GT in prediction order")
        try:
            evaluation = export_evaluation_inputs(output, prepared)
            LOG.info("PASS_EYECANDIES_EVALUATION_INPUTS query=50 shape=512x512 official_mask")
        except Exception as exc:
            write_json(output / "evaluation_preparation_error.json", {"error": str(exc), "traceback": traceback.format_exc()})
            LOG.exception("Scores remain frozen; evaluation input preparation needs inspection")
        LOG.info("[3/3] Packaging predictions, GT, receipts and installed evaluation source")
        logfile.flush()
        archive = make_review_archive(root, case, output, prepared, evaluation)
        write_json(output / "review_archive_receipt.json", record(archive))
        write_json(output / "status.json", {"status": "PASS_EYECANDIES_SCORING",
                   "evaluation_inputs_ready": evaluation is not None, "evaluation_performed": False,
                   "review_archive": str(archive), "review_archive_sha256": sha(archive)})
        LOG.info("REVIEW_ARCHIVE: %s", archive)
        LOG.info("REVIEW_ARCHIVE_SHA256: %s", sha(archive))
        LOG.info("REVIEW_ARCHIVE_BYTES: %d", archive.stat().st_size)
        LOG.info("PASS_EYECANDIES_SCORING_REVIEW_PACKAGE")
        return {"output": output, "archive": archive, "evaluation_inputs_ready": evaluation is not None}
    except BaseException as exc:
        write_json(output / "ERROR.json", {"error": str(exc), "traceback": traceback.format_exc(),
                   "prediction_receipt_exists": (output / "prediction_receipt.json").is_file()})
        LOG.exception("Scoring stopped; diagnostic outputs retained: %s", output)
        raise
    finally:
        logging.getLogger().removeHandler(logfile)
        logfile.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True, help="Completed capture case in this release")
    parser.add_argument("--expected-bundle-sha256", default=None, help="Pin the bundle from the capture console result")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--run-id", default=None, help="Fresh scoring suffix; default unique UTC timestamp")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    LOG.info("Checking the completed capture and the frozen scoring source")
    prepared = preflight(ROOT, args.case, args.expected_bundle_sha256)
    LOG.info("PASS_EYECANDIES_SCORING_PREFLIGHT category=%s K=%d queries=50 RGB_shards=%d",
             prepared["category"], prepared["shot"], 4 * prepared["shot"] + 50)
    LOG.info("PASS_FROZEN_SCORING_MATH dataset_literal_only=eyecandies")
    if args.preflight_only:
        return 0
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    result = run_scoring(ROOT, prepared, run_id, args.torch_threads)
    return 0 if result["evaluation_inputs_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
