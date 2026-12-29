"""Official native-resolution evaluation of already frozen predictions."""
from __future__ import annotations

import gc
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

from ..core import MAP_KEYS, METHODS
from ..datasets.mvtec3d import MVTec3D
from ..prediction import (METHOD_NAMES, identity, load_predictions, object_sha,
                          package_versions, validate_prediction)
from ..util import check, sha, write_csv, write_json
from .official import (ARCHIVE_SHA256, PRO_KEYS, bundled_archive, integrate,
                       official_modules)


EVALUATION_SCHEMA = "SCMR_AD_OFFICIAL_NATIVE_EVALUATION_V1"
PROTOCOL = "official_file_native_original_gt"
EVALUATION_OUTPUTS = (
    "metrics.json", "metrics.csv", "gt_native_inventory.json",
    "gt_native_inventory.csv", "official_source_receipt.json",
    "evaluation_methods/E0.json", "evaluation_methods/BBMA.json", "evaluation_methods/UMR.json",
)


def evaluation_code_signature():
    source = Path(__file__).resolve().parents[2]
    files = sorted(Path(__file__).resolve().parent.glob("*.py"))
    files.extend([source / "scmr_ad/prediction.py", source / "scmr_ad/util.py",
                  source / "scmr_ad/datasets/mvtec3d.py", source / "scmr_ad/datasets/base.py"])
    return {
        "files": {p.relative_to(source).as_posix(): sha(p) for p in files},
        "official_archive_sha256": sha(bundled_archive()),
        "versions": package_versions(("numpy", "scipy", "torch", "scikit-learn", "tifffile", "Pillow")),
    }


def gt_native(dataset: Path, category: str, ids):
    """Use native PNG GT with >0 foreground, only after prediction is frozen."""
    dataset = Path(dataset).resolve()
    samples = MVTec3D(dataset).query(category)
    by_id = {sample.image_id: sample for sample in samples}
    check(len(by_id) == len(samples) and set(by_id) == set(ids),
          "Dataset test inventory differs from frozen predictions")
    paths, masks, metadata = [], [], []
    for uid in ids:
        sample = by_id[uid]
        path = sample.rgb.parent.parent / "gt" / (sample.rgb.stem + ".png")
        check(path.is_file(), f"Official native GT missing: {path}")
        with Image.open(path) as image:
            raw = np.asarray(image).copy()
        with Image.open(sample.rgb) as image:
            shape = (image.height, image.width)
        check(raw.ndim == 2 and raw.shape == shape, f"GT/RGB shape mismatch: {uid}")
        check((np.issubdtype(raw.dtype, np.integer) or raw.dtype == np.bool_)
              and np.all(raw >= 0), f"Unexpected GT dtype or values: {uid}")
        mask = raw > 0
        check(int(mask.any()) == int(uid.split("/")[2] != "good"),
              f"GT >0 label disagrees with test folder: {uid}")
        paths.append(path)
        masks.append(mask)
        metadata.append({
            "image_id": uid, "gt_path": path.relative_to(dataset).as_posix(),
            "sha256": sha(path), "height": shape[0], "width": shape[1],
            "positive_gt0": int(mask.sum()), "positive_gt127": int((raw > 127).sum()),
            "gray_1_to_127": int(((raw > 0) & (raw <= 127)).sum()),
        })
    check(len({tuple(mask.shape) for mask in masks}) == 1,
          "The original official evaluator requires equal native image shapes within a category")
    labels = np.asarray([int(mask.any()) for mask in masks], dtype=np.int8)
    check(set(labels.tolist()) == {0, 1}, "Image AUROC requires normal and anomalous images")
    return paths, masks, metadata, labels


def _validate_gt_inventory(dataset, category, records, ids):
    dataset = Path(dataset).resolve()
    samples = MVTec3D(dataset).query(category)
    by_id = {sample.image_id: sample for sample in samples}
    check(len(by_id) == len(samples) and set(by_id) == set(ids),
          "Dataset inventory changed since evaluation")
    check([row["image_id"] for row in records] == ids, "GT inventory order or identity changed")
    for row in records:
        sample = by_id[row["image_id"]]
        path = sample.rgb.parent.parent / "gt" / (sample.rgb.stem + ".png")
        check(path.relative_to(dataset).as_posix() == row["gt_path"] and path.is_file()
              and sha(path) == row["sha256"], f"Evaluation GT changed: {row['image_id']}")
        with Image.open(sample.rgb) as image:
            check(image.height == row["height"] and image.width == row["width"],
                  "Evaluation RGB/native dimensions changed")


def auc_exact(positive, negative):
    """Exact pixel AUROC in percent, with half credit for ties (unchanged rule)."""
    positive = np.asarray(positive)
    negative = np.asarray(negative)
    check(positive.ndim == negative.ndim == 1 and len(positive) > 0 and len(negative) > 0
          and np.isfinite(positive).all() and np.isfinite(negative).all(),
          "Pixel AUROC requires finite positive and negative scores")
    negative.sort()
    total = 0.0
    for start in range(0, len(positive), 500_000):
        chunk = positive[start:start + 500_000]
        lower = np.searchsorted(negative, chunk, side="left")
        upper = np.searchsorted(negative, chunk, side="right")
        total += 0.5 * (lower.sum(dtype=np.int64) + upper.sum(dtype=np.int64))
    return float(100.0 * total / (len(positive) * len(negative)))


def native_pixel_auc(paths, masks):
    import tifffile
    npositive = sum(int(mask.sum()) for mask in masks)
    nnegative = sum(mask.size for mask in masks) - npositive
    positive = np.empty(npositive, dtype=np.float32)
    negative = np.empty(nnegative, dtype=np.float32)
    a = b = 0
    for path, mask in zip(paths, masks):
        scores = tifffile.imread(path)
        check(scores.dtype == np.float32 and scores.shape == mask.shape,
              "Native TIFF shape/dtype mismatch")
        x, y = scores[mask], scores[~mask]
        positive[a:a + len(x)] = x
        negative[b:b + len(y)] = y
        a += len(x)
        b += len(y)
    check(a == npositive and b == nnegative, "Native pixel population mismatch")
    return auc_exact(positive, negative)


def eval_native(maps, gt_paths, masks, dataset, category, functions, scratch):
    """Exercise the original file parser and original AU-PRO calculation."""
    import torch
    import tifffile

    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    need = sum(mask.size * 4 for mask in masks) + 128 * 1024 * 1024
    check(shutil.disk_usage(scratch).free > need,
          f"Not enough workspace space for one native TIFF case: need {need} bytes")
    with tempfile.TemporaryDirectory(prefix="native_eval_", dir=scratch) as temporary:
        base = Path(temporary)
        paths = []
        for index, (gt_path, mask) in enumerate(zip(gt_paths, masks)):
            path = base / category / "test" / gt_path.parent.parent.name / (gt_path.stem + ".tiff")
            path.parent.mkdir(parents=True, exist_ok=True)
            tensor = torch.from_numpy(maps[index].astype(np.float32, copy=False))[None, None]
            with torch.inference_mode():
                scores = torch.nn.functional.interpolate(
                    tensor, size=mask.shape, mode="bilinear", align_corners=False)[0, 0].numpy()
            check(scores.dtype == np.float32 and np.isfinite(scores).all(),
                  "Nonfinite native-resolution prediction")
            tifffile.imwrite(path, scores)
            paths.append(path)
        gt_files, prediction_files = functions["parse_dataset_files"](category, str(dataset), str(base))
        expected = {(str(g.resolve()), str(p.resolve())) for g, p in zip(gt_paths, paths)}
        observed = {(str(Path(g).resolve()), str(Path(p).resolve()))
                    for g, p in zip(gt_files, prediction_files)}
        check(len(gt_files) == len(prediction_files) == len(expected) and observed == expected,
              "Official parser pairing or test population differs")
        # Feed the original grayscale GT files to the vendor API, not resized or
        # thresholded copies. Its connected components use nonzero PNG pixels.
        au_pro, au_roc, pro_curve, roc_curve = functions["calculate_au_pro_au_roc"](
            gt_files, prediction_files, 0.30)
        metrics = integrate(pro_curve, functions["trapezoid"])
        check(abs(metrics["AUPRO_30_pct"] - float(au_pro) * 100.0) <= 1e-7,
              "Official file/core PRO integration mismatch")
        check(abs(float(functions["trapezoid"](*roc_curve)) * 100.0 - float(au_roc) * 100.0) <= 1e-7,
              "Official file/core image ROC integration mismatch")
        metrics["official_mapmax_I_AUROC_pct"] = float(au_roc) * 100.0
        del pro_curve, roc_curve
        gc.collect()
        metrics["P_AUROC_pct"] = native_pixel_auc(paths, masks)
        metrics["official_file_pairs"] = len(gt_files)
        return metrics


def _check_method_result(result, image_count):
    required = {*PRO_KEYS, "P_AUROC_pct", "official_mapmax_I_AUROC_pct", "official_file_pairs"}
    check(set(result) == required and result["official_file_pairs"] == image_count,
          "Incomplete official method result")
    check(all(np.isfinite(float(result[key])) and -1e-6 <= float(result[key]) <= 100.000001
              for key in required - {"official_file_pairs"}), "Invalid official metric value")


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
    """Evaluate four frozen readouts using original native GT and official PRO."""
    case_dir, dataset = Path(case_dir).resolve(), Path(dataset_root).resolve()
    # This call must complete before even discovering the dataset GT inventory.
    validate_prediction(case_dir, category, shot, seed)
    if (case_dir / "evaluation_receipt.json").is_file():
        return validate_evaluation(case_dir, dataset, category, shot, seed)
    maps, ids, scores = load_predictions(case_dir, category, shot, seed)
    gt_paths, masks, metadata, labels = gt_native(dataset, category, ids)
    code_signature = evaluation_code_signature()
    check(code_signature["official_archive_sha256"] == ARCHIVE_SHA256,
          "Official archive does not match this release")
    inputs = {"prediction_receipt_sha256": sha(case_dir / "prediction_receipt.json"),
              "gt_inventory_sha256": object_sha(metadata), "official_archive_sha256": ARCHIVE_SHA256}
    runtime = case_dir / "runtime"
    functions, source_info = official_modules(runtime)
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
            print(f"[OFFICIAL NATIVE] {category} K{shot} {name}", flush=True)
            result = eval_native(maps[MAP_KEYS[method]], gt_paths, masks, dataset, category,
                                 functions, runtime)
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
        "prediction_resize": "torch bilinear; align_corners=False; native GT shape",
        "image_auroc_source": "per-method image_scores.csv",
        "pixel_auroc_source": "all native pixels with original GT >0",
        "official_aupro": "unmodified MVTec 3D-AD file API; FPR integration limit 0.30",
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
