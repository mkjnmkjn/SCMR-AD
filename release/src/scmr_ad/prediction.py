"""Freeze feature-space predictions before any evaluation ground truth is opened.

The four scorers live in :mod:`scmr_ad.core`. This module only records their
inputs and saves their outputs; it does not alter their numerical operations.
"""
from __future__ import annotations

import csv
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from .core import MAP_KEYS, METHODS, load_bundle, load_capture_paths, predict_case
from .util import check, digest, sha, write_csv, write_json


METHOD_NAMES = dict(zip(METHODS, ("E0", "BBMA", "UMR", "CIR")))
PREDICTION_OUTPUTS = ("predictions.npz", "image_scores.csv", "prediction_info.json")
PREDICTION_SCHEMA = "SCMR_AD_PREDICTION_V1"


def identity(category: str, shot: int, seed: int) -> dict:
    check(category and "/" not in category and "\\" not in category,
          "Invalid category")
    check(shot in (1, 2, 4) and seed == 42,
          "This release implements the frozen First-K seed42 protocol")
    return {"category": category, "shot": shot, "seed": seed}


def object_sha(value) -> str:
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             allow_nan=False, separators=(",", ":")).encode("utf-8"))


def package_versions(names) -> dict:
    result = {"python": sys.version.split()[0]}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not-installed"
    return result


def prediction_code_signature() -> dict:
    """Bind a frozen result to the packaged scoring implementation."""
    source = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve(), source / "scmr_ad/core.py",
             source / "scmr_ad/util.py"]
    paths.extend(sorted((source / "mmvad").rglob("*.py")))
    return {
        "files": {p.relative_to(source).as_posix(): sha(p) for p in paths},
        "versions": package_versions(("numpy",)),
    }


def scores_by_method(rows, ids, category, shot, seed) -> dict:
    """Return one finite method score per image, in the prediction map order."""
    expected = {(method, uid) for method in METHODS for uid in ids}
    found = {}
    for row in rows:
        check(row.get("category") == category and int(row.get("shot", -1)) == shot
              and int(row.get("seed", -1)) == seed, "Score identity mismatch")
        key = (row.get("method"), row.get("image_id"))
        check(key in expected and key not in found, "Missing, extra or duplicate image score")
        score = float(row["image_score"])
        check(np.isfinite(score), "Nonfinite image score")
        found[key] = score
    check(set(found) == expected, "Incomplete image scores")
    return {method: np.asarray([found[method, uid] for uid in ids], dtype=np.float64)
            for method in METHODS}


def load_predictions(case_dir: Path, category: str, shot: int, seed: int = 42):
    """Read frozen maps and scores, without accessing dataset GT."""
    case_dir = Path(case_dir)
    with np.load(case_dir / "predictions.npz", allow_pickle=False) as z:
        expected = {"image_ids", "common_masks", "valid_masks", *MAP_KEYS.values()}
        check(set(z.files) == expected, "Unexpected prediction array inventory")
        maps = {name: z[name] for name in z.files}
    ids = maps["image_ids"].astype(str).tolist()
    check(ids and len(ids) == len(set(ids)), "Invalid prediction image identities")
    check(all(len(uid.split("/")) == 4 and uid.startswith(category + "/test/")
              and all(part not in ("", ".", "..") for part in uid.split("/"))
              for uid in ids), "Prediction image identity is outside this category")
    for method in METHODS:
        array = maps[MAP_KEYS[method]]
        check(array.shape == (len(ids), 32, 32) and np.isfinite(array).all(),
              f"Invalid {METHOD_NAMES[method]} prediction maps")
    for name in ("common_masks", "valid_masks"):
        check(maps[name].shape == (len(ids), 32, 32) and maps[name].dtype == np.bool_,
              "Invalid prediction mask")
    check(np.all(~maps["common_masks"] | maps["valid_masks"]),
          "Common mask is not contained in valid mask")
    check(np.array_equal(maps[MAP_KEYS[METHODS[2]]], maps[MAP_KEYS[METHODS[3]]]),
          "CIR must inherit UMR pixel maps")
    with (case_dir / "image_scores.csv").open(encoding="utf-8-sig", newline="") as f:
        scores = scores_by_method(list(csv.DictReader(f)), ids, category, shot, seed)
    return maps, ids, scores


def _input_records(bundle: Path, capture_manifest: Path, category: str, shot: int):
    # The scorer opens the strict-K bundle and RGB shards only. Capture manifest
    # and the actual shard files are both hashed, including support ROT4 views.
    _, ids, selected = load_bundle(bundle, category, shot)
    support, query = load_capture_paths(capture_manifest, category, ids, selected)
    inputs = {
        "bundle": {"path": str(bundle), "sha256": sha(bundle)},
        "capture_manifest": {"path": str(capture_manifest), "sha256": sha(capture_manifest)},
        "rgb_shards": [],
    }
    for (uid, angle), path in sorted(support.items()):
        inputs["rgb_shards"].append({"split": "support", "image_id": uid,
                                     "angle": angle, "path": str(path), "sha256": sha(path)})
    for uid, path in sorted(query.items()):
        inputs["rgb_shards"].append({"split": "query", "image_id": uid,
                                     "path": str(path), "sha256": sha(path)})
    return inputs


def _records(inputs):
    return [inputs["bundle"], inputs["capture_manifest"], *inputs["rgb_shards"]]


def validate_prediction(case_dir: Path, category: str, shot: int, seed: int = 42) -> dict:
    """Verify a frozen prediction; cleaned raw capture is not required.

    Inputs that remain on disk are checked against the captured hashes. Removed
    transient inputs remain named and hashed in the receipt. Output hashes and
    the packaged scoring code must always match.
    """
    case_dir = Path(case_dir).resolve()
    receipt = json.loads((case_dir / "prediction_receipt.json").read_text(encoding="utf-8"))
    check(receipt.get("schema") == PREDICTION_SCHEMA
          and receipt.get("status") == "PREDICTION_FROZEN", "Prediction receipt is incomplete")
    check(receipt.get("identity") == identity(category, shot, seed), "Prediction receipt identity mismatch")
    check(receipt.get("code_signature") == prediction_code_signature(),
          "Prediction scoring code or runtime changed; use a new output directory")
    outputs = receipt.get("outputs", {})
    check(set(outputs) == set(PREDICTION_OUTPUTS), "Prediction output inventory mismatch")
    for name, expected in outputs.items():
        path = case_dir / name
        check(path.is_file() and sha(path) == expected, f"Frozen prediction changed: {name}")
    inputs = receipt["inputs"]
    check(receipt.get("input_signature") == object_sha(inputs), "Prediction input binding changed")
    bundle_path = Path(inputs["bundle"]["path"])
    check(bundle_path.is_file() and sha(bundle_path) == inputs["bundle"]["sha256"],
          "Retained feature bundle is missing or changed")
    for record in _records(inputs):
        path = Path(record["path"])
        if path.exists():
            check(path.is_file() and sha(path) == record["sha256"],
                  f"Retained prediction input changed: {path}")
    return receipt


def predict_and_save(case_dir: Path, bundle: Path, capture_manifest: Path,
                     category: str, shot: int, seed: int = 42) -> dict:
    """Run the unchanged core once, then atomically freeze maps, scores and receipt."""
    case_dir = Path(case_dir).resolve()
    bundle, capture_manifest = Path(bundle).resolve(), Path(capture_manifest).resolve()
    case_identity = identity(category, shot, seed)
    receipt_path = case_dir / "prediction_receipt.json"
    if receipt_path.is_file():
        receipt = validate_prediction(case_dir, category, shot, seed)
        check(receipt["inputs"]["bundle"]["path"] == str(bundle)
              and receipt["inputs"]["capture_manifest"]["path"] == str(capture_manifest),
              "Existing frozen prediction belongs to different inputs")
        return receipt
    inputs = _input_records(bundle, capture_manifest, category, shot)
    stats = {r["path"]: (Path(r["path"]).stat().st_size, Path(r["path"]).stat().st_mtime_ns)
             for r in _records(inputs)}
    maps, rows, info = predict_case(bundle, capture_manifest, category, shot, seed)
    check(info.get("identity", {}).get("category") == category
          and info["identity"].get("shot") == shot and info["identity"].get("seed") == seed,
          "Scorer returned a different case identity")
    for key in ("test_labels_used_in_inference", "test_gt_used_in_inference",
                "historical_scores_or_maps_used_in_inference"):
        check(info.get(key) is False, f"Unexpected inference dependency: {key}")
    for name, before in stats.items():
        after = Path(name).stat()
        check((after.st_size, after.st_mtime_ns) == before, "Capture input changed during prediction")
    rows = [{**row, "method_name": METHOD_NAMES[row["method"]]} for row in rows]
    case_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".predictions-", suffix=".npz", dir=case_dir)
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **maps)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, case_dir / "predictions.npz")
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    write_csv(case_dir / "image_scores.csv", rows)
    write_json(case_dir / "prediction_info.json", info)
    load_predictions(case_dir, category, shot, seed)
    receipt = {
        "schema": PREDICTION_SCHEMA,
        "status": "PREDICTION_FROZEN",
        "identity": case_identity,
        "inputs": inputs,
        "input_signature": object_sha(inputs),
        "code_signature": prediction_code_signature(),
        "outputs": {name: sha(case_dir / name) for name in PREDICTION_OUTPUTS},
        "methods": METHOD_NAMES,
        "test_gt_used_in_inference": False,
        "test_labels_used_in_inference": False,
        "historical_scores_or_maps_used_in_inference": False,
    }
    # Commit marker is written last. Partial outputs without this marker may be
    # regenerated after an interrupted attempt.
    write_json(receipt_path, receipt)
    return validate_prediction(case_dir, category, shot, seed)
