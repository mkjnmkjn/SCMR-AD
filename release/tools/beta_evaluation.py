"""Post-freeze evaluation, identity checks and paired comparisons."""
from __future__ import annotations

import csv
import math

import numpy as np

from beta_protocol import (MAIN_BETAS, METRICS, PROTOCOL, SIZES, CATEGORIES,
                           commit, restore, identical, tag, enforce)
from scmr_ad.core import CORE_METHOD, G20, MAP_KEYS
from scmr_ad.evaluation import paper224 as paper
from scmr_ad.prediction import load_predictions, object_sha
from scmr_ad.runtime import read_json
from scmr_ad.util import check, sha, write_csv, write_json


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def finite_metrics(row):
    for m in METRICS:
        value = float(row[m])
        check(math.isfinite(value) and 0 <= value <= 100, f"Invalid {m}: {value}")


def evaluate(folder, binding, dataset, frozen, plan, note):
    """Use the paper evaluator only after all six prediction files are committed."""
    category = binding["category"]
    ids = plan["query_ids"]
    keys = [tag(beta) for beta in MAIN_BETAS]
    check(list(frozen) == keys and paper.PROTOCOL == PROTOCOL, "Incomplete beta grid or wrong protocol")
    receipts = {k: sha(folder / k / "frozen.json") for k in keys}
    inputs = {k: sha(folder / k / "prediction.npz") for k in keys}
    gt_path = folder / "gt.json"
    if gt_path.exists():
        records = restore(gt_path, binding)
        paper._validate_gt_inventory(dataset, category, records, ids)
    else:
        records = None
    ground = None
    metrics = []
    for key in keys:
        path = folder / key / "evaluation.json"
        if not path.exists() and ground is None:
            _, masks, inventory, labels = paper.gt_native(dataset, category, ids)
            ground = paper.resize_masks_224(masks)
            del masks
            if records is None:
                records = inventory
                commit(gt_path, binding, records)
            check(records == inventory, "Ground truth changed")
            functions, vendor = paper.official_modules(folder / "runtime", include_file_api=False)
            enforce(folder / "evaluator.json", vendor)
        check(records is not None, "Missing ground truth receipt")
        signature = dict(binding, beta=key, method="CIR", protocol=PROTOCOL,
                         predictions=inputs, frozen=receipts, gt_sha256=sha(gt_path),
                         vendor_sha256=sha(folder / "evaluator.json"))
        if path.exists():
            row = restore(path, signature)
            note("reuse_evaluation", beta=key)
        else:
            note("evaluate", beta=key)
            arrays = frozen[key]
            maps = paper.resize_predictions_224(arrays["pixel_maps"])
            result = paper.evaluate_map_224(maps, ground, labels, functions)
            result["evaluated_pairs"] = len(ids)
            paper._check_method_result(result, len(ids))
            image_auc = float(paper.roc_auc_score(labels, arrays["image_scores"]) * 100.0)
            meta = plan["plans"][key]
            row = dict(category=category, shot=1, seed=42, sample_seed=0, beta=key,
                       beta_actual=meta["beta_actual"], n_images=len(ids), status="PASS",
                       method="CIR", protocol=PROTOCOL, I_AUROC_pct=image_auc,
                       **{m: result[m] for m in METRICS[1:]})
            finite_metrics(row)
            commit(path, signature, row)
            note("evaluation_complete", beta=key)
        check(row["beta"] == key and row["category"] == category
              and row["beta_actual"] == plan["plans"][key]["beta_actual"],
              "Cross-level evaluation reuse")
        finite_metrics(row)
        metrics.append(row)
    paper._validate_gt_inventory(dataset, category, records, ids)
    check(inputs == {k: sha(folder / k / "prediction.npz") for k in keys}
          and receipts == {k: sha(folder / k / "frozen.json") for k in keys},
          "Frozen files changed during evaluation")
    return metrics


def compare_default(default, category, plan, frozen, metrics):
    """Compare actual default predictions after both paths have finished."""
    original, ids, scores = load_predictions(default, category, 1)
    check(ids == plan["query_ids"], "Default and extension query order differ")
    a = frozen["0.20"]
    pairs = {"ids": (a["image_ids"], original["image_ids"]),
             "CIR_scores": (a["image_scores"], scores[CORE_METHOD]),
             "UMR_scores": (a["umr_image_scores"], scores[G20]),
             "CIR_maps": (a["pixel_maps"], original[MAP_KEYS[CORE_METHOD]]),
             "UMR_maps": (a["pixel_maps"], original[MAP_KEYS[G20]]),
             "common_masks": (a["common_masks"], original["common_masks"]),
             "valid_masks": (a["valid_masks"], original["valid_masks"])}
    comparisons = {k: identical(x, y) and np.array_equal(x, y) for k, (x, y) in pairs.items()}
    maxima = {k: float(np.abs(x.astype(float)-y.astype(float)).max())
              for k, (x, y) in pairs.items() if k != "ids"}
    prediction = read_json(default / "prediction_info.json")
    cal = prediction["readout_summary"]
    calibration_match = object_sha({"image": cal["image_calibrators"],
                                    "pixel": cal["pixel_calibrators"],
                                    "folds": prediction["calibration_audit"]}) == plan["calibration_sha256"]
    default_rows = read_csv(default / "metrics.csv")
    check([r["method"] for r in default_rows] == ["E0", "BBMA", "UMR", "CIR"]
          and all(int(r["n_images"]) == SIZES[category] and r["protocol"] == PROTOCOL
                  and r["category"] == category for r in default_rows), "Invalid four-stage run")
    for row in default_rows:
        finite_metrics(row)
    reference = {m: float(default_rows[-1][m]) for m in METRICS}
    actual = next(r for r in metrics if r["beta"] == "0.20")
    delta = {m: actual[m] - reference[m] for m in METRICS}
    ok = all(comparisons.values()) and calibration_match and not any(delta.values())
    return dict(category=category, n_images=len(ids), byte_equal=comparisons,
                max_abs_error=maxima, calibration_equal=calibration_match,
                original_CIR=reference, delta_pp=delta, status="PASS" if ok else "FAIL",
                F10_equal=plan["original_banks_sha256"]["F10"] == plan["plans"]["0.10"]["bank_sha256"],
                F20_equal=plan["original_banks_sha256"]["F20"] == plan["plans"]["0.20"]["bank_sha256"])


def aggregate(rows):
    """Reject missing, extra, repeated or invalid category-level results."""
    keys = [tag(b) for b in MAIN_BETAS]
    expected = {(c, k) for c in CATEGORIES for k in keys}
    by = {(r["category"], r["beta"]): r for r in rows}
    check(len(rows) == len(by) and set(by) == expected, "Need 60 distinct category-beta results")
    for (category, key), row in by.items():
        finite_metrics(row)
        check(row["method"] == "CIR" and row["protocol"] == PROTOCOL and row["status"] == "PASS"
              and int(row["n_images"]) == SIZES[category] and int(row["shot"]) == 1
              and int(row["seed"]) == 42 and int(row["sample_seed"]) == 0, "Wrong result identity")
    macro, deltas = [], []
    for k in keys:
        group = [by[c, k] for c in CATEGORIES]
        means = {m: sum(float(r[m]) for r in group) / len(group) for m in METRICS}
        macro.append(dict(beta=k, dataset="mvtec3d", method="CIR", shot=1, seed=42, sample_seed=0,
                          categories=len(group), category_set="|".join(CATEGORIES),
                          n_images=sum(SIZES.values()), protocol=PROTOCOL, **means))
        for row in group:
            c = row["category"]
            deltas.append(dict(category=c, beta=k, reference_beta="0.20",
                               **{m.replace("_pct", "_pp"): float(row[m])-float(by[c, "0.20"][m])
                                  for m in METRICS}))
    return macro, deltas


def verify_queries(rows, inventories):
    expected = {(tag(b), c, i) for c in CATEGORIES for i in inventories[c]["query_ids"]
                for b in MAIN_BETAS}
    observed = {(r["beta"], r["category"], r["image_id"]) for r in rows}
    check(len(rows) == len(observed) == 7182 and expected == observed, "Invalid paired predictions")
    check(all(math.isfinite(float(r["CIR_score"])) and math.isfinite(float(r["UMR_score"]))
              and r["support_id"] == inventories[r["category"]]["support_id"] for r in rows),
          "Invalid scores or support mismatch")


def historical_comparison(repo, rows, macro, comparisons):
    """Historical references enter only the final report, never the scorer."""
    source = repo / "docs/reproduction"
    refs = [r for r in read_csv(source / "mvtec3d_metrics_all.csv")
            if r["method"] == "CIR" and r["shot"] == "1"]
    hist = {r["category"]: r for r in refs}
    check(set(hist) == set(CATEGORIES) and len(refs) == 10, "Invalid reference CSV")
    groups = [r for r in read_csv(source / "mvtec3d_macro_by_shot_stage.csv")
              if r["stage"] == "CIR" and r["shot"] == "1"]
    check(len(groups) == 1, "Invalid historical macro")
    hist["macro"] = groups[0]
    current = {r["category"]: r for r in rows if r["beta"] == "0.20"}
    current["macro"] = next(r for r in macro if r["beta"] == "0.20")
    original = {c: comparisons[c]["original_CIR"] for c in CATEGORIES}
    original["macro"] = {m: sum(original[c][m] for c in CATEGORIES) / 10 for m in METRICS}
    records = []
    for c in (*CATEGORIES, "macro"):
        for m in METRICS:
            actual, ref = current[c][m], float(hist[c][m])
            records.append(dict(category=c, metric=m, beta="0.20", extension=actual,
                                run_py=original[c][m], historical=ref,
                                extension_minus_run_py_pp=actual-original[c][m],
                                extension_minus_historical_pp=actual-ref))
    return records


def publish_tables(out, repo, rows, capacities, images, inventories, comparisons):
    macro, deltas = aggregate(rows)
    verify_queries(images, inventories)
    check(len(capacities) == 60 and len({(r["category"], r["beta"]) for r in capacities}) == 60,
          "Incomplete capacity table")
    check(set(comparisons) == set(CATEGORIES)
          and all(d["status"] == "PASS" and d["F10_equal"] and d["F20_equal"]
                  for d in comparisons.values()), "Default parity failed")
    differences = historical_comparison(repo, rows, macro, comparisons)
    same = max(abs(r["extension_minus_run_py_pp"]) for r in differences)
    historical = max(abs(r["extension_minus_historical_pp"]) for r in differences)
    check(same == 0, "Default macro or category mismatch")
    tables = {"macro_10.csv": macro, "metrics_by_category.csv": rows,
              "capacity.csv": capacities, "paired_delta_vs_default.csv": deltas,
              "image_predictions.csv": images, "default_differences.csv": differences}
    for name, data in tables.items():
        write_csv(out / name, data)
    parity = dict(same_capture_max_abs_pp=same, historical_max_abs_pp=historical,
                  historical_status="EXACT" if historical == 0 else "REVIEW_DIFFERENCES",
                  cases=comparisons)
    write_json(out / "parity.json", parity)
    return dict(status="PASS", categories=10, cells=60, distinct_queries=1197, pairs=7182,
                protocol=PROTOCOL, method="CIR", betas=list(MAIN_BETAS),
                same_capture_max_abs_pp=same, historical_max_abs_pp=historical,
                outputs={name: sha(out / name) for name in (*tables, "parity.json")})

