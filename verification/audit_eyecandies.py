"""Re-evaluate Eyecandies results using verified raw public masks and saved image scores and maps.
Run this script from the same unpacked tree that generated the full Eyecandies run.
"""

from pathlib import Path
import argparse, sys, json, gc, time, hashlib
import numpy as np
import torch
from compare_results import require, save, load, FIELDS, EYE

release = Path.cwd().resolve() / "release"
sys.path[:0] = [str(release / "src"), str(release / "tools")]
import evaluate_eyecandies_v1 as evaluator
from eyecandies_storage import verify_completed
from run_eyecandies_from_raw import validate_case_result


def read(f):
    return json.loads(f.read_text(encoding="utf-8"))


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset-root", "eye", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    batch = a.eye.resolve(strict=True)
    data = a.dataset_root.resolve(strict=True)
    require(
        not any(out.is_relative_to(t) for t in [release.parent, batch, data]),
        "Choose a separate audit folder",
    )
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    begin = time.monotonic()
    summary = read(batch / "summary.json")
    entries = summary["entries"]
    expected = {(c, k) for c in EYE for k in (1, 2, 4)}
    require(
        summary["status"] == "PASS"
        and summary["case_count"] == len(entries) == 30
        and {(d["category"], d["shot"]) for d in entries} == expected
        and summary["dataset_root"] == str(data),
        "Incomplete run",
    )
    ref = {(r["category"], int(r["shot"]), r["stage"]): r for r in load(batch / "metrics_all.csv")}
    require(len(ref) == 120, "Incomplete metrics")
    inventory = {}
    results = []
    provenance = []
    gt_ids = set()
    require(
        Path(evaluator.__file__).resolve() == release / "tools/evaluate_eyecandies_v1.py",
        "Imported external evaluator",
    )
    for entry in entries:
        c, k = entry["category"], entry["shot"]
        case, scoring, evaluation = (
            Path(entry[n]).resolve(strict=True)
            for n in ("capture_case", "scoring_dir", "evaluation_dir")
        )
        require(
            case.is_relative_to(release / "experiments/eyecandies_main/cases")
            and scoring.is_relative_to(case)
            and evaluation.is_relative_to(scoring),
            "External case",
        )
        verified = validate_case_result(c, k, case, scoring, evaluation)
        binding = verify_completed(release, case, scoring, evaluation, c, k)
        for n in ("predictions_sha256", "bundle_sha256", "metrics_sha256"):
            require(binding[n] == verified[n] == entry[n], "Result changed")
        cap = read(case / "reports/runtime_receipt.json")
        require(
            cap["support_files"] == [f"{i:03d}.png" for i in range(k)]
            and cap["rgb_view"] == 4
            and cap["query_count"] == 50,
            "First-K or view",
        )
        require(
            cap["capture_calls"] == cap["expected_capture_calls"]
            and cap["auxiliary_depth_cache_mode"] == "off"
            and cap["final_geometry_cache_scope"] == "this new M3DM case only",
            "Feature capture",
        )
        require(
            all(
                cap[t] is False
                for t in (
                    "test_gt_used_for_fit",
                    "test_labels_used_for_fit",
                    "query_gt_used_for_feature_selection",
                    "evaluation_performed",
                )
            ),
            "Ground truth in capture",
        )
        cleanup = read(case / "compact_storage_receipt.json")
        require(
            cleanup["status"] == "COMPLETE"
            and cleanup["retained_bundle"]
            and not any((case / r["path"]).exists() for r in cleanup["planned"]),
            "Case cleanup",
        )
        pred = evaluator.preflight(
            release,
            scoring,
            gt_dir=data / c / "test_public/data",
            expected_predictions_sha256=entry["predictions_sha256"],
        )
        require(
            pred["identity"]["category"] == c and pred["identity"]["shot"] == k,
            "Evaluation identity",
        )
        require(
            len(pred["ids"]) == len(set(pred["ids"])) == 50
            and set(pred["ids"]) == inventory.setdefault(c, set(pred["ids"])),
            "Query inventory",
        )
        gt_ids.update((c, uid) for uid in pred["ids"])
        require(
            np.array_equal(
                pred["maps"][evaluator.MAP_KEYS[2]], pred["maps"][evaluator.MAP_KEYS[3]]
            ),
            "UMR/CIR maps",
        )
        for method, stage, field in zip(evaluator.METHODS, evaluator.STAGES, evaluator.MAP_KEYS):
            score = pred["scores"][method]
            target = ref[c, k, stage]
            pixels = pred["maps"][field]
            data512 = pred["resize"](pixels, target_shape=(512, 512))
            values = pred["evaluate"](pred["labels"], score, data512, pred["gt"])
            pair = evaluator.pairwise_image_auc(pred["labels"], score)["I_AUROC_pairwise_pct"]
            require(
                abs(pair - values["I_AUROC_pct"]) <= 1e-10
                and all(np.isfinite(values[m]) for m in FIELDS),
                "Scores inconsistent",
            )
            delta = max(abs(float(target[m]) - values[m]) for m in FIELDS)
            results.append(
                dict(
                    category=c,
                    shot=k,
                    stage=stage,
                    images=50,
                    max_abs_pp=delta,
                    pairwise_iauc=pair,
                    **{m: values[m] for m in FIELDS},
                    score_digest=digest(score),
                    map_digest=digest(pixels),
                )
            )
            del data512
            gc.collect()
        evaluator.verify_records(pred["inputs"] + pred["source_records"])
        provenance.append(
            dict(
                category=c,
                shot=k,
                queries=50,
                rgb_view=4,
                first_k=True,
                auxiliary_depth_cache=cap["auxiliary_depth_cache_mode"],
                geometry_scope=cap["final_geometry_cache_scope"],
                test_gt_fit=False,
                test_labels_fit=False,
                test_gt_score=False,
                test_labels_score=False,
                bundle_sha256=entry["bundle_sha256"],
                prediction_sha256=entry["predictions_sha256"],
                capture_seconds=cap["elapsed_seconds"],
                bundle_bytes=(case / "bundles/paired_features.npz").stat().st_size,
                removed_files=cleanup["removed_files"],
                removed_allocated_bytes=cleanup["removed_allocated_bytes"],
            )
        )
        print(c, k, len(results), max(r["max_abs_pp"] for r in results), flush=True)
        del pred
        gc.collect()
    require(len(results) == 120 and len(gt_ids) == 500, "Aggregate count")
    save(out / "eyecandies_rerated.csv", results)
    save(out / "eyecandies_provenance.csv", provenance)
    delta = max(r["max_abs_pp"] for r in results)
    report = dict(
        status="PASS" if delta == 0 else "REVIEW_DIFFERENCES",
        stage="eyecandies",
        captures=len(provenance),
        metric_rows=len(results),
        checked_metric_values=len(results) * 6,
        max_abs_pp=delta,
        unique_test_images=len(gt_ids),
        raw_masks_verified=True,
        elapsed_seconds=time.monotonic() - begin,
        cleanup_bytes=sum(r["removed_allocated_bytes"] for r in provenance),
    )
    (out / "eye_reeval.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(report)
    require(delta == 0, "Investigate differences")


if __name__ == "__main__":
    main()
