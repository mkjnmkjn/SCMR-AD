"""Check capture provenance and recompute all RC5 MVTec and beta metrics from frozen predictions and original GT.
This script only reads the experiment outputs. All reports are separate.
"""

from pathlib import Path
import argparse, gc, hashlib, json, sys, tempfile, time
import numpy as np, torch
from compare_results import SIZES, FIELDS, BETA, sha, load, save, require

repo = Path.cwd().resolve()
sys.path.insert(0, str(repo / "release/src"))
from scmr_ad import runtime
from scmr_ad.evaluation import paper224 as paper
from scmr_ad.prediction import validate_prediction, load_predictions, METHOD_NAMES
from scmr_ad.core import MAP_KEYS, METHODS


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write(p, j):
    p.write_text(json.dumps(j, indent=2, allow_nan=False) + "\n", encoding="utf8")


def encoded(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def case_check(d, data, c, k, ids, n, original):
    """Validate provenance, input identities and support-only state for a finished case."""
    rec = read(d / "case_summary.json")
    require(
        rec["status"] == "PASS" and rec["category"] == c and rec["shot"] == k and rec["seed"] == 42,
        "Case identity",
    )
    require(
        sha(d / "prediction_receipt.json") == rec["prediction_receipt_sha256"]
        and sha(d / "evaluation_receipt.json") == rec["evaluation_receipt_sha256"],
        "Receipts",
    )
    require(
        runtime.dataset_inventory(data, c, k)["sha256"] == rec["input_signature"], "Input signature"
    )
    cap = read(d / "capture_receipt.json")
    require(
        cap["status"] == "CAPTURE_COMPLETE"
        and cap["identity"]["category"] == c
        and cap["identity"]["shot"] == k,
        "Capture identity",
    )
    import_record = cap["import_provenance"]
    require(
        import_record["observed_in_capture_process"]
        and import_record["status"] == "PASS"
        and not import_record["legacy_imports"],
        "Module origin",
    )
    observed = read(d / "runtime_imports.json")
    src = (repo / "release/src").resolve()
    require(
        all(Path(p).resolve().is_relative_to(src) for p in observed.values()),
        "External project module",
    )
    meta = read(d / "capture_manifest.json")
    require(
        sha(d / "capture_manifest.json") == cap["outputs"]["capture_manifest_sha256"],
        "Capture manifest",
    )
    source = Path(cap["receipt_dir"]) / "runtime_receipt.json"
    require(sha(source) == cap["outputs"]["runtime_receipt_sha256"], "Raw runtime hash")
    r = read(source)
    calls = dict(query_rgb=n, query_geometry=n, support_geometry=k * 4, support_rgb=k * 4)
    require(
        r["capture_calls"] == r["expected_capture_calls"] == meta["calls"] == calls, "Capture calls"
    )
    require(
        r["status"] == "PASS_STRICT_K_FEATURE_CAPTURE"
        and r["support_files"] == [f"{i:03d}.png" for i in range(k)],
        "First-K",
    )
    require(
        all(
            r[x] is False
            for x in (
                "legacy_geometry_cache_base_used",
                "legacy_bundle_builder_used",
                "test_gt_used_for_fit",
                "test_labels_used_for_fit",
            )
        ),
        "Fit provenance",
    )
    require(
        r["rgb_data_runtime"]["cache_stats"]["hits"] == 0
        and not r["rgb_data_runtime"]["legacy_rgb_cache_used"],
        "Historical RGB cache",
    )
    for branch in ("rgb", "geometry"):
        support = [
            (v["source_id"], v["angle"]) for v in meta["support_records"] if v["branch"] == branch
        ]
        target = {(f"{c}/train/good/{i:03d}.png", a) for i in range(k) for a in [0, 90, 180, 270]}
        require(len(support) == 4 * k and set(support) == target, "Support view identity")
        query = [v["image_id"] for v in meta["query_records"] if v["branch"] == branch]
        require(len(query) == len(set(query)) == n and set(query) == set(ids), "Query pairing")
    pred = read(d / "prediction_receipt.json")
    require(
        all(
            pred[x] is False
            for x in (
                "test_labels_used_in_inference",
                "test_gt_used_in_inference",
                "historical_scores_or_maps_used_in_inference",
            )
        ),
        "Inference inputs",
    )
    require(
        read(d / "evaluation_receipt.json")["gt_read_after_prediction_frozen"] is True, "GT gating"
    )
    count = 0
    if original:
        state = d / "online_state"
        sm = read(state / "manifest.json")
        require(
            sm["support_files"] == r["support_files"]
            and not sm["test_data_used_for_state"]
            and sm["backbone"]["one_based_block"] == 9,
            "Support-only state",
        )
        require(
            all(sha(state / x) == m["sha256"] for x, m in sm["files"].items()),
            "Online state digest",
        )
        details = sm["bank_details"]
        count = details["total_rows"]
        require(
            details["new_boundary_rows"] == int(round(count * 0.2))
            and details["old_common_rows"] + details["new_boundary_rows"] == count,
            "Default beta",
        )
        clean = read(d / "cleanup.json")
        require(
            clean["status"] == "COMPLETE"
            and len(clean["removed_paths"]) == 2
            and all(not (d / x).exists() for x in clean["removed_paths"]),
            "Cleanup",
        )
    return dict(
        category=c,
        shot=k,
        queries=n,
        support=k,
        support_views=k * 4,
        raw_rgb_hits=0,
        recovered_after_capture=cap["recovered_after_capture"],
        project_modules=len(observed),
        legacy_imports=0,
        fit_uses_test_labels=False,
        scoring_uses_gt=False,
        archive_used_for_prediction=False,
        state_rows=count if original else "",
        raw_capture_seconds=r["elapsed_seconds"],
        fingerprint=sha(d / "capture_receipt.json"),
        bundle_sha256=cap["outputs"]["bundle_sha256"],
        bundle_bytes=cap["outputs"]["bundle_bytes"],
        prediction_sha256=sha(d / "predictions.npz"),
        image_scores_sha256=sha(d / "image_scores.csv"),
    )


def check_pairwise(labels, scores, metric):
    # Every anomalous-normal pair is weighted equally with half credit for ties.
    truth = np.asarray(labels).astype(bool)
    s = np.asarray(scores, dtype=np.float64)
    t = s[truth, None] - s[~truth][None, :]
    value = 100 * (np.count_nonzero(t > 0) + 0.5 * np.count_nonzero(t == 0)) / t.size
    require(abs(metric - value) < 1e-10, "Image AUROC inconsistent with score pairs")
    return value


def evaluate(c, k, m, be, reference, pixels, scores, masks, labels, helpers):
    metrics = paper.evaluate_map_224(paper.resize_predictions_224(pixels), masks, labels, helpers)
    metrics["I_AUROC_pct"] = float(paper.roc_auc_score(labels, scores) * 100.0)
    pair = check_pairwise(labels, scores, metrics["I_AUROC_pct"])
    maxerr = max(abs(metrics[f] - float(reference[f])) for f in FIELDS)
    require(all(np.isfinite(metrics[f]) for f in FIELDS), "Nonfinite metric")
    return dict(
        category=c,
        shot=k,
        stage=m,
        beta=be,
        images=len(labels),
        max_abs_pp=maxerr,
        pairwise_iauc=pair,
        **{f: metrics[f] for f in FIELDS},
        score_digest=encoded(scores),
        map_digest=encoded(pixels),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--mvtec", type=Path, required=True)
    parser.add_argument("--beta6", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--completed-only",
        action="store_true",
        help="Check currently complete MVTec cases only. Does not issue a full PASS.",
    )
    args = parser.parse_args()
    data = args.dataset_root.resolve(strict=True)
    mv = args.mvtec.resolve(strict=True)
    beta = args.beta6.resolve(strict=True) if args.beta6 else None
    a = args.out.resolve()
    prefix = "beta6" if beta else "mvtec3d"
    require(
        not a.is_relative_to(repo)
        and not a.is_relative_to(mv)
        and not a.is_relative_to(data)
        and (not beta or not a.is_relative_to(beta)),
        "Separate audit directory required",
    )
    a.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    start = time.monotonic()
    records = []
    provenance = []
    pair_rows = []
    identities = {}
    if beta:
        require(
            not args.completed_only and read(beta / "summary.json")["status"] == "PASS",
            "Beta run incomplete",
        )
        tab = load(beta / "metrics_by_category.csv")
        ref = {(r["category"], r["beta"]): r for r in tab}
        require(len(ref) == len(tab) == 60, "Missing beta rows")
        images = load(beta / "image_predictions.csv")
        image_map = {(r["category"], r["beta"], r["image_id"]): r for r in images}
        require(len(images) == len(image_map) == 7182, "Paired prediction inventory")
    else:
        if not args.completed_only:
            require(read(mv / "summary.json")["status"] == "PASS", "MVTec run incomplete")
        tab = load(mv / "metrics_all.csv")
        ref = {(r["category"], int(r["shot"]), r["method"]): r for r in tab}
        require(
            len(tab) == len(ref) and (len(tab) == 120 or args.completed_only), "Missing MVTec rows"
        )
    with tempfile.TemporaryDirectory(prefix="raw-evaluator-") as temp:
        funcs, _ = paper.official_modules(Path(temp), include_file_api=False)
        for c, n in SIZES.items():
            for k in (1,) if beta else (1, 2, 4):
                case_id = f"{c}_k{k}_seed42"
                d = (beta / "default" / c if beta else mv) / "cases" / case_id
                if args.completed_only and (c, k, "CIR") not in ref:
                    continue
                paper.validate_evaluation(d, data, c, k)
                maps, ids, scores = load_predictions(d, c, k)
                require(len(ids) == len(set(ids)) == n, "Query count")
                require(
                    np.array_equal(maps[MAP_KEYS[METHODS[2]]], maps[MAP_KEYS[METHODS[3]]]),
                    "Shared UMR and CIR maps",
                )
                require(
                    set(ids) == identities.setdefault(c, set(ids)),
                    "Query identity across support sizes",
                )
                provenance.append(case_check(d, data, c, k, ids, n, not beta))
                _, native, meta, y = paper.gt_native(data, c, ids)
                paper._validate_gt_inventory(data, c, meta, ids)
                require(meta == read(d / "gt_native_inventory.json"), "GT identity")
                masks = paper.resize_masks_224(native)
                del native
                if beta:
                    require(
                        meta == read(beta / "levels" / c / "gt.json")["payload"], "Beta GT changed"
                    )
                    other = mv / "cases" / case_id
                    validate_prediction(other, c, k)
                    other_maps, other_ids, other_scores = load_predictions(other, c, k)
                    imlookup = {u: i for i, u in enumerate(other_ids)}
                    require(set(imlookup) == set(ids), "Independent capture queries")
                    idx = [imlookup[u] for u in ids]
                    require(
                        all(np.array_equal(scores[x], other_scores[x][idx]) for x in METHODS),
                        "Independent capture scores",
                    )
                    require(
                        all(
                            np.array_equal(maps[x], other_maps[x][idx])
                            for x in maps
                            if x != "image_ids"
                        ),
                        "Independent capture maps and masks",
                    )
                    for be in BETA:
                        f = beta / "levels" / c / be
                        approval = read(f / "frozen.json")
                        require(
                            approval["payload"]["file_sha256"] == sha(f / "prediction.npz")
                            and approval["binding"]["beta"] == be,
                            "Beta receipt binding",
                        )
                        with np.load(f / "prediction.npz", allow_pickle=False) as z:
                            require(
                                z["image_ids"].tolist() == ids
                                and np.array_equal(z["valid_masks"], maps["valid_masks"])
                                and np.array_equal(z["common_masks"], maps["common_masks"]),
                                "Mask identity",
                            )
                            cir, umr, pixels = (
                                z["image_scores"],
                                z["umr_image_scores"],
                                z["pixel_maps"],
                            )
                            if be == "0.20":
                                require(
                                    np.array_equal(cir, scores[METHODS[3]])
                                    and np.array_equal(umr, scores[METHODS[2]])
                                    and np.array_equal(pixels, maps[MAP_KEYS[METHODS[3]]]),
                                    "Default predictions",
                                )
                            for j, uid in enumerate(ids):
                                row = image_map[c, be, uid]
                                require(
                                    float(row["CIR_score"]) == cir[j]
                                    and float(row["UMR_score"]) == umr[j],
                                    "Image scores",
                                )
                                pair_rows.append(
                                    dict(
                                        category=c, beta=be, image_id=uid, sha256=encoded(pixels[j])
                                    )
                                )
                            records.append(
                                evaluate(c, k, "CIR", be, ref[c, be], pixels, cir, masks, y, funcs)
                            )
                else:
                    for method in METHODS:
                        stage = METHOD_NAMES[method]
                        records.append(
                            evaluate(
                                c,
                                k,
                                stage,
                                "",
                                ref[c, k, stage],
                                maps[MAP_KEYS[method]],
                                scores[method],
                                masks,
                                y,
                                funcs,
                            )
                        )
                print(
                    case_id,
                    "rows",
                    len(records),
                    "max_abs_pp",
                    max(r["max_abs_pp"] for r in records),
                    flush=True,
                )
                paper._validate_gt_inventory(data, c, meta, ids)
                gc.collect()
    require(
        records and (args.completed_only or len(records) == (60 if beta else 120)), "Incomplete"
    )
    save(a / f"{prefix}_rerated.csv", records)
    save(a / f"{prefix}_provenance.csv", provenance)
    if beta:
        save(a / "beta6_map_fingerprints.csv", pair_rows)
    error = max(r["max_abs_pp"] for r in records)
    report = dict(
        status=(
            "PARTIAL" if args.completed_only else ("PASS" if error == 0 else "REVIEW_DIFFERENCES")
        ),
        stage=prefix,
        captures=len(provenance),
        metric_rows=len(records),
        checked_metric_values=6 * len(records),
        max_abs_pp=error,
        unique_test_images=sum(len(u) for u in identities.values()),
        raw_rgb_cache_hits=sum(r["raw_rgb_hits"] for r in provenance),
        image_pairs=sum(r["images"] for r in records),
        source=runtime.package_signature()["sha256"],
        with_fresh_capture_crosscheck=bool(beta),
        elapsed_seconds=time.monotonic() - start,
    )
    write(a / f"{prefix}_reeval.json", report)
    print(report)
    require(error == 0, "Investigate deviations")


if __name__ == "__main__":
    main()
