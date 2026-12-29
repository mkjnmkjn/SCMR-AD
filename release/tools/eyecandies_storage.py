"""Conservative cleanup of completed, owned Eyecandies cases only.

Keep the paired bundle, all JSON/CSV manifests, predictions and evaluation
outputs. Remove only regenerable raw feature shards, caches and M3DM derived
geometry payloads. A durable plan is committed before any unlink. No model use.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile

SCHEMA = "SCMR_EYECANDIES_COMPACT_STORAGE_V1"
CATEGORIES = ("CandyCane", "ChocolateCookie", "ChocolatePraline", "Confetto",
              "GummyBear", "HazelnutTruffle", "LicoriceSandwich", "Lollipop",
              "Marshmallow", "PeppermintCandy")
HEX = re.compile(r"[0-9a-f]{64}")
PRED_OUTPUTS = ("predictions.npz", "image_scores.csv", "scoring_details.json")
EVAL_OUTPUTS = ("metrics.json", "metrics.csv", "metric_checks.json", "input_audit.json", "protocol_snapshot.json")
PAYLOAD_DIRS = {
    "raw/support": {".npz", ".npy"},
    "raw/query": {".npz", ".npy"},
    "cache": {".npz", ".npy"},
    "derived/m3dm_xyz": {".tiff", ".tif"},
    "derived/m3dm_masks": {".png"},
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def plain(path, directory=False):
    path = Path(path)
    require(path.is_absolute() and path.resolve(strict=True) == path,
            f"Noncanonical or symlink path: {path}")
    st = path.lstat()
    require(stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode),
            f"Unexpected filesystem entry: {path}")
    return st


def fingerprint(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_nlink]


def sha(path):
    before = fingerprint(plain(path))
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    require(fingerprint(plain(path)) == before, f"File changed while hashing: {path}")
    return h.hexdigest()


def read(path):
    plain(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_write(path, value):
    plain(path.parent, True)
    require(not path.is_symlink(), f"Symlink receipt: {path}")
    fd, name = tempfile.mkstemp(prefix=".storage-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, indent=2, ensure_ascii=False, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
        # Flush the directory entry before permitting the first unlink.
        fd2 = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd2)
        finally:
            os.close(fd2)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def eligible(relative):
    p = Path(relative)
    if p.is_absolute() or ".." in p.parts or p.as_posix() != relative:
        return False
    return any(p.is_relative_to(base) and p != Path(base) and p.suffix.lower() in suffixes
               for base, suffixes in PAYLOAD_DIRS.items())


def inventory(case):
    dev = plain(case, True).st_dev
    rows = []
    for base, suffixes in PAYLOAD_DIRS.items():
        start = case / base
        if not start.exists() and not start.is_symlink():
            continue
        require(plain(start, True).st_dev == dev and not os.path.ismount(start),
                f"Mount boundary: {start}")
        for root, dirs, files in os.walk(start, followlinks=False):
            root = Path(root)
            dirs.sort(); files.sort()
            for name in dirs[:]:
                p = root / name
                if p.is_symlink() or os.path.ismount(p) or p.lstat().st_dev != dev:
                    dirs.remove(name)
            for name in files:
                p = root / name
                if p.suffix.lower() not in suffixes or p.is_symlink():
                    continue
                st = plain(p)
                if st.st_dev != dev or st.st_nlink != 1:
                    continue
                relative = p.relative_to(case).as_posix()
                require(eligible(relative), f"Unexpected cleanup path: {relative}")
                rows.append({"path": relative, "fingerprint": fingerprint(st),
                             "allocated_bytes": st.st_blocks * 512})
    require(len({r["path"] for r in rows}) == len(rows), "Duplicate cleanup targets")
    return rows


def verify_record(path, records):
    matches = [r for r in records if r.get("path") == str(path)]
    require(len(matches) == 1, f"Missing/duplicate receipt binding: {path}")
    r = matches[0]
    require(plain(path).st_size == r["bytes"] and sha(path) == r["sha256"],
            f"Receipt hash mismatch: {path}")
    return r["sha256"]


def verify_completed(release, case, scoring, evaluation, category, shot):
    for p in (release, case, scoring, evaluation):
        plain(p, True)
    require(category in CATEGORIES and shot in (1, 2, 4), "Unsupported identity")
    require(case.parent == release / "experiments/eyecandies_main/cases"
            and case.name.startswith(f"{category}_k{shot}_seed42_oss_")
            and scoring.parent == case and scoring.name.startswith("scoring_v1_")
            and evaluation.parent == scoring and evaluation.name.startswith("evaluation_v1_"),
            "Cleanup is restricted to an owned open-source case layout")
    cap_path = case / "reports/runtime_receipt.json"
    cap = read(cap_path)
    cap_status = read(case / "reports/status.json")
    require(cap.get("status") == cap_status.get("status") == "PASS_EYECANDIES_FEATURE_CAPTURE"
            and cap.get("category") == category and cap.get("shot") == shot
            and cap.get("seed") == 42 and cap.get("query_count") == 50,
            "Capture is not complete or its identity differs")
    bundle = case / "bundles/paired_features.npz"
    require(sha(bundle) == cap.get("bundle_sha256") == cap_status.get("bundle_sha256"), "Bundle hash mismatch")
    capture_manifest = case / "raw/capture_manifest.json"
    geometry_manifest = case / "derived/m3dm_geometry_manifest.json"
    require(sha(capture_manifest) == cap.get("capture_manifest_sha256"), "Capture manifest hash mismatch")
    require(sha(geometry_manifest) == cap.get("m3dm_geometry_manifest_sha256"), "Geometry manifest hash mismatch")
    pr_path = scoring / "prediction_receipt.json"
    er_path = evaluation / "evaluation_receipt.json"
    pr, er = read(pr_path), read(er_path)
    expected_id = {"dataset": "eyecandies", "category": category, "shot": shot, "seed": 42,
                   "rgb_view": 4, "support_files": [f"{i:03d}.png" for i in range(shot)]}
    require(pr.get("status") == "PREDICTION_FROZEN" and er.get("status") == "PASS_EYECANDIES_EVALUATION"
            and read(scoring / "status.json").get("status") == "PASS_EYECANDIES_SCORING"
            and read(evaluation / "status.json").get("status") == "PASS_EYECANDIES_EVALUATION"
            and pr.get("identity") == er.get("identity") == expected_id
            and pr.get("query_count") == er.get("query_count") == 50
            and er.get("evaluation_performed") is True,
            "Prediction/evaluation not committed or identity mismatch")
    require(pr.get("umr_cir_pixel_maps_identical") is True and er.get("umr_cir_pixel_metrics_identical") is True,
            "UMR/CIR verification missing")
    require(pr.get("test_labels_used_in_scoring") is False and pr.get("test_gt_used_in_scoring") is False,
            "Missing scoring provenance")
    verify_record(bundle, pr["inputs"])
    verify_record(capture_manifest, pr["inputs"])
    verify_record(cap_path, pr["inputs"])
    for name in PRED_OUTPUTS:
        verify_record(scoring / name, pr["outputs"])
        verify_record(scoring / name, er["inputs"])
    for name in ("prediction_receipt.json", "evaluation_input_receipt.json", "evaluation_inputs.npz"):
        verify_record(scoring / name, er["inputs"])
    for name in EVAL_OUTPUTS:
        verify_record(evaluation / name, er["outputs"])
    metrics = read(evaluation / "metrics.json")
    require(metrics.get("identity") == expected_id and len(metrics.get("rows", [])) == 4
            and {r.get("stage") for r in metrics["rows"]} == {"IDR", "BBMA", "UMR", "CIR"},
            "Missing four evaluation rows")
    return {"case": case.name, "category": category, "shot": shot, "seed": 42,
            "capture_receipt_sha256": sha(cap_path), "bundle_sha256": sha(bundle),
            "capture_manifest_sha256": sha(capture_manifest), "geometry_manifest_sha256": sha(geometry_manifest),
            "prediction_receipt_sha256": sha(pr_path), "evaluation_receipt_sha256": sha(er_path),
            "predictions_sha256": sha(scoring / "predictions.npz"), "metrics_sha256": sha(evaluation / "metrics.json")}


def compact_case(release, case, scoring, evaluation, category, shot, apply=True, expected=None):
    release, case, scoring, evaluation = map(Path, (release, case, scoring, evaluation))
    binding = verify_completed(release, case, scoring, evaluation, category, shot)
    if expected is not None:
        for key in ("bundle_sha256", "predictions_sha256", "metrics_sha256"):
            require(binding[key] == expected[key], f"Batch summary binding differs: {key}")
    receipt = case / "compact_storage_receipt.json"
    require(not receipt.is_symlink(), "Cleanup receipt must not be a symlink")
    if receipt.exists():
        plan = read(receipt)
        require(plan.get("schema") == SCHEMA and plan.get("binding") == binding
                and plan.get("status") in ("IN_PROGRESS", "COMPLETE"), "Previous cleanup receipt mismatch")
        rows = plan["planned"]
    else:
        rows = inventory(case)
        plan = {"schema": SCHEMA, "status": "IN_PROGRESS", "binding": binding,
                "planned": rows, "retained_bundle": True, "retained_manifests": True}
    require(len({r["path"] for r in rows}) == len(rows), "Duplicate plan entries")
    present = []
    # Validate the entire plan before any deletion. Missing entries after a
    # committed plan are expected after interrupted cleanup. Changed files fail.
    for r in rows:
        rel = r["path"]
        require(eligible(rel), f"Cleanup path outside allowlist: {rel}")
        p = case / rel
        require(not p.is_symlink(), f"Symlink cleanup target: {p}")
        if p.exists():
            st = plain(p)
            require(st.st_nlink == 1 and st.st_dev == plain(case, True).st_dev
                    and fingerprint(st) == r["fingerprint"], f"Cleanup candidate changed: {p}")
            present.append(r)
        else:
            require(receipt.is_file(), f"Candidate disappeared before plan commit: {p}")
    report = {"status": "PREVIEW", "candidate_files": len(present),
              "candidate_allocated_bytes": sum(r["allocated_bytes"] for r in present),
              "retained_bundle": True, "receipt": str(receipt)}
    if not apply:
        return report
    atomic_write(receipt, plan)
    for r in present:
        p = case / r["path"]
        st = plain(p)
        require(fingerprint(st) == r["fingerprint"] and st.st_nlink == 1, f"Candidate changed before unlink: {p}")
        p.unlink()
    require(verify_completed(release, case, scoring, evaluation, category, shot) == binding,
            "Retained output bindings changed during cleanup")
    plan["status"] = "COMPLETE"
    plan["removed_files"] = len(rows)
    plan["removed_allocated_bytes"] = sum(r["allocated_bytes"] for r in rows)
    atomic_write(receipt, plan)
    report.update(status="COMPLETE", removed_files=len(rows), removed_allocated_bytes=plan["removed_allocated_bytes"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--batch-summary", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Remove verified generated payloads; default is preview")
    args = parser.parse_args(argv)
    release = args.release_root.expanduser().resolve(strict=True)
    summary_path = args.batch_summary.expanduser().resolve(strict=True)
    summary = read(summary_path)
    require(summary.get("status") == "PASS" and summary.get("dataset") == "eyecandies"
            and summary.get("seed") == 42, "A completed Eyecandies batch is required")
    entries = summary["entries"]
    keys = {(e["category"], e["shot"]) for e in entries}
    require(len(entries) == len(keys) == summary["case_count"]
            and keys == {(c, k) for c in summary["categories"] for k in summary["shots"]}
            and all(e.get("status") == "PASS" for e in entries), "Incomplete batch summary")
    results = []
    for e in entries:
        result = compact_case(release, Path(e["capture_case"]), Path(e["scoring_dir"]), Path(e["evaluation_dir"]),
                              e["category"], e["shot"], args.apply, e)
        results.append(result)
        print(f"[{result['status']}] {e['category']} K{e['shot']} | "
              f"{result['candidate_files']} files | {result['candidate_allocated_bytes']/2**30:.3f} GiB", flush=True)
    print(json.dumps({"status": "PASS_COMPACT_COMPLETED_BATCH" if args.apply else "PASS_COMPACT_PREVIEW",
                      "cases": len(results), "candidate_allocated_gib": sum(r["candidate_allocated_bytes"] for r in results)/2**30,
                      "inference_executed": False, "bundle_retained": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
