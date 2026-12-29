#!/usr/bin/env python3
"""Run the complete Eyecandies First-K SCMR-AD pipeline from the raw dataset.

Pipeline: image_4/XYZ materialization -> M3DM geometry capture -> frozen
IDR/BBMA/UMR/CIR scoring -> native 512x512 CFM99 evaluation -> aggregation.
All per-case outputs are new and owned by this run. Existing successful
materialized views may be reused after their manifests and source hashes validate.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback
import uuid
import zipfile

RELEASE = Path(__file__).resolve().parents[1]
SRC = RELEASE / "src"
CATEGORIES = (
    "CandyCane", "ChocolateCookie", "ChocolatePraline", "Confetto",
    "GummyBear", "HazelnutTruffle", "LicoriceSandwich", "Lollipop",
    "Marshmallow", "PeppermintCandy",
)
SHOTS = (1, 2, 4)
STAGES = ("IDR", "BBMA", "UMR", "CIR")
METRICS = ("I_AUROC_pct", "P_AUROC_pct", "AUPRO_30_pct", "AUPRO_10_pct", "AUPRO_05_pct", "AUPRO_01_pct")
GIB = 1024 ** 3


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None):
    if not rows:
        raise RuntimeError(f"Refusing to write an empty CSV: {path}")
    fields = fields or list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def source_signature() -> dict:
    files = {}
    for folder in (RELEASE / "src/scmr_ad", RELEASE / "src/scmr_ad_frontend", RELEASE / "src/mmvad"):
        require(folder.is_dir(), f"Missing source package: {folder}")
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                files[path.relative_to(RELEASE).as_posix()] = sha(path)
    for path in sorted((RELEASE / "configs/eyecandies").glob("*.json")):
        files[path.relative_to(RELEASE).as_posix()] = sha(path)
    for rel in (
        "tools/run_eyecandies_from_raw.py",
        "tools/eyecandies_storage.py",
        "tools/materialize_eyecandies_minimal.py",
        "tools/capture_eyecandies_v1.py",
        "tools/capture_eyecandies_m3dm_v1.py",
        "tools/score_eyecandies_v1.py",
        "tools/evaluate_eyecandies_v1.py",
    ):
        path = RELEASE / rel
        require(path.is_file(), f"Missing pipeline entry: {path}")
        files[rel] = sha(path)
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"sha256": digest, "files": files}


# Only the exact rc4 runner is eligible for this orchestration-only upgrade.
LEGACY_RESUME_RUNNER_SHA256 = "e8b594e3d81323c9a4e41382b0c17e95f845e7903fdc41eec988e771b84e199f"
RUNNER_REL = "tools/run_eyecandies_from_raw.py"


def compatible_resume_signature(previous, current):
    """Preserve the original receipt; accept only the known runner-only change."""
    if previous == current:
        return True
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return False
    a, b = previous.get("files"), current.get("files")
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    for signature, files in ((previous, a), (current, b)):
        digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        if signature.get("sha256") != digest:
            return False
    return (a.get(RUNNER_REL) == LEGACY_RESUME_RUNNER_SHA256
            and RUNNER_REL in b
            and {k: v for k, v in a.items() if k != RUNNER_REL}
                == {k: v for k, v in b.items() if k != RUNNER_REL})


def run_logged(name: str, command: list[str], env: dict, log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("RUN", name, " ".join(command), flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=RELEASE, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            code = proc.wait()
    require(code == 0, f"Stage {name} failed with exit code {code}; see {log_path}")
    return {"name": name, "command": command, "returncode": code,
            "log": str(log_path), "log_sha256": sha(log_path)}


def check_disk(path: Path, minimum_gb: float):
    free = shutil.disk_usage(path).free / GIB
    require(free >= minimum_gb,
            f"Insufficient free disk space at {path}: {free:.2f} GiB < {minimum_gb:.2f} GiB")
    return free


def prepare_category(category: str, dataset_root: Path, env: dict, log_dir: Path, min_free_gb: float):
    from scmr_ad_frontend.eyecandies.capture_contract_v1 import validate_inputs

    view = RELEASE / "experiments/eyecandies_main/views" / f"{category}_image4_k4_v1"
    manifest = RELEASE / "experiments/eyecandies_main/reports" / f"{category}_image4_k4_xyz_manifest.json"
    if not view.exists():
        check_disk(RELEASE, min_free_gb)
        command = [sys.executable, "-B", str(RELEASE / "tools/materialize_eyecandies_minimal.py"),
                   "--category", category, "--dataset-root", str(dataset_root),
                   "--output-name", f"{category}_image4_k4_v1"]
        run_logged(f"{category}_materialize", command, env, log_dir / f"{category}_materialize.log")
    require(view.is_dir() and manifest.is_file(), f"Materialized view/manifest missing for {category}")
    # This frozen contract checks First-K IDs, image_4 symlinks, all 50 queries,
    # XYZ shape/dtype, source hashes and category configuration.
    checked = validate_inputs(RELEASE, category, 1, dataset_root)
    require(checked["inventory_count"] == 54 and checked["support_files"] == ["000.png"],
            f"Unexpected materialized view inventory for {category}")
    return {"category": category, "view": str(view), "manifest": str(manifest),
            "manifest_sha256": sha(manifest), "query_count": 50, "max_support_count": 4}


def case_paths(category: str, shot: int, capture_run_id: str, score_run_id: str, eval_run_id: str):
    case = RELEASE / "experiments/eyecandies_main/cases" / f"{category}_k{shot}_seed42_{capture_run_id}"
    scoring = case / f"scoring_v1_{score_run_id}"
    evaluation = scoring / f"evaluation_v1_{eval_run_id}"
    return case, scoring, evaluation


def validate_case_result(category: str, shot: int, case: Path, scoring: Path, evaluation: Path):
    capture_status = read_json(case / "reports/status.json")
    capture_receipt = read_json(case / "reports/runtime_receipt.json")
    require(capture_status.get("status") == capture_receipt.get("status") == "PASS_EYECANDIES_FEATURE_CAPTURE",
            f"Eyecandies feature capture is not complete: {case}")
    require(capture_receipt.get("category") == category and capture_receipt.get("shot") == shot
            and capture_receipt.get("seed") == 42 and capture_receipt.get("query_count") == 50,
            f"Capture identity/count mismatch: {case}")
    bundle = case / "bundles/paired_features.npz"
    bundle_sha = sha(bundle)
    require(bundle_sha == capture_receipt.get("bundle_sha256"), f"Capture bundle hash mismatch: {bundle}")

    score_status = read_json(scoring / "status.json")
    prediction = read_json(scoring / "prediction_receipt.json")
    require(score_status.get("status") == "PASS_EYECANDIES_SCORING"
            and prediction.get("status") == "PREDICTION_FROZEN", f"Scoring incomplete: {scoring}")
    require(prediction.get("identity", {}).get("category") == category
            and prediction.get("identity", {}).get("shot") == shot
            and prediction.get("identity", {}).get("seed") == 42
            and prediction.get("query_count") == 50, f"Scoring identity mismatch: {scoring}")
    predictions = scoring / "predictions.npz"
    pred_sha = sha(predictions)

    evaluation_status = read_json(evaluation / "status.json")
    evaluation_receipt = read_json(evaluation / "evaluation_receipt.json")
    metrics_path = evaluation / "metrics.json"
    metrics = read_json(metrics_path)
    require(evaluation_status.get("status") == evaluation_receipt.get("status") == "PASS_EYECANDIES_EVALUATION",
            f"Evaluation incomplete: {evaluation}")
    identity = metrics.get("identity", {})
    require(identity.get("dataset") == "eyecandies" and identity.get("category") == category
            and identity.get("shot") == shot and identity.get("seed") == 42
            and identity.get("rgb_view") == 4, f"Metrics identity mismatch: {metrics_path}")
    rows = metrics.get("rows", [])
    require(len(rows) == 4 and {row.get("stage") for row in rows} == set(STAGES),
            f"Expected four metric rows in {metrics_path}")
    for row in rows:
        require(row.get("dataset") == "eyecandies" and row.get("category") == category
                and int(row.get("shot", -1)) == shot and int(row.get("seed", -1)) == 42,
                f"Metric row identity mismatch: {metrics_path}")
        for key in METRICS:
            value = float(row[key])
            require(0.0 <= value <= 100.0, f"Metric outside [0,100]: {metrics_path}/{key}")
    return {
        "dataset": "eyecandies", "category": category, "shot": shot, "seed": 42,
        "rgb_view": 4, "status": "PASS", "capture_case": str(case),
        "bundle_sha256": bundle_sha, "scoring_dir": str(scoring),
        "predictions_sha256": pred_sha, "evaluation_dir": str(evaluation),
        "metrics_file": str(metrics_path), "metrics_sha256": sha(metrics_path),
        "rows": rows,
    }


def run_case(category, shot, batch_id, dataset_root, env, batch_dir, device, threads,
             min_free_gb, resume, keep_intermediates=False):
    capture_run_id = f"oss_{batch_id}_{category}_k{shot}"
    score_run_id = f"oss_{batch_id}_{category}_k{shot}_score"
    eval_run_id = f"oss_{batch_id}_{category}_k{shot}_eval"
    case, scoring, evaluation = case_paths(category, shot, capture_run_id, score_run_id, eval_run_id)
    logs = batch_dir / "logs"
    events = []

    if case.exists():
        require(resume, f"Case already exists; use --resume with the same --batch-id or choose a new batch: {case}")
        require((case / "reports/status.json").is_file(), f"Existing partial capture needs manual review: {case}")
    else:
        check_disk(RELEASE, min_free_gb)
        cmd = [sys.executable, "-B", str(RELEASE / "tools/capture_eyecandies_m3dm_v1.py"),
               "--category", category, "--shot", str(shot), "--device", device,
               "--raw-root", str(dataset_root), "--run-id", capture_run_id,
               "--torch-threads", str(threads)]
        events.append(run_logged(f"{category}_k{shot}_capture", cmd, env,
                                 logs / f"{category}_k{shot}_capture.log"))

    require((case / "bundles/paired_features.npz").is_file(), f"Capture bundle missing: {case}")
    bundle_sha = sha(case / "bundles/paired_features.npz")
    if scoring.exists():
        require(resume and (scoring / "status.json").is_file(),
                f"Existing partial scoring needs manual review: {scoring}")
    else:
        check_disk(RELEASE, min_free_gb)
        cmd = [sys.executable, "-B", str(RELEASE / "tools/score_eyecandies_v1.py"),
               "--case", str(case), "--expected-bundle-sha256", bundle_sha,
               "--run-id", score_run_id, "--torch-threads", str(threads)]
        events.append(run_logged(f"{category}_k{shot}_score", cmd, env,
                                 logs / f"{category}_k{shot}_score.log"))

    require((scoring / "predictions.npz").is_file(), f"Frozen predictions missing: {scoring}")
    pred_sha = sha(scoring / "predictions.npz")
    if evaluation.exists():
        require(resume and (evaluation / "status.json").is_file(),
                f"Existing partial evaluation needs manual review: {evaluation}")
    else:
        check_disk(RELEASE, min_free_gb)
        cmd = [sys.executable, "-B", str(RELEASE / "tools/evaluate_eyecandies_v1.py"),
               "--scoring-dir", str(scoring), "--release-root", str(RELEASE),
               "--expected-predictions-sha256", pred_sha, "--run-id", eval_run_id,
               "--torch-threads", str(threads)]
        events.append(run_logged(f"{category}_k{shot}_evaluate", cmd, env,
                                 logs / f"{category}_k{shot}_evaluate.log"))

    result = validate_case_result(category, shot, case, scoring, evaluation)
    result["stages_run"] = events
    if keep_intermediates:
        result["cleanup"] = {"status": "KEPT_BY_REQUEST"}
    else:
        from eyecandies_storage import compact_case
        result["cleanup"] = compact_case(RELEASE, case, scoring, evaluation, category, shot, expected=result)
    print(f"[PASS] Eyecandies {category} K{shot} | {result['cleanup']['status']}", flush=True)
    return result


def aggregate(batch_dir: Path, entries: list[dict], categories: list[str], shots: list[int]):
    rows = [row for entry in entries for row in entry["rows"]]
    require(len(rows) == len(categories) * len(shots) * 4,
            f"Metric row count mismatch: got {len(rows)}")
    write_csv(batch_dir / "metrics_all.csv", rows)
    macro = []
    for shot in shots:
        for stage in STAGES:
            selected = [r for r in rows if int(r["shot"]) == shot and r["stage"] == stage]
            require(len(selected) == len(categories), f"Missing category rows for K{shot}/{stage}")
            row = {"dataset": "eyecandies", "shot": shot, "stage": stage,
                   "categories": len(categories), "aggregation": "category_macro_arithmetic_mean"}
            for metric in METRICS:
                row[metric] = sum(float(r[metric]) for r in selected) / len(selected)
            macro.append(row)
    write_csv(batch_dir / "macro_by_shot_stage.csv", macro)
    return macro


def run(args):
    dataset_root = Path(args.dataset_root).expanduser().resolve(strict=True)
    hub_dir = Path(args.hub_dir).expanduser().resolve(strict=True)
    require(dataset_root.is_dir() and hub_dir.is_dir(), "Dataset root and DINOv2 Hub directory must exist")
    require(args.seed == 42, "This frozen Eyecandies release supports seed=42 only")
    require(args.device.startswith("cuda"), "Eyecandies M3DM capture requires CUDA")
    require(args.torch_threads >= 1 and args.min_free_gb >= 4, "Invalid thread/disk settings")
    categories = list(CATEGORIES) if args.categories == ["all"] else args.categories
    require(categories and len(categories) == len(set(categories)) and set(categories) <= set(CATEGORIES),
            "Invalid Eyecandies category selection")
    shots = args.shots
    require(shots and len(shots) == len(set(shots)) and set(shots) <= set(SHOTS), "Invalid shot selection")

    batch_id = args.batch_id or (dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8])
    require(re.fullmatch(r"[A-Za-z0-9_]{1,48}", batch_id) is not None, "Invalid batch ID")
    batch_dir = Path(args.output).expanduser().resolve() if args.output else (
        RELEASE / "experiments/eyecandies_main/batches" / f"opensource_{batch_id}"
    )
    batch_dir.parent.mkdir(parents=True, exist_ok=True)
    owner = {
        "schema": "SCMR_EYECANDIES_OPEN_SOURCE_RUN_V1", "batch_id": batch_id,
        "dataset_root": str(dataset_root), "hub_dir": str(hub_dir),
        "categories": categories, "shots": shots, "seed": args.seed,
        "device": args.device, "torch_threads": args.torch_threads,
        "min_free_gb": args.min_free_gb,
        "capture_backend": "CUDA_FP64_M3DM_NORMAL_ALIGN_BLOCK9",
        "keep_intermediates": args.keep_intermediates,
    }
    if batch_dir.exists():
        require(args.resume and (batch_dir / "OWNER.json").is_file(),
                f"Output exists; use --resume with same --batch-id or select a new output: {batch_dir}")
        require(read_json(batch_dir / "OWNER.json") == owner, "Resume configuration differs from OWNER.json")
    else:
        require(not args.resume, "--resume requires an existing batch directory")
        batch_dir.mkdir(parents=True, exist_ok=False)
        write_json(batch_dir / "OWNER.json", owner)

    src_signature = source_signature()
    sig_path = batch_dir / "source_signature.json"
    if sig_path.exists():
        previous_signature = read_json(sig_path)
        require(previous_signature == src_signature or
                (args.resume and compatible_resume_signature(previous_signature, src_signature)),
                "Source code changed since batch start")
        if previous_signature != src_signature:
            write_json(batch_dir / "resume_source_compatibility.json", {
                "status": "PASS_KNOWN_RUNNER_ONLY_UPGRADE",
                "original": previous_signature["sha256"],
                "current": src_signature["sha256"],
                "changed_files": [RUNNER_REL],
                "original_signature_preserved": True,
            })
            print("PASS_COMPATIBLE_RESUME_SOURCE_SIGNATURE", flush=True)
    else:
        write_json(sig_path, src_signature)

    env = os.environ.copy()
    env["SCMR_AD_HUB_DIR"] = str(hub_dir)
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    print("BATCH_ID:", batch_id, flush=True)
    print("BATCH_DIR:", batch_dir, flush=True)
    print("DATASET_ROOT:", dataset_root, flush=True)
    print("CATEGORIES:", categories, "SHOTS:", shots, flush=True)

    # Stage 1: materialize or authenticate every category before any GPU capture.
    prepared = []
    for category in categories:
        check_disk(RELEASE, args.min_free_gb)
        prepared.append(prepare_category(category, dataset_root, env, batch_dir / "logs", args.min_free_gb))
    write_json(batch_dir / "preparation.json", {"status": "PASS", "categories": prepared})

    # Stage 2: preflight all requested capture cases before starting the first model run.
    preflight_rows = []
    for category in categories:
        for shot in shots:
            run_id = f"oss_{batch_id}_{category}_k{shot}"
            case, _, _ = case_paths(category, shot, run_id, run_id + "_score", run_id + "_eval")
            # Capture preflight deliberately rejects an existing case. On resume,
            # authenticate completed capture receipts instead of invoking it.
            # run_case still validates every frozen result and cleanup binding.
            if case.exists() or case.is_symlink():
                require(args.resume and case.is_dir() and not case.is_symlink()
                        and case.resolve() == case,
                        f"Existing case is not a resumable owned directory: {case}")
                cap = read_json(case / "reports/runtime_receipt.json")
                status = read_json(case / "reports/status.json")
                bundle = case / "bundles/paired_features.npz"
                require(cap.get("status") == status.get("status") == "PASS_EYECANDIES_FEATURE_CAPTURE"
                        and cap.get("category") == category and cap.get("shot") == shot
                        and cap.get("seed") == 42 and cap.get("query_count") == 50
                        and bundle.is_file()
                        and sha(bundle) == cap.get("bundle_sha256") == status.get("bundle_sha256"),
                        f"Existing capture is incomplete or inconsistent: {case}")
                preflight_rows.append({"category": category, "shot": shot,
                                       "status": "PASS_EXISTING_CAPTURE", "case": str(case),
                                       "bundle_sha256": cap["bundle_sha256"],
                                       "capture_preflight_executed": False})
                print(f"[RESUME] {category} K{shot} | verified existing capture", flush=True)
                continue
            cmd = [sys.executable, "-B", str(RELEASE / "tools/capture_eyecandies_m3dm_v1.py"),
                   "--category", category, "--shot", str(shot), "--device", args.device,
                   "--raw-root", str(dataset_root), "--run-id", run_id,
                   "--torch-threads", str(args.torch_threads), "--preflight-only"]
            preflight_rows.append(run_logged(f"{category}_k{shot}_capture_preflight", cmd, env,
                                             batch_dir / "logs" / f"{category}_k{shot}_preflight.log"))
    write_json(batch_dir / "preflight.json", {"status": "PASS", "cases": len(preflight_rows),
                                               "events": preflight_rows})
    if args.preflight_only:
        print("PASS_EYECANDIES_ALL_CASES_PREFLIGHT_ONLY_STOP_BEFORE_CAPTURE", flush=True)
        return 0

    entries = []
    try:
        for category in categories:
            for shot in shots:
                entries.append(run_case(category, shot, batch_id, dataset_root, env, batch_dir,
                                        args.device, args.torch_threads, args.min_free_gb, args.resume,
                                        args.keep_intermediates))
                write_json(batch_dir / "progress.json", {
                    "status": "RUNNING", "completed_cases": len(entries),
                    "requested_cases": len(categories) * len(shots),
                    "completed": [{"category": x["category"], "shot": x["shot"]} for x in entries],
                })
        macro = aggregate(batch_dir, entries, categories, shots)
        summary = {
            "schema": "SCMR_EYECANDIES_OPEN_SOURCE_RUN_V1", "status": "PASS",
            "dataset": "eyecandies", "dataset_root": str(dataset_root),
            "categories": categories, "shots": shots, "seed": 42,
            "case_count": len(entries), "metric_rows": len(entries) * 4,
            "query_images_per_case": 50, "entries": entries,
            "macro_by_shot_stage": macro,
            "initialization_and_normal_memory_build_are_not_online_latency_metrics": True,
        }
        write_json(batch_dir / "summary.json", summary)
        print("PASS_EYECANDIES_OPEN_SOURCE_RUN", len(entries), "cases", flush=True)
        print("SUMMARY:", batch_dir / "summary.json", flush=True)
        print("METRICS:", batch_dir / "metrics_all.csv", flush=True)
        return 0
    except BaseException as exc:
        write_json(batch_dir / "failure.json", {
            "status": "FAILED", "error": repr(exc), "traceback": traceback.format_exc(),
            "completed_cases": [{"category": x["category"], "shot": x["shot"]} for x in entries],
        })
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--hub-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--categories", nargs="+", default=["all"])
    parser.add_argument("--shots", nargs="+", type=int, choices=(1, 2, 4), default=[1, 2, 4])
    parser.add_argument("--seed", type=int, choices=(42,), default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--min-free-gb", type=float, default=8.0)
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep-intermediates", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except Exception as exc:
        print(f"[EYECANDIES RUN ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
