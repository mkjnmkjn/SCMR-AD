#!/usr/bin/env python3
"""Run the complete six-point BBMA experiment from MVTec 3D-AD raw files."""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "release/tools"
SRC = ROOT / "release/src"
sys.path[:0] = [str(SRC), str(TOOLS)]
os.environ.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
                  PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")

from beta_scoring import MAIN_BETAS, validate_beta_grid
from beta_protocol import (CATEGORIES, SIZES, SCHEMA, PROTOCOL, tag, enforce, commit, restore,
                           freeze_all, raw_inventory)
from scmr_ad import capture, runtime
from scmr_ad.prediction import object_sha, validate_prediction
from scmr_ad.util import check, sha, write_json, write_csv


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "hub-dir", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda:0", choices=("cuda:0",))
    p.add_argument("--betas", nargs="+", default=MAIN_BETAS,
                   help="Exactly 0.00 0.05 0.10 0.15 0.20 0.24, in this order")
    p.add_argument("--host-mount", type=Path, help="Optional additional filesystem for space checks")
    p.add_argument("--resume", action="store_true", help="Validate and continue this run")
    a = p.parse_args(argv)
    a.betas = validate_beta_grid(a.betas)
    a.dataset_root = a.dataset_root.expanduser().resolve(strict=True)
    a.hub_dir = a.hub_dir.expanduser().resolve(strict=True)
    if a.host_mount:
        a.host_mount = a.host_mount.expanduser().resolve(strict=True)
    check(not a.output.expanduser().is_symlink(), "Symlink output root")
    a.output = a.output.expanduser().resolve()
    for p in (a.dataset_root, a.hub_dir, ROOT):
        check(not a.output.is_relative_to(p) and not p.is_relative_to(a.output),
              "Output must be separate from data, Hub and source directories")
    return a


def configuration(a):
    import torch
    from scmr_ad.deployment.provenance import verify_scoring_source
    from scmr_ad.evaluation.native import evaluation_code_signature
    verify_scoring_source()
    torch.set_num_threads(2)
    check(torch.cuda.is_available(), "The frozen capture profile requires CUDA")
    code = runtime.package_signature()
    files = [ROOT / "run.py", TOOLS / "run_beta_sensitivity.py", *sorted(TOOLS.glob("beta_*.py"))]
    ext = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    hub = capture._validate_hub(a.hub_dir)
    hub_repo = Path(hub["repo"])
    hub["python_tree_sha256"] = object_sha({
        p.relative_to(hub_repo).as_posix(): sha(p) for p in sorted(hub_repo.rglob("*.py"))})
    return dict(schema=SCHEMA, dataset_root=str(a.dataset_root), hub=hub, protocol=PROTOCOL,
                method="CIR", betas=[tag(b) for b in a.betas], category_sizes=SIZES, shot=1,
                seed=42, sample_seed=0, selection="First-K/000.png", support_angles=[0, 90, 180, 270],
                model="dinov2_vitb14", block=9, rgb_size=448, geometry_size=560, grid=32,
                dilation=1, connectivity=8, calibration_folds=4, ratio=.02, device=a.device,
                gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                packages=runtime.package_versions(), thread_counts=dict(omp=4, mkl=4, openblas=1, torch=2),
                source=code, tools=ext, evaluation=evaluation_code_signature())


def ensure_output(a):
    out = a.output
    if out.exists() and any(out.iterdir()):
        check(a.resume, "Output exists. Use --resume or select a new directory.")
        check((out / "run.json").is_file() or
              all(p.name in {".run.lock", "tmp"} or p.name.startswith(".run.json-")
                  for p in out.iterdir()), "Unowned output directory")
    out.mkdir(parents=True, exist_ok=True)
    for p in [out / ".run.lock", out / "tmp", out / "run.json", out / "default",
              out / "levels", out / "inputs", out / "attempts"]:
        check(not p.is_symlink(), f"Unsafe path: {p}")


class Progress:
    def __init__(self, out, resume):
        self.out = out
        self.attempt = uuid.uuid4().hex
        self.counts = {name: 0 for name in ("default_new", "default_verified", "prediction_frozen",
                                            "reuse_prediction", "evaluation_complete", "reuse_evaluation")}
        self.start = time.monotonic()
        self.category = None
        self.done = 0
        self.new_cases = 0
        self.note("start", command=shlex.join([sys.executable, "-B", *sys.argv]), resume=resume)

    def note(self, stage, **details):
        if stage in self.counts:
            self.counts[stage] += 1
        elapsed = time.monotonic() - self.start
        eta = None
        if self.new_cases:
            eta = round(elapsed / self.new_cases * (len(CATEGORIES) - self.done), 1)
        event = dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(), attempt=self.attempt,
                     category=self.category, stage=stage, counts=self.counts.copy(),
                     verified_categories=self.done, verified_cells=self.done*6,
                     elapsed_s=round(elapsed, 2), eta_s=eta, **details)
        line = json.dumps(event, ensure_ascii=False, allow_nan=False)
        with (self.out / "progress.jsonl").open("a", encoding="utf-8") as log:
            log.write(line + "\n")
            log.flush()
            os.fsync(log.fileno())
        write_json(self.out / "progress.json", event)
        print(line, flush=True)
        if stage in ("finished", "interrupted", "failed"):
            write_json(self.out / "attempts" / (self.attempt + ".json"), event)


def default_case(a, category, cfg, inv, progress):
    """Run the original program, including its own evaluation and receipt checks."""
    dest = a.output / "default" / category
    d = dest / "cases" / f"{category}_k1_seed42"
    done = d / "case_summary.json"
    before = done.exists()
    cmd = [sys.executable, "-B", str(ROOT / "run.py"), "--dataset", "mvtec3d",
           "--dataset-root", str(a.dataset_root), "--hub-dir", str(a.hub_dir),
           "--categories", category, "--shots", "1", "--seed", "42", "--device", a.device,
           "--keep-intermediates", "--output", str(dest)]
    if a.host_mount:
        cmd.extend(["--host-mount", str(a.host_mount)])

    def launch(resume):
        command = cmd + (["--resume"] if resume else [])
        progress.note("default_resume" if resume else "capture_default", command=shlex.join(command),
                      log=str(d / "run.log"))
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONNOUSERSITE"] = "1"
        with (a.output / "default.log").open("a", encoding="utf-8") as log:
            log.write(shlex.join(command) + "\n")
            log.flush()
            subprocess.run(command, cwd=ROOT, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)

    if not before:
        launch(dest.exists() and any(dest.iterdir()))
        progress.note("default_new")
    summary = runtime.read_json(dest / "summary.json")
    check(summary["status"] == "PASS" and summary["metric_rows"] == 4
          and summary["completed_cases"] == 1, "Original run failed")
    if category == "bagel" and not (dest / "resume_verified.json").exists():
        bound = {n: sha(d / n) for n in ("prediction_receipt.json", "evaluation_receipt.json",
                                          "capture_receipt.json", "predictions.npz", "metrics.csv")}
        log = d / "run.log"
        offset = log.stat().st_size
        launch(True)
        with log.open("rb") as f:
            f.seek(offset)
            tail = f.read().decode("utf-8")
        check("[REUSE PREDICTION]" in tail and "[REUSE EVALUATION]" in tail
              and all(sha(d / n) == h for n, h in bound.items()), "Default resume failed")
        write_json(dest / "resume_verified.json", {"status": "PASS", "unchanged": bound})
    case = runtime.read_json(done)
    metadata = runtime.read_json(dest / "run_metadata.json")
    check(case["status"] == "PASS" and case["category"] == category
          and case["input_signature"] == inv["stat_signature"]
          and case["signature"] == metadata["signature"] == runtime.object_hash(metadata["configuration"])
          and metadata["configuration"]["package_sha256"] == cfg["source"]["sha256"]
          and metadata["configuration"]["dataset_root"] == str(a.dataset_root)
          and metadata["configuration"]["hub_dir"] == str(a.hub_dir)
          and metadata["configuration"]["device"] == a.device, "Default run identity mismatch")
    check(case["prediction_receipt_sha256"] == sha(d / "prediction_receipt.json")
          and case["evaluation_receipt_sha256"] == sha(d / "evaluation_receipt.json"),
          "Default receipts changed")
    imports = runtime.read_json(d / "runtime_imports.json")
    check(imports and all(Path(p).resolve().is_relative_to(SRC) for p in imports.values()),
          "Unexpected project imports")
    cap = runtime.read_json(d / "capture_receipt.json")
    paths = capture.capture_paths(d, category, 1)
    check(cap["status"] == "CAPTURE_COMPLETE" and cap["identity"]["category"] == category
          and cap["identity"]["shot"] == 1 and cap["identity"]["seed"] == 42
          and cap["outputs"]["query_images"] == SIZES[category]
          and cap["import_provenance"]["status"] == "PASS"
          and all(cap[k] == v for k, v in paths.items())
          and sha(Path(cap["capture_manifest_copy"])) == cap["outputs"]["capture_manifest_sha256"],
          "Capture identity, manifest, provenance or count mismatch")
    prediction = validate_prediction(d, category, 1)
    check(all(prediction["inputs"][k]["path"] == cap[k] and
              prediction["inputs"][k]["sha256"] == cap["outputs"][k + "_sha256"]
              for k in ("bundle", "capture_manifest")), "Wrong capture paths or content")
    if (d / "cleanup.json").exists():
        check((a.output / "levels" / category / "complete.json").is_file()
              and runtime.read_json(d / "cleanup.json")["status"] == "COMPLETE",
              "Required raw capture missing or cleanup incomplete")
    else:
        check(capture._validate_outputs(paths, cap["identity"]) == cap["outputs"],
              "Invalid raw capture")
    progress.note("default_verified", reused=before, n_queries=SIZES[category])
    return d, cap, prediction["input_signature"]


def process(a, cfg, signature, category, progress):
    from beta_evaluation import evaluate, compare_default, paper
    progress.category = category
    folder = a.output / "levels" / category
    check(not folder.is_symlink() and not (a.output / "default" / category).is_symlink(),
          "Unexpected category symlink")
    is_new = not (folder / "complete.json").exists()
    free = runtime.disk_free_gb(a.output, a.host_mount)
    progress.note("input_digest", free_gib=round(free, 2))
    check(not is_new or free >= 8, "Need at least 8 GiB free to start another case")
    inventory = raw_inventory(a.dataset_root, category)
    enforce(a.output / "inputs" / (category + ".json"), inventory)
    default, cap, input_sig = default_case(a, category, cfg, inventory, progress)
    binding = dict(run=signature, category=category, raw_sha256=inventory["sha256"],
                   capture_sha256=sha(default / "capture_receipt.json"), inputs=input_sig)
    progress.note("support_and_calibration")
    plan, frozen = freeze_all(folder, binding, cap, inventory, progress.note)
    gc.collect()
    progress.note("all_predictions_frozen")
    measured = evaluate(folder, binding, a.dataset_root, frozen, plan, progress.note)
    paper.validate_evaluation(default, a.dataset_root, category, 1)
    parity = compare_default(default, category, plan, frozen, measured)
    write_json(folder / "parity.json", parity)
    check(parity["status"] == "PASS" and parity["F10_equal"] and parity["F20_equal"],
          f"Default parity failed; see {folder / 'parity.json'}")
    check(runtime.dataset_inventory(a.dataset_root, category, 1)["sha256"]
          == inventory["stat_signature"], "Inputs changed while running")
    images, capacities = [], []
    for k, arrays in frozen.items():
        meta = plan["plans"][k]
        capacities.append(dict(category=category, shot=1, seed=42, n_images=len(plan["query_ids"]),
                               **{**meta, "beta": k}, M_over_N=plan["M_over_N"],
                               geometry_sha256=plan["geometry_sha256"],
                               calibration_sha256=plan["calibration_sha256"]))
        for i, uid in enumerate(plan["query_ids"]):
            images.append(dict(beta=k, category=category, image_id=uid,
                               support_id=inventory["support_id"],
                               CIR_score=float(arrays["image_scores"][i]),
                               UMR_score=float(arrays["umr_image_scores"][i])))
    result = dict(status="PASS", metrics=measured, parity=parity,
                  receipts={k: sha(folder / k / "evaluation.json") for k in frozen})
    marker = folder / "complete.json"
    if marker.exists():
        check(restore(marker, binding) == result, "Category summary changed")
    else:
        commit(marker, binding, result)
    progress.done += 1
    progress.new_cases += int(is_new)
    progress.note("category_verified", n=plan["N_core"], m=plan["M_ring"])
    return inventory, measured, capacities, images, parity


def run(a):
    from beta_evaluation import publish_tables
    ensure_output(a)
    out = a.output
    with runtime.run_lock(out):
        tmp = out / "tmp"
        tmp.mkdir(exist_ok=True)
        os.environ["TMPDIR"] = str(tmp)
        cfg = configuration(a)
        signature = object_sha(cfg)
        enforce(out / "run.json", {"signature": signature, "config": cfg})
        progress = Progress(out, a.resume)
        rows, capacities, images, inventories, comparisons = [], [], [], {}, {}
        try:
            for c in CATEGORIES:
                inv, measured, capacity, pairs, parity = process(a, cfg, signature, c, progress)
                inventories[c], comparisons[c] = inv, parity
                rows.extend(measured)
                capacities.extend(capacity)
                images.extend(pairs)
                write_csv(out / "partial_by_category.csv", rows)
                gc.collect()
            check(signature == object_sha(configuration(a)), "Configuration changed during the run")
            progress.category = None
            progress.note("aggregate")
            write_json(out / "imports.json", runtime._project_imports())
            result = publish_tables(out, ROOT, rows, capacities, images, inventories, comparisons)
            result["run_signature"] = signature
            write_json(out / "summary.json", result)
            progress.note("finished", summary=result)
        except BaseException as exc:
            progress.note("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                          error=repr(exc), traceback=traceback.format_exc())
            raise


def interrupt(signum, frame):
    raise KeyboardInterrupt(f"Received signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    run(arguments())

