#!/usr/bin/env python3
"""Start the fixed six-level study, including recovery of an interrupted default summary."""
from pathlib import Path
import os
import shlex
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "release/tools"))
import run_beta_sensitivity as driver
from scmr_ad import runtime
from scmr_ad.util import check, sha


def pending_parent(out, category):
    """A committed worker may outlive a parent interrupted during aggregation."""
    parent = out / "default" / category
    case = parent / "cases" / f"{category}_k1_seed42"
    for path in (parent, parent / "cases", case, case / "case_summary.json", parent / "summary.json"):
        check(not path.is_symlink(), f"Unexpected link in default output: {path}")
    if not (case / "case_summary.json").is_file():
        return False
    prior = runtime.read_json(parent / "summary.json")
    check(prior.get("schema") == runtime.RUN_SCHEMA and prior.get("seed") == 42
          and prior.get("requested_cases") == [{"category": category, "shot": 1}],
          "Default summary belongs to a different run")
    if prior.get("status") == "PASS":
        return False
    check(prior.get("status") in ("RUNNING", "INTERRUPTED", "FAILED"), "Unknown parent status")
    return True


def finish_default(args, category):
    """Let the original run.py validate and finish its own transaction."""
    out = args.output
    dest = out / "default" / category
    case = dest / "cases" / f"{category}_k1_seed42"
    record = runtime.read_json(case / "case_summary.json")
    inventory = driver.raw_inventory(args.dataset_root, category)
    check(runtime.read_json(out / "inputs" / (category + ".json")) == inventory,
          "Original RGB/XYZ inventory changed")
    check(record.get("status") == "PASS" and record.get("category") == category
          and record.get("shot") == 1 and record.get("seed") == 42
          and record.get("input_signature") == inventory["stat_signature"]
          and record.get("signature") == runtime.read_json(dest / "run_metadata.json")["signature"],
          "Worker identity mismatch")
    # A missing or damaged result must never turn this recovery into a new inference.
    protected = ("capture_receipt.json", "prediction_receipt.json", "evaluation_receipt.json",
                 "predictions.npz", "image_scores.csv", "metrics.csv")
    for file in [*(case / x for x in protected), case / "run.log", dest / ".run.lock",
                 dest / "review", dest / "run_metadata.json", out / "default.log"]:
        check(not file.is_symlink(), f"Unexpected recovery link: {file}")
    before = {x: sha(case / x) for x in protected}
    for key in ("prediction_receipt", "evaluation_receipt"):
        check(before[key + ".json"] == record[key + "_sha256"], "Unverified worker receipt")
    cmd = [sys.executable, "-B", str(ROOT / "run.py"), "--dataset", "mvtec3d",
           "--dataset-root", str(args.dataset_root), "--hub-dir", str(args.hub_dir),
           "--categories", category, "--shots", "1", "--seed", "42", "--device", args.device,
           "--keep-intermediates", "--output", str(dest), "--resume"]
    if args.host_mount:
        cmd.extend(("--host-mount", str(args.host_mount)))
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    with (out / "default.log").open("a", encoding="utf-8") as log:
        print("[FINISH DEFAULT SUMMARY]", shlex.join(cmd), file=log, flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    check(runtime.read_json(dest / "summary.json")["status"] == "PASS"
          and all(sha(case / x) == digest for x, digest in before.items()),
          "Existing results changed during parent recovery")
    print("[REUSED COMPLETED DEFAULT]", category, flush=True)


def recover(args):
    if not args.resume or not (args.output / "run.json").is_file():
        return
    driver.ensure_output(args)
    with runtime.run_lock(args.output):
        pending = [c for c in driver.CATEGORIES if pending_parent(args.output, c)]
        if pending:
            cfg = driver.configuration(args)
            bound = runtime.read_json(args.output / "run.json")
            check(bound == {"config": cfg, "signature": driver.object_sha(cfg)},
                  "Run signature mismatch before parent recovery")
            for category in pending:
                finish_default(args, category)


def main():
    signal.signal(signal.SIGTERM, driver.interrupt)
    args = driver.arguments()
    status = runtime.read_json(ROOT / "docs/release/RELEASE_STATUS.json")
    check(status["recovery_launcher_sha256"] == sha(Path(__file__))
          and all(sha(ROOT / key) == digest for key, digest in status["beta_tools_and_run_py"].items()),
          "Release launcher or measured driver changed")
    recover(args)
    driver.run(args)


if __name__ == "__main__":
    main()

