#!/usr/bin/env python3
"""Unified one-command SCMR-AD runner for MVTec 3D-AD and Eyecandies."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parent
RELEASE = ROOT / "release"
SRC = RELEASE / "src"
sys.path.insert(0, str(SRC))


def build_parser():
    p = argparse.ArgumentParser(
        description="Run the frozen SCMR-AD First-K benchmark from a raw public dataset."
    )
    p.add_argument("--dataset", required=True, choices=("mvtec3d", "eyecandies"))
    p.add_argument("--dataset-root", required=True, type=Path)
    default_hub = Path(os.environ.get("SCMR_AD_HUB_DIR") or (Path(os.environ.get("TORCH_HOME", str(Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "torch"))) / "hub"))
    p.add_argument("--hub-dir", type=Path, default=default_hub,
                   help="Local Torch Hub directory (defaults to the PyTorch cache hub/)")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--categories", nargs="+", default=["all"])
    p.add_argument("--shots", nargs="+", type=int, choices=(1, 2, 4), default=[1, 2, 4])
    p.add_argument("--seed", type=int, choices=(42,), default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--min-free-gb", type=float, default=8.0)
    p.add_argument("--batch-id", default=None, help="Stable Eyecandies run ID; required when resuming")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--keep-intermediates", action="store_true", help="Retain generated intermediates for research/debugging")
    p.add_argument("--export-online-state", action="store_true", help="MVTec-3D: save support-only deployment state for online.py")
    p.add_argument("--preflight-only", action="store_true", help="Eyecandies only; materialize and preflight, do not capture")
    p.add_argument("--host-mount", type=Path, default=None, help="Optional host mount for MVTec free-space checks")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    dataset_root = args.dataset_root.expanduser().resolve()
    hub_dir = args.hub_dir.expanduser().resolve()
    if not dataset_root.is_dir():
        raise SystemExit(f"Dataset root does not exist: {dataset_root}")
    if not hub_dir.is_dir():
        raise SystemExit(f"Torch Hub directory does not exist: {hub_dir}")
    if len(set(args.shots)) != len(args.shots) or not args.shots:
        raise SystemExit("--shots must contain unique values from 1, 2, 4")
    if args.torch_threads < 1 or args.min_free_gb < 2:
        raise SystemExit("Invalid --torch-threads or --min-free-gb")

    # The explicit Hub directory is distinct from TORCH_HOME (which appends /hub).
    os.environ["SCMR_AD_HUB_DIR"] = str(hub_dir)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")

    if args.dataset == "mvtec3d":
        if args.preflight_only or args.batch_id:
            raise SystemExit("--preflight-only and --batch-id are Eyecandies-only options")
        from scmr_ad.runtime import main as mvtec_main
        output = args.output.expanduser().resolve() if args.output else (
            RELEASE / "experiments/mvtec3d_runs" /
            (datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
        )
        argv2 = [
            "--dataset-root", str(dataset_root), "--hub-dir", str(hub_dir),
            "--output", str(output), "--categories", *args.categories,
            "--shots", *map(str, args.shots), "--seed", str(args.seed),
            "--device", args.device, "--torch-threads", str(args.torch_threads),
            "--min-free-gb", str(args.min_free_gb),
        ]
        if args.host_mount:
            argv2 += ["--host-mount", str(args.host_mount.expanduser().resolve())]
        if args.resume:
            argv2.append("--resume")
        if args.keep_intermediates:
            argv2.append("--keep-intermediates")
        if args.export_online_state:
            argv2.append("--export-online-state")
        print("[SCMR-AD] dataset=mvtec3d", flush=True)
        print("[SCMR-AD] output=", output, flush=True)
        return int(mvtec_main(argv2))

    if args.host_mount or args.export_online_state:
        raise SystemExit("--host-mount and --export-online-state are MVTec-3D-only options")
    sys.path.insert(0, str(RELEASE / "tools"))
    from run_eyecandies_from_raw import main as eyecandies_main
    argv2 = [
        "--dataset-root", str(dataset_root), "--hub-dir", str(hub_dir),
        "--categories", *args.categories, "--shots", *map(str, args.shots),
        "--seed", str(args.seed), "--device", args.device,
        "--torch-threads", str(args.torch_threads), "--min-free-gb", str(args.min_free_gb),
    ]
    if args.output:
        argv2 += ["--output", str(args.output.expanduser().resolve())]
    if args.batch_id:
        argv2 += ["--batch-id", args.batch_id]
    if args.resume:
        argv2.append("--resume")
    if args.keep_intermediates:
        argv2.append("--keep-intermediates")
    if args.preflight_only:
        argv2.append("--preflight-only")
    print("[SCMR-AD] dataset=eyecandies", flush=True)
    return int(eyecandies_main(argv2))


if __name__ == "__main__":
    raise SystemExit(main())
