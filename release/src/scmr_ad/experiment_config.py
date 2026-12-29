"""Strict JSON experiment configuration loader."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


SCHEMA = "SCMR_EXPERIMENT_CONFIG_V1"
CATEGORIES = (
    "bagel", "cable_gland", "carrot", "cookie", "dowel",
    "foam", "peach", "potato", "rope", "tire",
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_experiment_config(config_path):
    config_path = Path(config_path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    release_root = config_path.parents[2]
    cfg = json.loads(config_path.read_text(encoding="utf-8"))

    if cfg.get("schema") != SCHEMA:
        raise ValueError("Unsupported experiment config schema")

    required = {"schema", "experiment", "dataset", "frontend",
                "sampling", "runtime", "output"}
    if set(cfg) != required:
        raise ValueError(
            f"Top-level keys must be exactly {sorted(required)}"
        )

    experiment = cfg["experiment"]
    dataset = cfg["dataset"]
    frontend = cfg["frontend"]
    sampling = cfg["sampling"]
    runtime = cfg["runtime"]
    output_cfg = cfg["output"]

    if experiment.get("name") != output_cfg.get("run_name"):
        raise ValueError("experiment.name and output.run_name must match")

    if dataset.get("name") != "mvtec3d":
        raise ValueError(
            "This runner currently supports only the validated mvtec3d "
            "execution path"
        )

    protocol = Path(experiment["protocol_config"])
    if not protocol.is_absolute():
        protocol = release_root / protocol
    protocol = protocol.resolve()

    if not protocol.is_file():
        raise FileNotFoundError(f"Protocol config missing: {protocol}")

    protocol_obj = json.loads(protocol.read_text(encoding="utf-8"))
    if protocol_obj.get("schema") != "SCMR_AD_VALIDATED_PROTOCOL_V1":
        raise ValueError("Unexpected validated protocol schema")
    if protocol_obj.get("dataset") != "mvtec3d":
        raise ValueError("Protocol dataset mismatch")

    if sampling.get("protocol") != "first_k":
        raise ValueError("Only validated first_k sampling is supported")

    categories = sampling.get("categories")
    if categories == ["all"]:
        categories = ["all"]
    elif (
        not isinstance(categories, list)
        or not categories
        or len(set(categories)) != len(categories)
        or any(x not in CATEGORIES for x in categories)
    ):
        raise ValueError("Invalid category list")

    shots = sampling.get("shots")
    if (
        not isinstance(shots, list)
        or not shots
        or len(set(shots)) != len(shots)
        or any(type(x) is not int or x not in (1, 2, 4) for x in shots)
    ):
        raise ValueError("Shots must be unique values from [1, 2, 4]")

    seeds = sampling.get("seeds")
    if seeds != [42]:
        raise ValueError(
            "This release currently supports First-K seed 42 only"
        )

    def existing_dir(value, label):
        p = Path(value).expanduser()
        if not p.is_absolute():
            p = release_root / p
        p = p.resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"{label} directory missing: {p}")
        return p

    dataset_root = existing_dir(dataset["root"], "Dataset")
    hub_dir = existing_dir(frontend["hub_dir"], "Torch Hub")

    device = runtime.get("device", "cuda:0")
    if not isinstance(device, str) or not device:
        raise ValueError("runtime.device must be a nonempty string")

    threads = runtime.get("torch_threads", 2)
    min_free = runtime.get("min_free_gb", 8)

    if type(threads) is not int or threads < 1:
        raise ValueError("torch_threads must be a positive integer")

    if type(min_free) not in (int, float) or min_free < 2:
        raise ValueError("min_free_gb must be at least 2")

    if type(runtime.get("resume")) is not bool:
        raise ValueError("runtime.resume must be boolean")

    if type(runtime.get("keep_intermediates")) is not bool:
        raise ValueError("runtime.keep_intermediates must be boolean")

    output_root = Path(output_cfg["root"]).expanduser()
    if not output_root.is_absolute():
        output_root = release_root / output_root
    output_root = output_root.resolve()

    run_name = output_cfg["run_name"]
    if (
        not isinstance(run_name, str)
        or not run_name
        or run_name in (".", "..")
        or "/" in run_name
        or "\\" in run_name
    ):
        raise ValueError("Invalid output run_name")

    output = output_root / run_name

    normalized = {
        "config": cfg,
        "protocol_sha256": _sha(protocol),
        "config_sha256": _sha(config_path),
    }
    digest = hashlib.sha256(
        json.dumps(
            normalized, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()

    argv = [
        "--dataset-root", str(dataset_root),
        "--hub-dir", str(hub_dir),
        "--output", str(output),
        "--categories", *categories,
        "--shots", *map(str, shots),
        "--seed", "42",
        "--device", device,
        "--min-free-gb", str(min_free),
        "--torch-threads", str(threads),
        "--experiment-name", run_name,
        "--experiment-config-sha256", digest,
    ]

    host_mount = runtime.get("host_mount")
    if host_mount:
        host = Path(host_mount).expanduser()
        if not host.is_absolute():
            host = release_root / host
        argv.extend(["--host-mount", str(host.resolve())])

    if runtime["resume"]:
        argv.append("--resume")
    if runtime["keep_intermediates"]:
        argv.append("--keep-intermediates")

    return argv
