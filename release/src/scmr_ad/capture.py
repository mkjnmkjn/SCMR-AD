"""Standalone capture with resumable, case-owned output and explicit resources.

Each case is run in its own process by the public runner. Historical code,
migration reports, rollback files, and previous experiment outputs are not inputs.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import uuid
import zipfile

CATEGORIES = (
    "bagel", "cable_gland", "carrot", "cookie", "dowel",
    "foam", "peach", "potato", "rope", "tire",
)
SHOTS = (1, 2, 4)
RUN_ID = "release"
OWNER_SCHEMA = "SCMR_AD_CAPTURE_SCRATCH_V1"
RECEIPT_SCHEMA = "SCMR_AD_CAPTURE_RECEIPT_V1"
DINO_SHA256 = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"
HUB_SHA256 = {
    "hubconf.py": "e32569c4167116247796c0e58f470c826eca4e21e9fb90c569ce22a8845fc8fb",
    "dinov2/models/vision_transformer.py": "7799a260f2d7d0fe197331d08502fb8c542f9b7424723650f6a39b64fa2639ea",
    "dinov2/hub/backbones.py": "11c3b7e3da2a843ba5953191e8fc2027b37490313dfb315c0d4ad1a0ea31d27d",
    "dinov2/hub/utils.py": "c0533919016531b320bf9aef7cd7001249bc8ef8957cdb29246c15b67d5abdf8",
}


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_json(path: Path, payload) -> None:
    _atomic_bytes(path, (json.dumps(payload, indent=2, ensure_ascii=False) + chr(10)).encode("utf-8"))


def _frontend_root() -> Path:
    return Path(__file__).resolve().parents[1] / "scmr_ad_frontend"


def _recipe_sha256() -> str:
    """Bind resumable captures to the packaged implementation and small resources."""
    package = _frontend_root()
    rows = {"scmr_ad/capture.py": _sha(Path(__file__).resolve())}
    for path in sorted(package.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".json"}:
            rows["scmr_ad_frontend/" + path.relative_to(package).as_posix()] = _sha(path)
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()


def capture_paths(case_dir: Path, category: str, shot: int) -> dict[str, str]:
    """Return deterministic case paths without importing GPU libraries."""
    case_dir = Path(case_dir).expanduser().resolve()
    scratch = case_dir / "scratch"
    stem = f"phase11d_frontend_{category}_{RUN_ID}"
    results = scratch / "results" / stem
    raw = results / "raw_capture" / f"k{shot}"
    return {
        "bundle": str(results / "bundles" / f"{category}_seed42_k{shot}.npz"),
        "capture_manifest": str(raw / "capture_manifest.json"),
        "capture_manifest_copy": str(case_dir / "capture_manifest.json"),
        "receipt_dir": str(scratch / "reports" / stem / f"k{shot}"),
        "capture_root": str(scratch),
        "raw_capture_dir": str(raw),
        "cache_dir": str(results / "cache" / f"k{shot}"),
        "provenance": str(scratch / "capture_provenance.json"),
    }


def _validate_hub(hub: Path) -> dict:
    repo = hub / "facebookresearch_dinov2_main"
    checkpoint = hub / "checkpoints" / "dinov2_vitb14_pretrain.pth"
    for relative, expected in HUB_SHA256.items():
        path = repo / relative
        _require(path.is_file() and _sha(path) == expected,
                 "DINOv2 Hub source differs from the frozen profile: " + str(path))
    _require(checkpoint.is_file() and _sha(checkpoint) == DINO_SHA256,
             "Missing or different DINOv2 checkpoint: " + str(checkpoint))
    return {"repo": str(repo), "checkpoint": str(checkpoint),
            "checkpoint_sha256": DINO_SHA256, "hub_source_hashes": dict(HUB_SHA256)}


@contextmanager
def _local_hub(hub: Path):
    """Use the explicit local Hub and prohibit implicit network model downloads."""
    import torch
    repo = (hub / "facebookresearch_dinov2_main").resolve()
    checkpoint = (hub / "checkpoints" / "dinov2_vitb14_pretrain.pth").resolve()
    previous_dir = torch.hub.get_dir()
    original_load = torch.hub.load
    original_state_load = torch.hub.load_state_dict_from_url

    def local_load(repo_or_dir, model, *args, **kwargs):
        _require(kwargs.get("source") == "local"
                 and Path(repo_or_dir).resolve() == repo
                 and model == "dinov2_vitb14"
                 and not kwargs.get("force_reload", False),
                 "Only the configured local DINOv2 Hub repository may be loaded")
        return original_load(repo_or_dir, model, *args, **kwargs)

    def local_state(url, *args, **kwargs):
        filename = kwargs.get("file_name") or Path(str(url).split("?")[0]).name
        model_dir = Path(kwargs.get("model_dir") or hub / "checkpoints")
        candidate = (model_dir / filename).resolve()
        _require(candidate == checkpoint and candidate.is_file(),
                 "The configured checkpoint is required; automatic downloads are disabled")
        return original_state_load(url, *args, **kwargs)

    torch.hub.set_dir(str(hub))
    torch.hub.load = local_load
    torch.hub.load_state_dict_from_url = local_state
    try:
        yield torch
    finally:
        torch.hub.load = original_load
        torch.hub.load_state_dict_from_url = original_state_load
        torch.hub.set_dir(previous_dir)


def _import_provenance() -> dict:
    """Inspect actual loaded file origins; never infer independence from names alone."""
    root = _frontend_root().resolve()
    candidate_modules = {}
    forbidden = {}
    legacy_name = re.compile(r"^(?:v165[^.]*|v166[^.]*|paper_experiments|g521_[^.]*)(?:\.|$)")
    proxies = {"torch.classes": "_classes.py", "torch.ops": "_ops.py"}
    for name, module in sorted(list(sys.modules.items())):
        if module is None:
            continue
        raw = vars(module).get("__file__") if hasattr(module, "__dict__") else None
        if not isinstance(raw, str) or not raw:
            if legacy_name.match(name):
                forbidden[name] = {"path": None, "reason": "legacy_module_name"}
            continue
        path = Path(raw)
        if proxies.get(name) == raw and not path.is_absolute():
            continue
        path = path.resolve()
        if legacy_name.match(name) or "frontend_compat" in path.parts or "historical_archive" in path.parts:
            forbidden[name] = {"path": str(path), "reason": "legacy_name_or_file_origin"}
        if name == "scmr_ad_frontend" or name.startswith("scmr_ad_frontend."):
            _require(path.is_relative_to(root), "Frontend module loaded outside release package: " + str(path))
            _require(path.is_file(), "Loaded frontend file is missing: " + str(path))
            candidate_modules[name] = {"path": path.relative_to(root).as_posix(), "sha256": _sha(path)}
    _require(not forbidden, "Legacy runtime modules were loaded: " + json.dumps(forbidden, ensure_ascii=False))
    return {"status": "PASS", "observed_in_capture_process": True,
            "legacy_imports": forbidden, "candidate_modules": candidate_modules}


def _validate_outputs(paths: dict, identity: dict) -> dict:
    """Check the committed capture and the shards needed by downstream scoring."""
    bundle = Path(paths["bundle"])
    raw = Path(paths["raw_capture_dir"])
    manifest_path = Path(paths["capture_manifest"])
    receipts = Path(paths["receipt_dir"])
    required = [bundle, manifest_path] + [receipts / name for name in (
        "runtime_receipt.json", "status.json", "bundle_receipt.json",
        "depth_state_receipt.json", "view_manifest.json", "source_hashes.json",
        "capture_manifest_summary.json",
    )]
    _require(all(path.is_file() for path in required), "Capture is not complete: required output is missing")
    runtime = _read_json(receipts / "runtime_receipt.json")
    status = _read_json(receipts / "status.json")
    bundle_receipt = _read_json(receipts / "bundle_receipt.json")
    _require(runtime.get("status") == status.get("status") == "PASS_STRICT_K_FEATURE_CAPTURE",
             "Capture runtime did not finish successfully")
    _require(runtime.get("category") == identity["category"]
             and runtime.get("shot") == status.get("shot") == identity["shot"]
             and runtime.get("seed_namespace") == identity["seed"], "Capture identity differs")
    digest = _sha(bundle)
    _require(digest == runtime.get("parent_bundle_sha256") == status.get("bundle_sha256")
             == bundle_receipt.get("bundle_sha256"), "Capture bundle hash differs from its receipts")
    _require(bundle.stat().st_size == runtime.get("parent_bundle_bytes") == bundle_receipt.get("bundle_bytes"),
             "Capture bundle length differs from its receipts")
    manifest_digest = _sha(manifest_path)
    _require(manifest_digest == runtime.get("capture_manifest_sha256"), "Capture manifest hash differs")
    manifest = _read_json(manifest_path)
    _require(manifest.get("category") == identity["category"], "Capture manifest category differs")
    _require(manifest.get("calls") == runtime.get("capture_calls") == runtime.get("expected_capture_calls"),
             "Capture record counts differ from the completed runtime")
    expected_sources = {f"{identity['category']}/train/good/{index:03d}.png" for index in range(identity["shot"])}
    support = {"rgb": set(), "geometry": set()}
    query = {"rgb": set(), "geometry": set()}
    files = []
    for kind, split, records, observed in (
        ("support", "train", manifest.get("support_records", []), support),
        ("query", "test", manifest.get("query_records", []), query),
    ):
        for row in records:
            branch = row.get("branch")
            _require(branch in observed and row.get("split") == split, "Invalid capture record branch or split")
            key = (row.get("source_id"), row.get("angle")) if kind == "support" else row.get("image_id")
            _require(key not in observed[branch], "Duplicate capture record")
            observed[branch].add(key)
            path = raw / kind / branch / Path(row["path"]).name
            _require(path.is_file() and path.resolve().is_relative_to(raw.resolve()), "Missing or escaped capture shard: " + str(path))
            with zipfile.ZipFile(path) as archive:
                _require(set(archive.namelist()) == {"features.npy", "mask.npy", "metadata_json.npy"},
                         "Invalid capture shard container: " + str(path))
            files.append(path)
    expected_support = {(source, angle) for source in expected_sources for angle in (0, 90, 180, 270)}
    _require(support["rgb"] == support["geometry"] == expected_support, "Incomplete support capture")
    _require(query["rgb"] == query["geometry"] and len(query["rgb"]) > 0, "Incomplete query capture")
    _require(all(isinstance(uid, str) and uid.startswith(identity["category"] + "/test/") for uid in query["rgb"]),
             "Unexpected query image identity")
    expected_calls = {"support_rgb": 4 * identity["shot"], "support_geometry": 4 * identity["shot"],
                      "query_rgb": len(query["rgb"]), "query_geometry": len(query["geometry"])}
    _require(manifest["calls"] == expected_calls, "Captured shard count differs from runtime call count")
    return {"bundle_sha256": digest, "bundle_bytes": bundle.stat().st_size,
            "capture_manifest_sha256": manifest_digest,
            "runtime_receipt_sha256": _sha(receipts / "runtime_receipt.json"),
            "raw_shard_count": len(files), "query_images": len(query["rgb"]),
            "raw_check": "manifest_identity_and_npz_container; arrays_are_read_by_prediction"}


def _archive_partial(case_dir: Path, paths: dict, identity: dict, reason: str) -> None:
    scratch = Path(paths["capture_root"])
    receipt = case_dir / "capture_receipt.json"
    if not scratch.exists() and not receipt.exists():
        return
    if scratch.exists():
        _require(scratch.is_dir() and not scratch.is_symlink(), "Unsafe capture scratch directory")
        owner = scratch / "OWNER.json"
        _require(owner.is_file() and _read_json(owner) == {"schema": OWNER_SCHEMA, "identity": identity},
                 "Existing scratch belongs to another run; use a different output directory")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    attempt = case_dir / "attempts" / ("capture_failed_" + stamp)
    attempt.mkdir(parents=True)
    if scratch.exists():
        scratch.rename(attempt / "scratch")
    for name in ("capture_receipt.json", "capture_manifest.json"):
        path = case_dir / name
        if path.exists():
            path.rename(attempt / name)
    _atomic_json(attempt / "attempt.json", {"reason": reason, "identity": identity,
                                            "retained_without_deletion": True})
    print("[CAPTURE RETAINED]", attempt, flush=True)


def _finish_receipt(case_dir: Path, paths: dict, identity: dict, outputs: dict,
                    *, recovered: bool, provenance: dict | None = None) -> dict:
    if provenance is None:
        path = Path(paths["provenance"])
        provenance = _read_json(path) if path.is_file() else {
            "status": "NOT_RECORDED_BEFORE_INTERRUPTION",
            "observed_in_capture_process": False,
        }
    _atomic_bytes(Path(paths["capture_manifest_copy"]), Path(paths["capture_manifest"]).read_bytes())
    receipt = {"schema": RECEIPT_SCHEMA, "status": "CAPTURE_COMPLETE", "identity": identity,
               **paths, "outputs": outputs, "import_provenance": provenance,
               "recovered_after_capture": recovered}
    _atomic_json(case_dir / "capture_receipt.json", receipt)
    return receipt


def capture_case(case_dir: Path, dataset_root: Path, hub_dir: Path,
                 category: str, shot: int, device: str) -> dict:
    """Capture or reuse one complete case. Partial attempts are retained by rename."""
    _require(category in CATEGORIES and shot in SHOTS, "Unsupported category or shot")
    _require(str(device).startswith("cuda"), "This frozen capture profile requires a CUDA device")
    case_dir = Path(case_dir).expanduser().resolve()
    dataset = Path(dataset_root).expanduser().resolve()
    hub = Path(hub_dir).expanduser().resolve()
    _require(dataset.is_dir() and hub.is_dir(), "Dataset root or Hub directory is missing")
    _require((dataset / category / "train" / "good").is_dir(), "Dataset category is missing")
    identity = {"category": category, "shot": shot, "seed": 42,
                "dataset_root": str(dataset), "hub_dir": str(hub), "device": str(device),
                "capture_recipe_sha256": _recipe_sha256()}
    paths = capture_paths(case_dir, category, shot)
    scratch = Path(paths["capture_root"])
    case_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = case_dir / "capture_receipt.json"
    saved = _read_json(receipt_path) if receipt_path.is_file() else None
    if saved is not None:
        _require(saved.get("schema") == RECEIPT_SCHEMA and saved.get("identity") == identity,
                 "Capture configuration or implementation changed; use a different output directory")
    owner_path = scratch / "OWNER.json"
    if scratch.exists():
        _require(not scratch.is_symlink() and owner_path.is_file()
                 and _read_json(owner_path) == {"schema": OWNER_SCHEMA, "identity": identity},
                 "Capture scratch is not owned by this case")
    if scratch.exists() or saved is not None:
        try:
            outputs = _validate_outputs(paths, identity)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, zipfile.BadZipFile) as exc:
            _archive_partial(case_dir, paths, identity, str(exc))
        else:
            if saved is not None and saved.get("status") == "CAPTURE_COMPLETE":
                _require(saved.get("outputs") == outputs, "Completed capture changed since its receipt was written")
                print("[CAPTURE REUSED]", category, f"K{shot}", flush=True)
                return {**saved, "reused": True}
            recovered = _finish_receipt(case_dir, paths, identity, outputs, recovered=True)
            print("[CAPTURE RECOVERED]", category, f"K{shot}", flush=True)
            return {**recovered, "reused": True}
    _validate_hub(hub)
    scratch.mkdir(parents=True)
    _atomic_json(owner_path, {"schema": OWNER_SCHEMA, "identity": identity})
    _import_provenance()
    with _local_hub(hub) as torch:
        _require(torch.cuda.is_available(), "CUDA is unavailable")
        torch.cuda.set_device(device)
        from scmr_ad_frontend import capture_d2d_v2
        from scmr_ad_frontend.geometry import dataset as dataset_module, base_cache, depth_cache, materializers
        for module in (dataset_module, base_cache, depth_cache, materializers):
            module.reset_runtime_stats()
        capture_d2d_v2.run_one_shot(scratch, RUN_ID, shot, dataset, device, category=category)
        provenance = _import_provenance()
        provenance["historical_source_files_read"] = False
        provenance["historical_hashes_role"] = "frozen_reference_data_only"
        _atomic_json(Path(paths["provenance"]), provenance)
    outputs = _validate_outputs(paths, identity)
    receipt = _finish_receipt(case_dir, paths, identity, outputs, recovered=False, provenance=provenance)
    return {**receipt, "reused": False}
