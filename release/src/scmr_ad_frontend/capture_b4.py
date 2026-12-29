"""Capture helpers shared by the standalone B4 runtime.

Historical source identifiers below are frozen data, not executable dependencies.
All live feature extraction uses scmr_ad_frontend modules in this package.
"""
from __future__ import annotations
import hashlib
import json
import os
import tempfile
from pathlib import Path
import numpy as np
from .strict_k import sha256_file, atomic_json

CATEGORIES = ('bagel', 'cable_gland', 'carrot', 'cookie', 'dowel', 'foam', 'peach', 'potato', 'rope', 'tire')
SEED = 42
SHOTS = (1, 2, 4)
DINO_MODEL = "dinov2_vitb14"
DINO_CHECKPOINT_SHA256 = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"
DINO_HUB_EXPECTED_SHA256 = {
    "hubconf.py": "e32569c4167116247796c0e58f470c826eca4e21e9fb90c569ce22a8845fc8fb",
    "dinov2/models/vision_transformer.py": "7799a260f2d7d0fe197331d08502fb8c542f9b7424723650f6a39b64fa2639ea",
    "dinov2/hub/backbones.py": "11c3b7e3da2a843ba5953191e8fc2027b37490313dfb315c0d4ad1a0ea31d27d",
    "dinov2/hub/utils.py": "c0533919016531b320bf9aef7cd7001249bc8ef8957cdb29246c15b67d5abdf8",
}
CAPTURE_REFERENCE_SHA256 = '1a6a205ab77d0b106bec48135cd8f974bd4fc2487d4a1e9178767595589dd7fb'

def reference_sources() -> dict:
    """Load frozen provenance without accessing a historical source directory."""
    path = Path(__file__).resolve().parent / "resources" / "capture_source_hashes_v1.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CAPTURE_REFERENCE_SHA256:
        raise RuntimeError("Capture reference manifest bytes changed")
    payload = json.loads(raw.decode("utf-8"))
    hashes = payload.get("source_hashes", {})
    if payload.get("schema") != "SCMR_AD_CAPTURE_REFERENCE_HASHES_V1" or len(hashes) != 14:
        raise RuntimeError("Invalid capture reference manifest")
    return {
        "kind": "FROZEN_HISTORICAL_REFERENCE",
        "manifest_sha256": CAPTURE_REFERENCE_SHA256,
        "historical_source_files_read": False,
        "rows": [
            {"path": path, "sha256": digest, "status": "FROZEN_REFERENCE"}
            for path, digest in sorted(hashes.items())
        ],
    }


def atomic_npz(path: Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise

def jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "as_dict"):
        return jsonable(value.as_dict())
    if hasattr(value, "__dict__"):
        return jsonable(value.__dict__)
    return repr(value)

def mem_available_gib() -> float | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1024 * 1024)
    return None

def patch_bundle_metadata(bundle_path: Path, shot: int, support_files: list[str],
                          depth_fit_record: dict, scalar_fit_record: dict,
                          provider_meta: dict, view_manifest_sha256: str,
                          source_hash_rows: list[dict]) -> dict:
    with np.load(bundle_path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    meta = json.loads(str(arrays["metadata_json"].item()))
    if int(meta.get("k_shots", -1)) != shot:
        raise RuntimeError("bundle builder returned incorrect k_shots metadata")
    if list(meta.get("support_files", [])) != support_files:
        raise RuntimeError("bundle builder support_files mismatch")
    strict_receipt = {
        "schema": "MMVAD_STRICT_K_FRONTEND_RECEIPT_V1",
        "shot": shot,
        "support_files": support_files,
        "dataset_view_exposes_exactly_k_normal_sources": True,
        "depth_encoding_state_fit_input_files": depth_fit_record.get("input_files", []),
        "scalar_depth_state_fit_input_files": scalar_fit_record.get("input_files", []),
        "depth_encoding_state_signature": depth_fit_record.get("state_signature"),
        "scalar_depth_state": scalar_fit_record.get("state"),
        "query_features_rebuilt_under_k_specific_state": True,
        "test_gt_used_for_fit": False,
        "rot4_views_are_augmentations_not_independent_samples": True,
    }
    if strict_receipt["depth_encoding_state_fit_input_files"] != support_files:
        raise RuntimeError("DepthEncodingState.fit did not receive exactly the selected K files")
    if strict_receipt["scalar_depth_state_fit_input_files"] != support_files:
        raise RuntimeError("fit_scalar_state did not receive exactly the selected K files")
    meta["support_memory"] = f"all valid paired foreground patches from {shot} selected normal source(s) and ROT4 views"
    meta["strict_k_protocol"] = strict_receipt
    meta["depth_normal_provider_meta"] = provider_meta
    meta["strict_k_view_manifest_sha256"] = view_manifest_sha256
    meta["source_hashes"] = {row["path"]: row["sha256"] for row in source_hash_rows}
    arrays["metadata_json"] = np.asarray(json.dumps(meta, ensure_ascii=False, sort_keys=True))
    atomic_npz(bundle_path, **arrays)
    audit_path = bundle_path.with_suffix(".alignment_audit.json")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["bundle_sha256"] = sha256_file(bundle_path)
    audit["bundle_bytes"] = bundle_path.stat().st_size
    audit["strict_k_protocol"] = strict_receipt
    atomic_json(audit_path, audit)
    return {"strict_k_protocol": strict_receipt, "bundle_sha256": sha256_file(bundle_path),
            "bundle_bytes": bundle_path.stat().st_size, "alignment_audit_sha256": sha256_file(audit_path)}

def validate_bundle(bundle_path: Path, shot: int, support_files: list[str], query_count: int, *, category: str) -> dict:
    with np.load(bundle_path, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata_json"].item()))
        groups = np.asarray(z["support_group_id"]).astype(str)
        angles = np.asarray(z["support_angle"], dtype=np.int32)
        qids = np.asarray(z["query_image_id"]).astype(str)
        qlabels = np.asarray(z["query_label"], dtype=np.int8)
        sr = np.asarray(z["support_rgb"])
        sg = np.asarray(z["support_geo"])
        qr = np.asarray(z["query_rgb"])
        qg = np.asarray(z["query_geo"])
    expected_ids = {f"{category}/train/good/{name}" for name in support_files}
    observed_ids = set(groups.tolist())
    if observed_ids != expected_ids:
        raise RuntimeError(f"bundle support identities mismatch: {observed_ids} != {expected_ids}")
    if int(meta.get("k_shots", -1)) != shot or len(observed_ids) != shot:
        raise RuntimeError("bundle k_shots/source count mismatch")
    if list(meta.get("layer_offsets", [])) != [4] or int(meta.get("one_based_block", -1)) != 9:
        raise RuntimeError("bundle is not the audited DINOv2-B/14 Block-9 feature configuration")
    if not set(np.unique(angles).tolist()).issubset({0, 90, 180, 270}):
        raise RuntimeError("unexpected support angle")
    for sid in expected_ids:
        if set(angles[groups == sid].tolist()) != {0, 90, 180, 270}:
            raise RuntimeError("incomplete ROT4 support views: " + sid)
    if len(set(qids.tolist())) != query_count:
        raise RuntimeError("unexpected query image count")
    if sr.ndim != 2 or sr.shape[1] != 768 or sg.ndim != 2 or sg.shape[1] != 1536:
        raise RuntimeError("support feature dimension mismatch")
    if qr.ndim != 2 or qr.shape[1] != 768 or qg.ndim != 2 or qg.shape[1] != 1536:
        raise RuntimeError("query feature dimension mismatch")
    if len(qids) != len(qlabels):
        raise RuntimeError("query label/id rows mismatch")
    return {"k_shots": shot, "support_source_count": len(observed_ids),
            "support_rot4_source_angle_groups": len(set(zip(groups.tolist(), angles.tolist()))),
            "query_image_count": len(set(qids.tolist())), "support_rgb_rows": int(len(sr)),
            "support_geometry_rows": int(len(sg)), "query_rgb_rows": int(len(qr)),
            "query_geometry_rows": int(len(qg)), "metadata_backbone": meta.get("backbone"),
            "metadata_one_based_block": meta.get("one_based_block"),
            "metadata_layer_offsets": meta.get("layer_offsets")}

def configured_hub_dir(torch):
    """Set the literal user-supplied Hub directory before checkpoint lookup."""
    explicit = os.environ.get("SCMR_AD_HUB_DIR")
    if explicit:
        torch.hub.set_dir(str(Path(explicit).expanduser().resolve()))
    return Path(torch.hub.get_dir()).expanduser().resolve()


def install_dino_runtime_audit(torch):
    hub_dir = configured_hub_dir(torch)
    repo_candidates = [hub_dir / "facebookresearch_dinov2_main"] + sorted(hub_dir.glob("facebookresearch_dinov2*"))
    repo = None
    repo_hashes = {}
    for candidate in repo_candidates:
        if not candidate.is_dir():
            continue
        current = {}
        valid = True
        for rel, expected in DINO_HUB_EXPECTED_SHA256.items():
            path = candidate / rel
            if not path.is_file():
                valid = False
                break
            digest = sha256_file(path)
            current[rel] = digest
            if digest != expected:
                valid = False
                break
        if valid:
            repo = candidate
            repo_hashes = current
            break
    if repo is None:
        raise RuntimeError("could not locate the Phase 9B5-verified local DINOv2 Hub source with matching hashes")

    hub_load_events = []
    state_load_events = []
    original_hub_load = torch.hub.load
    original_state_load = torch.hub.load_state_dict_from_url

    def audited_hub_load(repo_or_dir, model, *args, **kwargs):
        result = original_hub_load(repo_or_dir, model, *args, **kwargs)
        hub_load_events.append({"repo_or_dir": str(repo_or_dir), "model": str(model),
                                "source": kwargs.get("source", "github"),
                                "force_reload": bool(kwargs.get("force_reload", False))})
        return result

    def audited_state_load(url, *args, **kwargs):
        result = original_state_load(url, *args, **kwargs)
        filename = kwargs.get("file_name") or Path(str(url).split("?")[0]).name
        model_dir = kwargs.get("model_dir") or (hub_dir / "checkpoints")
        checkpoint_path = Path(model_dir).expanduser() / filename
        digest = sha256_file(checkpoint_path) if checkpoint_path.is_file() else None
        state_load_events.append({"url": str(url), "path": str(checkpoint_path),
                                  "exists": checkpoint_path.is_file(), "sha256": digest,
                                  "matches_phase9b5_candidate": digest == DINO_CHECKPOINT_SHA256})
        return result

    torch.hub.load = audited_hub_load
    torch.hub.load_state_dict_from_url = audited_state_load

    def restore():
        torch.hub.load = original_hub_load
        torch.hub.load_state_dict_from_url = original_state_load

    return {"hub_dir": str(hub_dir), "repo_path": str(repo),
            "repo_hashes": repo_hashes, "hub_load_events": hub_load_events,
            "state_load_events": state_load_events}, restore

def checkpoint_candidate() -> dict:
    """Record the same explicit Hub checkpoint used by the current runtime."""
    import torch
    path = configured_hub_dir(torch) / "checkpoints" / "dinov2_vitb14_pretrain.pth"
    if not path.is_file():
        raise FileNotFoundError("Missing configured DINOv2 checkpoint: " + str(path))
    digest = sha256_file(path)
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": digest, "matches_phase9b5_candidate": digest == DINO_CHECKPOINT_SHA256,
            "status": "LOCAL_CANDIDATE_HASHED_NOT_RUNTIME_LOAD_PROOF"}
