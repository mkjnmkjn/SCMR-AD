"""SCMR-AD-owned validator for the canonical G52.1 paired feature bundle."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

_STATS = {"calls": 0}

def reset_runtime_stats():
    _STATS["calls"] = 0

def runtime_stats():
    return {**_STATS, "implementation": "scmr_ad_frontend.bundle_validation.validate_bundle_fewshot"}

def _sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def _basename(value):
    return str(value).replace("\\", "/").rsplit("/", 1)[-1]

def _validate_support_identity(groups, angles, patches):
    groups = np.asarray(groups).astype(str)
    angles = np.asarray(angles, dtype=np.int32)
    patches = np.asarray(patches, dtype=np.int32)
    if not (len(groups) == len(angles) == len(patches)):
        raise ValueError("Support identity length mismatch")
    keys = list(zip(groups.tolist(), angles.tolist(), patches.tolist()))
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate source-angle-patch identity")

def validate_bundle_fewshot(bundle, bundle_path):
    """Validate exactly the frozen bundle contract; no scoring/evaluation imports."""
    _STATS["calls"] += 1
    meta = json.loads(str(bundle["metadata_json"].item()))
    if meta.get("version") != "G521_PAIRED_FEATURE_BUNDLE_V2":
        raise ValueError("Unsupported Bundle version")
    if meta.get("sam_enabled") is not False:
        raise ValueError("Bundle is not SAM-free")
    if meta.get("layer_offsets") != [4]:
        raise ValueError("Expected B4 Bundle")
    if meta.get("common_grid") != [32, 32]:
        raise ValueError("Unexpected common grid")
    required = ["support_rgb", "support_geo", "support_group_id", "support_angle",
                "support_patch_id", "query_rgb", "query_geo", "query_image_id",
                "query_label", "query_patch_id", "query_masks", "query_image_manifest_json"]
    missing = [key for key in required if key not in bundle]
    if missing:
        raise ValueError("Missing arrays: " + repr(missing))
    sr = np.asarray(bundle["support_rgb"]); sg = np.asarray(bundle["support_geo"])
    qr = np.asarray(bundle["query_rgb"]); qg = np.asarray(bundle["query_geo"])
    groups = np.asarray(bundle["support_group_id"]).astype(str)
    angles = np.asarray(bundle["support_angle"], dtype=np.int32)
    patches = np.asarray(bundle["support_patch_id"], dtype=np.int32)
    if sr.ndim != 2 or sr.shape[1] != 768: raise ValueError("RGB dimension must be 768")
    if sg.ndim != 2 or sg.shape[1] != 1536: raise ValueError("Geometry dimension must be 1536")
    if qr.ndim != 2 or qr.shape[1] != 768: raise ValueError("Query RGB dimension mismatch")
    if qg.ndim != 2 or qg.shape[1] != 1536: raise ValueError("Query Geometry dimension mismatch")
    if not (len(sr) == len(sg) == len(groups) == len(angles) == len(patches)):
        raise ValueError("Support row count mismatch")
    if not (len(qr) == len(qg) == len(bundle["query_image_id"]) == len(bundle["query_label"]) == len(bundle["query_patch_id"])):
        raise ValueError("Query row count mismatch")
    if not all(np.isfinite(x).all() for x in (sr, sg, qr, qg)):
        raise ValueError("Non-finite features")
    sources = set(groups.tolist())
    if len(sources) < 1: raise ValueError("No support sources")
    if len(sources) != int(meta["k_shots"]): raise ValueError("Metadata/support source count mismatch")
    selected_names = {_basename(x) for x in meta["support_files"]}
    if selected_names != {_basename(x) for x in sources}:
        raise ValueError("Support file identity mismatch")
    _validate_support_identity(groups, angles, patches)
    digest = _sha_file(Path(bundle_path))
    audit_path = Path(bundle_path).with_suffix(".alignment_audit.json")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("bundle_sha256") != digest: raise ValueError("Bundle/Audit SHA mismatch")
    if audit.get("category") != meta["category"]: raise ValueError("Audit category mismatch")
    if int(audit.get("seed", -1)) != int(meta["support_seed"]): raise ValueError("Audit seed mismatch")
    manifest = json.loads(str(bundle["query_image_manifest_json"].item()))
    masks = np.asarray(bundle["query_masks"], dtype=bool)
    if len(manifest) != len(masks): raise ValueError("Manifest/mask count mismatch")
    ids = [str(x["image_id"]) for x in manifest]
    query_ids = set(np.asarray(bundle["query_image_id"]).astype(str))
    if len(set(ids)) != len(ids) or set(ids) != query_ids:
        raise ValueError("Query identity mismatch")
    return meta, manifest, masks, digest
