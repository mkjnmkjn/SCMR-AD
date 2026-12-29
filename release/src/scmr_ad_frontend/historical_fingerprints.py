"""Read-only historical provenance values frozen before compatibility archival.

The manifest SHA is pinned so cache namespaces and runtime identity cannot
silently change. The file is data only; it is not executable historical code.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MANIFEST_SHA256 = "306e029d80010ed2f51ca9f00bcfd4f05cdcac21ef741901e6773c59c3a01d44"
SCHEMA = "SCMR_AD_HISTORICAL_FINGERPRINTS_V1"
_CACHE_KEYS = {
    "base": ("base_builder", "multimodal_loader", "plane_geometry", "part_builder"),
    "depth": ("depth_dino", "plane_geometry", "depth_cache"),
}


def manifest_path() -> Path:
    return Path(__file__).resolve().parent / "resources" / "historical_fingerprints_v1.json"


def load_manifest() -> dict[str, Any]:
    path = manifest_path()
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != MANIFEST_SHA256:
        raise RuntimeError(
            "Historical fingerprint manifest SHA256 mismatch: "
            f"expected={MANIFEST_SHA256}, actual={actual}"
        )
    payload = json.loads(raw.decode("utf-8"))
    if payload.get("schema") != SCHEMA or payload.get("status") != "PASS_FROZEN":
        raise RuntimeError("Invalid historical fingerprint manifest schema/status")
    hashes = payload.get("source_hashes")
    if not isinstance(hashes, dict) or len(hashes) != 58:
        raise RuntimeError("Historical source hash inventory must contain exactly 58 entries")
    fingerprints = payload.get("cache_signature_fingerprints")
    if not isinstance(fingerprints, dict) or len(fingerprints) != 6:
        raise RuntimeError("Historical cache fingerprint inventory must contain exactly 6 entries")
    for key, item in fingerprints.items():
        fp = item.get("fingerprint_payload")
        if not isinstance(fp, dict) or set(fp) != {"path", "size", "mtime_ns"}:
            raise RuntimeError(f"Invalid historical cache fingerprint payload: {key}")
        if not isinstance(fp["path"], str) or not isinstance(fp["size"], int) or not isinstance(fp["mtime_ns"], int):
            raise RuntimeError(f"Invalid historical cache fingerprint types: {key}")
    return payload


def historical_source_hashes() -> dict[str, str]:
    return dict(load_manifest()["source_hashes"])


def historical_cache_fingerprints(kind: str) -> dict[str, dict[str, Any]]:
    if kind not in _CACHE_KEYS:
        raise ValueError(f"Unknown historical cache fingerprint kind: {kind}")
    manifest = load_manifest()
    all_items = manifest["cache_signature_fingerprints"]
    return {
        key: dict(all_items[key]["fingerprint_payload"])
        for key in _CACHE_KEYS[kind]
    }
