"""Local cache fingerprint primitives, byte-compatible with frozen V165R21."""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path
from typing import Dict, Mapping

def stable_hash(payload: Mapping[str, object], length: int = 24) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:int(length)]

def file_fingerprint(path: str) -> Dict[str, object]:
    value = Path(path).expanduser().resolve()
    if not value.is_file():
        return {"path": str(value), "missing": True}
    stat = value.stat()
    return {"path": str(value), "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}

def json_array(value: object):
    import numpy as np
    return np.asarray(json.dumps(value, sort_keys=True, ensure_ascii=False))

def json_value(array):
    value = array.item() if array.shape == () else str(array.tolist())
    return json.loads(str(value))
