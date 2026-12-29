"""Direct, hook-free capture of full-grid RGB and Geometry feature shards."""
from __future__ import annotations
import hashlib
import json
import os
import tempfile
from pathlib import Path
import numpy as np


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_npz(path: Path, **arrays) -> None:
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


def _feature_grid(flat: np.ndarray, mask: np.ndarray):
    x = np.asarray(flat, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    if x.ndim != 2 or m.ndim != 2 or x.shape[0] != m.size:
        raise ValueError("feature/mask shape mismatch")
    if not np.isfinite(x).all() or not m.any():
        raise ValueError("non-finite feature or empty foreground")
    return np.ascontiguousarray(x.reshape(m.shape[0], m.shape[1], x.shape[1]),
                                dtype=np.float16), m


class FeatureCaptureStore:
    """Capture store with explicit calls; no monkey-patching or interception."""

    def __init__(self, root: str | Path, category: str):
        self.root = Path(root).resolve()
        self.category = str(category)
        self.support_records = []
        self.query_records = []
        self.calls = {
            "support_rgb": 0, "support_geometry": 0,
            "query_rgb": 0, "query_geometry": 0,
        }
        self.root.mkdir(parents=True, exist_ok=True)

    def _save(self, path: Path, features, mask, metadata):
        grid, m = _feature_grid(features, mask)
        meta = dict(metadata)
        meta.update({
            "grid_hw": list(m.shape),
            "feature_dim": int(grid.shape[-1]),
            "feature_dtype": "float16",
            "mask_dtype": "bool",
        })
        _atomic_npz(
            path,
            features=grid,
            mask=m.astype(np.uint8),
            metadata_json=np.asarray(json.dumps(meta, sort_keys=True)),
        )
        return grid.shape, int(m.sum())

    def save_support(self, branch, source_id, angle, flat, mask):
        branch = str(branch)
        if branch not in ("rgb", "geometry"):
            raise ValueError("unknown support branch: " + branch)
        sid = str(source_id)
        angle = int(angle)
        if angle not in (0, 90, 180, 270):
            raise ValueError("invalid support ROT4 angle")
        stem = _sha(sid + "|" + str(angle))
        path = self.root / "support" / branch / (stem + ".npz")
        shape, count = self._save(path, flat, mask, {
            "split": "train", "category": self.category, "branch": branch,
            "source_id": sid, "angle": angle,
        })
        self.calls["support_" + branch] += 1
        self.support_records.append({
            "split": "train", "branch": branch, "source_id": sid,
            "angle": angle, "path": str(path),
            "grid_hw": list(shape[:2]), "feature_dim": int(shape[-1]),
            "foreground_patches": count,
        })
        return count

    def save_query(self, entry, flat, mask):
        grid_hw = tuple(np.asarray(mask).shape)
        dim = int(np.asarray(flat).shape[-1])
        if grid_hw == (32, 32) and dim == 768:
            branch = "rgb"
        elif grid_hw == (40, 40) and dim == 1536:
            branch = "geometry"
        else:
            raise RuntimeError(
                "unexpected query feature contract: grid=%s dim=%s" % (grid_hw, dim)
            )
        defect = str(entry["defect_type"])
        filename = str(entry["file_name"])
        label = int(entry["label"])
        image_id = "%s/test/%s/%s" % (self.category, defect, filename)
        path = self.root / "query" / branch / (_sha(image_id) + ".npz")
        shape, count = self._save(path, flat, mask, {
            "split": "test", "category": self.category, "branch": branch,
            "image_id": image_id, "defect_type": defect,
            "file_name": filename, "label": label,
        })
        self.calls["query_" + branch] += 1
        self.query_records.append({
            "split": "test", "branch": branch, "image_id": image_id,
            "defect_type": defect, "file_name": filename, "label": label,
            "path": str(path), "grid_hw": list(shape[:2]),
            "feature_dim": int(shape[-1]), "foreground_patches": count,
        })
        return count

    def write_capture_manifest(self):
        payload = {
            "version": "G521_PAIRED_CAPTURE_V2",
            "category": self.category,
            "calls": self.calls,
            "support_records": self.support_records,
            "query_records": self.query_records,
        }
        path = self.root / "capture_manifest.json"
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return path

    def summary(self):
        return {
            "implementation": "scmr_ad_frontend.capture_store.FeatureCaptureStore",
            "hooks_installed": False,
            "calls": dict(self.calls),
            "support_records": len(self.support_records),
            "query_records": len(self.query_records),
        }
