"""SCMR-AD-owned ROT4 config, cache and numerical helpers.

The algorithms and serialized cache contract are byte-for-byte transcribed
from the frozen G3.5-A implementation; only ownership/imports are changed.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import cv2
import torch

from .backbone.feature_types import DINOFeatureBundle

MODES = {
    "a0_control": "G3.4 d0_rgb_global control, no augmentation",
    "a1_rgb_rot4": "RGB support input ROT4; Depth unchanged",
    "a2_depth_rot4": "Depth encoded support input ROT4; RGB unchanged",
    "a3_both_rot4": "RGB and Depth encoded support inputs ROT4",
}
ROT4 = (0, 90, 180, 270)
PROFILE = "m4_rgb_depth_global_mean"
_RUNTIME = {
    "config_instances": 0, "cache_instances": 0, "cache_load_calls": 0,
    "cache_save_calls": 0, "rotate_input_calls": 0,
    "rotate_scoring_mask_calls": 0, "identity_checks": 0,
    "runtime_identity_calls": 0,
}

def reset_runtime_stats():
    for key in list(_RUNTIME):
        _RUNTIME[key] = 0

def runtime_stats():
    return dict(_RUNTIME)

@dataclass(frozen=True)
class RotationConfig:
    mode: str = "a0_control"
    identity_atol: float = 1e-6
    bank_cap_per_angle: int = 12000

    def __post_init__(self):
        _RUNTIME["config_instances"] += 1

    def validate(self):
        if self.mode not in MODES:
            raise ValueError(f"Unsupported mode: {self.mode}")
        if self.identity_atol != 1e-6:
            raise ValueError("This controlled release fixes the identity gate at 1e-6")
        if self.bank_cap_per_angle != 12000:
            raise ValueError("Per-angle bank cap must equal the legacy 12000-token cap")
        return self

    def angles(self, branch: str):
        if branch not in {"rgb", "depth"}:
            raise ValueError(branch)
        enabled = (branch == "rgb" and self.mode in {"a1_rgb_rot4", "a3_both_rot4"}) or (
            branch == "depth" and self.mode in {"a2_depth_rot4", "a3_both_rot4"})
        return ROT4 if enabled else (0,)

    def as_dict(self):
        return {**asdict(self), "rgb_angles": list(self.angles("rgb")),
                "depth_angles": list(self.angles("depth")),
                "rotation_stage": "normalized_input_before_DINO_not_feature_permutation",
                "mask_policy": "rotate_cached_scoring_grid_no_new_segmentation",
                "depth_rotation": "in_plane_encoded_scalar_plane_residual_not_3D_rerendering"}


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def digest_json(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def array_digest(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().contiguous().numpy()
    a = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def feature_digest(entry):
    d = entry["dino"]
    return digest_json({"flat": array_digest(d.flat), "grid": list(d.grid_hw),
                        "mask": array_digest(np.asarray(entry["global_mask"], bool))})


def query_manifest(rgb_entries, depth_entries):
    if len(rgb_entries) != len(depth_entries):
        raise ValueError("RGB/Depth query count mismatch")
    rows = []
    for r, d in zip(rgb_entries, depth_entries):
        key = (str(r["defect_type"]), str(r["file_name"]))
        if key != (str(d["defect_type"]), str(d["file_name"])):
            raise ValueError("RGB/Depth query identity mismatch")
        rows.append({"key": list(key), "rgb": feature_digest(r), "depth": feature_digest(d)})
    return {"count": len(rows), "signature": digest_json(rows)}


def source_hashes(source_root=None):
    # Explicit source_root remains available for offline forensic comparison.
    # Normal runtime uses the frozen manifest and never opens frontend_compat.
    if source_root is not None:
        root = Path(source_root).resolve()
        dirs = ["v165r21", "v166g1", "v166g2", "v166g3", "v166g32", "v166g32lm",
                "v166g33sap", "v166g34", "v166g35a"]
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for name in dirs for p in sorted((root / name).rglob("*.py"))}
    from .historical_fingerprints import historical_source_hashes
    return historical_source_hashes()


def runtime_identity(device, source_root=None):
    _RUNTIME["runtime_identity_calls"] += 1
    import torchvision
    hub = Path(torch.hub.get_dir())
    repo = hub / "facebookresearch_dinov2_main"
    repo_hashes = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(repo.rglob("*.py"))} if repo.is_dir() else {}
    weights = {}
    for p in sorted((hub / "checkpoints").glob("*vitl14*")):
        if p.is_file():
            st = p.stat()
            weights[p.name] = {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
    return {"torch": torch.__version__, "torchvision": torchvision.__version__,
            "cuda_runtime": torch.version.cuda, "device": str(device),
            "gpu": torch.cuda.get_device_name(torch.device(device)) if str(device).startswith("cuda") and torch.cuda.is_available() else None,
            "local_dino_source_sha": digest_json(repo_hashes), "local_weight_files": weights,
            "algorithm_source_sha": digest_json(source_hashes(source_root)),
            "matmul_precision": torch.get_float32_matmul_precision(),
            "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32)}


def _grid_mask(mask: np.ndarray, grid_hw: tuple[int, int]) -> np.ndarray:
    h, w = int(grid_hw[0]), int(grid_hw[1])
    return cv2.resize(np.asarray(mask, dtype=np.uint8), (w, h),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def rotate_input(tensor: torch.Tensor, angle: int) -> torch.Tensor:
    _RUNTIME["rotate_input_calls"] += 1
    """Exact quarter-turn of the preprocessed input, never of DINO tokens."""
    if angle not in (0, 90, 180, 270):
        raise ValueError("Only fixed ROT4 angles are allowed")
    if tensor.ndim != 3 or tensor.shape[0] != 3 or tensor.shape[-1] != tensor.shape[-2]:
        raise ValueError(f"Expected square 3xHxW input, got {tuple(tensor.shape)}")
    return torch.rot90(tensor, angle // 90, dims=(-2, -1)).contiguous()


def rotate_scoring_mask(entry, angle: int):
    _RUNTIME["rotate_scoring_mask_calls"] += 1
    if angle not in (0, 90, 180, 270):
        raise ValueError(angle)
    hw = tuple(entry["dino"].grid_hw)
    if hw[0] != hw[1]:
        raise ValueError("ROT4 control requires a square scoring grid")
    # Rotate already-defined scoring cells to preserve nearest-neighbor phase.
    grid = _grid_mask(entry["global_mask"], hw)
    return np.ascontiguousarray(np.rot90(grid, angle // 90))


def validate_identity(original, fresh, atol=1e-6):
    _RUNTIME["identity_checks"] += 1
    if tuple(original.grid_hw) != tuple(fresh.grid_hw) or original.flat.shape != fresh.flat.shape:
        raise ValueError("Fresh zero-angle feature shape/grid differs from original cache")
    a = original.flat.detach().float().cpu().numpy()
    b = fresh.flat.detach().float().cpu().numpy()
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite identity features")
    error = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    if error > atol:
        raise RuntimeError(f"ZERO_ANGLE_IDENTITY_FAIL: max_abs={error:.9g} > {atol}; stop. "
                           "Check weights, preprocessing, layer selection and precision; do not relax this gate.")
    return {"passed": True, "max_flat_abs_error": error, "atol": atol,
            "original_flat_sha256": array_digest(original.flat)}


class RotationFeatureCache:
    """Content-addressed, float32-only cache. Never writes legacy caches."""
    def __init__(self, root, mode="readwrite"):
        if mode not in {"readwrite", "readonly"}: raise ValueError(mode)
        self.root, self.mode = Path(root).expanduser().resolve(), mode
        self.hits = self.misses = self.writes = 0
        _RUNTIME["cache_instances"] += 1

    def path(self, payload):
        key = digest_json(payload)
        return self.root / str(payload["branch"]) / key[:2] / (key + ".npz")

    def load(self, payload):
        _RUNTIME["cache_load_calls"] += 1
        path = self.path(payload)
        if not path.is_file():
            self.misses += 1
            return None
        try:
            with np.load(path, allow_pickle=False) as z:
                if str(z["payload_json"].item()) != canonical_json(payload):
                    raise ValueError("payload mismatch")
                f = np.ascontiguousarray(z["flat"])
                g = np.ascontiguousarray(z["global_feature"])
                hw = tuple(int(x) for x in z["grid_hw"].tolist())
                proof = json.loads(str(z["identity_proof_json"].item()))
                checksums = json.loads(str(z["checksums_json"].item()))
                if f.dtype != np.float32 or g.dtype != np.float32: raise ValueError("not float32")
                if f.ndim != 3 or f.shape[0] != 1 or f.shape[1] != hw[0]*hw[1]: raise ValueError("shape")
                if list(hw) != payload["grid_hw"] or f.shape[-1] != payload["feature_dim"]: raise ValueError("grid/dim")
                if not np.isfinite(f).all() or not np.isfinite(g).all(): raise ValueError("non-finite features")
                if checksums != {"flat": array_digest(f), "global_feature": array_digest(g)}:
                    raise ValueError("feature checksum mismatch")
                if proof.get("passed") is not True or proof["max_flat_abs_error"] > 1e-6:
                    raise ValueError("missing zero-angle identity proof")
                if proof["original_flat_sha256"] != payload["original_flat_sha256"]:
                    raise ValueError("identity proof belongs to a different source")
                flat = torch.from_numpy(f)
                bundle = DINOFeatureBundle(flat=flat,
                    feature_map=flat.transpose(1, 2).contiguous().reshape(1, f.shape[-1], *hw),
                    global_feature=torch.from_numpy(g), grid_hw=hw, layer_flats=None)
        except Exception as exc:
            raise RuntimeError(f"ROTATION_CACHE_CORRUPT: {path}: {exc}. Quarantine this new-cache file; legacy caches are untouched.") from exc
        self.hits += 1
        return bundle, proof

    def save(self, payload, bundle, proof):
        _RUNTIME["cache_save_calls"] += 1
        if self.mode == "readonly": raise RuntimeError("New rotation cache is readonly")
        path = self.path(payload); path.parent.mkdir(parents=True, exist_ok=True)
        flat = bundle.flat.detach().float().cpu().contiguous().numpy()
        glob = bundle.global_feature.detach().float().cpu().contiguous().numpy()
        if not np.isfinite(flat).all() or not np.isfinite(glob).all(): raise ValueError("non-finite augmentation")
        handle, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.stem, suffix=".tmp")
        try:
            with os.fdopen(handle, "wb") as f:
                np.savez_compressed(f, payload_json=np.asarray(canonical_json(payload)), flat=flat,
                    global_feature=glob, grid_hw=np.asarray(bundle.grid_hw, np.int32),
                    identity_proof_json=np.asarray(canonical_json(proof)),
                    checksums_json=np.asarray(canonical_json({"flat": array_digest(flat), "global_feature": array_digest(glob)})))
                f.flush(); os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
        self.writes += 1

    def stats(self):
        return {"hits": self.hits, "misses": self.misses, "writes": self.writes, "mode": self.mode}
