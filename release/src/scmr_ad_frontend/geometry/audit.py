"""Explicit geometry execution/fit records; no mutation of legacy classes."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from .plane import NativeGeometryBundle, DepthEncodingState
from .scalar import fit_scalar_state, ScalarDepthState

class GeometryAudit:
    def __init__(self, support_files, *, support_pairs=None):
        self.support_files = list(support_files)
        if len(self.support_files) not in (1,2,4) or len(set(self.support_files)) != len(self.support_files):
            raise ValueError("invalid strict K support identity")
        # Production passes the already SHA-checked strict-view source pairs.
        self.source_pairs = None if support_pairs is None else {
            p["file_name"]: (Path(p["rgb_source"]).resolve(), Path(p["xyz_source"]).resolve())
            for p in support_pairs}
        if self.source_pairs is not None and list(self.source_pairs) != self.support_files:
            raise ValueError("strict-view support pair manifest mismatch")
        self.counts = Counter()
        self.depth_records = []
        self.scalar_records = []
        self.depth_state = None
        self.pair_angles = Counter()

    def _support(self, rows):
        ids = [str(e["file_name"]) for e in rows]
        if ids != self.support_files or any(str(e["defect_type"]) != "good" or int(e["label"]) != 0 for e in rows):
            raise ValueError("geometry fit must receive exactly the selected normal sources")
        if self.source_pairs is not None:
            for e in rows:
                actual = (Path(e["rgb_path"]).resolve(), Path(e["xyz_path"]).resolve())
                if actual != self.source_pairs[str(e["file_name"])]:
                    raise ValueError("geometry fit source paths differ from strict-view normal pairs")
        if any(type(e["geometry"]) is not NativeGeometryBundle for e in rows):
            raise TypeError("geometry fit must use fresh candidate plane bundles")
        return ids

    def fit_depth(self, rows, *, seed):
        ids = self._support(rows)
        if self.depth_records or self.scalar_records:
            raise RuntimeError("depth state must be fitted once before scalar state")
        state = DepthEncodingState.fit([e["geometry"] for e in rows], seed=seed)
        self.depth_state = state
        self.depth_records.append({"input_files": ids, "input_count": len(ids),
            "state_signature": state.signature(), "state": {"orientation_sign": state.orientation_sign,
            "value_low": state.value_low, "value_high": state.value_high, "q_low": state.q_low, "q_high": state.q_high}})
        self.counts["depth_fit"] += 1
        return state

    def fit_scalar(self, variant, rows, legacy_depth_state, **kwargs):
        ids = self._support(rows)
        if not self.depth_records or self.scalar_records or legacy_depth_state is not self.depth_state:
            raise RuntimeError("scalar fit must consume the candidate K-specific depth state exactly once")
        state = fit_scalar_state(variant, rows, legacy_depth_state, **kwargs)
        if type(state) is not ScalarDepthState or not state.support_only_fit:
            raise RuntimeError("unexpected scalar state")
        self.scalar_records.append({"variant": str(variant), "input_files": ids, "input_count": len(ids),
            "state": {"value_low": float(state.value_low), "value_high": float(state.value_high),
            "q_low": float(state.q_low), "q_high": float(state.q_high), "orientation_sign": float(state.orientation_sign),
            "background_fill": float(state.background_fill), "per_query_centering": bool(state.per_query_centering)}})
        self.counts["scalar_fit"] += 1
        return state

    def record_pair(self, split, angle):
        if split not in ("train", "test") or angle not in (0,90,180,270) or (split == "test" and angle != 0):
            raise ValueError("unexpected geometry split/angle")
        self.counts["support_pairs" if split == "train" else "query_pairs"] += 1
        self.pair_angles[f"{split}/{angle}"] += 1

    def finish(self, n, k):
        expected = {"plane_extract": n+k, "depth_encode": n+k, "depth_fit": 1, "scalar_fit": 1,
                    "scalar_images": n+k, "normal_images": n+k, "support_pairs": 4*k, "query_pairs": n}
        angles = {f"train/{a}": k for a in (0,90,180,270)}
        angles["test/0"] = n
        if dict(self.counts) != expected or dict(self.pair_angles) != angles:
            raise RuntimeError(f"geometry execution counts mismatch: {self.counts}, {self.pair_angles}")
        return {"counts": dict(self.counts), "pair_angles": dict(self.pair_angles),
                "expected_counts": expected, "expected_pair_angles": angles,
                "depth_state_class": type(self.depth_state).__module__ + "." + type(self.depth_state).__name__,
                "legacy_fit_monkeypatch_used": False, "support_only_fit": True,
                "source_paths_verified": self.source_pairs is not None}
