"""End-to-end E0 prediction from an already validated G521 feature bundle."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from mmvad.contracts import CaseIdentity, PredictionBundle
from .calibration_fit_e0 import fit_e0_readout
from .scoring import score_independent_pair, make_map, top_mean

E0_METHOD = "E0_common_independent"


@dataclass(frozen=True)
class E0PredictionResult:
    prediction: PredictionBundle
    image_rows: tuple[dict[str, Any], ...]
    calibration_audit: tuple[dict[str, Any], ...]
    readout_summary: dict[str, Any]


class E0Predictor:
    """Standalone E0 fit/predict path for the frozen Few-shot V2 feature schema.

    Input bundle is the in-memory mapping loaded from a derived Few-shot NPZ.
    Bundle integrity/alignment validation remains the responsibility of the
    dataset/bundle adapter before this predictor is called.
    """

    def __init__(self, *, k=5, temperature=0.05, chunk=32, n_folds=4, grid_size=32):
        if int(k) < 1 or float(temperature) <= 0 or int(chunk) < 1:
            raise ValueError("Invalid E0 retrieval parameters")
        self.k = int(k)
        self.temperature = float(temperature)
        self.chunk = int(chunk)
        self.n_folds = int(n_folds)
        self.grid_size = int(grid_size)
        self.readout = None
        self.calibration_audit = None
        self._support_rgb = None
        self._support_geo = None

    def fit(self, bundle: Mapping[str, np.ndarray]):
        self.readout, self.calibration_audit = fit_e0_readout(
            bundle,
            k=self.k,
            temperature=self.temperature,
            chunk=self.chunk,
            n_folds=self.n_folds,
            grid_size=self.grid_size,
        )
        self._support_rgb = self._normalize(bundle["support_rgb"])
        self._support_geo = self._normalize(bundle["support_geo"])
        return self

    @staticmethod
    def _normalize(x):
        x = np.asarray(x, dtype=np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    def predict(
        self,
        bundle: Mapping[str, np.ndarray],
        *,
        case: CaseIdentity,
        manifest: Sequence[Mapping[str, Any]],
        masks: np.ndarray,
    ) -> E0PredictionResult:
        if self.readout is None or self._support_rgb is None or self._support_geo is None:
            raise RuntimeError("E0Predictor.fit() must be called before predict()")

        qrgb = np.asarray(bundle["query_rgb"], dtype=np.float32)
        qgeo = np.asarray(bundle["query_geo"], dtype=np.float32)
        qids = np.asarray(bundle["query_image_id"]).astype(str)
        qpatch = np.asarray(bundle["query_patch_id"], dtype=np.int32)
        if qrgb.ndim != 2 or qgeo.ndim != 2 or len(qrgb) != len(qgeo):
            raise ValueError("Query RGB/Geometry feature shape mismatch")
        if not (len(qrgb) == len(qids) == len(qpatch)):
            raise ValueError("Query feature/identity row mismatch")
        if not np.isfinite(qrgb).all() or not np.isfinite(qgeo).all():
            raise ValueError("Non-finite query features")

        image_ids = tuple(str(row["image_id"]) for row in manifest)
        if not image_ids or len(set(image_ids)) != len(image_ids):
            raise ValueError("Manifest image IDs must be nonempty and unique")
        if set(image_ids) != set(qids.tolist()):
            raise ValueError("Query manifest identity mismatch")
        masks = np.asarray(masks, dtype=bool)
        if masks.shape != (len(image_ids), self.grid_size, self.grid_size):
            raise ValueError("Query masks must have shape [N,H,W]")

        image_scores = []
        pixel_maps = []
        rows = []

        for image_index, image_id in enumerate(image_ids):
            qi = np.flatnonzero(qids == image_id)
            if not len(qi):
                raise ValueError("Missing query feature rows: " + image_id)
            mask = masks[image_index]
            expected_patch_ids = np.flatnonzero(mask.reshape(-1))
            actual_patch_ids = qpatch[qi]
            if len(qi) != int(mask.sum()) or set(actual_patch_ids.tolist()) != set(expected_patch_ids.tolist()):
                raise ValueError("Query patch/mask mismatch: " + image_id)

            pair = score_independent_pair(
                qrgb[qi], qgeo[qi], self._support_rgb, self._support_geo,
                k=self.k, temperature=self.temperature, chunk=self.chunk,
                memory_normalized=True,
            )
            rgb_map, rgb_mask = make_map(pair.rgb, actual_patch_ids, (self.grid_size, self.grid_size))
            geo_map, geo_mask = make_map(pair.geometry, actual_patch_ids, (self.grid_size, self.grid_size))
            if not (np.array_equal(rgb_mask, mask) and np.array_equal(geo_mask, mask)):
                raise RuntimeError("Query RGB/Geometry map mask mismatch")

            raw = {
                "rgb": top_mean(rgb_map[mask]),
                "geometry": top_mean(geo_map[mask]),
            }
            final_score, evidence = self.readout.score(raw)
            pixel_map = self.readout.map(
                {"rgb": rgb_map, "geometry": geo_map}, mask, mask
            )

            image_scores.append(final_score)
            pixel_maps.append(pixel_map)
            rows.append({
                "category": case.category,
                "method": E0_METHOD,
                "image_id": image_id,
                "rgb_score": float(raw["rgb"]),
                "geometry_score": float(raw["geometry"]),
                "rgb_evidence": float(evidence["rgb"]),
                "geometry_evidence": float(evidence["geometry"]),
                "final_score": float(final_score),
            })

        prediction = PredictionBundle(
            case=case,
            method=E0_METHOD,
            image_ids=image_ids,
            image_scores=np.asarray(image_scores, dtype=np.float64),
            pixel_maps=np.stack(pixel_maps, axis=0).astype(np.float32),
            pixel_map_source="E0_normal_only_readout",
        )
        return E0PredictionResult(
            prediction=prediction,
            image_rows=tuple(rows),
            calibration_audit=tuple(self.calibration_audit),
            readout_summary=self.readout.summary(),
        )

    def fit_predict(self, bundle, *, case, manifest, masks):
        return self.fit(bundle).predict(bundle, case=case, manifest=manifest, masks=masks)
