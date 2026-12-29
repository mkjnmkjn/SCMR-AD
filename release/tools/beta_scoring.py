"""MVTec 3D-AD, First-K 1-shot. Pure scoring extension for a BBMA beta sweep.

Call prepare_case() once per verified raw capture, then score_cir() for each
of the six preset beta values. No label, GT, reference score, or historical row count is used.
The caller must bind inputs, freeze outputs and run the paper evaluator.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from mmvad.contracts import CaseIdentity
from mmvad.methods.e0.predictor import E0Predictor
from mmvad.methods.m2f.bank_builder import dilate_one, normalize, support_banks_input
from mmvad.methods.m2g.unified_bank import score_g20_image
from mmvad.methods.m2j.core_readout import core_only_image_score
from scmr_ad.core import PROTOCOL, load_bundle, load_capture_paths


MAIN_BETAS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.24)


def validate_beta_grid(values=MAIN_BETAS) -> tuple[float, ...]:
    """Check the complete, ordered six-point design before a new run or resume."""
    values = tuple(values)
    if any(isinstance(x, (bool, np.bool_)) for x in values):
        raise ValueError("Boolean beta values are not supported")
    requested = tuple(float(x) for x in values)
    if requested != MAIN_BETAS:
        raise ValueError(f"Expected the exact six beta values in order: {MAIN_BETAS}")
    return MAIN_BETAS


def budget(n: int, m: int, beta: float) -> dict:
    """Use the original Python rounding rule. Never clip a request to capacity."""
    if not isinstance(n, (int, np.integer)) or not isinstance(m, (int, np.integer)):
        raise ValueError("Bank sizes must be integers")
    n, m = int(n), int(m)
    if n < 1 or m < 0 or isinstance(beta, (bool, np.bool_)):
        raise ValueError("Invalid bank sizes or beta")
    beta = float(beta)
    if beta not in MAIN_BETAS:
        raise ValueError(f"Beta must be one of {MAIN_BETAS}")
    r = int(round(n * beta))
    return dict(beta=beta, N_core=n, M_ring=m, n_required=r,
                status="FEASIBLE" if r <= m else "INSUFFICIENT_RING")


def _digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def make_bank(old: np.ndarray, ring: np.ndarray, category: str, beta: float):
    """The two input matrices must come from support_banks_input()."""
    if not category or old.ndim != 2 or ring.ndim != 2 or old.shape[1] != ring.shape[1]:
        raise ValueError("Invalid category or bank dimensions")
    if not np.isfinite(old).all() or not np.isfinite(ring).all():
        raise ValueError("Non-finite bank")
    n, m = len(old), len(ring)
    plan = budget(n, m, beta)
    r = plan["n_required"]
    if r > m:
        raise ValueError(f"INSUFFICIENT_RING: {category} needs {r}, has {m}")
    # Keep both permutations identical across beta values, including at zero.
    key = f"G521_M2F_V1|{category}|1|42|0"
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    core_idx = rng.permutation(n)[:n-r]
    ring_idx = rng.permutation(m)[:r]
    bank = normalize(np.concatenate((old[core_idx], ring[ring_idx]), axis=0))
    if bank.shape != old.shape:
        raise RuntimeError("BBMA budget changed")
    meta = dict(plan, n_core_kept=n-r, n_ring_selected=r, beta_actual=r/n,
                selection_seed=seed, sample_seed=0,
                core_indices_sha256=_digest(core_idx.astype("<i8")),
                ring_indices_sha256=_digest(ring_idx.astype("<i8")),
                bank_sha256=_digest(bank))
    return bank, meta


@dataclass
class Case:
    category: str
    ids: list[str]
    query_paths: dict[str, Path]
    bundle: dict
    old: np.ndarray
    ring: np.ndarray
    geometry: np.ndarray
    image_calibrators: dict
    pixel_calibrators: dict
    e0_rows: dict
    calibration_audit: tuple


def prepare_case(bundle_path: Path, capture_manifest: Path, category: str) -> Case:
    """Load a fresh, validated First-K capture with retained RGB shards."""
    b, ids, selected = load_bundle(bundle_path, category, 1)
    support, query = load_capture_paths(capture_manifest, category, ids, selected)
    inputs = support_banks_input(b, selected, 1, support)
    e0 = E0Predictor(k=5, temperature=.05, chunk=32, n_folds=4, grid_size=32)
    result = e0.fit_predict(
        b, case=CaseIdentity("mvtec3d", category, 42, 1, PROTOCOL),
        manifest=[dict(image_id=uid) for uid in ids], masks=np.asarray(b["query_masks"], bool))
    summary = result.readout_summary
    return Case(category, ids, query, b, inputs["old_mem"], inputs["border_mem"],
                normalize(b["support_geo"]), summary["image_calibrators"],
                summary["pixel_calibrators"], {r["image_id"]: r for r in result.image_rows},
                tuple(result.calibration_audit))


def score_cir(case: Case, beta: float) -> tuple[dict, dict]:
    """Return arrays in capture order and a JSON-compatible bank description.

    UMR and CIR share one float16 map. Their image scores differ. The array
    'pixel_maps' is the CIR/UMR map, never an image-level score.
    """
    rgb, meta = make_bank(case.old, case.ring, case.category, beta)
    b = case.bundle
    image_ids = np.asarray(b["query_image_id"]).astype(str)
    patches = np.asarray(b["query_patch_id"], np.int64)
    masks = np.asarray(b["query_masks"], bool)
    scores, umr_scores, maps, valid = [], [], [], []
    for i, uid in enumerate(case.ids):
        with np.load(case.query_paths[uid], allow_pickle=False) as cap:
            raw = np.asarray(cap["features"], np.float32)
            raw_mask = np.asarray(cap["mask"], bool)
        core = masks[i]
        ring = dilate_one(core) & ~core & (np.linalg.norm(raw, axis=2) > 1e-8)
        ix = np.flatnonzero(image_ids == uid)
        er = case.e0_rows[uid]
        g = score_g20_image(
            common_rgb=b["query_rgb"][ix], common_geo=b["query_geo"][ix],
            common_patch_ids=patches[ix], common_mask=core, boundary_mask=ring,
            captured_rgb=raw, captured_rgb_mask=raw_mask, rgb_bank=rgb,
            geometry_bank=case.geometry, image_calibrators=case.image_calibrators,
            pixel_calibrators=case.pixel_calibrators,
            historical_geometry_score=float(er["geometry_score"]),
            historical_geometry_evidence=float(er["geometry_evidence"]), chunk=48)
        cir = core_only_image_score(float(g["core_rgb_raw"]),
                                    float(er["geometry_evidence"]), case.image_calibrators["rgb"])
        if cir != float(g["core_image_score"]):
            raise RuntimeError("CIR readout mismatch")
        scores.append(cir)
        umr_scores.append(float(g["final_score"]))
        maps.append(np.asarray(g["pixel_map"], np.float16))
        valid.append(core | ring)
    arrays = dict(image_ids=np.asarray(case.ids, dtype="U"),
                  image_scores=np.asarray(scores, np.float64),
                  umr_image_scores=np.asarray(umr_scores, np.float64),
                  pixel_maps=np.stack(maps), common_masks=masks, valid_masks=np.stack(valid))
    if any(not np.isfinite(arrays[k]).all() for k in ("image_scores", "umr_image_scores", "pixel_maps")):
        raise ValueError("Non-finite prediction")
    return arrays, dict(meta, category=case.category, shot=1, seed=42,
                        n_queries=len(case.ids), geometry_sha256=_digest(case.geometry),
                        method="CIR", top_ratio=.02, dilation_cells=1)
