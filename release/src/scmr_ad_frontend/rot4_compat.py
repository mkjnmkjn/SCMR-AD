"""No-SAM ROT4 compatibility adapter using SCMR-AD RGB/DINO components.

The augmentation/cache/mask semantics are preserved from the frozen G3.5-A
implementation. RGB loading and DINO-to-CPU conversion are SCMR-AD-owned.
"""
from __future__ import annotations
import gc
import logging
from pathlib import Path
import time
import numpy as np
import torch
from .backbone.rgb_dataset import MVTec3DRGBDataset
from .backbone.feature_types import to_cpu_dino
from .backbone.dinov2 import make_rotation_encoder
VERSION = "V16.6-G3.5-A-ROT4-r1"
from .rot4_native import (RotationFeatureCache, RotationConfig, array_digest,
                          runtime_identity, digest_json, rotate_input,
                          rotate_scoring_mask, validate_identity, runtime_stats)

log = logging.getLogger("G35A-Augmentation")


class OriginalInputs:
    """Reuse the exact RGB loader and the exact inherited scalar depth encoding."""
    def __init__(self, data, *, root_dir, category, image_size, support_seed):
        self.data = data
        self.rgb_loader = MVTec3DRGBDataset(root_dir, category, "train", image_size=image_size,
            k_shots=len(data["rgb_train"]), seed=support_seed)
        self.indices = {str(self.rgb_loader.info(i)["file_name"]): i for i in range(len(self.rgb_loader))}
        if set(self.indices) != set(data["support_files"]):
            raise ValueError("Exact RGB preprocessing loader selected different support images")
        self.base = {str(e["file_name"]): e for e in data["train_base"]}

    def __call__(self, branch, group):
        if branch == "rgb":
            tensor = self.rgb_loader.load(self.indices[group.file_name], include_numpy=False)["rgb"]
        elif branch == "depth":
            # The encoded depth is scalar plane residual replicated to 3 channels.
            # No surface-normal vector channels are incorrectly rotated as scalars.
            tensor = self.data["depth_state"].encode_tensor(self.base[group.file_name]["geometry"])
        else: raise ValueError(branch)
        tensor = tensor.detach().float().cpu().contiguous()
        if tensor.ndim != 3 or tensor.shape[0] != 3 or not torch.isfinite(tensor).all():
            raise ValueError("Invalid original support input")
        return tensor


def default_extractor_factory(device, representation_seed):
    devices = [torch.device(device).index or 0] if str(device).startswith("cuda") else []
    # Do not change the caller's RNG state or the original reference sampler.
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(representation_seed))
        model = make_rotation_encoder(device, representation_seed, model_type="dinov2_vitb14")
        model.eval()
    return model


def make_rotated_entry(original, bundle, source_id, angle, branch):
    fg = rotate_scoring_mask(original, angle)
    return {"dino": bundle, "clip": None, "global_mask": fg, "part_masks": [],
            "file_name": str(original["file_name"]), "defect_type": "good", "label": 0,
            "rotation_source_id": source_id, "rotation_angle": int(angle), "rotation_branch": branch,
            "view_id": f"{source_id}#r{angle:03d}",
            "depth_state_signature": original.get("depth_state_signature")}


def materialize_views(groups, config, input_provider, *, cache_root, cache_mode="readwrite",
                      device="cuda", representation_seed=42, depth_state_signature=None,
                      extractor_factory=None, encoder_identity=None):
    """Only normal support views are inferred. Original/zero-angle views are reused.

    Every newly inferred source/branch is checked at zero angle against its
    existing cached DINO features. Cache hits include this identity proof.
    """
    config.validate()
    start = time.perf_counter()
    cache = RotationFeatureCache(cache_root, cache_mode)
    jobs, records = [], []
    enabled = [b for b in ("rgb", "depth") if len(config.angles(b)) > 1]
    if not enabled:
        return {"cache": cache.stats(), "new_encoder_forwards": 0, "identity_checks": [],
                "view_records": [], "seconds": time.perf_counter()-start, "query_forward_count": 0}
    enc_id = encoder_identity if encoder_identity is not None else runtime_identity(device)
    for branch in enabled:
        for group in groups:
            original = group.views(branch)[0]
            x = input_provider(branch, group)
            if x.shape[-1] != x.shape[-2]: raise ValueError("Input must be square")
            base_payload = {
                "cache_version": VERSION, "branch": branch, "source_id": group.source_id,
                "encoder": enc_id, "representation_seed": int(representation_seed),
                "input_stage": "post_legacy_preprocessing_pre_DINO", "base_input_sha256": array_digest(x),
                "original_flat_sha256": array_digest(original["dino"].flat),
                "original_scoring_mask_sha256": array_digest(rotate_scoring_mask(original, 0)),
                "grid_hw": list(original["dino"].grid_hw), "feature_dim": int(original["dino"].flat.shape[-1]),
                "depth_state_signature": depth_state_signature if branch == "depth" else None,
                "mask_policy": "rotate_original_scoring_grid", "identity_atol": config.identity_atol,
            }
            missing = []
            for angle in config.angles(branch)[1:]:
                payload = {**base_payload, "angle_ccw": int(angle)}
                got = cache.load(payload)
                if got is None:
                    missing.append((angle, payload))
                else:
                    bundle, proof = got
                    group.views(branch)[angle] = make_rotated_entry(original, bundle, group.source_id, angle, branch)
                    records.append({"branch": branch, "source_id": group.source_id, "angle": angle,
                                    "cache_hit": True, "cache_key": digest_json(payload), "identity": proof})
            if missing: jobs.append((branch, group, x, missing))
    if jobs and cache_mode == "readonly":
        raise RuntimeError(f"ROTATION_CACHE_MISS: {sum(len(j[3]) for j in jobs)} views missing; "
                           "run this mode once with --augmentation-cache-mode readwrite. No model was loaded.")
    identity_checks, forwards = [], 0
    model = None
    factory = extractor_factory or (lambda: default_extractor_factory(device, representation_seed))
    try:
        if jobs:
            log.info("[ROT4] DINO-only %s: %d new views + %d zero-angle checks; SAM is not called",
                     device, sum(len(j[3]) for j in jobs), len(jobs))
            model = factory()
            if hasattr(model, "eval"): model.eval()
        for branch, group, x, missing in jobs:
            original = group.views(branch)[0]
            with torch.inference_mode():
                fresh = model(x)
                forwards += 1
                proof = validate_identity(original["dino"], fresh, config.identity_atol)
                del fresh
            identity_checks.append({"branch": branch, "source_id": group.source_id, **proof})
            log.info("[IDENTITY] %s %s max_abs=%.3e PASS", branch, group.file_name, proof["max_flat_abs_error"])
            for angle, payload in missing:
                with torch.inference_mode():
                    # Critical: rotate the input, then run DINO again. A spatial
                    # permutation of existing token vectors cannot add a new
                    # rotation-sensitive appearance to a global NN memory.
                    raw_bundle = model(rotate_input(x, angle))
                    forwards += 1
                    bundle = to_cpu_dino(raw_bundle)
                    del raw_bundle
                if tuple(bundle.grid_hw) != tuple(original["dino"].grid_hw):
                    raise ValueError("Rotated feature grid mismatch")
                cache.save(payload, bundle, proof)
                group.views(branch)[angle] = make_rotated_entry(original, bundle, group.source_id, angle, branch)
                records.append({"branch": branch, "source_id": group.source_id, "angle": angle,
                                "cache_hit": False, "cache_key": digest_json(payload), "identity": proof})
            log.info("[ROT4] %s %s ready: 0/90/180/270", branch, group.file_name)
    finally:
        model = None
        gc.collect()
        if str(device).startswith("cuda") and torch.cuda.is_available(): torch.cuda.empty_cache()
    # Existence and group identity are rechecked when each LOO bank is built.
    for group in groups:
        for b in ("rgb", "depth"):
            if set(group.views(b)) != set(config.angles(b)):
                raise ValueError("Incomplete or unexpected augmentation set")
    result = {"cache": cache.stats(), "new_encoder_forwards": forwards, "query_forward_count": 0,
              "identity_checks": identity_checks, "view_records": records,
              "encoder_identity": enc_id, "seconds": time.perf_counter()-start,
              "helper_implementation": {"cache": "scmr_ad_frontend.rot4_native.RotationFeatureCache",
                                        "config": type(config).__module__ + "." + type(config).__name__,
                                        "rotation_math": "scmr_ad_frontend.rot4_native"}}
    log.info("[ROT-CACHE] %s; new_encoder_forwards=%d; query_forwards=0", cache.stats(), forwards)
    return result
