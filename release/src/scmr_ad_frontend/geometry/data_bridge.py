"""B4 data preparation with explicit offsets and SAM-free context, no function cloning."""
from __future__ import annotations
import datetime, time
from pathlib import Path
from typing import List, Mapping, Optional
import torch
from .data_api import (
    PROFILE_SPECS_V166G33SAP, FUSION_SPECS_V166G3, TimingBook,
    load_category_config, load_rgb_category_config, MVTec3DMultimodalDataset,
    base_cache_signature, MultimodalBaseCache, materialize_base_entries,
    materialize_depth_entries, _support_files, _align_entries,
    DepthDINOFeatureCache, _sam_masks, _depth_masks_from_base,
    depth_cache_signature_v166g32, logger,
)
from .base_depth import BaseRuntimeGeometry, DepthBuilderGeometry
from .plane import DepthEncodingState
from ..backbone.config import MODEL, OFFSETS, RGB_SIZE

def prepare_data(
    *,
    no_sam_context,
    geometry_audit,
    category: str,
    root_dir: str,
    official_univad_root: str,
    sam_ckpt_path: str,
    config_dir: str = "configs/mvtec3d_v16_6g1",
    rgb_config_dir: str = "configs/mvtec3d_v16_5r21",
    profile: str = "m4_rgb_depth_global_mean",
    k_shots: int = 10,
    support_seed: int = 42,
    representation_seed: int = 42,
    rgb_part_mode: str = "support_anchored",
    device: str = "cuda",
    segmenter_device: str = "cuda",
    sam_points_per_batch: int = 64,
    rgb_staging_cache_dir: Optional[str] = None,
    dino_model: str = MODEL,
    image_size: int = 448,
    rgb_top_ratio: float = 0.02,
    depth_component_top_ratio: float = 0.02,
    depth_global_top_ratio: float = 0.02,
    negative_slope: float = 0.02,
    bank_device: Optional[str] = None,
    nn_chunk: int = 4096,
    base_cache_dir: str = "results/cache_univad_mm3d_v16_6g1_base",
    base_cache_mode: str = "readonly",
    rgb_cache_dir: str = "results/cache_univad_mm3d_v16_5r21_exact_gpu_sam_lm",
    rgb_cache_mode: str = "readwrite",
    depth_cache_dir: str = "results/cache_univad_mm3d_v16_6g32lm_depth_gpu_sam",
    depth_cache_mode: str = "readwrite",
    output_root: str = "results",
    save_vis: bool = False,
    log_every: int = 10,
    run_tag: Optional[str] = None,
    **_unused: object,
) -> dict:
    if dino_model != MODEL or image_size != RGB_SIZE:
        raise ValueError("B4 data bridge requires the frozen model and RGB size")
    if profile not in PROFILE_SPECS_V166G33SAP or profile not in FUSION_SPECS_V166G3:
        raise ValueError(f"Unknown V16.6-G3.3-SAP profile: {profile}")
    torch.set_float32_matmul_precision("highest")
    spec = PROFILE_SPECS_V166G33SAP[profile]
    bank_device = str(bank_device or device)
    run_tag = run_tag or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    config = load_category_config(config_dir, category)
    rgb_config = load_rgb_category_config(rgb_config_dir, category)
    rgb_part_mode = str(rgb_part_mode).lower()
    if rgb_part_mode not in {"independent", "support_anchored"}:
        raise ValueError("rgb_part_mode must be independent or support_anchored")
    config_path = str(Path(config_dir) / f"{category}.json")
    timing = TimingBook()
    total_started = time.perf_counter()

    train_dataset = MVTec3DMultimodalDataset(root_dir, category, "train", image_size=image_size)
    test_dataset = MVTec3DMultimodalDataset(root_dir, category, "test", image_size=image_size)
    support_indices = train_dataset.selected_indices(k_shots, int(support_seed))
    geometry_mapping = config.get("geometry", {})
    if not isinstance(geometry_mapping, Mapping):
        geometry_mapping = {}

    base_signature = base_cache_signature(
        category=category,
        config_path=config_path,
        image_size=image_size,
        dino_model=dino_model,
        layer_offsets=OFFSETS,
        representation_seed=int(representation_seed),
        geometry_config=geometry_mapping,
    )
    base_cache = MultimodalBaseCache(base_cache_dir, base_signature, mode=base_cache_mode)
    base_runtime: Optional[BaseRuntimeGeometry] = None
    if base_cache_mode != "readonly":
        base_runtime = BaseRuntimeGeometry(
            audit=geometry_audit,
            category_config=config,
            device=device,
            dino_model=dino_model,
            image_size=image_size,
            layer_offsets=OFFSETS,
            representation_seed=int(representation_seed),
        )

    logger.info("=" * 122)
    logger.info(
        "V16.6-G3.3-SAP | category=%s | %d-shot | support_seed=%d | representation_seed=%d | rgb_part_mode=%s | sam_device=%s | sam_ppb=%d | profile=%s",
        category,
        k_shots,
        int(support_seed),
        int(representation_seed),
        str(rgb_part_mode),
        str(segmenter_device),
        int(sam_points_per_batch),
        profile,
    )
    logger.info("Profile=%s", spec)
    logger.info(
        "rgb_top=%.4f depth_component_top=%.4f depth_global_top=%.4f | base=%s rgb=%s depth=%s",
        rgb_top_ratio,
        depth_component_top_ratio,
        depth_global_top_ratio,
        base_cache_mode,
        rgb_cache_mode,
        depth_cache_mode,
    )
    logger.info("=" * 122)

    logger.info("[1/6] Loading seed-agnostic RGB/XYZ base entries")
    train_base_result = materialize_base_entries(
        train_dataset,
        split="train",
        indices=support_indices,
        runtime=base_runtime,
        cache=base_cache,
        device=device,
        timing=timing,
    )
    test_base_result = materialize_base_entries(
        test_dataset,
        split="test",
        indices=list(range(len(test_dataset))),
        runtime=base_runtime,
        cache=base_cache,
        device=device,
        timing=timing,
    )
    if base_runtime is not None:
        base_runtime.release()
    train_base = train_base_result.entries
    test_base = test_base_result.entries
    no_sam_context.capture_base(train_base)
    no_sam_context.capture_base(test_base)
    logger.info(
        "  cache train=%d/%d test=%d/%d | support=%s",
        train_base_result.hits,
        len(train_base),
        test_base_result.hits,
        len(test_base),
        ",".join(_support_files(train_base)),
    )

    need_depth = bool(spec.use_depth_component or spec.use_depth_global)
    need_exact = bool(spec.use_rgb or (need_depth and spec.depth_mask_source == "sam_exact"))
    exact_rgb: Optional[object] = None
    exact_train: List[dict] = []
    exact_test: List[dict] = []
    if need_exact:
        logger.info("[2/6] Loading exact RGB entries with XYZ-derived masks (SAM disabled)")
        exact_rgb = no_sam_context.load(
            category=category,
            root_dir=root_dir,
            official_univad_root=official_univad_root,
            sam_ckpt_path=sam_ckpt_path,
            config_dir=rgb_config_dir,
            cache_dir=rgb_cache_dir,
            cache_mode=rgb_cache_mode,
            k_shots=k_shots,
            support_seed=int(support_seed),
            representation_seed=int(representation_seed),
            device=device,
            dino_model=dino_model,
            segmenter_device=segmenter_device,
            sam_points_per_batch=int(sam_points_per_batch),
            staging_cache_dir=rgb_staging_cache_dir,
            log_every=log_every,
        )
        exact_train = _align_entries(train_base, exact_rgb.train_entries, name="train RGB")
        exact_test = _align_entries(test_base, exact_rgb.test_entries, name="test RGB")
        logger.info(
            "  [RGBCache-LM] train hits=%d misses=%d | test hits=%d misses=%d | sam_ppb=%d | staged_dino hits=%d misses=%d | signature=%s",
            exact_rgb.train_cache_hits,
            exact_rgb.train_cache_misses,
            exact_rgb.test_cache_hits,
            exact_rgb.test_cache_misses,
            exact_rgb.sam_points_per_batch,
            exact_rgb.staged_dino_hits,
            exact_rgb.staged_dino_misses,
            exact_rgb.cache_signature,
        )
    else:
        logger.info("[2/6] Exact RGB entries not required")

    rgb_train = [dict(entry) for entry in exact_train] if spec.use_rgb else []
    rgb_test = [dict(entry) for entry in exact_test] if spec.use_rgb else []

    depth_train: List[dict] = []
    depth_test: List[dict] = []
    depth_state: Optional[DepthEncodingState] = None
    depth_cache: Optional[DepthDINOFeatureCache] = None
    if need_depth:
        logger.info("[3/6] Materializing support-calibrated plane-relative Depth-DINO")
        # Fit on the selected support set, but freeze any internal RNG.
        depth_state = geometry_audit.fit_depth(train_base, seed=int(representation_seed))
        if spec.depth_mask_source == "sam_exact":
            train_masks = _sam_masks(exact_train)
            test_masks = _sam_masks(exact_test)
        elif spec.depth_mask_source == "depth":
            train_masks = _depth_masks_from_base(train_base)
            test_masks = _depth_masks_from_base(test_base)
        else:
            raise RuntimeError(f"Unsupported depth mask source: {spec.depth_mask_source}")

        signature = depth_cache_signature_v166g32(
            category=category,
            state=depth_state,
            dino_model=dino_model,
            layer_offsets=OFFSETS,
            image_size=image_size,
            depth_mask_source=str(spec.depth_mask_source),
            segmenter_device=str(segmenter_device),
            rgb_cache_signature=(exact_rgb.cache_signature if exact_rgb is not None else None),
        )
        depth_cache = DepthDINOFeatureCache(depth_cache_dir, signature, mode=depth_cache_mode)

        def builder_factory() -> DepthBuilderGeometry:
            logger.info("  [Depth-DINO] cache miss detected; loading DINO extractor")
            return DepthBuilderGeometry(audit=geometry_audit, device=device, model_type=dino_model, layer_offsets=OFFSETS)

        builder: Optional[DepthBuilderGeometry] = None
        depth_train, builder = materialize_depth_entries(
            train_base,
            [(m["global_mask"], m["part_masks"]) for m in train_masks],
            split="train",
            state=depth_state,
            cache=depth_cache,
            device=device,
            builder_factory=builder_factory,
            timing=timing,
            builder=builder,
        )
        depth_test, builder = materialize_depth_entries(
            test_base,
            [(m["global_mask"], m["part_masks"]) for m in test_masks],
            split="test",
            state=depth_state,
            cache=depth_cache,
            device=device,
            builder_factory=builder_factory,
            timing=timing,
            builder=builder,
        )
        if builder is not None:
            builder.release()
        logger.info(
            "  [DepthCache] hits=%d misses=%d writes=%d hit_rate=%.1f%% state=%s fit_rng_seed=%d",
            depth_cache.stats.hits,
            depth_cache.stats.misses,
            depth_cache.stats.writes,
            100.0 * depth_cache.stats.hit_rate,
            depth_state.signature(),
            int(representation_seed),
        )
    else:
        logger.info("[3/6] Depth-DINO branch disabled")

    return {
        "rgb_train": rgb_train, "rgb_test": rgb_test,
        "depth_train": depth_train, "depth_test": depth_test,
        "train_base": train_base, "test_base": test_base,
        "test_dataset": test_dataset, "train_dataset": train_dataset,
        "timing": timing, "rgb_config": rgb_config,
        "spec": spec, "support_indices": support_indices,
        "support_files": _support_files(train_base),
        "depth_state": depth_state,
        "base_cache": base_cache, "exact_rgb": exact_rgb, "depth_cache": depth_cache,
        "materialize_seconds": time.perf_counter() - total_started,
    }
