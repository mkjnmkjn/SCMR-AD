"""Direct support ROT4 capture using explicit feature-store callbacks."""
from __future__ import annotations
from dataclasses import dataclass
import logging
from pathlib import Path
from .backbone.dinov2 import make_rotation_encoder
from .entries import entry_arrays
from .mask_policy import input_for_provider, expected_mask
from .strict_k import atomic_json

log = logging.getLogger("SCMR-AD-Capture")
ANGLES = (0, 90, 180, 270)


@dataclass
class SupportGroup:
    source_id: str
    file_name: str
    original_rgb: dict
    original_depth: dict
    rgb_views: dict
    depth_views: dict

    def views(self, branch: str):
        if branch == "rgb":
            return self.rgb_views
        if branch == "depth":
            return self.depth_views
        raise ValueError(branch)


def support_store(data, groups, provider, root, cfg, kwargs, mask_policy, *, save_support):
    from .rot4_compat import OriginalInputs, materialize_views, RotationConfig
    from .memory import release_memory

    root = Path(root)
    ids = [str(g.source_id) for g in groups]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate support identity")
    inputs = OriginalInputs(
        data, root_dir=kwargs["root_dir"], category=kwargs["category"],
        image_size=448, support_seed=kwargs["support_seed"],
    )
    holder = []
    manifest = []
    rotation_audits = []
    mask_audits = []

    def factory():
        if not holder:
            holder.append(make_rotation_encoder(
                kwargs["device"], 42, kwargs.get("dino_model", "dinov2_vitb14")
            ))
        return holder[0]

    try:
        # Keep one RGB ROT4 group resident; reuse a single B4 encoder for misses.
        for i, group in enumerate(groups):
            aug = materialize_views(
                [group], RotationConfig("a1_rgb_rot4"), inputs,
                cache_root=kwargs["augmentation_cache_dir"],
                cache_mode=kwargs["cache_mode"],
                device=kwargs["device"], representation_seed=42,
                depth_state_signature=data["depth_state"].signature(),
                extractor_factory=factory,
            )
            rotation_audits.append(aug)
            for angle in ANGLES:
                flat, mask = entry_arrays(group.rgb_views[angle])
                count = save_support("rgb", group.source_id, angle, flat, mask)
                manifest.append({
                    "source_id": group.source_id, "branch": "rgb",
                    "angle": angle, "tokens": count,
                })
            del flat, mask
            group.rgb_views.clear()
            group.original_rgb.clear()
            data["rgb_train"][i].clear()
            data["exact_rgb"].train_entries[i].clear()
            release_memory(kwargs["device"])
            log.info("[RGB SUPPORT %d/%d] %s", i + 1, len(groups), group.file_name)
    finally:
        holder.clear()
        del inputs
        release_memory(kwargs["device"])

    data["rgb_train"].clear()
    data["exact_rgb"].train_entries.clear()

    # Geometry uses a separate encoder phase after the RGB augmentation encoder exits.
    for i, group in enumerate(groups):
        base = provider.train_by_name[group.file_name]
        depth_image, normal_image, fg, depth_diag, normal_diag = provider._images(base)
        original = group.original_depth
        for angle in ANGLES:
            chosen = input_for_provider(original, angle, mask_policy)
            entry, diag = provider._pair_from_images(
                base, chosen, depth_image, normal_image, fg,
                depth_diag, normal_diag,
                angle=angle, source_id=group.source_id, split="train",
            )
            flat, mask = entry_arrays(entry)
            expected = expected_mask(
                original["global_mask"], angle, cfg.grid_size, mask_policy
            )
            if not (mask == expected).all():
                raise ValueError("Geometry mask contract mismatch with installed provider")
            canonical = expected_mask(
                original["global_mask"], angle, cfg.grid_size, "single_rotation"
            )
            mask_audits.append({
                "source_id": group.source_id, "angle": angle,
                "policy": mask_policy, "mask_verified": True,
                "differing_cells_from_single": int((mask != canonical).sum()),
            })
            count = save_support("geometry", group.source_id, angle, flat, mask)
            manifest.append({
                "source_id": group.source_id, "branch": "geometry",
                "angle": angle, "tokens": count,
            })
            if angle == 0:
                provider.quality.append(diag)
            del entry, flat, mask
        group.depth_views.clear()
        group.original_depth.clear()
        data["depth_train"][i].clear()
        del depth_image, normal_image
        release_memory(kwargs["device"])
        log.info("[GEOMETRY SUPPORT %d/%d] %s", i + 1, len(groups), group.file_name)

    atomic_json(root / "manifest.json", {"support_ids": ids, "records": manifest})
    return ids, manifest, rotation_audits, mask_audits
