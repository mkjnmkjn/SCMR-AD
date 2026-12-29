"""SAM-free geometry-proxy mask substitution with frozen comparison semantics."""
from __future__ import annotations
import numpy as np


def _depth_masks_from_base(base_entries):
    output = []
    for base in base_entries:
        if not bool(base["depth_foreground_valid"]):
            quality = base["geometry"].quality
            raise RuntimeError(
                f"Depth foreground failed for {base['defect_type']}/{base['file_name']}: {quality}. "
                "Use a SAM-mask profile for formal evaluation."
            )
        output.append({
            "global_mask": np.asarray(base["depth_global_mask"], dtype=bool),
            "part_masks": [
                np.asarray(mask, dtype=bool) for mask in base["depth_part_masks"]
            ],
        })
    return output


def apply_geometry_proxy_mask(data: dict) -> dict:
    changes = []
    for split in ("train", "test"):
        bases = data[split + "_base"]
        rgb = data["rgb_" + split]
        depth = data["depth_" + split]
        if not (len(bases) == len(rgb) == len(depth)):
            raise RuntimeError("Unaligned base/RGB/Depth entries: " + split)
        proxies = _depth_masks_from_base(bases)
        if len(proxies) != len(bases):
            raise RuntimeError("Geometry foreground count differs")
        for b, r, d, proxy in zip(bases, rgb, depth, proxies):
            key = (str(b["defect_type"]), str(b["file_name"]))
            for name, entry in (("rgb", r), ("geometry", d)):
                if (str(entry["defect_type"]), str(entry["file_name"])) != key:
                    raise ValueError("Unaligned sample identity in mask substitution")
                old = np.asarray(entry["global_mask"], bool)
                target = np.asarray(proxy["global_mask"], bool)
                if not target.any() or not old.any():
                    raise ValueError("Empty SAM/geometry mask " + str(key))
                yy = np.minimum(
                    np.arange(old.shape[0]) * target.shape[0] // old.shape[0],
                    target.shape[0] - 1,
                )
                xx = np.minimum(
                    np.arange(old.shape[1]) * target.shape[1] // old.shape[1],
                    target.shape[1] - 1,
                )
                compared = target[yy[:, None], xx[None, :]]
                iou = np.logical_and(old, compared).sum() / max(
                    1, np.logical_or(old, compared).sum()
                )
                entry["global_mask"] = target.copy()
                entry["part_masks"] = [
                    np.asarray(z, bool).copy() for z in proxy.get("part_masks", [])
                ]
                changes.append({
                    "split": split, "branch": name, "key": list(key),
                    "old_shape": list(old.shape), "new_shape": list(target.shape),
                    "iou_on_old_grid": float(iou),
                    "new_foreground_fraction": float(target.mean()),
                })
    return {
        "mask_mode": "geometry_proxy",
        "modified_entries": len(changes),
        "comparisons": changes,
        "note": "Only ROI masks substituted after SAM-based upstream feature materialization. Not SAM-off.",
    }
